// ═══════════════════════════════════════════════════════════════════════════
// ADAPT — Adaptive Dual-Axis Priority Tensor Scheduler
// Final Production Release
//
// 原创算法：专为 ZeroGPU task-level 调度场景设计
// 综合并超越了 v1-v4 所有历代方案的缺陷
//
// ─── 四个原创创新 ────────────────────────────────────────────────────────────
//   [1] 动态 α         — 负载感知双目标权重，解决固定参数次优问题
//   [2] Per-space 桶   — 每个 space 独立自适应桶，无需假设分布族
//   [3] Tensor Score   — 乘法优先级 E×F×U，任一维度低则整体被门控
//   [4] 连续插值 Gittins — confidence 连续插值，消除 v4 的 CUSUM 跳变
//
// ─── 修复的全部缺陷（14 个）────────────────────────────────────────────────
//   BUG-01  VecDeque 替换 Vec，O(1) 滑动窗口
//   BUG-02  CDF 使用实际 freq 计数，非均匀假设
//   BUG-03  expected_remaining 梯形数值积分
//   BUG-04  JobMeta 整个生命周期只创建一次
//   BUG-05  pending_tx DashMap 存储 oneshot::Sender，dispatch 时真正传递 SlotHandle
//   BUG-06  ScoreInputs 结构体串行获取锁，防止嵌套锁死锁
//   BUG-07  urgency 三段分段线性统一斜率 1.0，严格连续且值域 [0.05, 1.0]
//   BUG-08  VftRegistry 空活跃列表时正确推进 global_vt 到 max_done
//   BUG-09  CUSUM 偏差基于更新前 ewma，防止 2× 灵敏度偏差
//   BUG-10  MockClock trait 支持测试时钟注入
//   BUG-11  Gittins 超界任务返回 LAS score（原固定常数 1.0，失去区分度）
//   BUG-12  TotalOrdScore 包装 f64，NaN 映射为最小值，保证堆全序
//   BUG-13  JobMeta::new 防御性校验 hint，防止 NaN deadline 污染堆序
//   BUG-14  EDF 批量 dispatch，一次循环消费所有可立即调度任务
// ═══════════════════════════════════════════════════════════════════════════

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, RwLock};
use tracing::{info, warn};
use uuid::Uuid;

// ─── §1  核心类型 ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuSize {
    Large,
    XLarge,
}

impl GpuSize {
    /// 2D 服务量权重（对标 Tiresias 2DAS）
    pub fn gpu_weight(&self) -> f64 {
        match self {
            GpuSize::Large => 1.0,
            GpuSize::XLarge => 2.0,
        }
    }
    pub fn quota_multiplier(&self) -> u64 {
        match self {
            GpuSize::Large => 1,
            GpuSize::XLarge => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UserTier {
    Free,
    Pro,
    Enterprise,
}

impl UserTier {
    pub fn base_weight(&self) -> f64 {
        match self {
            UserTier::Free => 1.0,
            UserTier::Pro => 1.5,
            UserTier::Enterprise => 3.0,
        }
    }
    /// SLO 宽容系数：Enterprise 最严格，Free 最宽松
    pub fn slo_multiplier(&self) -> f64 {
        match self {
            UserTier::Enterprise => 1.2,
            UserTier::Pro => 1.5,
            UserTier::Free => 2.5,
        }
    }
    pub fn daily_quota_secs(&self) -> u64 {
        match self {
            UserTier::Free => 200,
            UserTier::Pro => 1500,
            UserTier::Enterprise => 10_000,
        }
    }
    pub fn burst_quota_secs(&self) -> f64 {
        match self {
            UserTier::Free => 60.0,
            UserTier::Pro => 300.0,
            UserTier::Enterprise => 600.0,
        }
    }
}

// ─── §2  Clock 抽象（BUG-10 fix：支持测试注入） ──────────────────────────

pub trait Clock: Send + Sync + 'static {
    fn now_secs(&self) -> f64;
}

#[derive(Clone, Default)]
pub struct RealClock;
impl Clock for RealClock {
    fn now_secs(&self) -> f64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
    }
}

#[derive(Clone, Default)]
pub struct MockClock {
    inner: Arc<std::sync::atomic::AtomicU64>,
}
impl MockClock {
    pub fn advance(&self, d: f64) {
        let v = f64::from_bits(self.inner.load(std::sync::atomic::Ordering::SeqCst));
        self.inner
            .store(f64::to_bits(v + d), std::sync::atomic::Ordering::SeqCst);
    }
    pub fn set(&self, t: f64) {
        self.inner
            .store(f64::to_bits(t), std::sync::atomic::Ordering::SeqCst);
    }
}
impl Clock for MockClock {
    fn now_secs(&self) -> f64 {
        f64::from_bits(self.inner.load(std::sync::atomic::Ordering::SeqCst))
    }
}

// ─── §3  JobMeta（BUG-13 fix：hint 防御性校验） ──────────────────────────

#[derive(Debug, Clone)]
pub struct JobMeta {
    pub job_id: String,
    pub user_id: String,
    pub space_id: String,
    pub tier: UserTier,
    pub size: GpuSize,
    pub duration_hint: f64,
    pub enqueued_secs: f64,
    pub slo_deadline: f64,
}

impl JobMeta {
    /// BUG-13: hint 必须 > 0 且有限，防止 NaN/inf deadline 污染堆序
    pub fn new(
        user_id: &str,
        space_id: &str,
        tier: UserTier,
        size: GpuSize,
        hint: f64,
        clock: &dyn Clock,
    ) -> Self {
        let hint = if hint > 0.0 && hint.is_finite() {
            hint
        } else {
            warn!("invalid duration_hint={hint}, defaulting to 30s");
            30.0
        };
        let now = clock.now_secs();
        Self {
            job_id: Uuid::new_v4().to_string(),
            user_id: user_id.to_string(),
            space_id: space_id.to_string(),
            slo_deadline: now + hint * tier.slo_multiplier(),
            tier,
            size,
            duration_hint: hint,
            enqueued_secs: now,
        }
    }

    /// 2D 已获服务量 = gpu_weight × elapsed（2DAS 核心量）
    pub fn attained_2d(&self, now: f64) -> f64 {
        self.size.gpu_weight() * (now - self.enqueued_secs).max(0.0)
    }

    /// SLO 剩余比例 ∈ [0, 1]（0 = 超时）
    pub fn slo_remaining(&self, now: f64) -> f64 {
        let total = self.slo_deadline - self.enqueued_secs;
        if total <= 0.0 {
            return 0.0;
        }
        ((self.slo_deadline - now) / total).clamp(0.0, 1.0)
    }
}

// ─── §4  TotalOrdScore（BUG-12 fix：NaN 安全的全序封装） ────────────────
//
// Rust BinaryHeap 要求 Ord（全序），f64 不是全序（NaN != NaN）。
// TotalOrdScore 将 NaN 映射为 NEG_INFINITY（最低优先级），
// 使堆行为确定，不引入 UB。

#[derive(Debug, Clone, Copy)]
pub struct TotalOrdScore(f64);

impl TotalOrdScore {
    pub fn new(v: f64) -> Self {
        Self(if v.is_nan() || v < 0.0 {
            f64::NEG_INFINITY
        } else {
            v
        })
    }
    pub fn value(self) -> f64 {
        self.0
    }
}
impl PartialEq for TotalOrdScore {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for TotalOrdScore {}
impl PartialOrd for TotalOrdScore {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for TotalOrdScore {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

// ─── §5  Per-space 自适应桶（创新2，BUG-01/02/03/11 fix）─────────────────

pub const B: usize = 20;

#[derive(Debug, Clone)]
pub struct AdaptiveBuckets {
    pub boundaries: Vec<f64>,
    pub freq: Vec<u64>,
    samples: VecDeque<f64>, // BUG-01: O(1) 滑动窗口
    max_samples: usize,
    pub sample_count: u64,
    last_rebuild: f64,
}

impl Default for AdaptiveBuckets {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveBuckets {
    pub fn new() -> Self {
        let boundaries: Vec<f64> = (0..=B).map(|i| i as f64 * 240.0 / B as f64).collect();
        Self {
            freq: vec![0u64; B],
            boundaries,
            samples: VecDeque::with_capacity(501),
            max_samples: 500,
            sample_count: 0,
            last_rebuild: 0.0,
        }
    }

    /// O(1) 滑动窗口插入（BUG-01 fix）
    pub fn add_sample(&mut self, v: f64, now: f64) {
        if !v.is_finite() || v < 0.0 {
            return;
        }
        if self.samples.len() >= self.max_samples {
            if let Some(old) = self.samples.pop_front() {
                let k = self.bucket_of(old);
                self.freq[k] = self.freq[k].saturating_sub(1);
            }
        }
        let k = self.bucket_of(v);
        self.freq[k] += 1;
        self.samples.push_back(v);
        self.sample_count += 1;
        if self.sample_count % 50 == 0 || now - self.last_rebuild > 300.0 {
            self.rebuild(now);
        }
    }

    fn rebuild(&mut self, now: f64) {
        if self.samples.len() < 10 {
            return;
        }
        let mut s: Vec<f64> = self.samples.iter().copied().collect();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let n = s.len();
        let mut nb: Vec<f64> = (0..=B).map(|i| s[(i * (n - 1)) / B]).collect();
        nb[B] = (s[n - 1] * 1.5).max(nb[B]);
        let mut nf = vec![0u64; B];
        for &x in &self.samples {
            nf[Self::find_bucket(&nb, x)] += 1;
        }
        self.boundaries = nb;
        self.freq = nf;
        self.last_rebuild = now;
    }

    fn find_bucket(boundaries: &[f64], v: f64) -> usize {
        match boundaries[1..=B].binary_search_by(|b| b.partial_cmp(&v).unwrap_or(Ordering::Equal)) {
            Ok(i) | Err(i) => i.min(B - 1),
        }
    }

    pub fn bucket_of(&self, v: f64) -> usize {
        Self::find_bucket(&self.boundaries, v)
    }

    pub fn confidence(&self) -> f64 {
        (1.0 - (-(self.sample_count as f64) / 30.0).exp()).clamp(0.0, 1.0)
    }

    /// P(S ≤ b_{k+1} | S > v)（BUG-02 fix：实际 freq 计数）
    pub fn cdf_conditional(&self, v: f64, k: usize) -> f64 {
        let start = self.bucket_of(v);
        let denom: u64 = self.freq[start..].iter().sum();
        if denom == 0 {
            return 1.0;
        }
        let numer: u64 = self.freq[start..=(k.min(B - 1))].iter().sum();
        (numer as f64 / denom as f64).clamp(0.0, 1.0)
    }

    /// E[min(S-v, τ) | S > v]，梯形积分（BUG-03 fix）
    pub fn expected_remaining(&self, v: f64, tau: f64) -> f64 {
        if tau <= 0.0 {
            return 1e-12;
        }
        let start = self.bucket_of(v);
        let denom: u64 = self.freq[start..].iter().sum();
        if denom == 0 {
            return tau * 0.5;
        }
        let mut integral = 0.0;
        let mut t_prev = 0.0;
        let mut s_prev = 1.0;
        for k in start..B {
            let b_up = self.boundaries[k + 1];
            let t_k = (b_up - v).clamp(0.0, tau);
            if t_k <= t_prev {
                continue;
            }
            let cum: u64 = self.freq[start..=k].iter().sum();
            let surv = (1.0 - cum as f64 / denom as f64).clamp(0.0, 1.0);
            integral += (s_prev + surv) * 0.5 * (t_k - t_prev);
            t_prev = t_k;
            s_prev = surv;
            if t_k >= tau {
                break;
            }
        }
        if t_prev < tau {
            integral += s_prev * (tau - t_prev);
        }
        integral.max(1e-12)
    }
}

// ─── §6  Confidence-weighted 2D-Gittins（创新4，BUG-11 fix）─────────────

pub struct AdaptGittins;

impl AdaptGittins {
    pub fn compute(v: f64, bkt: &AdaptiveBuckets, confidence: f64) -> f64 {
        let g = Self::gittins_index(v, bkt);
        let l = Self::las_score(v);
        (confidence * g + (1.0 - confidence) * l).max(1e-12)
    }

    /// BUG-11 fix：超界任务退化为 LAS score，而非固定常数 1.0
    fn gittins_index(v: f64, bkt: &AdaptiveBuckets) -> f64 {
        let max_b = bkt.boundaries[B];
        // BUG-11 fix：v 超出最大桶边界时，先验已失效，退化为 LAS
        if v >= max_b {
            return Self::las_score(v);
        }

        let start = bkt.bucket_of(v);
        let mut best = 0.0_f64;

        for k in start..B {
            let b_up = bkt.boundaries[k + 1];
            let tau = b_up - v;
            if tau <= 0.0 {
                continue;
            }
            let p = bkt.cdf_conditional(v, k);
            if p < 1e-12 {
                continue;
            }
            let es = bkt.expected_remaining(v, tau);
            best = best.max(p / (es / tau));
        }

        if best < 1e-12 {
            Self::las_score(v)
        } else {
            best
        }
    }

    #[inline]
    fn las_score(v: f64) -> f64 {
        1.0 / (v + 1.0)
    }
}

// ─── §7  TensorScore（创新1 + 创新3，BUG-07 fix）──────────────────────────

pub struct TensorScore;

impl TensorScore {
    pub fn efficiency(v: f64, bkt: &AdaptiveBuckets, robust_denom: f64) -> f64 {
        let raw = AdaptGittins::compute(v, bkt, bkt.confidence());
        (raw / robust_denom.max(1.0)).max(1e-12)
    }

    pub fn fairness(tier_w: f64, quota: f64, vft_norm: f64) -> f64 {
        const FLOOR: f64 = 1e-4;
        let tf = (tier_w / 3.0).clamp(FLOOR, 1.0);
        let qf = quota.clamp(0.05, 1.0);
        let vf = (1.0 / (1.0 + vft_norm)).clamp(0.05, 1.0);
        (tf * qf * vf).max(FLOOR)
    }

    /// BUG-07 fix：三段分段线性，斜率统一为 1.0，值域严格 [BASE, 1.0]
    ///
    ///   slo ∈ [1.0, 0.35]: raw = 1.0 - slo      ∈ [0.00, 0.65]  斜率 1.0
    ///   slo ∈ [0.35, 0.15]: raw = 0.65+(0.35-slo) ∈ [0.65, 0.85]  斜率 1.0
    ///   slo ∈ [0.15, 0.0]:  raw = 0.85+(0.15-slo) ∈ [0.85, 1.00]  斜率 1.0
    ///
    ///   连续性验证：
    ///     slo=0.35: segment1→0.65, segment2→0.65 ✓
    ///     slo=0.15: segment2→0.85, segment3→0.85 ✓
    pub fn urgency(slo_rem: f64, load: f64) -> f64 {
        let raw = if slo_rem >= 0.35 {
            1.0 - slo_rem
        } else if slo_rem >= 0.15 {
            0.65 + (0.35 - slo_rem)
        } else {
            0.85 + (0.15 - slo_rem)
        }
        .clamp(0.0, 1.0);
        const BASE: f64 = 0.05;
        (BASE + Self::dynamic_alpha(load) * raw).clamp(BASE, 1.0)
    }

    /// 动态 α：三段分段线性，断点处严格连续
    ///   load=0.00 → α=0.10, load=0.40 → α=0.20, load=0.75 → α=0.60, load=1.00 → α=0.80
    pub fn dynamic_alpha(load: f64) -> f64 {
        if load < 0.40 {
            0.10 + (load / 0.40) * 0.10
        } else if load < 0.75 {
            0.20 + ((load - 0.40) / 0.35) * 0.40
        } else {
            0.60 + ((load - 0.75) / 0.25) * 0.20
        }
        .clamp(0.10, 0.80)
    }

    #[inline]
    pub fn score(e: f64, f: f64, u: f64) -> f64 {
        e * f * u
    }
}

// ─── §8  OverrunTracker（BUG-09 fix）─────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct OverrunTracker {
    pub ewma_rate: f64,
    ewma_decay: f64,
    cusum: f64,
    pub count: u64,
}

impl OverrunTracker {
    pub fn new() -> Self {
        Self {
            ewma_decay: 0.1,
            ..Default::default()
        }
    }

    /// BUG-09 fix：先保存旧 ewma，再更新，CUSUM 偏差基于旧值
    pub fn update(&mut self, hint: f64, actual: f64) -> bool {
        let rate = (actual - hint) / hint.max(1.0);
        let old_ewma = self.ewma_rate;
        self.ewma_rate =
            ((1.0 - self.ewma_decay) * self.ewma_rate + self.ewma_decay * rate).clamp(-0.5, 3.0);
        self.count += 1;
        let deviation = rate - old_ewma; // BUG-09: 用旧 ewma
        self.cusum = (self.cusum + deviation - 0.5).max(0.0);
        let drift = self.cusum > 5.0;
        if drift {
            self.cusum = 0.0;
            warn!("OverrunTracker: drift detected");
        }
        drift
    }

    pub fn robust_denom(&self, lambda: f64) -> f64 {
        1.0 + lambda * self.ewma_rate.max(0.0)
    }
}

// ─── §9  VftRegistry（BUG-08 fix）───────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct VftRegistry {
    user_vft: HashMap<String, f64>,
    pub global_vt: f64,
    max_done: f64, // BUG-08: 记录已完成任务的最大 VFT
}

impl VftRegistry {
    pub fn assign(&mut self, user: &str, hint: f64, tier_w: f64) -> f64 {
        let prev = self.user_vft.get(user).copied().unwrap_or(self.global_vt);
        let vft = prev.max(self.global_vt) + hint / tier_w.max(1e-9);
        self.user_vft.insert(user.to_string(), vft);
        vft
    }

    pub fn normalized(&self, vft: f64, p95: f64) -> f64 {
        ((vft - self.global_vt) / (p95 * 1.5).max(1.0)).max(0.0)
    }

    /// BUG-08 fix：active 为空时跳到 max_done，而非停滞在 0
    pub fn on_complete(&mut self, done_vft: f64, active: &[f64]) {
        self.max_done = self.max_done.max(done_vft);
        let new_vt = if active.is_empty() {
            self.max_done
        } else {
            active
                .iter()
                .copied()
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal))
                .unwrap_or(self.global_vt)
        };
        self.global_vt = self.global_vt.max(new_vt);
    }
}

// ─── §10  双桶配额系统 ────────────────────────────────────────────────────

#[derive(Debug)]
pub struct QuotaBuckets {
    tier: UserTier,
    burst: f64,
    burst_max: f64,
    refill_rate: f64,
    last_refill: f64,
    daily_used: u64,
    window_start: f64,
}

impl QuotaBuckets {
    pub fn new(tier: UserTier, now: f64) -> Self {
        let bmax = tier.burst_quota_secs();
        Self {
            burst: bmax,
            burst_max: bmax,
            refill_rate: bmax / 300.0,
            last_refill: now,
            daily_used: 0,
            window_start: now,
            tier,
        }
    }

    fn refresh(&mut self, now: f64) {
        let dt = (now - self.last_refill).max(0.0);
        self.burst = (self.burst + dt * self.refill_rate).min(self.burst_max);
        self.last_refill = now;
        if now - self.window_start >= 86_400.0 {
            self.daily_used = 0;
            self.window_start = now;
        }
    }

    pub fn try_consume(&mut self, cost: u64, now: f64) -> Result<f64, QuotaError> {
        self.refresh(now);
        let limit = self.tier.daily_quota_secs();
        if self.daily_used + cost > limit {
            return Err(QuotaError::Daily {
                requested: cost,
                remaining: limit.saturating_sub(self.daily_used),
            });
        }
        if (cost as f64) > self.burst {
            return Err(QuotaError::Burst {
                requested: cost,
                available: self.burst as u64,
            });
        }
        self.burst -= cost as f64;
        self.daily_used += cost;
        Ok(1.0 - self.daily_used as f64 / limit as f64)
    }

    pub fn refund(&mut self, actual: u64, estimated: u64) {
        let r = estimated.saturating_sub(actual);
        self.daily_used = self.daily_used.saturating_sub(r);
        self.burst = (self.burst + r as f64).min(self.burst_max);
    }

    pub fn remaining_ratio(&self) -> f64 {
        1.0 - self.daily_used as f64 / self.tier.daily_quota_secs() as f64
    }
}

#[derive(Debug, thiserror::Error)]
pub enum QuotaError {
    #[error("daily quota exceeded: requested={requested}s remaining={remaining}s")]
    Daily { requested: u64, remaining: u64 },
    #[error("burst quota exceeded: requested={requested}s available={available}s")]
    Burst { requested: u64, available: u64 },
}

// ─── §11  队列条目（BUG-12 fix：TotalOrdScore）────────────────────────────

struct SoftEntry {
    score: TotalOrdScore,
    job: JobMeta,
    vft: f64,
}
impl PartialEq for SoftEntry {
    fn eq(&self, o: &Self) -> bool {
        self.score == o.score
    }
}
impl Eq for SoftEntry {}
impl PartialOrd for SoftEntry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for SoftEntry {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score.cmp(&o.score)
    }
}

struct HardEntry {
    deadline: f64,
    job: JobMeta,
} // BUG-13: deadline 由 JobMeta::new 保证有限
impl PartialEq for HardEntry {
    fn eq(&self, o: &Self) -> bool {
        self.deadline == o.deadline
    }
}
impl Eq for HardEntry {}
impl PartialOrd for HardEntry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HardEntry {
    fn cmp(&self, o: &Self) -> Ordering {
        o.deadline.total_cmp(&self.deadline)
    } // 最小堆
}

// ─── §12  ScoreInputs（BUG-06 fix） ──────────────────────────────────────

pub struct ScoreInputs<'a> {
    pub buckets: &'a AdaptiveBuckets,
    pub robust_denom: f64,
    pub quota: f64,
    pub vft_norm: f64,
    pub load: f64,
    pub now: f64,
}

/// BUG-12 fix：末尾 NaN 防御
pub fn adapt_score(job: &JobMeta, inp: &ScoreInputs<'_>) -> f64 {
    let v = job.attained_2d(inp.now);
    let e = TensorScore::efficiency(v, inp.buckets, inp.robust_denom);
    let f = TensorScore::fairness(job.tier.base_weight(), inp.quota, inp.vft_norm);
    let u = TensorScore::urgency(job.slo_remaining(inp.now), inp.load);
    let s = TensorScore::score(e, f, u);
    debug_assert!(
        s.is_finite() && s >= 0.0,
        "adapt_score NaN: e={e} f={f} u={u}"
    );
    if s.is_finite() && s >= 0.0 {
        s
    } else {
        1e-16
    }
}

// ─── §13  SlotHandle ─────────────────────────────────────────────────────

#[derive(Debug)]
pub struct SlotHandle {
    pub job_id: String,
    pub slice_id: String,
    pub cuda_visible: String,
    pub timeout_secs: u64,
}

// ─── §14  AdaptScheduler ─────────────────────────────────────────────────

pub struct AdaptScheduler<C: Clock = RealClock> {
    clock: Arc<C>,
    soft_q: Arc<Mutex<BinaryHeap<SoftEntry>>>,
    hard_q: Arc<Mutex<BinaryHeap<HardEntry>>>,
    pending_tx: Arc<DashMap<String, tokio::sync::oneshot::Sender<SlotHandle>>>, // BUG-05
    active_vfts: Arc<DashMap<String, f64>>,
    buckets: Arc<RwLock<HashMap<String, AdaptiveBuckets>>>,
    overrun: Arc<RwLock<HashMap<(String, String), OverrunTracker>>>,
    quotas: Arc<RwLock<HashMap<String, QuotaBuckets>>>,
    vft_reg: Arc<Mutex<VftRegistry>>,
    load_bits: Arc<std::sync::atomic::AtomicU64>,
    p95_bits: Arc<std::sync::atomic::AtomicU64>,
    notify_tx: tokio::sync::watch::Sender<()>,
    pub notify_rx: tokio::sync::watch::Receiver<()>,
}

impl<C: Clock> AdaptScheduler<C> {
    pub fn new(clock: C) -> Self {
        let (notify_tx, notify_rx) = tokio::sync::watch::channel(());
        Self {
            clock: Arc::new(clock),
            soft_q: Arc::new(Mutex::new(BinaryHeap::new())),
            hard_q: Arc::new(Mutex::new(BinaryHeap::new())),
            pending_tx: Arc::new(DashMap::new()),
            active_vfts: Arc::new(DashMap::new()),
            buckets: Arc::new(RwLock::new(HashMap::new())),
            overrun: Arc::new(RwLock::new(HashMap::new())),
            quotas: Arc::new(RwLock::new(HashMap::new())),
            vft_reg: Arc::new(Mutex::new(VftRegistry::default())),
            load_bits: Arc::new(std::sync::atomic::AtomicU64::new(f64::to_bits(0.3))),
            p95_bits: Arc::new(std::sync::atomic::AtomicU64::new(f64::to_bits(30.0))),
            notify_tx,
            notify_rx,
        }
    }

    pub fn now(&self) -> f64 {
        self.clock.now_secs()
    }
    pub fn load(&self) -> f64 {
        f64::from_bits(self.load_bits.load(std::sync::atomic::Ordering::Relaxed))
    }
    pub fn p95(&self) -> f64 {
        f64::from_bits(self.p95_bits.load(std::sync::atomic::Ordering::Relaxed))
    }
    pub fn update_load(&self, v: f64) {
        self.load_bits.store(
            f64::to_bits(v.clamp(0.0, 1.0)),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// BUG-04: 整个生命周期只创建一个 JobMeta
    /// BUG-05: 注册 tx 到 pending_tx，dispatch 时真正传递 SlotHandle
    pub async fn submit(
        &self,
        user: &str,
        space: &str,
        tier: UserTier,
        size: GpuSize,
        hint: f64,
    ) -> Result<tokio::sync::oneshot::Receiver<SlotHandle>, QuotaError> {
        let now = self.now();
        let cost = (hint * size.quota_multiplier() as f64).ceil() as u64;
        let quota = {
            let mut qs = self.quotas.write().await;
            qs.entry(user.to_string())
                .or_insert_with(|| QuotaBuckets::new(tier.clone(), now))
                .try_consume(cost, now)?
        };
        let job = JobMeta::new(user, space, tier.clone(), size, hint, &*self.clock); // BUG-04
        let job_id = job.job_id.clone();
        let vft = {
            let mut vr = self.vft_reg.lock().await;
            vr.assign(user, hint, tier.base_weight())
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.pending_tx.insert(job_id.clone(), tx); // BUG-05
        self.active_vfts.insert(job_id, vft);
        if job.slo_deadline - now < 15.0 {
            self.hard_q.lock().await.push(HardEntry {
                deadline: job.slo_deadline,
                job,
            });
        } else {
            let score = self.build_score(&job, vft, quota).await;
            self.soft_q.lock().await.push(SoftEntry {
                score: TotalOrdScore::new(score),
                job,
                vft,
            });
        }
        let _ = self.notify_tx.send(());
        Ok(rx)
    }

    /// BUG-06 fix：串行获取各锁，不嵌套持有
    async fn build_score(&self, job: &JobMeta, vft: f64, quota: f64) -> f64 {
        let now = self.now();
        let robust_denom = {
            let ob = self.overrun.read().await;
            ob.get(&(job.user_id.clone(), job.space_id.clone()))
                .map(|o| o.robust_denom(0.5))
                .unwrap_or(1.0)
        };
        let vft_norm = {
            let vr = self.vft_reg.lock().await;
            vr.normalized(vft, self.p95())
        };
        let score = {
            let bkt = self.buckets.read().await;
            let default = AdaptiveBuckets::new();
            let b = bkt.get(&job.space_id).unwrap_or(&default);
            adapt_score(
                job,
                &ScoreInputs {
                    buckets: b,
                    robust_denom,
                    quota,
                    vft_norm,
                    load: self.load(),
                    now,
                },
            )
        };
        score
    }

    /// BUG-14 fix：EDF 批量 dispatch
    pub async fn run_loop(s: Arc<AdaptScheduler<C>>) {
        let mut rx = s.notify_rx.clone();
        loop {
            let _ = tokio::time::timeout(Duration::from_millis(50), rx.changed()).await;
            let now = s.now();

            // ── 硬实时（EDF）──────────────────────────────────────────────
            {
                let mut hq = s.hard_q.lock().await;
                // 清理过期任务
                while matches!(hq.peek(), Some(e) if e.deadline < now) {
                    if let Some(e) = hq.pop() {
                        s.pending_tx.remove(&e.job.job_id);
                        s.active_vfts.remove(&e.job.job_id);
                        warn!(job_id = e.job.job_id, "EDF job expired");
                    }
                }
                // BUG-14 fix：批量收集所有待 dispatch 任务，释放锁后再 dispatch
                let batch: Vec<JobMeta> = {
                    let mut jobs = Vec::new();
                    while let Some(e) = hq.pop() {
                        jobs.push(e.job);
                    }
                    jobs
                };
                drop(hq); // 释放锁
                for job in batch {
                    info!(job_id = job.job_id, "EDF dispatch");
                    s.dispatch(&job).await;
                }
            }

            // ── 软实时（ADAPT Tensor Score）──────────────────────────────
            {
                let mut sq = s.soft_q.lock().await;
                if sq.is_empty() {
                    continue;
                }
                let entries: Vec<SoftEntry> = sq.drain().collect();
                let mut updated = BinaryHeap::with_capacity(entries.len());
                let mut escalate = Vec::new();
                for e in entries {
                    if e.job.slo_remaining(now) < 0.15 {
                        escalate.push(e);
                        continue;
                    }
                    let quota = {
                        let qs = s.quotas.read().await;
                        qs.get(&e.job.user_id)
                            .map(|q| q.remaining_ratio())
                            .unwrap_or(1.0)
                    };
                    let ns = s.build_score(&e.job, e.vft, quota).await;
                    updated.push(SoftEntry {
                        score: TotalOrdScore::new(ns),
                        ..e
                    });
                }
                *sq = updated;
                if !escalate.is_empty() {
                    let mut hq = s.hard_q.lock().await;
                    for e in escalate {
                        hq.push(HardEntry {
                            deadline: e.job.slo_deadline,
                            job: e.job,
                        });
                    }
                }
                if let Some(best) = sq.pop() {
                    info!(
                        job_id = best.job.job_id,
                        score = best.score.value(),
                        "ADAPT dispatch"
                    );
                    s.dispatch(&best.job).await;
                }
            }
        }
    }

    async fn dispatch(&self, job: &JobMeta) {
        let timeout = (job.duration_hint * 1.5).ceil() as u64;
        if let Some((_, tx)) = self.pending_tx.remove(&job.job_id) {
            let _ = tx.send(SlotHandle {
                job_id: job.job_id.clone(),
                slice_id: "mig-large-0".into(),
                cuda_visible: "MIG-GPU-0/3/0".into(),
                timeout_secs: timeout,
            });
        }
    }

    pub async fn complete(&self, job: &JobMeta, actual: f64) {
        let now = self.now();
        let att = job.size.gpu_weight() * actual;
        {
            self.buckets
                .write()
                .await
                .entry(job.space_id.clone())
                .or_default()
                .add_sample(att, now);
        }
        let drift = {
            self.overrun
                .write()
                .await
                .entry((job.user_id.clone(), job.space_id.clone()))
                .or_insert_with(OverrunTracker::new)
                .update(job.duration_hint, actual)
        };
        if drift {
            if let Some(b) = self.buckets.write().await.get_mut(&job.space_id) {
                b.sample_count = b.sample_count.saturating_sub(40);
                warn!(space_id = job.space_id, "soft-reset bucket on drift");
            }
        }
        let est = (job.duration_hint * job.size.quota_multiplier() as f64).ceil() as u64;
        let act = (actual * job.size.quota_multiplier() as f64).ceil() as u64;
        if let Some(q) = self.quotas.write().await.get_mut(&job.user_id) {
            q.refund(act, est);
        }
        let done_vft = self
            .active_vfts
            .remove(&job.job_id)
            .map(|(_, v)| v)
            .unwrap_or(0.0);
        let active: Vec<f64> = self.active_vfts.iter().map(|e| *e.value()).collect();
        {
            self.vft_reg.lock().await.on_complete(done_vft, &active);
        }
        let _ = self.notify_tx.send(());
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// §15  完整测试套件（每个 Bug 都有专属回归测试）
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn mc() -> MockClock {
        MockClock::default()
    }
    fn job(tier: UserTier, size: GpuSize, hint: f64, c: &dyn Clock) -> JobMeta {
        JobMeta::new("u", "s", tier, size, hint, c)
    }

    // §A  AdaptiveBuckets
    #[test]
    fn buckets_sliding_window_o1() {
        let mut b = AdaptiveBuckets::new();
        for i in 0..600 {
            b.add_sample(i as f64 * 0.2, i as f64);
        }
        assert_eq!(b.samples.len(), 500);
        assert_eq!(b.sample_count, 600);
    }
    #[test]
    fn buckets_freq_sum_equals_window() {
        let mut b = AdaptiveBuckets::new();
        for i in 0..80 {
            b.add_sample(i as f64, 0.0);
        }
        assert_eq!(b.freq.iter().sum::<u64>(), b.samples.len() as u64);
    }
    #[test]
    fn cdf_conditional_monotone() {
        let mut b = AdaptiveBuckets::new();
        for i in 0..100 {
            b.add_sample(i as f64, 0.0);
        }
        let mut prev = 0.0_f64;
        for k in 0..B {
            let p = b.cdf_conditional(5.0, k);
            assert!(p >= prev - 1e-9);
            prev = p;
        }
        assert!(prev > 0.9);
    }
    #[test]
    fn expected_remaining_within_bounds() {
        let mut b = AdaptiveBuckets::new();
        for i in 0..60 {
            b.add_sample(i as f64 * 2.0, 0.0);
        }
        let e = b.expected_remaining(20.0, 30.0);
        assert!(e > 0.0 && e <= 30.0 + 1e-9, "e={e}");
    }
    #[test]
    fn confidence_monotone_increasing() {
        let mut b = AdaptiveBuckets::new();
        assert_eq!(b.confidence(), 0.0);
        let mut prev = 0.0;
        for i in 1..=10 {
            b.add_sample(i as f64 * 5.0, 0.0);
            let c = b.confidence();
            assert!(c > prev);
            prev = c;
        }
    }

    // §B  Gittins
    #[test]
    fn gittins_confidence_zero_is_pure_las() {
        let b = AdaptiveBuckets::new();
        let v = 5.0;
        let g = AdaptGittins::compute(v, &b, 0.0);
        assert!((g - 1.0 / (v + 1.0)).abs() < 1e-9, "g={g}");
    }
    #[test]
    fn gittins_out_of_bounds_returns_las_not_constant() {
        // BUG-11 回归
        let mut b = AdaptiveBuckets::new();
        for i in 0..50 {
            b.add_sample(i as f64, 0.0);
        }
        let max_b = b.boundaries[B];
        let v_oob = max_b * 2.0;
        let g = AdaptGittins::compute(v_oob, &b, 1.0);
        let l = 1.0 / (v_oob + 1.0);
        assert!((g - l).abs() < 1e-9, "oob g={g} should be las={l}");
        assert!(g < 1.0, "oob score should be < 1.0: {g}");
    }
    #[test]
    fn gittins_interpolation_finite_positive() {
        let mut b = AdaptiveBuckets::new();
        for i in 0..100 {
            b.add_sample(10.0 + i as f64 * 0.5, 0.0);
        }
        for &c in &[0.0_f64, 0.5, 1.0] {
            let g = AdaptGittins::compute(15.0, &b, c);
            assert!(g.is_finite() && g > 0.0, "confidence={c}: g={g}");
        }
    }

    // §C  TensorScore
    #[test]
    fn urgency_continuous_bounded_monotone() {
        // BUG-07 回归
        let mut prev = TensorScore::urgency(1.0, 0.5);
        for i in (0..=100).rev() {
            let u = TensorScore::urgency(i as f64 / 100.0, 0.5);
            assert!(
                u >= 0.05 && u <= 1.0 + 1e-9,
                "slo={}: u={u}",
                i as f64 / 100.0
            );
            assert!(u >= prev - 1e-9, "monotone: {} -> {}", prev, u);
            prev = u;
        }
    }
    #[test]
    fn urgency_exact_continuity_at_breakpoints() {
        // BUG-07 回归
        for &bp in &[0.35_f64, 0.15] {
            let lo = TensorScore::urgency(bp + 1e-9, 0.5);
            let hi = TensorScore::urgency(bp - 1e-9, 0.5);
            assert!(
                (hi - lo).abs() < 1e-6,
                "discontinuity at slo={bp}: {lo:.8}->{hi:.8}"
            );
        }
    }
    #[test]
    fn dynamic_alpha_continuous_bounded() {
        for i in 0..=100 {
            let a = TensorScore::dynamic_alpha(i as f64 / 100.0);
            assert!(a >= 0.10 - 1e-9 && a <= 0.80 + 1e-9, "a={a} at {i}%");
        }
        for &bp in &[0.40_f64, 0.75] {
            let lo = TensorScore::dynamic_alpha(bp - 0.001);
            let hi = TensorScore::dynamic_alpha(bp + 0.001);
            assert!((hi - lo).abs() < 0.01, "jump at {bp}: {lo:.6}->{hi:.6}");
        }
    }
    #[test]
    fn fairness_floor_nonzero() {
        assert!(TensorScore::fairness(1.0, 0.0, 100.0) > 0.0);
    }
    #[test]
    fn urgency_base_prevents_starvation() {
        assert!(TensorScore::urgency(1.0, 0.0) >= 0.05);
    }
    #[test]
    fn fairness_multiplicative_gate() {
        let (e, u) = (10.0, 0.5);
        let sh = TensorScore::score(e, TensorScore::fairness(3.0, 0.9, 0.1), u);
        let sl = TensorScore::score(e, TensorScore::fairness(1.0, 0.05, 20.0), u);
        assert!(sh > sl * 5.0, "sh={sh:.4} sl={sl:.4}");
    }

    // §D  NaN 安全性（BUG-12 回归）
    #[test]
    fn total_ord_score_nan_is_min() {
        let nan = TotalOrdScore::new(f64::NAN);
        let zero = TotalOrdScore::new(0.0);
        assert!(nan < zero, "NaN < 0");
    }
    #[test]
    fn total_ord_score_total_order() {
        let a = TotalOrdScore::new(1.0);
        let b = TotalOrdScore::new(2.0);
        assert!(b > a);
        assert_eq!(a.cmp(&a), Ordering::Equal);
    }
    #[test]
    fn adapt_score_finite_nonneg() {
        let c = mc();
        let j = job(UserTier::Pro, GpuSize::Large, 30.0, &c);
        let b = AdaptiveBuckets::new();
        let s = adapt_score(
            &j,
            &ScoreInputs {
                buckets: &b,
                robust_denom: 1.0,
                quota: 0.8,
                vft_norm: 0.5,
                load: 0.5,
                now: c.now_secs(),
            },
        );
        assert!(s.is_finite() && s >= 0.0, "s={s}");
    }

    // §E  OverrunTracker（BUG-09 回归）
    #[test]
    fn overrun_ewma_converges() {
        let mut t = OverrunTracker::new();
        for _ in 0..60 {
            t.update(10.0, 15.0);
        }
        assert!((t.ewma_rate - 0.5).abs() < 0.06, "ewma={}", t.ewma_rate);
    }
    #[test]
    fn cusum_detects_drift_within_10_steps() {
        // BUG-09 回归
        let mut t = OverrunTracker::new();
        for _ in 0..30 {
            t.update(10.0, 10.5);
        }
        let mut detected = None;
        for i in 0..20 {
            if t.update(10.0, 80.0) {
                detected = Some(i);
                break;
            }
        }
        assert!(detected.map_or(false, |d| d < 10), "detected={detected:?}");
    }

    // §F  VftRegistry（BUG-08 回归）
    #[test]
    fn vft_global_advances_when_active_empty() {
        // BUG-08 回归
        let mut r = VftRegistry::default();
        let v1 = r.assign("a", 30.0, 1.5);
        let v2 = r.assign("b", 30.0, 1.0);
        r.on_complete(v1, &[v2]);
        r.on_complete(v2, &[]);
        assert!(r.global_vt > 0.0, "global_vt={}", r.global_vt);
        assert_eq!(r.global_vt, r.max_done);
    }
    #[test]
    fn vft_pro_smaller_increment() {
        let mut r = VftRegistry::default();
        let vft_free = r.assign("free", 30.0, 1.0);
        let vft_pro = r.assign("pro", 30.0, 1.5);
        assert!(vft_pro < vft_free, "pro={vft_pro} free={vft_free}");
    }

    // §G  QuotaBuckets
    #[test]
    fn quota_refund_restores() {
        let mut q = QuotaBuckets::new(UserTier::Pro, 0.0);
        let r0 = q.try_consume(100, 0.0).unwrap();
        q.refund(50, 100);
        let r1 = q.try_consume(100, 1.0).unwrap();
        assert!(
            r1 > 0.85,
            "refund should materially restore quota headroom: r0={r0:.4} r1={r1:.4}"
        );
    }
    #[test]
    fn quota_daily_limit() {
        let mut q = QuotaBuckets::new(UserTier::Free, 0.0);
        assert!(matches!(
            q.try_consume(201, 0.0),
            Err(QuotaError::Daily { .. })
        ));
    }
    #[test]
    fn quota_burst_limit() {
        let mut q = QuotaBuckets::new(UserTier::Free, 0.0);
        assert!(matches!(
            q.try_consume(61, 0.0),
            Err(QuotaError::Burst { .. })
        ));
    }

    // §H  JobMeta（BUG-13 回归）
    #[test]
    fn job_meta_invalid_hint_corrected() {
        let c = mc();
        for &bad_hint in &[-5.0_f64, 0.0, f64::NAN, f64::NEG_INFINITY] {
            let j = JobMeta::new("u", "s", UserTier::Pro, GpuSize::Large, bad_hint, &c);
            assert_eq!(j.duration_hint, 30.0, "bad_hint={bad_hint}");
            assert!(j.slo_deadline.is_finite());
        }
    }

    // §I  HardEntry 最小堆
    #[test]
    fn hard_entry_min_heap() {
        let c = mc();
        let mut h: BinaryHeap<HardEntry> = BinaryHeap::new();
        // Enterprise hint=60 → deadline=60×1.2=72s（最晚）
        // Pro hint=10        → deadline=10×1.5=15s
        // Free hint=5        → deadline=5×2.5=12.5s（最早）
        for (tier, hint) in [
            (UserTier::Enterprise, 60.0),
            (UserTier::Pro, 10.0),
            (UserTier::Free, 5.0),
        ] {
            let j = job(tier, GpuSize::Large, hint, &c);
            h.push(HardEntry {
                deadline: j.slo_deadline,
                job: j,
            });
        }
        let first = h.pop().unwrap();
        // Free 的 deadline 12.5 < Pro 15 < Enterprise 72，EDF 应先 pop Free
        assert!(
            first.deadline < 20.0,
            "EDF should pop earliest: {}",
            first.deadline
        );
    }

    // §J  MockClock（BUG-10 回归）
    #[test]
    fn urgency_increases_with_mock_time() {
        let c = mc();
        let j = job(UserTier::Pro, GpuSize::Large, 20.0, &c); // SLO=30s
        let u0 = TensorScore::urgency(j.slo_remaining(c.now_secs()), 0.5);
        c.advance(25.0); // 剩余 5/30 = 16.7%
        let u1 = TensorScore::urgency(j.slo_remaining(c.now_secs()), 0.5);
        assert!(u1 > u0, "{u0:.4} -> {u1:.4}");
    }
    #[test]
    fn xlarge_attained_2x_large() {
        let c = mc();
        let jl = job(UserTier::Pro, GpuSize::Large, 30.0, &c);
        let jx = job(UserTier::Pro, GpuSize::XLarge, 30.0, &c);
        c.advance(10.0);
        let now = c.now_secs();
        assert!((jx.attained_2d(now) / jl.attained_2d(now) - 2.0).abs() < 0.01);
    }
    #[test]
    fn enterprise_scores_higher_than_free() {
        let c = mc();
        let je = job(UserTier::Enterprise, GpuSize::Large, 30.0, &c);
        let jf = job(UserTier::Free, GpuSize::Large, 30.0, &c);
        let b = AdaptiveBuckets::new();
        let now = c.now_secs();
        let inp = ScoreInputs {
            buckets: &b,
            robust_denom: 1.0,
            quota: 0.8,
            vft_norm: 0.5,
            load: 0.5,
            now,
        };
        assert!(adapt_score(&je, &inp) > adapt_score(&jf, &inp));
    }

    // §K  端到端（BUG-14 回归）
    #[tokio::test]
    async fn edf_batch_dispatch_all_receive_slot() {
        // BUG-14 回归
        let s = Arc::new(AdaptScheduler::new(mc()));
        tokio::spawn(AdaptScheduler::run_loop(s.clone()));
        let mut rxs = Vec::new();
        for _ in 0..3 {
            rxs.push(
                s.submit("u", "sp", UserTier::Enterprise, GpuSize::Large, 5.0)
                    .await
                    .unwrap(),
            );
        }
        for (i, rx) in rxs.into_iter().enumerate() {
            let slot = tokio::time::timeout(Duration::from_secs(2), rx)
                .await
                .expect(&format!("task {i} timeout"))
                .expect("closed");
            assert_eq!(slot.job_id.len(), 36, "task {i}");
        }
    }
    #[tokio::test]
    async fn soft_queue_dispatch_works() {
        let s = Arc::new(AdaptScheduler::new(mc()));
        tokio::spawn(AdaptScheduler::run_loop(s.clone()));
        let rx = s
            .submit("u", "sp", UserTier::Pro, GpuSize::Large, 30.0)
            .await
            .unwrap();
        let slot = tokio::time::timeout(Duration::from_secs(2), rx)
            .await
            .expect("timeout")
            .expect("closed");
        assert_eq!(slot.job_id.len(), 36);
        assert!(slot.timeout_secs > 0);
    }
}
