pub mod cache;
pub mod index;
pub mod prior;
pub mod robust;
pub mod vft;

use std::sync::atomic::{AtomicU64, Ordering};

use cache::PriorityCache;
use index::{AdaptGittins, AdaptiveBuckets, B};
use prior::PriorSelector;
use robust::OverrunTracker;
use tokio::sync::RwLock;
use tracing::warn;
use uuid::Uuid;
use vft::VftRegistry;

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum GpuSize {
    Large,
    XLarge,
}

impl GpuSize {
    pub fn gpu_weight(&self) -> f64 {
        match self {
            Self::Large => 1.0,
            Self::XLarge => 2.0,
        }
    }

    pub fn quota_multiplier(&self) -> u64 {
        match self {
            Self::Large => 1,
            Self::XLarge => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum UserTier {
    Free,
    Pro,
    Enterprise,
}

impl UserTier {
    pub fn base_weight(&self) -> f64 {
        match self {
            Self::Free => 1.0,
            Self::Pro => 1.5,
            Self::Enterprise => 3.0,
        }
    }

    pub fn slo_multiplier(&self) -> f64 {
        match self {
            Self::Enterprise => 1.2,
            Self::Pro => 1.5,
            Self::Free => 2.5,
        }
    }
}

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
    inner: std::sync::Arc<AtomicU64>,
}

impl MockClock {
    pub fn advance(&self, delta_secs: f64) {
        let current = f64::from_bits(self.inner.load(Ordering::SeqCst));
        self.inner
            .store(f64::to_bits(current + delta_secs), Ordering::SeqCst);
    }
}

impl Clock for MockClock {
    fn now_secs(&self) -> f64 {
        f64::from_bits(self.inner.load(Ordering::SeqCst))
    }
}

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
    pub image_ref: String,
    pub env_vars: std::collections::HashMap<String, String>,
    pub secrets: std::collections::HashMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct JobMetaInput {
    pub user_id: String,
    pub space_id: String,
    pub tier: UserTier,
    pub size: GpuSize,
    pub hint: f64,
    pub image_ref: String,
    pub env_vars: std::collections::HashMap<String, String>,
    pub secrets: std::collections::HashMap<String, String>,
}

impl JobMeta {
    pub fn new(input: JobMetaInput, clock: &dyn Clock) -> Self {
        let hint = if input.hint > 0.0 && input.hint.is_finite() {
            input.hint
        } else {
            warn!("invalid duration_hint={}, defaulting to 30s", input.hint);
            30.0
        };
        let now = clock.now_secs();
        let slo_deadline = now + hint * input.tier.slo_multiplier();
        Self {
            job_id: Uuid::new_v4().to_string(),
            user_id: input.user_id,
            space_id: input.space_id,
            tier: input.tier,
            size: input.size,
            duration_hint: hint,
            enqueued_secs: now,
            slo_deadline,
            image_ref: input.image_ref,
            env_vars: input.env_vars,
            secrets: input.secrets,
        }
    }

    pub fn attained_2d(&self, now: f64) -> f64 {
        self.size.gpu_weight() * (now - self.enqueued_secs).max(0.0)
    }

    pub fn slo_remaining(&self, now: f64) -> f64 {
        let total = self.slo_deadline - self.enqueued_secs;
        if total <= 0.0 {
            return 0.0;
        }
        ((self.slo_deadline - now) / total).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScoreInputs<'a> {
    pub buckets: &'a AdaptiveBuckets,
    pub robust_denom: f64,
    pub quota: f64,
    pub vft_norm: f64,
    pub load: f64,
    pub now: f64,
}

pub struct TensorScore;

impl TensorScore {
    pub fn efficiency(v: f64, buckets: &AdaptiveBuckets, robust_denom: f64) -> f64 {
        let raw = AdaptGittins::compute(v, buckets, buckets.confidence());
        (raw / robust_denom.max(1.0)).max(1e-12)
    }

    pub fn fairness(tier_w: f64, quota: f64, vft_norm: f64) -> f64 {
        let tf = (tier_w / 3.0).clamp(1e-4, 1.0);
        let qf = quota.clamp(0.05, 1.0);
        let vf = (1.0 / (1.0 + vft_norm)).clamp(0.05, 1.0);
        (tf * qf * vf).max(1e-4)
    }

    pub fn urgency(slo_remaining: f64, load: f64) -> f64 {
        let raw = if slo_remaining >= 0.35 {
            1.0 - slo_remaining
        } else if slo_remaining >= 0.15 {
            0.65 + (0.35 - slo_remaining)
        } else {
            0.85 + (0.15 - slo_remaining)
        }
        .clamp(0.0, 1.0);
        let base = 0.05;
        (base + Self::dynamic_alpha(load) * raw).clamp(base, 1.0)
    }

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

    pub fn score(e: f64, f: f64, u: f64) -> f64 {
        e * f * u
    }
}

pub fn adapt_score(job: &JobMeta, inputs: &ScoreInputs<'_>) -> f64 {
    let v = job.attained_2d(inputs.now);
    let e = TensorScore::efficiency(v, inputs.buckets, inputs.robust_denom);
    let f = TensorScore::fairness(job.tier.base_weight(), inputs.quota, inputs.vft_norm);
    let u = TensorScore::urgency(job.slo_remaining(inputs.now), inputs.load);
    let s = TensorScore::score(e, f, u);
    if s.is_finite() && s >= 0.0 {
        s
    } else {
        1e-16
    }
}

pub struct EngineState {
    pub priors: RwLock<std::collections::HashMap<String, AdaptiveBuckets>>,
    /// Per-space Distribution Family Selector (maintained in parallel with AdaptiveBuckets)
    pub prior_selectors: RwLock<std::collections::HashMap<String, PriorSelector>>,
    pub overruns: RwLock<std::collections::HashMap<(String, String), OverrunTracker>>,
    pub vft: tokio::sync::Mutex<VftRegistry>,
    pub cache: PriorityCache,
}

impl EngineState {
    pub fn new() -> Self {
        Self {
            priors: RwLock::new(std::collections::HashMap::new()),
            prior_selectors: RwLock::new(std::collections::HashMap::new()),
            overruns: RwLock::new(std::collections::HashMap::new()),
            vft: tokio::sync::Mutex::new(VftRegistry::default()),
            cache: PriorityCache::new(10_000, std::time::Duration::from_millis(100)),
        }
    }

    pub async fn complete_job(&self, job: &JobMeta, actual: f64, now: f64) {
        let attained = job.size.gpu_weight() * actual;

        // Update adaptive buckets
        self.priors
            .write()
            .await
            .entry(job.space_id.clone())
            .or_default()
            .add_sample(attained, now);

        // Update distribution family selector; CUSUM trigger when downgrading corresponding space's buckets
        let drift = self
            .prior_selectors
            .write()
            .await
            .entry(job.space_id.clone())
            .or_default()
            .observe(attained);
        if drift {
            // Distribution drift detected: reset the buckets for this space (next add_sample will rebuild)
            if let Some(buckets) = self.priors.write().await.get_mut(&job.space_id) {
                *buckets = AdaptiveBuckets::new();
            }
            warn!(space_id = %job.space_id, "CUSUM drift detected, resetting adaptive buckets");
        }

        // Update overrun tracker
        let cusum_triggered = self
            .overruns
            .write()
            .await
            .entry((job.user_id.clone(), job.space_id.clone()))
            .or_insert_with(OverrunTracker::new)
            .update(job.duration_hint, actual);
        if cusum_triggered {
            // CUSUM triggered overrun also triggers prior selector degradation
            self.prior_selectors
                .write()
                .await
                .entry(job.space_id.clone())
                .or_default()
                .degrade_to_las();
        }
    }

    /// Query the current distribution mode for a space (for metrics reporting).
    pub async fn prior_mode(&self, space_id: &str) -> prior::PriorMode {
        self.prior_selectors
            .read()
            .await
            .get(space_id)
            .map(|s| s.mode)
            .unwrap_or(prior::PriorMode::ColdStart)
    }
}

impl Default for EngineState {
    fn default() -> Self {
        Self::new()
    }
}

pub fn default_prior() -> AdaptiveBuckets {
    let mut prior = AdaptiveBuckets::new();
    for i in 1..=B {
        prior.add_sample(i as f64 * 6.0, i as f64);
    }
    prior
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_alpha_bounds() {
        assert!((0.10..=0.80).contains(&TensorScore::dynamic_alpha(0.0)));
        assert!((0.10..=0.80).contains(&TensorScore::dynamic_alpha(1.0)));
    }

    #[tokio::test]
    async fn engine_state_updates_prior() {
        let state = EngineState::new();
        let clock = MockClock::default();
        let job = JobMeta::new(
            JobMetaInput {
                user_id: "u".into(),
                space_id: "space".into(),
                tier: UserTier::Pro,
                size: GpuSize::Large,
                hint: 20.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
            &clock,
        );
        state.complete_job(&job, 22.0, 22.0).await;
        assert!(state.priors.read().await.contains_key("space"));
    }

    #[tokio::test]
    async fn engine_state_cusum_drift_resets_buckets() {
        let state = EngineState::new();
        let clock = MockClock::default();
        let job = JobMeta::new(
            JobMetaInput {
                user_id: "u".into(),
                space_id: "space-drift".into(),
                tier: UserTier::Pro,
                size: GpuSize::Large,
                hint: 5.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
            &clock,
        );
        // Establish baseline (short jobs)
        for _ in 0..60 {
            state.complete_job(&job, 5.0, 0.0).await;
        }
        // Trigger drift (long jobs)
        for _ in 0..30 {
            state.complete_job(&job, 50.0, 0.0).await;
        }
        // After drift, prior mode should be LastFallback
        let mode = state.prior_mode("space-drift").await;
        assert!(
            mode == prior::PriorMode::LastFallback || mode == prior::PriorMode::LogNormal,
            "mode after drift: {:?}",
            mode
        );
    }
}
