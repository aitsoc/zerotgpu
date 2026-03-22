# ADAPT — Adaptive Dual-Axis Priority Tensor Scheduler
## 原创算法设计规范 v1.0

---

## 一、算法命名与定位

**ADAPT**：Adaptive Dual-Axis Priority Tensor Scheduler

- **Adaptive**：两处自适应（动态 α + Per-space 自适应桶），非固定参数
- **Dual-Axis**：2D 服务量（GPU资源 × 时间），继承 Tiresias 2DAS 框架
- **Priority Tensor**：优先级表示为三维张量积，非加权求和

---

## 二、历代算法缺陷的完整继承与解决

| 版本 | 缺陷 | ADAPT 的解决方案 |
|------|------|----------------|
| v1 MLFQ | 抢占成本失控，无理论保证 | 用 Confidence-weighted Gittins 替代，有理论下界 |
| v2 Gittins | 只优化均值，P99 无保证 | U 维（紧迫性）内含 SLO 保护，临近 deadline 强制 EDF |
| v2 Gittins | 公平性无有限上界 | F 维内含 VFT 软约束，有可证明的等待时间上界 |
| v2 Gittins | LogNormal 先验过于简单 | Per-space 自适应桶，无需假设分布族 |
| v3 固定 α | 高低负载都是次优 | 动态 α：负载感知，三段分段线性映射 |
| v4 硬切换 | CUSUM 触发时 Gittins→LAS 跳变 | Confidence-weighted 连续插值，无跳变 |
| v4 全局桶 | 对长尾/短尾 space 同时失准 | Per-space 自适应桶，每个 space 独立维护桶边界 |

---

## 三、四个原创创新点

### 创新 1：动态 α（负载感知双目标权重）

所有历代方案的 α（效率 vs 尾延迟的权重比）都是固定常数。

**问题**：
- 系统空闲时（MIG 利用率 20%），固定 α=0.65 的尾延迟项是多余的
  → 浪费"提升均值吞吐"的机会
- 系统繁忙时（MIG 利用率 90%），固定 α=0.65 对 P99 保护不足
  → 长等待任务被反复推后

**ADAPT 解法**：
```
urgency_weight(load) = 动态 α：

  load < 0.40  → α ∈ [0.10, 0.20]   均值优化模式，几乎忽略紧迫性
  load ∈[0.40, 0.75] → α ∈ [0.20, 0.60]   均衡模式
  load > 0.75  → α ∈ [0.60, 0.80]   P99 保护模式

数学性质：
  - α 关于 load 单调递增（负载越高越保护 P99）
  - α 上界 0.80（不让 P99 完全主导，保留 20% 的效率空间）
  - 分段线性，O(1) 计算，无额外参数需要调优
```

### 创新 2：Per-space 自适应桶

Tiresias/SageSched/v4 都使用全局统一的桶边界（B=20 分位数桶）。

**问题**：
```
视频生成 space：P50=40s, P95=90s  → 桶边界应集中在 [20, 100] 
文本分类 space：P50=3s,  P95=8s   → 桶边界应集中在 [1, 12]

全局桶：用全集群数据的分位数作为桶边界
  → 对视频生成 space，低值桶边界太密集（浪费分辨率）
  → 对文本分类 space，高值桶边界太密集（同上）
  → 两者都只能用到有效桶数的 1/3～1/5
```

**ADAPT 解法**：
```
每个 space_id 维护独立的桶边界:
  boundaries_i = empirical_quantiles(history_i, 21 分位点)

桶自适应更新策略:
  · 每 50 个新样本重建一次（增量更新，O(n log n)）
  · 滑动窗口 500 个样本（对模型更新后的分布漂移自适应）
  · 冷启动：均匀桶（等价于无信息先验）

数学效果:
  - 每个 space 都用满了 20 个桶的精度
  - 分布发生漂移时（CUSUM 触发），桶自动重建
  - 不需要假设任何分布族（LogNormal/Weibull/Pareto 等）
```

### 创新 3：Tensor Score（乘法优先级）

历代方案（v2–v4）都使用加权和：
```
Priority = α × Efficiency + (1-α) × Fairness + β × Urgency
```

**加权和的根本缺陷**：
```
场景: Efficiency=100（极高效率），Fairness=0.01（严重违反公平）
→ 加权和优先级 ≈ 0.65×100 + 0.35×0.01 + ... ≈ 65（仍然很高）
→ 公平性约束被 Efficiency 完全掩盖，无法触发保护
```

**ADAPT 解法**：
```
Score = E × F × U （张量积/乘法组合）

E = Confidence-weighted 2D-Gittins（效率）
F = tier_weight × quota_health × vft_softconstraint（公平性）
U = dynamic_alpha × slo_urgency + base（紧迫性）

乘法性质:
  - 任一维度接近 0 → 整体 Score 接近 0（门控效果）
  - F=0.01 时：即使 E=100，U=1，Score = 100 × 0.01 × 1 = 1（被压制）
  - 等价于"所有约束必须同时满足"，而非"高分可以弥补低分"

有限下界保证（防完全饥饿）:
  - F 的最小值 = 0.1 × 0.05 × 0.05 = 0.00025（非零）
  - U 的基础项 base = 0.05（始终非零）
  → 任何任务的 Score > 0，即使极端不公平也不会永远等待
```

### 创新 4：Confidence-weighted Gittins（连续插值）

v4 的 Gittins↔LAS 切换是二值的：CUSUM 触发 → 立刻切到 LAS。

**跳变问题**：
```
t=0: Gittins Index 计算中（基于历史先验）
t=1: CUSUM 触发（检测到 space 更新了新模型）
t=2: 立刻切换为 LAS
→ 队列中所有使用该 space 先验的任务优先级同时突变
→ 调度器在 t=2 瞬间重新排序数百个任务
→ SLA 违约风险：一些接近 deadline 的任务可能因为重排被延误
```

**ADAPT 解法**：
```
Score_cw(v) = confidence × Gittins(v) + (1 - confidence) × LAS(v)

confidence = 1 - exp(-sample_count / 30)   [0, 1]

confidence 的变化路径:
  新 space（0 个样本）: confidence=0   → 纯 LAS
  10 个样本后:          confidence≈0.28 → 28% Gittins + 72% LAS
  30 个样本后:          confidence≈0.63 → 63% Gittins + 37% LAS
  100 个样本后:         confidence≈0.96 → 96% Gittins + 4% LAS

CUSUM 触发时:
  sample_count -= 50（部分重置）
  → confidence 下降约 0.3（平滑降级，非跳变）
  → 调度器优先级曲线平滑调整，不引发大规模重排

数学性质:
  · 连续可微（相对于 sample_count）
  · 单调递增（样本越多越信任先验）
  · 退化性：high confidence → SRPT，zero confidence → LAS（两个已知最优解的凸组合）
```

---

## 四、完整优先级函数（终版）

### 4.1 软实时队列（ADAPT 主路径）

```
─── 三维 Tensor Score ──────────────────────────────────────────────────────

E(j) = Confidence-weighted 2D-Gittins
     = confidence(space_j) × Gittins_2D(attained_2d(j), buckets_j)
     + (1 - confidence(space_j)) × LAS(attained_2d(j))
     所有项除以 Robust_denominator(overrun_rate_j, λ=0.5)

F(j) = tier_weight(j) / 3.0
     × quota_remaining(j).max(0.1)
     × vft_soft_gate(vft_j, global_vt, p95_hint)

     vft_soft_gate = 1 / (1 + vft_normalized)
     vft_normalized = (vft_j - global_vt) / (p95_hint × 1.5)

U(j) = base(0.05) + dynamic_alpha(system_load) × raw_urgency(j)

     raw_urgency(j):
       slo_remaining > 0.35  → 1 - slo_remaining          （平缓）
       slo_remaining ∈[0.15, 0.35] → 0.65 + (0.35-slo) × 2  （加速）
       slo_remaining < 0.15  → 0.95 + (0.15-slo) × 0.3    （危机）

Score(j) = E(j) × F(j) × U(j)

─── 硬实时队列（EDF） ──────────────────────────────────────────────────────

触发条件: slo_remaining < 0.15，或 hint × slo_multiplier < 15s
排序: min(deadline_abs)，绝对抢占所有软实时任务

─── 降级路径（自动，非显式） ───────────────────────────────────────────────

confidence 随样本重置自动下降 → E 维平滑偏向 LAS
无硬切换，无显式"降级模式"标志位
```

### 4.2 attained_2d 定义

```
attained_2d(j) = gpu_weight(size_j) × elapsed_secs(j)

  GpuSize::Large  → gpu_weight = 1.0
  GpuSize::XLarge → gpu_weight = 2.0

效果: xlarge 任务的 attained_2d 以 2× 速度增长
  → 相同真实时间下，xlarge 比 large 优先级下降更快
  → 防止 xlarge 任务因占用更多资源而系统性霸占队列
  → 与配额 2× 消耗模型自洽
```

---

## 五、算法属性证明摘要

### 5.1 无饥饿性

任意任务 j，其 Score(j) ≥ E_min × F_min × U_min > 0

其中:
- E_min > 0（LAS 在 attained_2d 有限时 > 0）
- F_min = (1/3) × 0.1 × 0.05 = 0.00167（有限下界）
- U_min = 0.05（基础项保证）

因此任意任务最终都会被调度（有限等待时间）。

### 5.2 SLO 保证

当 slo_remaining < 0.15 时，任务强制移入 EDF 队列。
EDF 在 M/G/k 中满足可行调度时 100% 满足 SLO。

当系统过载（无法满足所有 SLO）时，EDF 队列满足尽可能多的高优先级 SLO
（Enterprise 先于 Pro 先于 Free，因为 SLO_multiplier 更小 → deadline 更早）。

### 5.3 效率下界

当所有 confidence = 1.0（稳定 space，足够历史数据）时：
E 维 = Robust_2D-Gittins = 2D-Gittins / Robust_denominator

2D-Gittins 在 M/G/k 的离散桶近似下是均值 JCT 的实验最优解（Tiresias 2019）。
F × U 的乘法项相当于对任务大小添加了权重，
这与 Weighted-SRPT（多租户加权）的效果等价。

### 5.4 公平性上界（VFT 保证）

任意 Free 用户的最大等待时间 ≤ 理想等待 × (1 + SLACK × W_Enterprise/W_Free)
= 理想等待 × (1 + 1.5 × 3) = 5.5×

这是一个有限确定性上界，继承自 VFT 的设计（Justitia 2025）。

---

## 六、与全局方案的对比矩阵

| 维度 | FCFS | Skip-Join MLFQ | 2D-Gittins (v4) | **ADAPT (本算法)** |
|------|------|---------------|-----------------|-------------------|
| 均值延迟 | 基准 | 2-18× 优 | 接近最优 | **接近最优** |
| P99 延迟 | 差 | 中 | 中（固定α） | **好（动态α）** |
| 公平性保证 | 好 | 中 | 有上界（VFT） | **有上界（VFT×Tensor）** |
| 鲁棒性 | 好 | 中 | Robust修正 | **Robust修正+连续降级** |
| 分布假设 | 无 | 无 | 全局桶（隐含均匀） | **Per-space自适应桶** |
| 参数敏感性 | 低 | 高（队列数/时间片） | 中（固定α,λ） | **低（α自适应，桶自适应）** |
| ZeroGPU适配 | 可用 | 错误工具 | 天然契合 | **天然契合+专门优化** |
| 理论依据 | 无 | 经验 | Gittins+Robust+VFT | **以上全部+动态α+张量积** |

---

## 七、关键参数一览

| 参数 | 值 | 含义 | 敏感性 |
|------|-----|------|--------|
| NUM_BUCKETS | 20 | Gittins 桶数 | 低（10-30均可） |
| confidence_decay | 30 | e-folding 样本数 | 中 |
| lambda (Robust) | 0.5 | Robust 修正强度 | 低 |
| alpha_low | 0.10 | 空闲时紧迫性权重 | 低 |
| alpha_high | 0.80 | 繁忙时紧迫性权重 | 中 |
| load_threshold_low | 0.40 | 动态α分段点 | 低 |
| load_threshold_high | 0.75 | 动态α分段点 | 低 |
| edf_trigger | 0.15 | SLO残余触发EDF | 中 |
| urgency_base | 0.05 | 防饥饿基础项 | 低 |
| vft_slack | 1.5 | VFT 软约束宽松度 | 中 |
| max_bucket_samples | 500 | 自适应桶滑动窗口 | 低 |
| cusum_k | 0.5 | CUSUM 漂移检测灵敏度 | 中 |
| cusum_h | 5.0 | CUSUM 触发阈值 | 中 |
```
