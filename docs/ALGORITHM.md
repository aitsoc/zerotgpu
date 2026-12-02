# ADAPT — Adaptive Dual-Axis Priority Tensor Scheduler
## Original Algorithm Design Specification v1.0

---

## 1. Algorithm Naming and Positioning

**ADAPT**: Adaptive Dual-Axis Priority Tensor Scheduler

- **Adaptive**: Two adaptive mechanisms (dynamic α + Per-space adaptive buckets), not fixed parameters
- **Dual-Axis**: 2D service volume (GPU resources × time), inheriting Tiresias 2DAS framework
- **Priority Tensor**: Priority represented as 3D tensor product, not weighted sum

---

## 2. Complete Inheritance and Resolution of Historical Algorithm Defects

| Version | Defect | ADAPT's Solution |
|------|------|----------------|
| v1 MLFQ | Preemption cost out of control, no theoretical guarantee | Replaced with Confidence-weighted Gittins, has theoretical lower bound |
| v2 Gittins | Only optimizes mean, no P99 guarantee | U dimension (urgency) includes SLO protection, forces EDF near deadline |
| v2 Gittins | Fairness has no finite upper bound | F dimension includes VFT soft constraint, has provable waiting time upper bound |
| v2 Gittins | LogNormal prior too simple | Per-space adaptive buckets, no need to assume distribution family |
| v3 Fixed α | Suboptimal under both high and low load | Dynamic α: load-aware, three-segment piecewise linear mapping |
| v4 Hard switching | Gittins→LAS jump when CUSUM triggers | Confidence-weighted continuous interpolation, no jump |
| v4 Global buckets | Simultaneously inaccurate for long-tail/short-tail spaces | Per-space adaptive buckets, each space maintains bucket boundaries independently |

---

## 3. Four Original Innovations

### Innovation 1: Dynamic α (Load-Aware Dual-Objective Weight)

All historical versions' α (efficiency vs. tail latency weight ratio) are fixed constants.

**Problem**:
- When system is idle (MIG utilization 20%), the fixed α=0.65 tail latency term is redundant
  → Wastes opportunity to "improve mean throughput"
- When system is busy (MIG utilization 90%), fixed α=0.65 provides insufficient P99 protection
  → Long-waiting tasks are repeatedly deferred

**ADAPT Solution**:
```
urgency_weight(load) = dynamic α:

  load < 0.40  → α ∈ [0.10, 0.20]   Mean optimization mode, almost ignores urgency
  load ∈[0.40, 0.75] → α ∈ [0.20, 0.60]   Balanced mode
  load > 0.75  → α ∈ [0.60, 0.80]   P99 protection mode

Mathematical properties:
  - α monotonically increases with load (higher load → more P99 protection)
  - α upper bound 0.80 (prevents P99 from completely dominating, retains 20% efficiency space)
  - Piecewise linear, O(1) computation, no additional parameters to tune
```

### Innovation 2: Per-Space Adaptive Buckets

Tiresias/SageSched/v4 all use globally unified bucket boundaries (B=20 quantile buckets).

**Problem**:
```
Video generation space: P50=40s, P95=90s  → Bucket boundaries should concentrate in [20, 100]
Text classification space: P50=3s,  P95=8s   → Bucket boundaries should concentrate in [1, 12]

Global buckets: use cluster-wide data quantiles as bucket boundaries
  → For video generation space, low-value bucket boundaries too dense (wastes resolution)
  → For text classification space, high-value bucket boundaries too dense (same issue)
  → Both can only use 1/3 to 1/5 of effective bucket count
```

**ADAPT Solution**:
```
Each space_id maintains independent bucket boundaries:
  boundaries_i = empirical_quantiles(history_i, 21 quantile points)

Bucket adaptive update strategy:
  · Rebuild every 50 new samples (incremental update, O(n log n))
  · Sliding window of 500 samples (adaptive to distribution drift after model updates)
  · Cold start: uniform buckets (equivalent to uninformative prior)

Mathematical effect:
  - Each space uses full precision of 20 buckets
  - When distribution drifts (CUSUM triggers), buckets automatically rebuild
  - No need to assume any distribution family (LogNormal/Weibull/Pareto, etc.)
```

### Innovation 3: Tensor Score (Multiplicative Priority)

Historical versions (v2–v4) all use weighted sum:
```
Priority = α × Efficiency + (1-α) × Fairness + β × Urgency
```

**Fundamental Defect of Weighted Sum**:
```
Scenario: Efficiency=100 (extremely high efficiency), Fairness=0.01 (severely violates fairness)
→ Weighted sum priority ≈ 0.65×100 + 0.35×0.01 + ... ≈ 65 (still very high)
→ Fairness constraint completely masked by Efficiency, cannot trigger protection
```

**ADAPT Solution**:
```
Score = E × F × U (tensor product / multiplicative combination)

E = Confidence-weighted 2D-Gittins (efficiency)
F = tier_weight × quota_health × vft_softconstraint (fairness)
U = dynamic_alpha × slo_urgency + base (urgency)

Multiplicative properties:
  - Any dimension approaches 0 → overall Score approaches 0 (gating effect)
  - When F=0.01: even if E=100, U=1, Score = 100 × 0.01 × 1 = 1 (suppressed)
  - Equivalent to "all constraints must be satisfied simultaneously", rather than "high scores can compensate low scores"

Finite lower bound guarantee (prevents complete starvation):
  - For the Free tier (`base_weight = 1.0`), F minimum value = (1/3) × 0.05 × 0.05 ≈ 0.000833, with an overall floor of 1e-4
  - U base term = 0.05 (always non-zero)
  → Any task's Score > 0, even extreme unfairness won't cause infinite waiting
```

### Innovation 4: Confidence-weighted Gittins (Continuous Interpolation)

v4's Gittins↔LAS switching is binary: CUSUM triggers → immediately switches to LAS.

**Jump Problem**:
```
t=0: Gittins Index computation in progress (based on historical prior)
t=1: CUSUM triggers (detects space updated to new model)
t=2: Immediately switches to LAS
→ All tasks using this space prior simultaneously mutate priority in queue
→ Scheduler reorders hundreds of tasks at t=2 instant
→ SLA violation risk: some near-deadline tasks may be delayed due to reordering
```

**ADAPT Solution**:
```
Score_cw(v) = confidence × Gittins(v) + (1 - confidence) × LAS(v)

confidence = 1 - exp(-sample_count / 30)   [0, 1]

confidence evolution path:
  New space (0 samples): confidence=0   → Pure LAS
  After 10 samples:      confidence≈0.28 → 28% Gittins + 72% LAS
  After 30 samples:      confidence≈0.63 → 63% Gittins + 37% LAS
  After 100 samples:     confidence≈0.96 → 96% Gittins + 4% LAS

When CUSUM triggers:
  sample_count -= 50 (partial reset)
  → confidence decreases by about 0.3 (smooth degradation, not jump)
  → Scheduler priority curve adjusts smoothly, doesn't trigger large-scale reordering

Mathematical properties:
  · Continuous and differentiable (with respect to sample_count)
  · Monotonically increasing (more samples → more trust in prior)
  · Degeneracy: high confidence → SRPT, zero confidence → LAS (convex combination of two known optimal solutions)
```

---

## 4. Complete Priority Function (Final Version)

### 4.1 Soft Real-time Queue (ADAPT Main Path)

```
─── 3D Tensor Score ──────────────────────────────────────────────────────

E(j) = Confidence-weighted 2D-Gittins
     = confidence(space_j) × Gittins_2D(attained_2d(j), buckets_j)
     + (1 - confidence(space_j)) × LAS(attained_2d(j))
     All terms divided by Robust_denominator(overrun_rate_j, λ=0.5)

F(j) = tier_weight(j) / 3.0
     × quota_remaining(j).clamp(0.05, 1.0)
     × vft_soft_gate(vft_j, global_vt, p95_hint)

     vft_soft_gate = 1 / (1 + vft_normalized)
     vft_normalized = (vft_j - global_vt) / (p95_hint × 1.5)

U(j) = base(0.05) + dynamic_alpha(system_load) × raw_urgency(j)

     raw_urgency(j), clamped to [0, 1]:
       slo_remaining >= 0.35  → 1 - slo_remaining            (gentle slope)
       slo_remaining ∈[0.15, 0.35) → 0.65 + (0.35-slo)       (acceleration)
       slo_remaining < 0.15  → 0.85 + (0.15-slo)             (crisis)

Score(j) = E(j) × F(j) × U(j)

─── Hard Real-time Queue (EDF) ──────────────────────────────────────────────────────

Trigger condition: slo_remaining < 0.15, or hint × slo_multiplier < 15s
Ordering: min(deadline_abs), absolutely preempts all soft real-time tasks

─── Degradation Path (Automatic, Non-explicit) ───────────────────────────────────────

confidence automatically decreases with sample reset → E dimension smoothly biases toward LAS
No hard switching, no explicit "degradation mode" flag
```

### 4.2 attained_2d Definition

```
attained_2d(j) = gpu_weight(size_j) × elapsed_secs(j)

  GpuSize::Large  → gpu_weight = 1.0
  GpuSize::XLarge → gpu_weight = 2.0

Effect: xlarge tasks' attained_2d grows at 2× rate
  → Under same real time, xlarge priority decreases faster than large
  → Prevents xlarge tasks from systematically dominating queue due to consuming more resources
  → Self-consistent with quota 2× consumption model
```

---

## 5. Algorithm Property Proofs Summary

### 5.1 Starvation Freedom

For any task j, its Score(j) ≥ E_min × F_min × U_min > 0

Where:
- E_min > 0 (LAS > 0 when attained_2d is finite)
- F_min = (1/3) × 0.05 × 0.05 ≈ 0.000833 (finite lower bound; overall floor 1e-4)
- U_min = 0.05 (base term guarantee)

Therefore any task will eventually be scheduled (finite waiting time).

### 5.2 SLO Guarantee

When slo_remaining < 0.15, tasks are forcibly moved to EDF queue.
EDF in M/G/k satisfies 100% SLO when feasible scheduling exists.

When system is overloaded (cannot satisfy all SLOs), EDF queue satisfies as many high-priority SLOs as possible
(Enterprise before Pro before Free, because smaller SLO_multiplier → earlier deadline).

### 5.3 Efficiency Lower Bound

When all confidence = 1.0 (stable space, sufficient historical data):
E dimension = Robust_2D-Gittins = 2D-Gittins / Robust_denominator

2D-Gittins under discrete bucket approximation in M/G/k is experimentally optimal for mean JCT (Tiresias 2019).
F × U multiplicative term is equivalent to adding weights to task sizes,
which is equivalent to Weighted-SRPT (multi-tenant weighting) effect.

### 5.4 Fairness Upper Bound (VFT Guarantee)

Any Free user's maximum waiting time ≤ ideal waiting × (1 + SLACK × W_Enterprise/W_Free)
= ideal waiting × (1 + 1.5 × 3) = 5.5×

This is a finite deterministic upper bound, inherited from VFT design (Justitia 2025).

---

## 6. Comparison Matrix with Global Solutions

| Dimension | FCFS | Skip-Join MLFQ | 2D-Gittins (v4) | **ADAPT (This Algorithm)** |
|------|------|---------------|-----------------|-------------------|
| Mean Latency | Baseline | 2-18× Better | Near Optimal | **Near Optimal** |
| P99 Latency | Poor | Medium | Medium (fixed α) | **Good (dynamic α)** |
| Fairness Guarantee | Good | Medium | Has upper bound (VFT) | **Has upper bound (VFT×Tensor)** |
| Robustness | Good | Medium | Robust correction | **Robust correction + continuous degradation** |
| Distribution Assumption | None | None | Global buckets (implicit uniform) | **Per-space adaptive buckets** |
| Parameter Sensitivity | Low | High (#queues/time slices) | Medium (fixed α,λ) | **Low (α adaptive, buckets adaptive)** |
| ZeroGPU Fit | Usable | Wrong tool | Natural fit | **Natural fit + specialized optimization** |
| Theoretical Basis | None | Empirical | Gittins+Robust+VFT | **All above + dynamic α + tensor product** |

---

## 7. Key Parameters Summary

| Parameter | Value | Meaning | Sensitivity |
|------|-----|------|--------|
| NUM_BUCKETS | 20 | Gittins bucket count | Low (10-30 all work) |
| confidence_decay | 30 | e-folding sample count | Medium |
| lambda (Robust) | 0.5 | Robust correction strength | Low |
| alpha_low | 0.10 | Urgency weight when idle | Low |
| alpha_high | 0.80 | Urgency weight when busy | Medium |
| load_threshold_low | 0.40 | Dynamic α segmentation point | Low |
| load_threshold_high | 0.75 | Dynamic α segmentation point | Low |
| edf_trigger | 0.15 | SLO remaining triggers EDF | Medium |
| urgency_base | 0.05 | Anti-starvation base term | Low |
| vft_slack | 1.5 | VFT soft constraint slack | Medium |
| max_bucket_samples | 500 | Adaptive bucket sliding window | Low |
| cusum_k | 0.5 | CUSUM drift detection sensitivity | Medium |
| cusum_h | 5.0 | CUSUM trigger threshold | Medium |
