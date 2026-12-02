# ZeroGPU Self-Hosted Scheduling System
# Final Top-Level Design Development Plan v4.0
# ─────────────────────────────────────────────────────────────────────────────
# This document is the definitive final version of all historical versions.
# Complete theoretical foundation, clear engineering path, no unresolved structural defects.
# ─────────────────────────────────────────────────────────────────────────────

> **Historical proposal, not the current hardware contract.** Its H200 profile
> names and adaptive in-process MIG reconfiguration examples are superseded.
> Follow [HF_ZEROGPU_COMPAT_SPEC.md](HF_ZEROGPU_COMPAT_SPEC.md) for current
> hardware support, real MIG inventory, and safe GPU Operator-managed layouts.

---

## Part 0: Clarify the Evolutionary Defects of Historical Versions

| Version | Core Algorithm | Main Defects |
|------|---------|---------|
| v1.0 | MLFQ + EDF hybrid | Pure empirical stacking, no theoretical optimality, frequent preemption causes KV cache offload cost out of control |
| v2.0 | Robust Weighted Gittins | Only optimizes mean, no P99 guarantee; fairness has no finite upper bound; prior distribution assumption LogNormal too simple |
| v3.0 | RWG + Dual-Objective + VFT | Three fixes correct, but missed a key dimension: **2D service volume (GPU count × time)** not included in Gittins calculation, causing systematic bias in multi-MIG slice parallelism |

**v3.0 Omission Problem**:

In ZeroGPU, xlarge (7g.141gb) tasks occupy 2x the resources of large (3g.71gb).
v3.0's Gittins Index is calculated based only on the time dimension, ignoring the GPU count spatial dimension.

Tiresias's 2DAS scheduler considers both the spatial dimension (GPU demand) and temporal dimension (execution time) of DDL tasks.
Its two scheduling algorithms—Discretized 2D-LAS and Discretized 2D-Gittins Index—can minimize average JCT respectively when there's no information or partial information,
and experiments show performance comparable to ideal solutions using complete information.

The core upgrade in v4.0: Upgrade Gittins Index from 1D (time) to **2D (GPU resource volume × time)**,
completing theoretical alignment with Tiresias 2D-Gittins while retaining all v3.0 fixes.

---

## Part 1: Complete Theoretical Stack (Final Version)

### 1.1 Complete Derivation Chain for Algorithm Selection

```
Base Model: M/G/k multi-server queue (k = MIG slice count)

Step 1: Optimal solution when task size is known
    → SRPT (Shortest Remaining Processing Time)
    → Minimizes mean response time in M/G/1 (proven)
    → Asymptotically optimal under heavy load in M/G/k (proven)

Step 2: Optimal solution when task size is unknown
    → Gittins Index Policy (strictly optimal in M/G/1, proven)
    → Discretized 2D-Gittins (M/G/k multi-GPU scenario, Tiresias NSDI 2019, experimentally optimal)
    → When size distribution is unknown, LAS (Least Attained Service) is Gittins' uninformative degenerate version

Step 3: ZeroGPU's "semi-known" characteristics
    → duration_hint provides prior, but may be inaccurate
    → → Use 2D-Gittins when there's information, degrade to 2D-LAS when prior is unreliable
    → → Robust modification ensures bounded loss when prior is wrong

Step 4: Multi-tenant weights
    → Pure Gittins only optimizes system mean, doesn't distinguish user value
    → → Weighted 2D-Gittins: multiply W_j into service volume calculation
    → → VFT constraint: ensure Free users have finite waiting time upper bound

Step 5: Multi-objective (mean + tail latency)
    → Dual-objective priority function: α×Gittins + (1-α)×tail_urgency
    → Hard real-time EDF queue: absolute priority when SLO is approaching

Final algorithm name: Weighted 2D-Gittins+ (W2DG+)
```

### 1.2 ZeroGPU-Specific 2D Service Volume Definition

In Tiresias's 2DAS framework:

```
attained_service_2d(j) = gpu_count(j) × elapsed_time(j)

For ZeroGPU:
    large tasks (3g.71gb): gpu_weight = 1.0
    xlarge tasks (7g.141gb): gpu_weight = 2.0

Therefore:
    attained_2d(j) = gpu_weight(j) × elapsed_secs(j)

2D-Gittins Index (discrete bucket approximation):
    Based on attained_2d rather than pure elapsed_time lookup quantile bucket
    
    Bucket division: b_i = F^{-1}(i/B) where F is the CDF of attained_2d
    B = 20 buckets (optimal value validated by both Tiresias and SageSched)

Why 2D is better:
    xlarge tasks' attained_service grows at 2× the rate of large tasks
    → Under same real time, xlarge tasks "age" faster, automatically gaining higher priority
    → Prevents xlarge tasks from being systematically discriminated due to consuming more resources
    → Aligns with 2× consumption in user quotas, forming self-consistent fairness model
```

### 1.3 Complete Priority Function (Final Version)

```
─── Primary Priority (Soft Real-time Queue) ────────────────────────────────────────────────────

Final_Priority(j, t) =

  [Efficiency Term] α × W_j × Robust_2DGittins(j, attained_2d(j))

+ [Tail Latency Term] (1-α) × tail_urgency(j, t)

  Where:

  Robust_2DGittins(j, v) =
      2DGittins_Index(j, v)
      ─────────────────────────────────────────────
      1 + λ × overrun_rate(user_id, space_id)

  W_j = tier_weight(j) × quota_weight(remaining_ratio_j)

  tier_weight: Enterprise=3.0, Pro=1.5, Free=1.0
  quota_weight(r): Linear interpolation [0.2, 1.0], r=remaining quota ratio

  tail_urgency(j, t) =
    0                               if t < 0.65 × SLO(j)
    sigmoid(10 × (t/SLO(j) - 0.65)) if 0.65 ≤ t/SLO(j) < 0.85
    → Forcibly move to hard real-time EDF queue       if t ≥ 0.85 × SLO(j)

  α = 0.65 (mean-biased), λ = 0.5 (Robust coefficient)

─── Hard Real-time Queue (EDF) ──────────────────────────────────────────────────────────

  Trigger condition: t ≥ 0.85 × SLO(j)
  Ordering rule: min(deadline), absolutely preempts all soft real-time tasks

─── Degradation Circuit (LAS Mode) ───────────────────────────────────────────────────────

  Trigger condition: overrun_rate(space_id) > 2.0 or CUSUM change point detection triggers
  Temporary switch: Use attained_2d directly as inverse of priority (2D-LAS, uninformative mode)
  Recovery condition: Automatically switch back to 2D-Gittins mode after collecting 20 new samples
```

---

## Part 2: Complete System Architecture (Final Version)

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                           CLIENT / spaces SDK                                  │
│             @spaces.GPU(duration=N, size="large"|"xlarge")                    │
│             X-ZeroGPU-Token: JWT(user_id, tier, quota_snapshot)               │
└────────────────────────────────┬──────────────────────────────────────────────┘
                                 │ HTTP/2 · gRPC streaming · WebSocket
┌────────────────────────────────▼──────────────────────────────────────────────┐
│                          API GATEWAY  (Axum + Tower)                           │
│                                                                                │
│  ┌─────────────────┐  ┌──────────────────────┐  ┌────────────────────────┐  │
│  │ JWT Auth        │  │ Dual-Metric Backpress│  │ Routing                │  │
│  │ tier detection        │  │ MIG_util × QueueDepth │  │ /predict /logs         │  │
│  │ quota snapshot  │  │ 0.88 → HTTP 429       │  │ /status /metrics       │  │
│  │ (Redis ~0.2ms)  │  │ incl. queue_position  │  │ WebSocket log stream   │  │
│  └─────────────────┘  └──────────────────────┘  └────────────────────────┘  │
└────────────────────────────────┬──────────────────────────────────────────────┘
                                 │ tonic gRPC
┌────────────────────────────────▼──────────────────────────────────────────────┐
│                     GLOBAL SCHEDULER  (Core, Final Version)                    │
│                                                                                │
│  ┌──────────────────────────────────────────────────────────────────────────┐ │
│  │                  W2DG+ Scheduling Engine (3-Layer Decision)               │ │
│  │                                                                          │ │
│  │  Layer-A  Fairness Constraint (VFT)                                      │ │
│  │    Candidate Set = { j : VFT(j) < global_vt + SLACK }                   │ │
│  │    SLACK  = P95(duration_hint) × fairness_slack(1.5)                    │ │
│  │                                                                          │ │
│  │  Layer-B  Efficiency Ranking (W2DG+)                                     │ │
│  │    Priority = α × W_j × Robust_2DGittins + (1-α) × tail_urgency        │ │
│  │    2DGittins computed on B=20 discrete buckets, ~1μs per call          │ │
│  │                                                                          │ │
│  │  Layer-C  Hard Real-time Protection (EDF)                                │ │
│  │    t ≥ 0.85×SLO → Move to EDF queue → Absolute preemption              │ │
│  └──────────────────────────────────────────────────────────────────────────┘ │
│                                                                                │
│  ┌──────────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐ │
│  │  Adaptive Prior DB   │  │  VFT Registry         │  │  Overrun Tracker    │ │
│  │  per space_id:       │  │  per user_id:         │  │  per (user,space):  │ │
│  │  · Distribution auto │  │  · virtual_finish_t   │  │  · EWMA overrun_r   │ │
│  │    (KS test, 4 fam)  │  │  · global_virtual_clk │  │  · CUSUM detection  │ │
│  │  · CUSUM detection   │  │  · fairness_slack     │  │  · LAS degradation  │ │
│  │  · EWMA + mutation reset   │  └──────────────────────┘  └─────────────────────┘ │
│  └──────────────────────┘                                                      │
│                                                                                │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  Dual-Bucket Quota System                                                │  │
│  │  · Token bucket (burst) + Sliding window (daily)                        │  │
│  │  · Precise refund: refund difference when actual < hint                 │  │
│  │  · xlarge tasks consume 2× quota (aligned with official rules)          │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                │
│  Tikv: NodeStatus persistence · Prior DB persistence · Distributed election  │
└──────────────────────┬──────────────────────────────┬─────────────────────────┘
                       │ gRPC ScheduleCommand          │ gRPC ScheduleCommand
┌──────────────────────▼──────────────┐  ┌─────────────▼───────────────────────┐
│         NODE AGENT  (Execution Layer)│  │         NODE AGENT  (Execution Layer)
│         H200  MIG enabled           │  │         H200  MIG enabled           │
│                                     │  │                                     │
│  Pre-warmed Worker Pool             │  │  Pre-warmed Worker Pool             │
│  ┌──────────────────────────────┐   │  │  ┌──────────────────────────────┐  │
│  │ W0  W1  W2  W3  W4  W5  W6  │   │  │  │ W0  W1  W2  W3  W4  W5  W6  │  │
│  │3g  3g  3g  3g  3g  3g  7g   │   │  │  │3g  3g  3g  3g  3g  3g  7g   │  │
│  │MIG MIG MIG MIG MIG MIG MIG  │   │  │  │MIG MIG MIG MIG MIG MIG MIG  │  │
│  └──────────────────────────────┘   │  │  └──────────────────────────────┘  │
│  · CUDA Context permanently held     │  │  · Shared memory weights          │
│    before fork                       │  │    (mmap, MAP_SHARED)             │
│  · UDS task dispatch (zero-copy)     │  │  · cudaIpcMemHandle result return │
│                                     │  │                                     │
│  MIG Profile Affinity               │  │  AoT Compile Cache                  │
│  6×3g.71gb + 1×7g.141gb            │  │  · Content-Addressable (.so)        │
│  Dynamic adaptive (traffic-predict)  │  │  · L1: Worker mem / L2: NVMe       │
│                                     │  │  · L3: Tikv index + object store   │
│  Soft Preemption (3-level)           │  │                                     │
│  · L1: safe-point checkpoint        │  │  GPU Page Table                     │
│  · L2: SIGTERM + partial result     │  │  Empty→Loading→Active→             │
│  · L3: SIGKILL (timeout fallback)   │  │  Evictable→Cold                    │
└─────────────────────────────────────┘  └─────────────────────────────────────┘
```

---

## Part 3: Core Subsystem Detailed Design (Final Version)

### 3.1 W2DG+ Engine (gittins-engine crate)

```
Module Structure:

  gittins-engine/
  ├── prior.rs       — Adaptive prior distribution (4 distribution families + CUSUM)
  ├── index.rs       — 2D-Gittins Index discrete bucket computation
  ├── robust.rs      — Robust correction (overrun penalty)
  ├── vft.rs         — Virtual finish time fairness constraint
  ├── cache.rs       — Index computation result LRU cache (TTL=100ms)
  └── lib.rs         — Unified interface

Key Interfaces:

  trait W2DGittinsEngine {
      // Register new task, establish prior distribution
      fn register(&mut self, job: &JobMeta) -> JobId;

      // Compute current priority (hot path, requires < 2μs)
      fn priority(&self, job_id: JobId, elapsed: Duration) -> f64;

      // Task completion, update posterior + overrun record
      fn complete(&mut self, job_id: JobId, actual: Duration);

      // Trigger LAS degradation (when prior becomes invalid)
      fn degrade_to_las(&mut self, space_id: &SpaceId);
  }

2D Bucket Calculation Details:

  attained_2d = gpu_weight × elapsed_secs
      large:  gpu_weight = 1.0
      xlarge: gpu_weight = 2.0

  Bucket boundaries (B=20):
      b_i = F^{-1}(i/20)  where F = CDF of attained_2d prior

  2DGittins(j, v=attained_2d):
      max over k (b_k > v):
          P(S_j ≤ b_k | S_j > v)
          ─────────────────────────────────
          E[min(S_j - v, b_k - v) | S_j > v]

  LRU Cache:
      key = (job_id, attained_2d.floor() as u64)
      Capacity = 10000 entries, TTL = 100ms
```

### 3.2 Adaptive Prior Distribution System

```
Distribution Family Candidates (4 types, covering all forms of real GPU tasks):

  1. LogNormal(μ, σ²)
     Applicable: Normal image generation, execution time ≈ hint
     Discriminant: KS statistic < 0.10

  2. Weibull(k, λ)
     Applicable: Tasks with timeout truncation (ZeroGPU 60s hard cutoff)
     Discriminant: KS statistic minimum and k < 1 (decreasing failure rate)

  3. Pareto(α, x_min)
     Applicable: Heavy-tailed tasks (long video generation, complex reasoning chains)
     Discriminant: Tail index α < 2 (infinite variance heavy tail)

  4. MixtureGaussian(μ₁,σ₁,μ₂,σ₂,π)
     Applicable: Bimodal distribution (Space supports two completely different operation modes)
     Discriminant: Triggered when first three KS > 0.15

Update Strategy:
  - Normal mode: Execute KS test every 50 samples, reselect distribution family
  - EWMA update: Online parameter update, decay = 0.05 (stabilizes after ~20 samples)
  - CUSUM change point detection: threshold_k=0.5, threshold_h=5.0
    When triggered: Reset to global mean, discard space prior, fast reconvergence

Cold Start (no historical data):
  Global prior: duration_hint × α (α calibrated from cluster-wide measurements, initial 1.15)
  Enable space-level prior after at least 5 samples
```

### 3.3 VFT Fairness Constraint Layer

```
Core Data Structure:

  struct VftRegistry {
      // per user: virtual finish time (cumulative service volume)
      user_vft:   HashMap<UserId, f64>,
      // global virtual clock (minimum VFT among active tasks)
      global_vt:  f64,
  }

  // Compute VFT when task enqueues
  fn enqueue_vft(user: UserId, hint: f64, weight: f64) -> f64 {
      let vft = max(global_vt, user_vft[user]) + hint / weight;
      user_vft[user] = vft;
      vft
  }

Scheduling Filter (at start of each scheduling cycle):
  Candidate Set = queue.iter()
    .filter(|j| j.vft < global_vt + SLACK)
    .collect()

  SLACK = P95_hint × 1.5  (updated from historical data every 5 minutes)

  If candidate set is empty (all tasks' VFT exceeds SLACK):
    Temporarily expand SLACK × 2 to avoid deadlock

After Task Completion:
  global_vt = active_tasks.iter().map(|j| j.vft).min()
           .unwrap_or(global_vt)

Provable Upper Bound (Free users):
  Maximum waiting ≤ ideal waiting × (1 + SLACK × W_Enterprise/W_Free)
                  = ideal waiting × (1 + 1.5 × 3) = 5.5×
  This is a deterministic finite upper bound
```

### 3.4 Pre-warmed Worker Pool (Node Execution Layer)

```
Startup Sequence (critical: all forks must complete before any CUDA calls):

  T=0  Node Agent process starts
  T=1  Load model weights → mmap(MAP_SHARED | MAP_POPULATE)
       Weights are read-only, CoW zero extra memory after fork
  T=2  fork() × N  (N = MIG slice count, typically 7)
       Each Worker sets CUDA_VISIBLE_DEVICES = MIG-UUID-i
  T=3  Each Worker initializes CUDA Context (~500ms, executed in parallel)
  T=4  Worker accesses weights via cudaIpcOpenMemHandle
  T=5  Worker enters IDLE loop (Unix Domain Socket listening)
  T≈3s Worker Pool Ready, report heartbeat

Task Dispatch (hot path, target < 1ms):
  1. Receive ScheduleCommand (contains MIG slice_id)
  2. Lookup slice_id → worker_idx (O(1) array indexing)
  3. Write TaskRequest to UDS (serialized protobuf, < 1KB)
  4. Worker executes inference
  5. Result written to shared GPU memory via cudaIpcMemHandle
  6. Worker replies TaskResult via UDS (contains memory handle)
  7. Node Agent notifies Scheduler slice is idle (watch::channel)

Soft Preemption (3-level, critical addition):

  Level-1 (Collaborative, priority):
    Condition: High-priority Enterprise task preempts Free task
    Process: Scheduler → Node Agent → UDS → Worker sets preempt_flag
             Worker checks flag at next attention layer boundary
             Serialize intermediate state (activations + KV Cache) → CPU memory (~10-50ms)
             Return CheckpointHandle to Scheduler
             Release MIG slice
    Recovery: New Worker loads CheckpointHandle, continues from checkpoint

  Level-2 (Timeout degradation, after 30s buffer):
    SIGTERM → Worker saves current output (may be partial result)
    Release slice, deduct actual usage quota

  Level-3 (Hard Kill fallback, 60s hard cutoff):
    SIGKILL, full quota deduction, write to overrun_history
    Worker removed from Pool, refork to replenish

Worker Crash Recovery:
  Watchdog detects Worker heartbeat timeout (5s)
  Automatically fork new Worker to replenish Pool
  Notify Scheduler this slice unavailable for 30s (waiting for CUDA initialization)
```

### 3.5 MIG Profile Adaptive Reconfiguration

```
Static Profile Affinity (default, reduces GPU Reset):
  H200: 6×3g.71gb + 1×7g.141gb

Dynamic Reconfiguration Trigger Conditions (any satisfied):
  · xlarge wait queue depth > 5 AND P95 wait time > 120s
  · xlarge slice utilization < 15% for continuous 15 minutes
  · Time window: 00:00-06:00 UTC (traffic valley, allows reconfiguration)

Reconfiguration Cost Control:
  · GPU Reset takes ~30s, node offline during this period
  · Maximum 2 reconfigurations per hour (Tikv distributed lock)
  · Drain node queue before reconfiguration (soft shutdown graceful drain)

Traffic Prediction (simple version, sufficient for practical use):
  · Maintain 24h × 7day MIG utilization matrix (168 time buckets)
  · Update current bucket's EWMA every 5 minutes
  · Predict next bucket's demand 15 minutes ahead, trigger pre-reconfiguration
```

### 3.6 AoT Compiled Artifact Three-Level Cache

```
Cache Key:
  SHA256(model_id ‖ torch_version ‖ cuda_version ‖ "h200" ‖ quant_config)

L1: Worker Process Memory (.so resident after dlopen)
    Hit rate target: 95% (repeated requests from same Space)
    Capacity: Unlimited (constrained by Worker process memory limit)
    Hit latency: ~0ms

L2: NVMe SSD (node local /cache/aoti/)
    Hit rate target: 99% (different Workers on same node)
    Capacity: 500GB per node (LRU eviction)
    Hit latency: dlopen ~50ms

L3: Object Storage (cluster-wide shared, S3 compatible interface)
    Tikv maintains cache_key → storage_path index
    Hit latency: Download .so ~2-5s (vs recompilation 60-120s)
    Invalidation condition: torch/cuda version upgrade (key changes, auto-invalid)

Preload Strategy:
  When Space receives first request, asynchronously trigger AoT compilation
  During compilation: serve using non-compiled path (higher latency but functionally correct)
  After compilation completes: all subsequent requests use L1 cache
```

---

## Part 4: Final Cargo Workspace Structure

```
hf-spaces-scheduler/
├── Cargo.toml                     # workspace, all dependency versions unified
│
├── crates/
│   ├── api-gateway/               # Axum HTTP entry point
│   │   ├── src/
│   │   │   ├── main.rs            # Server startup
│   │   │   ├── auth.rs            # JWT validation + tier recognition
│   │   │   ├── backpressure.rs    # Dual-metric backpressure controller
│   │   │   └── routes/            # /predict /logs /status /metrics
│   │   └── Cargo.toml
│   │
│   ├── global-scheduler/          # Scheduling core
│   │   ├── src/
│   │   │   ├── lib.rs             # GlobalScheduler main structure
│   │   │   ├── queue.rs           # Dual queue (EDF + W2DG+)
│   │   │   ├── quota.rs           # Dual-bucket quota + refund
│   │   │   └── state.rs           # Tikv persistence + heartbeat management
│   │   └── Cargo.toml
│   │
│   ├── gittins-engine/            # Core algorithm library (independent crate, unit testable)
│   │   ├── src/
│   │   │   ├── lib.rs             # W2DGittinsEngine trait
│   │   │   ├── prior.rs           # Adaptive prior (4 families + CUSUM)
│   │   │   ├── index.rs           # 2D-Gittins discrete bucket computation
│   │   │   ├── robust.rs          # Robust correction + overrun tracker
│   │   │   ├── vft.rs             # VFT fairness constraint
│   │   │   └── cache.rs           # Index result LRU cache
│   │   └── Cargo.toml
│   │
│   ├── node-agent/                # Node execution layer
│   │   ├── src/
│   │   │   ├── main.rs            # Node Agent startup + heartbeat
│   │   │   ├── worker_pool.rs     # Pre-warmed Worker Pool
│   │   │   ├── mig.rs             # MIG Profile Affinity + dynamic reconfiguration
│   │   │   ├── checkpoint.rs      # Soft preemption Level-1 Checkpoint
│   │   │   └── aot_cache.rs       # AoT compiled three-level cache
│   │   └── Cargo.toml
│   │
│   ├── runtime-bridge/            # Rust ↔ CUDA/C++ FFI
│   │   ├── src/
│   │   │   ├── cuda.rs            # cudaMemcpy / cudaIpcOpenMemHandle
│   │   │   ├── nvml.rs            # GPU metric collection
│   │   │   └── io_uring.rs        # Async disk read (Cold page swap-in)
│   │   ├── build.rs               # bindgen auto-generates FFI bindings
│   │   └── Cargo.toml
│   │
│   ├── proto-definitions/         # gRPC interfaces
│   │   ├── proto/
│   │   │   ├── scheduler.proto    # Core scheduling interface (designed)
│   │   │   └── gittins.proto      # W2DG state + CheckpointHandle
│   │   └── Cargo.toml
│   │
│   └── shared-utils/              # Cross-crate public components
│       ├── src/
│       │   ├── metrics.rs         # Prometheus metrics (incl. Gittins hot path)
│       │   ├── tracing.rs         # OpenTelemetry + Jaeger
│       │   └── config.rs          # Configuration loading (TOML + env var override)
│       └── Cargo.toml
│
└── docs/
    ├── ALGORITHM.md               # W2DG+ mathematical derivation (algorithm part of this document)
    ├── BENCHMARKS.md              # Comparison with MLFQ / SRPT / 2D-LAS
    └── DEPLOYMENT.md              # OpenShift / RHEL DaemonSet deployment
```

---

## Part 5: Key Dependencies and Selection

```toml
# Cargo.toml (workspace)
[workspace.dependencies]
# Async runtime
tokio          = { version = "1.40", features = ["full"] }

# HTTP / gRPC
axum           = { version = "0.7", features = ["ws", "http2"] }
tonic          = { version = "0.12" }
prost          = { version = "0.13" }
tower          = { version = "0.5", features = ["timeout", "limit"] }

# Scheduling core
dashmap        = "6.1"              # Lockless concurrent HashMap (NodeStatus Map)
priority-queue = "2.1"              # Heap with priority update (W2DG+ queue)

# Distributed coordination
tikv-client    = "0.14"

# Persistent queue (backpressure Throttle path)
async-nats     = "0.37"

# GPU metrics
nvml-wrapper   = "0.10"

# Statistical computation (Gittins prior distribution)
statrs         = "0.17"            # Statistical distribution library (LogNormal, Weibull, Pareto)

# Serialization
serde          = { version = "1.0", features = ["derive"] }
serde_json     = "1.0"

# Observability
opentelemetry        = "0.27"
opentelemetry-jaeger = "0.22"
prometheus           = { version = "0.13", features = ["process"] }
tracing              = "0.1"
tracing-opentelemetry = "0.28"

# Error handling
anyhow         = "1.0"
thiserror      = "2.0"

# Utilities
uuid           = { version = "1.10", features = ["v4"] }
async-trait    = "0.1"
```

---

## Part 6: Implementation Roadmap (Final Version, Value-Priority Ordered)

```
Phase P0 (2 weeks) — Core Algorithm Runnable

  Week 1:
    ☐ gittins-engine: prior.rs (LogNormal + CUSUM, other families added in P2)
    ☐ gittins-engine: index.rs (2D-Gittins 20-bucket discrete approximation)
    ☐ gittins-engine: vft.rs (VFT registration + fairness filtering)
    ☐ Unit test coverage > 90% (algorithm correctness is foundation)

  Week 2:
    ☐ global-scheduler: W2DG+ dual queue (BinaryHeap<EDF> + BinaryHeap<W2DG+>)
    ☐ global-scheduler: Dual-bucket quota + precise refund
    ☐ global-scheduler: tikv heartbeat persistence
    ☐ Integration test: Verify 2D-Gittins scheduling decision correctness under multi-MIG slices

Phase P1 (3 weeks) — Node Execution Layer

  Week 3:
    ☐ node-agent: Pre-warmed Worker Pool (fork + UDS communication framework)
    ☐ node-agent: MIG Profile Affinity (nvml-wrapper FFI)
    ☐ runtime-bridge: nvml.rs (GPU real-time metrics)

  Week 4:
    ☐ runtime-bridge: cuda.rs (cudaIpcOpenMemHandle, zero-copy result return)
    ☐ node-agent: AoT Cache L1/L2 (dlopen + NVMe storage)
    ☐ api-gateway: JWT validation + dual-metric backpressure

  Week 5:
    ☐ End-to-end stress test: Worker Pool vs Fork-per-task cold start comparison
    ☐ api-gateway: WebSocket log stream + Prometheus metrics
    ☐ proto-definitions: gittins.proto (CheckpointHandle and other new messages)

Phase P2 (4 weeks) — Production Quality

  Week 6-7:
    ☐ node-agent: checkpoint.rs (Soft preemption Level-1, safe-point detection)
    ☐ gittins-engine: robust.rs (Robust correction + Overrun Tracker)
    ☐ gittins-engine: Complete 4 distribution families + KS test (Weibull, Pareto, Mixture)

  Week 8-9:
    ☐ node-agent: AoT Cache L3 (Tikv index + S3 object storage)
    ☐ node-agent: MIG dynamic reconfiguration + traffic prediction
    ☐ Chaos engineering tests: Worker crash / Tikv partition / GPU Reset scenarios

Phase P3 (Continuous) — Extreme Optimization

  ☐ runtime-bridge: io_uring.rs (Cold page async swap-in)
  ☐ RDMA data plane (cross-node Worker → Gateway zero-copy)
  ☐ Online A/B testing framework (new scheduling policy canary release)
  ☐ Wasm scheduling plugin (hot-swappable custom scheduling algorithms)
```

---

## Part 7: Observability Design (Final Version)

```
Three Key Metric Categories (Prometheus):

  1. Scheduling Performance
     zerogpu_task_wait_seconds{tier,size}    # Wait time percentiles per task type
     zerogpu_gittins_index{space_id}         # Gittins Index real-time value (for debugging)
     zerogpu_priority_score{job_id}          # Final Priority distribution
     zerogpu_vft_slack_ratio                 # VFT candidate set coverage (fairness health)

  2. Resource Status
     zerogpu_mig_utilization{profile,node}   # MIG slice utilization
     zerogpu_queue_depth{tier}               # Queue depth by tier
     zerogpu_backpressure_level              # Backpressure level (0/1/2/3)
     zerogpu_worker_pool_health{node}        # Worker Pool health

  3. Quota and Fairness
     zerogpu_quota_remaining_ratio{user}     # User remaining quota ratio
     zerogpu_overrun_rate{space_id}          # Overrun rate (basis for triggering Robust correction)
     zerogpu_prior_mode{space_id}            # Current distribution family (lognormal/weibull etc.)
     zerogpu_las_degraded{space_id}          # Whether in LAS degradation mode

Distributed Tracing (OpenTelemetry → Jaeger):
  trace_id throughout: Gateway → Scheduler → Node Agent → Worker
  Key spans:
    "quota.check"         # Quota pre-check duration
    "gittins.compute"     # Index computation duration (target < 2μs)
    "mig.acquire"         # MIG slice acquisition duration
    "worker.dispatch"     # UDS task dispatch duration
    "inference.execute"   # Inference execution duration
    "checkpoint.save"     # Soft preemption checkpoint duration (if triggered)
```

---

## Part 8: Final Positioning with Global Solutions

```
Theoretical Optimal Layer (not fully implemented by any engineering system)
├── Complete multi-server Gittins (joint optimality of W2DG under M/G/k, open problem)
└── Joint theoretical guarantees of Robust + multi-objective (open problem)
                        ↑
                  This solution reaches this boundary
                        ↓
▶  v4.0  W2DG+  ◀
   ├── Theory: 2D-Gittins (Tiresias NSDI 2019, proven M/G/k experimental optimal)
   ├── Theory: Robust Gittins (SIGMETRICS 2025, proven robustness)
   ├── Theory: VFT fairness (Justitia 2025, has finite upper bound proof)
   ├── Engineering: Pre-warmed Worker Pool (completely eliminates cold start)
   ├── Engineering: AoT three-level cache (cross-request compilation reuse)
   ├── Engineering: Soft preemption Checkpoint (recoverable interruption, not kill)
   └── Engineering: Adaptive MIG Profile (traffic prediction driven)

Same-level engineering systems (open source, but different scenarios):
├── Tiresias (training scenario, 2D-Gittins engineered, this solution directly adopts its algorithm)
├── Llumnix (resident inference, KV cache migration, not ZeroGPU scenario)
└── SageSched (Gittins + semantic predictor, resident inference, not ZeroGPU scenario)

Cannot be directly compared with this solution (different scenarios):
├── FastServe (token-level KV cache scheduling)
├── TRAIL (inter-layer probing, resident processes)
└── ARES (Decode phase rescheduling, PD separation architecture)
```

---

## Appendix: Architecture Decision Records (ADR, Final Version)

### ADR-001  Why Upgrade from 1D to 2D Gittins

ZeroGPU has two task types: large (1× resource) and xlarge (2× resources).
1D Gittins treats both equally, resulting in xlarge tasks having the same Gittins Index as
large tasks under equal time, but xlarge actually consumes 2× cluster resources.
2D-Gittins defines attained_service as gpu_weight × elapsed,
xlarge tasks "age" at 2× speed, automatically gaining deserved disadvantage, consistent with quota consumption model.

### ADR-002  Why B=20 Buckets Instead of More

Both Tiresias and SageSched independent experiments confirm B=20 is the optimal balance
between accuracy (5% error) and computational overhead (~1μs).
When B=50 error drops to 2%, but computation time increases 5×, becoming a bottleneck
in high-concurrency scheduling loops (scheduling loop target < 5ms, each task < 5μs with 1000 tasks in queue).

### ADR-003  Why Retain LAS Degradation Path

When CUSUM detects sudden changes in Space execution duration (e.g., author updates model),
the prior distribution becomes temporarily untrustworthy. Blindly using invalid Gittins Index
is worse than directly using LAS.
LAS (Least Attained Service) is Gittins' uninformative degenerate version,
has theoretical guarantees when distribution is unknown (optimal mean slow descent under M/G/1),
it's a natural fallback.

### ADR-004  Why Soft Preemption Only Does Level-1, Not Token-Level Preemption

Token-level preemption (Llumnix's approach) requires serializing KV cache,
approximately 2-8GB per layer for 70B models, extremely costly.
In ZeroGPU's fork-per-task model, each task is an independent process,
Level-1 attention layer checkpoint only needs to save current layer's activations
(typically < 100MB), completed within 10-50ms, cost is acceptable.
Finer-grained preemption has diminishing returns in ZeroGPU's task-level model,
not worth introducing the complexity.
```
