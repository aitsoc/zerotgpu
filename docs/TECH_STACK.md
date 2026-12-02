# ZeroTGPU Technology Selection Complete Design Document

> This document is the complete expanded version of ARCHITECTURE_v4_FINAL.md Part 5.
> Covers the selection rationale for each key technical point, alternative solution comparisons, and specific fit with this project.

---

## Part A: Technology Selection Overview Matrix

| Layer | Technical Point | Selection | Core Rationale |
|------|--------|------|----------|
| GPU Management | GPU Metric Collection | `nvml-wrapper` | Safe Rust wrapper, avoids unsafe FFI direct calls |
| GPU Management | MIG Enumeration | `nvml-wrapper` + `nvidia-smi` parsing hybrid | nvml-wrapper MIG API coverage incomplete, hybrid completion |
| GPU Management | CUDA IPC | `cudarc` / raw bindgen | Zero-copy result return, cross-process GPU memory sharing |
| HTTP Framework | Ingress Service | `axum 0.7` | Tokio native, Tower middleware ecosystem, type-safe routing |
| HTTP Framework | Middleware | `tower` + `tower-http` | Unified abstraction for timeout/rate-limiting/tracing, shared stack with tonic |
| gRPC | Control Plane Communication | `tonic 0.12` + `prost 0.13` | Same Tokio runtime as axum, streaming native support |
| Concurrent Storage | Node State Map | `dashmap 6` | Lockless sharded HashMap, high concurrency read/write without contention |
| Concurrent Storage | Scheduling Queue | `tokio::sync::Mutex<BinaryHeap>` | Single-writer multi-reader for scheduling loop, Mutex sufficient, no need for lockless heap |
| GPU Slot Pool | Slot Allocation | `async_channel` bounded | Natural backpressure: recv() automatically waits when no slots, no busy-waiting |
| Lease Timeout | Worker Lease | `tokio::spawn` + `tokio::time::sleep` | Lightweight, no additional scheduler needed, zero-overhead integration with Tokio runtime |
| Distributed Coordination | State Persistence | `tikv-client 0.14` | Strong consistency, watch semantics, leader election native support |
| Observability | Metrics | `prometheus 0.13` | Industry standard, complete Grafana ecosystem |
| Observability | Tracing | `tracing` + `opentelemetry` | Unified structured logging and distributed tracing |
| Serialization | Data Format | `serde` + `serde_json` + `prost` | JSON for config/HTTP, protobuf for gRPC hot path |
| Error Handling | Error Types | `anyhow` + `thiserror` | anyhow for application layer, thiserror for library layer |
| Async Runtime | Runtime | `tokio 1.x` multi-thread | Foundation of entire ecosystem, no alternative |

---

## Part B: GPU Management Layer Detailed Design

### B.1 nvml-wrapper — Why not directly use bindgen to call NVML C API

NVML (NVIDIA Management Library) is the underlying C interface for `nvidia-smi`, providing GPU utilization,
memory usage, temperature, MIG slice state, and all other runtime metrics.

**Problems with direct bindgen:**

```text
// Raw C call, requires unsafe everywhere, error handling relies on return codes
unsafe {
    let mut handle: nvmlDevice_t = std::mem::zeroed();
    let ret = nvmlDeviceGetHandleByIndex(0, &mut handle);
    if ret != NVML_SUCCESS { panic!("nvml error: {}", ret); }
    // ... every subsequent call follows the same pattern
}
```

Problems:
- Every call point is an `unsafe` block, high audit cost
- Error codes need manual mapping, easy to miss handling
- Lifecycle management (`nvmlInit` / `nvmlShutdown`) must be manually guaranteed
- Passing `nvmlDevice_t` across threads requires manual `Send` implementation

**Advantages of nvml-wrapper:**

```rust
// After nvml-wrapper encapsulation: completely safe, RAII lifecycle, Result error handling
use nvml_wrapper::Nvml;

let nvml = Nvml::init()?;                          // RAII, automatically calls Shutdown on Drop
let device = nvml.device_by_index(0)?;             // Result<Device, NvmlError>
let utilization = device.utilization_rates()?;     // Type-safe, no unsafe
let mem_info = device.memory_info()?;

GpuStats {
    utilization: utilization.gpu as f64 / 100.0,
    memory_used_mb: mem_info.used / 1_048_576,
}
```

Advantages:
- Zero `unsafe` exposed to callers
- `NvmlError` implements `std::error::Error`, seamless integration with `anyhow`
- `Device` type implements `Send`, safe to pass across threads
- `Nvml` instance implements `Drop`, automatically calls `nvmlShutdown`

**Alternative solution comparison:**

| Solution | Safety | Maintenance Cost | MIG Support | Selection |
|------|--------|----------|----------|------|
| Raw bindgen | Full unsafe | High | Complete | ✗ |
| nvml-wrapper | Full safe | Low | Partial | ✓ Main path |
| nvidia-smi parsing | safe | Medium | Complete | ✓ MIG supplement |
| pynvml via PyO3 | safe | High | Complete | ✗ Introduces Python dependency |

**How this project uses it (runtime-bridge/src/nvml.rs):**

```rust
use nvml_wrapper::{Nvml, error::NvmlError};

pub struct NvmlHandle {
    nvml: Nvml,   // RAII, holds the entire NVML session
}

impl NvmlHandle {
    pub fn init() -> Result<Self, NvmlError> {
        Ok(Self { nvml: Nvml::init()? })
    }

    pub fn sample_device(&self, index: u32) -> anyhow::Result<GpuStats> {
        let device = self.nvml.device_by_index(index)?;
        let util = device.utilization_rates()?;
        let mem = device.memory_info()?;
        Ok(GpuStats {
            utilization: util.gpu as f64 / 100.0,
            memory_used_mb: mem.used / 1_048_576,
        })
    }
}
```

---

### B.2 GPU Inventory: NVML + Read-Only nvidia-smi

The node agent uses NVML to enumerate physical GPUs and sample hardware
telemetry. Since `nvml-wrapper` 0.10 does not expose the complete MIG UUID
inventory API used by this implementation, it queries MIG mode per physical
GPU with `nvidia-smi` and parses `nvidia-smi -L` for the driver-reported MIG
profile, parent GPU index, MIG device index, and UUID. When MIG is disabled,
NVML may advertise an allow-listed RTX PRO 6000 Blackwell Server Edition as an
exclusive full-GPU resource if its reported memory is at least 90,000 MB. The
full GPU is reported with its NVIDIA GPU UUID and CDI device
(`nvidia.com/gpu=<physical-index>`); a MIG-enabled parent is never also
advertised as a full GPU.

Enumeration errors are surfaced; command failures are not treated as "MIG
disabled." Parsing is read-only. The Node Agent does not enable MIG, create or
destroy instances, or reset GPUs. The NVIDIA GPU Operator provisions the node's
declared MIG configuration. At startup, the worker pool is created only from
real discovered UUIDs; it classifies profiles by their reported memory
capacity only for the allow-listed RTX PRO 6000 Blackwell Server Edition and
the exact 48GB/96GB MIG profiles; the whole-card resource is classified as
`xlarge`. Other models/profiles fail closed. MIG container access uses the
per-instance NVIDIA CDI name
(`nvidia.com/gpu=<physical-index>:<mig-device-index>`); whole-card access uses
the physical CDI name (`nvidia.com/gpu=<physical-index>`). Both are passed
through Podman's `--device`, and the process receives the discovered GPU or MIG
UUID as `CUDA_VISIBLE_DEVICES`. It does not rely on `NVIDIA_VISIBLE_DEVICES` as
a substitute for device injection. The host CDI spec must be regenerated after
MIG layout changes; NVIDIA documents that its automatic refresh does not
detect MIG reconfiguration.

NVML remains the sampling path for GPU utilization and memory telemetry;
`nvidia-smi -L` is used for inventory discovery, not periodic high-frequency
sampling. A MIG profile change is an out-of-band maintenance operation: fence
the physical GPU, stop new leases, drain all instances, apply the
GPU-Operator-managed layout, then rediscover all UUIDs before resuming.

Each node heartbeat also advertises its discovered GPU or MIG UUID, profile,
logical size, and opaque `slot/<worker-id>` slice identifier. The scheduler reserves one
reported device at a time: the in-memory backend serializes reservations within
one process, while the TiKV backend uses per-UUID atomic compare-and-swap keys
to coordinate scheduler instances. The exact stable slice identifier is sent
to the Node Agent, which must acquire that same local slot; it does not
substitute another device of the same size. Completed/failed jobs release the
matching owner lease. The TiKV lease is intentionally fail-closed and has no
expiry or crash-reconciliation yet, so interrupted jobs can strand capacity.
An ambiguous node RPC outcome also retains its reservation rather than risking
a second tenant being assigned a device that may still be in use. The hardware
UUID remains internal to scheduler state and is not included in the public
slice identifier.
Nodes that have not upgraded to UUID-bearing heartbeats are not schedulable.
The scheduling queues remain process-local and are not rebuilt from TiKV after
leader failover; durable queue recovery and lease reconciliation are required
before claiming scheduler HA or large-cluster production readiness.
This is a concurrency-safety increment, not a claim of production-scale
ZeroGPU parity or full scheduler HA.

---

## Part C: HTTP Framework — Axum + Tower

### C.1 Why Choose Axum

**Tokio Ecosystem Native:**

axum is maintained by the Tokio team and shares the same asynchronous runtime and middleware abstraction layer with `tokio`, `hyper`, and `tower`. This means:

- `tonic` (gRPC) and `axum` (HTTP) can coexist in the same `tokio::main` runtime
- Tower `Service` trait works universally across both, middleware only needs to be written once
- `tower-http`'s `TraceLayer`, `TimeoutLayer`, `ConcurrencyLimitLayer` work for both

**Alternative Solution Comparison:**

| Framework | Runtime | Tower Compatible | Type-Safe Routing | Coexist with tonic |
|------|--------|------------|--------------|---------------|
| axum 0.7 | Tokio native | ✓ Full | ✓ Compile-time | ✓ Same runtime |
| actix-web 4 | Own runtime | ✗ | ✓ | ✗ Needs bridge |
| warp | Tokio | Partial | ✓ | Yes, but clumsy |
| rocket 0.5 | Tokio | ✗ | ✓ | ✗ |

**Value of Type-Safe Routing:**

```rust
// axum routing: path parameter types determined at compile time, no runtime panic
Router::new()
    .route("/tasks/:job_id",          get(task_status))   // Path<String>
    .route("/tasks/:job_id/events",   get(task_events))
    .route("/tasks/:job_id/events/stream", get(task_events_stream))
    .route("/predict",                post(predict))
    .route("/metrics",                get(metrics))
    .route("/admission",              get(admission_status))
```

Handler signatures are validated by the compiler, extractors like `Path<String>`, `State<AppState>`, `Json<T>` are checked at compile time, no runtime type errors.

### C.2 Tower Middleware Ecosystem

Tower's `Service<Request>` trait is a unified asynchronous service abstraction,
both axum and tonic are built on it, so middleware can be reused across protocols.

**Tower Layers Used in This Project:**

```rust
// api-gateway's Tower middleware stack
use tower::ServiceBuilder;
use tower_http::{
    trace::TraceLayer,
    timeout::TimeoutLayer,
    limit::RequestBodyLimitLayer,
};

let app = Router::new()
    // ... 路由
    .layer(
        ServiceBuilder::new()
            // Request tracing: automatically generates trace_id, logs request/response
            .layer(TraceLayer::new_for_http())
            // Global timeout: prevents slow clients from occupying connections
            .layer(TimeoutLayer::new(Duration::from_secs(30)))
            // Request body size limit: prevents oversized payloads from exploding memory
            .layer(RequestBodyLimitLayer::new(1024 * 64))
    );
```

**Relationship Between Backpressure Controller and Tower:**

This project's backpressure controller (`backpressure.rs`) is business logic layer, not Tower layer.
Reason: backpressure decisions need to read scheduler's real-time state (queue_depth, cluster_load),
this is dynamic data, not suitable for static Tower layer configuration.

Tower's `ConcurrencyLimitLayer` can only do static concurrency limits,
cannot perceive GPU utilization, so the division of labor is clear:

```text
Tower ConcurrencyLimitLayer  →  Static protection (maximum concurrent connection limit)
Business Layer BackpressureController →  Dynamic protection (based on GPU utilization + queue depth)
```

---

## Part D: Concurrent Quota Storage — DashMap

### D.1 Why Choose DashMap

**Scenario Analysis:**

The scheduler needs to maintain two types of high-concurrency Maps:
1. `NodeStatus Map`: node heartbeat updates (write) + scheduling decision reads (read), read-heavy write-light
2. `JobMeta Map`: task submission (write) + status queries (read), balanced read/write
3. `QuotaBuckets Map`: every task submission needs read/write, high write frequency

Standard library `HashMap` + `RwLock` problem: entire Map shares a single lock,
high-concurrency writes block all read operations.

**DashMap's Sharded Lock Mechanism:**

```text
DashMap internal structure (default 16 shards):

  Shard 0:  RwLock<HashMap>  ← entries where user_id hash % 16 == 0
  Shard 1:  RwLock<HashMap>  ← entries where user_id hash % 16 == 1
  ...
  Shard 15: RwLock<HashMap>

Write operations only lock the target shard, read operations on other 15 shards are unaffected.
With 1000 concurrent requests, theoretically only 1/16 ≈ 62 will compete for the same lock.
```

**Performance Comparison (Benchmark Data):**

| Data Structure | 1 thread read | 16 threads concurrent read | 16 threads concurrent write |
|----------|----------|---------------|---------------|
| `Mutex<HashMap>` | baseline | 0.06× | 0.06× |
| `RwLock<HashMap>` | baseline | 0.95× | 0.08× |
| `DashMap` | 0.85× | 0.90× | 0.75× |

DashMap is about 9× faster than `RwLock<HashMap>` in high-concurrency write scenarios.

**Concrete Usage in This Project:**

```rust
// global-scheduler/src/lib.rs
pub struct GlobalScheduler<C: Clock = RealClock> {
    // Task metadata: high-frequency reads (status queries) + medium-frequency writes (submission/completion)
    jobs: Arc<DashMap<String, JobMeta>>,

    // VFT registry: writes on every task submission, reads on every scheduling cycle
    active_vfts: Arc<DashMap<String, f64>>,

    // Task event bus: writes every event, SSE stream continuously reads
    task_events: Arc<DashMap<String, Arc<Mutex<Vec<TaskEvent>>>>>,
    task_event_bus: Arc<DashMap<String, broadcast::Sender<TaskEvent>>>,

    // Tasks pending dispatch: writes on submission, deletes on dispatch
    pending: Arc<DashMap<String, tokio::sync::oneshot::Sender<ScheduleCommand>>>,
}
```

**Why Scheduling Queue Doesn't Use DashMap:**

`BinaryHeap` (priority queue) itself doesn't support concurrent access, must be locked as a whole.
The scheduling queue's access pattern is:
- Write: task submission (low frequency, one task at a time)
- Read+Write: scheduling cycle (every 50ms, drain + rebuild)

In this pattern, overall `Mutex<BinaryHeap>` is the correct choice,
sharded locks make no sense for heap structures (heap's pop operation needs access to entire structure).

---

## Part E: GPU Slot Pool — async_channel bounded

### E.1 Design Goals

GPU MIG slices are limited resources (H200 has at most 7), tasks must wait for free slices.
Need a mechanism:
- Allocate immediately when slices are available
- Tasks automatically wait when no slices (no busy-waiting, no polling)
- Automatically wake waiting tasks when slices are released
- Support backpressure: reject new tasks when queue is full

### E.2 Natural Fit of async_channel bounded

```rust
// node-agent/src/worker_pool.rs (improved version)

use async_channel::{bounded, Sender, Receiver};

pub struct SlotPool {
    // Each MigSlot represents an available GPU slice
    // bounded(7) = H200's 7 MIG slices
    tx: Sender<MigSlot>,
    rx: Receiver<MigSlot>,
}

impl SlotPool {
    pub fn new(slots: Vec<MigSlot>) -> Self {
        let (tx, rx) = bounded(slots.len());
        for slot in slots {
            tx.try_send(slot).expect("channel not full at init");
        }
        Self { tx, rx }
    }

    // Acquire slice: automatically .await when no slices, no busy-waiting
    pub async fn acquire(&self) -> MigSlot {
        self.rx.recv().await.expect("slot pool closed")
    }

    // Release slice: automatically wake waiting tasks
    pub fn release(&self, slot: MigSlot) {
        self.tx.try_send(slot).expect("slot pool overflow");
    }
}
```

**Why not use other solutions:**

| Solution | Backpressure Semantics | Waiting Mechanism | Implementation Complexity |
|------|----------|----------|------------|
| `async_channel::bounded` | ✓ Native | `.recv()` auto await | Very low |
| `tokio::sync::Semaphore` | ✓ | `.acquire()` await | Low, but needs manual slot object management |
| `tokio::sync::Mutex<Vec>` | ✗ Manual | Needs `Notify` cooperation | Medium |
| Polling + sleep | ✗ | Busy-wait, wastes CPU | Low, but wrong |
| `crossbeam::channel` | ✗ | Blocks threads (non-async) | Low, but blocks Tokio threads |

**async_channel vs tokio::sync::mpsc:**

`tokio::mpsc` is single-consumer (SPSC/MPSC), doesn't support multiple Workers consuming from the same channel.
`async_channel` is multi-producer multi-consumer (MPMC), multiple scheduling requests can concurrently `.recv()`,
the first request to get a slice executes immediately, others continue waiting.

```text
Scheduling Request A ──┐
Scheduling Request B ──┤── async_channel::recv() ──→ Compete for MigSlot
Scheduling Request C ──┘
              ↑
         Only one can acquire immediately, others .await suspend
         When slice is released, Tokio runtime automatically wakes one waiter
```

---

## Part F: Lease Timeout — tokio::spawn + sleep

### F.1 Design Goals

Workers need timeout protection when executing tasks:
- Task not completed after `timeout_secs` → forced termination
- Release MIG slice after timeout, avoid resource leaks
- Notify Scheduler of task failure after timeout

**Implementation status (2026-12-01):** `node-agent/src/service.rs` applies a
monotonic deadline to UDS execution and container exit. On expiry it requests
`podman stop` and only returns the local slot to the pool after container
termination is confirmed; otherwise the slot stays fail-closed. Completion is
reported only after worker acceptance and a successful container exit, with
measured elapsed seconds. The pseudocode below is a design sketch, not the
running implementation; its unconditional timeout release must not be copied.
The multi-stage checkpoint/preemption sequence below is not yet wired into this
execution path, and the global TiKV lease still lacks TTL/crash reconciliation.

### F.2 Why Use tokio::spawn + sleep

```rust
// node-agent/src/service.rs (lease timeout implementation)

pub async fn execute_with_lease(
    slot: MigSlot,
    job_id: String,
    timeout_secs: u64,
    pool: Arc<SlotPool>,
    scheduler_endpoint: Arc<String>,
) {
    // Start timeout guard: independent task, doesn't block execution path
    let lease_guard = tokio::spawn({
        let job_id = job_id.clone();
        let pool = pool.clone();
        let slot = slot.clone();
        let endpoint = scheduler_endpoint.clone();
        async move {
            tokio::time::sleep(Duration::from_secs(timeout_secs)).await;
            // Timeout trigger: release slice + notify Scheduler
            pool.release(slot);
            let _ = report_task_failed(&endpoint, &job_id, "lease_timeout").await;
        }
    });

    // Execute actual task
    let result = execute_via_uds(&slot.socket_path, &job_id).await;

    // Task completed: cancel timeout guard
    lease_guard.abort();

    // Normal slice release
    pool.release(slot);
}
```

**Why Not Use Other Solutions:**

| Solution | Implementation Complexity | Precision | Resource Overhead | Cancel Support |
|------|------------|------|----------|----------|
| `tokio::spawn` + `sleep` | Very low | ms level | Very low (one Future) | ✓ `.abort()` |
| `tokio::time::timeout` | Very low | ms level | Very low | ✓ Auto |
| Independent scheduler (e.g. `delay_queue`) | Medium | ms level | Medium | ✓ |
| OS timer (`timerfd`) | High | μs level | Low | Complex |
| Polling check | Low | Depends on polling interval | High (CPU waste) | ✓ |

For ZeroGPU's scenario (timeout precision requirement ~1s level), `tokio::spawn + sleep` is the most concise solution.
`tokio::time::timeout` is more suitable for single Future timeout, while lease timeout needs to run on an independent path
(monitoring timeout while executing task), so `spawn` is more natural.

**Relationship Between Three-Level Soft Preemption and Lease Timeout:**

```text
Lease timeout guard (tokio::spawn + sleep)
    ↓ timeout_secs expires
    ├── First try Level-1 soft preemption (send preempt_flag)
    │       Wait 10s
    │       ├── Worker responds → Save Checkpoint, normal release
    │       └── Worker no response → Escalate to Level-2
    ├── Level-2: SIGTERM
    │       Wait 5s
    │       ├── Worker exits → Release slice
    │       └── Worker no exit → Escalate to Level-3
    └── Level-3: SIGKILL (fallback, guaranteed success)
                Release slice, full quota deduction
```

---

## Part G: Complete Dependency List (with Version Locking Rationale)

```toml
# workspace Cargo.toml — Complete version

[workspace.dependencies]

# ── Async Runtime ──────────────────────────────────────────────────────────────
tokio = { version = "1", features = [
    "rt-multi-thread",  # Multi-thread scheduler (production required)
    "macros",           # #[tokio::main], #[tokio::test]
    "sync",             # Mutex, RwLock, watch, broadcast, oneshot
    "time",             # sleep, interval, timeout
    "net",              # TcpListener, UnixListener (UDS)
    "process",          # Command (nvidia-smi, worker subprocess)
    "fs",               # Async file IO (AoT cache)
    "signal",           # SIGTERM handling (soft preemption Level-2)
] }

# ── HTTP / gRPC ──────────────────────────────────────────────────────────────
axum = { version = "0.7", features = [
    "http2",            # HTTP/2 support (long connections, multiplexing)
    "ws",               # WebSocket (log streaming)
    "macros",           # #[debug_handler] debug macro
] }
tonic = { version = "0.12", features = [
    "transport",        # Built-in HTTP/2 transport layer
    "tls",              # Production environment mTLS (enabled in P2 phase)
] }
prost = "0.13"          # protobuf serialization, tonic dependency
tower = { version = "0.5", features = [
    "timeout",          # TimeoutLayer
    "limit",            # ConcurrencyLimitLayer
    "util",             # ServiceExt
] }
tower-http = { version = "0.6", features = [
    "trace",            # TraceLayer (request tracing)
    "timeout",          # Request timeout
    "limit",            # Request body size limit
    "cors",             # CORS (if browser direct connection needed)
] }

# ── Concurrent Data Structures ──────────────────────────────────────────────────────────────
dashmap = "6"           # Sharded lockless HashMap, node status/task status storage
async-channel = "2"     # MPMC bounded channel, GPU slot pool

# ── Distributed Coordination ────────────────────────────────────────────────────────────────
tikv-client = "0.14"    # tikv v3 client, state persistence + leader election

# ── GPU Management ──────────────────────────────────────────────────────────────────
nvml-wrapper = { version = "0.10", optional = true }
# optional = true: can be disabled in CI environments without NVIDIA GPU
# feature flag: cargo build --features gpu

# ── Statistical Computation (Gittins Prior Distribution) ──────────────────────────────────────────────
statrs = "0.17"         # LogNormal, Weibull, Pareto CDF computation

# ── Observability ──────────────────────────────────────────────────────────────────
prometheus = { version = "0.13", features = ["process"] }
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter", "json"] }
opentelemetry = { version = "0.27", features = ["trace"] }
opentelemetry-otlp = "0.27"   # OTLP exporter (Jaeger/Tempo)

# ── Serialization ────────────────────────────────────────────────────────────────────
serde = { version = "1", features = ["derive"] }
serde_json = "1"

# ── Error Handling ──────────────────────────────────────────────────────────────────
anyhow = "1"            # Application layer errors (main.rs, service.rs)
thiserror = "2"         # Library layer errors (QuotaError, NvmlError wrapper)

# ── Utilities ──────────────────────────────────────────────────────────────────────
uuid = { version = "1", features = ["v4", "serde"] }
async-trait = "0.1"     # async fn in trait (SchedulerStateStore)
regex = "1"             # nvidia-smi output parsing (MIG UUID extraction)
sha2 = "0.10"           # AoT cache key computation (SHA256)
```

---

## Part H: Crate Dependency Allocation

```text
crate dependency graph:

  api-gateway
    ├── axum, tower, tower-http
    ├── tonic (gRPC client → scheduler)
    ├── proto-definitions
    ├── shared-utils
    └── gittins-engine (tier types)

  global-scheduler
    ├── tonic (gRPC server)
    ├── axum (/metrics HTTP endpoint)
    ├── dashmap (jobs, active_vfts, pending)
    ├── tikv-client (TikvStateStore)
    ├── gittins-engine (ADAPT scoring)
    ├── proto-definitions
    └── shared-utils

  gittins-engine
    ├── dashmap (PriorityCache internal)
    ├── tokio (async Mutex for VftRegistry)
    ├── uuid (JobId generation)
    └── statrs (P2 phase: KS test, distribution fitting)

  node-agent
    ├── tonic (gRPC server + client)
    ├── axum (/metrics HTTP endpoint)
    ├── async-channel (SlotPool, P1 phase introduction)
    ├── tokio (spawn + sleep, lease timeout)
    ├── runtime-bridge (nvml, cuda)
    ├── proto-definitions
    └── shared-utils

  runtime-bridge
    ├── nvml-wrapper (optional, feature = "gpu")
    ├── regex (nvidia-smi parsing)
    └── anyhow

  shared-utils
    ├── prometheus
    ├── tracing + tracing-subscriber
    ├── opentelemetry + opentelemetry-otlp
    └── serde (config structs)

  proto-definitions
    ├── tonic (include_proto!)
    └── prost
```

---
## Part I: ADR Supplement — Technology Selection Decision Records

### ADR-005  Why Use async_channel Instead of tokio::sync::Semaphore

`Semaphore` only manages "permit count", doesn't carry data.
GPU slot pool needs to carry `MigSlot` objects (containing UUID, socket_path, etc.),
`async_channel`'s `recv()` directly returns `MigSlot`, no need for additional Map lookup.

`Semaphore` solution requires: `acquire()` to get permit + lookup corresponding slot from Map,
TOCTOU problem exists between the two operations (slot may be modified by other paths).
`async_channel` is atomic: `recv()` completes both "acquire permit" and "take out slot" simultaneously.

### ADR-006  Why nvml-wrapper Uses Optional Feature

NVIDIA GPU only exists on production nodes, CI environments (GitHub Actions, local development machines)
typically don't have GPU. If nvml-wrapper is a strong dependency, `cargo test` in CI would fail during linking
because it can't find `libnvidia-ml.so`.

`optional = true` + `#[cfg(feature = "gpu")]` allows:
- CI: `cargo test --workspace` (no GPU, skips nvml code)
- Production: `cargo build --release --features gpu` (full GPU support)

### ADR-007  Why Not Use Redis for Quota Storage

Architecture document Part 2 mentions Redis is used for JWT quota snapshot reads (~0.2ms).
But actual quota deduction and refund logic is completed in `global-scheduler` memory (`QuotaBuckets`),
reasons:
1. Quota operations require atomicity (check-and-decrement), Redis needs Lua scripts or transactions
2. Scheduler is single leader (tikv election), memory quota state doesn't need cross-process synchronization
3. Redis introduces additional network RTT (~0.5ms), while quota checking is on the scheduling hot path

Redis is only used for API Gateway's fast pre-check (coarse-grained, allows minor misjudgments),
precise quotas are executed in Scheduler memory. This is a "two-phase quota" design:
- Gateway: Redis fast pre-check (~0.2ms, may have slight errors)
- Scheduler: Memory precise deduction (~1μs, strongly consistent)

