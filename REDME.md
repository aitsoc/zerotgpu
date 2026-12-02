# ZeroTGPU

ZeroTGPU is a Rust workspace that implements a distributed GPU scheduling and execution prototype for multi-tenant inference workloads. It combines a research-driven scheduling core with a pragmatic systems architecture: an HTTP gateway, a global scheduler, node-local execution agents, a runtime bridge, and shared protocol/configuration crates.

The current implementation is **not yet HF ZeroGPU-compatible** and must not be presented as supporting the full Hugging Face Space runtime. Its normative target, evidence limits and acceptance gates are in [HF_ZEROGPU_COMPAT_SPEC.md](docs/HF_ZEROGPU_COMPAT_SPEC.md); the compatibility level of this codebase is currently L0.

The project is based on the design documents in [ARCHITECTURE_v4_FINAL.md](docs/ARCHITECTURE_v4_FINAL.md) (a historical proposal) and [ALGORITHM.md](docs/ALGORITHM.md). The current codebase turns that design into a working end-to-end control plane with a realistic execution path.

## Design Goals

The project is designed around five goals:

1. Efficient GPU sharing across tenants, spaces, and job sizes.
2. Fairness under contention without giving up tail-latency protection.
3. Clear separation between control plane, data plane, and runtime backends.
4. Observable, testable, incremental implementation of a complex distributed system.
5. A migration path from in-memory simulation to tikv-backed, multi-node coordination.

## What The Project Does

ZeroTGPU currently provides:

- HTTP task submission, admission control, status queries, event history, and SSE event streaming.
- A prototype ZeroGPU-shaped Device API and Space lifecycle endpoints, with signed placement identities, allow tokens, lease/quota grants, and SSE queue tickets.
- A global scheduler with queueing, scoring, dispatch, fairness, quota enforcement, cluster status reporting, Space placement, and device grant lifecycle.
- A tikv-backed state layer with node registration, task persistence, lease keepalive, watch caching, leader election, and quota ledger entries.
- A node agent with gRPC execution endpoints, heartbeat reporting, worker supervision, UDS-based task execution, checkpoint generation, AoT cache materialization, Space container control, and grant-bound GPU access via CDI and a fail-closed cgroup v2/eBPF policy on Linux.
- gRPC mTLS with explicit peer certificate allowlists for non-loopback control-plane traffic.
- Prometheus-style metrics for gateway, scheduler, and node agent.

## Architecture Overview

The workspace is split into focused crates:

- `crates/api-gateway`
  - Axum-based HTTP ingress.
  - Handles admission control, request normalization, task submission, status lookup, task event queries, Device API requests, Space lifecycle requests, and metrics.

- `crates/global-scheduler`
  - Owns global queueing and dispatch, including device grants and quota accounting.
  - Exposes tonic gRPC APIs for task submission, heartbeat ingestion, lifecycle updates, cluster status, task event streaming, Space placement, and device grants.
  - Supports in-memory and tikv-backed state stores; the default backend is TiKV.

- `crates/node-agent`
  - Represents a GPU node.
  - Hosts the `NodeExecution` gRPC service, reports heartbeats with real MIG inventory, supervises worker subprocesses, executes tasks through Unix domain sockets, controls Space containers, and grants GPU device access only for validated leases.

- `crates/gittins-engine`
  - Implements the scheduling math and policy components derived from the algorithm document.

- `crates/proto-definitions`
  - Owns protobuf contracts and tonic code generation.

- `crates/runtime-bridge`
  - Encapsulates runtime-facing boundaries such as CUDA, NVML, and low-level execution hooks.

- `crates/shared-utils`
  - Shared configuration, metrics registration, tracing support, and admission logic.

## Scheduling Model

The scheduler combines multiple policy layers instead of relying on a single priority queue:

- ADAPT-inspired scoring and prior updates.
- Confidence-weighted prioritization.
- VFT-based fairness.
- Soft and hard queues for deadline-aware scheduling.
- Quota accounting by user tier and job size.
- Dispatch mode tracking for normal, degraded fallback, and full fallback execution.
- Tier-aware admission control under backpressure.

This makes the system suitable for mixed workloads where short interactive jobs, premium traffic, and degraded-cluster fallback all need explicit policy handling.

## Control Plane And State Design

The scheduler persists node and job state through a pluggable state backend:

- `InMemoryStateStore` for local development and deterministic tests.
- `tikvStateStore` for shared distributed state.

The tikv implementation already includes:

- Node heartbeat persistence.
- Lease-based node TTL.
- Background keepalive.
- Prefix watch caching for nodes.
- Job state persistence.
- Space placement, device grant and quota ledger persistence.
- Persisted device schedule tickets for SSE queue recovery.
- Leader election using tikv `lock` plus lease ownership.

In tikv mode, only the elected scheduler leader runs the dispatch loop.

## Execution Design

The node agent exposes a realistic execution pipeline:

- Incoming `ExecuteTask` RPC selects a worker from the local pool.
- The task is forwarded to a worker-specific Unix socket.
- The worker path materializes AoT cache artifacts and checkpoint files.
- Execution events are reported back to the scheduler.
- A worker supervisor tracks subprocess health, PID, and restart counts.
- GPU devices are selected from the real MIG inventory and injected through NVIDIA CDI.
- A cgroup v2/eBPF policy denies device access unless a valid grant is bound to the Space cgroup, and fails closed if the policy cannot attach.

This is not yet a full production GPU runtime, but it is no longer a pure mock: the process model, socket isolation, cache materialization, and checkpoint path are all implemented.

## Observability

The system exports operational signals at every layer:

- Gateway: admission status, dispatch pressure, task APIs, metrics.
- Scheduler: cluster load, queue depth, dispatch mode counts, per-node summaries, metrics.
- Node agent: worker pool health, running jobs, worker-process health, restart counters, metrics.

Task lifecycle events are available through:

- gRPC history query
- gRPC streaming
- HTTP history query
- HTTP SSE stream

## Current Status

The project is a working distributed systems prototype, not a finished production platform.

Implemented:

- End-to-end gateway -> scheduler -> node-agent flow
- tikv state storage and leader election
- tonic streaming for task events
- UDS worker execution path
- worker subprocess supervision
- checkpoint and AoT artifact generation
- Space placement, device grant lifecycle and quota ledger
- CDI/cgroup v2/eBPF device access and gRPC mTLS
- comprehensive workspace tests

Still incomplete:

- the L1/L2/L3 compatibility gates in [HF_ZEROGPU_COMPAT_SPEC.md](docs/HF_ZEROGPU_COMPAT_SPEC.md)
- Real CUDA FFI and full NVML integration
- production-grade MIG orchestration
- S3/L2/L3 cache hierarchy
- checkpoint restore and incremental checkpointing
- hardened worker restart policy and failure classification

## Development

Build and test from the workspace root:

```bash
cargo fmt --all
cargo test --workspace
```

The normative compatibility target and the original design documents live in `docs/`:

- `docs/HF_ZEROGPU_COMPAT_SPEC.md`
- `docs/ARCHITECTURE_v4_FINAL.md` (historical proposal)
- `docs/ALGORITHM.md`

Those documents describe the intended target system; this repository implements a substantial, testable subset of that design in code. Device API deployments require a shared `ZEROTGPU_DEVICE_API_SIGNING_SECRET`; non-loopback gRPC requires mTLS, and ZeroGPU device access requires a privileged Linux host with cgroup v2, NVIDIA CDI and Clang. See `docs/DEPLOYMENT.md` for details.
