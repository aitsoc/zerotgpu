# ZeroTGPU

ZeroTGPU is a Rust-based distributed GPU scheduling and execution prototype.
Its current implementation is **not yet HF ZeroGPU-compatible** and must not be
presented as supporting the full Hugging Face Space runtime. The normative
target, evidence limits, gap analysis, and phased acceptance gates are in
[HF_ZEROGPU_COMPAT_SPEC.md](docs/HF_ZEROGPU_COMPAT_SPEC.md); the selected
Plombir/ZeroTGPU ownership boundary is in
[ADR-0001](../../docs/decisions/0001-zero-space-runtime-ownership.md).

The current codebase is a Cargo workspace with an HTTP gateway, scheduler,
node agent, runtime bridge, and Python worker. It remains a prototype; the
compatibility specification currently assesses it at L0.

The repository is organized as a Cargo workspace and currently implements:

- An HTTP API gateway
- A global scheduler with policy-aware dispatch
- An tikv-backed state layer with leader election
- A node agent with gRPC execution, UDS workers, checkpointing, and AoT cache materialization
- A runtime bridge for CUDA/NVML-facing boundaries
- Shared protobuf contracts, configuration, and metrics utilities

## Project Goals

ZeroTGPU is designed around a small number of explicit systems goals:

1. Share GPU capacity across tenants fairly while keeping latency-sensitive traffic protected.
2. Separate scheduling policy, control-plane orchestration, and node-local execution.
3. Support both local deterministic testing and distributed coordination through pluggable state backends.
4. Expose enough metrics, status, and event streams to make the system inspectable in real time.
5. Provide an incremental path from research algorithm to production-oriented systems implementation.

## High-Level Architecture

```mermaid
flowchart LR
    Client[Client / Inference Caller]
    Gateway[api-gateway<br/>HTTP + SSE]
    Scheduler[global-scheduler<br/>gRPC + Metrics]
    tikv[(tikv)]
    Node[node-agent<br/>gRPC + Metrics]
    Workers[Worker Subprocess Pool<br/>UDS per worker]
    Runtime[runtime-bridge<br/>CUDA / NVML boundary]
    Cache[AoT Cache]
    Checkpoint[Checkpoint Store]

    Client --> Gateway
    Gateway --> Scheduler
    Scheduler <--> tikv
    Scheduler --> Node
    Node --> Workers
    Workers --> Runtime
    Workers --> Cache
    Workers --> Checkpoint
    Node --> Scheduler
```

## Workspace Layout

```text
crates/
  api-gateway/        HTTP ingress, admission control, task APIs, SSE, metrics
  global-scheduler/   queueing, dispatch, cluster state, gRPC control plane
  node-agent/         node-local execution, heartbeats, worker supervision
  gittins-engine/     scheduling math and policy logic
  proto-definitions/  protobuf contracts and tonic code generation
  runtime-bridge/     CUDA/NVML-facing boundary layer
  shared-utils/       config, tracing, metrics, admission logic
docs/
  ALGORITHM.md
  ARCHITECTURE_v4_FINAL.md
```

## Core Components

### `api-gateway`

The gateway is the public HTTP entry point. It is responsible for:

- request validation and normalization
- tier-aware admission control
- backpressure handling
- task submission to the scheduler
- task status lookups
- task event history queries
- SSE-based task event streaming
- Prometheus-style metrics

Default bind address:

- `127.0.0.1:8080`

### `global-scheduler`

The scheduler owns the global decision loop. It maintains job queues, computes dispatch order, selects nodes, persists job lifecycle state, and exposes cluster status.

Its responsibilities include:

- soft and hard queue handling
- fairness and quota accounting
- degraded and fallback dispatch tracking
- task event persistence and streaming
- node registration and cluster summaries
- tikv-backed distributed state
- tikv-based leader election

Default interfaces:

- gRPC: `127.0.0.1:50051`
- metrics: `127.0.0.1:9090`

### `node-agent`

The node agent represents one GPU node. It receives `ExecuteTask` requests, tracks local worker capacity, reports heartbeats, and supervises worker subprocesses.

Its responsibilities include:

- gRPC execution service
- periodic heartbeat reporting
- UDS-based worker dispatch
- worker subprocess supervision
- auto-restart of worker processes
- checkpoint generation
- AoT artifact materialization
- node-local metrics

Default interfaces:

- gRPC execution: `127.0.0.1:50052`
- metrics: `127.0.0.1:9091`

## Scheduling Design

The scheduling layer is derived from the algorithm document and implemented in `gittins-engine` plus `global-scheduler`.

The current scheduler uses a composite policy rather than a single FIFO or priority queue:

- ADAPT-style scoring
- confidence-weighted Gittins-like prioritization
- VFT fairness
- quota buckets by tier and workload size
- soft queue and hard-deadline queue separation
- normal, degraded-fallback, and full fallback dispatch modes
- tier-aware admission under cluster pressure

This allows the scheduler to make different choices for:

- low-latency interactive jobs
- quota-sensitive shared users
- premium traffic
- degraded-cluster conditions

## State Management Design

Two state backends are implemented:

- `InMemoryStateStore`
- `tikvStateStore`

The tikv path already supports:

- node heartbeat persistence
- lease-backed node TTL
- background lease keepalive
- watch-based node cache updates
- persisted job lifecycle state
- cluster-load reads from shared state
- leader election using tikv lock plus lease ownership

In tikv mode, only the elected leader runs the scheduler dispatch loop.

## Execution Design

The execution path is intentionally more realistic than a pure in-memory mock.

```mermaid
sequenceDiagram
    participant G as api-gateway
    participant S as global-scheduler
    participant N as node-agent
    participant W as worker subprocess

    G->>S: SubmitTask
    S->>N: ExecuteTask
    N->>W: UDS WorkerExecuteRequest
    W-->>N: log/cache/checkpoint response
    N->>S: UpdateTaskStatus(running)
    N->>S: ReportTaskEvent(worker_started/log/cache/checkpoint)
    N->>S: CompleteTask
    S-->>G: task state/event visibility
```

Current execution behavior:

- each worker is represented by a distinct local slot
- each worker has its own UDS socket path
- the node agent can supervise worker subprocesses and restart them
- worker execution emits structured task events
- worker execution materializes local AoT artifacts
- worker execution writes checkpoint files

This is still a prototype, but it already models real process and IPC boundaries.

## Control-Flow Diagrams

### Admission Control

```mermaid
sequenceDiagram
    participant C as Client
    participant G as api-gateway
    participant S as global-scheduler

    C->>G: POST /predict
    G->>S: GetClusterStatus
    S-->>G: queue depth, load, admission snapshot
    G->>G: evaluate tier-aware admission
    alt rejected at gateway
        G-->>C: 429 Too Many Requests
    else allowed
        G->>S: SubmitTask
        S->>S: re-check scheduler-side admission
        alt rejected at scheduler
            S-->>G: ResourceExhausted
            G-->>C: 429 Too Many Requests
        else accepted
            S-->>G: SubmitTaskResponse
            G-->>C: job_id + cluster_status
        end
    end
```

### Scheduler Leadership Failover

```mermaid
sequenceDiagram
    participant S1 as scheduler A
    participant S2 as scheduler B
    participant E as tikv

    S1->>E: lease_grant + lock
    E-->>S1: leadership acquired
    S1->>S1: run dispatch loop
    S2->>E: wait for leadership
    S1--xE: lease lost / process exits
    E-->>S2: lock becomes available
    S2->>E: acquire lock with lease
    E-->>S2: leadership acquired
    S2->>S2: run dispatch loop
```

### Worker Restart Flow

```mermaid
sequenceDiagram
    participant N as node-agent
    participant Sup as worker supervisor
    participant W as worker subprocess

    Sup->>W: spawn worker process
    W-->>Sup: pid registered
    W--xSup: process exits unexpectedly
    Sup->>Sup: mark unhealthy + increment restart counter
    Sup->>W: spawn replacement worker
    W-->>Sup: new pid registered
    N->>N: update effective healthy worker count
    N-->>Scheduler: reduced or restored capacity via heartbeat
```

## Observability

The project exposes both control-plane and execution-plane visibility.

### Metrics Endpoints

- Gateway: `GET /metrics`
- Scheduler: `GET /metrics`
- Node agent: `GET /metrics`

### Task-Level Visibility

- task status query
- task event history query
- gRPC task event stream
- HTTP SSE task event stream

### Cluster-Level Visibility

- queue depth
- cluster load
- per-tier queue depth
- per-size queue depth
- active nodes and free capacity
- node summaries
- admission state and reason
- dispatch mode counts

## HTTP API

### `api-gateway`

#### `GET /status`

Returns a basic service liveness payload.

#### `GET /admission`

Returns the current admission policy snapshot, including:

- `backpressure_level`
- `admission_reason`
- `free_admission`
- `pro_admission`
- `enterprise_admission`
- dispatch mode counters

#### `GET /metrics`

Returns Prometheus-style gateway metrics.

#### `POST /predict`

Submits a task to the scheduler.

Example request:

```json
{
  "user_id": "user-1",
  "space_id": "space-a",
  "tier": "pro",
  "gpu_size": "large",
  "duration_hint_secs": 5.0
}
```

Example response shape:

```json
{
  "job_id": "job-...",
  "node_id": "node-1",
  "slice_id": "node-1:3g.71gb:0",
  "timeout_secs": 8,
  "scheduler_loop_ms": 50,
  "cluster_status": {
    "queue_depth": 0,
    "cluster_load": 0.2,
    "backpressure_level": "normal",
    "admission_reason": "normal"
  }
}
```

#### `GET /tasks/:job_id`

Returns the current task lifecycle state and dispatch metadata.

#### `GET /tasks/:job_id/events`

Returns historical task events as JSON.

#### `GET /tasks/:job_id/events/stream`

Returns task events as Server-Sent Events.

## gRPC API

### `SchedulerControl`

Implemented in `proto-definitions/proto/scheduler.proto`.

RPCs:

- `SubmitTask`
- `ReportHeartbeat`
- `CompleteTask`
- `UpdateTaskStatus`
- `ReportTaskEvent`
- `GetTaskStatus`
- `GetTaskEvents`
- `StreamTaskEvents`
- `GetClusterStatus`

### `NodeExecution`

RPCs:

- `ExecuteTask`

## Configuration

The main configuration structs live in [crates/shared-utils/src/config.rs](crates/shared-utils/src/config.rs).

Important defaults:

- `GatewayConfig.bind_addr = 127.0.0.1:8080`
- `GatewayConfig.scheduler_endpoint = http://127.0.0.1:50051`
- `SchedulerConfig.grpc_bind_addr = 127.0.0.1:50051`
- `SchedulerConfig.metrics_bind_addr = 127.0.0.1:9090`
- `SchedulerConfig.state_backend = InMemory`
- `SchedulerConfig.tikv_endpoints = ["http://127.0.0.1:2379"]`
- `NodeAgentConfig.execution_bind_addr = 127.0.0.1:50052`
- `NodeAgentConfig.execution_endpoint = http://127.0.0.1:50052`
- `NodeAgentConfig.metrics_bind_addr = 127.0.0.1:9091`

## Quick Start

This repository is currently easiest to run in local development mode with the default in-memory scheduler backend.

### 1. Build And Test

```bash
cargo fmt --all
cargo test --workspace
```

### 2. Start The Scheduler

In one terminal:

```bash
cargo run -p global-scheduler
```

This starts:

- scheduler gRPC on `127.0.0.1:50051`
- scheduler metrics on `127.0.0.1:9090`

### 3. Start A Node Agent

In a second terminal:

```bash
cargo run -p node-agent
```

This starts:

- node execution gRPC on `127.0.0.1:50052`
- node metrics on `127.0.0.1:9091`
- a worker subprocess pool under `/tmp/zerotgpu`

### 4. Start The Gateway

In a third terminal:

```bash
cargo run -p api-gateway
```

This starts the HTTP ingress on:

- `127.0.0.1:8080`

### 5. Submit A Task

```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' \
  -d '{
    "user_id": "demo-user",
    "space_id": "demo-space",
    "tier": "pro",
    "gpu_size": "large",
    "duration_hint_secs": 5.0
  }'
```

### 6. Watch Task Events

```bash
curl http://127.0.0.1:8080/tasks/<job_id>/events
curl -N http://127.0.0.1:8080/tasks/<job_id>/events/stream
```

## Deployment Order

For local or containerized deployment, bring services up in this order:

1. `tikv`, if using the distributed state backend
2. `global-scheduler`
3. `node-agent` instances
4. `api-gateway`

Recommended readiness checks:

1. scheduler gRPC is listening before starting node agents
2. node agents are heartbeating before sending production traffic to the gateway
3. gateway `/admission` returns a reasonable policy snapshot before opening ingress

For a multi-node setup, each node agent should use a distinct:

- `node_id`
- `execution_bind_addr`
- `execution_endpoint`
- `metrics_bind_addr`
- `uds_root`

For tikv mode, the scheduler should be configured with:

- `state_backend = tikv`
- `tikv_endpoints`
- `tikv_prefix`
- `scheduler_id`

## Example Local Topologies

### Single-Node Development Topology

```mermaid
flowchart LR
    Gateway["api-gateway :8080"]
    Scheduler["global-scheduler :50051 /metrics :9090"]
    Node["node-agent :50052 /metrics :9091"]
    Workers["worker subprocesses<br/>/tmp/zerotgpu/*.sock"]

    Gateway --> Scheduler
    Scheduler --> Node
    Node --> Workers
```

### Distributed Topology With Shared State

```mermaid
flowchart LR
    Gateway["api-gateway"]
    SchedulerA["scheduler A"]
    SchedulerB["scheduler B"]
    tikv[(tikv)]
    Node1["node-agent 1"]
    Node2["node-agent 2"]

    Gateway --> SchedulerA
    Gateway --> SchedulerB
    SchedulerA <--> tikv
    SchedulerB <--> tikv
    SchedulerA --> Node1
    SchedulerA --> Node2
    SchedulerB --> Node1
    SchedulerB --> Node2
```

## Build And Test

From the repository root:

```bash
cargo fmt --all
cargo test --workspace
```

## HTTP Examples

### `GET /status`

Example:

```bash
curl http://127.0.0.1:8080/status
```

Response:

```json
{
  "service": "api-gateway",
  "status": "ok"
}
```

### `GET /admission`

Example:

```bash
curl http://127.0.0.1:8080/admission
```

Example response:

```json
{
  "backpressure_level": "normal",
  "admission_reason": "normal",
  "free_admission": "allow",
  "pro_admission": "allow",
  "enterprise_admission": "allow",
  "normal_dispatches": 0,
  "degraded_dispatches": 0,
  "fallback_dispatches": 0
}
```

### `POST /predict`

Example:

```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' \
  -d '{
    "user_id": "user-1",
    "space_id": "space-a",
    "tier": "pro",
    "gpu_size": "large",
    "duration_hint_secs": 5.0
  }'
```

Example success response:

```json
{
  "job_id": "job-123",
  "node_id": "node-local",
  "slice_id": "node-local:3g.71gb:0",
  "timeout_secs": 8,
  "scheduler_loop_ms": 50,
  "cluster_status": {
    "queue_depth": 0,
    "cluster_load": 0.2,
    "backpressure_level": "normal",
    "admission_reason": "normal",
    "active_nodes": 1
  }
}
```

### `GET /tasks/:job_id`

Example:

```bash
curl http://127.0.0.1:8080/tasks/job-123
```

Example response:

```json
{
  "job_id": "job-123",
  "status": "completed",
  "node_id": "node-local",
  "slice_id": "node-local:3g.71gb:0",
  "actual_secs": 1.0,
  "dispatch_mode": "normal"
}
```

### `GET /tasks/:job_id/events`

Example:

```bash
curl http://127.0.0.1:8080/tasks/job-123/events
```

Example response:

```json
{
  "events": [
    {
      "job_id": "job-123",
      "seq": 1,
      "kind": "queued",
      "message": "job accepted into scheduler",
      "emitted_at_secs": 1710000000.0
    },
    {
      "job_id": "job-123",
      "seq": 2,
      "kind": "dispatched",
      "message": "job dispatched to node-local on node-local:3g.71gb:0",
      "emitted_at_secs": 1710000000.1
    }
  ]
}
```

### `GET /tasks/:job_id/events/stream`

Example:

```bash
curl -N http://127.0.0.1:8080/tasks/job-123/events/stream
```

Example event shape:

```text
event: worker_log
data: {"job_id":"job-123","seq":4,"message":"worker=0 slice=3g.71gb:0 ...","emitted_at_secs":1710000000.2}
```

### `GET /metrics`

Example:

```bash
curl http://127.0.0.1:8080/metrics
```

Example output fragment:

```text
zerotgpu_gateway_backpressure_level{level="normal"} 1
zerotgpu_gateway_cluster_load 0.2
zerotgpu_gateway_queue_depth 0
```

## gRPC Contract Summary

### SchedulerControl

Key request/response roles:

- `SubmitTask`
  - submit a new inference-like task
- `ReportHeartbeat`
  - register or refresh node capacity
- `CompleteTask`
  - mark a task finished
- `UpdateTaskStatus`
  - push lifecycle transitions such as `running` or `failed`
- `ReportTaskEvent`
  - send structured task events
- `GetTaskStatus`
  - query lifecycle state
- `GetTaskEvents`
  - fetch historical task events
- `StreamTaskEvents`
  - subscribe to event stream
- `GetClusterStatus`
  - fetch scheduling and capacity summary

### NodeExecution

- `ExecuteTask`
  - invoked by the scheduler on the selected node agent
  - causes the node agent to reserve a worker and forward the task to a worker-specific UDS socket

## Example Development Workflow

1. Start the scheduler.
2. Start one or more node agents.
3. Start the gateway.
4. Submit a task through `/predict`.
5. Poll `/tasks/:job_id` or stream `/tasks/:job_id/events/stream`.
6. Inspect `/metrics` on all three layers if behavior is unexpected.

## Current Implementation Status

Implemented:

- end-to-end gateway -> scheduler -> node-agent flow
- tikv-backed state storage and scheduler leadership
- tonic event streaming
- HTTP task event history and SSE streaming
- worker subprocess pool with supervision and restart tracking
- UDS worker execution
- checkpoint and AoT artifact materialization
- metrics at all three service layers
- workspace-wide tests

Partially implemented:

- CUDA and NVML integration through boundary wrappers rather than full native runtime bindings
- execution runtime suitable for prototyping, not full GPU production orchestration

Not yet complete:

- real CUDA FFI and production NVML integration
- full MIG provisioning/orchestration
- multi-tier remote cache hierarchy
- checkpoint restore and migration workflows
- worker failure classification and rate-limited restart policy

## Documents

The repository includes both code and design documentation:

- [ARCHITECTURE_v4_FINAL.md](docs/ARCHITECTURE_v4_FINAL.md)
- [ALGORITHM.md](docs/ALGORITHM.md)
- [REDME.md](REDME.md) for an additional narrative overview
- [docs/API.md](docs/API.md) for HTTP and gRPC details
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for startup order and deployment notes

## Summary

ZeroTGPU is not a toy queue and not yet a finished production GPU platform. It sits in the middle: a serious systems prototype that already implements distributed coordination, policy-aware scheduling, realistic execution boundaries, and end-to-end observability. The codebase is structured so the remaining work can focus on hardening runtime backends rather than rebuilding the control plane.
