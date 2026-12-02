# ZeroTGPU API Reference

This document describes the public HTTP and internal gRPC surfaces currently implemented in the ZeroTGPU workspace.

The gateway exposes both the prototype `/predict` task API and a ZeroGPU-shaped
Device API plus Space lifecycle routes. The device routes follow the wire shape
required by the Hugging Face `spaces` client, but they are bound to signed
ZeroTGPU placement identities and have not passed the conformance harness. The
target contracts and the compatibility levels are specified in
[HF_ZEROGPU_COMPAT_SPEC.md](HF_ZEROGPU_COMPAT_SPEC.md); the current implementation
remains L0 and must not be advertised as HF ZeroGPU-compatible. In the target
platform, Plombir owns public Hub authentication/authorization and ZeroTGPU
provides a private runtime control API plus the Space-sidecar Device API.

## HTTP API

The HTTP ingress is provided by `api-gateway` and, by default, listens on `127.0.0.1:8080`.

### `GET /status`

Purpose:

- simple liveness check for the gateway process

Example response:

```json
{
  "service": "api-gateway",
  "status": "ok"
}
```

### `GET /admission`

Purpose:

- inspect the current admission policy snapshot
- understand whether `free`, `pro`, or `enterprise` traffic is currently allowed

Example response:

```json
{
  "queue_depth": 0,
  "cluster_load": 0.2,
  "backpressure_level": "normal",
  "admission_reason": "normal",
  "free_admission": "allow",
  "pro_admission": "allow",
  "enterprise_admission": "allow",
  "normal_dispatches": 0,
  "degraded_dispatches": 0,
  "fallback_dispatches": 0,
  "xlarge_p95_wait_secs": 0.0
}
```

### `GET /metrics`

Purpose:

- expose Prometheus-style gateway metrics

Selected metrics:

- `zerotgpu_gateway_backpressure_level`
- `zerotgpu_gateway_admission_tier`
- `zerotgpu_gateway_dispatch_mode_total`
- `zerotgpu_gateway_cluster_load`
- `zerotgpu_gateway_queue_depth`

### `POST /predict`

Purpose:

- submit a task to the scheduler

Request body:

```json
{
  "user_id": "user-1",
  "space_id": "space-a",
  "tier": "pro",
  "gpu_size": "large",
  "duration_hint_secs": 5.0,
  "image_ref": "registry.example/demo:latest",
  "env_vars": {},
  "secrets": {}
}
```

Request fields:

- `user_id`
  - tenant/user identity for fairness and quota accounting
- `space_id`
  - workload or namespace identity
- `tier`
  - one of `free`, `pro`, `enterprise`
- `gpu_size`
  - one of `large`, `xlarge`
- `duration_hint_secs`
  - scheduling hint used by the algorithmic policy
- `image_ref`
  - optional container image for the task
- `env_vars`
  - optional environment variables passed to the worker
- `secrets`
  - optional secret references passed to the worker

Headers that influence behavior:

- `Authorization: Bearer <token>`
  - can override effective tier for admission handling
- `x-queue-depth`
- `x-cluster-load`
- `x-degraded-dispatches`
- `x-fallback-dispatches`
  - useful for testing and policy injection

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
    "free_queue_depth": 0,
    "pro_queue_depth": 0,
    "enterprise_queue_depth": 0,
    "large_queue_depth": 0,
    "xlarge_queue_depth": 0,
    "active_nodes": 1,
    "free_large_capacity": 6,
    "free_xlarge_capacity": 1,
    "total_free_capacity": 7,
    "normal_dispatches": 0,
    "degraded_dispatches": 0,
    "fallback_dispatches": 0,
    "backpressure_level": "normal",
    "admission_reason": "normal",
    "free_admission": "allow",
    "pro_admission": "allow",
    "enterprise_admission": "allow",
    "nodes": []
  }
}
```

Common status codes:

- `200 OK`
- `429 TOO MANY REQUESTS`
  - rejected by admission control or scheduler pressure policy
- `502 BAD GATEWAY`
  - scheduler unavailable or upstream execution error
- `408 REQUEST TIMEOUT`
  - deadline exceeded on submission path

### `GET /tasks/{job_id}`

Purpose:

- query task lifecycle state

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

Status values currently observed:

- `queued`
- `dispatched`
- `running`
- `completed`
- `failed`

Dispatch mode values currently observed:

- `normal`
- `degraded_fallback`
- `fallback`

### `GET /tasks/{job_id}/events`

Purpose:

- return historical task events as JSON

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
      "kind": "worker_started",
      "message": "worker 0 accepted 3g.71gb:0",
      "emitted_at_secs": 1710000000.1
    }
  ]
}
```

Representative event kinds:

- `queued`
- `dispatched`
- `running`
- `worker_started`
- `worker_log`
- `worker_cache_ready`
- `worker_checkpoint_saved`
- `worker_completed`
- `worker_failed`
- `completed`
- `dispatch_error`

### `GET /tasks/{job_id}/events/stream`

Purpose:

- stream task events as Server-Sent Events

Example event:

```text
event: worker_log
data: {"job_id":"job-123","seq":4,"message":"worker=0 slice=3g.71gb:0 ...","emitted_at_secs":1710000000.2}
```

### Device API and Space routes

The `{identity}` path segment is a signed JWT issued by the gateway and bound
to a Space id, revision and placement epoch. The gateway and scheduler share
the signing secret (`ZEROTGPU_DEVICE_API_SIGNING_SECRET`).

Routes:

- `POST /device/{identity}/startup-report`
  - mark a Space runtime ready to accept device grants
- `POST /device/{identity}/schedule`
  - immediately grant a GPU lease or return an SSE queue stream
- `POST /device/{identity}/allow`
  - bind a grant to the requesting worker PID
- `POST /device/{identity}/release`
  - release a grant; repeated releases are idempotent
- `GET /queue-size`
  - current queue depth as a JSON number
- `GET|PUT /spaces/{space_id}`
  - read or upsert a Space record
- `POST /spaces/{space_id}/deploy`
  - start the Space container on a selected node
- `POST /spaces/{space_id}/stop`
  - drain grants and stop the Space container
- `GET /spaces/{space_id}/audit`
  - query Space audit events
- `GET /tasks/{job_id}/result` and `GET /results/{job_id}`
  - read the stored task result payload

Immediate grants use camelCase fields:

```json
{
  "idle": true,
  "nvidiaIndex": 0,
  "nvidiaUUID": "MIG-...",
  "allowToken": "zt_lease_..."
}
```

Responses may carry `x-approve-result`, `x-queuing-reason` and
`x-authenticated` headers as defined in
[HF_ZEROGPU_COMPAT_SPEC.md](HF_ZEROGPU_COMPAT_SPEC.md). Queued responses use
`Content-Type: text/event-stream`; quota errors use `application/json`.

## gRPC API

The control-plane contracts are defined in
[crates/proto-definitions/proto/scheduler.proto](../crates/proto-definitions/proto/scheduler.proto).
Non-loopback gRPC connections require mTLS: set
`ZEROTGPU_GRPC_MTLS_ENABLED=true` with the CA and identity paths, and configure
`ZEROTGPU_GRPC_ALLOWED_PEER_CERT_SHA256` as an explicit leaf-certificate
allowlist. See [DEPLOYMENT.md](DEPLOYMENT.md).

### Service: `SchedulerControl`

Default endpoint:

- `127.0.0.1:50051`

RPCs:

- `SubmitTask(SubmitTaskRequest) -> SubmitTaskResponse`
- `ReportHeartbeat(NodeHeartbeat) -> Ack`
- `CompleteTask(CompleteTaskRequest) -> Ack`
- `UpdateTaskStatus(UpdateTaskStatusRequest) -> Ack`
- `ReportTaskEvent(ReportTaskEventRequest) -> Ack`
- `GetTaskStatus(GetTaskStatusRequest) -> TaskStatusResponse`
- `GetTaskEvents(GetTaskStatusRequest) -> TaskEventsResponse`
- `StreamTaskEvents(GetTaskStatusRequest) -> stream TaskEvent`
- `GetClusterStatus(GetClusterStatusRequest) -> ClusterStatusResponse`
- `GetSpacePlacement(GetSpacePlacementRequest) -> SpacePlacementResponse`
- `ClaimSpacePlacement(ClaimSpacePlacementRequest) -> SpacePlacementResponse`
- `TransitionSpacePlacement(TransitionSpacePlacementRequest) -> SpacePlacementResponse`
- `ScheduleDeviceGrant(ScheduleDeviceGrantRequest) -> ScheduleDeviceGrantResponse`
- `EnqueueDeviceScheduleTicket(EnqueueDeviceScheduleTicketRequest) -> DeviceScheduleTicketResponse`
- `GetDeviceScheduleTicket(GetDeviceScheduleTicketRequest) -> DeviceScheduleTicketResponse`
- `GetDeviceGrant(GetDeviceGrantRequest) -> DeviceGrantResponse`
- `ReleaseDeviceGrant(ReleaseDeviceGrantRequest) -> ReleaseDeviceGrantResponse`
- `AllowDeviceGrant(AllowDeviceGrantRequest) -> AllowDeviceGrantResponse`
- `RevokeDeviceGrant(RevokeDeviceGrantRequest) -> RevokeDeviceGrantResponse`
- `ListDeviceGrants(ListDeviceGrantsRequest) -> ListDeviceGrantsResponse`

Important messages:

- `SubmitTaskRequest`
  - user identity, space identity, tier, GPU size, and duration hint
- `NodeHeartbeat`
  - node capacity and runtime health
- `TaskStatusResponse`
  - lifecycle state, node, slice, actual duration, dispatch mode
- `TaskEvent`
  - ordered task event stream item
- `ClusterStatusResponse`
  - queue stats, capacity stats, node summaries, admission state, dispatch counters

### Service: `NodeExecution`

Default endpoint:

- `127.0.0.1:50052`

RPCs:

- `ExecuteTask(ExecuteTaskRequest) -> ExecuteTaskResponse`
- `StartSpace(StartSpaceRequest) -> StartSpaceResponse`
- `StopSpace(StopSpaceRequest) -> StopSpaceResponse`
- `AuthorizeDeviceGrant(AllowDeviceGrantRequest) -> AllowDeviceGrantResponse`
- `RevokeDeviceGrant(RevokeDeviceGrantRequest) -> RevokeDeviceGrantResponse`

### Service: `RaftService`

Internal scheduler-coordination RPCs:

- `AppendEntries(RaftRequest) -> RaftResponse`
- `InstallSnapshot(RaftRequest) -> RaftResponse`
- `Vote(RaftRequest) -> RaftResponse`

`ExecuteTask` is invoked by the scheduler against the selected node agent. The node agent then:

1. reserves a worker from the local pool
2. forwards the request over a worker-specific UDS socket
3. emits structured task events back to the scheduler
4. updates lifecycle state and completion

## API Usage Notes

- The HTTP gateway is the intended public entry point.
- The scheduler gRPC surface is currently the authoritative internal API.
- The node-execution gRPC service should be considered an internal service boundary.
- The event APIs are the best place to observe execution details such as cache materialization and checkpoint generation.
