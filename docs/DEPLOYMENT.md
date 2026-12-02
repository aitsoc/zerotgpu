# ZeroTGPU Deployment Guide

This document describes practical deployment patterns for running ZeroTGPU in local development or a small distributed environment.

## Deployment Modes

### Mode 1: Local In-Memory Development (optional)

The scheduler defaults to TiKV, so this mode must be selected explicitly with a
JSON configuration that sets the in-memory state backend. The gateway defaults
to in-memory state. Use this mode when you want a fast, single-machine setup.

Characteristics:

- no external tikv required
- scheduler state is in-memory
- one scheduler instance
- one or more node agents
- HTTP gateway for ingress

### Mode 2: Distributed Scheduler With Tikv (default)

This is the default mode. It provides shared state, node TTL, and scheduler
leader election.

Characteristics:

- scheduler state stored in tikv
- multiple scheduler instances are possible
- only the elected scheduler leader dispatches work
- node heartbeats persist in shared state

## Default Ports

- `api-gateway`: `127.0.0.1:8080`
- `global-scheduler` gRPC: `127.0.0.1:50051`
- `global-scheduler` metrics: `127.0.0.1:9090`
- `node-agent` gRPC: `127.0.0.1:50052`
- `node-agent` metrics: `127.0.0.1:9091`
- TiKV PD (`tikv_pd_endpoints`): `127.0.0.1:2379`

## gRPC Transport Security

Local development may use plaintext gRPC only when both the client endpoint and
server bind address are loopback. Any non-loopback gRPC connection requires
`ZEROTGPU_GRPC_MTLS_ENABLED=true`, a trusted CA file, and a client certificate
and key. Configure them with `ZEROTGPU_GRPC_CA_CERT_PATH`,
`ZEROTGPU_GRPC_IDENTITY_CERT_PATH` and
`ZEROTGPU_GRPC_IDENTITY_KEY_PATH`. Scheduler and node-agent servers request and
verify client certificates against that CA. Client-side server-name checks use
`ZEROTGPU_GRPC_SCHEDULER_SERVER_NAME` and
`ZEROTGPU_GRPC_NODE_AGENT_SERVER_NAME`. Device API deployments additionally use
`ZEROTGPU_DEVICE_API_SIGNING_SECRET`, `ZEROTGPU_DEVICE_API_BASE_URL` and
`ZEROTGPU_DEVICE_API_MAX_DURATION_SECS`.

For Kubernetes, mount a separate workload certificate Secret into each service.
Each Secret must provide `ca.crt`, `tls.crt`, and `tls.key`; the static manifests
expect `zerotgpu-gateway-grpc-tls`, `zerotgpu-scheduler-grpc-tls`, and
`zerotgpu-node-agent-grpc-tls`. Server certificates must include the DNS SAN
matching the corresponding `ZEROTGPU_GRPC_*_SERVER_NAME`. Set
`ZEROTGPU_SCHEDULER_ENDPOINT` and `ZEROTGPU_EXECUTION_ENDPOINT` to `https://`
URLs, and configure the gRPC listeners on routable addresses. Gateway and
Scheduler also require the same `ZEROTGPU_DEVICE_API_SIGNING_SECRET` value for
persisted Device API queue tickets.

mTLS verifies certificates against the configured CA, client-side server name
verification checks the expected DNS SAN, and Scheduler/Node Agent servers
require an exact SHA-256 leaf-certificate allowlist in
`ZEROTGPU_GRPC_ALLOWED_PEER_CERT_SHA256`. Scheduler's allowlist must include
authorized Gateway, Node Agent, and Raft peer certificates; Node Agent's must
include only authorized Gateway certificates. Update fingerprints during
certificate rotation. Do not share private keys across workloads.

This policy covers tonic gRPC endpoints only. D-Engine RPC and Chitchat UDP
discovery are not protected by this mTLS configuration and must remain on a
separately isolated control-plane network until those transports gain
authentication and encryption.

## Startup Order

### In-Memory Mode

1. start `global-scheduler`
2. start one or more `node-agent` processes
3. start `api-gateway`
4. verify `/admission` and `/metrics`
5. send traffic through `/predict`

### Tikv Mode

1. start `tikv`
2. start one or more `global-scheduler` instances
3. start one or more `node-agent` instances
4. start `api-gateway`
5. verify that at least one scheduler is leader and node heartbeats appear

## Suggested Local Commands

### Scheduler

```bash
cargo run -p global-scheduler
```

### Node Agent

```bash
cargo run -p node-agent
```

### Gateway

```bash
cargo run -p api-gateway
```

## Multi-Node Checklist

Each node agent should have unique values for:

- `node_id`
- `execution_bind_addr`
- `execution_endpoint`
- `metrics_bind_addr`
- `uds_root`

Each scheduler instance in tikv mode should have a unique:

- `scheduler_id`

Shared scheduler values in tikv mode should include:

- `state_backend`: `"ti-k-v"` in JSON (the `StateBackend::TiKV` variant uses serde kebab-case)
- `tikv_pd_endpoints`
- `scheduler_id`
- `raft_node_id`
- `raft_peers`
- `chitchat_listen_addr`
- `chitchat_seeds`
- `d_engine_config_raw`
- `device_api_signing_secret`

The gateway's equivalent prefix setting is `space_store_prefix` (default
`"zerotgpu:gateway"`); there is no `tikv_prefix` field.

## ZeroGPU Node Agent Requirements

ZeroGPU Spaces require a Linux GPU node with cgroup v2, rootful Podman, current NVIDIA CDI
specifications, and a Node Agent running as root with the host cgroup hierarchy and GPU
device nodes available. The Node Agent image builds its cgroup-device eBPF program with
Clang and starts fail-closed if it cannot attach the deny policy. Deploy the agent
privileged with `/sys/fs/cgroup` mounted read-write; do not run this configuration on
macOS or in an unprivileged/rootless container.

The Node Agent places ZeroGPU Space containers under `/sys/fs/cgroup/zerotgpu`, injects
their assigned CDI devices, and only enables GPU access for a validated grant cgroup.
Stopping a Space drains and revokes its active grants before stopping its container.
These runtime controls still require validation on the target Linux kernel, NVIDIA/MIG
inventory, and Podman/CDI versions before the deployment can be considered production
accepted.

## Health And Readiness Checks

### Gateway

- `GET /status`
- `GET /admission`
- `GET /metrics`

### Scheduler

- gRPC `GetClusterStatus`
- HTTP `/metrics`

### Node Agent

- HTTP `/metrics`
- heartbeat visible in scheduler cluster status

## Failure Domains

### Scheduler Leader Failure

If the active scheduler leader exits:

1. its tikv lease expires or lock ownership is lost
2. another scheduler instance can acquire leadership
3. the new leader resumes the dispatch loop
4. node heartbeats remain in tikv-backed state

### Node Failure

If a node agent stops heartbeating:

1. node state becomes stale
2. scheduler selection logic avoids stale nodes
3. tikv-backed node key expires after TTL

### Worker Failure

If a worker subprocess exits:

1. the worker supervisor marks it unhealthy
2. the worker is restarted automatically
3. node metrics expose restart counters and per-worker health
4. effective capacity is reduced until the worker is healthy again

## Operational Notes

- The scheduler defaults to TiKV state with `tikv_pd_endpoints = ["127.0.0.1:2379"]`; in-memory mode must be selected explicitly via JSON config. The gateway defaults to in-memory state.
- Worker subprocess output is currently suppressed by design; use task events and metrics for visibility.
- AoT cache artifacts and checkpoints are written to local filesystem paths under the configured `uds_root` and `/tmp/zerotgpu/checkpoints`.
- Endpoints, gRPC mTLS and Device API settings are loaded from environment variables; config files are selected with `ZEROTGPU_GATEWAY_CONFIG`, `ZEROTGPU_SCHEDULER_CONFIG` and `ZEROTGPU_NODE_AGENT_CONFIG`. The state backend itself still requires a JSON config or its default.
- The static scheduler manifest still sets `ZEROTGPU_STATE_BACKEND=etcd`, `ZEROTGPU_ETCD_ENDPOINTS` and `ZEROTGPU_SCHEDULER_ID`, and the node-agent manifest sets `ZEROTGPU_NODE_ID`; these variables are not read by the current code and have no effect. Supply a JSON config instead.

## Example Validation Flow

After all services are up:

1. `curl http://127.0.0.1:8080/status`
2. `curl http://127.0.0.1:8080/admission`
3. `curl http://127.0.0.1:9090/metrics`
4. `curl http://127.0.0.1:9091/metrics`
5. submit a task through `/predict`
6. stream `/tasks/{job_id}/events/stream`
7. confirm node and dispatch metrics change as expected
