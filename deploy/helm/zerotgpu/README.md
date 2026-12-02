# ZeroTGPU Helm Chart

This Helm chart deploys ZeroTGPU, a distributed GPU scheduling system with ADAPT algorithm, on Kubernetes.

## Prerequisites

- Kubernetes 1.20+
- Helm 3.0+
- NVIDIA GPU Operator installed
- A TiKV cluster reachable from the scheduler (`tikv_pd_endpoints`, default `127.0.0.1:2379`)

This chart currently renders only the gateway deployment. Scheduler and node
agent must be deployed with the static manifests in `deploy/k8s/`; the `etcd`
and monitoring values below are retained for compatibility but have no rendered
resources.

## Installation

### Quick Start

```bash
# Add the ZeroTGPU Helm repository (if published)
helm repo add zerotgpu https://charts.zerotgpu.io
helm repo update

# Install with default values
helm install zerotgpu zerotgpu/zerotgpu

# Install with custom values
helm install zerotgpu zerotgpu/zerotgpu -f custom-values.yaml
```

### Local Installation

```bash
# From the repository root
helm install zerotgpu ./deploy/helm/zerotgpu
```

## Configuration

### Key Configuration Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `gateway.replicaCount` | Number of gateway replicas | `3` |
| `gateway.deviceApi.baseUrl` | HTTPS base URL for Space Device API startup reports | `""` |
| `gateway.deviceApi.maxDurationSeconds` | Maximum accepted `durationSeconds` per GPU request | `120` |
| `gateway.deviceApi.signingSecret.existingSecret` | Existing Kubernetes Secret containing the shared signing key | `""` |
| `gateway.deviceApi.signingSecret.key` | Key in the existing Secret | `device-api-signing-secret` |
| `gateway.grpcTls.existingSecret` | Gateway client certificate and trusted CA Secret | `zerotgpu-gateway-grpc-tls` |
| `gateway.grpcTls.schedulerServerName` | DNS SAN checked for the scheduler gRPC server | `zerotgpu-scheduler` |
| `gateway.grpcTls.nodeAgentServerName` | DNS SAN checked for node-agent gRPC servers | `zerotgpu-node-agent` |
| `scheduler.replicaCount` | Number of scheduler replicas | `2` |
| `nodeAgent.enabled` | Enable node agent DaemonSet | `true` |
| `etcd.*` | Legacy values; no etcd resources are rendered and the scheduler does not read etcd settings | — |
| `s3.enabled` | Enable S3 L3 cache | `false` |

The scheduler's state backend is selected through its JSON config
(`state_backend`, `tikv_pd_endpoints`), not through these values.

### gRPC mTLS

The gateway chart requires `gateway.grpcTls.existingSecret` and always configures
gRPC with mTLS. The referenced Secret must contain the trusted internal CA and
the gateway client identity under the configured keys (`ca.crt`, `tls.crt`,
`tls.key` by default). Scheduler and node-agent deployments must use certificates
signed by that CA, require client certificates from the same controlled CA, and
listen on TLS-enabled gRPC endpoints. Server certificates must contain the
configured DNS SANs. Use distinct workload certificates and restrict CA issuance
to the service identities that are allowed to connect.

The raw Kubernetes manifests reference `zerotgpu-gateway-grpc-tls`,
`zerotgpu-scheduler-grpc-tls`, and `zerotgpu-node-agent-grpc-tls`; each should
contain `ca.crt`, `tls.crt`, and `tls.key`. Scheduler and node-agent Secrets
must also contain `allowed-peer-cert-sha256`, a comma-separated lowercase
SHA-256 fingerprint allowlist of authorized client leaf certificates (hex
colons are accepted). Scheduler's list must include its authorized Gateway,
Node Agent, and Raft peer certificates; Node Agent's list should include only
the authorized Gateway certificate. Keep these allowlists current during
certificate rotation. The raw manifests read the signing key from the
`signing-secret` key of the `zerotgpu-device-api` Secret; this chart reads the
key configured by `gateway.deviceApi.signingSecret.key` (default
`device-api-signing-secret`). The scheduler must use the same secret value, but
this chart does not render a scheduler Deployment.

### Example: Production Configuration

```yaml
# production-values.yaml
gateway:
  replicaCount: 5
  deviceApi:
    baseUrl: "https://zerotgpu.example.com"
    maxDurationSeconds: 120
    signingSecret:
      existingSecret: "zerotgpu-device-api"
      key: "device-api-signing-secret"
  autoscaling:
    enabled: true
    minReplicas: 3
    maxReplicas: 20
  resources:
    limits:
      cpu: 4000m
      memory: 4Gi
    requests:
      cpu: 1000m
      memory: 1Gi

scheduler:
  replicaCount: 3
  config:
    schedulerLoopMs: 50
    hardDeadlineSecs: 300
    p95HintSecs: 60.0
  resources:
    limits:
      cpu: 8000m
      memory: 8Gi
    requests:
      cpu: 2000m
      memory: 2Gi

nodeAgent:
  config:
    aotCacheMaxBytes: 1099511627776  # 1TB
  resources:
    limits:
      cpu: 16000m
      memory: 32Gi

# The scheduler uses TiKV via its JSON config, not the legacy etcd values.

s3:
  enabled: true
  bucket: "zerotgpu-prod-cache"
  region: "us-west-2"
  existingSecret: "zerotgpu-s3-credentials"

prometheus:
  enabled: true
  serviceMonitor:
    enabled: true

grafana:
  enabled: true
  dashboards:
    enabled: true

ingress:
  enabled: true
  className: "nginx"
  annotations:
    cert-manager.io/cluster-issuer: "letsencrypt-prod"
  hosts:
    - host: zerotgpu.example.com
      paths:
        - path: /
          pathType: Prefix
  tls:
    - secretName: zerotgpu-tls
      hosts:
        - zerotgpu.example.com
```

ZeroGPU-enabled Spaces require `gateway.deviceApi.baseUrl` and the referenced
Secret key to be configured. The signing key must contain at least 32 bytes and
must be identical across all Gateway replicas. The chart does not create or
populate this Secret. Production deployments must terminate HTTPS at the
configured Device API URL; loopback HTTP is intended only for local testing.

Before deploying the Node Agent, configure MIG through the NVIDIA GPU Operator
and wait for the node label `nvidia.com/mig.config.state=success`. The agent
does not create or reset MIG instances, and its worker pool is built from
driver-reported MIG UUIDs and profiles at startup. Nodes without a discovered
profile providing at least 48 GB of isolated memory fail closed and are not
eligible for GPU work. Profile names and supported combinations are hardware-
and driver-specific; do not copy H200 layouts onto RTX PRO 6000 nodes.

The node must also have a current NVIDIA CDI spec in `/var/run/cdi` that lists
the configured MIG instances. Regenerate the spec after applying a MIG layout;
NVIDIA's automatic CDI refresh does not detect MIG reconfiguration. The
Node Agent mounts this spec read-only and launches each task with the CDI name
for exactly one discovered MIG instance. User-supplied
`NVIDIA_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`, and
`NVIDIA_DRIVER_CAPABILITIES` values are rejected for GPU tasks.

### Example: Development Configuration

```yaml
# dev-values.yaml
gateway:
  replicaCount: 1
  resources:
    limits:
      cpu: 1000m
      memory: 1Gi
    requests:
      cpu: 200m
      memory: 256Mi

scheduler:
  replicaCount: 1
  resources:
    limits:
      cpu: 2000m
      memory: 2Gi
    requests:
      cpu: 500m
      memory: 512Mi

# TiKV must be reachable from the scheduler; no chart resources are rendered.

s3:
  enabled: false

prometheus:
  enabled: false

grafana:
  enabled: false
```

## Upgrading

```bash
# Upgrade to a new version
helm upgrade zerotgpu zerotgpu/zerotgpu -f custom-values.yaml

# Rollback to previous version
helm rollback zerotgpu
```

## Uninstallation

```bash
helm uninstall zerotgpu
```

## Monitoring

The chart does not render ServiceMonitor, alert-rule or Grafana dashboard
resources. The `prometheus` and `grafana` values are currently inert. Metrics
are exposed directly by the services:

- Gateway: `:8080/metrics`
- Scheduler: `:9090/metrics`
- Node Agent: `:9091/metrics`

`50051` and `50052` are gRPC ports, not metrics ports. JSON dashboard definitions
are available under `deploy/grafana/dashboards/` but must be imported manually.

## Troubleshooting

### Check Pod Status

```bash
kubectl get pods -l app.kubernetes.io/name=zerotgpu
```

### View Logs

```bash
# Gateway logs
kubectl logs -l app.kubernetes.io/component=gateway -f

# Scheduler logs
kubectl logs -l app.kubernetes.io/component=scheduler -f

# Node Agent logs
kubectl logs -l app.kubernetes.io/component=node-agent -f
```

### Check Cluster Status

```bash
# Port forward to gateway
kubectl port-forward svc/zerotgpu-gateway 8080:8080

# Liveness, admission snapshot and device queue depth
curl http://localhost:8080/status
curl http://localhost:8080/admission
curl http://localhost:8080/queue-size

# Detailed cluster status is available via the scheduler gRPC GetClusterStatus RPC
```

### Common Issues

#### GPU Not Detected

Ensure NVIDIA GPU Operator is installed:

```bash
kubectl get pods -n gpu-operator
```

#### TiKV Connection Failed

The scheduler connects to TiKV PD through `tikv_pd_endpoints` in its JSON config.
Verify the PD endpoint is reachable from the scheduler pod and that `state_backend`
is set to the TiKV variant; no etcd StatefulSet is deployed.

#### High Queue Depth

Scale up node agents or increase GPU capacity:

Node agents run as a DaemonSet in `deploy/k8s/node-agent-daemonset.yaml`. Add GPU
nodes to the pool (or adjust its node selector/tolerations) rather than scaling a
Deployment.

## Support

Open an issue in this repository; no hosted documentation or support mailbox is
configured.
