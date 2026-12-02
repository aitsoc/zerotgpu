# ZeroTGPU Helm Chart

This Helm chart deploys ZeroTGPU, a distributed GPU scheduling system with ADAPT algorithm, on Kubernetes.

## Prerequisites

- Kubernetes 1.20+
- Helm 3.0+
- NVIDIA GPU Operator installed
- StorageClass for persistent volumes (for etcd)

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
| `etcd.replicaCount` | Number of etcd replicas | `3` |
| `s3.enabled` | Enable S3 L3 cache | `false` |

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
certificate rotation. The gateway and scheduler must also read the same
`signing-secret` key from the `zerotgpu-device-api` Secret.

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
      key: "signing-key"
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

etcd:
  persistence:
    enabled: true
    size: 50Gi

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

etcd:
  replicaCount: 1
  persistence:
    enabled: false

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

### Prometheus Metrics

The chart includes ServiceMonitor resources for Prometheus Operator. Metrics are exposed on:

- Gateway: `:8080/metrics`
- Scheduler: `:50051/metrics`
- Node Agent: `:50052/metrics`

### Grafana Dashboards

Three pre-configured dashboards are included:

1. **Scheduling Performance**: Queue depth, dispatch latency, throughput
2. **Resource Status**: GPU utilization, memory, temperature, power
3. **Fairness Metrics**: VFT slack, quota usage, tier distribution

### Alerts

Prometheus alert rules are included for:

- High GPU utilization (>90% for 5min)
- High queue depth (>100 for 10min)
- Node heartbeat missing
- Worker pool degraded
- Low VFT slack ratio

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

# Query cluster status
curl http://localhost:8080/api/v1/cluster/status
```

### Common Issues

#### GPU Not Detected

Ensure NVIDIA GPU Operator is installed:

```bash
kubectl get pods -n gpu-operator
```

#### etcd Connection Failed

Check etcd StatefulSet:

```bash
kubectl get statefulset zerotgpu-etcd
kubectl logs zerotgpu-etcd-0
```

#### High Queue Depth

Scale up node agents or increase GPU capacity:

```bash
# Scale node agents (if using node pool)
kubectl scale deployment zerotgpu-node-agent --replicas=10
```

## Support

For issues and questions:

- GitHub Issues: https://github.com/your-org/zerotgpu/issues
- Documentation: https://docs.zerotgpu.io
- Email: support@zerotgpu.io
