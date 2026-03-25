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
| `scheduler.replicaCount` | Number of scheduler replicas | `2` |
| `nodeAgent.enabled` | Enable node agent DaemonSet | `true` |
| `etcd.replicaCount` | Number of etcd replicas | `3` |
| `s3.enabled` | Enable S3 L3 cache | `false` |

### Example: Production Configuration

```yaml
# production-values.yaml
gateway:
  replicaCount: 5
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
    workerPoolSize: 8
    aotCacheMaxBytes: 1099511627776  # 1TB
  resources:
    limits:
      cpu: 16000m
      memory: 32Gi
      nvidia.com/gpu: 1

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
