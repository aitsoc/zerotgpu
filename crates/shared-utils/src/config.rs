use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdmissionConfig {
    pub queue_depth_soft_limit: usize,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            queue_depth_soft_limit: 256,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatewayConfig {
    pub bind_addr: String,
    pub scheduler_endpoint: String,
    pub max_concurrency: usize,
    pub admission: AdmissionConfig,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".into(),
            scheduler_endpoint: "http://127.0.0.1:50051".into(),
            max_concurrency: 128,
            admission: AdmissionConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub scheduler_id: String,
    pub grpc_bind_addr: String,
    pub metrics_bind_addr: String,
    pub scheduler_loop_ms: u64,
    pub hard_deadline_secs: u64,
    pub p95_hint_secs: f64,
    pub admission: AdmissionConfig,
    pub state_backend: StateBackend,
    pub etcd_endpoints: Vec<String>,
    pub etcd_prefix: String,
    pub node_lease_ttl_secs: i64,
    pub election_lease_ttl_secs: i64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            scheduler_id: "scheduler-local".into(),
            grpc_bind_addr: "127.0.0.1:50051".into(),
            metrics_bind_addr: "127.0.0.1:9090".into(),
            scheduler_loop_ms: 50,
            hard_deadline_secs: 15,
            p95_hint_secs: 30.0,
            admission: AdmissionConfig::default(),
            state_backend: StateBackend::InMemory,
            etcd_endpoints: vec!["http://127.0.0.1:2379".into()],
            etcd_prefix: "/zerotgpu".into(),
            node_lease_ttl_secs: 15,
            election_lease_ttl_secs: 10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StateBackend {
    InMemory,
    Etcd,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeAgentConfig {
    pub node_id: String,
    pub scheduler_endpoint: String,
    pub execution_bind_addr: String,
    pub execution_endpoint: String,
    pub uds_root: String,
    pub max_workers: usize,
    pub heartbeat_interval_ms: u64,
    pub metrics_bind_addr: String,
}

impl Default for NodeAgentConfig {
    fn default() -> Self {
        Self {
            node_id: "node-local".into(),
            scheduler_endpoint: "http://127.0.0.1:50051".into(),
            execution_bind_addr: "127.0.0.1:50052".into(),
            execution_endpoint: "http://127.0.0.1:50052".into(),
            uds_root: "/tmp/zerotgpu".into(),
            max_workers: 7,
            heartbeat_interval_ms: 5_000,
            metrics_bind_addr: "127.0.0.1:9091".into(),
        }
    }
}
