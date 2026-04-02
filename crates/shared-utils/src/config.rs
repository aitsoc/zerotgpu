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
    pub tikv_pd_endpoints: Vec<String>,
    pub raft_node_id: u64,
    pub raft_peers: Vec<String>,
    pub chitchat_listen_addr: String,
    pub chitchat_seeds: Vec<String>,
    pub d_engine_config_raw: String,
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
            state_backend: StateBackend::TiKV,
            tikv_pd_endpoints: vec!["127.0.0.1:2379".into()],
            raft_node_id: 1,
            raft_peers: vec![],
            chitchat_listen_addr: "127.0.0.1:10000".into(),
            chitchat_seeds: vec![],
            d_engine_config_raw: "".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StateBackend {
    InMemory,
    TiKV,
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
    pub chitchat_listen_addr: String,
    pub chitchat_seeds: Vec<String>,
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
            chitchat_listen_addr: "127.0.0.1:11000".into(),
            chitchat_seeds: vec!["127.0.0.1:10000".into()], // Default seed to scheduler
        }
    }
}
