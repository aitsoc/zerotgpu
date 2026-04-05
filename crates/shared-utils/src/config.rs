use serde::{Deserialize, Serialize};
use serde::de::DeserializeOwned;
use std::fs;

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
    pub state_backend: StateBackend,
    pub tikv_pd_endpoints: Vec<String>,
    pub space_store_prefix: String,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".into(),
            scheduler_endpoint: "http://127.0.0.1:50051".into(),
            max_concurrency: 128,
            admission: AdmissionConfig::default(),
            state_backend: StateBackend::InMemory,
            tikv_pd_endpoints: vec!["127.0.0.1:2379".into()],
            space_store_prefix: "zerotgpu:gateway".into(),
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
    pub gpu_index: u32,
    pub max_workers: usize,
    pub heartbeat_interval_ms: u64,
    pub metrics_bind_addr: String,
    pub chitchat_listen_addr: String,
    pub chitchat_seeds: Vec<String>,
    pub runtime: RuntimeConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub worker_runtime_path: Option<String>,
    pub worker_command: Option<Vec<String>>,
    pub model_adapter: String,
    pub torch_model_class: Option<String>,
    pub torch_state_dict_path: Option<String>,
    pub torch_device: String,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        let worker_command = std::env::var("ZEROTGPU_CONTAINER_COMMAND")
            .ok()
            .map(|value| {
                value
                    .split_whitespace()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            })
            .filter(|items| !items.is_empty());
        Self {
            worker_runtime_path: std::env::var("ZEROTGPU_WORKER_RUNTIME").ok(),
            worker_command,
            model_adapter: std::env::var("ZEROTGPU_MODEL_ADAPTER")
                .unwrap_or_else(|_| "torch_adapter:create_torch_adapter".into()),
            torch_model_class: std::env::var("ZEROTGPU_TORCH_MODEL_CLASS").ok(),
            torch_state_dict_path: std::env::var("ZEROTGPU_TORCH_STATE_DICT_PATH").ok(),
            torch_device: std::env::var("ZEROTGPU_TORCH_DEVICE").unwrap_or_else(|_| "cpu".into()),
        }
    }
}

impl Default for NodeAgentConfig {
    fn default() -> Self {
        Self {
            node_id: "node-local".into(),
            scheduler_endpoint: "http://127.0.0.1:50051".into(),
            execution_bind_addr: "127.0.0.1:50052".into(),
            execution_endpoint: "http://127.0.0.1:50052".into(),
            uds_root: "/tmp/zerotgpu".into(),
            gpu_index: std::env::var("ZEROTGPU_GPU_INDEX")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(0),
            max_workers: 7,
            heartbeat_interval_ms: 5_000,
            metrics_bind_addr: "127.0.0.1:9091".into(),
            chitchat_listen_addr: "127.0.0.1:11000".into(),
            chitchat_seeds: vec!["127.0.0.1:10000".into()], // Default seed to scheduler
            runtime: RuntimeConfig::default(),
        }
    }
}

pub fn load_config_from_path<T>(path: &str) -> anyhow::Result<T>
where
    T: DeserializeOwned,
{
    let contents = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&contents)?)
}

pub fn load_config_or_default<T>(path: Option<&str>) -> anyhow::Result<T>
where
    T: DeserializeOwned + Default,
{
    match path {
        Some(path) if !path.trim().is_empty() => load_config_from_path(path),
        _ => Ok(T::default()),
    }
}

#[cfg(test)]
mod tests {
    use super::{load_config_from_path, load_config_or_default, GatewayConfig};

    #[test]
    fn load_config_or_default_returns_default_without_path() {
        let config: GatewayConfig = load_config_or_default(None).unwrap();
        assert_eq!(config.bind_addr, GatewayConfig::default().bind_addr);
    }

    #[test]
    fn load_config_from_path_reads_json_file() {
        let file_path = format!("/tmp/zerotgpu-config-{}.json", std::process::id());
        std::fs::write(
            &file_path,
            r#"{"bind_addr":"127.0.0.1:18080","scheduler_endpoint":"http://127.0.0.1:15051","max_concurrency":32,"admission":{"queue_depth_soft_limit":64},"state_backend":"in-memory","tikv_pd_endpoints":["127.0.0.1:2379"],"space_store_prefix":"test:gateway"}"#,
        )
        .unwrap();

        let config: GatewayConfig = load_config_from_path(&file_path).unwrap();
        assert_eq!(config.bind_addr, "127.0.0.1:18080");
        assert_eq!(config.max_concurrency, 32);

        let _ = std::fs::remove_file(file_path);
    }
}
