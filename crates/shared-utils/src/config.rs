use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::net::SocketAddr;
use tonic::transport::{
    Certificate, Channel, ClientTlsConfig, Endpoint, Identity, ServerTlsConfig,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GrpcTlsConfig {
    pub enabled: bool,
    pub ca_cert_path: Option<String>,
    pub identity_cert_path: Option<String>,
    pub identity_key_path: Option<String>,
    pub scheduler_server_name: Option<String>,
    pub node_agent_server_name: Option<String>,
    pub allowed_peer_cert_sha256: Vec<String>,
}

impl Default for GrpcTlsConfig {
    fn default() -> Self {
        Self {
            enabled: std::env::var("ZEROTGPU_GRPC_MTLS_ENABLED")
                .is_ok_and(|value| value.eq_ignore_ascii_case("true")),
            ca_cert_path: std::env::var("ZEROTGPU_GRPC_CA_CERT_PATH").ok(),
            identity_cert_path: std::env::var("ZEROTGPU_GRPC_IDENTITY_CERT_PATH").ok(),
            identity_key_path: std::env::var("ZEROTGPU_GRPC_IDENTITY_KEY_PATH").ok(),
            scheduler_server_name: std::env::var("ZEROTGPU_GRPC_SCHEDULER_SERVER_NAME").ok(),
            node_agent_server_name: std::env::var("ZEROTGPU_GRPC_NODE_AGENT_SERVER_NAME").ok(),
            allowed_peer_cert_sha256: std::env::var("ZEROTGPU_GRPC_ALLOWED_PEER_CERT_SHA256")
                .unwrap_or_default()
                .split(',')
                .map(normalize_certificate_fingerprint)
                .filter(|fingerprint| !fingerprint.is_empty())
                .collect(),
        }
    }
}

fn normalize_certificate_fingerprint(value: &str) -> String {
    value
        .chars()
        .filter(|character| *character != ':')
        .flat_map(char::to_lowercase)
        .collect()
}

fn scheduler_endpoint_from_env() -> String {
    std::env::var("ZEROTGPU_SCHEDULER_ENDPOINT").unwrap_or_else(|_| "http://127.0.0.1:50051".into())
}

fn gateway_bind_addr_from_env() -> String {
    std::env::var("ZEROTGPU_GATEWAY_BIND_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".into())
}

fn scheduler_grpc_bind_addr_from_env() -> String {
    std::env::var("ZEROTGPU_SCHEDULER_GRPC_BIND_ADDR").unwrap_or_else(|_| "127.0.0.1:50051".into())
}

fn node_agent_grpc_bind_addr_from_env() -> String {
    std::env::var("ZEROTGPU_NODE_AGENT_GRPC_BIND_ADDR").unwrap_or_else(|_| "127.0.0.1:50052".into())
}

fn node_execution_endpoint_from_env() -> String {
    std::env::var("ZEROTGPU_EXECUTION_ENDPOINT").unwrap_or_else(|_| "http://127.0.0.1:50052".into())
}

impl GrpcTlsConfig {
    fn required_path<'a>(value: &'a Option<String>, name: &str) -> anyhow::Result<&'a str> {
        value
            .as_deref()
            .filter(|path| !path.trim().is_empty())
            .ok_or_else(|| anyhow::anyhow!("mTLS requires {name}"))
    }

    fn ca_certificate(&self) -> anyhow::Result<Certificate> {
        let path = Self::required_path(&self.ca_cert_path, "ca_cert_path")?;
        Ok(Certificate::from_pem(fs::read(path)?))
    }

    fn identity(&self) -> anyhow::Result<Identity> {
        let cert_path = Self::required_path(&self.identity_cert_path, "identity_cert_path")?;
        let key_path = Self::required_path(&self.identity_key_path, "identity_key_path")?;
        Ok(Identity::from_pem(
            fs::read(cert_path)?,
            fs::read(key_path)?,
        ))
    }

    pub fn server_tls_config(&self) -> anyhow::Result<ServerTlsConfig> {
        if !self.enabled {
            anyhow::bail!("gRPC mTLS must be enabled for server startup");
        }
        Ok(ServerTlsConfig::new()
            .identity(self.identity()?)
            .client_ca_root(self.ca_certificate()?))
    }

    pub fn server_tls_config_for_bind_addr(
        &self,
        bind_addr: &SocketAddr,
    ) -> anyhow::Result<Option<ServerTlsConfig>> {
        if self.enabled {
            if self.allowed_peer_cert_sha256.is_empty() {
                anyhow::bail!("gRPC mTLS servers require ZEROTGPU_GRPC_ALLOWED_PEER_CERT_SHA256");
            }
            return self.server_tls_config().map(Some);
        }
        if bind_addr.ip().is_loopback() {
            return Ok(None);
        }
        anyhow::bail!("plaintext gRPC servers are restricted to loopback bind addresses")
    }

    fn client_tls_config(&self) -> anyhow::Result<ClientTlsConfig> {
        if !self.enabled {
            anyhow::bail!("gRPC mTLS must be enabled for remote service connections");
        }
        Ok(ClientTlsConfig::new()
            .ca_certificate(self.ca_certificate()?)
            .identity(self.identity()?))
    }

    pub fn validate_client_config(&self) -> anyhow::Result<()> {
        if self.enabled {
            self.client_tls_config().map(|_| ())
        } else {
            Ok(())
        }
    }

    pub fn authenticate_peer(
        &self,
        request: tonic::Request<()>,
    ) -> Result<tonic::Request<()>, tonic::Status> {
        if !self.enabled {
            return Ok(request);
        }
        let certificates = request
            .peer_certs()
            .ok_or_else(|| tonic::Status::unauthenticated("client certificate is required"))?;
        let certificate = certificates
            .first()
            .ok_or_else(|| tonic::Status::unauthenticated("client certificate is missing"))?;
        let fingerprint = Sha256::digest(certificate.as_ref())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        if !self
            .allowed_peer_cert_sha256
            .iter()
            .any(|allowed| allowed == &fingerprint)
        {
            return Err(tonic::Status::permission_denied(
                "client certificate is not authorized for this service",
            ));
        }
        Ok(request)
    }

    pub async fn connect(&self, address: &str) -> anyhow::Result<Channel> {
        self.connect_with_server_name(address, None).await
    }

    pub async fn connect_with_server_name(
        &self,
        address: &str,
        server_name: Option<&str>,
    ) -> anyhow::Result<Channel> {
        let endpoint = Endpoint::from_shared(address.to_string())?;
        if self.enabled {
            if !address.starts_with("https://") {
                anyhow::bail!("mTLS gRPC endpoints must use https://");
            }
            let mut tls = self.client_tls_config()?;
            if let Some(server_name) = server_name.filter(|name| !name.trim().is_empty()) {
                tls = tls.domain_name(server_name);
            }
            return Ok(endpoint.tls_config(tls)?.connect().await?);
        }
        if address.starts_with("http://127.0.0.1:")
            || address.starts_with("http://localhost:")
            || address.starts_with("http://[::1]:")
        {
            return Ok(endpoint.connect().await?);
        }
        anyhow::bail!("plaintext gRPC is restricted to loopback development endpoints")
    }
}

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
    #[serde(default = "gateway_bind_addr_from_env")]
    pub bind_addr: String,
    #[serde(default = "scheduler_endpoint_from_env")]
    pub scheduler_endpoint: String,
    #[serde(default)]
    pub grpc_tls: GrpcTlsConfig,
    #[serde(default = "device_api_base_url_from_env")]
    pub device_api_base_url: String,
    #[serde(default = "device_api_signing_secret_from_env")]
    pub device_api_signing_secret: String,
    #[serde(default = "device_api_max_duration_secs_from_env")]
    pub device_api_max_duration_secs: u64,
    pub max_concurrency: usize,
    pub admission: AdmissionConfig,
    pub state_backend: StateBackend,
    pub tikv_pd_endpoints: Vec<String>,
    pub space_store_prefix: String,
}

fn device_api_base_url_from_env() -> String {
    std::env::var("ZEROTGPU_DEVICE_API_BASE_URL").unwrap_or_default()
}

fn device_api_signing_secret_from_env() -> String {
    std::env::var("ZEROTGPU_DEVICE_API_SIGNING_SECRET").unwrap_or_default()
}

fn device_api_max_duration_secs_from_env() -> u64 {
    let value = match std::env::var("ZEROTGPU_DEVICE_API_MAX_DURATION_SECS") {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return 120,
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("ZEROTGPU_DEVICE_API_MAX_DURATION_SECS must be valid Unicode")
        }
    };
    let seconds = value
        .parse::<u64>()
        .expect("ZEROTGPU_DEVICE_API_MAX_DURATION_SECS must be a positive integer");
    assert!(
        seconds > 0,
        "ZEROTGPU_DEVICE_API_MAX_DURATION_SECS must be positive"
    );
    seconds
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind_addr: gateway_bind_addr_from_env(),
            scheduler_endpoint: scheduler_endpoint_from_env(),
            grpc_tls: GrpcTlsConfig::default(),
            device_api_base_url: device_api_base_url_from_env(),
            device_api_signing_secret: device_api_signing_secret_from_env(),
            device_api_max_duration_secs: device_api_max_duration_secs_from_env(),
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
    #[serde(default = "scheduler_grpc_bind_addr_from_env")]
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
    #[serde(default)]
    pub grpc_tls: GrpcTlsConfig,
    #[serde(default = "device_api_signing_secret_from_env")]
    pub device_api_signing_secret: String,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            scheduler_id: "scheduler-local".into(),
            grpc_bind_addr: scheduler_grpc_bind_addr_from_env(),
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
            grpc_tls: GrpcTlsConfig::default(),
            device_api_signing_secret: device_api_signing_secret_from_env(),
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
    #[serde(default = "scheduler_endpoint_from_env")]
    pub scheduler_endpoint: String,
    #[serde(default)]
    pub grpc_tls: GrpcTlsConfig,
    #[serde(default = "node_agent_grpc_bind_addr_from_env")]
    pub execution_bind_addr: String,
    #[serde(default = "node_execution_endpoint_from_env")]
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
            scheduler_endpoint: scheduler_endpoint_from_env(),
            grpc_tls: GrpcTlsConfig::default(),
            execution_bind_addr: node_agent_grpc_bind_addr_from_env(),
            execution_endpoint: node_execution_endpoint_from_env(),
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
    use super::{
        GatewayConfig, GrpcTlsConfig, load_config_from_path, load_config_or_default,
        normalize_certificate_fingerprint,
    };
    use std::net::SocketAddr;

    #[test]
    fn plaintext_grpc_server_is_limited_to_loopback() {
        let tls = GrpcTlsConfig {
            enabled: false,
            ..GrpcTlsConfig::default()
        };
        let loopback: SocketAddr = "127.0.0.1:50051".parse().unwrap();
        let public: SocketAddr = "0.0.0.0:50051".parse().unwrap();

        assert!(
            tls.server_tls_config_for_bind_addr(&loopback)
                .unwrap()
                .is_none()
        );
        assert!(tls.server_tls_config_for_bind_addr(&public).is_err());
    }

    #[test]
    fn certificate_fingerprints_are_normalized() {
        assert_eq!(normalize_certificate_fingerprint("AA:bb:01"), "aabb01");
    }

    #[test]
    fn mtls_server_requires_an_explicit_peer_identity_allowlist() {
        let tls = GrpcTlsConfig {
            enabled: true,
            allowed_peer_cert_sha256: Vec::new(),
            ..GrpcTlsConfig::default()
        };
        let bind_addr: SocketAddr = "0.0.0.0:50051".parse().unwrap();

        assert!(
            tls.server_tls_config_for_bind_addr(&bind_addr)
                .unwrap_err()
                .to_string()
                .contains("ZEROTGPU_GRPC_ALLOWED_PEER_CERT_SHA256")
        );
    }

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
