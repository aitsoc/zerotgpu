use chitchat::{ChitchatConfig, ChitchatHandle, FailureDetectorConfig};
use proto_definitions::scheduler::NodeHeartbeat;

pub struct ChitchatDiscovery {
    chitchat_handle: ChitchatHandle,
}

impl ChitchatDiscovery {
    pub async fn new(
        node_id: String,
        listen_addr: &str,
        seeds: Vec<String>,
    ) -> anyhow::Result<Self> {
        let gossip_addr: std::net::SocketAddr = listen_addr.parse().expect("valid listen addr");
        let config = ChitchatConfig {
            chitchat_id: chitchat_id(node_id, gossip_addr),
            listen_addr: gossip_addr,
            seed_nodes: seeds,
            failure_detector_config: FailureDetectorConfig::default(),
            cluster_id: "default-cluster".to_string(),
            gossip_interval: std::time::Duration::from_millis(500),
            marked_for_deletion_grace_period: 10000,
        };

        let transport = chitchat::transport::UdpTransport;
        let chitchat_handle = chitchat::spawn_chitchat(config, vec![], &transport).await?;
        
        Ok(Self { chitchat_handle })
    }

    pub async fn nodes(&self) -> Vec<NodeHeartbeat> {
        let chitchat_arc = self.chitchat_handle.chitchat();
        let chitchat = chitchat_arc.lock().await;
        let mut heartbeats = Vec::new();
        
        for chitchat_id in chitchat.node_states().keys() {
            if let Some(state) = chitchat.node_state(chitchat_id) {
                if let Some(v) = state.get("node_heartbeat") {
                    if let Ok(hb) = serde_json::from_str::<NodeHeartbeat>(v) {
                        heartbeats.push(hb);
                    }
                }
            }
        }
        heartbeats
    }
}

fn chitchat_id(node_id: String, gossip_advertise_addr: std::net::SocketAddr) -> chitchat::ChitchatId {
    chitchat::ChitchatId {
        node_id,
        generation_id: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        gossip_advertise_addr,
    }
}
