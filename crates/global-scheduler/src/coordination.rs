use std::sync::Arc;
use tokio::sync::watch;

use d_engine::ClientApi;
use openraft::{Config, Raft};
use shared_utils::config::GrpcTlsConfig;

openraft::declare_raft_types!(
    pub TypeConfig:
        D = String, // Command
        R = String, // Response
        NodeId = u64,
        Node = openraft::impls::BasicNode,
        AsyncRuntime = openraft::impls::TokioRuntime
);

pub struct RaftManager {
    pub raft: Raft<TypeConfig, crate::tikv_raft::TiKVRaftStore>,
}

impl RaftManager {
    pub async fn new(
        node_id: u64,
        node_endpoints: std::collections::HashMap<u64, String>,
        client: tikv_client::TransactionClient,
        grpc_tls: GrpcTlsConfig,
    ) -> anyhow::Result<Self> {
        let config = Arc::new(Config {
            heartbeat_interval: 500,
            election_timeout_min: 1500,
            election_timeout_max: 3000,
            ..Default::default()
        });

        // Initialize our custom TiKV backing store.
        let store = crate::tikv_raft::TiKVRaftStore::new(client, node_id);
        let log_store = store.clone();
        let sm_store = store;

        // Use tonic network factory
        let network = crate::tikv_raft::TonicRaftNetworkFactory::new(node_endpoints, grpc_tls);

        let raft = Raft::new(node_id, config, network, log_store, sm_store).await?;

        Ok(Self { raft })
    }
}

pub struct DEngineElector {
    leadership_rx: watch::Receiver<bool>,
}

impl DEngineElector {
    pub async fn connect(config_path: &str) -> anyhow::Result<Self> {
        let path = std::path::PathBuf::from("/tmp/zerotgpu/d_engine");
        std::fs::create_dir_all(&path)?;
        let node_config = d_engine_core::config::RaftNodeConfig::new()?
            .with_override_config(config_path)?
            .validate()?;
        let node_id = node_config.cluster.node_id;
        let rpc_addr = format!("http://{}", node_config.cluster.listen_address);

        let storage_engine = Arc::new(
            d_engine::FileStorageEngine::new(path.join("storage")).expect("d-engine storage init"),
        );
        let state_machine = Arc::new(
            d_engine::FileStateMachine::new(path.join("state_machine"))
                .await
                .expect("d-engine sm init"),
        );

        let (_tx_graceful, rx_graceful) = watch::channel(());

        let node = d_engine::NodeBuilder::from_node_config(node_config, rx_graceful)
            .storage_engine(storage_engine)
            .state_machine(state_machine)
            .start()
            .await
            .map_err(|e| anyhow::anyhow!("DEngine node error: {:?}", e))?;

        let node_bg = node.clone();
        tokio::spawn(async move {
            let _ = node_bg.run().await;
        });

        let (tx, rx) = watch::channel(false);

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(1));
            loop {
                interval.tick().await;

                // Try to check leadership via client
                let client_res = d_engine::Client::builder(vec![rpc_addr.clone()])
                    .build()
                    .await;

                if let Ok(client) = client_res {
                    if let Ok(leader_id) = client.get_leader_id().await {
                        let is_leader = leader_id == Some(node_id);
                        let _ = tx.send(is_leader);
                    }
                }
            }
        });

        Ok(Self { leadership_rx: rx })
    }

    pub fn leadership_receiver(&self) -> watch::Receiver<bool> {
        self.leadership_rx.clone()
    }
}
