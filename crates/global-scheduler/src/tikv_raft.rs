use std::io::Cursor;

use openraft::type_config::alias::{LogIdOf, StoredMembershipOf};
use openraft_legacy::network_v1::{
    AppendEntriesResponse, ChunkedSnapshotReceiver, InstallSnapshotError, InstallSnapshotRequest,
    InstallSnapshotResponse, RaftNetwork as LegacyRaftNetwork,
};
use proto_definitions::scheduler::{
    RaftRequest, RaftResponse, raft_service_client::RaftServiceClient,
    raft_service_server::RaftService,
};
use shared_utils::config::GrpcTlsConfig;
use tikv_client::TransactionClient;
use tonic::{Request, Response, Status};

use crate::coordination::TypeConfig;

mod v2_storage;

type MembershipState = (Option<LogIdOf<TypeConfig>>, StoredMembershipOf<TypeConfig>);

async fn connect_raft_client(
    grpc_tls: &GrpcTlsConfig,
    endpoint: &str,
) -> anyhow::Result<RaftServiceClient<tonic::transport::Channel>> {
    let channel = grpc_tls
        .connect_with_server_name(endpoint, grpc_tls.scheduler_server_name.as_deref())
        .await?;
    Ok(RaftServiceClient::new(channel))
}

#[derive(Clone)]
pub struct TiKVRaftStore {
    pub client: TransactionClient,
    pub node_id: u64,
}

impl TiKVRaftStore {
    pub fn new(client: TransactionClient, node_id: u64) -> Self {
        Self { client, node_id }
    }

    fn vote_key(&self) -> String {
        format!("raft/{}/vote", self.node_id)
    }

    fn log_key(&self, index: u64) -> String {
        format!("raft/{}/log/{:020}", self.node_id, index)
    }

    fn log_prefix(&self) -> String {
        format!("raft/{}/log/", self.node_id)
    }

    fn committed_key(&self) -> String {
        format!("raft/{}/committed", self.node_id)
    }

    fn last_purged_id_key(&self) -> String {
        format!("raft/{}/last_purged_id", self.node_id)
    }

    fn last_log_id_key(&self) -> String {
        format!("raft/{}/last_log_id", self.node_id)
    }

    fn last_applied_key(&self) -> String {
        format!("raft/{}/sm/last_applied", self.node_id)
    }

    fn sm_prefix(&self) -> String {
        format!("raft/{}/sm/data/", self.node_id)
    }

    fn snapshot_data_key(&self) -> String {
        format!("raft/{}/sm/snapshot/data", self.node_id)
    }

    fn snapshot_meta_key(&self) -> String {
        format!("raft/{}/sm/snapshot/meta", self.node_id)
    }
}

pub struct TonicRaftNetworkFactory {
    pub node_endpoints: std::collections::HashMap<u64, String>,
    pub grpc_tls: GrpcTlsConfig,
}

impl TonicRaftNetworkFactory {
    pub fn new(
        node_endpoints: std::collections::HashMap<u64, String>,
        grpc_tls: GrpcTlsConfig,
    ) -> Self {
        Self {
            node_endpoints,
            grpc_tls,
        }
    }
}

impl openraft::network::RaftNetworkFactory<TypeConfig> for TonicRaftNetworkFactory {
    type Network =
        openraft_legacy::network_v1::Adapter<TypeConfig, TonicRaftNetwork, Cursor<Vec<u8>>>;

    async fn new_client(
        &mut self,
        target: <TypeConfig as openraft::RaftTypeConfig>::NodeId,
        _node: &<TypeConfig as openraft::RaftTypeConfig>::Node,
    ) -> Self::Network {
        let endpoint = self
            .node_endpoints
            .get(&target)
            .cloned()
            .unwrap_or_else(|| format!("https://node-{}:50051", target));
        TonicRaftNetwork {
            endpoint,
            grpc_tls: self.grpc_tls.clone(),
        }
        .into_v2()
    }
}

pub struct TonicRaftNetwork {
    pub endpoint: String,
    pub grpc_tls: GrpcTlsConfig,
}

impl LegacyRaftNetwork<TypeConfig> for TonicRaftNetwork {
    async fn append_entries(
        &mut self,
        rpc: openraft::raft::AppendEntriesRequest<TypeConfig>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        AppendEntriesResponse<TypeConfig>,
        openraft::error::RPCError<TypeConfig, openraft::error::RaftError<TypeConfig>>,
    > {
        let mut client = connect_raft_client(&self.grpc_tls, &self.endpoint)
            .await
            .map_err(|e| {
                let error = std::io::Error::other(e.to_string());
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&error))
            })?;
        let data = serde_json::to_vec(&rpc).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let response = client
            .append_entries(Request::new(RaftRequest { data }))
            .await
            .map_err(|e| {
                let error = std::io::Error::other(e.to_string());
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&error))
            })?;
        serde_json::from_slice(&response.into_inner().data)
            .map_err(|e| openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e)))
    }

    async fn install_snapshot(
        &mut self,
        rpc: InstallSnapshotRequest<TypeConfig>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        InstallSnapshotResponse<TypeConfig>,
        openraft::error::RPCError<
            TypeConfig,
            openraft::error::RaftError<TypeConfig, InstallSnapshotError>,
        >,
    > {
        let mut client = connect_raft_client(&self.grpc_tls, &self.endpoint)
            .await
            .map_err(|e| {
                let error = std::io::Error::other(e.to_string());
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&error))
            })?;
        let data = serde_json::to_vec(&rpc).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let response = client
            .install_snapshot(Request::new(RaftRequest { data }))
            .await
            .map_err(|e| {
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
            })?;
        serde_json::from_slice(&response.into_inner().data)
            .map_err(|e| openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e)))
    }

    async fn vote(
        &mut self,
        rpc: openraft::raft::VoteRequest<TypeConfig>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        openraft::raft::VoteResponse<TypeConfig>,
        openraft::error::RPCError<TypeConfig, openraft::error::RaftError<TypeConfig>>,
    > {
        let mut client = connect_raft_client(&self.grpc_tls, &self.endpoint)
            .await
            .map_err(|e| {
                let error = std::io::Error::other(e.to_string());
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&error))
            })?;
        let data = serde_json::to_vec(&rpc).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let response = client
            .vote(Request::new(RaftRequest { data }))
            .await
            .map_err(|e| {
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
            })?;
        serde_json::from_slice(&response.into_inner().data)
            .map_err(|e| openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e)))
    }
}

pub struct RaftServiceHandler {
    pub raft: openraft::Raft<TypeConfig, TiKVRaftStore>,
}

#[tonic::async_trait]
impl RaftService for RaftServiceHandler {
    async fn append_entries(
        &self,
        request: Request<RaftRequest>,
    ) -> Result<Response<RaftResponse>, Status> {
        let req: openraft::raft::AppendEntriesRequest<TypeConfig> =
            serde_json::from_slice(&request.into_inner().data)
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let result = self
            .raft
            .append_entries(req)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let response = AppendEntriesResponse::from(result);
        let data = serde_json::to_vec(&response).map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(RaftResponse { data }))
    }

    async fn install_snapshot(
        &self,
        request: Request<RaftRequest>,
    ) -> Result<Response<RaftResponse>, Status> {
        let req: InstallSnapshotRequest<TypeConfig> =
            serde_json::from_slice(&request.into_inner().data)
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let response = self
            .raft
            .install_snapshot(req)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let data = serde_json::to_vec(&response).map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(RaftResponse { data }))
    }

    async fn vote(&self, request: Request<RaftRequest>) -> Result<Response<RaftResponse>, Status> {
        let req: openraft::raft::VoteRequest<TypeConfig> =
            serde_json::from_slice(&request.into_inner().data)
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let response = self
            .raft
            .vote(req)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let data = serde_json::to_vec(&response).map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(RaftResponse { data }))
    }
}
