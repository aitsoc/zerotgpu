use openraft::{
    storage::{LogState, Snapshot, SnapshotMeta},
    AnyError, Entry, LogId, OptionalSend, RaftLogReader, RaftSnapshotBuilder, RaftStorage,
    StorageError, StorageIOError, StoredMembership, Vote,
};
use std::fmt::Debug;
use std::ops::RangeBounds;
use tikv_client::TransactionClient;

use proto_definitions::scheduler::{
    raft_service_client::RaftServiceClient, raft_service_server::RaftService, RaftRequest,
    RaftResponse,
};
use tonic::{Request, Response, Status};

use crate::coordination::TypeConfig;

type MembershipState = (
    Option<LogId<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>,
    StoredMembership<
        <TypeConfig as openraft::RaftTypeConfig>::NodeId,
        <TypeConfig as openraft::RaftTypeConfig>::Node,
    >,
);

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
}

impl RaftLogReader<TypeConfig> for TiKVRaftStore {
    async fn try_get_log_entries<RB: RangeBounds<u64> + Clone + Debug + OptionalSend>(
        &mut self,
        range: RB,
    ) -> Result<
        Vec<Entry<TypeConfig>>,
        StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    > {
        let start = match range.start_bound() {
            std::ops::Bound::Included(i) => self.log_key(*i),
            std::ops::Bound::Excluded(i) => self.log_key(*i + 1),
            std::ops::Bound::Unbounded => self.log_prefix(),
        };
        let end = match range.end_bound() {
            std::ops::Bound::Included(i) => self.log_key(*i + 1),
            std::ops::Bound::Excluded(i) => self.log_key(*i),
            std::ops::Bound::Unbounded => format!("{}~", self.log_prefix()), // ~ is after /
        };

        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?;
        let kvs = txn
            .scan(start..end, 1000)
            .await
            .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?;

        let mut entries = Vec::new();
        for kv in kvs {
            let entry = serde_json::from_slice(kv.value())
                .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?;
            entries.push(entry);
        }
        Ok(entries)
    }
}

impl RaftSnapshotBuilder<TypeConfig> for TiKVRaftStore {
    async fn build_snapshot(
        &mut self,
    ) -> Result<Snapshot<TypeConfig>, StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>
    {
        Ok(Snapshot {
            meta: SnapshotMeta::default(),
            snapshot: Box::new(std::io::Cursor::new(vec![])),
        })
    }
}

impl RaftStorage<TypeConfig> for TiKVRaftStore {
    type LogReader = Self;
    type SnapshotBuilder = Self;

    async fn save_vote(
        &mut self,
        vote: &Vote<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    ) -> Result<(), StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>> {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::write_vote(AnyError::new(&e)))?;
        let data =
            serde_json::to_vec(vote).map_err(|e| StorageIOError::write_vote(AnyError::new(&e)))?;
        txn.put(self.vote_key(), data)
            .await
            .map_err(|e| StorageIOError::write_vote(AnyError::new(&e)))?;
        txn.commit()
            .await
            .map_err(|e| StorageIOError::write_vote(AnyError::new(&e)))?;
        Ok(())
    }

    async fn read_vote(
        &mut self,
    ) -> Result<
        Option<Vote<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>,
        StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    > {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::read_vote(AnyError::new(&e)))?;
        let data = txn
            .get(self.vote_key())
            .await
            .map_err(|e| StorageIOError::read_vote(AnyError::new(&e)))?;
        if let Some(data) = data {
            let vote = serde_json::from_slice(&data)
                .map_err(|e| StorageIOError::read_vote(AnyError::new(&e)))?;
            return Ok(Some(vote));
        }
        Ok(None)
    }

    async fn save_committed(
        &mut self,
        committed: Option<LogId<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>,
    ) -> Result<(), StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>> {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        let data = serde_json::to_vec(&committed)
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        txn.put(self.committed_key(), data)
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        txn.commit()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        Ok(())
    }

    async fn read_committed(
        &mut self,
    ) -> Result<
        Option<LogId<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>,
        StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    > {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?;
        let data = txn
            .get(self.committed_key())
            .await
            .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?;
        if let Some(data) = data {
            let committed = serde_json::from_slice(&data)
                .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?;
            return Ok(committed);
        }
        Ok(None)
    }

    async fn get_log_state(
        &mut self,
    ) -> Result<LogState<TypeConfig>, StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>
    {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?;

        let last_purged_log_id = if let Some(data) = txn
            .get(self.last_purged_id_key())
            .await
            .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?
        {
            Some(
                serde_json::from_slice(&data)
                    .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?,
            )
        } else {
            None
        };

        let last_log_id = if let Some(data) = txn
            .get(self.last_log_id_key())
            .await
            .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?
        {
            Some(
                serde_json::from_slice(&data)
                    .map_err(|e| StorageIOError::read_logs(AnyError::new(&e)))?,
            )
        } else {
            None
        };

        Ok(LogState {
            last_purged_log_id,
            last_log_id,
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        self.clone()
    }

    async fn append_to_log<I>(
        &mut self,
        entries: I,
    ) -> Result<(), StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>
    where
        I: IntoIterator<Item = Entry<TypeConfig>> + OptionalSend,
    {
        let entries = entries.into_iter().collect::<Vec<_>>();
        if entries.is_empty() {
            return Ok(());
        }

        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;

        let mut last_log_id = None;
        for entry in &entries {
            let key = self.log_key(entry.log_id.index);
            let data = serde_json::to_vec(entry)
                .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
            txn.put(key, data)
                .await
                .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
            last_log_id = Some(entry.log_id);
        }

        if let Some(la) = last_log_id {
            let data = serde_json::to_vec(&la)
                .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
            txn.put(self.last_log_id_key(), data)
                .await
                .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        }

        txn.commit()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        Ok(())
    }

    async fn delete_conflict_logs_since(
        &mut self,
        log_id: LogId<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    ) -> Result<(), StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>> {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        let start = self.log_key(log_id.index);
        let end = format!("{}~", self.log_prefix());
        let kvs = txn
            .scan(start..end, 1000)
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;

        for kv in kvs {
            txn.delete(kv.key().to_owned())
                .await
                .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        }

        // Update log state
        let last_log_id = LogId::new(log_id.leader_id, log_id.index - 1);
        let data = serde_json::to_vec(&last_log_id)
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        txn.put(self.last_log_id_key(), data)
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;

        txn.commit()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        Ok(())
    }

    async fn purge_logs_upto(
        &mut self,
        log_id: LogId<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    ) -> Result<(), StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>> {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        let start = self.log_prefix();
        let end = self.log_key(log_id.index + 1);
        let kvs = txn
            .scan(start..end, 1000)
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;

        for kv in kvs {
            txn.delete(kv.key().to_owned())
                .await
                .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        }

        // Update log state
        let data = serde_json::to_vec(&log_id)
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        txn.put(self.last_purged_id_key(), data)
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;

        txn.commit()
            .await
            .map_err(|e| StorageIOError::write_logs(AnyError::new(&e)))?;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    async fn last_applied_state(
        &mut self,
    ) -> Result<MembershipState, StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>>
    {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::read_state_machine(AnyError::new(&e)))?;
        let data = txn
            .get(self.last_applied_key())
            .await
            .map_err(|e| StorageIOError::read_state_machine(AnyError::new(&e)))?;

        let (last_applied, membership): MembershipState = if let Some(data) = data {
            serde_json::from_slice(&data)
                .map_err(|e| StorageIOError::read_state_machine(AnyError::new(&e)))?
        } else {
            (None, StoredMembership::default())
        };

        Ok((last_applied, membership))
    }

    async fn apply_to_state_machine(
        &mut self,
        entries: &[Entry<TypeConfig>],
    ) -> Result<Vec<String>, StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>> {
        let mut txn = self
            .client
            .begin_optimistic()
            .await
            .map_err(|e| StorageIOError::write_state_machine(AnyError::new(&e)))?;
        let mut res = Vec::new();

        let mut last_applied = None;
        let mut last_membership = None;

        for entry in entries {
            last_applied = Some(entry.log_id);

            match &entry.payload {
                openraft::EntryPayload::Blank => {
                    res.push("".to_string());
                }
                openraft::EntryPayload::Normal(data) => {
                    let key = format!("{}{}", self.sm_prefix(), entry.log_id.index);
                    txn.put(key, data.clone())
                        .await
                        .map_err(|e| StorageIOError::write_state_machine(AnyError::new(&e)))?;
                    res.push(data.clone());
                }
                openraft::EntryPayload::Membership(m) => {
                    let membership = StoredMembership::new(Some(entry.log_id), m.clone());
                    last_membership = Some(membership);
                    res.push("".to_string());
                }
            }
        }

        if let Some(la) = last_applied {
            let current_state_data = txn
                .get(self.last_applied_key())
                .await
                .map_err(|e| StorageIOError::read_state_machine(AnyError::new(&e)))?;
            let (_, mut membership): MembershipState = if let Some(data) = current_state_data {
                serde_json::from_slice(&data)
                    .map_err(|e| StorageIOError::read_state_machine(AnyError::new(&e)))?
            } else {
                (None, StoredMembership::default())
            };

            if let Some(m) = last_membership {
                membership = m;
            }

            let new_state_data = serde_json::to_vec(&(Some(la), membership))
                .map_err(|e| StorageIOError::write_state_machine(AnyError::new(&e)))?;
            txn.put(self.last_applied_key(), new_state_data)
                .await
                .map_err(|e| StorageIOError::write_state_machine(AnyError::new(&e)))?;
        }

        txn.commit()
            .await
            .map_err(|e| StorageIOError::write_state_machine(AnyError::new(&e)))?;
        Ok(res)
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        self.clone()
    }

    async fn begin_receiving_snapshot(
        &mut self,
    ) -> Result<
        Box<std::io::Cursor<Vec<u8>>>,
        StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    > {
        Ok(Box::new(std::io::Cursor::new(vec![])))
    }

    async fn install_snapshot(
        &mut self,
        _meta: &SnapshotMeta<
            <TypeConfig as openraft::RaftTypeConfig>::NodeId,
            <TypeConfig as openraft::RaftTypeConfig>::Node,
        >,
        _snapshot: Box<std::io::Cursor<Vec<u8>>>,
    ) -> Result<(), StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>> {
        Ok(())
    }

    async fn get_current_snapshot(
        &mut self,
    ) -> Result<
        Option<Snapshot<TypeConfig>>,
        StorageError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
    > {
        Ok(None)
    }
}

pub struct TonicRaftNetworkFactory {
    pub node_endpoints: std::collections::HashMap<u64, String>,
}

impl TonicRaftNetworkFactory {
    pub fn new(node_endpoints: std::collections::HashMap<u64, String>) -> Self {
        Self { node_endpoints }
    }
}

impl openraft::network::RaftNetworkFactory<TypeConfig> for TonicRaftNetworkFactory {
    type Network = TonicRaftNetwork;

    async fn new_client(
        &mut self,
        target: <TypeConfig as openraft::RaftTypeConfig>::NodeId,
        _node: &<TypeConfig as openraft::RaftTypeConfig>::Node,
    ) -> Self::Network {
        let endpoint = self
            .node_endpoints
            .get(&target)
            .cloned()
            .unwrap_or_else(|| format!("http://node-{}:50051", target));
        TonicRaftNetwork { endpoint }
    }
}

pub struct TonicRaftNetwork {
    pub endpoint: String,
}

impl openraft::network::RaftNetwork<TypeConfig> for TonicRaftNetwork {
    async fn append_entries(
        &mut self,
        rpc: openraft::raft::AppendEntriesRequest<TypeConfig>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        openraft::raft::AppendEntriesResponse<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
        openraft::error::RPCError<
            <TypeConfig as openraft::RaftTypeConfig>::NodeId,
            <TypeConfig as openraft::RaftTypeConfig>::Node,
            openraft::error::RaftError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
        >,
    > {
        let mut client = RaftServiceClient::connect(self.endpoint.clone())
            .await
            .map_err(|e| {
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
            })?;
        let data = serde_json::to_vec(&rpc).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let request = Request::new(RaftRequest { data });
        let response = client.append_entries(request).await.map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let result: openraft::raft::AppendEntriesResponse<
            <TypeConfig as openraft::RaftTypeConfig>::NodeId,
        > = serde_json::from_slice(&response.into_inner().data).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        Ok(result)
    }

    async fn install_snapshot(
        &mut self,
        rpc: openraft::raft::InstallSnapshotRequest<TypeConfig>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        openraft::raft::InstallSnapshotResponse<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
        openraft::error::RPCError<
            <TypeConfig as openraft::RaftTypeConfig>::NodeId,
            <TypeConfig as openraft::RaftTypeConfig>::Node,
            openraft::error::RaftError<
                <TypeConfig as openraft::RaftTypeConfig>::NodeId,
                openraft::error::InstallSnapshotError,
            >,
        >,
    > {
        let mut client = RaftServiceClient::connect(self.endpoint.clone())
            .await
            .map_err(|e| {
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
            })?;
        let data = serde_json::to_vec(&rpc).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let request = Request::new(RaftRequest { data });
        let response = client.install_snapshot(request).await.map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let result: openraft::raft::InstallSnapshotResponse<
            <TypeConfig as openraft::RaftTypeConfig>::NodeId,
        > = serde_json::from_slice(&response.into_inner().data).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        Ok(result)
    }

    async fn vote(
        &mut self,
        rpc: openraft::raft::VoteRequest<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        openraft::raft::VoteResponse<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
        openraft::error::RPCError<
            <TypeConfig as openraft::RaftTypeConfig>::NodeId,
            <TypeConfig as openraft::RaftTypeConfig>::Node,
            openraft::error::RaftError<<TypeConfig as openraft::RaftTypeConfig>::NodeId>,
        >,
    > {
        let mut client = RaftServiceClient::connect(self.endpoint.clone())
            .await
            .map_err(|e| {
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
            })?;
        let data = serde_json::to_vec(&rpc).map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let request = Request::new(RaftRequest { data });
        let response = client.vote(request).await.map_err(|e| {
            openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
        })?;
        let result: openraft::raft::VoteResponse<<TypeConfig as openraft::RaftTypeConfig>::NodeId> =
            serde_json::from_slice(&response.into_inner().data).map_err(|e| {
                openraft::error::RPCError::Network(openraft::error::NetworkError::new(&e))
            })?;
        Ok(result)
    }
}

pub struct RaftServiceHandler {
    pub raft: openraft::Raft<TypeConfig>,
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
        let res = self
            .raft
            .append_entries(req)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let data = serde_json::to_vec(&res).map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(RaftResponse { data }))
    }

    async fn install_snapshot(
        &self,
        request: Request<RaftRequest>,
    ) -> Result<Response<RaftResponse>, Status> {
        let req: openraft::raft::InstallSnapshotRequest<TypeConfig> =
            serde_json::from_slice(&request.into_inner().data)
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let res = self
            .raft
            .install_snapshot(req)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let data = serde_json::to_vec(&res).map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(RaftResponse { data }))
    }

    async fn vote(&self, request: Request<RaftRequest>) -> Result<Response<RaftResponse>, Status> {
        let req: openraft::raft::VoteRequest<<TypeConfig as openraft::RaftTypeConfig>::NodeId> =
            serde_json::from_slice(&request.into_inner().data)
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let res = self
            .raft
            .vote(req)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let data = serde_json::to_vec(&res).map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(RaftResponse { data }))
    }
}
