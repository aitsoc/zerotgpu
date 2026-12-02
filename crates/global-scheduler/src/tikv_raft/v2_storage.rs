use std::fmt::Debug;
use std::io;
use std::io::Cursor;
use std::ops::RangeBounds;

use super::{MembershipState, TiKVRaftStore};
use crate::coordination::TypeConfig;
use futures::StreamExt;
use openraft::storage::{
    IOFlushed, LogState, RaftLogReader, RaftLogStorage, RaftSnapshotBuilder, RaftStateMachine,
    Snapshot, SnapshotMeta,
};
use openraft::type_config::alias::{
    CommittedLeaderIdOf, LogIdOf, MembershipOf, SnapshotOf, StoredMembershipOf, VoteOf,
};
use openraft::{EntryPayload, OptionalSend, RaftTypeConfig, StoredMembership};
use tikv_client::{KvPair, Transaction};

type SnapshotMetaForType = SnapshotMeta<CommittedLeaderIdOf<TypeConfig>, MembershipOf<TypeConfig>>;

const SCAN_PAGE_LIMIT: u32 = 1000;

fn io_error(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

fn next_scan_start(last_key: &[u8]) -> Result<String, io::Error> {
    let mut next_key = last_key.to_vec();
    next_key.push(0);
    String::from_utf8(next_key).map_err(io_error)
}

async fn scan_range(
    txn: &mut Transaction,
    mut start: String,
    end: String,
) -> Result<Vec<KvPair>, io::Error> {
    let mut rows = Vec::new();

    loop {
        let page = txn
            .scan(start.clone()..end.clone(), SCAN_PAGE_LIMIT)
            .await
            .map_err(io_error)?
            .collect::<Vec<_>>();
        let Some(last) = page.last() else {
            break;
        };
        let has_more = page.len() == SCAN_PAGE_LIMIT as usize;
        let last_key = Vec::<u8>::from(last.key().clone());
        let next_start = if has_more {
            Some(next_scan_start(&last_key)?)
        } else {
            None
        };
        rows.extend(page);
        let Some(next_start) = next_start else {
            break;
        };
        start = next_start;
    }

    Ok(rows)
}

fn encode_snapshot_data(data: &[(String, String)]) -> Result<Vec<u8>, io::Error> {
    serde_json::to_vec(data).map_err(io_error)
}

fn decode_snapshot_data(data: &[u8]) -> Result<Vec<(String, String)>, io::Error> {
    serde_json::from_slice(data).map_err(io_error)
}

async fn scan_prefix(
    txn: &mut Transaction,
    prefix: &str,
) -> Result<Vec<(String, String)>, io::Error> {
    let end = format!("{prefix}~");
    scan_range(txn, prefix.to_owned(), end)
        .await?
        .into_iter()
        .map(|pair| {
            let key = String::from_utf8(Vec::<u8>::from(pair.key().clone())).map_err(io_error)?;
            let value = String::from_utf8(pair.value().to_vec()).map_err(io_error)?;
            Ok((key, value))
        })
        .collect()
}

impl RaftLogReader<TypeConfig> for TiKVRaftStore {
    async fn try_get_log_entries<RB>(
        &mut self,
        range: RB,
    ) -> Result<Vec<<TypeConfig as RaftTypeConfig>::Entry>, io::Error>
    where
        RB: RangeBounds<u64> + Clone + Debug + OptionalSend,
    {
        if matches!(
            range.start_bound(),
            std::ops::Bound::Excluded(index) if *index == u64::MAX
        ) {
            return Ok(Vec::new());
        }
        let start = match range.start_bound() {
            std::ops::Bound::Included(index) => self.log_key(*index),
            std::ops::Bound::Excluded(index) => self.log_key(index.saturating_add(1)),
            std::ops::Bound::Unbounded => self.log_prefix(),
        };
        let end = match range.end_bound() {
            std::ops::Bound::Included(index) if *index == u64::MAX => {
                format!("{}~", self.log_prefix())
            }
            std::ops::Bound::Included(index) => self.log_key(index + 1),
            std::ops::Bound::Excluded(index) => self.log_key(*index),
            std::ops::Bound::Unbounded => format!("{}~", self.log_prefix()),
        };
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let kvs = scan_range(&mut txn, start, end).await?;
        kvs.into_iter()
            .map(|kv| serde_json::from_slice(kv.value()).map_err(io_error))
            .collect()
    }

    async fn read_vote(&mut self) -> Result<Option<VoteOf<TypeConfig>>, io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        txn.get(self.vote_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice(&data).map_err(io_error))
            .transpose()
    }
}

impl RaftLogStorage<TypeConfig> for TiKVRaftStore {
    type LogReader = Self;

    async fn get_log_state(&mut self) -> Result<LogState<TypeConfig>, io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let last_purged_log_id = txn
            .get(self.last_purged_id_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice::<LogIdOf<TypeConfig>>(&data).map_err(io_error))
            .transpose()?;
        let last_log_id = txn
            .get(self.last_log_id_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice::<LogIdOf<TypeConfig>>(&data).map_err(io_error))
            .transpose()?
            .or(last_purged_log_id);
        Ok(LogState {
            last_purged_log_id,
            last_log_id,
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        self.clone()
    }

    async fn save_vote(&mut self, vote: &VoteOf<TypeConfig>) -> Result<(), io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let data = serde_json::to_vec(vote).map_err(io_error)?;
        txn.put(self.vote_key(), data).await.map_err(io_error)?;
        txn.commit().await.map_err(io_error)?;
        Ok(())
    }

    async fn save_committed(
        &mut self,
        committed: Option<LogIdOf<TypeConfig>>,
    ) -> Result<(), io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let data = serde_json::to_vec(&committed).map_err(io_error)?;
        txn.put(self.committed_key(), data)
            .await
            .map_err(io_error)?;
        txn.commit().await.map_err(io_error)?;
        Ok(())
    }

    async fn read_committed(&mut self) -> Result<Option<LogIdOf<TypeConfig>>, io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        txn.get(self.committed_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice(&data).map_err(io_error))
            .transpose()
    }

    async fn append<I>(
        &mut self,
        entries: I,
        callback: IOFlushed<TypeConfig>,
    ) -> Result<(), io::Error>
    where
        I: IntoIterator<Item = <TypeConfig as RaftTypeConfig>::Entry> + OptionalSend,
        I::IntoIter: OptionalSend,
    {
        let result = async {
            let entries = entries.into_iter().collect::<Vec<_>>();
            if entries.is_empty() {
                return Ok(());
            }
            let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
            for entry in &entries {
                let data = serde_json::to_vec(entry).map_err(io_error)?;
                txn.put(self.log_key(entry.log_id.index), data)
                    .await
                    .map_err(io_error)?;
            }
            let last_log_id = entries.last().map(|entry| entry.log_id);
            let Some(last_log_id) = last_log_id else {
                return Err(io::Error::other("appended raft log batch is empty"));
            };
            let data = serde_json::to_vec(&last_log_id).map_err(io_error)?;
            txn.put(self.last_log_id_key(), data)
                .await
                .map_err(io_error)?;
            txn.commit().await.map_err(io_error)?;
            Ok(())
        }
        .await;

        match result {
            Ok(()) => {
                callback.io_completed(Ok(()));
                Ok(())
            }
            Err(error) => {
                callback.io_completed(Err(io::Error::new(error.kind(), error.to_string())));
                Err(error)
            }
        }
    }

    async fn truncate_after(
        &mut self,
        last_log_id: Option<LogIdOf<TypeConfig>>,
    ) -> Result<(), io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let start = last_log_id
            .map(|id| self.log_key(id.index.saturating_add(1)))
            .unwrap_or_else(|| self.log_prefix());
        let end = format!("{}~", self.log_prefix());
        let kvs = scan_range(&mut txn, start, end).await?;
        for kv in kvs {
            txn.delete(kv.key().to_owned()).await.map_err(io_error)?;
        }

        let purged = txn
            .get(self.last_purged_id_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice::<LogIdOf<TypeConfig>>(&data).map_err(io_error))
            .transpose()?;
        let new_last_log_id = last_log_id.or(purged);
        if let Some(log_id) = new_last_log_id {
            txn.put(
                self.last_log_id_key(),
                serde_json::to_vec(&log_id).map_err(io_error)?,
            )
            .await
            .map_err(io_error)?;
        } else {
            txn.delete(self.last_log_id_key()).await.map_err(io_error)?;
        }
        txn.commit().await.map_err(io_error)?;
        Ok(())
    }

    async fn purge(&mut self, log_id: LogIdOf<TypeConfig>) -> Result<(), io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let end = self.log_key(log_id.index.saturating_add(1));
        let kvs = scan_range(&mut txn, self.log_prefix(), end).await?;
        for kv in kvs {
            txn.delete(kv.key().to_owned()).await.map_err(io_error)?;
        }

        txn.put(
            self.last_purged_id_key(),
            serde_json::to_vec(&log_id).map_err(io_error)?,
        )
        .await
        .map_err(io_error)?;
        let current_last = txn
            .get(self.last_log_id_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice::<LogIdOf<TypeConfig>>(&data))
            .transpose()
            .map_err(io_error)?;
        if current_last.is_none_or(|current| current.index <= log_id.index) {
            txn.put(
                self.last_log_id_key(),
                serde_json::to_vec(&log_id).map_err(io_error)?,
            )
            .await
            .map_err(io_error)?;
        }
        txn.commit().await.map_err(io_error)?;
        Ok(())
    }
}

impl RaftSnapshotBuilder<TypeConfig> for TiKVRaftStore {
    type SnapshotData = Cursor<Vec<u8>>;

    async fn build_snapshot(
        &mut self,
    ) -> Result<SnapshotOf<TypeConfig, Self::SnapshotData>, io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let state = txn
            .get(self.last_applied_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice::<MembershipState>(&data).map_err(io_error))
            .transpose()?
            .unwrap_or_else(|| (None, StoredMembership::default()));
        let data = scan_prefix(&mut txn, &self.sm_prefix()).await?;
        let meta = SnapshotMeta {
            last_log_id: state.0,
            last_membership: state.1,
        };
        let snapshot_data = encode_snapshot_data(&data)?;

        txn.put(self.snapshot_data_key(), snapshot_data.clone())
            .await
            .map_err(io_error)?;
        txn.put(
            self.snapshot_meta_key(),
            serde_json::to_vec(&meta).map_err(io_error)?,
        )
        .await
        .map_err(io_error)?;
        txn.commit().await.map_err(io_error)?;

        Ok(Snapshot {
            meta,
            snapshot: Cursor::new(snapshot_data),
        })
    }
}

impl RaftStateMachine<TypeConfig> for TiKVRaftStore {
    type SnapshotData = Cursor<Vec<u8>>;
    type SnapshotBuilder = Self;

    async fn applied_state(
        &mut self,
    ) -> Result<(Option<LogIdOf<TypeConfig>>, StoredMembershipOf<TypeConfig>), io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let data = txn.get(self.last_applied_key()).await.map_err(io_error)?;
        data.map(|bytes| serde_json::from_slice(&bytes).map_err(io_error))
            .transpose()
            .map(|state| state.unwrap_or_else(|| (None, StoredMembership::default())))
    }

    async fn apply<Strm>(&mut self, mut entries: Strm) -> Result<(), io::Error>
    where
        Strm: futures::Stream<Item = Result<openraft::storage::EntryResponder<TypeConfig>, io::Error>>
            + Unpin
            + OptionalSend,
    {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let current = txn
            .get(self.last_applied_key())
            .await
            .map_err(io_error)?
            .map(|data| serde_json::from_slice::<MembershipState>(&data))
            .transpose()
            .map_err(io_error)?
            .unwrap_or_else(|| (None, StoredMembership::default()));
        let initial_applied = current.0;
        let mut last_applied = initial_applied;
        let mut membership = current.1;
        let mut responses = Vec::new();

        while let Some(item) = entries.next().await {
            let (entry, responder) = item?;
            last_applied = Some(entry.log_id);
            let response = match entry.payload {
                EntryPayload::Blank => String::new(),
                EntryPayload::Normal(data) => {
                    txn.put(
                        format!("{}{}", self.sm_prefix(), entry.log_id.index),
                        data.as_bytes().to_vec(),
                    )
                    .await
                    .map_err(io_error)?;
                    data
                }
                EntryPayload::Membership(new_membership) => {
                    membership = StoredMembership::new(Some(entry.log_id), new_membership);
                    String::new()
                }
            };
            responses.push((responder, response));
        }

        if last_applied != initial_applied {
            let state = serde_json::to_vec(&(last_applied, membership)).map_err(io_error)?;
            txn.put(self.last_applied_key(), state)
                .await
                .map_err(io_error)?;
            txn.commit().await.map_err(io_error)?;
        }
        for (responder, response) in responses {
            if let Some(responder) = responder {
                responder.send(response);
            }
        }
        Ok(())
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        self.clone()
    }

    async fn install_snapshot(
        &mut self,
        meta: &SnapshotMetaForType,
        snapshot: Self::SnapshotData,
    ) -> Result<(), io::Error> {
        let snapshot_data = snapshot.into_inner();
        let rows = decode_snapshot_data(&snapshot_data)?;
        let prefix = self.sm_prefix();
        if rows.iter().any(|(key, _)| !key.starts_with(&prefix)) {
            return Err(io::Error::other(
                "snapshot contains a key outside the state-machine namespace",
            ));
        }

        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        for (key, _) in scan_prefix(&mut txn, &prefix).await? {
            txn.delete(key).await.map_err(io_error)?;
        }
        for (key, value) in rows {
            txn.put(key, value.into_bytes()).await.map_err(io_error)?;
        }
        txn.put(
            self.last_applied_key(),
            serde_json::to_vec(&(meta.last_log_id.clone(), meta.last_membership.clone()))
                .map_err(io_error)?,
        )
        .await
        .map_err(io_error)?;
        txn.put(self.snapshot_data_key(), snapshot_data)
            .await
            .map_err(io_error)?;
        txn.put(
            self.snapshot_meta_key(),
            serde_json::to_vec(meta).map_err(io_error)?,
        )
        .await
        .map_err(io_error)?;
        txn.commit().await.map_err(io_error)?;
        Ok(())
    }

    async fn get_current_snapshot(
        &mut self,
    ) -> Result<Option<SnapshotOf<TypeConfig, Self::SnapshotData>>, io::Error> {
        let mut txn = self.client.begin_optimistic().await.map_err(io_error)?;
        let data = txn.get(self.snapshot_data_key()).await.map_err(io_error)?;
        let meta = txn.get(self.snapshot_meta_key()).await.map_err(io_error)?;

        match (data, meta) {
            (None, None) => Ok(None),
            (Some(data), Some(meta)) => {
                decode_snapshot_data(&data)?;
                let meta = serde_json::from_slice(&meta).map_err(io_error)?;
                Ok(Some(Snapshot {
                    meta,
                    snapshot: Cursor::new(data),
                }))
            }
            _ => Err(io::Error::other(
                "persisted snapshot data and metadata are inconsistent",
            )),
        }
    }
}

impl openraft_legacy::network_v1::SnapshotReceiverFactory<TypeConfig> for TiKVRaftStore {
    type SnapshotReceiver = Cursor<Vec<u8>>;

    async fn begin_receiving_snapshot(&mut self) -> Result<Self::SnapshotReceiver, io::Error> {
        Ok(Cursor::new(Vec::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_data_round_trips_state_machine_rows() {
        let data = vec![
            ("raft/7/sm/data/0001".to_owned(), "first".to_owned()),
            ("raft/7/sm/data/0002".to_owned(), "second".to_owned()),
        ];

        let encoded = encode_snapshot_data(&data).unwrap();
        let decoded = decode_snapshot_data(&encoded).unwrap();

        assert_eq!(decoded, data);
    }

    #[test]
    fn scan_cursor_advances_past_the_last_key_without_skipping_extensions() {
        let last = b"raft/7/sm/data/1";
        let next = next_scan_start(last).unwrap();

        assert!(next.as_bytes() > last.as_slice());
        assert!(next.as_bytes() < b"raft/7/sm/data/10".as_slice());
    }
}
