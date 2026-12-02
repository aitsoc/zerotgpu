use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tikv_client::RawClient;
use tokio::sync::RwLock;

#[derive(Clone, Serialize, Deserialize, PartialEq)]
pub struct SpaceRecord {
    pub space_id: String,
    pub image_ref: String,
    #[serde(default)]
    pub zero_gpu_enabled: bool,
    #[serde(default = "default_app_port")]
    pub app_port: u16,
    pub desired_state: String,
    pub current_state: String,
    pub deployment_status: String,
    pub revision: u64,
    pub updated_at_secs: f64,
    pub last_deployed_at_secs: Option<f64>,
    pub last_job_id: Option<String>,
    pub last_completed_job_id: Option<String>,
    pub env_vars: HashMap<String, String>,
    #[serde(default)]
    pub runtime_node_id: Option<String>,
    #[serde(default)]
    pub runtime_state: Option<String>,
    #[serde(default)]
    pub runtime_revision: Option<u64>,
    #[serde(default)]
    pub runtime_container_id: Option<String>,
}

fn default_app_port() -> u16 {
    7860
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SpaceAuditRecord {
    pub event: String,
    pub space_id: String,
    pub revision: u64,
    pub desired_state: String,
    pub current_state: String,
    pub deployment_status: String,
    pub updated_at_secs: f64,
    pub last_job_id: Option<String>,
    pub last_completed_job_id: Option<String>,
}

impl SpaceAuditRecord {
    pub fn from_space(event: &str, status: &SpaceRecord) -> Self {
        Self {
            event: event.into(),
            space_id: status.space_id.clone(),
            revision: status.revision,
            desired_state: status.desired_state.clone(),
            current_state: status.current_state.clone(),
            deployment_status: status.deployment_status.clone(),
            updated_at_secs: status.updated_at_secs,
            last_job_id: status.last_job_id.clone(),
            last_completed_job_id: status.last_completed_job_id.clone(),
        }
    }
}

#[derive(Clone, Default)]
pub struct SpaceAuditFilter {
    pub event: Option<String>,
    pub since_secs: Option<f64>,
    pub until_secs: Option<f64>,
    pub cursor: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SpaceAuditPage {
    pub events: Vec<SpaceAuditRecord>,
    pub next_cursor: Option<String>,
}

#[async_trait]
pub trait SpaceStore: Send + Sync {
    async fn get_space(&self, space_id: &str) -> anyhow::Result<Option<SpaceRecord>>;
    async fn load_spaces(&self) -> anyhow::Result<HashMap<String, SpaceRecord>>;
    async fn upsert_space(&self, status: &SpaceRecord) -> anyhow::Result<()>;
    async fn replace_space_if_unchanged(
        &self,
        expected: &SpaceRecord,
        replacement: &SpaceRecord,
    ) -> anyhow::Result<bool>;
    async fn claim_runtime_placement(
        &self,
        candidate: &SpaceRecord,
    ) -> anyhow::Result<Option<SpaceRecord>>;
    async fn commit_runtime_placement(
        &self,
        expected: &SpaceRecord,
        replacement: &SpaceRecord,
    ) -> anyhow::Result<bool>;
    async fn mark_runtime_ready(
        &self,
        expected: &SpaceRecord,
        updated_at_secs: f64,
    ) -> anyhow::Result<Option<SpaceRecord>>;
    async fn mark_runtime_stopped(
        &self,
        expected: &SpaceRecord,
        updated_at_secs: f64,
    ) -> anyhow::Result<Option<SpaceRecord>>;
    async fn append_audit(&self, record: &SpaceAuditRecord) -> anyhow::Result<()>;
    async fn list_audit(
        &self,
        space_id: &str,
        filter: &SpaceAuditFilter,
        limit: usize,
    ) -> anyhow::Result<SpaceAuditPage>;
}

#[derive(Default)]
pub struct InMemorySpaceStore {
    spaces: RwLock<HashMap<String, SpaceRecord>>,
    audit: RwLock<Vec<SpaceAuditRecord>>,
}

#[async_trait]
impl SpaceStore for InMemorySpaceStore {
    async fn get_space(&self, space_id: &str) -> anyhow::Result<Option<SpaceRecord>> {
        Ok(self.spaces.read().await.get(space_id).cloned())
    }

    async fn load_spaces(&self) -> anyhow::Result<HashMap<String, SpaceRecord>> {
        Ok(self.spaces.read().await.clone())
    }

    async fn upsert_space(&self, status: &SpaceRecord) -> anyhow::Result<()> {
        self.spaces
            .write()
            .await
            .insert(status.space_id.clone(), status.clone());
        Ok(())
    }

    async fn replace_space_if_unchanged(
        &self,
        expected: &SpaceRecord,
        replacement: &SpaceRecord,
    ) -> anyhow::Result<bool> {
        if expected.space_id != replacement.space_id {
            anyhow::bail!("Space replacement cannot change the Space ID");
        }
        let mut spaces = self.spaces.write().await;
        if spaces.get(&expected.space_id) != Some(expected) {
            return Ok(false);
        }
        spaces.insert(replacement.space_id.clone(), replacement.clone());
        Ok(true)
    }

    async fn claim_runtime_placement(
        &self,
        candidate: &SpaceRecord,
    ) -> anyhow::Result<Option<SpaceRecord>> {
        validate_placement_candidate(candidate)?;
        let mut spaces = self.spaces.write().await;
        match spaces.get(&candidate.space_id) {
            Some(existing) => match placement_claim_decision(existing, candidate) {
                Some(PlacementClaimDecision::Claim) => {
                    spaces.insert(candidate.space_id.clone(), candidate.clone());
                    Ok(Some(candidate.clone()))
                }
                Some(PlacementClaimDecision::Existing) => Ok(Some(existing.clone())),
                None => Ok(None),
            },
            None => {
                spaces.insert(candidate.space_id.clone(), candidate.clone());
                Ok(Some(candidate.clone()))
            }
        }
    }

    async fn commit_runtime_placement(
        &self,
        expected: &SpaceRecord,
        replacement: &SpaceRecord,
    ) -> anyhow::Result<bool> {
        validate_placement_commit(expected, replacement)?;
        let mut spaces = self.spaces.write().await;
        let Some(current) = spaces.get(&expected.space_id) else {
            return Ok(false);
        };
        if !is_active_starting_placement(current, expected) {
            return Ok(false);
        }
        spaces.insert(replacement.space_id.clone(), replacement.clone());
        Ok(true)
    }

    async fn mark_runtime_ready(
        &self,
        expected: &SpaceRecord,
        updated_at_secs: f64,
    ) -> anyhow::Result<Option<SpaceRecord>> {
        validate_runtime_placement_identity(expected)?;
        if !updated_at_secs.is_finite() {
            anyhow::bail!("Space readiness timestamp must be finite");
        }
        let mut spaces = self.spaces.write().await;
        let Some(current) = spaces.get(&expected.space_id).cloned() else {
            return Ok(None);
        };
        if !same_runtime_placement(&current, expected) {
            return Ok(None);
        }
        if current.runtime_state.as_deref() == Some("ready") {
            return Ok(Some(current));
        }
        if !is_active_starting_placement(&current, expected) {
            return Ok(None);
        }
        let ready = ready_space_record(current, updated_at_secs);
        spaces.insert(ready.space_id.clone(), ready.clone());
        Ok(Some(ready))
    }

    async fn mark_runtime_stopped(
        &self,
        expected: &SpaceRecord,
        updated_at_secs: f64,
    ) -> anyhow::Result<Option<SpaceRecord>> {
        validate_runtime_placement_identity(expected)?;
        let mut spaces = self.spaces.write().await;
        let Some(current) = spaces.get(&expected.space_id).cloned() else {
            return Ok(None);
        };
        if !same_runtime_placement(&current, expected) {
            return Ok(None);
        }
        let stopped = stopped_space_record(current, updated_at_secs);
        spaces.insert(stopped.space_id.clone(), stopped.clone());
        Ok(Some(stopped))
    }

    async fn append_audit(&self, record: &SpaceAuditRecord) -> anyhow::Result<()> {
        self.audit.write().await.push(record.clone());
        Ok(())
    }

    async fn list_audit(
        &self,
        space_id: &str,
        filter: &SpaceAuditFilter,
        limit: usize,
    ) -> anyhow::Result<SpaceAuditPage> {
        let cursor = filter.cursor.as_deref();
        let mut entries = self
            .audit
            .read()
            .await
            .iter()
            .filter(|record| record.space_id == space_id)
            .filter(|record| {
                filter
                    .event
                    .as_ref()
                    .map(|event| record.event == *event)
                    .unwrap_or(true)
            })
            .filter(|record| {
                filter
                    .since_secs
                    .map(|since| record.updated_at_secs >= since)
                    .unwrap_or(true)
            })
            .filter(|record| {
                filter
                    .until_secs
                    .map(|until| record.updated_at_secs <= until)
                    .unwrap_or(true)
            })
            .cloned()
            .collect::<Vec<_>>();
        entries.sort_by(|a, b| b.updated_at_secs.total_cmp(&a.updated_at_secs));
        if let Some(cursor) = cursor {
            if let Some(index) = entries
                .iter()
                .position(|record| audit_cursor(record) == cursor)
            {
                entries = entries.into_iter().skip(index + 1).collect();
            }
        }
        let next_cursor = if entries.len() > limit {
            entries.get(limit - 1).map(audit_cursor)
        } else {
            None
        };
        entries.truncate(limit);
        Ok(SpaceAuditPage {
            events: entries,
            next_cursor,
        })
    }
}

pub struct TiKVSpaceStore {
    client: Arc<RawClient>,
    prefix: String,
}

impl TiKVSpaceStore {
    const MAX_PLACEMENT_CAS_RETRIES: usize = 8;

    pub async fn connect(pd_endpoints: Vec<String>, prefix: String) -> anyhow::Result<Self> {
        let client = RawClient::new(pd_endpoints).await?;
        Ok(Self {
            client: Arc::new(client),
            prefix,
        })
    }

    fn space_key(&self, space_id: &str) -> String {
        format!("{}:spaces:{}", self.prefix, space_id)
    }

    fn audit_prefix(&self, space_id: &str) -> String {
        format!("{}:spaces:audit:{}:", self.prefix, space_id)
    }

    fn audit_key(
        &self,
        space_id: &str,
        updated_at_secs: f64,
        revision: u64,
        event: &str,
    ) -> String {
        let micros = (updated_at_secs.max(0.0) * 1_000_000.0).round() as u64;
        format!(
            "{}{:020}:rev{:020}:{}",
            self.audit_prefix(space_id),
            micros,
            revision,
            event
        )
    }
}

#[async_trait]
impl SpaceStore for TiKVSpaceStore {
    async fn get_space(&self, space_id: &str) -> anyhow::Result<Option<SpaceRecord>> {
        self.client
            .get(self.space_key(space_id))
            .await?
            .map(|value| {
                serde_json::from_slice(&value)
                    .map_err(|error| anyhow::anyhow!("invalid Space record: {error}"))
            })
            .transpose()
    }

    async fn load_spaces(&self) -> anyhow::Result<HashMap<String, SpaceRecord>> {
        let prefix = format!("{}:spaces:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 1000).await?;
        let mut spaces = HashMap::new();
        for kv in kvs {
            if let Ok(record) = serde_json::from_slice::<SpaceRecord>(kv.value()) {
                spaces.insert(record.space_id.clone(), record);
            }
        }
        Ok(spaces)
    }

    async fn upsert_space(&self, status: &SpaceRecord) -> anyhow::Result<()> {
        let key = self.space_key(&status.space_id);
        let value = serde_json::to_vec(status)?;
        self.client.put(key, value).await?;
        Ok(())
    }

    async fn replace_space_if_unchanged(
        &self,
        expected: &SpaceRecord,
        replacement: &SpaceRecord,
    ) -> anyhow::Result<bool> {
        if expected.space_id != replacement.space_id {
            anyhow::bail!("Space replacement cannot change the Space ID");
        }
        let key = self.space_key(&expected.space_id);
        let Some(current_bytes) = self.client.get(key.clone()).await? else {
            return Ok(false);
        };
        let current: SpaceRecord = serde_json::from_slice(&current_bytes)
            .map_err(|error| anyhow::anyhow!("invalid Space record: {error}"))?;
        if current != *expected {
            return Ok(false);
        }

        let atomic_client = self.client.with_atomic_for_cas();
        let swapped = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            atomic_client.compare_and_swap(
                key,
                Some(current_bytes),
                serde_json::to_vec(replacement)?,
            ),
        )
        .await
        .map_err(|_| anyhow::anyhow!("timed out replacing Space record"))?
        .map_err(|error| anyhow::anyhow!("failed to replace Space record: {error}"))?
        .1;
        Ok(swapped)
    }

    async fn claim_runtime_placement(
        &self,
        candidate: &SpaceRecord,
    ) -> anyhow::Result<Option<SpaceRecord>> {
        validate_placement_candidate(candidate)?;
        let key = self.space_key(&candidate.space_id);
        let replacement = serde_json::to_vec(candidate)?;

        for _ in 0..Self::MAX_PLACEMENT_CAS_RETRIES {
            let current = self.client.get(key.clone()).await?;
            if let Some(bytes) = current.as_deref() {
                let existing: SpaceRecord = serde_json::from_slice(bytes)
                    .map_err(|error| anyhow::anyhow!("invalid Space record: {error}"))?;
                match placement_claim_decision(&existing, candidate) {
                    Some(PlacementClaimDecision::Existing) => return Ok(Some(existing)),
                    Some(PlacementClaimDecision::Claim) => {}
                    None => return Ok(None),
                }
            }

            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                atomic_client.compare_and_swap(key.clone(), current, replacement.clone()),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out claiming Space runtime placement"))?
            .map_err(|error| anyhow::anyhow!("failed to claim Space runtime placement: {error}"))?
            .1;
            if swapped {
                return Ok(Some(candidate.clone()));
            }
        }

        anyhow::bail!(
            "Space runtime placement changed concurrently after {} CAS attempts",
            Self::MAX_PLACEMENT_CAS_RETRIES
        )
    }

    async fn commit_runtime_placement(
        &self,
        expected: &SpaceRecord,
        replacement: &SpaceRecord,
    ) -> anyhow::Result<bool> {
        validate_placement_commit(expected, replacement)?;
        let key = self.space_key(&expected.space_id);
        let replacement_bytes = serde_json::to_vec(replacement)?;

        for _ in 0..Self::MAX_PLACEMENT_CAS_RETRIES {
            let Some(current_bytes) = self.client.get(key.clone()).await? else {
                return Ok(false);
            };
            let current: SpaceRecord = serde_json::from_slice(&current_bytes)
                .map_err(|error| anyhow::anyhow!("invalid Space record: {error}"))?;
            if !is_active_starting_placement(&current, expected) {
                return Ok(false);
            }

            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                atomic_client.compare_and_swap(
                    key.clone(),
                    Some(current_bytes),
                    replacement_bytes.clone(),
                ),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out committing Space runtime placement"))?
            .map_err(|error| anyhow::anyhow!("failed to commit Space runtime placement: {error}"))?
            .1;
            if swapped {
                return Ok(true);
            }
        }

        anyhow::bail!(
            "Space runtime placement changed concurrently after {} CAS attempts",
            Self::MAX_PLACEMENT_CAS_RETRIES
        )
    }

    async fn mark_runtime_ready(
        &self,
        expected: &SpaceRecord,
        updated_at_secs: f64,
    ) -> anyhow::Result<Option<SpaceRecord>> {
        validate_runtime_placement_identity(expected)?;
        if !updated_at_secs.is_finite() {
            anyhow::bail!("Space readiness timestamp must be finite");
        }
        let key = self.space_key(&expected.space_id);
        for _ in 0..Self::MAX_PLACEMENT_CAS_RETRIES {
            let Some(current_bytes) = self.client.get(key.clone()).await? else {
                return Ok(None);
            };
            let current: SpaceRecord = serde_json::from_slice(&current_bytes)
                .map_err(|error| anyhow::anyhow!("invalid Space record: {error}"))?;
            if !same_runtime_placement(&current, expected) {
                return Ok(None);
            }
            if current.runtime_state.as_deref() == Some("ready") {
                return Ok(Some(current));
            }
            if !is_active_starting_placement(&current, expected) {
                return Ok(None);
            }
            let ready = ready_space_record(current, updated_at_secs);
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                self.client.with_atomic_for_cas().compare_and_swap(
                    key.clone(),
                    Some(current_bytes),
                    serde_json::to_vec(&ready)?,
                ),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out marking Space application ready"))?
            .map_err(|error| {
                anyhow::anyhow!("failed to persist Space application readiness: {error}")
            })?
            .1;
            if swapped {
                return Ok(Some(ready));
            }
        }
        anyhow::bail!(
            "Space readiness state changed concurrently after {} CAS attempts",
            Self::MAX_PLACEMENT_CAS_RETRIES
        )
    }

    async fn mark_runtime_stopped(
        &self,
        expected: &SpaceRecord,
        updated_at_secs: f64,
    ) -> anyhow::Result<Option<SpaceRecord>> {
        validate_runtime_placement_identity(expected)?;
        let key = self.space_key(&expected.space_id);

        for _ in 0..Self::MAX_PLACEMENT_CAS_RETRIES {
            let Some(current_bytes) = self.client.get(key.clone()).await? else {
                return Ok(None);
            };
            let current: SpaceRecord = serde_json::from_slice(&current_bytes)
                .map_err(|error| anyhow::anyhow!("invalid Space record: {error}"))?;
            if !same_runtime_placement(&current, expected) {
                return Ok(None);
            }
            let stopped = stopped_space_record(current, updated_at_secs);
            let replacement = serde_json::to_vec(&stopped)?;
            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                atomic_client.compare_and_swap(key.clone(), Some(current_bytes), replacement),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out marking Space runtime stopped"))?
            .map_err(|error| anyhow::anyhow!("failed to mark Space runtime stopped: {error}"))?
            .1;
            if swapped {
                return Ok(Some(stopped));
            }
        }

        anyhow::bail!(
            "Space runtime placement changed concurrently after {} CAS attempts",
            Self::MAX_PLACEMENT_CAS_RETRIES
        )
    }

    async fn append_audit(&self, record: &SpaceAuditRecord) -> anyhow::Result<()> {
        let key = self.audit_key(
            &record.space_id,
            record.updated_at_secs,
            record.revision,
            &record.event,
        );
        let value = serde_json::to_vec(record)?;
        self.client.put(key, value).await?;
        Ok(())
    }

    async fn list_audit(
        &self,
        space_id: &str,
        filter: &SpaceAuditFilter,
        limit: usize,
    ) -> anyhow::Result<SpaceAuditPage> {
        let prefix = self.audit_prefix(space_id);
        let mut entries = self
            .client
            .scan(prefix.clone().., limit.saturating_mul(4).max(32) as u32)
            .await?
            .into_iter()
            .map(|kv| serde_json::from_slice::<SpaceAuditRecord>(kv.value()))
            .collect::<Result<Vec<_>, _>>()?;
        entries.retain(|record| {
            filter
                .event
                .as_ref()
                .map(|event| record.event == *event)
                .unwrap_or(true)
                && filter
                    .since_secs
                    .map(|since| record.updated_at_secs >= since)
                    .unwrap_or(true)
                && filter
                    .until_secs
                    .map(|until| record.updated_at_secs <= until)
                    .unwrap_or(true)
        });
        entries.sort_by(|a, b| b.updated_at_secs.total_cmp(&a.updated_at_secs));
        if let Some(cursor) = filter.cursor.as_deref() {
            if let Some(index) = entries
                .iter()
                .position(|record| audit_cursor(record) == cursor)
            {
                entries = entries.into_iter().skip(index + 1).collect();
            }
        }
        let next_cursor = if entries.len() > limit {
            entries.get(limit - 1).map(audit_cursor)
        } else {
            None
        };
        entries.truncate(limit);
        Ok(SpaceAuditPage {
            events: entries,
            next_cursor,
        })
    }
}

fn validate_placement_candidate(candidate: &SpaceRecord) -> anyhow::Result<()> {
    if candidate.space_id.trim().is_empty()
        || candidate.revision == 0
        || candidate
            .runtime_node_id
            .as_deref()
            .map(str::is_empty)
            .unwrap_or(true)
        || candidate.runtime_revision != Some(candidate.revision)
        || candidate.runtime_state.as_deref() != Some("starting")
    {
        anyhow::bail!("invalid Space runtime placement candidate");
    }
    Ok(())
}

fn validate_placement_commit(
    expected: &SpaceRecord,
    replacement: &SpaceRecord,
) -> anyhow::Result<()> {
    if expected.space_id != replacement.space_id
        || expected.revision != replacement.revision
        || expected.runtime_node_id != replacement.runtime_node_id
        || expected.runtime_revision != replacement.runtime_revision
        || expected.runtime_state.as_deref() != Some("starting")
        || replacement.runtime_state.as_deref() != Some("starting")
        || expected.runtime_revision != Some(expected.revision)
    {
        anyhow::bail!("invalid Space runtime placement commit");
    }
    Ok(())
}

fn is_active_starting_placement(current: &SpaceRecord, expected: &SpaceRecord) -> bool {
    current.revision == expected.revision
        && current.runtime_revision == expected.runtime_revision
        && current.runtime_node_id == expected.runtime_node_id
        && current.runtime_state.as_deref() == Some("starting")
}

fn validate_runtime_placement_identity(expected: &SpaceRecord) -> anyhow::Result<()> {
    if expected.space_id.trim().is_empty()
        || expected
            .runtime_revision
            .map(|revision| revision == 0)
            .unwrap_or(true)
        || expected
            .runtime_node_id
            .as_deref()
            .map(str::is_empty)
            .unwrap_or(true)
    {
        anyhow::bail!("invalid Space runtime placement identity");
    }
    Ok(())
}

fn same_runtime_placement(current: &SpaceRecord, expected: &SpaceRecord) -> bool {
    current.space_id == expected.space_id
        && current.runtime_revision == expected.runtime_revision
        && current.runtime_node_id == expected.runtime_node_id
}

fn stopped_space_record(mut current: SpaceRecord, updated_at_secs: f64) -> SpaceRecord {
    current.desired_state = "stopped".into();
    current.current_state = "stopped".into();
    current.deployment_status = "stopped".into();
    current.runtime_state = Some("stopped".into());
    current.updated_at_secs = updated_at_secs;
    current
}

fn ready_space_record(mut current: SpaceRecord, updated_at_secs: f64) -> SpaceRecord {
    current.desired_state = "running".into();
    current.current_state = "running".into();
    current.deployment_status = "running".into();
    current.runtime_state = Some("ready".into());
    current.updated_at_secs = updated_at_secs;
    current.last_deployed_at_secs = Some(updated_at_secs);
    current
}

enum PlacementClaimDecision {
    Claim,
    Existing,
}

fn placement_claim_decision(
    existing: &SpaceRecord,
    candidate: &SpaceRecord,
) -> Option<PlacementClaimDecision> {
    if existing.revision != candidate.revision {
        return None;
    }
    if existing.runtime_state.as_deref() == Some("stopped") {
        return Some(PlacementClaimDecision::Claim);
    }
    match (
        existing.runtime_node_id.as_deref(),
        existing.runtime_revision,
        existing.runtime_state.as_deref(),
    ) {
        (None, None, None) => Some(PlacementClaimDecision::Claim),
        (Some(_), Some(revision), Some(state))
            if revision == candidate.revision && state != "stopped" =>
        {
            Some(PlacementClaimDecision::Existing)
        }
        _ => None,
    }
}

fn audit_cursor(record: &SpaceAuditRecord) -> String {
    format!(
        "{:020.6}:{}:{}",
        record.updated_at_secs, record.revision, record.event
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(node_id: &str, revision: u64) -> SpaceRecord {
        SpaceRecord {
            space_id: "space-a".into(),
            image_ref: "registry.example/space-a:latest".into(),
            zero_gpu_enabled: true,
            app_port: 7860,
            desired_state: "running".into(),
            current_state: "starting".into(),
            deployment_status: "starting".into(),
            revision,
            updated_at_secs: 1.0,
            last_deployed_at_secs: None,
            last_job_id: None,
            last_completed_job_id: None,
            env_vars: HashMap::new(),
            runtime_node_id: Some(node_id.into()),
            runtime_state: Some("starting".into()),
            runtime_revision: Some(revision),
            runtime_container_id: None,
        }
    }

    #[tokio::test]
    async fn concurrent_placement_claims_reuse_one_persisted_node() {
        let store = Arc::new(InMemorySpaceStore::default());
        let first = candidate("node-a", 1);
        let second = candidate("node-b", 1);
        let (first_result, second_result) = tokio::join!(
            store.claim_runtime_placement(&first),
            store.claim_runtime_placement(&second)
        );
        let first_result = first_result.unwrap().unwrap();
        let second_result = second_result.unwrap().unwrap();

        assert_eq!(first_result.runtime_node_id, second_result.runtime_node_id);
        assert_eq!(
            store.load_spaces().await.unwrap()["space-a"].runtime_node_id,
            first_result.runtime_node_id
        );
    }

    #[tokio::test]
    async fn active_placement_cannot_be_replaced_by_another_revision() {
        let store = InMemorySpaceStore::default();
        store
            .claim_runtime_placement(&candidate("node-a", 1))
            .await
            .unwrap();

        assert!(
            store
                .claim_runtime_placement(&candidate("node-b", 2))
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn stale_start_commit_cannot_overwrite_a_stopped_placement() {
        let store = InMemorySpaceStore::default();
        let placement = candidate("node-a", 1);
        let claimed = store
            .claim_runtime_placement(&placement)
            .await
            .unwrap()
            .unwrap();
        let mut stopped = placement.clone();
        stopped.desired_state = "stopped".into();
        stopped.current_state = "stopped".into();
        stopped.deployment_status = "stopped".into();
        stopped.runtime_state = Some("stopped".into());
        store.upsert_space(&stopped).await.unwrap();

        let mut completed = placement;
        completed.runtime_container_id = Some("container-1".into());
        assert!(
            !store
                .commit_runtime_placement(&claimed, &completed)
                .await
                .unwrap()
        );
        assert_eq!(
            store
                .get_space("space-a")
                .await
                .unwrap()
                .unwrap()
                .runtime_state,
            Some("stopped".into())
        );
    }

    #[tokio::test]
    async fn runtime_readiness_is_revision_scoped_and_idempotent() {
        let store = InMemorySpaceStore::default();
        let placement = candidate("node-a", 1);
        let claimed = store
            .claim_runtime_placement(&placement)
            .await
            .unwrap()
            .unwrap();
        let mut started = claimed.clone();
        started.runtime_container_id = Some("container-1".into());
        assert!(
            store
                .commit_runtime_placement(&claimed, &started)
                .await
                .unwrap()
        );

        let ready = store
            .mark_runtime_ready(&started, 10.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ready.runtime_state.as_deref(), Some("ready"));
        assert_eq!(ready.current_state, "running");
        assert_eq!(ready.deployment_status, "running");
        assert!(store.mark_runtime_ready(&started, 11.0).await.unwrap() == Some(ready.clone()));

        let mut stale = started;
        stale.runtime_node_id = Some("node-b".into());
        assert!(
            store
                .mark_runtime_ready(&stale, 12.0)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn stop_keeps_newer_space_revision_while_releasing_old_runtime() {
        let store = InMemorySpaceStore::default();
        let old_placement = candidate("node-a", 1);
        store.claim_runtime_placement(&old_placement).await.unwrap();
        let mut newer_revision = old_placement.clone();
        newer_revision.revision = 2;
        newer_revision.image_ref = "registry.example/space-a:v2".into();
        newer_revision.runtime_revision = Some(1);
        store.upsert_space(&newer_revision).await.unwrap();

        let stopped = store
            .mark_runtime_stopped(&old_placement, 3.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stopped.revision, 2);
        assert_eq!(stopped.runtime_revision, Some(1));
        assert_eq!(stopped.runtime_state.as_deref(), Some("stopped"));
        assert_eq!(stopped.image_ref, "registry.example/space-a:v2");
    }
}
