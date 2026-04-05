use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tikv_client::RawClient;
use tokio::sync::RwLock;

#[derive(Clone, Serialize, Deserialize)]
pub struct SpaceRecord {
    pub space_id: String,
    pub image_ref: String,
    pub desired_state: String,
    pub current_state: String,
    pub deployment_status: String,
    pub revision: u64,
    pub updated_at_secs: f64,
    pub last_deployed_at_secs: Option<f64>,
    pub last_job_id: Option<String>,
    pub last_completed_job_id: Option<String>,
    pub env_vars: HashMap<String, String>,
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
    async fn load_spaces(&self) -> anyhow::Result<HashMap<String, SpaceRecord>>;
    async fn upsert_space(&self, status: &SpaceRecord) -> anyhow::Result<()>;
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
            if let Some(index) = entries.iter().position(|record| audit_cursor(record) == cursor) {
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

    fn audit_key(&self, space_id: &str, updated_at_secs: f64, revision: u64, event: &str) -> String {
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
            if let Some(index) = entries.iter().position(|record| audit_cursor(record) == cursor) {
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

fn audit_cursor(record: &SpaceAuditRecord) -> String {
    format!(
        "{:020.6}:{}:{}",
        record.updated_at_secs, record.revision, record.event
    )
}
