use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use etcd_client::{Client, EventType, GetOptions, LockOptions, PutOptions, WatchOptions};
use gittins_engine::{GpuSize, JobMeta};
use proto_definitions::scheduler::NodeHeartbeat;
use tokio::sync::{watch, Mutex, RwLock};

#[derive(Debug, Clone)]
pub struct NodeState {
    pub node_id: String,
    pub large_free: u32,
    pub xlarge_free: u32,
    pub utilization: f64,
    pub execution_endpoint: String,
    pub last_heartbeat_secs: f64,
    pub worker_pool_health: u32,
    pub running_jobs: u32,
}

impl From<NodeHeartbeat> for NodeState {
    fn from(heartbeat: NodeHeartbeat) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        Self {
            node_id: heartbeat.node_id,
            large_free: heartbeat.large_free,
            xlarge_free: heartbeat.xlarge_free,
            utilization: heartbeat.utilization,
            execution_endpoint: heartbeat.execution_endpoint,
            last_heartbeat_secs: now,
            worker_pool_health: heartbeat.worker_pool_health,
            running_jobs: heartbeat.running_jobs,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SlotLease {
    pub node_id: String,
    pub slice_id: String,
    pub execution_endpoint: String,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CapacitySummary {
    pub active_nodes: usize,
    pub free_large_capacity: usize,
    pub free_xlarge_capacity: usize,
    pub total_free_capacity: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DispatchModeSummary {
    pub normal_dispatches: usize,
    pub degraded_dispatches: usize,
    pub fallback_dispatches: usize,
}

#[derive(Debug, Clone)]
pub struct NodeSummary {
    pub node_id: String,
    pub utilization: f64,
    pub large_free: u32,
    pub xlarge_free: u32,
    pub execution_endpoint: String,
    pub last_heartbeat_secs: f64,
    pub health: String,
    pub worker_pool_health: u32,
    pub running_jobs: u32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobLifecycle {
    Queued,
    Dispatched,
    Running,
    Completed,
    Failed,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PersistedJob {
    pub job_id: String,
    pub user_id: String,
    pub space_id: String,
    pub tier: String,
    pub gpu_size: String,
    pub duration_hint: f64,
    pub enqueued_secs: f64,
    pub slo_deadline: f64,
    pub status: JobLifecycle,
    pub node_id: Option<String>,
    pub slice_id: Option<String>,
    pub actual_secs: Option<f64>,
    pub dispatch_mode: Option<String>,
}

impl From<&JobMeta> for PersistedJob {
    fn from(job: &JobMeta) -> Self {
        Self {
            job_id: job.job_id.clone(),
            user_id: job.user_id.clone(),
            space_id: job.space_id.clone(),
            tier: format!("{:?}", job.tier).to_lowercase(),
            gpu_size: format!("{:?}", job.size).to_lowercase(),
            duration_hint: job.duration_hint,
            enqueued_secs: job.enqueued_secs,
            slo_deadline: job.slo_deadline,
            status: JobLifecycle::Queued,
            node_id: None,
            slice_id: None,
            actual_secs: None,
            dispatch_mode: None,
        }
    }
}

#[async_trait]
pub trait SchedulerStateStore: Send + Sync {
    async fn upsert_node(&self, heartbeat: NodeHeartbeat) -> anyhow::Result<()>;
    async fn upsert_job(&self, job: &JobMeta) -> anyhow::Result<()>;
    async fn update_job_status(
        &self,
        job_id: &str,
        status: JobLifecycle,
        node_id: Option<String>,
        slice_id: Option<String>,
        actual_secs: Option<f64>,
        dispatch_mode: Option<String>,
    ) -> anyhow::Result<()>;
    async fn get_job_status(&self, job_id: &str) -> anyhow::Result<Option<PersistedJob>>;
    async fn best_node_for(
        &self,
        size: &GpuSize,
        allow_degraded: bool,
    ) -> anyhow::Result<SlotLease>;
    async fn cluster_load(&self) -> anyhow::Result<f64>;
    async fn capacity_summary(&self) -> anyhow::Result<CapacitySummary>;
    async fn dispatch_mode_summary(&self) -> anyhow::Result<DispatchModeSummary>;
    async fn node_summaries(&self) -> anyhow::Result<Vec<NodeSummary>>;
}

#[derive(Default)]
pub struct InMemoryStateStore {
    nodes: RwLock<HashMap<String, NodeState>>,
    jobs: RwLock<HashMap<String, PersistedJob>>,
}

impl InMemoryStateStore {
    fn fallback_node() -> NodeState {
        NodeState {
            node_id: "fallback-node".into(),
            large_free: 1,
            xlarge_free: 1,
            utilization: 1.0,
            execution_endpoint: "http://127.0.0.1:50052".into(),
            last_heartbeat_secs: 0.0,
            worker_pool_health: 0,
            running_jobs: 0,
        }
    }

    fn health_for(last_heartbeat_secs: f64, worker_pool_health: u32) -> String {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(last_heartbeat_secs);
        let age = now - last_heartbeat_secs;
        if age > 30.0 {
            "stale".into()
        } else if worker_pool_health == 0 {
            "degraded".into()
        } else {
            "healthy".into()
        }
    }

    fn node_order_key(node: &NodeState, size: &GpuSize) -> (u8, u32, u32, u32, u64) {
        let health_rank =
            match Self::health_for(node.last_heartbeat_secs, node.worker_pool_health).as_str() {
                "healthy" => 3,
                "degraded" => 2,
                _ => 1,
            };
        let size_free = match size {
            GpuSize::Large => node.large_free,
            GpuSize::XLarge => node.xlarge_free,
        };
        (
            health_rank,
            size_free,
            node.worker_pool_health,
            u32::MAX.saturating_sub(node.running_jobs),
            ((1.0 - node.utilization.clamp(0.0, 1.0)) * 1_000_000.0) as u64,
        )
    }

    fn select_best_node<'a>(
        nodes: impl IntoIterator<Item = &'a NodeState>,
        size: &GpuSize,
        allow_degraded: bool,
    ) -> Option<NodeState> {
        nodes
            .into_iter()
            .filter(|node| {
                match Self::health_for(node.last_heartbeat_secs, node.worker_pool_health).as_str() {
                    "healthy" => true,
                    "degraded" => allow_degraded,
                    _ => false,
                }
            })
            .filter(|node| match size {
                GpuSize::Large => node.large_free > 0,
                GpuSize::XLarge => node.xlarge_free > 0,
            })
            .max_by_key(|node| Self::node_order_key(node, size))
            .cloned()
    }
}

#[async_trait]
impl SchedulerStateStore for InMemoryStateStore {
    async fn upsert_node(&self, heartbeat: NodeHeartbeat) -> anyhow::Result<()> {
        self.nodes
            .write()
            .await
            .insert(heartbeat.node_id.clone(), heartbeat.into());
        Ok(())
    }

    async fn upsert_job(&self, job: &JobMeta) -> anyhow::Result<()> {
        self.jobs
            .write()
            .await
            .insert(job.job_id.clone(), PersistedJob::from(job));
        Ok(())
    }

    async fn update_job_status(
        &self,
        job_id: &str,
        status: JobLifecycle,
        node_id: Option<String>,
        slice_id: Option<String>,
        actual_secs: Option<f64>,
        dispatch_mode: Option<String>,
    ) -> anyhow::Result<()> {
        if let Some(job) = self.jobs.write().await.get_mut(job_id) {
            job.status = status;
            if node_id.is_some() {
                job.node_id = node_id;
            }
            if slice_id.is_some() {
                job.slice_id = slice_id;
            }
            if actual_secs.is_some() {
                job.actual_secs = actual_secs;
            }
            if dispatch_mode.is_some() {
                job.dispatch_mode = dispatch_mode;
            }
        }
        Ok(())
    }

    async fn get_job_status(&self, job_id: &str) -> anyhow::Result<Option<PersistedJob>> {
        Ok(self.jobs.read().await.get(job_id).cloned())
    }

    async fn best_node_for(
        &self,
        size: &GpuSize,
        allow_degraded: bool,
    ) -> anyhow::Result<SlotLease> {
        let guard = self.nodes.read().await;
        let best = Self::select_best_node(guard.values(), size, allow_degraded)
            .unwrap_or_else(Self::fallback_node);
        let slice_id = match size {
            GpuSize::Large => format!("{}:3g.71gb:0", best.node_id),
            GpuSize::XLarge => format!("{}:7g.141gb:0", best.node_id),
        };
        Ok(SlotLease {
            node_id: best.node_id,
            slice_id,
            execution_endpoint: best.execution_endpoint,
        })
    }

    async fn cluster_load(&self) -> anyhow::Result<f64> {
        let guard = self.nodes.read().await;
        Ok(if guard.is_empty() {
            0.3
        } else {
            guard.values().map(|n| n.utilization).sum::<f64>() / guard.len() as f64
        })
    }

    async fn capacity_summary(&self) -> anyhow::Result<CapacitySummary> {
        let guard = self.nodes.read().await;
        let free_large_capacity = guard.values().map(|n| n.large_free as usize).sum::<usize>();
        let free_xlarge_capacity = guard
            .values()
            .map(|n| n.xlarge_free as usize)
            .sum::<usize>();
        Ok(CapacitySummary {
            active_nodes: guard.len(),
            free_large_capacity,
            free_xlarge_capacity,
            total_free_capacity: free_large_capacity + free_xlarge_capacity,
        })
    }

    async fn dispatch_mode_summary(&self) -> anyhow::Result<DispatchModeSummary> {
        let guard = self.jobs.read().await;
        let mut summary = DispatchModeSummary::default();
        for job in guard.values() {
            match job.dispatch_mode.as_deref() {
                Some("normal") => summary.normal_dispatches += 1,
                Some("degraded_fallback") => summary.degraded_dispatches += 1,
                Some("fallback") => summary.fallback_dispatches += 1,
                _ => {}
            }
        }
        Ok(summary)
    }

    async fn node_summaries(&self) -> anyhow::Result<Vec<NodeSummary>> {
        let guard = self.nodes.read().await;
        let mut nodes: Vec<NodeSummary> = guard
            .values()
            .map(|n| NodeSummary {
                node_id: n.node_id.clone(),
                utilization: n.utilization,
                large_free: n.large_free,
                xlarge_free: n.xlarge_free,
                execution_endpoint: n.execution_endpoint.clone(),
                last_heartbeat_secs: n.last_heartbeat_secs,
                health: Self::health_for(n.last_heartbeat_secs, n.worker_pool_health),
                worker_pool_health: n.worker_pool_health,
                running_jobs: n.running_jobs,
            })
            .collect();
        nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        Ok(nodes)
    }
}

pub struct EtcdStateStore {
    client: Arc<Mutex<Client>>,
    prefix: String,
    node_lease_ttl_secs: i64,
    node_leases: Arc<RwLock<HashMap<String, i64>>>,
    keepalive_started: Arc<RwLock<HashSet<String>>>,
    node_cache: Arc<RwLock<HashMap<String, NodeState>>>,
    watch_started: Arc<RwLock<bool>>,
}

pub struct EtcdLeaderElector {
    client: Arc<Mutex<Client>>,
    lock_name: String,
    member_id: String,
    lease_ttl_secs: i64,
}

impl EtcdStateStore {
    pub async fn connect(
        endpoints: &[&str],
        prefix: impl Into<String>,
        node_lease_ttl_secs: i64,
    ) -> anyhow::Result<Self> {
        let client = Client::connect(endpoints, None).await?;
        Ok(Self {
            client: Arc::new(Mutex::new(client)),
            prefix: prefix.into(),
            node_lease_ttl_secs,
            node_leases: Arc::new(RwLock::new(HashMap::new())),
            keepalive_started: Arc::new(RwLock::new(HashSet::new())),
            node_cache: Arc::new(RwLock::new(HashMap::new())),
            watch_started: Arc::new(RwLock::new(false)),
        })
    }

    fn node_key(&self, node_id: &str) -> String {
        format!("{}/nodes/{}", self.prefix, node_id)
    }

    fn job_key(&self, job_id: &str) -> String {
        format!("{}/jobs/{}", self.prefix, job_id)
    }

    fn fallback_node() -> NodeState {
        InMemoryStateStore::fallback_node()
    }

    fn nodes_prefix(&self) -> String {
        format!("{}/nodes/", self.prefix)
    }

    async fn ensure_watch_task(&self) -> anyhow::Result<()> {
        if *self.watch_started.read().await {
            return Ok(());
        }
        *self.watch_started.write().await = true;

        let prefix = self.nodes_prefix();
        {
            let mut client = self.client.lock().await;
            let response = client
                .get(prefix.clone(), Some(GetOptions::new().with_prefix()))
                .await?;
            let mut cache = self.node_cache.write().await;
            cache.clear();
            for kv in response.kvs() {
                if let Ok(node) = serde_json::from_slice::<NodeHeartbeat>(kv.value()) {
                    cache.insert(node.node_id.clone(), NodeState::from(node));
                }
            }
        }

        let client = self.client.clone();
        let node_cache = self.node_cache.clone();
        let watch_started = self.watch_started.clone();
        tokio::spawn(async move {
            let watcher = {
                let mut guard = client.lock().await;
                guard
                    .watch(prefix, Some(WatchOptions::new().with_prefix()))
                    .await
            };
            let (_, mut stream) = match watcher {
                Ok(pair) => pair,
                Err(_) => {
                    *watch_started.write().await = false;
                    return;
                }
            };

            loop {
                match stream.message().await {
                    Ok(Some(response)) => {
                        for event in response.events() {
                            if let Some(kv) = event.kv() {
                                let key = String::from_utf8_lossy(kv.key()).to_string();
                                match event.event_type() {
                                    EventType::Put => {
                                        if let Ok(node) =
                                            serde_json::from_slice::<NodeHeartbeat>(kv.value())
                                        {
                                            node_cache.write().await.insert(
                                                node.node_id.clone(),
                                                NodeState::from(node),
                                            );
                                        }
                                    }
                                    EventType::Delete => {
                                        if let Some(node_id) = key.rsplit('/').next() {
                                            node_cache.write().await.remove(node_id);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        *watch_started.write().await = false;
                        break;
                    }
                }
            }
        });
        Ok(())
    }

    async fn ensure_keepalive_task(&self, node_id: &str, lease_id: i64) {
        if self.keepalive_started.read().await.contains(node_id) {
            return;
        }
        self.keepalive_started
            .write()
            .await
            .insert(node_id.to_string());
        let client = self.client.clone();
        let node_id = node_id.to_string();
        let keepalive_started = self.keepalive_started.clone();
        let interval_secs = (self.node_lease_ttl_secs.max(2) / 2).max(1) as u64;
        tokio::spawn(async move {
            let keeper_stream = {
                let mut guard = client.lock().await;
                guard.lease_keep_alive(lease_id).await
            };
            let (mut keeper, mut stream) = match keeper_stream {
                Ok(tuple) => tuple,
                Err(_) => {
                    keepalive_started.write().await.remove(&node_id);
                    return;
                }
            };
            loop {
                if keeper.keep_alive().await.is_err() {
                    keepalive_started.write().await.remove(&node_id);
                    break;
                }
                if stream.message().await.is_err() {
                    keepalive_started.write().await.remove(&node_id);
                    break;
                }
                tokio::time::sleep(Duration::from_secs(interval_secs)).await;
            }
        });
    }
}

impl EtcdLeaderElector {
    pub async fn connect(
        endpoints: &[&str],
        lock_name: impl Into<String>,
        member_id: impl Into<String>,
        lease_ttl_secs: i64,
    ) -> anyhow::Result<Self> {
        let client = Client::connect(endpoints, None).await?;
        Ok(Self {
            client: Arc::new(Mutex::new(client)),
            lock_name: lock_name.into(),
            member_id: member_id.into(),
            lease_ttl_secs,
        })
    }

    pub fn spawn(self) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        tokio::spawn(async move {
            loop {
                let campaign = self.acquire_and_hold(tx.clone()).await;
                let _ = tx.send(false);
                if campaign.is_err() {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        });
        rx
    }

    async fn acquire_and_hold(&self, leadership_tx: watch::Sender<bool>) -> anyhow::Result<()> {
        let (lease_id, lock_key) = {
            let mut client = self.client.lock().await;
            let lease = client.lease_grant(self.lease_ttl_secs, None).await?;
            let lease_id = lease.id();
            let lock = client
                .lock(
                    self.lock_name.as_bytes().to_vec(),
                    Some(LockOptions::new().with_lease(lease_id)),
                )
                .await?;
            (lease_id, lock.key().to_vec())
        };
        let _ = leadership_tx.send(true);

        let keepalive = {
            let mut client = self.client.lock().await;
            client.lease_keep_alive(lease_id).await
        }?;
        let (mut keeper, mut stream) = keepalive;
        let interval_secs = (self.lease_ttl_secs.max(2) / 2).max(1) as u64;

        loop {
            keeper.keep_alive().await?;
            match stream.message().await? {
                Some(_) => {
                    tokio::time::sleep(Duration::from_secs(interval_secs)).await;
                }
                None => break,
            }
        }

        let mut client = self.client.lock().await;
        let _ = client.unlock(lock_key).await;
        let _ = client.lease_revoke(lease_id).await;
        let _ = leadership_tx.send(false);
        tracing::warn!(member_id = %self.member_id, "scheduler leadership lost");
        Ok(())
    }
}

#[async_trait]
impl SchedulerStateStore for EtcdStateStore {
    async fn upsert_node(&self, heartbeat: NodeHeartbeat) -> anyhow::Result<()> {
        self.ensure_watch_task().await?;
        let key = self.node_key(&heartbeat.node_id);
        let value = serde_json::to_string(&heartbeat)?;
        let mut client = self.client.lock().await;
        let lease_id = if let Some(lease_id) = self
            .node_leases
            .read()
            .await
            .get(&heartbeat.node_id)
            .copied()
        {
            lease_id
        } else {
            let granted = client.lease_grant(self.node_lease_ttl_secs, None).await?;
            let lease_id = granted.id();
            self.node_leases
                .write()
                .await
                .insert(heartbeat.node_id.clone(), lease_id);
            lease_id
        };
        client
            .put(key, value, Some(PutOptions::new().with_lease(lease_id)))
            .await
            .map(|_| ())
            .map_err(anyhow::Error::from)?;
        drop(client);
        self.ensure_keepalive_task(&heartbeat.node_id, lease_id)
            .await;
        self.node_cache
            .write()
            .await
            .insert(heartbeat.node_id.clone(), heartbeat.into());
        Ok(())
    }

    async fn upsert_job(&self, job: &JobMeta) -> anyhow::Result<()> {
        let key = self.job_key(&job.job_id);
        let value = serde_json::to_string(&PersistedJob::from(job))?;
        let mut client = self.client.lock().await;
        client
            .put(key, value, Some(PutOptions::new()))
            .await
            .map(|_| ())
            .map_err(Into::into)
    }

    async fn update_job_status(
        &self,
        job_id: &str,
        status: JobLifecycle,
        node_id: Option<String>,
        slice_id: Option<String>,
        actual_secs: Option<f64>,
        dispatch_mode: Option<String>,
    ) -> anyhow::Result<()> {
        let key = self.job_key(job_id);
        let mut client = self.client.lock().await;
        let response = client.get(key.clone(), None).await?;
        if let Some(kv) = response.kvs().first() {
            let mut job: PersistedJob = serde_json::from_slice(kv.value())?;
            job.status = status;
            if node_id.is_some() {
                job.node_id = node_id;
            }
            if slice_id.is_some() {
                job.slice_id = slice_id;
            }
            if actual_secs.is_some() {
                job.actual_secs = actual_secs;
            }
            if dispatch_mode.is_some() {
                job.dispatch_mode = dispatch_mode;
            }
            client
                .put(key, serde_json::to_string(&job)?, Some(PutOptions::new()))
                .await?;
        }
        Ok(())
    }

    async fn get_job_status(&self, job_id: &str) -> anyhow::Result<Option<PersistedJob>> {
        let key = self.job_key(job_id);
        let mut client = self.client.lock().await;
        let response = client.get(key, None).await?;
        if let Some(kv) = response.kvs().first() {
            Ok(Some(serde_json::from_slice(kv.value())?))
        } else {
            Ok(None)
        }
    }

    async fn best_node_for(
        &self,
        size: &GpuSize,
        allow_degraded: bool,
    ) -> anyhow::Result<SlotLease> {
        self.ensure_watch_task().await?;
        let cache = self.node_cache.read().await;
        let best = InMemoryStateStore::select_best_node(cache.values(), size, allow_degraded)
            .unwrap_or_else(Self::fallback_node);
        let slice_id = match size {
            GpuSize::Large => format!("{}:3g.71gb:0", best.node_id),
            GpuSize::XLarge => format!("{}:7g.141gb:0", best.node_id),
        };
        Ok(SlotLease {
            node_id: best.node_id,
            slice_id,
            execution_endpoint: best.execution_endpoint,
        })
    }

    async fn cluster_load(&self) -> anyhow::Result<f64> {
        self.ensure_watch_task().await?;
        let cache = self.node_cache.read().await;
        let count = cache.len();
        let total = cache.values().map(|n| n.utilization).sum::<f64>();
        Ok(if count == 0 {
            0.3
        } else {
            total / count as f64
        })
    }

    async fn capacity_summary(&self) -> anyhow::Result<CapacitySummary> {
        self.ensure_watch_task().await?;
        let cache = self.node_cache.read().await;
        let free_large_capacity = cache.values().map(|n| n.large_free as usize).sum::<usize>();
        let free_xlarge_capacity = cache
            .values()
            .map(|n| n.xlarge_free as usize)
            .sum::<usize>();
        Ok(CapacitySummary {
            active_nodes: cache.len(),
            free_large_capacity,
            free_xlarge_capacity,
            total_free_capacity: free_large_capacity + free_xlarge_capacity,
        })
    }

    async fn dispatch_mode_summary(&self) -> anyhow::Result<DispatchModeSummary> {
        let prefix = format!("{}/jobs/", self.prefix);
        let mut client = self.client.lock().await;
        let response = client
            .get(prefix, Some(GetOptions::new().with_prefix()))
            .await?;
        let mut summary = DispatchModeSummary::default();
        for kv in response.kvs() {
            let job: PersistedJob = serde_json::from_slice(kv.value())?;
            match job.dispatch_mode.as_deref() {
                Some("normal") => summary.normal_dispatches += 1,
                Some("degraded_fallback") => summary.degraded_dispatches += 1,
                Some("fallback") => summary.fallback_dispatches += 1,
                _ => {}
            }
        }
        Ok(summary)
    }

    async fn node_summaries(&self) -> anyhow::Result<Vec<NodeSummary>> {
        self.ensure_watch_task().await?;
        let cache = self.node_cache.read().await;
        let mut nodes: Vec<NodeSummary> = cache
            .values()
            .map(|n| NodeSummary {
                node_id: n.node_id.clone(),
                utilization: n.utilization,
                large_free: n.large_free,
                xlarge_free: n.xlarge_free,
                execution_endpoint: n.execution_endpoint.clone(),
                last_heartbeat_secs: n.last_heartbeat_secs,
                health: InMemoryStateStore::health_for(n.last_heartbeat_secs, n.worker_pool_health),
                worker_pool_health: n.worker_pool_health,
                running_jobs: n.running_jobs,
            })
            .collect();
        nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        Ok(nodes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_memory_job_status_lifecycle_roundtrip() {
        let store = InMemoryStateStore::default();
        let clock = gittins_engine::MockClock::default();
        let job = JobMeta::new(
            "user",
            "space",
            gittins_engine::UserTier::Pro,
            gittins_engine::GpuSize::Large,
            10.0,
            &clock,
        );
        store.upsert_job(&job).await.unwrap();
        store
            .update_job_status(
                &job.job_id,
                JobLifecycle::Running,
                Some("node-a".into()),
                Some("node-a:3g.71gb:0".into()),
                None,
                Some("normal".into()),
            )
            .await
            .unwrap();
        let persisted = store.get_job_status(&job.job_id).await.unwrap().unwrap();
        assert!(matches!(persisted.status, JobLifecycle::Running));
        assert_eq!(persisted.node_id.as_deref(), Some("node-a"));
        assert_eq!(persisted.dispatch_mode.as_deref(), Some("normal"));
    }

    #[tokio::test]
    async fn etcd_integration_job_status_roundtrip_when_configured() {
        let endpoint = match std::env::var("ETCD_ENDPOINT") {
            Ok(v) => v,
            Err(_) => return,
        };
        let prefix = std::env::var("ETCD_PREFIX").unwrap_or_else(|_| "/zerotgpu-test".into());
        let store = EtcdStateStore::connect(&[endpoint.as_str()], prefix, 5)
            .await
            .unwrap();
        let clock = gittins_engine::MockClock::default();
        let job = JobMeta::new(
            "user-etcd",
            "space-etcd",
            gittins_engine::UserTier::Pro,
            gittins_engine::GpuSize::Large,
            10.0,
            &clock,
        );
        store.upsert_job(&job).await.unwrap();
        store
            .update_job_status(&job.job_id, JobLifecycle::Queued, None, None, None, None)
            .await
            .unwrap();
        let persisted = store.get_job_status(&job.job_id).await.unwrap();
        assert!(persisted.is_some());
    }

    #[tokio::test]
    async fn in_memory_dispatch_mode_summary_counts_modes() {
        let store = InMemoryStateStore::default();
        let clock = gittins_engine::MockClock::default();
        let mut normal = PersistedJob::from(&JobMeta::new(
            "user-a",
            "space-a",
            gittins_engine::UserTier::Pro,
            gittins_engine::GpuSize::Large,
            10.0,
            &clock,
        ));
        normal.dispatch_mode = Some("normal".into());
        let mut degraded = PersistedJob::from(&JobMeta::new(
            "user-b",
            "space-b",
            gittins_engine::UserTier::Pro,
            gittins_engine::GpuSize::Large,
            10.0,
            &clock,
        ));
        degraded.dispatch_mode = Some("degraded_fallback".into());
        let mut fallback = PersistedJob::from(&JobMeta::new(
            "user-c",
            "space-c",
            gittins_engine::UserTier::Pro,
            gittins_engine::GpuSize::Large,
            10.0,
            &clock,
        ));
        fallback.dispatch_mode = Some("fallback".into());
        let mut jobs = store.jobs.write().await;
        jobs.insert(normal.job_id.clone(), normal);
        jobs.insert(degraded.job_id.clone(), degraded);
        jobs.insert(fallback.job_id.clone(), fallback);
        drop(jobs);

        let summary = store.dispatch_mode_summary().await.unwrap();
        assert_eq!(summary.normal_dispatches, 1);
        assert_eq!(summary.degraded_dispatches, 1);
        assert_eq!(summary.fallback_dispatches, 1);
    }

    #[tokio::test]
    async fn best_node_prefers_healthy_capacity_and_skips_stale() {
        let store = InMemoryStateStore::default();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        store.nodes.write().await.insert(
            "node-stale".into(),
            NodeState {
                node_id: "node-stale".into(),
                large_free: 32,
                xlarge_free: 4,
                utilization: 0.1,
                execution_endpoint: "http://127.0.0.1:60001".into(),
                last_heartbeat_secs: now - 60.0,
                worker_pool_health: 32,
                running_jobs: 0,
            },
        );
        store.nodes.write().await.insert(
            "node-degraded".into(),
            NodeState {
                node_id: "node-degraded".into(),
                large_free: 8,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:60002".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 0,
                running_jobs: 7,
            },
        );
        store.nodes.write().await.insert(
            "node-healthy".into(),
            NodeState {
                node_id: "node-healthy".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.3,
                execution_endpoint: "http://127.0.0.1:60003".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 4,
                running_jobs: 2,
            },
        );

        let lease = store.best_node_for(&GpuSize::Large, false).await.unwrap();
        assert_eq!(lease.node_id, "node-healthy");
    }

    #[tokio::test]
    async fn best_node_rejects_degraded_for_soft_selection() {
        let store = InMemoryStateStore::default();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        store.nodes.write().await.insert(
            "node-degraded-a".into(),
            NodeState {
                node_id: "node-degraded-a".into(),
                large_free: 2,
                xlarge_free: 0,
                utilization: 0.9,
                execution_endpoint: "http://127.0.0.1:60011".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 0,
                running_jobs: 7,
            },
        );
        store.nodes.write().await.insert(
            "node-degraded-b".into(),
            NodeState {
                node_id: "node-degraded-b".into(),
                large_free: 3,
                xlarge_free: 1,
                utilization: 0.6,
                execution_endpoint: "http://127.0.0.1:60012".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 0,
                running_jobs: 7,
            },
        );

        let lease = store.best_node_for(&GpuSize::Large, false).await.unwrap();
        assert_eq!(lease.node_id, "fallback-node");
    }

    #[tokio::test]
    async fn best_node_falls_back_to_degraded_when_hard_selection_allows_it() {
        let store = InMemoryStateStore::default();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        store.nodes.write().await.insert(
            "node-degraded-a".into(),
            NodeState {
                node_id: "node-degraded-a".into(),
                large_free: 2,
                xlarge_free: 0,
                utilization: 0.9,
                execution_endpoint: "http://127.0.0.1:60011".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 0,
                running_jobs: 7,
            },
        );
        store.nodes.write().await.insert(
            "node-degraded-b".into(),
            NodeState {
                node_id: "node-degraded-b".into(),
                large_free: 3,
                xlarge_free: 1,
                utilization: 0.6,
                execution_endpoint: "http://127.0.0.1:60012".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 0,
                running_jobs: 7,
            },
        );

        let lease = store.best_node_for(&GpuSize::Large, true).await.unwrap();
        assert_eq!(lease.node_id, "node-degraded-b");
    }
}
