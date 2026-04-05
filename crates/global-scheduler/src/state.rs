use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use gittins_engine::{GpuSize, JobMeta};
use proto_definitions::scheduler::NodeHeartbeat;
use tikv_client::RawClient;
use tokio::sync::RwLock;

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
    // ── Multi-GPU aggregated telemetry (v1.1) ──
    pub avg_utilization: f64,
    pub min_utilization: f64,
    pub avg_gpu_temp: u32,
    pub avg_gpu_power: u32,
    pub is_healthy: bool,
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
            avg_utilization: heartbeat.avg_utilization,
            min_utilization: heartbeat.min_utilization,
            avg_gpu_temp: heartbeat.avg_gpu_temp,
            avg_gpu_power: heartbeat.avg_gpu_power,
            is_healthy: heartbeat.is_healthy,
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
    // ── Multi-GPU aggregated telemetry (v1.1) ──
    pub avg_utilization: f64,
    pub min_utilization: f64,
    pub avg_gpu_temp: u32,
    pub avg_gpu_power: u32,
    pub is_healthy: bool,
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
            avg_utilization: 0.0,
            min_utilization: 0.0,
            avg_gpu_temp: 0,
            avg_gpu_power: 0,
            is_healthy: false,
        }
    }

    fn health_for(last_heartbeat_secs: f64, worker_pool_health: u32, is_healthy: bool) -> String {
        // Explicit NVML health failure takes top priority
        if !is_healthy {
            return "unhealthy".into();
        }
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
        let health_rank = match Self::health_for(
            node.last_heartbeat_secs,
            node.worker_pool_health,
            node.is_healthy,
        )
        .as_str()
        {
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
                // Nodes with NVML failure are never eligible, regardless of allow_degraded
                if !node.is_healthy {
                    return false;
                }
                match Self::health_for(
                    node.last_heartbeat_secs,
                    node.worker_pool_health,
                    node.is_healthy,
                )
                .as_str()
                {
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
                health: Self::health_for(n.last_heartbeat_secs, n.worker_pool_health, n.is_healthy),
                worker_pool_health: n.worker_pool_health,
                running_jobs: n.running_jobs,
                avg_utilization: n.avg_utilization,
                min_utilization: n.min_utilization,
                avg_gpu_temp: n.avg_gpu_temp,
                avg_gpu_power: n.avg_gpu_power,
                is_healthy: n.is_healthy,
            })
            .collect();
        nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        Ok(nodes)
    }
}

pub struct TiKVStateStore {
    client: Arc<RawClient>,
    prefix: String,
}

impl TiKVStateStore {
    // ✅ P0-2: TiKV Timeout and Retry Constants
    const OPERATION_TIMEOUT_SECS: u64 = 5;
    const MAX_RETRIES: u32 = 3;
    const INITIAL_BACKOFF_MS: u64 = 50;
    const MAX_BACKOFF_MS: u64 = 5000;

    pub async fn connect(pd_endpoints: Vec<String>, prefix: String) -> anyhow::Result<Self> {
        let client = RawClient::new(pd_endpoints).await?;
        Ok(Self {
            client: Arc::new(client),
            prefix,
        })
    }

    fn node_key(&self, node_id: &str) -> String {
        format!("{}:nodes:{}", self.prefix, node_id)
    }

    fn job_key(&self, job_id: &str) -> String {
        format!("{}:jobs:{}", self.prefix, job_id)
    }

    fn fallback_node() -> NodeState {
        InMemoryStateStore::fallback_node()
    }

    // ✅ P0-2: Add Timeout Wrapper
    async fn with_timeout<F, T>(&self, f: F) -> anyhow::Result<T>
    where
        F: std::future::Future<Output = anyhow::Result<T>>,
    {
        tokio::time::timeout(
            std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
            f,
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "TiKV operation timeout after {:?}s",
                Self::OPERATION_TIMEOUT_SECS
            )
        })?
    }

    //✅ P0-2: Added retry wrapper with exponential backoff.
    async fn retry_with_backoff<F, Fut, T>(&self, mut f: F) -> anyhow::Result<T>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<T>>,
    {
        let mut backoff_ms = Self::INITIAL_BACKOFF_MS;

        for attempt in 0..Self::MAX_RETRIES {
            match self.with_timeout(f()).await {
                Ok(result) => {
                    if attempt > 0 {
                        tracing::info!("TiKV operation succeeded after {} retries", attempt);
                    }
                    return Ok(result);
                }
                Err(e) if attempt < Self::MAX_RETRIES - 1 => {
                    tracing::warn!(
                        "TiKV operation failed (attempt {}/{}): {}, retrying in {}ms",
                        attempt + 1,
                        Self::MAX_RETRIES,
                        e,
                        backoff_ms
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
                    backoff_ms = (backoff_ms as f64 * 1.5) as u64;
                    backoff_ms = backoff_ms.min(Self::MAX_BACKOFF_MS);
                }
                Err(e) => {
                    tracing::error!(
                        "TiKV operation failed after {} retries: {}",
                        Self::MAX_RETRIES,
                        e
                    );
                    return Err(e);
                }
            }
        }

        unreachable!()
    }

    // ✅ P0-2: Health Check
    pub async fn health_check(&self) -> anyhow::Result<()> {
        self.with_timeout(async {
            self.client
                .get("tikv_health_check_key".to_string())
                .await
                .map_err(|e| anyhow::anyhow!("Health check failed: {}", e))?;
            Ok(())
        })
        .await
    }
}

#[async_trait]
impl SchedulerStateStore for TiKVStateStore {
    async fn upsert_node(&self, heartbeat: NodeHeartbeat) -> anyhow::Result<()> {
        let key = self.node_key(&heartbeat.node_id);
        let value = serde_json::to_vec(&heartbeat)?;

        // ✅P0-2: Using a Retry Wrapper
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let key = key.clone();
            let value = value.clone();
            async move {
                client
                    .put(key, value)
                    .await
                    .map_err(|e| anyhow::anyhow!("TiKV put failed: {}", e))
            }
        })
        .await?;

        tracing::debug!(node_id = %heartbeat.node_id, "Node upserted successfully");
        Ok(())
    }

    async fn upsert_job(&self, job: &JobMeta) -> anyhow::Result<()> {
        let key = self.job_key(&job.job_id);
        let value = serde_json::to_vec(&PersistedJob::from(job))?;

        // P0-2: use the retry wrapper for persistence updates.
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let key = key.clone();
            let value = value.clone();
            async move {
                client
                    .put(key, value)
                    .await
                    .map_err(|e| anyhow::anyhow!("TiKV put failed: {}", e))
            }
        })
        .await?;

        tracing::debug!(job_id = %job.job_id, "Job upserted successfully");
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
        let key = self.job_key(job_id);
        let status = status.clone();
        let node_id = node_id.clone();
        let slice_id = slice_id.clone();
        let dispatch_mode = dispatch_mode.clone();

        // P0-2: use the retry wrapper for read-modify-write flows.
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let key = key.clone();
            let status = status.clone();
            let node_id = node_id.clone();
            let slice_id = slice_id.clone();
            let dispatch_mode = dispatch_mode.clone();
            async move {
                if let Some(data) = client
                    .get(key.clone())
                    .await
                    .map_err(|e| anyhow::anyhow!("TiKV get failed: {}", e))?
                {
                    let mut job: PersistedJob = serde_json::from_slice(&data)?;
                    job.status = status;
                    if let Some(nid) = node_id {
                        job.node_id = Some(nid);
                    }
                    if let Some(sid) = slice_id {
                        job.slice_id = Some(sid);
                    }
                    if let Some(secs) = actual_secs {
                        job.actual_secs = Some(secs);
                    }
                    if let Some(mode) = dispatch_mode {
                        job.dispatch_mode = Some(mode);
                    }
                    client
                        .put(key, serde_json::to_vec(&job)?)
                        .await
                        .map_err(|e| anyhow::anyhow!("TiKV put failed: {}", e))?;
                }
                Ok(())
            }
        })
        .await?;

        tracing::debug!(job_id = %job_id, status = ?status, "Job status updated");
        Ok(())
    }

    async fn get_job_status(&self, job_id: &str) -> anyhow::Result<Option<PersistedJob>> {
        let key = self.job_key(job_id);

        // P0-2: use the retry wrapper for reads.
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let key = key.clone();
            async move {
                if let Some(data) = client
                    .get(key)
                    .await
                    .map_err(|e| anyhow::anyhow!("TiKV get failed: {}", e))?
                {
                    Ok(Some(serde_json::from_slice(&data)?))
                } else {
                    Ok(None)
                }
            }
        })
        .await
    }

    async fn best_node_for(
        &self,
        size: &GpuSize,
        allow_degraded: bool,
    ) -> anyhow::Result<SlotLease> {
        let prefix = format!("{}:nodes:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 100).await?;
        let mut nodes = Vec::new();
        for kv in kvs {
            if let Ok(heartbeat) = serde_json::from_slice::<NodeHeartbeat>(kv.value()) {
                nodes.push(NodeState::from(heartbeat));
            }
        }
        let best = InMemoryStateStore::select_best_node(nodes.iter(), size, allow_degraded)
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
        let prefix = format!("{}:nodes:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 100).await?;
        if kvs.is_empty() {
            return Ok(0.3);
        }
        let mut total = 0.0;
        let mut count = 0;
        for kv in kvs {
            if let Ok(heartbeat) = serde_json::from_slice::<NodeHeartbeat>(kv.value()) {
                total += heartbeat.utilization;
                count += 1;
            }
        }
        Ok(if count == 0 {
            0.3
        } else {
            total / count as f64
        })
    }

    async fn capacity_summary(&self) -> anyhow::Result<CapacitySummary> {
        let prefix = format!("{}:nodes:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 100).await?;
        let mut active_nodes = 0;
        let mut free_large = 0;
        let mut free_xlarge = 0;
        for kv in kvs {
            if let Ok(heartbeat) = serde_json::from_slice::<NodeHeartbeat>(kv.value()) {
                active_nodes += 1;
                free_large += heartbeat.large_free as usize;
                free_xlarge += heartbeat.xlarge_free as usize;
            }
        }
        Ok(CapacitySummary {
            active_nodes,
            free_large_capacity: free_large,
            free_xlarge_capacity: free_xlarge,
            total_free_capacity: free_large + free_xlarge,
        })
    }

    async fn dispatch_mode_summary(&self) -> anyhow::Result<DispatchModeSummary> {
        let prefix = format!("{}:jobs:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 1000).await?;
        let mut summary = DispatchModeSummary::default();
        for kv in kvs {
            if let Ok(job) = serde_json::from_slice::<PersistedJob>(kv.value()) {
                match job.dispatch_mode.as_deref() {
                    Some("normal") => summary.normal_dispatches += 1,
                    Some("degraded_fallback") => summary.degraded_dispatches += 1,
                    Some("fallback") => summary.fallback_dispatches += 1,
                    _ => {}
                }
            }
        }
        Ok(summary)
    }

    async fn node_summaries(&self) -> anyhow::Result<Vec<NodeSummary>> {
        let prefix = format!("{}:nodes:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 100).await?;
        let mut summaries = Vec::new();
        for kv in kvs {
            if let Ok(heartbeat) = serde_json::from_slice::<NodeHeartbeat>(kv.value()) {
                let state = NodeState::from(heartbeat.clone());
                summaries.push(NodeSummary {
                    node_id: heartbeat.node_id.clone(),
                    utilization: heartbeat.utilization,
                    large_free: heartbeat.large_free,
                    xlarge_free: heartbeat.xlarge_free,
                    execution_endpoint: heartbeat.execution_endpoint.clone(),
                    last_heartbeat_secs: state.last_heartbeat_secs,
                    health: InMemoryStateStore::health_for(
                        state.last_heartbeat_secs,
                        heartbeat.worker_pool_health,
                        heartbeat.is_healthy,
                    ),
                    worker_pool_health: heartbeat.worker_pool_health,
                    running_jobs: heartbeat.running_jobs,
                    avg_utilization: heartbeat.avg_utilization,
                    min_utilization: heartbeat.min_utilization,
                    avg_gpu_temp: heartbeat.avg_gpu_temp,
                    avg_gpu_power: heartbeat.avg_gpu_power,
                    is_healthy: heartbeat.is_healthy,
                });
            }
        }
        summaries.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        Ok(summaries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gittins_engine::JobMetaInput;

    #[tokio::test]
    async fn in_memory_job_status_lifecycle_roundtrip() {
        let store = InMemoryStateStore::default();
        let clock = gittins_engine::MockClock::default();
        let job = JobMeta::new(
            JobMetaInput {
                user_id: "user".into(),
                space_id: "space".into(),
                tier: gittins_engine::UserTier::Pro,
                size: gittins_engine::GpuSize::Large,
                hint: 10.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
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
        let store = TiKVStateStore::connect(vec![endpoint.clone()], prefix)
            .await
            .unwrap();
        let clock = gittins_engine::MockClock::default();
        let job = JobMeta::new(
            JobMetaInput {
                user_id: "user-etcd".into(),
                space_id: "space-etcd".into(),
                tier: gittins_engine::UserTier::Pro,
                size: gittins_engine::GpuSize::Large,
                hint: 10.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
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
            JobMetaInput {
                user_id: "user-a".into(),
                space_id: "space-a".into(),
                tier: gittins_engine::UserTier::Pro,
                size: gittins_engine::GpuSize::Large,
                hint: 10.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
            &clock,
        ));
        normal.dispatch_mode = Some("normal".into());
        let mut degraded = PersistedJob::from(&JobMeta::new(
            JobMetaInput {
                user_id: "user-b".into(),
                space_id: "space-b".into(),
                tier: gittins_engine::UserTier::Pro,
                size: gittins_engine::GpuSize::Large,
                hint: 10.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
            &clock,
        ));
        degraded.dispatch_mode = Some("degraded_fallback".into());
        let mut fallback = PersistedJob::from(&JobMeta::new(
            JobMetaInput {
                user_id: "user-c".into(),
                space_id: "space-c".into(),
                tier: gittins_engine::UserTier::Pro,
                size: gittins_engine::GpuSize::Large,
                hint: 10.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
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
                avg_utilization: 0.1,
                min_utilization: 0.05,
                avg_gpu_temp: 60,
                avg_gpu_power: 200,
                is_healthy: true,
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
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 220,
                is_healthy: true,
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
                avg_utilization: 0.3,
                min_utilization: 0.2,
                avg_gpu_temp: 70,
                avg_gpu_power: 250,
                is_healthy: true,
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
                avg_utilization: 0.9,
                min_utilization: 0.8,
                avg_gpu_temp: 80,
                avg_gpu_power: 350,
                is_healthy: true,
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
                avg_utilization: 0.6,
                min_utilization: 0.5,
                avg_gpu_temp: 75,
                avg_gpu_power: 300,
                is_healthy: true,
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
                avg_utilization: 0.9,
                min_utilization: 0.8,
                avg_gpu_temp: 82,
                avg_gpu_power: 360,
                is_healthy: true,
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
                avg_utilization: 0.6,
                min_utilization: 0.5,
                avg_gpu_temp: 76,
                avg_gpu_power: 310,
                is_healthy: true,
            },
        );

        let lease = store.best_node_for(&GpuSize::Large, true).await.unwrap();
        assert_eq!(lease.node_id, "node-degraded-b");
    }

    #[tokio::test]
    async fn unhealthy_node_is_evicted_even_with_allow_degraded() {
        // is_healthy = false (NVML failed) → node must NEVER receive tasks
        let store = InMemoryStateStore::default();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        store.nodes.write().await.insert(
            "node-nvml-fail".into(),
            NodeState {
                node_id: "node-nvml-fail".into(),
                large_free: 32,
                xlarge_free: 4,
                utilization: 0.0,
                execution_endpoint: "http://127.0.0.1:60099".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 8,
                running_jobs: 0,
                avg_utilization: 0.0,
                min_utilization: 0.0,
                avg_gpu_temp: 0,
                avg_gpu_power: 0,
                is_healthy: false, // NVML circuit-breaker fired
            },
        );
        // Regardless of allow_degraded=true, this node must be skipped.
        let lease = store.best_node_for(&GpuSize::Large, true).await.unwrap();
        assert_eq!(
            lease.node_id, "fallback-node",
            "unhealthy node must never be selected, even with allow_degraded=true"
        );

        // health string must be 'unhealthy'
        let summaries = store.node_summaries().await.unwrap();
        let summary = summaries
            .iter()
            .find(|s| s.node_id == "node-nvml-fail")
            .unwrap();
        assert_eq!(summary.health, "unhealthy");
        assert!(!summary.is_healthy);
    }
}
