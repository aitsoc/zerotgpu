pub mod coordination;
pub mod discovery;
pub mod event_buffer;
pub mod http;
pub mod queue;
pub mod quota;
pub mod service;
pub mod state;
pub mod tikv_raft;
pub mod tikv_wrapper;

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Duration;

use crate::event_buffer::EventBuffer;
use dashmap::DashMap;
use gittins_engine::{
    Clock, EngineState, GpuSize, JobMeta, JobMetaInput, RealClock, ScoreInputs, UserTier,
    adapt_score, default_prior,
};
use hmac::{Hmac, KeyInit, Mac};
use proto_definitions::scheduler::node_execution_client::NodeExecutionClient;
use proto_definitions::scheduler::{ExecuteTaskRequest, NodeHeartbeat, ScheduleCommand, TaskEvent};
use queue::TotalOrdScore;
use quota::QuotaError;
use sha2::{Digest, Sha256};
use shared_utils::admission::{
    AdmissionDecision, PressureSnapshot, admission_decision_label, backpressure_level_label,
    backpressure_reason, decide_admission, evaluate_backpressure,
};
use shared_utils::{config::SchedulerConfig, metrics::Metrics};
use tokio::sync::{Mutex, RwLock, broadcast, watch};
use tracing::warn;
use uuid::Uuid;

fn wall_clock_now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock is before the Unix epoch")
        .as_secs_f64()
}

#[derive(Debug, Clone)]
pub struct SlotHandle {
    pub node_id: String,
    pub slice_id: String,
    pub timeout_secs: u64,
}

#[derive(Debug)]
struct SoftEntry {
    score: TotalOrdScore,
    job: JobMeta,
    vft: f64,
}

impl PartialEq for SoftEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
    }
}

impl Eq for SoftEntry {}

impl PartialOrd for SoftEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SoftEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.cmp(&other.score)
    }
}

#[derive(Debug)]
struct HardEntry {
    deadline: f64,
    job: JobMeta,
}

impl PartialEq for HardEntry {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline
    }
}

impl Eq for HardEntry {}

impl PartialOrd for HardEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HardEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other.deadline.total_cmp(&self.deadline)
    }
}

pub struct GlobalScheduler<C: Clock = RealClock> {
    clock: Arc<C>,
    config: SchedulerConfig,
    metrics: Metrics,
    engine: Arc<EngineState>,
    state: Arc<dyn state::SchedulerStateStore>,
    soft_q: Arc<Mutex<BinaryHeap<SoftEntry>>>,
    hard_q: Arc<Mutex<BinaryHeap<HardEntry>>>,
    jobs: Arc<DashMap<String, JobMeta>>,
    active_vfts: Arc<DashMap<String, f64>>,
    task_events: Arc<DashMap<String, Arc<Mutex<EventBuffer>>>>,
    task_event_bus: Arc<DashMap<String, broadcast::Sender<TaskEvent>>>,
    task_event_seq: Arc<AtomicU64>,
    pending: Arc<DashMap<String, tokio::sync::oneshot::Sender<ScheduleCommand>>>,
    notify_tx: watch::Sender<()>,
    notify_rx: watch::Receiver<()>,
    discovery: Option<Arc<discovery::ChitchatDiscovery>>,
    elector: Option<Arc<coordination::DEngineElector>>,
    xlarge_wait_times: Arc<RwLock<std::collections::VecDeque<f64>>>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct QueueStats {
    pub total: usize,
    pub free: usize,
    pub pro: usize,
    pub enterprise: usize,
    pub large: usize,
    pub xlarge: usize,
}

#[derive(Debug, Clone)]
pub struct SubmitJobRequest {
    pub user_id: String,
    pub space_id: String,
    pub tier: UserTier,
    pub size: GpuSize,
    pub hint_secs: f64,
    pub image_ref: String,
    pub env_vars: std::collections::HashMap<String, String>,
    pub secrets: std::collections::HashMap<String, String>,
}

pub struct DeviceGrantRequest {
    pub space_id: String,
    pub space_revision: u64,
    pub quota_scope_id: String,
    pub principal_id: String,
    pub tier: String,
    pub cgroup_path: String,
    pub size: GpuSize,
    pub requested_secs: u32,
    pub allow_ttl_secs: u64,
    pub queue_ticket_id: String,
}

pub struct ScheduledDeviceGrant {
    pub allow_token: String,
    pub grant: state::PersistedGpuGrant,
    pub idle: bool,
}

fn derive_device_grant_token_for_ticket(
    ticket_id: &str,
    scope_id: &str,
    secret: &str,
) -> anyhow::Result<String> {
    if secret.len() < 32 {
        anyhow::bail!("Device API signing secret must contain at least 32 bytes");
    }
    let mut entropy = String::new();
    for index in [0, 1] {
        let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes())
            .map_err(|error| anyhow::anyhow!("invalid Device API signing secret: {error}"))?;
        mac.update(format!("zerotgpu-device-grant:{ticket_id}:{index}").as_bytes());
        entropy.push_str(
            &mac.finalize()
                .into_bytes()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
        );
    }
    let scope_tag = scope_id
        .as_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    Ok(format!("zt_lease_{entropy}.{scope_tag}"))
}

impl<C: Clock> GlobalScheduler<C> {
    pub(crate) fn device_grant_token_for_ticket(
        &self,
        ticket_id: &str,
        scope_id: &str,
    ) -> anyhow::Result<String> {
        derive_device_grant_token_for_ticket(
            ticket_id,
            scope_id,
            &self.config.device_api_signing_secret,
        )
    }

    pub async fn new(clock: C, config: SchedulerConfig) -> anyhow::Result<Self> {
        let state_store: Arc<dyn state::SchedulerStateStore> = match config.state_backend {
            shared_utils::config::StateBackend::InMemory => {
                Arc::new(state::InMemoryStateStore::default())
            }
            shared_utils::config::StateBackend::TiKV => {
                let store = state::TiKVStateStore::connect(
                    config.tikv_pd_endpoints.clone(),
                    "zerotgpu".to_string(), // Use a fixed prefix or config
                )
                .await?;
                Arc::new(store)
            }
        };
        Ok(Self::with_state_store(clock, config, state_store))
    }

    pub fn with_state_store(
        clock: C,
        config: SchedulerConfig,
        state_store: Arc<dyn state::SchedulerStateStore>,
    ) -> Self {
        let (notify_tx, notify_rx) = watch::channel(());
        Self {
            clock: Arc::new(clock),
            config,
            metrics: Metrics::new("zerogpu_scheduler"),
            engine: Arc::new(EngineState::new()),
            state: state_store,
            soft_q: Arc::new(Mutex::new(BinaryHeap::new())),
            hard_q: Arc::new(Mutex::new(BinaryHeap::new())),
            jobs: Arc::new(DashMap::new()),
            active_vfts: Arc::new(DashMap::new()),
            task_events: Arc::new(DashMap::new()),
            task_event_bus: Arc::new(DashMap::new()),
            task_event_seq: Arc::new(AtomicU64::new(1)),
            pending: Arc::new(DashMap::new()),
            notify_tx,
            notify_rx,
            discovery: None,
            elector: None,
            xlarge_wait_times: Arc::new(RwLock::new(std::collections::VecDeque::with_capacity(
                100,
            ))),
        }
    }

    pub fn set_discovery(&mut self, discovery: Arc<discovery::ChitchatDiscovery>) {
        self.discovery = Some(discovery);
    }

    pub fn set_elector(&mut self, elector: Arc<coordination::DEngineElector>) {
        self.elector = Some(elector);
    }

    pub fn now(&self) -> f64 {
        self.clock.now_secs()
    }

    pub async fn submit(
        &self,
        request: SubmitJobRequest,
    ) -> Result<tokio::sync::oneshot::Receiver<ScheduleCommand>, QuotaError> {
        let now = self.now();
        let quota_now = wall_clock_now_secs();
        if !request.hint_secs.is_finite() || request.hint_secs <= 0.0 {
            return Err(QuotaError::InvalidDuration);
        }
        let job = JobMeta::new(
            JobMetaInput {
                user_id: request.user_id.clone(),
                space_id: request.space_id,
                tier: request.tier.clone(),
                size: request.size,
                hint: request.hint_secs,
                image_ref: request.image_ref,
                env_vars: request.env_vars,
                secrets: request.secrets,
            },
            &*self.clock,
        );
        let requested_secs = request.hint_secs.ceil().min(u32::MAX as f64) as u32;
        let reservation_secs = requested_secs
            .checked_mul(job.size.quota_multiplier() as u32)
            .ok_or(QuotaError::InvalidDuration)?;
        let tier = match &request.tier {
            UserTier::Free => "free",
            UserTier::Pro => "pro",
            UserTier::Enterprise => "enterprise",
        };
        let quota = self
            .state
            .reserve_quota(&job.user_id, &job.job_id, tier, reservation_secs, quota_now)
            .await
            .map_err(|error| QuotaError::Storage(error.to_string()))?
            .ok_or(QuotaError::Daily)?
            .remaining_ratio();
        if let Err(error) = self.state.upsert_job(&job).await {
            if let Err(refund_error) = self
                .state
                .settle_quota(&job.user_id, &job.job_id, 0, quota_now)
                .await
            {
                tracing::error!(
                    job_id = %job.job_id,
                    error = %refund_error,
                    "failed to release quota reservation after job persistence failure"
                );
            }
            return Err(QuotaError::Storage(error.to_string()));
        }
        let vft = {
            let mut registry = self.engine.vft.lock().await;
            registry.assign(&job.user_id, job.duration_hint, job.tier.base_weight())
        };
        self.jobs.insert(job.job_id.clone(), job.clone());
        self.ensure_task_event_channel(&job.job_id);
        self.report_task_event(&job.job_id, "queued", "job accepted into scheduler")
            .await;
        self.active_vfts.insert(job.job_id.clone(), vft);
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.pending.insert(job.job_id.clone(), tx);
        if job.slo_deadline - now < self.config.hard_deadline_secs as f64 {
            self.hard_q.lock().await.push(HardEntry {
                deadline: job.slo_deadline,
                job,
            });
        } else {
            let score = self.build_score(&job, vft, quota).await;
            self.soft_q.lock().await.push(SoftEntry {
                score: TotalOrdScore::new(score),
                job,
                vft,
            });
        }
        self.metrics
            .queue_depth
            .set(self.queue_depth().await as i64);
        let _ = self.notify_tx.send(());
        Ok(rx)
    }

    pub async fn run_loop(scheduler: Arc<Self>) {
        let mut rx = scheduler.notify_rx.clone();
        loop {
            let _ = tokio::time::timeout(
                Duration::from_millis(scheduler.config.scheduler_loop_ms),
                rx.changed(),
            )
            .await;
            scheduler.dispatch_hard().await;
            scheduler.refresh_soft_scores().await;
        }
    }

    pub async fn run_loop_with_leadership(
        scheduler: Arc<Self>,
        mut leadership_rx: watch::Receiver<bool>,
    ) {
        let mut rx = scheduler.notify_rx.clone();

        // Start discovery sync loop if discovery is enabled
        if let Some(discovery) = &scheduler.discovery {
            let scheduler_clone = scheduler.clone();
            let discovery_clone = discovery.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_secs(5));
                loop {
                    ticker.tick().await;
                    let nodes = discovery_clone.nodes().await;
                    for hb in nodes {
                        scheduler_clone.register_node(hb).await;
                    }
                }
            });
        }

        loop {
            if !*leadership_rx.borrow() {
                let _ = leadership_rx.changed().await;
                continue;
            }
            tokio::select! {
                _ = leadership_rx.changed() => continue,
                _ = tokio::time::timeout(
                    Duration::from_millis(scheduler.config.scheduler_loop_ms),
                    rx.changed(),
                ) => {
                    scheduler.dispatch_hard().await;
                    scheduler.refresh_soft_scores().await;
                }
            }
        }
    }

    pub async fn register_node(&self, heartbeat: NodeHeartbeat) {
        let _ = self.state.upsert_node(heartbeat).await;
    }

    pub async fn complete(&self, job: &JobMeta, actual_secs: f64) {
        let now = self.now();
        let quota_now = wall_clock_now_secs();
        self.engine.complete_job(job, actual_secs, now).await;
        if actual_secs.is_finite() && actual_secs >= 0.0 {
            let charged_secs = (actual_secs.ceil().min(u32::MAX as f64) as u32)
                .saturating_mul(job.size.quota_multiplier() as u32);
            if let Err(error) = self
                .state
                .settle_quota(&job.user_id, &job.job_id, charged_secs, quota_now)
                .await
            {
                warn!(job_id = %job.job_id, error = %error, "failed to settle persistent quota");
            }
        } else {
            warn!(job_id = %job.job_id, actual_secs, "ignoring invalid GPU usage duration");
        }
        let done_vft = self
            .active_vfts
            .remove(&job.job_id)
            .map(|(_, v)| v)
            .unwrap_or(0.0);
        self.jobs.remove(&job.job_id);
        self.report_task_event(&job.job_id, "completed", "job completion recorded")
            .await;
        let _ = self
            .state
            .update_job_status(
                &job.job_id,
                state::JobLifecycle::Completed,
                None,
                None,
                Some(actual_secs),
                None,
            )
            .await;
        if let Err(error) = self.state.release_job_lease(&job.job_id).await {
            warn!(job_id = %job.job_id, error = %error, "failed to release completed job MIG lease");
        }
        let active_vfts: Vec<f64> = self
            .active_vfts
            .iter()
            .map(|entry| *entry.value())
            .collect();
        self.engine
            .vft
            .lock()
            .await
            .advance_on_complete(done_vft, &active_vfts);
    }

    pub fn get_job(&self, job_id: &str) -> Option<JobMeta> {
        self.jobs.get(job_id).map(|entry| entry.clone())
    }

    fn ensure_task_event_channel(&self, job_id: &str) {
        self.task_events
            .entry(job_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(EventBuffer::default())));
        self.task_event_bus
            .entry(job_id.to_string())
            .or_insert_with(|| {
                let (tx, _) = broadcast::channel(128);
                tx
            });
    }

    pub async fn report_task_event(&self, job_id: &str, kind: &str, message: &str) {
        self.ensure_task_event_channel(job_id);
        let event = TaskEvent {
            job_id: job_id.into(),
            seq: self.task_event_seq.fetch_add(1, AtomicOrdering::Relaxed),
            kind: kind.into(),
            message: message.into(),
            emitted_at_secs: self.now(),
        };
        if let Some(events) = self.task_events.get(job_id) {
            let mut guard = events.value().lock().await;
            guard.cleanup_expired(event.emitted_at_secs);
            guard.push(event.clone(), event.emitted_at_secs);
        }
        if let Some(sender) = self.task_event_bus.get(job_id) {
            let _ = sender.send(event);
        }
    }

    pub async fn task_event_history(&self, job_id: &str) -> Vec<TaskEvent> {
        if let Some(events) = self.task_events.get(job_id) {
            let now = self.now();
            let mut guard = events.value().lock().await;
            guard.cleanup_expired(now);
            guard.get_all()
        } else {
            Vec::new()
        }
    }

    pub fn subscribe_task_events(&self, job_id: &str) -> broadcast::Receiver<TaskEvent> {
        self.ensure_task_event_channel(job_id);
        self.task_event_bus
            .get(job_id)
            .expect("task event bus exists")
            .subscribe()
    }

    pub async fn get_job_status(&self, job_id: &str) -> Option<state::PersistedJob> {
        self.state.get_job_status(job_id).await.ok().flatten()
    }

    pub async fn cluster_load(&self) -> f64 {
        self.state.cluster_load().await.unwrap_or(0.3)
    }

    pub async fn queue_depth_snapshot(&self) -> usize {
        self.queue_depth().await
    }

    pub async fn capacity_summary(&self) -> state::CapacitySummary {
        self.state.capacity_summary().await.unwrap_or_default()
    }

    pub async fn dispatch_mode_summary(&self) -> state::DispatchModeSummary {
        self.state.dispatch_mode_summary().await.unwrap_or_default()
    }

    pub async fn admission_state(&self) -> (shared_utils::admission::BackpressureLevel, String) {
        let dispatches = self.dispatch_mode_summary().await;
        let snapshot = PressureSnapshot {
            queue_depth: self.queue_depth_snapshot().await,
            cluster_load: self.cluster_load().await,
            degraded_dispatches: dispatches.degraded_dispatches,
            fallback_dispatches: dispatches.fallback_dispatches,
        };
        let level = evaluate_backpressure(snapshot, self.config.admission.queue_depth_soft_limit);
        (
            level,
            backpressure_reason(snapshot, self.config.admission.queue_depth_soft_limit).into(),
        )
    }

    pub async fn admission_decision(&self, tier: &UserTier) -> AdmissionDecision {
        let (level, _) = self.admission_state().await;
        let tier_str = match tier {
            UserTier::Enterprise => "enterprise",
            UserTier::Pro => "pro",
            UserTier::Free => "free",
        };
        decide_admission(level, tier_str)
    }

    pub async fn admission_level_label(&self) -> String {
        let (level, _) = self.admission_state().await;
        backpressure_level_label(level).into()
    }

    pub async fn tier_admission_labels(&self) -> (String, String, String) {
        let (level, _) = self.admission_state().await;
        (
            admission_decision_label(decide_admission(level, "free")).into(),
            admission_decision_label(decide_admission(level, "pro")).into(),
            admission_decision_label(decide_admission(level, "enterprise")).into(),
        )
    }

    pub async fn node_summaries(&self) -> Vec<state::NodeSummary> {
        self.state.node_summaries().await.unwrap_or_default()
    }

    pub async fn get_space_placement(
        &self,
        space_id: &str,
    ) -> anyhow::Result<Option<state::PersistedSpacePlacement>> {
        self.state.get_space_placement(space_id).await
    }

    pub async fn claim_space_placement(
        &self,
        space_id: &str,
        revision: u64,
        preferred_node_id: Option<&str>,
    ) -> anyhow::Result<Option<state::PersistedSpacePlacement>> {
        if space_id.trim().is_empty() || revision == 0 {
            anyhow::bail!("invalid Space placement request");
        }
        if let Some(existing) = self.state.get_space_placement(space_id).await? {
            if existing.state != state::SpacePlacementState::Stopped {
                return Ok((existing.revision == revision).then_some(existing));
            }
        }
        let mut nodes = self.state.node_summaries().await?;
        nodes.retain(|node| {
            node.is_healthy
                && node.worker_pool_health > 0
                && !node.execution_endpoint.trim().is_empty()
        });
        nodes.sort_by(|left, right| {
            left.running_jobs
                .cmp(&right.running_jobs)
                .then_with(|| left.utilization.total_cmp(&right.utilization))
                .then_with(|| left.node_id.cmp(&right.node_id))
        });
        let node = if let Some(preferred_node_id) = preferred_node_id.filter(|id| !id.is_empty()) {
            nodes
                .iter()
                .find(|node| node.node_id == preferred_node_id)
                .ok_or_else(|| {
                    anyhow::anyhow!("preferred Node Agent is not healthy or is unavailable")
                })?
        } else {
            nodes.first().ok_or_else(|| {
                anyhow::anyhow!("no healthy Node Agent is available for Space placement")
            })?
        };
        self.state
            .claim_space_placement(
                space_id,
                revision,
                &node.node_id,
                &node.execution_endpoint,
                self.now(),
            )
            .await
    }

    pub async fn transition_space_placement(
        &self,
        expected: &state::PersistedSpacePlacement,
        next_state: state::SpacePlacementState,
    ) -> anyhow::Result<Option<state::PersistedSpacePlacement>> {
        self.state
            .transition_space_placement(expected, next_state, self.now())
            .await
    }

    pub async fn reserve_gpu_grant(
        &self,
        scope_id: &str,
        tier: &str,
        grant: &state::PersistedGpuGrant,
    ) -> anyhow::Result<Option<state::PersistedGpuGrant>> {
        self.state
            .reserve_gpu_grant(scope_id, tier, grant, wall_clock_now_secs())
            .await
    }

    pub async fn schedule_device_grant(
        &self,
        request: DeviceGrantRequest,
    ) -> anyhow::Result<ScheduledDeviceGrant> {
        if request.space_id.trim().is_empty()
            || request.space_revision == 0
            || request.quota_scope_id.trim().is_empty()
            || request.principal_id.trim().is_empty()
            || request.requested_secs == 0
            || request.allow_ttl_secs == 0
        {
            anyhow::bail!("invalid Device API GPU grant request");
        }
        let placement = self
            .state
            .get_space_placement(&request.space_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Space placement is not registered"))?;
        if placement.revision != request.space_revision
            || placement.state != state::SpacePlacementState::Ready
            || placement.epoch == 0
        {
            anyhow::bail!("Space placement is not ready for GPU scheduling");
        }

        let multiplier = u32::try_from(request.size.quota_multiplier())?;
        let reserved_quota_secs = request
            .requested_secs
            .checked_mul(multiplier)
            .ok_or_else(|| anyhow::anyhow!("GPU grant quota reservation overflow"))?;
        let now_secs = wall_clock_now_secs();
        let expires_at_secs = now_secs + request.allow_ttl_secs as f64;
        if !expires_at_secs.is_finite() {
            anyhow::bail!("GPU grant expiration timestamp is invalid");
        }

        if !request.queue_ticket_id.is_empty() && Uuid::parse_str(&request.queue_ticket_id).is_err()
        {
            anyhow::bail!("invalid Device API queue ticket id");
        }
        let allow_token = if request.queue_ticket_id.is_empty() {
            let token_entropy = format!(
                "{}{}{}{}",
                Uuid::new_v4().simple(),
                Uuid::new_v4().simple(),
                Uuid::new_v4().simple(),
                Uuid::new_v4().simple()
            );
            let scope_tag = request
                .quota_scope_id
                .as_bytes()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            format!("zt_lease_{token_entropy}.{scope_tag}")
        } else {
            self.device_grant_token_for_ticket(&request.queue_ticket_id, &request.quota_scope_id)?
        };
        let token_hash = Sha256::digest(allow_token.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        if !request.queue_ticket_id.is_empty() {
            if let Some(existing) = self
                .state
                .get_gpu_grant(&request.quota_scope_id, &token_hash)
                .await?
            {
                if existing.grant_id != request.queue_ticket_id
                    || existing.space_id != request.space_id
                    || existing.space_revision != request.space_revision
                    || existing.principal_id != request.principal_id
                    || existing.quota_scope_id != request.quota_scope_id
                    || existing.cgroup_path != request.cgroup_path
                    || existing.requested_secs != request.requested_secs
                    || existing.gpu_size
                        != match request.size {
                            GpuSize::Large => "large",
                            GpuSize::XLarge => "xlarge",
                        }
                {
                    anyhow::bail!("Device API queue ticket id was reused with a different grant");
                }
                if matches!(
                    existing.state,
                    state::GpuGrantLifecycle::Queued | state::GpuGrantLifecycle::Admitted
                ) {
                    let mut admitted = existing.clone();
                    admitted.state = state::GpuGrantLifecycle::Admitted;
                    if self
                        .state
                        .update_gpu_grant(&admitted, &[state::GpuGrantLifecycle::Queued])
                        .await?
                    {
                        return Ok(ScheduledDeviceGrant {
                            allow_token,
                            grant: admitted,
                            idle: false,
                        });
                    }
                    if let Some(updated) = self
                        .state
                        .get_gpu_grant(&request.quota_scope_id, &token_hash)
                        .await?
                        && updated.state == state::GpuGrantLifecycle::Admitted
                    {
                        return Ok(ScheduledDeviceGrant {
                            allow_token,
                            grant: updated,
                            idle: false,
                        });
                    }
                }
                anyhow::bail!("Device API queue ticket already has a terminal GPU grant");
            }
        }
        let mut grant = state::PersistedGpuGrant {
            token_hash,
            grant_id: if request.queue_ticket_id.is_empty() {
                Uuid::new_v4().to_string()
            } else {
                request.queue_ticket_id.clone()
            },
            space_id: request.space_id,
            space_revision: request.space_revision,
            space_epoch: placement.epoch,
            principal_id: request.principal_id,
            quota_scope_id: request.quota_scope_id.clone(),
            cgroup_path: request.cgroup_path,
            node_id: None,
            slice_id: None,
            device_uuid: None,
            nvidia_index: None,
            gpu_size: match request.size {
                GpuSize::Large => "large",
                GpuSize::XLarge => "xlarge",
            }
            .into(),
            state: state::GpuGrantLifecycle::Queued,
            allow_required: true,
            requested_secs: request.requested_secs,
            reserved_quota_secs,
            pid: None,
            granted_at_secs: None,
            allowed_at_secs: None,
            billing_started_at_secs: None,
            released_at_secs: None,
            fail: false,
            expires_at_secs,
        };
        let candidates = self
            .state
            .device_candidates_for(&request.size, false, Some(&placement.node_id))
            .await
            .map_err(|error| {
                anyhow::anyhow!(
                    "failed to find GPU candidates on the Space's assigned node: {error}"
                )
            })?;
        let mut selected_slot = None;
        for slot in candidates {
            let Some(nvidia_index) = slot
                .slice_id
                .strip_prefix("slot/")
                .and_then(|index| index.parse::<u32>().ok())
            else {
                anyhow::bail!("Node inventory returned an invalid GPU slot identifier");
            };
            grant.node_id = Some(slot.node_id.clone());
            grant.slice_id = Some(slot.slice_id.clone());
            grant.device_uuid = Some(slot.device_uuid.clone());
            grant.nvidia_index = Some(nvidia_index);
            grant.granted_at_secs = Some(now_secs);
            match self
                .state
                .reserve_gpu_grant_with_lease(
                    &request.quota_scope_id,
                    &request.tier,
                    &grant,
                    &slot,
                    now_secs,
                )
                .await?
            {
                state::GpuGrantReservation::Reserved => {
                    selected_slot = Some(slot);
                    break;
                }
                state::GpuGrantReservation::QuotaExceeded => {
                    anyhow::bail!("GPU quota exceeded");
                }
                state::GpuGrantReservation::DeviceBusy => continue,
            }
        }
        let Some(slot) = selected_slot else {
            anyhow::bail!("no GPU is available on the Space's assigned node");
        };
        grant.state = state::GpuGrantLifecycle::Admitted;
        match self
            .state
            .update_gpu_grant(&grant, &[state::GpuGrantLifecycle::Queued])
            .await
        {
            Ok(true) => Ok(ScheduledDeviceGrant {
                allow_token,
                grant,
                idle: false,
            }),
            Ok(false) => {
                if let Some(current) = self
                    .state
                    .get_gpu_grant(&grant.quota_scope_id, &grant.token_hash)
                    .await?
                    && current.state == state::GpuGrantLifecycle::Admitted
                {
                    return Ok(ScheduledDeviceGrant {
                        allow_token,
                        grant: current,
                        idle: false,
                    });
                }
                if let Err(settlement_error) = self
                    .state
                    .settle_gpu_grant_with_lease(
                        &grant.quota_scope_id,
                        &grant.token_hash,
                        &grant.grant_id,
                        Some(&slot.device_uuid),
                        &[state::GpuGrantLifecycle::Queued],
                        0,
                        true,
                        wall_clock_now_secs(),
                    )
                    .await
                {
                    tracing::error!(
                        grant_id = %grant.grant_id,
                        error = %settlement_error,
                        "failed to refund quota after grant state conflict"
                    );
                }
                anyhow::bail!("GPU grant changed concurrently before admission")
            }
            Err(error) => {
                if let Some(current) = self
                    .state
                    .get_gpu_grant(&grant.quota_scope_id, &grant.token_hash)
                    .await?
                    && current.state == state::GpuGrantLifecycle::Admitted
                {
                    return Ok(ScheduledDeviceGrant {
                        allow_token,
                        grant: current,
                        idle: false,
                    });
                }
                if let Err(settlement_error) = self
                    .state
                    .settle_gpu_grant_with_lease(
                        &grant.quota_scope_id,
                        &grant.token_hash,
                        &grant.grant_id,
                        Some(&slot.device_uuid),
                        &[state::GpuGrantLifecycle::Queued],
                        0,
                        true,
                        wall_clock_now_secs(),
                    )
                    .await
                {
                    tracing::error!(
                        grant_id = %grant.grant_id,
                        error = %settlement_error,
                        "failed to refund quota after grant persistence failure"
                    );
                }
                Err(error.context("failed to persist admitted GPU grant"))
            }
        }
    }

    pub async fn get_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
    ) -> anyhow::Result<Option<state::PersistedGpuGrant>> {
        self.state.get_gpu_grant(scope_id, token_hash).await
    }

    pub async fn enqueue_device_schedule_ticket(
        &self,
        ticket_id: &str,
        request: DeviceGrantRequest,
        ttl_secs: u64,
    ) -> anyhow::Result<state::PersistedDeviceScheduleTicket> {
        let now_secs = wall_clock_now_secs();
        let expires_at_secs = now_secs + ttl_secs as f64;
        let persisted_request = state::PersistedDeviceScheduleRequest {
            space_id: request.space_id,
            space_revision: request.space_revision,
            quota_scope_id: request.quota_scope_id,
            principal_id: request.principal_id,
            tier: request.tier,
            cgroup_path: request.cgroup_path,
            gpu_size: match request.size {
                GpuSize::Large => "large",
                GpuSize::XLarge => "xlarge",
            }
            .to_string(),
            requested_secs: request.requested_secs,
            allow_ttl_secs: request.allow_ttl_secs,
        };
        self.state
            .enqueue_device_schedule_ticket(ticket_id, persisted_request, now_secs, expires_at_secs)
            .await
    }

    pub async fn get_device_schedule_ticket(
        &self,
        ticket_id: &str,
    ) -> anyhow::Result<Option<state::PersistedDeviceScheduleTicket>> {
        self.state.get_device_schedule_ticket(ticket_id).await
    }

    pub async fn device_schedule_queue_position(
        &self,
        ticket: &state::PersistedDeviceScheduleTicket,
    ) -> anyhow::Result<u64> {
        let pending = self
            .state
            .list_pending_device_schedule_tickets(wall_clock_now_secs(), 100_000)
            .await?;
        Ok(pending
            .iter()
            .position(|candidate| candidate.ticket_id == ticket.ticket_id)
            .map(|index| index as u64 + 1)
            .unwrap_or_default())
    }

    pub async fn process_next_device_schedule_ticket(&self) -> anyhow::Result<()> {
        let now_secs = wall_clock_now_secs();
        let Some(ticket) = self
            .state
            .claim_next_device_schedule_ticket(now_secs, now_secs + 30.0)
            .await?
        else {
            return Ok(());
        };
        let size = match ticket.request.gpu_size.as_str() {
            "large" => GpuSize::Large,
            "xlarge" => GpuSize::XLarge,
            _ => {
                self.state
                    .fail_device_schedule_ticket(
                        &ticket.ticket_id,
                        "invalid GPU size in persisted queue ticket".into(),
                    )
                    .await?;
                return Ok(());
            }
        };
        let request = DeviceGrantRequest {
            space_id: ticket.request.space_id.clone(),
            space_revision: ticket.request.space_revision,
            quota_scope_id: ticket.request.quota_scope_id.clone(),
            principal_id: ticket.request.principal_id.clone(),
            tier: ticket.request.tier.clone(),
            cgroup_path: ticket.request.cgroup_path.clone(),
            size,
            requested_secs: ticket.request.requested_secs,
            allow_ttl_secs: ticket.request.allow_ttl_secs,
            queue_ticket_id: ticket.ticket_id.clone(),
        };
        match self.schedule_device_grant(request).await {
            Ok(scheduled) => {
                if !self
                    .state
                    .complete_device_schedule_ticket(&ticket.ticket_id, scheduled.grant)
                    .await?
                {
                    anyhow::bail!("Device API queue ticket changed before grant completion");
                }
            }
            Err(error) if error.to_string().contains("no GPU is available") => {
                self.state
                    .requeue_device_schedule_ticket(&ticket.ticket_id)
                    .await?;
            }
            Err(error) if error.to_string() == "GPU quota exceeded" => {
                self.state
                    .fail_device_schedule_ticket(&ticket.ticket_id, error.to_string())
                    .await?;
            }
            Err(error) => {
                self.state
                    .fail_device_schedule_ticket(&ticket.ticket_id, error.to_string())
                    .await?;
            }
        }
        Ok(())
    }

    pub async fn list_device_grants(
        &self,
        space_id: &str,
        node_id: &str,
    ) -> anyhow::Result<Vec<state::PersistedGpuGrant>> {
        if space_id.trim().is_empty() || node_id.trim().is_empty() {
            anyhow::bail!("Space and Node Agent identities are required");
        }
        Ok(self
            .state
            .list_gpu_grants()
            .await?
            .into_iter()
            .filter(|grant| grant.space_id == space_id && grant.node_id.as_deref() == Some(node_id))
            .collect())
    }

    pub async fn allow_device_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        space_id: &str,
        space_revision: u64,
        space_epoch: u64,
        node_id: &str,
        pid: u32,
    ) -> anyhow::Result<Option<(state::PersistedGpuGrant, bool)>> {
        if pid <= 1 || node_id.trim().is_empty() {
            anyhow::bail!("GPU grant requires a non-init PID and an authenticated Node Agent");
        }
        let Some(mut grant) = self.state.get_gpu_grant(scope_id, token_hash).await? else {
            return Ok(None);
        };
        if grant.grant_id != grant_id
            || grant.space_id != space_id
            || grant.space_revision != space_revision
            || grant.space_epoch != space_epoch
            || grant.node_id.as_deref() != Some(node_id)
        {
            anyhow::bail!("GPU grant identity does not match the Space runtime");
        }
        if grant.state == state::GpuGrantLifecycle::Running {
            if grant.pid == Some(pid) {
                return Ok(Some((grant, true)));
            }
            anyhow::bail!("GPU grant is already bound to another PID");
        }
        if grant.state != state::GpuGrantLifecycle::Admitted || !grant.allow_required {
            anyhow::bail!("GPU grant is not awaiting process authorization");
        }
        let now_secs = wall_clock_now_secs();
        if grant.expires_at_secs <= now_secs {
            anyhow::bail!("GPU grant allow window has expired");
        }
        let placement = self
            .state
            .get_space_placement(space_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Space placement is not registered"))?;
        if placement.revision != space_revision
            || placement.epoch != space_epoch
            || placement.node_id != node_id
            || placement.state != state::SpacePlacementState::Ready
        {
            anyhow::bail!("Space placement is stale or not ready");
        }
        grant.state = state::GpuGrantLifecycle::Running;
        grant.allow_required = false;
        grant.pid = Some(pid);
        grant.allowed_at_secs = Some(now_secs);
        grant.billing_started_at_secs = Some(now_secs);
        if self
            .state
            .update_gpu_grant(&grant, &[state::GpuGrantLifecycle::Admitted])
            .await?
        {
            return Ok(Some((grant, false)));
        }
        if let Some(current) = self.state.get_gpu_grant(scope_id, token_hash).await?
            && current.grant_id == grant_id
            && current.state == state::GpuGrantLifecycle::Running
            && current.pid == Some(pid)
        {
            return Ok(Some((current, true)));
        }
        anyhow::bail!("GPU grant changed concurrently during process authorization")
    }

    pub async fn revoke_device_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        space_id: &str,
        space_revision: u64,
        space_epoch: u64,
        node_id: &str,
    ) -> anyhow::Result<Option<(state::PersistedGpuGrant, bool)>> {
        let Some(mut grant) = self.state.get_gpu_grant(scope_id, token_hash).await? else {
            return Ok(None);
        };
        if grant.grant_id != grant_id
            || grant.space_id != space_id
            || grant.space_revision != space_revision
            || grant.space_epoch != space_epoch
            || grant.node_id.as_deref() != Some(node_id)
        {
            anyhow::bail!("GPU grant identity does not match the Space runtime");
        }
        if grant.state == state::GpuGrantLifecycle::Revoked {
            return Ok(Some((grant, true)));
        }
        if grant.state != state::GpuGrantLifecycle::Running {
            anyhow::bail!("GPU grant is not running and cannot be revoked");
        }
        grant.state = state::GpuGrantLifecycle::Revoked;
        if self
            .state
            .update_gpu_grant(&grant, &[state::GpuGrantLifecycle::Running])
            .await?
        {
            return Ok(Some((grant, false)));
        }
        if let Some(current) = self.state.get_gpu_grant(scope_id, token_hash).await?
            && current.grant_id == grant_id
            && current.state == state::GpuGrantLifecycle::Revoked
        {
            return Ok(Some((current, true)));
        }
        anyhow::bail!("GPU grant changed concurrently during process revocation")
    }

    pub async fn release_device_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        space_id: &str,
        space_revision: u64,
        space_epoch: u64,
        fail: bool,
    ) -> anyhow::Result<Option<(state::PersistedGpuGrant, bool, bool)>> {
        let Some(grant) = self.state.get_gpu_grant(scope_id, token_hash).await? else {
            return Ok(None);
        };
        if grant.grant_id != grant_id
            || grant.space_id != space_id
            || grant.space_revision != space_revision
            || grant.space_epoch != space_epoch
        {
            anyhow::bail!("GPU grant identity does not match the Space runtime");
        }
        if grant.state == state::GpuGrantLifecycle::Running {
            anyhow::bail!("running GPU grant must be revoked by its Node Agent before release");
        }
        if !matches!(
            grant.state,
            state::GpuGrantLifecycle::Queued
                | state::GpuGrantLifecycle::Admitted
                | state::GpuGrantLifecycle::Revoked
                | state::GpuGrantLifecycle::Released
                | state::GpuGrantLifecycle::Failed
        ) {
            anyhow::bail!("GPU grant is not releasable in its current state");
        }

        let already_released = matches!(
            grant.state,
            state::GpuGrantLifecycle::Released | state::GpuGrantLifecycle::Failed
        );
        let was_used = grant.billing_started_at_secs.is_some();
        let now_secs = wall_clock_now_secs();
        let charged_secs = grant
            .billing_started_at_secs
            .map(|started_at| {
                (now_secs - started_at)
                    .ceil()
                    .clamp(0.0, grant.requested_secs as f64) as u32
            })
            .unwrap_or_default();
        let settled = self
            .state
            .settle_gpu_grant_with_lease(
                scope_id,
                token_hash,
                grant_id,
                grant.device_uuid.as_deref(),
                &[
                    state::GpuGrantLifecycle::Queued,
                    state::GpuGrantLifecycle::Admitted,
                    state::GpuGrantLifecycle::Revoked,
                ],
                charged_secs,
                fail,
                now_secs,
            )
            .await?
            .ok_or_else(|| anyhow::anyhow!("GPU grant changed while being released"))?;
        Ok(Some((settled, was_used, already_released)))
    }

    pub async fn update_gpu_grant(
        &self,
        grant: &state::PersistedGpuGrant,
        expected_states: &[state::GpuGrantLifecycle],
    ) -> anyhow::Result<bool> {
        self.state.update_gpu_grant(grant, expected_states).await
    }

    pub async fn settle_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        expected_states: &[state::GpuGrantLifecycle],
        charged_secs: u32,
        fail: bool,
    ) -> anyhow::Result<Option<state::PersistedGpuGrant>> {
        self.state
            .settle_gpu_grant(
                scope_id,
                token_hash,
                grant_id,
                expected_states,
                charged_secs,
                fail,
                wall_clock_now_secs(),
            )
            .await
    }

    pub async fn get_quota_window(
        &self,
        scope_id: &str,
    ) -> anyhow::Result<Option<state::PersistedQuotaWindow>> {
        self.state.get_quota_window(scope_id).await
    }

    /// Render the Prometheus registry (Gittins engine metrics).
    pub fn metrics_render(&self) -> String {
        self.metrics.render()
    }

    pub async fn queue_stats(&self) -> QueueStats {
        let mut stats = QueueStats::default();
        {
            let soft = self.soft_q.lock().await;
            for entry in soft.iter() {
                stats.total += 1;
                match entry.job.tier {
                    UserTier::Free => stats.free += 1,
                    UserTier::Pro => stats.pro += 1,
                    UserTier::Enterprise => stats.enterprise += 1,
                }
                match entry.job.size {
                    GpuSize::Large => stats.large += 1,
                    GpuSize::XLarge => stats.xlarge += 1,
                }
            }
        }
        {
            let hard = self.hard_q.lock().await;
            for entry in hard.iter() {
                stats.total += 1;
                match entry.job.tier {
                    UserTier::Free => stats.free += 1,
                    UserTier::Pro => stats.pro += 1,
                    UserTier::Enterprise => stats.enterprise += 1,
                }
                match entry.job.size {
                    GpuSize::Large => stats.large += 1,
                    GpuSize::XLarge => stats.xlarge += 1,
                }
            }
        }
        stats
    }

    pub async fn update_job_status(
        &self,
        job_id: &str,
        status: state::JobLifecycle,
        node_id: Option<String>,
        slice_id: Option<String>,
        actual_secs: Option<f64>,
        dispatch_mode: Option<String>,
    ) {
        let terminal = matches!(
            &status,
            state::JobLifecycle::Completed | state::JobLifecycle::Failed
        );
        if matches!(&status, state::JobLifecycle::Failed) {
            if let Some(job) = self.jobs.get(job_id) {
                if let Some(actual_secs) =
                    actual_secs.filter(|value| value.is_finite() && *value >= 0.0)
                {
                    let charged_secs = (actual_secs.ceil().min(u32::MAX as f64) as u32)
                        .saturating_mul(job.size.quota_multiplier() as u32);
                    if let Err(error) = self
                        .state
                        .settle_quota(
                            &job.user_id,
                            &job.job_id,
                            charged_secs,
                            wall_clock_now_secs(),
                        )
                        .await
                    {
                        warn!(job_id = %job_id, error = %error, "failed to settle quota for failed job");
                    }
                }
            }
        }
        let status_label = format!("{:?}", status).to_lowercase();
        let _ = self
            .state
            .update_job_status(
                job_id,
                status,
                node_id,
                slice_id,
                actual_secs,
                dispatch_mode,
            )
            .await;
        if terminal {
            if let Err(error) = self.state.release_job_lease(job_id).await {
                warn!(job_id = %job_id, error = %error, "failed to release terminal job MIG lease");
            }
        }
        self.report_task_event(job_id, &status_label, "task status updated")
            .await;
    }

    async fn dispatch_hard(&self) {
        let now = self.now();
        let mut hard_q = self.hard_q.lock().await;
        let mut expired_jobs = Vec::new();
        while matches!(hard_q.peek(), Some(entry) if entry.deadline < now) {
            if let Some(expired) = hard_q.pop() {
                expired_jobs.push(expired.job);
            }
        }
        let mut batch = Vec::new();
        while let Some(entry) = hard_q.pop() {
            batch.push(entry.job);
        }
        drop(hard_q);
        for job in expired_jobs {
            self.pending.remove(&job.job_id);
            self.active_vfts.remove(&job.job_id);
            if let Err(error) = self
                .state
                .settle_quota(&job.user_id, &job.job_id, 0, wall_clock_now_secs())
                .await
            {
                warn!(job_id = %job.job_id, error = %error, "failed to release quota for expired queued job");
            }
            if let Err(error) = self
                .state
                .update_job_status(
                    &job.job_id,
                    state::JobLifecycle::Failed,
                    None,
                    None,
                    None,
                    Some("slo_expired_without_capacity".into()),
                )
                .await
            {
                warn!(job_id = %job.job_id, error = %error, "failed to persist expired queued job");
            }
            self.report_task_event(
                &job.job_id,
                "failed",
                "job expired in the hard queue before a MIG device became available",
            )
            .await;
        }
        for job in batch {
            self.dispatch(job, true).await;
        }
    }

    async fn refresh_soft_scores(&self) {
        let now = self.now();
        let mut soft_q = self.soft_q.lock().await;
        if soft_q.is_empty() {
            return;
        }
        let entries: Vec<_> = soft_q.drain().collect();
        let mut updated = BinaryHeap::with_capacity(entries.len());
        let mut escalated = Vec::new();
        for entry in entries {
            if entry.job.slo_remaining(now) < 0.15 {
                escalated.push(entry);
                continue;
            }
            let quota = match self.state.get_quota_window(&entry.job.user_id).await {
                Ok(Some(window)) => window.remaining_ratio(),
                Ok(None) => 1.0,
                Err(error) => {
                    warn!(user_id = %entry.job.user_id, error = %error, "failed to read quota weight for queued job");
                    1.0
                }
            };
            let score = self.build_score(&entry.job, entry.vft, quota).await;
            updated.push(SoftEntry {
                score: TotalOrdScore::new(score),
                ..entry
            });
        }
        *soft_q = updated;
        drop(soft_q);
        if !escalated.is_empty() {
            let mut hard_q = self.hard_q.lock().await;
            for entry in escalated {
                hard_q.push(HardEntry {
                    deadline: entry.job.slo_deadline,
                    job: entry.job,
                });
            }
        }
        let mut soft_q = self.soft_q.lock().await;
        if let Some(best) = soft_q.pop() {
            drop(soft_q);
            self.dispatch(best.job, false).await;
        }
        self.metrics
            .queue_depth
            .set(self.queue_depth().await as i64);
    }

    async fn requeue_unallocated(&self, job: JobMeta, allow_degraded: bool) {
        if allow_degraded {
            self.hard_q.lock().await.push(HardEntry {
                deadline: job.slo_deadline,
                job,
            });
        } else {
            let vft = self
                .active_vfts
                .get(&job.job_id)
                .map(|entry| *entry)
                .unwrap_or(0.0);
            self.soft_q.lock().await.push(SoftEntry {
                score: TotalOrdScore::new(0.0),
                job,
                vft,
            });
        }
    }

    async fn dispatch(&self, job: JobMeta, allow_degraded: bool) {
        let started = std::time::Instant::now();
        // publish per-space engine metrics before dispatch
        self.publish_engine_metrics(&job.space_id).await;
        let node = match self
            .state
            .best_node_for(&job.job_id, &job.size, allow_degraded, None)
            .await
        {
            Ok(node) => node,
            Err(error) => {
                tracing::debug!(job_id = %job.job_id, error = %error, "job remains queued until a MIG device is available");
                self.requeue_unallocated(job, allow_degraded).await;
                return;
            }
        };
        let dispatch_mode = if allow_degraded {
            let summaries = self.node_summaries().await;
            if summaries
                .iter()
                .any(|summary| summary.node_id == node.node_id && summary.health == "degraded")
            {
                "degraded_fallback"
            } else {
                "normal"
            }
        } else {
            "normal"
        };
        let node_id = node.node_id.clone();
        let slice_id = node.slice_id.clone();
        let execution_endpoint = node.execution_endpoint.clone();
        let command = ScheduleCommand {
            job_id: job.job_id.clone(),
            node_id: node_id.clone(),
            slice_id: slice_id.clone(),
            timeout_secs: (job.duration_hint * 1.5).ceil() as u64,
            image_ref: job.image_ref.clone(),
            env_vars: job.env_vars.clone(),
            secrets: job.secrets.clone(),
        };
        if let Err(error) = self
            .state
            .assign_device_lease(
                &job.job_id,
                node_id.clone(),
                slice_id.clone(),
                node.device_uuid.clone(),
                dispatch_mode.to_string(),
            )
            .await
        {
            warn!(job_id = %job.job_id, error = %error, "failed to persist MIG lease before dispatch");
            if let Err(release_error) = self
                .state
                .release_device_lease(&job.job_id, &node.device_uuid)
                .await
            {
                warn!(job_id = %job.job_id, error = %release_error, "failed to release unpersisted MIG lease");
            }
            self.report_task_event(
                &job.job_id,
                "dispatch_error",
                "could not persist the hardware lease; dispatch was stopped",
            )
            .await;
            self.requeue_unallocated(job, allow_degraded).await;
            return;
        }
        self.report_task_event(
            &job.job_id,
            "dispatching",
            &format!("reserving {} on {}", slice_id, node_id),
        )
        .await;
        let dispatch_result = match self
            .config
            .grpc_tls
            .connect_with_server_name(
                &execution_endpoint,
                self.config.grpc_tls.node_agent_server_name.as_deref(),
            )
            .await
            .map(NodeExecutionClient::new)
        {
            Ok(mut client) => match client
                .execute_task(ExecuteTaskRequest {
                    job_id: job.job_id.clone(),
                    node_id: node_id.clone(),
                    slice_id: slice_id.clone(),
                    timeout_secs: (job.duration_hint * 1.5).ceil() as u64,
                    image_ref: job.image_ref.clone(),
                    env_vars: job.env_vars.clone(),
                    secrets: job.secrets.clone(),
                })
                .await
            {
                Ok(response) => Ok(response.into_inner().accepted),
                Err(error) => Err((
                    error.code() == tonic::Code::ResourceExhausted,
                    error.to_string(),
                )),
            },
            Err(error) => Err((true, error.to_string())),
        };
        let failure = match dispatch_result {
            Ok(true) => None,
            Ok(false) => Some((true, "node rejected the exact MIG device lease".to_string())),
            Err((definite_rejection, error)) => Some((
                definite_rejection,
                format!("node execution request failed: {error}"),
            )),
        };
        if let Some((definite_rejection, reason)) = failure {
            if definite_rejection {
                if let Err(error) = self
                    .state
                    .release_device_lease(&job.job_id, &node.device_uuid)
                    .await
                {
                    warn!(job_id = %job.job_id, error = %error, "failed to release rejected MIG lease");
                }
                if let Err(error) = self
                    .state
                    .update_job_status(
                        &job.job_id,
                        state::JobLifecycle::Queued,
                        None,
                        None,
                        None,
                        Some("node_dispatch_rejected".into()),
                    )
                    .await
                {
                    warn!(job_id = %job.job_id, error = %error, "failed to persist requeued node dispatch");
                }
                self.report_task_event(&job.job_id, "waiting_for_capacity", &reason)
                    .await;
                self.requeue_unallocated(job, allow_degraded).await;
            } else {
                warn!(
                    job_id = %job.job_id,
                    device_uuid = %node.device_uuid,
                    "node dispatch outcome is uncertain; retaining MIG lease to prevent double allocation"
                );
                self.report_task_event(&job.job_id, "dispatch_uncertain", &reason)
                    .await;
            }
        } else {
            if job.size == GpuSize::XLarge {
                let wait_time = self.now() - job.enqueued_secs;
                let mut q = self.xlarge_wait_times.write().await;
                if q.len() >= 100 {
                    q.pop_front();
                }
                q.push_back(wait_time);
            }
            self.report_task_event(
                &job.job_id,
                "dispatched",
                &format!("job dispatched to {} on {}", node_id, slice_id),
            )
            .await;
            if let Some((_, tx)) = self.pending.remove(&job.job_id) {
                let _ = tx.send(command);
            }
        }
        self.metrics
            .dispatch_latency
            .observe(started.elapsed().as_secs_f64());
        // update cluster-level metrics after each dispatch
        let load = self.cluster_load().await;
        self.metrics.cluster_load.set(load);
        let (level, _) = self.admission_state().await;
        self.metrics
            .set_backpressure(shared_utils::admission::backpressure_level_label(level));
    }

    pub async fn xlarge_p95_wait_secs(&self) -> f64 {
        let q = self.xlarge_wait_times.read().await;
        if q.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f64> = q.iter().cloned().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = (sorted.len() as f64 * 0.95).round() as usize;
        let idx = idx.saturating_sub(1).min(sorted.len() - 1);
        sorted[idx]
    }

    /// Publish per-space Gittins engine metrics (overrun rate, prior mode, confidence).
    async fn publish_engine_metrics(&self, space_id: &str) {
        // overrun rate: average across all users for this space
        let overrun = {
            let overruns = self.engine.overruns.read().await;
            let rates: Vec<f64> = overruns
                .iter()
                .filter(|((_, sid), _)| sid == space_id)
                .map(|(_, tracker)| tracker.ewma_rate)
                .collect();
            if rates.is_empty() {
                0.0
            } else {
                rates.iter().sum::<f64>() / rates.len() as f64
            }
        };
        self.metrics
            .overrun_rate
            .with_label_values(&[space_id])
            .set(overrun);

        // prior mode
        let mode = self.engine.prior_mode(space_id).await;
        let mode_str = match mode {
            gittins_engine::prior::PriorMode::ColdStart => "cold_start",
            gittins_engine::prior::PriorMode::LogNormal => "log_normal",
            gittins_engine::prior::PriorMode::Weibull => "weibull",
            gittins_engine::prior::PriorMode::Pareto => "pareto",
            gittins_engine::prior::PriorMode::MixtureGaussian => "mixture_gaussian",
            gittins_engine::prior::PriorMode::LastFallback => "last_fallback",
        };
        self.metrics.set_prior_mode(space_id, mode_str);

        // LAS degraded flag
        let degraded = matches!(mode, gittins_engine::prior::PriorMode::LastFallback);
        self.metrics
            .las_degraded
            .with_label_values(&[space_id])
            .set(i64::from(degraded));

        // Gittins confidence
        let confidence = self
            .engine
            .priors
            .read()
            .await
            .get(space_id)
            .map(|b| b.confidence())
            .unwrap_or(0.0);
        self.metrics
            .gittins_confidence
            .with_label_values(&[space_id])
            .set(confidence);

        // VFT slack ratio: fraction of active jobs within VFT window
        let vft_registry = self.engine.vft.lock().await;
        let total = self.active_vfts.len();
        if total > 0 {
            let within_slack = self
                .active_vfts
                .iter()
                .filter(|e| vft_registry.allow_candidate(*e.value(), self.config.p95_hint_secs))
                .count();
            self.metrics
                .vft_slack_ratio
                .set(within_slack as f64 / total as f64);
        }
    }

    async fn queue_depth(&self) -> usize {
        self.soft_q.lock().await.len() + self.hard_q.lock().await.len()
    }

    async fn build_score(&self, job: &JobMeta, vft: f64, quota: f64) -> f64 {
        let now = self.now();
        let robust_denom = self
            .engine
            .overruns
            .read()
            .await
            .get(&(job.user_id.clone(), job.space_id.clone()))
            .map(|o| o.robust_denom(0.5))
            .unwrap_or(1.0);
        let vft_norm = self
            .engine
            .vft
            .lock()
            .await
            .normalized(vft, self.config.p95_hint_secs);
        let priors = self.engine.priors.read().await;
        let default = default_prior();
        let buckets = priors.get(&job.space_id).unwrap_or(&default);
        let cache_key = format!("{}:{}", job.job_id, job.attained_2d(now).floor() as u64);
        if let Some(cached) = self.engine.cache.get(&cache_key) {
            return cached;
        }
        let score = adapt_score(
            job,
            &ScoreInputs {
                buckets,
                robust_denom,
                quota,
                vft_norm,
                load: self.state.cluster_load().await.unwrap_or(0.3),
                now,
            },
        );
        self.engine.cache.put(cache_key, score);
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gittins_engine::MockClock;
    use node_agent::service::NodeExecutionService;
    use node_agent::worker_pool::WorkerPool;
    use proto_definitions::scheduler::node_execution_server::NodeExecutionServer;
    use proto_definitions::scheduler::scheduler_control_client::SchedulerControlClient;
    use proto_definitions::scheduler::scheduler_control_server::SchedulerControlServer;
    use proto_definitions::scheduler::{GetTaskStatusRequest, MigDevice, SubmitTaskRequest};
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use tokio_stream::StreamExt;
    use tonic::transport::Server;

    fn enable_mock_podman() {
        node_agent::container_runtime::set_mock_podman_mode_for_tests(true);
    }

    fn test_mig_devices(large: u32, xlarge: u32) -> Vec<MigDevice> {
        [("large", large, "2g.48gb"), ("xlarge", xlarge, "4g.96gb")]
            .into_iter()
            .flat_map(|(gpu_size, count, profile)| {
                (0..count).map(move |index| {
                    let uuid = match gpu_size {
                        "large" => format!("MIG-TEST-LARGE-{index}"),
                        _ => format!("MIG-TEST-XLARGE-{index}"),
                    };
                    MigDevice {
                        slice_id: if gpu_size == "large" {
                            format!("slot/{index}")
                        } else {
                            format!("slot/{}", 6 + index)
                        },
                        device_uuid: uuid,
                        gpu_size: gpu_size.into(),
                        profile: profile.into(),
                    }
                })
            })
            .collect()
    }

    #[tokio::test]
    async fn device_grant_reserves_space_node_uuid_and_quota_with_compensation() {
        let scheduler = GlobalScheduler::new(
            MockClock::default(),
            SchedulerConfig {
                state_backend: shared_utils::config::StateBackend::InMemory,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-a".into(),
                large_free: 1,
                xlarge_free: 0,
                utilization: 0.1,
                execution_endpoint: "http://127.0.0.1:50052".into(),
                worker_pool_health: 1,
                running_jobs: 0,
                avg_utilization: 0.1,
                min_utilization: 0.1,
                avg_gpu_temp: 50,
                avg_gpu_power: 100,
                is_healthy: true,
                mig_devices: test_mig_devices(1, 0),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;
        let starting = scheduler
            .claim_space_placement("owner/demo", 3, None)
            .await
            .unwrap()
            .unwrap();
        let ready = scheduler
            .transition_space_placement(&starting, state::SpacePlacementState::Ready)
            .await
            .unwrap()
            .unwrap();

        let scheduled = scheduler
            .schedule_device_grant(DeviceGrantRequest {
                space_id: "owner/demo".into(),
                space_revision: 3,
                quota_scope_id: "owner/demo".into(),
                principal_id: "anonymous:owner/demo".into(),
                tier: "anonymous".into(),
                cgroup_path: "/kubepods/space-demo".into(),
                size: GpuSize::Large,
                requested_secs: 60,
                allow_ttl_secs: 60,
                queue_ticket_id: String::new(),
            })
            .await
            .unwrap();
        assert_eq!(
            scheduled.grant.node_id.as_deref(),
            Some(ready.node_id.as_str())
        );
        assert_eq!(scheduled.grant.space_epoch, ready.epoch);
        assert_eq!(
            scheduled.grant.device_uuid.as_deref(),
            Some("MIG-TEST-LARGE-0")
        );
        assert_eq!(scheduled.grant.nvidia_index, Some(0));
        assert_eq!(scheduled.grant.reserved_quota_secs, 60);
        assert!(!scheduled.idle);
        assert!(scheduled.allow_token.starts_with("zt_lease_"));
        assert_ne!(scheduled.allow_token, scheduled.grant.token_hash);

        let quota_before = scheduler
            .state
            .get_quota_window("owner/demo")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(quota_before.reserved_secs, 60);

        let exhausted = scheduler
            .schedule_device_grant(DeviceGrantRequest {
                space_id: "owner/demo".into(),
                space_revision: 3,
                quota_scope_id: "owner/demo".into(),
                principal_id: "anonymous:owner/demo".into(),
                tier: "anonymous".into(),
                cgroup_path: "/kubepods/space-demo".into(),
                size: GpuSize::Large,
                requested_secs: 60,
                allow_ttl_secs: 60,
                queue_ticket_id: String::new(),
            })
            .await;
        assert!(exhausted.is_err());
        let quota_after = scheduler
            .state
            .get_quota_window("owner/demo")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(quota_after.reserved_secs, 60);

        let (released, was_used, already_released) = scheduler
            .release_device_grant(
                "owner/demo",
                &scheduled.grant.token_hash,
                &scheduled.grant.grant_id,
                "owner/demo",
                3,
                ready.epoch,
                false,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(released.state, state::GpuGrantLifecycle::Released);
        assert!(!was_used);
        assert!(!already_released);
        let released_again = scheduler
            .release_device_grant(
                "owner/demo",
                &scheduled.grant.token_hash,
                &scheduled.grant.grant_id,
                "owner/demo",
                3,
                ready.epoch,
                false,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(released_again.2);
        let quota_after_release = scheduler
            .state
            .get_quota_window("owner/demo")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(quota_after_release.reserved_secs, 0);
        assert_eq!(quota_after_release.used_secs, 0);
    }

    #[tokio::test]
    async fn device_grant_allow_is_pid_bound_idempotent_and_releasable_after_revoke() {
        let scheduler = GlobalScheduler::new(
            MockClock::default(),
            SchedulerConfig {
                state_backend: shared_utils::config::StateBackend::InMemory,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-a".into(),
                large_free: 1,
                xlarge_free: 0,
                utilization: 0.1,
                execution_endpoint: "http://127.0.0.1:50052".into(),
                worker_pool_health: 1,
                running_jobs: 0,
                avg_utilization: 0.1,
                min_utilization: 0.1,
                avg_gpu_temp: 50,
                avg_gpu_power: 100,
                is_healthy: true,
                mig_devices: test_mig_devices(1, 0),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;
        let starting = scheduler
            .claim_space_placement("owner/allow", 1, None)
            .await
            .unwrap()
            .unwrap();
        let ready = scheduler
            .transition_space_placement(&starting, state::SpacePlacementState::Ready)
            .await
            .unwrap()
            .unwrap();
        let scheduled = scheduler
            .schedule_device_grant(DeviceGrantRequest {
                space_id: "owner/allow".into(),
                space_revision: 1,
                quota_scope_id: "scope-allow".into(),
                principal_id: "principal-allow".into(),
                tier: "free".into(),
                cgroup_path: "/kubepods/space-allow".into(),
                size: GpuSize::Large,
                requested_secs: 30,
                allow_ttl_secs: 60,
                queue_ticket_id: String::new(),
            })
            .await
            .unwrap();
        let grant = &scheduled.grant;
        let allowed = scheduler
            .allow_device_grant(
                "scope-allow",
                &grant.token_hash,
                &grant.grant_id,
                "owner/allow",
                1,
                ready.epoch,
                "node-a",
                12345,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(!allowed.1);
        assert_eq!(allowed.0.state, state::GpuGrantLifecycle::Running);
        assert!(!allowed.0.allow_required);
        assert_eq!(allowed.0.pid, Some(12345));

        let duplicate = scheduler
            .allow_device_grant(
                "scope-allow",
                &grant.token_hash,
                &grant.grant_id,
                "owner/allow",
                1,
                ready.epoch,
                "node-a",
                12345,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(duplicate.1);
        assert!(
            scheduler
                .allow_device_grant(
                    "scope-allow",
                    &grant.token_hash,
                    &grant.grant_id,
                    "owner/allow",
                    1,
                    ready.epoch,
                    "node-a",
                    12346,
                )
                .await
                .is_err()
        );

        let revoked = scheduler
            .revoke_device_grant(
                "scope-allow",
                &grant.token_hash,
                &grant.grant_id,
                "owner/allow",
                1,
                ready.epoch,
                "node-a",
            )
            .await
            .unwrap()
            .unwrap();
        assert!(!revoked.1);
        assert_eq!(revoked.0.state, state::GpuGrantLifecycle::Revoked);
        let released = scheduler
            .release_device_grant(
                "scope-allow",
                &grant.token_hash,
                &grant.grant_id,
                "owner/allow",
                1,
                ready.epoch,
                false,
            )
            .await
            .unwrap()
            .unwrap();
        assert!(released.1);
        assert_eq!(released.0.state, state::GpuGrantLifecycle::Released);
    }

    #[tokio::test]
    async fn device_grant_without_gpu_does_not_create_quota_reservations() {
        let scheduler = GlobalScheduler::new(
            MockClock::default(),
            SchedulerConfig {
                state_backend: shared_utils::config::StateBackend::InMemory,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-no-gpu".into(),
                large_free: 0,
                xlarge_free: 0,
                utilization: 0.1,
                execution_endpoint: "http://127.0.0.1:50052".into(),
                worker_pool_health: 1,
                running_jobs: 0,
                avg_utilization: 0.1,
                min_utilization: 0.1,
                avg_gpu_temp: 50,
                avg_gpu_power: 100,
                is_healthy: true,
                mig_devices: Vec::new(),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;
        let starting = scheduler
            .claim_space_placement("owner/no-gpu", 1, None)
            .await
            .unwrap()
            .unwrap();
        scheduler
            .transition_space_placement(&starting, state::SpacePlacementState::Ready)
            .await
            .unwrap()
            .unwrap();

        let result = scheduler
            .schedule_device_grant(DeviceGrantRequest {
                space_id: "owner/no-gpu".into(),
                space_revision: 1,
                quota_scope_id: "anonymous".into(),
                principal_id: "anonymous".into(),
                tier: "free".into(),
                cgroup_path: "/kubepods/space-no-gpu".into(),
                size: GpuSize::Large,
                requested_secs: 60,
                allow_ttl_secs: 60,
                queue_ticket_id: String::new(),
            })
            .await;
        let error = match result {
            Ok(_) => panic!("a grant must not be allocated when no GPU is available"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("no GPU is available"));
        assert!(
            scheduler
                .state
                .get_quota_window("anonymous")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn scheduler_dispatches_job() {
        enable_mock_podman();
        let node_addr = "127.0.0.1:50052".parse().unwrap();
        let pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
        {
            let guard = pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:50051".into()),
            shared_utils::config::RuntimeConfig::default(),
        );
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(100)).await;

        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-a".into(),
                large_free: 1,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:50052".into(),
                worker_pool_health: 1,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 200,
                is_healthy: true,
                mig_devices: test_mig_devices(1, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let rx = scheduler
            .submit(SubmitJobRequest {
                user_id: "u".into(),
                space_id: "space".into(),
                tier: UserTier::Pro,
                size: GpuSize::Large,
                hint_secs: 20.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await
            .unwrap();
        let cmd = tokio::time::timeout(Duration::from_secs(2), rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(cmd.node_id, "node-a");
    }

    #[tokio::test]
    async fn scheduler_admission_rejects_free_when_degraded_dispatches_exist() {
        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        std::mem::drop(
            scheduler
                .submit(SubmitJobRequest {
                    user_id: "u-admit".into(),
                    space_id: "space-admit".into(),
                    tier: UserTier::Pro,
                    size: GpuSize::Large,
                    hint_secs: 20.0,
                    image_ref: "image".into(),
                    env_vars: std::collections::HashMap::new(),
                    secrets: std::collections::HashMap::new(),
                })
                .await
                .unwrap(),
        );
        let job_id = scheduler.jobs.iter().next().unwrap().key().clone();
        scheduler
            .update_job_status(
                &job_id,
                state::JobLifecycle::Queued,
                None,
                None,
                None,
                Some("degraded_fallback".into()),
            )
            .await;

        assert_eq!(
            scheduler.admission_decision(&UserTier::Free).await,
            AdmissionDecision::Reject
        );
        assert_eq!(
            scheduler.admission_decision(&UserTier::Pro).await,
            AdmissionDecision::Allow
        );
    }

    #[tokio::test]
    async fn grpc_submit_rejects_free_but_allows_enterprise_under_fallback_pressure() {
        let scheduler_addr = "127.0.0.1:55051".parse().unwrap();
        let node_addr = "127.0.0.1:59995".parse().unwrap();
        enable_mock_podman();
        let node_pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
        {
            let guard = node_pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            node_pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:55051".into()),
            shared_utils::config::RuntimeConfig::default(),
        );
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(100)).await;

        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        std::mem::drop(
            scheduler
                .submit(SubmitJobRequest {
                    user_id: "seed-user".into(),
                    space_id: "seed-space".into(),
                    tier: UserTier::Pro,
                    size: GpuSize::Large,
                    hint_secs: 20.0,
                    image_ref: "image".into(),
                    env_vars: std::collections::HashMap::new(),
                    secrets: std::collections::HashMap::new(),
                })
                .await
                .unwrap(),
        );
        let seed_job_id = scheduler.jobs.iter().next().unwrap().key().clone();
        scheduler
            .update_job_status(
                &seed_job_id,
                state::JobLifecycle::Queued,
                None,
                None,
                None,
                Some("fallback".into()),
            )
            .await;
        assert_eq!(
            scheduler.admission_decision(&UserTier::Free).await,
            AdmissionDecision::Reject
        );
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-admit".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:59995".into(),
                worker_pool_health: 6,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 200,
                is_healthy: true,
                mig_devices: test_mig_devices(6, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;

        let scheduler_service = service::SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(150)).await;

        let mut client = SchedulerControlClient::connect("http://127.0.0.1:55051".to_string())
            .await
            .unwrap();

        let free = client
            .submit_task(SubmitTaskRequest {
                user_id: "free-user".into(),
                space_id: "free-space".into(),
                tier: "free".into(),
                gpu_size: "large".into(),
                duration_hint_secs: 5.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await;
        assert_eq!(free.unwrap_err().code(), tonic::Code::ResourceExhausted);

        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        tokio::time::sleep(Duration::from_millis(80)).await;

        let enterprise = client
            .submit_task(SubmitTaskRequest {
                user_id: "ent-user".into(),
                space_id: "ent-space".into(),
                tier: "enterprise".into(),
                gpu_size: "large".into(),
                duration_hint_secs: 5.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await;
        assert!(enterprise.is_ok());
    }

    #[tokio::test]
    async fn grpc_end_to_end_submit_dispatch_and_complete() {
        enable_mock_podman();
        let scheduler_addr = "127.0.0.1:51051".parse().unwrap();
        let node_addr = "127.0.0.1:51052".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let scheduler_service = service::SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        let pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
        {
            let guard = pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:51051".into()),
            shared_utils::config::RuntimeConfig::default(),
        );
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(Duration::from_millis(150)).await;

        let mut client = SchedulerControlClient::connect("http://127.0.0.1:51051".to_string())
            .await
            .unwrap();
        client
            .report_heartbeat(NodeHeartbeat {
                node_id: "node-e2e".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:51052".into(),
                worker_pool_health: 6,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 200,
                is_healthy: true,
                mig_devices: test_mig_devices(6, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await
            .unwrap();

        let response = client
            .submit_task(SubmitTaskRequest {
                user_id: "e2e-user".into(),
                space_id: "e2e-space".into(),
                tier: "pro".into(),
                gpu_size: "large".into(),
                duration_hint_secs: 5.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await
            .unwrap()
            .into_inner();

        assert_eq!(response.node_id, "node-e2e");
        assert!(
            response.slice_id.starts_with("slot/"),
            "expected an inventory-derived GPU slot id, got {}",
            response.slice_id
        );

        let mut completed = false;
        for _ in 0..20 {
            if scheduler.get_job(&response.job_id).is_none() {
                completed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(completed, "expected submitted job to complete");
    }

    #[tokio::test]
    async fn grpc_status_lifecycle_is_observable() {
        enable_mock_podman();
        let scheduler_addr = "127.0.0.1:52051".parse().unwrap();
        let node_addr = "127.0.0.1:52052".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let scheduler_service = service::SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        let pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
        {
            let guard = pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:52051".into()),
            shared_utils::config::RuntimeConfig::default(),
        );
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(Duration::from_millis(150)).await;

        let mut client = SchedulerControlClient::connect("http://127.0.0.1:52051".to_string())
            .await
            .unwrap();
        client
            .report_heartbeat(NodeHeartbeat {
                node_id: "node-lifecycle".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:52052".into(),
                worker_pool_health: 6,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 200,
                is_healthy: true,
                mig_devices: test_mig_devices(6, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await
            .unwrap();

        let response = client
            .submit_task(SubmitTaskRequest {
                user_id: "life-user".into(),
                space_id: "life-space".into(),
                tier: "pro".into(),
                gpu_size: "large".into(),
                duration_hint_secs: 5.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await
            .unwrap()
            .into_inner();

        let mut saw_intermediate = false;
        let mut saw_completed = false;
        for _ in 0..10 {
            let status = client
                .get_task_status(GetTaskStatusRequest {
                    job_id: response.job_id.clone(),
                })
                .await
                .unwrap()
                .into_inner();
            if status.status == "dispatched" || status.status == "running" {
                saw_intermediate = true;
            }
            if status.status == "completed" {
                saw_completed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }

        assert!(
            saw_intermediate,
            "expected to observe dispatched or running"
        );
        assert!(saw_completed, "expected to observe completed");
    }

    #[tokio::test]
    async fn grpc_failed_lifecycle_is_observable() {
        enable_mock_podman();
        let scheduler_addr = "127.0.0.1:54051".parse().unwrap();
        let node_addr = "127.0.0.1:54052".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let scheduler_service = service::SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        let pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
        {
            let guard = pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:54051".into()),
            shared_utils::config::RuntimeConfig::default(),
        )
        .with_fail_all(true);
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(Duration::from_millis(150)).await;

        let mut client = SchedulerControlClient::connect("http://127.0.0.1:54051".to_string())
            .await
            .unwrap();
        client
            .report_heartbeat(NodeHeartbeat {
                node_id: "node-fail".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:54052".into(),
                worker_pool_health: 0,
                running_jobs: 1,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 70,
                avg_gpu_power: 220,
                is_healthy: true,
                mig_devices: test_mig_devices(6, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await
            .unwrap();

        let response = client
            .submit_task(SubmitTaskRequest {
                user_id: "fail-user".into(),
                space_id: "fail-space".into(),
                tier: "pro".into(),
                gpu_size: "large".into(),
                duration_hint_secs: 5.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await
            .unwrap()
            .into_inner();

        let mut saw_failed = false;
        for _ in 0..10 {
            let status = client
                .get_task_status(GetTaskStatusRequest {
                    job_id: response.job_id.clone(),
                })
                .await
                .unwrap()
                .into_inner();
            if status.status == "failed" {
                saw_failed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }

        assert!(saw_failed, "expected to observe failed");
    }

    #[tokio::test]
    async fn grpc_task_event_stream_replays_history_and_worker_events() {
        enable_mock_podman();
        let scheduler_addr = "127.0.0.1:56051".parse().unwrap();
        let node_addr = "127.0.0.1:56052".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let scheduler_service = service::SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        let pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
        {
            let guard = pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:56051".into()),
            shared_utils::config::RuntimeConfig::default(),
        );
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(Duration::from_millis(150)).await;

        let mut client = SchedulerControlClient::connect("http://127.0.0.1:56051".to_string())
            .await
            .unwrap();
        client
            .report_heartbeat(NodeHeartbeat {
                node_id: "node-stream".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:56052".into(),
                worker_pool_health: 6,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 200,
                is_healthy: true,
                mig_devices: test_mig_devices(6, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await
            .unwrap();

        let response = client
            .submit_task(SubmitTaskRequest {
                user_id: "stream-user".into(),
                space_id: "stream-space".into(),
                tier: "pro".into(),
                gpu_size: "large".into(),
                duration_hint_secs: 5.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await
            .unwrap()
            .into_inner();

        tokio::time::sleep(Duration::from_millis(150)).await;

        let mut stream = client
            .stream_task_events(GetTaskStatusRequest {
                job_id: response.job_id.clone(),
            })
            .await
            .unwrap()
            .into_inner();

        let mut kinds = Vec::new();
        for _ in 0..8 {
            match tokio::time::timeout(Duration::from_millis(300), stream.next()).await {
                Ok(Some(Ok(event))) => kinds.push(event.kind),
                _ => break,
            }
        }

        assert!(kinds.iter().any(|kind| kind == "queued"));
        assert!(kinds.iter().any(|kind| kind == "dispatched"));
        assert!(kinds.iter().any(|kind| kind == "running"));
        assert!(kinds.iter().any(|kind| kind == "container_started"));
        assert!(kinds.iter().any(|kind| kind == "worker_log"));
        assert!(kinds.iter().any(|kind| kind == "completed"));
    }

    #[tokio::test]
    async fn queue_stats_tracks_tier_and_size() {
        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-stats".into(),
                large_free: 1,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:59998".into(),
                worker_pool_health: 1,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 200,
                is_healthy: true,
                mig_devices: test_mig_devices(1, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;
        let _ = scheduler
            .submit(SubmitJobRequest {
                user_id: "u1".into(),
                space_id: "s1".into(),
                tier: UserTier::Free,
                size: GpuSize::Large,
                hint_secs: 30.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await;
        let _ = scheduler
            .submit(SubmitJobRequest {
                user_id: "u2".into(),
                space_id: "s2".into(),
                tier: UserTier::Pro,
                size: GpuSize::XLarge,
                hint_secs: 30.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            })
            .await;
        let stats = scheduler.queue_stats().await;
        assert_eq!(stats.total, 2);
        assert_eq!(stats.free, 1);
        assert_eq!(stats.pro, 1);
        assert_eq!(stats.enterprise, 0);
        assert_eq!(stats.large, 1);
        assert_eq!(stats.xlarge, 1);
    }

    #[tokio::test]
    async fn capacity_summary_tracks_nodes_and_free_slices() {
        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-cap-a".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:59997".into(),
                worker_pool_health: 6,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.1,
                avg_gpu_temp: 65,
                avg_gpu_power: 200,
                is_healthy: true,
                mig_devices: test_mig_devices(6, 1),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-cap-b".into(),
                large_free: 4,
                xlarge_free: 2,
                utilization: 0.4,
                execution_endpoint: "http://127.0.0.1:59996".into(),
                worker_pool_health: 4,
                running_jobs: 2,
                avg_utilization: 0.4,
                min_utilization: 0.3,
                avg_gpu_temp: 70,
                avg_gpu_power: 250,
                is_healthy: true,
                mig_devices: test_mig_devices(4, 2),
                heartbeat_at_secs: wall_clock_now_secs(),
            })
            .await;
        let capacity = scheduler.capacity_summary().await;
        assert_eq!(capacity.active_nodes, 2);
        assert_eq!(capacity.free_large_capacity, 10);
        assert_eq!(capacity.free_xlarge_capacity, 3);
        assert_eq!(capacity.total_free_capacity, 13);
    }
}
