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
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::time::Duration;

use crate::event_buffer::EventBuffer;
use dashmap::DashMap;
use gittins_engine::{
    adapt_score, default_prior, Clock, EngineState, GpuSize, JobMeta, JobMetaInput, RealClock,
    ScoreInputs, UserTier,
};
use proto_definitions::scheduler::node_execution_client::NodeExecutionClient;
use proto_definitions::scheduler::{ExecuteTaskRequest, NodeHeartbeat, ScheduleCommand, TaskEvent};
use queue::TotalOrdScore;
use quota::{QuotaBuckets, QuotaError};
use shared_utils::admission::{
    admission_decision_label, backpressure_level_label, backpressure_reason, decide_admission,
    evaluate_backpressure, AdmissionDecision, PressureSnapshot,
};
use shared_utils::{config::SchedulerConfig, metrics::Metrics};
use tokio::sync::{broadcast, watch, Mutex, RwLock};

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
    quotas: Arc<RwLock<std::collections::HashMap<String, QuotaBuckets>>>,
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

impl<C: Clock> GlobalScheduler<C> {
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
            quotas: Arc::new(RwLock::new(std::collections::HashMap::new())),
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
        let cost = request.hint_secs * request.size.quota_multiplier() as f64;
        let quota = {
            let mut quotas = self.quotas.write().await;
            quotas
                .entry(request.user_id.clone())
                .or_insert_with(|| QuotaBuckets::new(request.tier.clone(), now))
                .try_consume(cost, now)?
        };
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
        let vft = {
            let mut registry = self.engine.vft.lock().await;
            registry.assign(
                &request.user_id,
                request.hint_secs,
                request.tier.base_weight(),
            )
        };
        self.jobs.insert(job.job_id.clone(), job.clone());
        let _ = self.state.upsert_job(&job).await;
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
        self.engine.complete_job(job, actual_secs, now).await;
        let estimated = job.duration_hint * job.size.quota_multiplier() as f64;
        let actual_cost = actual_secs * job.size.quota_multiplier() as f64;
        if let Some(quota) = self.quotas.write().await.get_mut(&job.user_id) {
            quota.refund(actual_cost, estimated);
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
        self.report_task_event(job_id, &status_label, "task status updated")
            .await;
    }

    async fn dispatch_hard(&self) {
        let now = self.now();
        let mut hard_q = self.hard_q.lock().await;
        while matches!(hard_q.peek(), Some(entry) if entry.deadline < now) {
            if let Some(expired) = hard_q.pop() {
                self.pending.remove(&expired.job.job_id);
                self.active_vfts.remove(&expired.job.job_id);
            }
        }
        let mut batch = Vec::new();
        while let Some(entry) = hard_q.pop() {
            batch.push(entry.job);
        }
        drop(hard_q);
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
            let quota = self
                .quotas
                .read()
                .await
                .get(&entry.job.user_id)
                .map(|q| q.remaining_ratio())
                .unwrap_or(1.0);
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

    async fn dispatch(&self, job: JobMeta, allow_degraded: bool) {
        if job.size == GpuSize::XLarge {
            let wait_time = self.now() - job.enqueued_secs;
            let mut q = self.xlarge_wait_times.write().await;
            if q.len() >= 100 {
                q.pop_front();
            }
            q.push_back(wait_time);
        }
        let started = std::time::Instant::now();
        // publish per-space engine metrics before dispatch
        self.publish_engine_metrics(&job.space_id).await;
        let node = self
            .state
            .best_node_for(&job.size, allow_degraded)
            .await
            .unwrap_or_else(|_| state::SlotLease {
                node_id: "fallback-node".into(),
                slice_id: "fallback-node:3g.71gb:0".into(),
                execution_endpoint: "http://127.0.0.1:50052".into(),
            });
        let dispatch_mode = if node.node_id == "fallback-node" {
            "fallback"
        } else if allow_degraded {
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
        let _ = self
            .state
            .update_job_status(
                &job.job_id,
                state::JobLifecycle::Dispatched,
                Some(node_id.clone()),
                Some(slice_id.clone()),
                None,
                Some(dispatch_mode.to_string()),
            )
            .await;
        self.report_task_event(
            &job.job_id,
            "dispatched",
            &format!("job dispatched to {} on {}", node_id, slice_id),
        )
        .await;
        if let Some((_, tx)) = self.pending.remove(&job.job_id) {
            let _ = tx.send(command);
        }
        if let Ok(mut client) = NodeExecutionClient::connect(execution_endpoint).await {
            let _ = client
                .execute_task(ExecuteTaskRequest {
                    job_id: job.job_id.clone(),
                    node_id,
                    slice_id,
                    timeout_secs: (job.duration_hint * 1.5).ceil() as u64,
                    image_ref: job.image_ref.clone(),
                    env_vars: job.env_vars.clone(),
                    secrets: job.secrets.clone(),
                })
                .await;
        } else {
            self.report_task_event(
                &job.job_id,
                "dispatch_error",
                "failed to connect to node execution service",
            )
            .await;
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
    use proto_definitions::scheduler::{GetTaskStatusRequest, SubmitTaskRequest};
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use tokio_stream::StreamExt;
    use tonic::transport::Server;

    fn enable_mock_podman() {
        std::env::set_var("MOCK_PODMAN", "1");
    }

    #[tokio::test]
    async fn scheduler_dispatches_job() {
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
        assert!(response.slice_id.contains("node-e2e"));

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
            })
            .await;
        let capacity = scheduler.capacity_summary().await;
        assert_eq!(capacity.active_nodes, 2);
        assert_eq!(capacity.free_large_capacity, 10);
        assert_eq!(capacity.free_xlarge_capacity, 3);
        assert_eq!(capacity.total_free_capacity, 13);
    }
}
