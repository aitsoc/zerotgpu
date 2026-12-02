use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use gittins_engine::{GpuSize, JobMeta};
use proto_definitions::scheduler::{MigDevice, NodeHeartbeat};
use tikv_client::{RawClient, TransactionClient};
use tokio::sync::{Mutex, RwLock};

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
    pub mig_devices: Vec<MigDevice>,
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
        let heartbeat_at_secs = heartbeat.heartbeat_at_secs;
        let last_heartbeat_secs = if heartbeat_at_secs.is_finite()
            && heartbeat_at_secs > 0.0
            && heartbeat_at_secs <= now + 5.0
        {
            heartbeat_at_secs
        } else {
            0.0
        };
        Self {
            node_id: heartbeat.node_id,
            large_free: heartbeat.large_free,
            xlarge_free: heartbeat.xlarge_free,
            utilization: heartbeat.utilization,
            execution_endpoint: heartbeat.execution_endpoint,
            last_heartbeat_secs,
            worker_pool_health: heartbeat.worker_pool_health,
            running_jobs: heartbeat.running_jobs,
            mig_devices: heartbeat.mig_devices,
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
    pub device_uuid: String,
    pub execution_endpoint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuGrantReservation {
    Reserved,
    QuotaExceeded,
    DeviceBusy,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct DeviceLeaseRecord {
    job_id: String,
    node_id: String,
    slice_id: String,
    device_uuid: String,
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
    #[serde(default)]
    pub device_uuid: Option<String>,
    pub actual_secs: Option<f64>,
    pub dispatch_mode: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuGrantLifecycle {
    Queued,
    Admitted,
    Running,
    Revoked,
    Released,
    Failed,
    Aborted,
    Expired,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PersistedGpuGrant {
    pub token_hash: String,
    pub grant_id: String,
    pub space_id: String,
    pub space_revision: u64,
    #[serde(default)]
    pub space_epoch: u64,
    pub principal_id: String,
    #[serde(default)]
    pub quota_scope_id: String,
    pub cgroup_path: String,
    pub node_id: Option<String>,
    pub slice_id: Option<String>,
    pub device_uuid: Option<String>,
    pub nvidia_index: Option<u32>,
    pub gpu_size: String,
    pub state: GpuGrantLifecycle,
    pub allow_required: bool,
    pub requested_secs: u32,
    pub reserved_quota_secs: u32,
    pub pid: Option<u32>,
    pub granted_at_secs: Option<f64>,
    pub allowed_at_secs: Option<f64>,
    pub billing_started_at_secs: Option<f64>,
    pub released_at_secs: Option<f64>,
    pub fail: bool,
    pub expires_at_secs: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PersistedDeviceScheduleRequest {
    pub space_id: String,
    pub space_revision: u64,
    pub quota_scope_id: String,
    pub principal_id: String,
    pub tier: String,
    pub cgroup_path: String,
    pub gpu_size: String,
    pub requested_secs: u32,
    pub allow_ttl_secs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceScheduleTicketStatus {
    Queued,
    Processing,
    Succeeded,
    Failed,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PersistedDeviceScheduleTicket {
    pub ticket_id: String,
    pub sequence: u64,
    pub request: PersistedDeviceScheduleRequest,
    pub status: DeviceScheduleTicketStatus,
    pub queued_at_secs: f64,
    pub expires_at_secs: f64,
    #[serde(default)]
    pub processing_until_secs: Option<f64>,
    pub failure: Option<String>,
    pub grant: Option<PersistedGpuGrant>,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
struct PersistedDeviceScheduleQueue {
    next_sequence: u64,
    tickets: Vec<PersistedDeviceScheduleTicket>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpacePlacementState {
    Starting,
    Ready,
    Stopping,
    Stopped,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PersistedSpacePlacement {
    pub space_id: String,
    pub revision: u64,
    pub epoch: u64,
    pub node_id: String,
    pub execution_endpoint: String,
    pub state: SpacePlacementState,
    pub created_at_secs: f64,
    pub updated_at_secs: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PersistedQuotaWindow {
    pub scope_id: String,
    pub tier: String,
    pub base_secs: u32,
    pub used_secs: u32,
    pub reserved_secs: u32,
    pub overquota_used_secs: u32,
    pub anchor_at_secs: Option<f64>,
    pub reset_at_secs: Option<f64>,
    pub reservation_window_started_at_secs: Option<f64>,
    #[serde(default)]
    pub reservations: HashMap<String, u32>,
    #[serde(default)]
    pub settlements: HashMap<String, u32>,
    #[serde(default)]
    pub gpu_grants: HashMap<String, PersistedGpuGrant>,
}

impl PersistedQuotaWindow {
    fn new(scope_id: &str, tier: &str) -> anyhow::Result<Self> {
        let base_secs = quota_base_secs(tier)?;
        Ok(Self {
            scope_id: scope_id.to_string(),
            tier: tier.to_string(),
            base_secs,
            used_secs: 0,
            reserved_secs: 0,
            overquota_used_secs: 0,
            anchor_at_secs: None,
            reset_at_secs: None,
            reservation_window_started_at_secs: None,
            reservations: HashMap::new(),
            settlements: HashMap::new(),
            gpu_grants: HashMap::new(),
        })
    }

    fn reset_if_expired(&mut self, now_secs: f64) -> anyhow::Result<()> {
        let expired = self
            .reset_at_secs
            .is_some_and(|reset_at| reset_at <= now_secs)
            || (self.anchor_at_secs.is_none()
                && self
                    .reservation_window_started_at_secs
                    .is_some_and(|started_at| started_at + 86_400.0 <= now_secs));
        if expired && self.reservations.is_empty() {
            self.used_secs = 0;
            self.reserved_secs = 0;
            self.overquota_used_secs = 0;
            self.anchor_at_secs = None;
            self.reset_at_secs = None;
            self.reservation_window_started_at_secs = Some(now_secs);
            self.settlements.clear();
        }
        Ok(())
    }

    fn reserve(
        &mut self,
        reservation_id: &str,
        tier: &str,
        amount_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<bool> {
        if amount_secs == 0 || !now_secs.is_finite() {
            return Ok(false);
        }
        self.reset_if_expired(now_secs)?;
        if let Some(existing) = self.reservations.get(reservation_id) {
            return Ok(*existing == amount_secs);
        }
        if self.settlements.contains_key(reservation_id) {
            return Ok(false);
        }
        if self.reservations.is_empty() && self.anchor_at_secs.is_none() {
            self.tier = tier.to_string();
            self.base_secs = quota_base_secs(tier)?;
        }
        let committed = self
            .used_secs
            .checked_add(self.reserved_secs)
            .and_then(|value| value.checked_add(amount_secs))
            .ok_or_else(|| anyhow::anyhow!("quota reservation overflow"))?;
        if committed > self.base_secs {
            return Ok(false);
        }
        self.reservation_window_started_at_secs
            .get_or_insert(now_secs);
        self.reserved_secs += amount_secs;
        self.reservations
            .insert(reservation_id.to_string(), amount_secs);
        Ok(true)
    }

    fn settle(
        &mut self,
        reservation_id: &str,
        charged_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<bool> {
        if !now_secs.is_finite() {
            anyhow::bail!("quota settlement timestamp must be finite");
        }
        if let Some(existing) = self.settlements.get(reservation_id) {
            if *existing != charged_secs {
                anyhow::bail!("quota reservation was already settled with a different charge");
            }
            return Ok(true);
        }
        let Some(reserved_secs) = self.reservations.remove(reservation_id) else {
            return Ok(false);
        };
        self.reserved_secs = self.reserved_secs.saturating_sub(reserved_secs);
        if charged_secs > 0 && self.anchor_at_secs.is_none() {
            self.anchor_at_secs = Some(now_secs);
            self.reset_at_secs = Some(now_secs + 86_400.0);
            self.reservation_window_started_at_secs = None;
        }
        let base_remaining = self.base_secs.saturating_sub(self.used_secs);
        let base_charge = charged_secs.min(base_remaining);
        self.used_secs += base_charge;
        self.overquota_used_secs = self
            .overquota_used_secs
            .checked_add(charged_secs - base_charge)
            .ok_or_else(|| anyhow::anyhow!("over-quota usage overflow"))?;
        self.settlements
            .insert(reservation_id.to_string(), charged_secs);
        Ok(true)
    }

    pub fn remaining_ratio(&self) -> f64 {
        if self.base_secs == 0 {
            return 0.0;
        }
        let committed = self.used_secs.saturating_add(self.reserved_secs);
        (1.0 - committed as f64 / self.base_secs as f64).clamp(0.0, 1.0)
    }
}

fn quota_base_secs(tier: &str) -> anyhow::Result<u32> {
    match tier {
        "anonymous" => Ok(120),
        "free" => Ok(300),
        "pro" | "team" => Ok(2_400),
        "enterprise" => Ok(3_600),
        _ => anyhow::bail!("unsupported quota tier: {tier}"),
    }
}

fn validate_gpu_grant_reservation(
    scope_id: &str,
    tier: &str,
    grant: &PersistedGpuGrant,
    now_secs: f64,
) -> anyhow::Result<()> {
    let _ = quota_base_secs(tier)?;
    let quota_multiplier = match grant.gpu_size.as_str() {
        "large" => 1,
        "xlarge" => 2,
        _ => anyhow::bail!("unsupported GPU grant size: {}", grant.gpu_size),
    };
    let expected_reserved_secs = grant
        .requested_secs
        .checked_mul(quota_multiplier)
        .ok_or_else(|| anyhow::anyhow!("GPU grant quota reservation overflow"))?;
    if scope_id.trim().is_empty()
        || grant.quota_scope_id != scope_id
        || grant.token_hash.len() != 64
        || !grant
            .token_hash
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        || grant.grant_id.trim().is_empty()
        || grant.space_id.trim().is_empty()
        || grant.space_revision == 0
        || grant.space_epoch == 0
        || grant.principal_id.trim().is_empty()
        || !valid_cgroup_path(&grant.cgroup_path)
        || grant.requested_secs == 0
        || grant.reserved_quota_secs != expected_reserved_secs
        || grant.reserved_quota_secs == 0
        || grant.state != GpuGrantLifecycle::Queued
        || !now_secs.is_finite()
        || !grant.expires_at_secs.is_finite()
        || grant.expires_at_secs <= now_secs
    {
        anyhow::bail!("invalid GPU grant quota reservation");
    }
    Ok(())
}

fn valid_cgroup_path(path: &str) -> bool {
    path.starts_with('/')
        && path != "/"
        && path.len() <= 4096
        && !path.chars().any(char::is_control)
        && !path.split('/').any(|component| component == "..")
}

fn valid_gpu_grant_update(current: &PersistedGpuGrant, replacement: &PersistedGpuGrant) -> bool {
    let valid_transition = matches!(
        (current.state, replacement.state),
        (GpuGrantLifecycle::Queued, GpuGrantLifecycle::Admitted)
            | (GpuGrantLifecycle::Admitted, GpuGrantLifecycle::Running)
            | (GpuGrantLifecycle::Running, GpuGrantLifecycle::Revoked)
    ) || (!current.allow_required
        && current.state == GpuGrantLifecycle::Queued
        && replacement.state == GpuGrantLifecycle::Running);
    let assignment_is_stable = |old: &Option<String>, new: &Option<String>| {
        old.as_ref()
            .map_or(true, |old_value| new.as_ref() == Some(old_value))
    };
    let timestamp_is_stable = |old: &Option<f64>, new: &Option<f64>| {
        old.map_or(true, |old_value| new == &Some(old_value))
    };
    let has_gpu_assignment = replacement
        .node_id
        .as_deref()
        .is_some_and(|value| !value.is_empty())
        && replacement
            .slice_id
            .as_deref()
            .is_some_and(|value| !value.is_empty())
        && replacement
            .device_uuid
            .as_deref()
            .is_some_and(|value| !value.is_empty())
        && replacement.nvidia_index.is_some()
        && replacement.granted_at_secs.is_some();
    let has_authorized_process = replacement.pid.is_some_and(|pid| pid > 1)
        && replacement.allowed_at_secs.is_some()
        && replacement.billing_started_at_secs.is_some();
    let timestamps_are_finite = [
        replacement.granted_at_secs,
        replacement.allowed_at_secs,
        replacement.billing_started_at_secs,
        replacement.released_at_secs,
    ]
    .into_iter()
    .flatten()
    .all(f64::is_finite);

    valid_transition
        && timestamps_are_finite
        && (!matches!(
            replacement.state,
            GpuGrantLifecycle::Admitted | GpuGrantLifecycle::Running
        ) || has_gpu_assignment)
        && (replacement.state != GpuGrantLifecycle::Running || has_authorized_process)
        && current.token_hash == replacement.token_hash
        && current.grant_id == replacement.grant_id
        && current.space_id == replacement.space_id
        && current.space_revision == replacement.space_revision
        && current.space_epoch == replacement.space_epoch
        && current.principal_id == replacement.principal_id
        && current.quota_scope_id == replacement.quota_scope_id
        && current.cgroup_path == replacement.cgroup_path
        && current.gpu_size == replacement.gpu_size
        && (current.allow_required == replacement.allow_required
            || (current.state == GpuGrantLifecycle::Admitted
                && replacement.state == GpuGrantLifecycle::Running
                && current.allow_required
                && !replacement.allow_required))
        && current.requested_secs == replacement.requested_secs
        && current.reserved_quota_secs == replacement.reserved_quota_secs
        && current.expires_at_secs == replacement.expires_at_secs
        && assignment_is_stable(&current.node_id, &replacement.node_id)
        && assignment_is_stable(&current.slice_id, &replacement.slice_id)
        && assignment_is_stable(&current.device_uuid, &replacement.device_uuid)
        && current
            .nvidia_index
            .map_or(true, |old| replacement.nvidia_index == Some(old))
        && current.pid.map_or(true, |old| replacement.pid == Some(old))
        && timestamp_is_stable(&current.granted_at_secs, &replacement.granted_at_secs)
        && timestamp_is_stable(&current.allowed_at_secs, &replacement.allowed_at_secs)
        && timestamp_is_stable(
            &current.billing_started_at_secs,
            &replacement.billing_started_at_secs,
        )
        && current.released_at_secs == replacement.released_at_secs
        && current.fail == replacement.fail
}

fn validate_space_placement_request(
    space_id: &str,
    revision: u64,
    node_id: &str,
    execution_endpoint: &str,
    now_secs: f64,
) -> anyhow::Result<()> {
    if space_id.trim().is_empty()
        || revision == 0
        || node_id.trim().is_empty()
        || !(execution_endpoint.starts_with("http://")
            || execution_endpoint.starts_with("https://"))
        || !now_secs.is_finite()
    {
        anyhow::bail!("invalid Space placement request");
    }
    Ok(())
}

fn valid_space_placement_transition(
    current: SpacePlacementState,
    next: SpacePlacementState,
) -> bool {
    matches!(
        (current, next),
        (SpacePlacementState::Starting, SpacePlacementState::Ready)
            | (SpacePlacementState::Starting, SpacePlacementState::Stopping)
            | (SpacePlacementState::Ready, SpacePlacementState::Stopping)
            | (SpacePlacementState::Stopping, SpacePlacementState::Stopped)
    )
}

fn validate_device_schedule_ticket(
    ticket_id: &str,
    request: &PersistedDeviceScheduleRequest,
    now_secs: f64,
    expires_at_secs: f64,
) -> anyhow::Result<()> {
    if ticket_id.trim().is_empty()
        || ticket_id.len() > 128
        || request.space_id.trim().is_empty()
        || request.space_revision == 0
        || request.quota_scope_id.trim().is_empty()
        || request.principal_id.trim().is_empty()
        || request.cgroup_path.trim().is_empty()
        || !matches!(request.gpu_size.as_str(), "large" | "xlarge")
        || request.requested_secs == 0
        || request.allow_ttl_secs == 0
        || !matches!(request.tier.as_str(), "free" | "pro" | "enterprise")
        || !now_secs.is_finite()
        || !expires_at_secs.is_finite()
        || expires_at_secs <= now_secs
    {
        anyhow::bail!("invalid Device API scheduling queue ticket");
    }
    Ok(())
}

fn prune_device_schedule_queue(queue: &mut PersistedDeviceScheduleQueue, now_secs: f64) {
    queue.tickets.retain(|ticket| {
        ticket.expires_at_secs + 3600.0 > now_secs
            || matches!(
                ticket.status,
                DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
            )
    });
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
            device_uuid: None,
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
    async fn assign_device_lease(
        &self,
        job_id: &str,
        node_id: String,
        slice_id: String,
        device_uuid: String,
        dispatch_mode: String,
    ) -> anyhow::Result<()>;
    async fn get_job_status(&self, job_id: &str) -> anyhow::Result<Option<PersistedJob>>;
    async fn best_node_for(
        &self,
        job_id: &str,
        size: &GpuSize,
        allow_degraded: bool,
        preferred_node_id: Option<&str>,
    ) -> anyhow::Result<SlotLease>;
    async fn device_candidates_for(
        &self,
        size: &GpuSize,
        allow_degraded: bool,
        preferred_node_id: Option<&str>,
    ) -> anyhow::Result<Vec<SlotLease>>;
    async fn release_job_lease(&self, job_id: &str) -> anyhow::Result<()>;
    async fn release_device_lease(&self, job_id: &str, device_uuid: &str) -> anyhow::Result<()>;
    async fn reserve_gpu_grant(
        &self,
        scope_id: &str,
        tier: &str,
        grant: &PersistedGpuGrant,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>>;
    async fn reserve_gpu_grant_with_lease(
        &self,
        scope_id: &str,
        tier: &str,
        grant: &PersistedGpuGrant,
        slot: &SlotLease,
        now_secs: f64,
    ) -> anyhow::Result<GpuGrantReservation>;
    async fn get_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
    ) -> anyhow::Result<Option<PersistedGpuGrant>>;
    async fn update_gpu_grant(
        &self,
        grant: &PersistedGpuGrant,
        expected_states: &[GpuGrantLifecycle],
    ) -> anyhow::Result<bool>;
    async fn settle_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        expected_states: &[GpuGrantLifecycle],
        charged_secs: u32,
        fail: bool,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>>;
    async fn settle_gpu_grant_with_lease(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        device_uuid: Option<&str>,
        expected_states: &[GpuGrantLifecycle],
        charged_secs: u32,
        fail: bool,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>>;
    async fn list_gpu_grants(&self) -> anyhow::Result<Vec<PersistedGpuGrant>>;
    async fn enqueue_device_schedule_ticket(
        &self,
        ticket_id: &str,
        request: PersistedDeviceScheduleRequest,
        now_secs: f64,
        expires_at_secs: f64,
    ) -> anyhow::Result<PersistedDeviceScheduleTicket>;
    async fn get_device_schedule_ticket(
        &self,
        ticket_id: &str,
    ) -> anyhow::Result<Option<PersistedDeviceScheduleTicket>>;
    async fn list_pending_device_schedule_tickets(
        &self,
        now_secs: f64,
        limit: usize,
    ) -> anyhow::Result<Vec<PersistedDeviceScheduleTicket>>;
    async fn claim_next_device_schedule_ticket(
        &self,
        now_secs: f64,
        processing_until_secs: f64,
    ) -> anyhow::Result<Option<PersistedDeviceScheduleTicket>>;
    async fn requeue_device_schedule_ticket(&self, ticket_id: &str) -> anyhow::Result<bool>;
    async fn complete_device_schedule_ticket(
        &self,
        ticket_id: &str,
        grant: PersistedGpuGrant,
    ) -> anyhow::Result<bool>;
    async fn fail_device_schedule_ticket(
        &self,
        ticket_id: &str,
        failure: String,
    ) -> anyhow::Result<bool>;
    async fn device_schedule_queue_depth(&self, now_secs: f64) -> anyhow::Result<u64>;
    async fn get_space_placement(
        &self,
        space_id: &str,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>>;
    async fn claim_space_placement(
        &self,
        space_id: &str,
        revision: u64,
        node_id: &str,
        execution_endpoint: &str,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>>;
    async fn transition_space_placement(
        &self,
        expected: &PersistedSpacePlacement,
        state: SpacePlacementState,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>>;
    async fn reserve_quota(
        &self,
        scope_id: &str,
        reservation_id: &str,
        tier: &str,
        amount_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedQuotaWindow>>;
    async fn settle_quota(
        &self,
        scope_id: &str,
        reservation_id: &str,
        charged_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<bool>;
    async fn get_quota_window(
        &self,
        scope_id: &str,
    ) -> anyhow::Result<Option<PersistedQuotaWindow>>;
    async fn cluster_load(&self) -> anyhow::Result<f64>;
    async fn capacity_summary(&self) -> anyhow::Result<CapacitySummary>;
    async fn dispatch_mode_summary(&self) -> anyhow::Result<DispatchModeSummary>;
    async fn node_summaries(&self) -> anyhow::Result<Vec<NodeSummary>>;
}

#[derive(Default)]
pub struct InMemoryStateStore {
    nodes: RwLock<HashMap<String, NodeState>>,
    jobs: RwLock<HashMap<String, PersistedJob>>,
    leases: Mutex<HashMap<String, DeviceLeaseRecord>>,
    space_placements: Mutex<HashMap<String, PersistedSpacePlacement>>,
    quota_windows: Mutex<HashMap<String, PersistedQuotaWindow>>,
    device_schedule_queue: Mutex<PersistedDeviceScheduleQueue>,
}

impl InMemoryStateStore {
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
        let clear_assignment = matches!(&status, JobLifecycle::Queued);
        if let Some(job) = self.jobs.write().await.get_mut(job_id) {
            job.status = status;
            if clear_assignment {
                job.node_id = None;
                job.slice_id = None;
                job.device_uuid = None;
            } else if node_id.is_some() {
                job.node_id = node_id;
            }
            if !clear_assignment && slice_id.is_some() {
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

    async fn assign_device_lease(
        &self,
        job_id: &str,
        node_id: String,
        slice_id: String,
        device_uuid: String,
        dispatch_mode: String,
    ) -> anyhow::Result<()> {
        let mut jobs = self.jobs.write().await;
        let job = jobs
            .get_mut(job_id)
            .ok_or_else(|| anyhow::anyhow!("job not found while assigning MIG lease"))?;
        job.status = JobLifecycle::Dispatched;
        job.node_id = Some(node_id);
        job.slice_id = Some(slice_id);
        job.device_uuid = Some(device_uuid);
        job.dispatch_mode = Some(dispatch_mode);
        Ok(())
    }

    async fn get_job_status(&self, job_id: &str) -> anyhow::Result<Option<PersistedJob>> {
        Ok(self.jobs.read().await.get(job_id).cloned())
    }

    async fn device_candidates_for(
        &self,
        size: &GpuSize,
        allow_degraded: bool,
        preferred_node_id: Option<&str>,
    ) -> anyhow::Result<Vec<SlotLease>> {
        let nodes = self.nodes.read().await;
        let mut candidates: Vec<(&NodeState, &MigDevice)> = nodes
            .values()
            .filter(|node| {
                if preferred_node_id.is_some_and(|preferred| preferred != node.node_id) {
                    return false;
                }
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
            .flat_map(|node| {
                node.mig_devices
                    .iter()
                    .filter(|device| {
                        device.gpu_size == format!("{size:?}").to_lowercase()
                            && !device.device_uuid.is_empty()
                            && device.slice_id.starts_with("slot/")
                    })
                    .map(move |device| (node, device))
            })
            .collect();
        candidates.sort_by(|(left_node, left_device), (right_node, right_device)| {
            Self::node_order_key(right_node, size)
                .cmp(&Self::node_order_key(left_node, size))
                .then_with(|| left_device.device_uuid.cmp(&right_device.device_uuid))
        });
        Ok(candidates
            .into_iter()
            .map(|(node, device)| SlotLease {
                node_id: node.node_id.clone(),
                slice_id: device.slice_id.clone(),
                device_uuid: device.device_uuid.clone(),
                execution_endpoint: node.execution_endpoint.clone(),
            })
            .collect())
    }

    async fn best_node_for(
        &self,
        job_id: &str,
        size: &GpuSize,
        allow_degraded: bool,
        preferred_node_id: Option<&str>,
    ) -> anyhow::Result<SlotLease> {
        let guard = self.nodes.read().await;
        let mut candidates: Vec<(&NodeState, &MigDevice)> = guard
            .values()
            .filter(|node| {
                if preferred_node_id.is_some_and(|preferred| preferred != node.node_id.as_str()) {
                    return false;
                }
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
            .flat_map(|node| {
                node.mig_devices
                    .iter()
                    .filter(|device| {
                        device.gpu_size == format!("{size:?}").to_lowercase()
                            && !device.device_uuid.is_empty()
                            && device.slice_id.starts_with("slot/")
                    })
                    .map(move |device| (node, device))
            })
            .collect();
        candidates.sort_by(|(left_node, left_device), (right_node, right_device)| {
            Self::node_order_key(right_node, size)
                .cmp(&Self::node_order_key(left_node, size))
                .then_with(|| left_device.device_uuid.cmp(&right_device.device_uuid))
        });

        let mut leases = self.leases.lock().await;
        if let Some(record) = leases.values().find(|lease| lease.job_id == job_id) {
            let node = guard
                .get(&record.node_id)
                .ok_or_else(|| anyhow::anyhow!("leased node disappeared from inventory"))?;
            return Ok(SlotLease {
                node_id: record.node_id.clone(),
                slice_id: record.slice_id.clone(),
                device_uuid: record.device_uuid.clone(),
                execution_endpoint: node.execution_endpoint.clone(),
            });
        }
        for (node, device) in candidates {
            if leases.contains_key(&device.device_uuid) {
                continue;
            }
            let record = DeviceLeaseRecord {
                job_id: job_id.to_string(),
                node_id: node.node_id.clone(),
                slice_id: device.slice_id.clone(),
                device_uuid: device.device_uuid.clone(),
            };
            leases.insert(device.device_uuid.clone(), record);
            return Ok(SlotLease {
                node_id: node.node_id.clone(),
                slice_id: device.slice_id.clone(),
                device_uuid: device.device_uuid.clone(),
                execution_endpoint: node.execution_endpoint.clone(),
            });
        }
        Err(anyhow::anyhow!(
            "no healthy node has an unleased MIG device for the requested size"
        ))
    }

    async fn release_job_lease(&self, job_id: &str) -> anyhow::Result<()> {
        self.leases
            .lock()
            .await
            .retain(|_, lease| lease.job_id != job_id);
        Ok(())
    }

    async fn release_device_lease(&self, job_id: &str, device_uuid: &str) -> anyhow::Result<()> {
        let mut leases = self.leases.lock().await;
        if let Some(lease) = leases.get(device_uuid) {
            if lease.job_id != job_id {
                anyhow::bail!(
                    "refusing to release MIG device {device_uuid} held by job {}",
                    lease.job_id
                );
            }
            leases.remove(device_uuid);
        }
        Ok(())
    }

    async fn reserve_gpu_grant(
        &self,
        scope_id: &str,
        tier: &str,
        grant: &PersistedGpuGrant,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        validate_gpu_grant_reservation(scope_id, tier, grant, now_secs)?;
        let mut windows = self.quota_windows.lock().await;
        let window = windows
            .entry(scope_id.to_string())
            .or_insert(PersistedQuotaWindow::new(scope_id, tier)?);
        if let Some(existing) = window.gpu_grants.get(&grant.token_hash) {
            return Ok((existing == grant).then(|| existing.clone()));
        }
        if !window.reserve(&grant.grant_id, tier, grant.reserved_quota_secs, now_secs)? {
            return Ok(None);
        }
        window
            .gpu_grants
            .insert(grant.token_hash.clone(), grant.clone());
        Ok(Some(grant.clone()))
    }

    async fn reserve_gpu_grant_with_lease(
        &self,
        scope_id: &str,
        tier: &str,
        grant: &PersistedGpuGrant,
        slot: &SlotLease,
        now_secs: f64,
    ) -> anyhow::Result<GpuGrantReservation> {
        validate_gpu_grant_reservation(scope_id, tier, grant, now_secs)?;
        if grant.node_id.as_deref() != Some(&slot.node_id)
            || grant.slice_id.as_deref() != Some(&slot.slice_id)
            || grant.device_uuid.as_deref() != Some(&slot.device_uuid)
        {
            anyhow::bail!("GPU grant assignment does not match the candidate lease");
        }

        let mut leases = self.leases.lock().await;
        let mut windows = self.quota_windows.lock().await;
        if let Some(existing) = leases.get(&slot.device_uuid) {
            if existing.job_id != grant.grant_id {
                return Ok(GpuGrantReservation::DeviceBusy);
            }
        }
        let window = windows
            .entry(scope_id.to_string())
            .or_insert(PersistedQuotaWindow::new(scope_id, tier)?);
        if let Some(existing) = window.gpu_grants.get(&grant.token_hash) {
            if existing != grant {
                return Ok(GpuGrantReservation::DeviceBusy);
            }
            return Ok(GpuGrantReservation::Reserved);
        }
        if !window.reserve(&grant.grant_id, tier, grant.reserved_quota_secs, now_secs)? {
            return Ok(GpuGrantReservation::QuotaExceeded);
        }
        window
            .gpu_grants
            .insert(grant.token_hash.clone(), grant.clone());
        leases.insert(
            slot.device_uuid.clone(),
            DeviceLeaseRecord {
                job_id: grant.grant_id.clone(),
                node_id: slot.node_id.clone(),
                slice_id: slot.slice_id.clone(),
                device_uuid: slot.device_uuid.clone(),
            },
        );
        Ok(GpuGrantReservation::Reserved)
    }

    async fn get_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        Ok(self
            .quota_windows
            .lock()
            .await
            .get(scope_id)
            .and_then(|window| window.gpu_grants.get(token_hash).cloned()))
    }

    async fn update_gpu_grant(
        &self,
        grant: &PersistedGpuGrant,
        expected_states: &[GpuGrantLifecycle],
    ) -> anyhow::Result<bool> {
        if !grant.quota_scope_id.is_empty() {
            let mut windows = self.quota_windows.lock().await;
            let Some(window) = windows.get_mut(&grant.quota_scope_id) else {
                return Ok(false);
            };
            let Some(current) = window.gpu_grants.get(&grant.token_hash) else {
                return Ok(false);
            };
            if current.grant_id != grant.grant_id
                || current.quota_scope_id != grant.quota_scope_id
                || !expected_states.contains(&current.state)
                || !valid_gpu_grant_update(current, grant)
            {
                return Ok(false);
            }
            window
                .gpu_grants
                .insert(grant.token_hash.clone(), grant.clone());
            return Ok(true);
        }
        Ok(false)
    }

    async fn settle_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        expected_states: &[GpuGrantLifecycle],
        charged_secs: u32,
        fail: bool,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        let mut windows = self.quota_windows.lock().await;
        let Some(window) = windows.get_mut(scope_id) else {
            return Ok(None);
        };
        let Some(current) = window.gpu_grants.get(token_hash).cloned() else {
            return Ok(None);
        };
        if current.grant_id != grant_id {
            return Ok(None);
        }
        if matches!(
            current.state,
            GpuGrantLifecycle::Released | GpuGrantLifecycle::Failed
        ) {
            return Ok(Some(current));
        }
        if !expected_states.contains(&current.state) {
            return Ok(None);
        }
        if !window.settle(grant_id, charged_secs, now_secs)? {
            return Ok(None);
        }
        let mut settled = current;
        settled.state = if fail {
            GpuGrantLifecycle::Failed
        } else {
            GpuGrantLifecycle::Released
        };
        settled.fail = fail;
        settled.released_at_secs = Some(now_secs);
        window
            .gpu_grants
            .insert(token_hash.to_string(), settled.clone());
        Ok(Some(settled))
    }

    async fn settle_gpu_grant_with_lease(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        device_uuid: Option<&str>,
        expected_states: &[GpuGrantLifecycle],
        charged_secs: u32,
        fail: bool,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        let mut leases = self.leases.lock().await;
        let mut windows = self.quota_windows.lock().await;
        let Some(window) = windows.get_mut(scope_id) else {
            return Ok(None);
        };
        let Some(current) = window.gpu_grants.get(token_hash).cloned() else {
            return Ok(None);
        };
        if current.grant_id != grant_id {
            return Ok(None);
        }
        let lease_uuid = device_uuid
            .map(str::to_owned)
            .or_else(|| current.device_uuid.clone());
        if let Some(uuid) = lease_uuid.as_deref() {
            if leases
                .get(uuid)
                .is_some_and(|record| record.job_id != grant_id)
            {
                anyhow::bail!("GPU device lease {uuid} is owned by a different grant");
            }
        }
        if matches!(
            current.state,
            GpuGrantLifecycle::Released | GpuGrantLifecycle::Failed
        ) {
            if let Some(uuid) = lease_uuid.as_deref() {
                leases.remove(uuid);
            }
            return Ok(Some(current));
        }
        if !expected_states.contains(&current.state)
            || !window.settle(grant_id, charged_secs, now_secs)?
        {
            return Ok(None);
        }
        let mut settled = current;
        settled.state = if fail {
            GpuGrantLifecycle::Failed
        } else {
            GpuGrantLifecycle::Released
        };
        settled.fail = fail;
        settled.released_at_secs = Some(now_secs);
        window
            .gpu_grants
            .insert(token_hash.to_string(), settled.clone());
        if let Some(uuid) = lease_uuid.as_deref() {
            leases.remove(uuid);
        }
        Ok(Some(settled))
    }

    async fn list_gpu_grants(&self) -> anyhow::Result<Vec<PersistedGpuGrant>> {
        let mut grants = HashMap::new();
        for window in self.quota_windows.lock().await.values() {
            grants.extend(
                window
                    .gpu_grants
                    .iter()
                    .map(|(token_hash, grant)| (token_hash.clone(), grant.clone())),
            );
        }
        Ok(grants.into_values().collect())
    }

    async fn enqueue_device_schedule_ticket(
        &self,
        ticket_id: &str,
        request: PersistedDeviceScheduleRequest,
        now_secs: f64,
        expires_at_secs: f64,
    ) -> anyhow::Result<PersistedDeviceScheduleTicket> {
        validate_device_schedule_ticket(ticket_id, &request, now_secs, expires_at_secs)?;
        let mut queue = self.device_schedule_queue.lock().await;
        prune_device_schedule_queue(&mut queue, now_secs);
        if let Some(existing) = queue
            .tickets
            .iter()
            .find(|ticket| ticket.ticket_id == ticket_id)
        {
            if existing.request != request {
                anyhow::bail!("Device API queue ticket id was reused with a different request");
            }
            return Ok(existing.clone());
        }
        queue.next_sequence = queue
            .next_sequence
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Device API queue sequence exhausted"))?;
        let ticket = PersistedDeviceScheduleTicket {
            ticket_id: ticket_id.to_string(),
            sequence: queue.next_sequence,
            request,
            status: DeviceScheduleTicketStatus::Queued,
            queued_at_secs: now_secs,
            expires_at_secs,
            processing_until_secs: None,
            failure: None,
            grant: None,
        };
        queue.tickets.push(ticket.clone());
        Ok(ticket)
    }

    async fn get_device_schedule_ticket(
        &self,
        ticket_id: &str,
    ) -> anyhow::Result<Option<PersistedDeviceScheduleTicket>> {
        Ok(self
            .device_schedule_queue
            .lock()
            .await
            .tickets
            .iter()
            .find(|ticket| ticket.ticket_id == ticket_id)
            .cloned())
    }

    async fn list_pending_device_schedule_tickets(
        &self,
        now_secs: f64,
        limit: usize,
    ) -> anyhow::Result<Vec<PersistedDeviceScheduleTicket>> {
        let mut queue = self.device_schedule_queue.lock().await;
        prune_device_schedule_queue(&mut queue, now_secs);
        let mut tickets = queue
            .tickets
            .iter()
            .filter(|ticket| {
                ticket.expires_at_secs > now_secs
                    && matches!(
                        ticket.status,
                        DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
                    )
            })
            .cloned()
            .collect::<Vec<_>>();
        tickets.sort_by_key(|ticket| ticket.sequence);
        tickets.truncate(limit);
        Ok(tickets)
    }

    async fn claim_next_device_schedule_ticket(
        &self,
        now_secs: f64,
        processing_until_secs: f64,
    ) -> anyhow::Result<Option<PersistedDeviceScheduleTicket>> {
        let mut queue = self.device_schedule_queue.lock().await;
        let Some(ticket) = queue
            .tickets
            .iter_mut()
            .filter(|ticket| {
                ticket.expires_at_secs > now_secs
                    && matches!(
                        ticket.status,
                        DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
                    )
            })
            .min_by_key(|ticket| ticket.sequence)
        else {
            return Ok(None);
        };
        if ticket.status == DeviceScheduleTicketStatus::Processing
            && ticket
                .processing_until_secs
                .is_some_and(|until| until > now_secs)
        {
            return Ok(None);
        }
        ticket.status = DeviceScheduleTicketStatus::Processing;
        ticket.processing_until_secs = Some(processing_until_secs);
        Ok(Some(ticket.clone()))
    }

    async fn requeue_device_schedule_ticket(&self, ticket_id: &str) -> anyhow::Result<bool> {
        let mut queue = self.device_schedule_queue.lock().await;
        let Some(ticket) = queue
            .tickets
            .iter_mut()
            .find(|ticket| ticket.ticket_id == ticket_id)
        else {
            return Ok(false);
        };
        if ticket.status != DeviceScheduleTicketStatus::Processing {
            return Ok(false);
        }
        ticket.status = DeviceScheduleTicketStatus::Queued;
        ticket.processing_until_secs = None;
        Ok(true)
    }

    async fn complete_device_schedule_ticket(
        &self,
        ticket_id: &str,
        grant: PersistedGpuGrant,
    ) -> anyhow::Result<bool> {
        let mut queue = self.device_schedule_queue.lock().await;
        let Some(ticket) = queue
            .tickets
            .iter_mut()
            .find(|ticket| ticket.ticket_id == ticket_id)
        else {
            return Ok(false);
        };
        if ticket.status == DeviceScheduleTicketStatus::Succeeded {
            return Ok(ticket.grant.as_ref() == Some(&grant));
        }
        if !matches!(
            ticket.status,
            DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
        ) {
            return Ok(false);
        }
        ticket.status = DeviceScheduleTicketStatus::Succeeded;
        ticket.processing_until_secs = None;
        ticket.failure = None;
        ticket.grant = Some(grant);
        Ok(true)
    }

    async fn fail_device_schedule_ticket(
        &self,
        ticket_id: &str,
        failure: String,
    ) -> anyhow::Result<bool> {
        let mut queue = self.device_schedule_queue.lock().await;
        let Some(ticket) = queue
            .tickets
            .iter_mut()
            .find(|ticket| ticket.ticket_id == ticket_id)
        else {
            return Ok(false);
        };
        if !matches!(
            ticket.status,
            DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
        ) {
            return Ok(ticket.status == DeviceScheduleTicketStatus::Failed);
        }
        ticket.status = DeviceScheduleTicketStatus::Failed;
        ticket.processing_until_secs = None;
        ticket.failure = Some(failure);
        Ok(true)
    }

    async fn device_schedule_queue_depth(&self, now_secs: f64) -> anyhow::Result<u64> {
        let mut queue = self.device_schedule_queue.lock().await;
        prune_device_schedule_queue(&mut queue, now_secs);
        Ok(queue
            .tickets
            .iter()
            .filter(|ticket| {
                matches!(
                    ticket.status,
                    DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
                ) && ticket.expires_at_secs > now_secs
            })
            .count() as u64)
    }

    async fn get_space_placement(
        &self,
        space_id: &str,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>> {
        Ok(self.space_placements.lock().await.get(space_id).cloned())
    }

    async fn claim_space_placement(
        &self,
        space_id: &str,
        revision: u64,
        node_id: &str,
        execution_endpoint: &str,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>> {
        validate_space_placement_request(
            space_id,
            revision,
            node_id,
            execution_endpoint,
            now_secs,
        )?;
        let mut placements = self.space_placements.lock().await;
        if let Some(existing) = placements.get(space_id) {
            if existing.state != SpacePlacementState::Stopped {
                return Ok((existing.revision == revision).then(|| existing.clone()));
            }
        }
        let epoch = placements
            .get(space_id)
            .map(|placement| {
                placement
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("Space placement epoch exhausted"))
            })
            .transpose()?
            .unwrap_or(1);
        let placement = PersistedSpacePlacement {
            space_id: space_id.into(),
            revision,
            epoch,
            node_id: node_id.into(),
            execution_endpoint: execution_endpoint.into(),
            state: SpacePlacementState::Starting,
            created_at_secs: now_secs,
            updated_at_secs: now_secs,
        };
        placements.insert(space_id.into(), placement.clone());
        Ok(Some(placement))
    }

    async fn transition_space_placement(
        &self,
        expected: &PersistedSpacePlacement,
        state: SpacePlacementState,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>> {
        if !now_secs.is_finite() {
            anyhow::bail!("Space placement timestamp must be finite");
        }
        let mut placements = self.space_placements.lock().await;
        let Some(current) = placements.get(&expected.space_id) else {
            return Ok(None);
        };
        if current.space_id == expected.space_id
            && current.revision == expected.revision
            && current.epoch == expected.epoch
            && current.node_id == expected.node_id
            && current.state == expected.state
            && valid_space_placement_transition(current.state, state)
        {
            let mut updated = current.clone();
            updated.state = state;
            updated.updated_at_secs = now_secs;
            placements.insert(expected.space_id.clone(), updated.clone());
            return Ok(Some(updated));
        }
        if current.space_id == expected.space_id
            && current.revision == expected.revision
            && current.epoch == expected.epoch
            && current.node_id == expected.node_id
            && current.state == state
        {
            return Ok(Some(current.clone()));
        }
        Ok(None)
    }

    async fn reserve_quota(
        &self,
        scope_id: &str,
        reservation_id: &str,
        tier: &str,
        amount_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedQuotaWindow>> {
        let mut windows = self.quota_windows.lock().await;
        if !windows.contains_key(scope_id) {
            windows.insert(
                scope_id.to_string(),
                PersistedQuotaWindow::new(scope_id, tier)?,
            );
        }
        let window = windows
            .get_mut(scope_id)
            .expect("quota account inserted above");
        if window.reserve(reservation_id, tier, amount_secs, now_secs)? {
            Ok(Some(window.clone()))
        } else {
            Ok(None)
        }
    }

    async fn settle_quota(
        &self,
        scope_id: &str,
        reservation_id: &str,
        charged_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<bool> {
        let mut windows = self.quota_windows.lock().await;
        let Some(window) = windows.get_mut(scope_id) else {
            return Ok(false);
        };
        window.settle(reservation_id, charged_secs, now_secs)
    }

    async fn get_quota_window(
        &self,
        scope_id: &str,
    ) -> anyhow::Result<Option<PersistedQuotaWindow>> {
        Ok(self.quota_windows.lock().await.get(scope_id).cloned())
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
    transaction_client: Arc<TransactionClient>,
    prefix: String,
}

impl TiKVStateStore {
    // ✅ P0-2: TiKV Timeout and Retry Constants
    const OPERATION_TIMEOUT_SECS: u64 = 5;
    const MAX_RETRIES: u32 = 3;
    const INITIAL_BACKOFF_MS: u64 = 50;
    const MAX_BACKOFF_MS: u64 = 5000;

    pub async fn connect(pd_endpoints: Vec<String>, prefix: String) -> anyhow::Result<Self> {
        let transaction_client = TransactionClient::new(pd_endpoints.clone()).await?;
        let client = RawClient::new(pd_endpoints).await?;
        Ok(Self {
            client: Arc::new(client),
            transaction_client: Arc::new(transaction_client),
            prefix,
        })
    }

    fn node_key(&self, node_id: &str) -> String {
        format!("{}:nodes:{}", self.prefix, node_id)
    }

    fn job_key(&self, job_id: &str) -> String {
        format!("{}:jobs:{}", self.prefix, job_id)
    }

    fn device_lease_key(&self, device_uuid: &str) -> String {
        format!("{}:leases:devices:{}", self.prefix, device_uuid)
    }

    fn gpu_grant_prefix(&self) -> String {
        format!("{}:leases:gpu-grants:", self.prefix)
    }

    fn gpu_grant_key(&self, token_hash: &str) -> String {
        format!("{}{}", self.gpu_grant_prefix(), token_hash)
    }

    fn space_placement_key(&self, space_id: &str) -> String {
        format!("{}:spaces:placements:{}", self.prefix, space_id)
    }

    fn quota_prefix(&self) -> String {
        format!("{}:quotas:", self.prefix)
    }

    fn quota_key(&self, scope_id: &str) -> String {
        format!("{}{scope_id}", self.quota_prefix())
    }

    fn device_schedule_queue_key(&self) -> String {
        format!("{}:queues:device-schedule", self.prefix)
    }

    async fn mutate_device_schedule_queue<T, F>(&self, mut update: F) -> anyhow::Result<T>
    where
        F: FnMut(&mut PersistedDeviceScheduleQueue) -> anyhow::Result<(T, bool)>,
    {
        let key = self.device_schedule_queue_key();
        for _ in 0..Self::MAX_RETRIES {
            let current = self.client.get(key.clone()).await?;
            let mut queue = current
                .as_deref()
                .map(serde_json::from_slice::<PersistedDeviceScheduleQueue>)
                .transpose()?
                .unwrap_or_default();
            let (result, changed) = update(&mut queue)?;
            if !changed {
                return Ok(result);
            }
            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(key.clone(), current, serde_json::to_vec(&queue)?),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out updating Device API queue"))?
            .map_err(|error| anyhow::anyhow!("failed to update Device API queue: {error}"))?
            .1;
            if swapped {
                return Ok(result);
            }
        }
        anyhow::bail!(
            "Device API queue changed concurrently after {} attempts",
            Self::MAX_RETRIES
        )
    }

    async fn try_reserve_device(
        &self,
        job_id: &str,
        node: &NodeState,
        device: &MigDevice,
    ) -> anyhow::Result<bool> {
        let key = self.device_lease_key(&device.device_uuid);
        let record = DeviceLeaseRecord {
            job_id: job_id.to_string(),
            node_id: node.node_id.clone(),
            slice_id: device.slice_id.clone(),
            device_uuid: device.device_uuid.clone(),
        };
        let value = serde_json::to_vec(&record)?;
        let current = self.client.get(key.clone()).await?;
        if let Some(bytes) = current.as_deref().filter(|bytes| !bytes.is_empty()) {
            let existing: DeviceLeaseRecord = serde_json::from_slice(bytes).map_err(|error| {
                anyhow::anyhow!(
                    "invalid persisted lease for MIG device {}: {error}",
                    device.device_uuid
                )
            })?;
            if existing.job_id == job_id {
                return Ok(
                    existing.device_uuid == device.device_uuid && existing.node_id == node.node_id
                );
            }
            return Ok(false);
        }

        let atomic_client = self.client.with_atomic_for_cas();
        let cas_result = tokio::time::timeout(
            std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
            atomic_client.compare_and_swap(key.clone(), current, value.clone()),
        )
        .await;
        match cas_result {
            Ok(Ok((previous, swapped))) => {
                if swapped || previous.as_deref() == Some(value.as_slice()) {
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Ok(Err(error)) => {
                let observed = self.client.get(key).await?;
                if observed.as_deref() == Some(value.as_slice()) {
                    Ok(true)
                } else {
                    Err(anyhow::anyhow!(
                        "failed to reserve MIG device {}: {error}",
                        device.device_uuid
                    ))
                }
            }
            Err(_) => {
                let observed = self.client.get(key).await?;
                if observed.as_deref() == Some(value.as_slice()) {
                    Ok(true)
                } else {
                    Err(anyhow::anyhow!(
                        "timed out reserving MIG device {}",
                        device.device_uuid
                    ))
                }
            }
        }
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
        let clear_assignment = matches!(&status, JobLifecycle::Queued);
        let node_id = node_id.clone();
        let slice_id = slice_id.clone();
        let dispatch_mode = dispatch_mode.clone();

        // P0-2: use the retry wrapper for read-modify-write flows.
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let key = key.clone();
            let status = status.clone();
            let clear_assignment = clear_assignment;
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
                    if clear_assignment {
                        job.node_id = None;
                        job.slice_id = None;
                        job.device_uuid = None;
                    } else if let Some(nid) = node_id {
                        job.node_id = Some(nid);
                    }
                    if !clear_assignment {
                        if let Some(sid) = slice_id {
                            job.slice_id = Some(sid);
                        }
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

    async fn assign_device_lease(
        &self,
        job_id: &str,
        node_id: String,
        slice_id: String,
        device_uuid: String,
        dispatch_mode: String,
    ) -> anyhow::Result<()> {
        let key = self.job_key(job_id);
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let key = key.clone();
            let node_id = node_id.clone();
            let slice_id = slice_id.clone();
            let device_uuid = device_uuid.clone();
            let dispatch_mode = dispatch_mode.clone();
            async move {
                let Some(data) = client
                    .get(key.clone())
                    .await
                    .map_err(|error| anyhow::anyhow!("TiKV get failed: {error}"))?
                else {
                    anyhow::bail!("job {job_id} not found while assigning MIG lease");
                };
                let mut job: PersistedJob = serde_json::from_slice(&data)?;
                job.status = JobLifecycle::Dispatched;
                job.node_id = Some(node_id);
                job.slice_id = Some(slice_id);
                job.device_uuid = Some(device_uuid);
                job.dispatch_mode = Some(dispatch_mode);
                client
                    .put(key, serde_json::to_vec(&job)?)
                    .await
                    .map_err(|error| anyhow::anyhow!("TiKV put failed: {error}"))
            }
        })
        .await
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

    async fn device_candidates_for(
        &self,
        size: &GpuSize,
        allow_degraded: bool,
        preferred_node_id: Option<&str>,
    ) -> anyhow::Result<Vec<SlotLease>> {
        let prefix = format!("{}:nodes:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 10_000).await?;
        let mut nodes = Vec::new();
        for kv in kvs {
            if let Ok(heartbeat) = serde_json::from_slice::<NodeHeartbeat>(kv.value()) {
                nodes.push(NodeState::from(heartbeat));
            }
        }
        let requested_size = format!("{size:?}").to_lowercase();
        let mut candidates: Vec<(&NodeState, &MigDevice)> = nodes
            .iter()
            .filter(|node| {
                if preferred_node_id.is_some_and(|preferred| preferred != node.node_id.as_str()) {
                    return false;
                }
                if !node.is_healthy {
                    return false;
                }
                match InMemoryStateStore::health_for(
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
            .flat_map(|node| {
                node.mig_devices
                    .iter()
                    .filter(|device| {
                        device.gpu_size == requested_size
                            && !device.device_uuid.is_empty()
                            && device.slice_id.starts_with("slot/")
                    })
                    .map(move |device| (node, device))
            })
            .collect();
        candidates.sort_by(|(left_node, left_device), (right_node, right_device)| {
            InMemoryStateStore::node_order_key(right_node, size)
                .cmp(&InMemoryStateStore::node_order_key(left_node, size))
                .then_with(|| left_device.device_uuid.cmp(&right_device.device_uuid))
        });
        Ok(candidates
            .into_iter()
            .map(|(node, device)| SlotLease {
                node_id: node.node_id.clone(),
                slice_id: device.slice_id.clone(),
                device_uuid: device.device_uuid.clone(),
                execution_endpoint: node.execution_endpoint.clone(),
            })
            .collect())
    }

    async fn best_node_for(
        &self,
        job_id: &str,
        size: &GpuSize,
        allow_degraded: bool,
        preferred_node_id: Option<&str>,
    ) -> anyhow::Result<SlotLease> {
        let prefix = format!("{}:nodes:", self.prefix);
        let kvs = self.client.scan(prefix.clone().., 10_000).await?;
        let mut nodes = Vec::new();
        for kv in kvs {
            if let Ok(heartbeat) = serde_json::from_slice::<NodeHeartbeat>(kv.value()) {
                nodes.push(NodeState::from(heartbeat));
            }
        }
        let requested_size = format!("{size:?}").to_lowercase();
        let mut candidates: Vec<(&NodeState, &MigDevice)> = nodes
            .iter()
            .filter(|node| {
                if preferred_node_id.is_some_and(|preferred| preferred != node.node_id.as_str()) {
                    return false;
                }
                if !node.is_healthy {
                    return false;
                }
                match InMemoryStateStore::health_for(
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
            .flat_map(|node| {
                node.mig_devices
                    .iter()
                    .filter(|device| {
                        device.gpu_size == requested_size
                            && !device.device_uuid.is_empty()
                            && device.slice_id.starts_with("slot/")
                    })
                    .map(move |device| (node, device))
            })
            .collect();
        candidates.sort_by(|(left_node, left_device), (right_node, right_device)| {
            InMemoryStateStore::node_order_key(right_node, size)
                .cmp(&InMemoryStateStore::node_order_key(left_node, size))
                .then_with(|| left_device.device_uuid.cmp(&right_device.device_uuid))
        });

        for (node, device) in candidates {
            if self.try_reserve_device(job_id, node, device).await? {
                return Ok(SlotLease {
                    node_id: node.node_id.clone(),
                    slice_id: device.slice_id.clone(),
                    device_uuid: device.device_uuid.clone(),
                    execution_endpoint: node.execution_endpoint.clone(),
                });
            }
        }
        Err(anyhow::anyhow!(
            "no healthy node has an unleased MIG device for the requested size"
        ))
    }

    async fn release_job_lease(&self, job_id: &str) -> anyhow::Result<()> {
        let Some(job) = self.get_job_status(job_id).await? else {
            return Ok(());
        };
        let legacy_device_uuid = job
            .slice_id
            .as_deref()
            .and_then(|slice_id| slice_id.strip_prefix("mig/"));
        let Some(device_uuid) = job.device_uuid.as_deref().or(legacy_device_uuid) else {
            return Ok(());
        };
        self.release_device_lease(job_id, device_uuid).await
    }

    async fn release_device_lease(&self, job_id: &str, device_uuid: &str) -> anyhow::Result<()> {
        let key = self.device_lease_key(device_uuid);
        let Some(current) = self.client.get(key.clone()).await? else {
            return Ok(());
        };
        if current.is_empty() {
            return Ok(());
        }
        let record: DeviceLeaseRecord = serde_json::from_slice(&current)?;
        if record.job_id != job_id {
            anyhow::bail!(
                "refusing to release MIG device {} held by job {}",
                device_uuid,
                record.job_id
            );
        }
        let atomic_client = self.client.with_atomic_for_cas();
        match tokio::time::timeout(
            std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
            atomic_client.compare_and_swap(key.clone(), Some(current), Vec::<u8>::new()),
        )
        .await
        {
            Ok(Ok((previous, swapped)))
                if swapped || previous.as_deref().is_some_and(|value| value.is_empty()) =>
            {
                Ok(())
            }
            Ok(Ok(_)) => anyhow::bail!("MIG lease changed while releasing job {job_id}"),
            Ok(Err(error)) => Err(anyhow::anyhow!(
                "failed to release MIG lease for job {job_id}: {error}"
            )),
            Err(_) => {
                let observed = self.client.get(self.device_lease_key(device_uuid)).await?;
                if observed.as_deref().is_some_and(|value| value.is_empty()) {
                    Ok(())
                } else {
                    anyhow::bail!("timed out releasing MIG lease for job {job_id}")
                }
            }
        }
    }

    async fn reserve_gpu_grant(
        &self,
        scope_id: &str,
        tier: &str,
        grant: &PersistedGpuGrant,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        validate_gpu_grant_reservation(scope_id, tier, grant, now_secs)?;
        let key = self.quota_key(scope_id);
        for _ in 0..Self::MAX_RETRIES {
            let current = self.client.get(key.clone()).await?;
            let mut window = match current.as_deref() {
                Some(value) => serde_json::from_slice(value)?,
                None => PersistedQuotaWindow::new(scope_id, tier)?,
            };
            if let Some(existing) = window.gpu_grants.get(&grant.token_hash) {
                return Ok((existing == grant).then(|| existing.clone()));
            }
            if self
                .client
                .get(self.gpu_grant_key(&grant.token_hash))
                .await?
                .is_some()
            {
                return Ok(None);
            }
            if !window.reserve(&grant.grant_id, tier, grant.reserved_quota_secs, now_secs)? {
                return Ok(None);
            }
            window
                .gpu_grants
                .insert(grant.token_hash.clone(), grant.clone());
            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(key.clone(), current, serde_json::to_vec(&window)?),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out reserving GPU grant quota"))?
            .map_err(|error| anyhow::anyhow!("failed to reserve GPU grant quota: {error}"))?
            .1;
            if swapped {
                return Ok(Some(grant.clone()));
            }
        }
        anyhow::bail!(
            "quota account {scope_id} changed concurrently after {} CAS attempts",
            Self::MAX_RETRIES
        )
    }

    async fn reserve_gpu_grant_with_lease(
        &self,
        scope_id: &str,
        tier: &str,
        grant: &PersistedGpuGrant,
        slot: &SlotLease,
        now_secs: f64,
    ) -> anyhow::Result<GpuGrantReservation> {
        validate_gpu_grant_reservation(scope_id, tier, grant, now_secs)?;
        if grant.node_id.as_deref() != Some(slot.node_id.as_str())
            || grant.slice_id.as_deref() != Some(slot.slice_id.as_str())
            || grant.device_uuid.as_deref() != Some(slot.device_uuid.as_str())
        {
            anyhow::bail!("GPU grant assignment does not match the candidate lease");
        }
        let quota_key = self.quota_key(scope_id);
        let lease_key = self.device_lease_key(&slot.device_uuid);
        for _ in 0..Self::MAX_RETRIES {
            let mut txn = self.transaction_client.begin_optimistic().await?;
            let quota_bytes = txn.get(quota_key.clone()).await?;
            let lease_bytes = txn.get(lease_key.clone()).await?;
            let existing_lease = lease_bytes
                .as_deref()
                .filter(|bytes| !bytes.is_empty())
                .map(serde_json::from_slice::<DeviceLeaseRecord>)
                .transpose()?;
            if existing_lease
                .as_ref()
                .is_some_and(|lease| lease.job_id != grant.grant_id)
            {
                return Ok(GpuGrantReservation::DeviceBusy);
            }

            let mut window = quota_bytes
                .as_deref()
                .map(serde_json::from_slice::<PersistedQuotaWindow>)
                .transpose()?
                .unwrap_or(PersistedQuotaWindow::new(scope_id, tier)?);
            if let Some(existing) = window.gpu_grants.get(&grant.token_hash) {
                if existing != grant {
                    return Ok(GpuGrantReservation::DeviceBusy);
                }
            } else if !window.reserve(&grant.grant_id, tier, grant.reserved_quota_secs, now_secs)? {
                return Ok(GpuGrantReservation::QuotaExceeded);
            } else {
                window
                    .gpu_grants
                    .insert(grant.token_hash.clone(), grant.clone());
            }

            let lease_record = DeviceLeaseRecord {
                job_id: grant.grant_id.clone(),
                node_id: slot.node_id.clone(),
                slice_id: slot.slice_id.clone(),
                device_uuid: slot.device_uuid.clone(),
            };
            txn.put(lease_key.clone(), serde_json::to_vec(&lease_record)?)
                .await?;
            txn.put(quota_key.clone(), serde_json::to_vec(&window)?)
                .await?;
            match txn.commit().await {
                Ok(_) => return Ok(GpuGrantReservation::Reserved),
                Err(error) => {
                    tracing::debug!(
                        grant_id = %grant.grant_id,
                        error = %error,
                        "atomic GPU grant reservation conflicted; retrying"
                    );
                }
            }
        }
        anyhow::bail!("atomic GPU grant reservation conflicted after retries")
    }

    async fn get_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        let account_key = self.quota_key(scope_id);
        let grant_key = self.gpu_grant_key(token_hash);
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let account_key = account_key.clone();
            let grant_key = grant_key.clone();
            async move {
                if let Some(value) = client
                    .get(account_key)
                    .await
                    .map_err(|error| anyhow::anyhow!("TiKV quota account read failed: {error}"))?
                {
                    let window: PersistedQuotaWindow = serde_json::from_slice(&value)?;
                    if let Some(grant) = window.gpu_grants.get(token_hash) {
                        return Ok(Some(grant.clone()));
                    }
                }
                match client.get(grant_key).await.map_err(|error| {
                    anyhow::anyhow!("TiKV legacy GPU grant read failed: {error}")
                })? {
                    Some(value) => Ok(Some(serde_json::from_slice(&value)?)),
                    None => Ok(None),
                }
            }
        })
        .await
    }

    async fn update_gpu_grant(
        &self,
        grant: &PersistedGpuGrant,
        expected_states: &[GpuGrantLifecycle],
    ) -> anyhow::Result<bool> {
        if !grant.quota_scope_id.is_empty() {
            let key = self.quota_key(&grant.quota_scope_id);
            for _ in 0..Self::MAX_RETRIES {
                let Some(current) = self.client.get(key.clone()).await? else {
                    return Ok(false);
                };
                let mut window: PersistedQuotaWindow = serde_json::from_slice(&current)?;
                let Some(persisted) = window.gpu_grants.get(&grant.token_hash) else {
                    break;
                };
                if persisted.grant_id != grant.grant_id
                    || persisted.quota_scope_id != grant.quota_scope_id
                    || !expected_states.contains(&persisted.state)
                    || !valid_gpu_grant_update(persisted, grant)
                {
                    return Ok(false);
                }
                window
                    .gpu_grants
                    .insert(grant.token_hash.clone(), grant.clone());
                let atomic_client = self.client.with_atomic_for_cas();
                let swapped = tokio::time::timeout(
                    std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                    atomic_client.compare_and_swap(
                        key.clone(),
                        Some(current),
                        serde_json::to_vec(&window)?,
                    ),
                )
                .await
                .map_err(|_| anyhow::anyhow!("timed out updating GPU grant"))?
                .map_err(|error| anyhow::anyhow!("failed to update GPU grant: {error}"))?
                .1;
                if swapped {
                    return Ok(true);
                }
            }
        }
        let key = self.gpu_grant_key(&grant.token_hash);
        let replacement = serde_json::to_vec(grant)?;
        for _ in 0..Self::MAX_RETRIES {
            let Some(current) = self
                .client
                .get(key.clone())
                .await
                .map_err(|error| anyhow::anyhow!("TiKV GPU grant read failed: {error}"))?
            else {
                return Ok(false);
            };
            let persisted: PersistedGpuGrant = serde_json::from_slice(&current)?;
            if persisted.grant_id != grant.grant_id || !expected_states.contains(&persisted.state) {
                return Ok(false);
            }

            let atomic_client = self.client.with_atomic_for_cas();
            let result = tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(key.clone(), Some(current), replacement.clone()),
            )
            .await;
            match result {
                Ok(Ok((_, true))) => return Ok(true),
                Ok(Ok((_, false))) => continue,
                Ok(Err(error)) => {
                    tracing::warn!(grant_id = %grant.grant_id, error = %error, "GPU grant CAS failed; retrying");
                }
                Err(_) => {
                    tracing::warn!(grant_id = %grant.grant_id, "GPU grant CAS timed out; retrying");
                }
            }
        }
        anyhow::bail!(
            "GPU grant {} changed concurrently after {} CAS attempts",
            grant.grant_id,
            Self::MAX_RETRIES
        )
    }

    async fn settle_gpu_grant(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        expected_states: &[GpuGrantLifecycle],
        charged_secs: u32,
        fail: bool,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        if !now_secs.is_finite() {
            anyhow::bail!("GPU grant settlement timestamp must be finite");
        }
        let key = self.quota_key(scope_id);
        for _ in 0..Self::MAX_RETRIES {
            let Some(current) = self.client.get(key.clone()).await? else {
                return Ok(None);
            };
            let mut window: PersistedQuotaWindow = serde_json::from_slice(&current)?;
            let Some(existing) = window.gpu_grants.get(token_hash).cloned() else {
                return Ok(None);
            };
            if existing.grant_id != grant_id {
                return Ok(None);
            }
            if matches!(
                existing.state,
                GpuGrantLifecycle::Released | GpuGrantLifecycle::Failed
            ) {
                return Ok(Some(existing));
            }
            if !expected_states.contains(&existing.state)
                || !window.settle(grant_id, charged_secs, now_secs)?
            {
                return Ok(None);
            }
            let mut settled = existing;
            settled.state = if fail {
                GpuGrantLifecycle::Failed
            } else {
                GpuGrantLifecycle::Released
            };
            settled.fail = fail;
            settled.released_at_secs = Some(now_secs);
            window
                .gpu_grants
                .insert(token_hash.to_string(), settled.clone());
            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(
                    key.clone(),
                    Some(current),
                    serde_json::to_vec(&window)?,
                ),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out settling GPU grant"))?
            .map_err(|error| anyhow::anyhow!("failed to settle GPU grant: {error}"))?
            .1;
            if swapped {
                return Ok(Some(settled));
            }
        }
        anyhow::bail!("quota account {scope_id} changed concurrently while settling GPU grant")
    }

    async fn settle_gpu_grant_with_lease(
        &self,
        scope_id: &str,
        token_hash: &str,
        grant_id: &str,
        device_uuid: Option<&str>,
        expected_states: &[GpuGrantLifecycle],
        charged_secs: u32,
        fail: bool,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedGpuGrant>> {
        if !now_secs.is_finite() {
            anyhow::bail!("GPU grant settlement timestamp must be finite");
        }
        let quota_key = self.quota_key(scope_id);
        for _ in 0..Self::MAX_RETRIES {
            let mut txn = self.transaction_client.begin_optimistic().await?;
            let Some(quota_bytes) = txn.get(quota_key.clone()).await? else {
                return Ok(None);
            };
            let mut window: PersistedQuotaWindow = serde_json::from_slice(&quota_bytes)?;
            let Some(current) = window.gpu_grants.get(token_hash).cloned() else {
                return Ok(None);
            };
            if current.grant_id != grant_id {
                return Ok(None);
            }
            let lease_uuid = device_uuid
                .map(str::to_owned)
                .or_else(|| current.device_uuid.clone());
            let lease_key = lease_uuid
                .as_deref()
                .map(|uuid| self.device_lease_key(uuid));
            let lease_bytes = match &lease_key {
                Some(key) => txn.get(key.clone()).await?,
                None => None,
            };
            if let Some(bytes) = lease_bytes.as_deref().filter(|bytes| !bytes.is_empty()) {
                let lease: DeviceLeaseRecord = serde_json::from_slice(bytes)?;
                if lease.job_id != grant_id
                    || lease.device_uuid != lease_uuid.as_deref().unwrap_or_default()
                {
                    anyhow::bail!("GPU device lease is owned by a different grant");
                }
            }

            let terminal = matches!(
                current.state,
                GpuGrantLifecycle::Released | GpuGrantLifecycle::Failed
            );
            let settled = if terminal {
                current
            } else {
                if !expected_states.contains(&current.state)
                    || !window.settle(grant_id, charged_secs, now_secs)?
                {
                    return Ok(None);
                }
                let mut settled = current;
                settled.state = if fail {
                    GpuGrantLifecycle::Failed
                } else {
                    GpuGrantLifecycle::Released
                };
                settled.fail = fail;
                settled.released_at_secs = Some(now_secs);
                window
                    .gpu_grants
                    .insert(token_hash.to_string(), settled.clone());
                settled
            };

            if terminal && lease_bytes.as_deref().is_none_or(|bytes| bytes.is_empty()) {
                return Ok(Some(settled));
            }
            txn.put(quota_key.clone(), serde_json::to_vec(&window)?)
                .await?;
            if let Some(key) = lease_key {
                if lease_bytes
                    .as_deref()
                    .is_some_and(|bytes| !bytes.is_empty())
                {
                    txn.delete(key).await?;
                }
            }
            match txn.commit().await {
                Ok(_) => return Ok(Some(settled)),
                Err(error) => tracing::debug!(
                    grant_id = %grant_id,
                    error = %error,
                    "atomic GPU grant settlement conflicted; retrying"
                ),
            }
        }
        anyhow::bail!("atomic GPU grant settlement conflicted after retries")
    }

    async fn list_gpu_grants(&self) -> anyhow::Result<Vec<PersistedGpuGrant>> {
        let mut grants = HashMap::new();
        let legacy_prefix = self.gpu_grant_prefix();
        let legacy_items = self.client.scan(legacy_prefix.clone().., 10_000).await?;
        for item in legacy_items {
            let key: &[u8] = item.key().into();
            if key.starts_with(legacy_prefix.as_bytes()) {
                let grant: PersistedGpuGrant = serde_json::from_slice(item.value())?;
                grants.insert(grant.token_hash.clone(), grant);
            }
        }

        let quota_prefix = self.quota_prefix();
        let quota_items = self.client.scan(quota_prefix.clone().., 10_000).await?;
        for item in quota_items {
            let key: &[u8] = item.key().into();
            if key.starts_with(quota_prefix.as_bytes()) {
                let window: PersistedQuotaWindow = serde_json::from_slice(item.value())?;
                grants.extend(window.gpu_grants);
            }
        }
        Ok(grants.into_values().collect())
    }

    async fn enqueue_device_schedule_ticket(
        &self,
        ticket_id: &str,
        request: PersistedDeviceScheduleRequest,
        now_secs: f64,
        expires_at_secs: f64,
    ) -> anyhow::Result<PersistedDeviceScheduleTicket> {
        validate_device_schedule_ticket(ticket_id, &request, now_secs, expires_at_secs)?;
        let ticket_id = ticket_id.to_string();
        self.mutate_device_schedule_queue(|queue| {
            prune_device_schedule_queue(queue, now_secs);
            if let Some(existing) = queue
                .tickets
                .iter()
                .find(|ticket| ticket.ticket_id == ticket_id)
            {
                if existing.request != request {
                    anyhow::bail!("Device API queue ticket id was reused with a different request");
                }
                return Ok((existing.clone(), false));
            }
            queue.next_sequence = queue
                .next_sequence
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Device API queue sequence exhausted"))?;
            let ticket = PersistedDeviceScheduleTicket {
                ticket_id: ticket_id.clone(),
                sequence: queue.next_sequence,
                request: request.clone(),
                status: DeviceScheduleTicketStatus::Queued,
                queued_at_secs: now_secs,
                expires_at_secs,
                processing_until_secs: None,
                failure: None,
                grant: None,
            };
            queue.tickets.push(ticket.clone());
            Ok((ticket, true))
        })
        .await
    }

    async fn get_device_schedule_ticket(
        &self,
        ticket_id: &str,
    ) -> anyhow::Result<Option<PersistedDeviceScheduleTicket>> {
        let Some(value) = self.client.get(self.device_schedule_queue_key()).await? else {
            return Ok(None);
        };
        let queue: PersistedDeviceScheduleQueue = serde_json::from_slice(&value)?;
        Ok(queue
            .tickets
            .into_iter()
            .find(|ticket| ticket.ticket_id == ticket_id))
    }

    async fn list_pending_device_schedule_tickets(
        &self,
        now_secs: f64,
        limit: usize,
    ) -> anyhow::Result<Vec<PersistedDeviceScheduleTicket>> {
        let Some(value) = self.client.get(self.device_schedule_queue_key()).await? else {
            return Ok(Vec::new());
        };
        let mut queue: PersistedDeviceScheduleQueue = serde_json::from_slice(&value)?;
        prune_device_schedule_queue(&mut queue, now_secs);
        let mut tickets = queue
            .tickets
            .into_iter()
            .filter(|ticket| {
                ticket.expires_at_secs > now_secs
                    && matches!(
                        ticket.status,
                        DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
                    )
            })
            .collect::<Vec<_>>();
        tickets.sort_by_key(|ticket| ticket.sequence);
        tickets.truncate(limit);
        Ok(tickets)
    }

    async fn claim_next_device_schedule_ticket(
        &self,
        now_secs: f64,
        processing_until_secs: f64,
    ) -> anyhow::Result<Option<PersistedDeviceScheduleTicket>> {
        self.mutate_device_schedule_queue(|queue| {
            let Some(ticket) = queue
                .tickets
                .iter_mut()
                .filter(|ticket| {
                    ticket.expires_at_secs > now_secs
                        && matches!(
                            ticket.status,
                            DeviceScheduleTicketStatus::Queued
                                | DeviceScheduleTicketStatus::Processing
                        )
                })
                .min_by_key(|ticket| ticket.sequence)
            else {
                return Ok((None, false));
            };
            if ticket.status == DeviceScheduleTicketStatus::Processing
                && ticket
                    .processing_until_secs
                    .is_some_and(|until| until > now_secs)
            {
                return Ok((None, false));
            }
            ticket.status = DeviceScheduleTicketStatus::Processing;
            ticket.processing_until_secs = Some(processing_until_secs);
            Ok((Some(ticket.clone()), true))
        })
        .await
    }

    async fn requeue_device_schedule_ticket(&self, ticket_id: &str) -> anyhow::Result<bool> {
        let ticket_id = ticket_id.to_string();
        self.mutate_device_schedule_queue(|queue| {
            let Some(ticket) = queue
                .tickets
                .iter_mut()
                .find(|ticket| ticket.ticket_id == ticket_id)
            else {
                return Ok((false, false));
            };
            if ticket.status != DeviceScheduleTicketStatus::Processing {
                return Ok((false, false));
            }
            ticket.status = DeviceScheduleTicketStatus::Queued;
            ticket.processing_until_secs = None;
            Ok((true, true))
        })
        .await
    }

    async fn complete_device_schedule_ticket(
        &self,
        ticket_id: &str,
        grant: PersistedGpuGrant,
    ) -> anyhow::Result<bool> {
        let ticket_id = ticket_id.to_string();
        self.mutate_device_schedule_queue(|queue| {
            let Some(ticket) = queue
                .tickets
                .iter_mut()
                .find(|ticket| ticket.ticket_id == ticket_id)
            else {
                return Ok((false, false));
            };
            if ticket.status == DeviceScheduleTicketStatus::Succeeded {
                return Ok((ticket.grant.as_ref() == Some(&grant), false));
            }
            if !matches!(
                ticket.status,
                DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
            ) {
                return Ok((false, false));
            }
            ticket.status = DeviceScheduleTicketStatus::Succeeded;
            ticket.processing_until_secs = None;
            ticket.failure = None;
            ticket.grant = Some(grant.clone());
            Ok((true, true))
        })
        .await
    }

    async fn fail_device_schedule_ticket(
        &self,
        ticket_id: &str,
        failure: String,
    ) -> anyhow::Result<bool> {
        let ticket_id = ticket_id.to_string();
        self.mutate_device_schedule_queue(|queue| {
            let Some(ticket) = queue
                .tickets
                .iter_mut()
                .find(|ticket| ticket.ticket_id == ticket_id)
            else {
                return Ok((false, false));
            };
            if !matches!(
                ticket.status,
                DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
            ) {
                return Ok((ticket.status == DeviceScheduleTicketStatus::Failed, false));
            }
            ticket.status = DeviceScheduleTicketStatus::Failed;
            ticket.processing_until_secs = None;
            ticket.failure = Some(failure.clone());
            Ok((true, true))
        })
        .await
    }

    async fn device_schedule_queue_depth(&self, now_secs: f64) -> anyhow::Result<u64> {
        let Some(value) = self.client.get(self.device_schedule_queue_key()).await? else {
            return Ok(0);
        };
        let mut queue: PersistedDeviceScheduleQueue = serde_json::from_slice(&value)?;
        prune_device_schedule_queue(&mut queue, now_secs);
        Ok(queue
            .tickets
            .iter()
            .filter(|ticket| {
                matches!(
                    ticket.status,
                    DeviceScheduleTicketStatus::Queued | DeviceScheduleTicketStatus::Processing
                ) && ticket.expires_at_secs > now_secs
            })
            .count() as u64)
    }

    async fn get_space_placement(
        &self,
        space_id: &str,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>> {
        let value = self.client.get(self.space_placement_key(space_id)).await?;
        value
            .map(|bytes| serde_json::from_slice(&bytes).map_err(Into::into))
            .transpose()
    }

    async fn claim_space_placement(
        &self,
        space_id: &str,
        revision: u64,
        node_id: &str,
        execution_endpoint: &str,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>> {
        validate_space_placement_request(
            space_id,
            revision,
            node_id,
            execution_endpoint,
            now_secs,
        )?;
        let key = self.space_placement_key(space_id);
        for _ in 0..Self::MAX_RETRIES {
            let current = self.client.get(key.clone()).await?;
            let epoch = if let Some(bytes) = current.as_deref() {
                let existing: PersistedSpacePlacement = serde_json::from_slice(bytes)?;
                if existing.state != SpacePlacementState::Stopped {
                    return Ok((existing.revision == revision).then_some(existing));
                }
                existing
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("Space placement epoch exhausted"))?
            } else {
                1
            };
            let placement = PersistedSpacePlacement {
                space_id: space_id.into(),
                revision,
                epoch,
                node_id: node_id.into(),
                execution_endpoint: execution_endpoint.into(),
                state: SpacePlacementState::Starting,
                created_at_secs: now_secs,
                updated_at_secs: now_secs,
            };
            let replacement = serde_json::to_vec(&placement)?;
            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(key.clone(), current, replacement),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out claiming Space placement"))?
            .map_err(|error| anyhow::anyhow!("failed to claim Space placement: {error}"))?
            .1;
            if swapped {
                return Ok(Some(placement));
            }
        }
        anyhow::bail!(
            "Space placement changed concurrently after {} CAS attempts",
            Self::MAX_RETRIES
        )
    }

    async fn transition_space_placement(
        &self,
        expected: &PersistedSpacePlacement,
        state: SpacePlacementState,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedSpacePlacement>> {
        if !now_secs.is_finite() {
            anyhow::bail!("Space placement timestamp must be finite");
        }
        let key = self.space_placement_key(&expected.space_id);
        for _ in 0..Self::MAX_RETRIES {
            let Some(current_bytes) = self.client.get(key.clone()).await? else {
                return Ok(None);
            };
            let current: PersistedSpacePlacement = serde_json::from_slice(&current_bytes)?;
            if current.space_id != expected.space_id
                || current.revision != expected.revision
                || current.epoch != expected.epoch
                || current.node_id != expected.node_id
            {
                return Ok(None);
            }
            if current.state == state {
                return Ok(Some(current));
            }
            if current.state != expected.state
                || !valid_space_placement_transition(current.state, state)
            {
                return Ok(None);
            }
            let mut replacement = current.clone();
            replacement.state = state;
            replacement.updated_at_secs = now_secs;
            let atomic_client = self.client.with_atomic_for_cas();
            let swapped = tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(
                    key.clone(),
                    Some(current_bytes),
                    serde_json::to_vec(&replacement)?,
                ),
            )
            .await
            .map_err(|_| anyhow::anyhow!("timed out transitioning Space placement"))?
            .map_err(|error| anyhow::anyhow!("failed to transition Space placement: {error}"))?
            .1;
            if swapped {
                return Ok(Some(replacement));
            }
        }
        anyhow::bail!(
            "Space placement {} changed concurrently after {} CAS attempts",
            expected.space_id,
            Self::MAX_RETRIES
        )
    }

    async fn reserve_quota(
        &self,
        scope_id: &str,
        reservation_id: &str,
        tier: &str,
        amount_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<Option<PersistedQuotaWindow>> {
        let key = self.quota_key(scope_id);
        for _ in 0..Self::MAX_RETRIES {
            let current = self.client.get(key.clone()).await?;
            let mut window = match current.as_deref() {
                Some(value) => serde_json::from_slice(value)?,
                None => PersistedQuotaWindow::new(scope_id, tier)?,
            };
            if !window.reserve(reservation_id, tier, amount_secs, now_secs)? {
                return Ok(None);
            }
            let replacement = serde_json::to_vec(&window)?;
            let atomic_client = self.client.with_atomic_for_cas();
            match tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(key.clone(), current, replacement),
            )
            .await
            {
                Ok(Ok((_, true))) => return Ok(Some(window)),
                Ok(Ok((_, false))) => continue,
                Ok(Err(error)) => {
                    tracing::warn!(scope_id, error = %error, "quota reservation CAS failed; retrying");
                }
                Err(_) => {
                    tracing::warn!(scope_id, "quota reservation CAS timed out; retrying");
                }
            }
        }
        anyhow::bail!(
            "quota reservation for scope {scope_id} changed concurrently after {} CAS attempts",
            Self::MAX_RETRIES
        )
    }

    async fn settle_quota(
        &self,
        scope_id: &str,
        reservation_id: &str,
        charged_secs: u32,
        now_secs: f64,
    ) -> anyhow::Result<bool> {
        let key = self.quota_key(scope_id);
        for _ in 0..Self::MAX_RETRIES {
            let Some(current) = self.client.get(key.clone()).await? else {
                return Ok(false);
            };
            let mut window: PersistedQuotaWindow = serde_json::from_slice(&current)?;
            if !window.settle(reservation_id, charged_secs, now_secs)? {
                return Ok(false);
            }
            let replacement = serde_json::to_vec(&window)?;
            let atomic_client = self.client.with_atomic_for_cas();
            match tokio::time::timeout(
                std::time::Duration::from_secs(Self::OPERATION_TIMEOUT_SECS),
                atomic_client.compare_and_swap(key.clone(), Some(current), replacement),
            )
            .await
            {
                Ok(Ok((_, true))) => return Ok(true),
                Ok(Ok((_, false))) => continue,
                Ok(Err(error)) => {
                    tracing::warn!(scope_id, error = %error, "quota settlement CAS failed; retrying");
                }
                Err(_) => {
                    tracing::warn!(scope_id, "quota settlement CAS timed out; retrying");
                }
            }
        }
        anyhow::bail!(
            "quota settlement for scope {scope_id} changed concurrently after {} CAS attempts",
            Self::MAX_RETRIES
        )
    }

    async fn get_quota_window(
        &self,
        scope_id: &str,
    ) -> anyhow::Result<Option<PersistedQuotaWindow>> {
        let key = self.quota_key(scope_id);
        self.retry_with_backoff(|| {
            let client = self.client.clone();
            let key = key.clone();
            async move {
                match client
                    .get(key)
                    .await
                    .map_err(|error| anyhow::anyhow!("TiKV quota read failed: {error}"))?
                {
                    Some(value) => Ok(Some(serde_json::from_slice(&value)?)),
                    None => Ok(None),
                }
            }
        })
        .await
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

    fn test_gpu_grant() -> PersistedGpuGrant {
        PersistedGpuGrant {
            token_hash: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
            grant_id: "grant-1".into(),
            space_id: "owner/demo".into(),
            space_revision: 4,
            space_epoch: 7,
            principal_id: "user-1".into(),
            quota_scope_id: "user-1".into(),
            cgroup_path: "/kubepods/test".into(),
            node_id: None,
            slice_id: None,
            device_uuid: None,
            nvidia_index: None,
            gpu_size: "large".into(),
            state: GpuGrantLifecycle::Queued,
            allow_required: true,
            requested_secs: 60,
            reserved_quota_secs: 60,
            pid: None,
            granted_at_secs: None,
            allowed_at_secs: None,
            billing_started_at_secs: None,
            released_at_secs: None,
            fail: false,
            expires_at_secs: 1_000.0,
        }
    }

    #[test]
    fn heartbeat_without_timestamp_is_stale_instead_of_being_refreshed_at_read_time() {
        let node = NodeState::from(NodeHeartbeat {
            node_id: "legacy-node".into(),
            worker_pool_health: 1,
            is_healthy: true,
            ..NodeHeartbeat::default()
        });
        assert_eq!(node.last_heartbeat_secs, 0.0);
        assert_eq!(
            InMemoryStateStore::health_for(node.last_heartbeat_secs, 1, true),
            "stale"
        );
    }

    #[tokio::test]
    async fn device_schedule_queue_persists_fifo_order_and_exclusive_claims() {
        let store = InMemoryStateStore::default();
        let request = PersistedDeviceScheduleRequest {
            space_id: "owner/demo".into(),
            space_revision: 1,
            quota_scope_id: "scope-1".into(),
            principal_id: "user-1".into(),
            tier: "free".into(),
            cgroup_path: "/kubepods/demo".into(),
            gpu_size: "large".into(),
            requested_secs: 60,
            allow_ttl_secs: 60,
        };
        let first = store
            .enqueue_device_schedule_ticket("ticket-1", request.clone(), 100.0, 200.0)
            .await
            .unwrap();
        let duplicate = store
            .enqueue_device_schedule_ticket("ticket-1", request.clone(), 101.0, 201.0)
            .await
            .unwrap();
        let second = store
            .enqueue_device_schedule_ticket("ticket-2", request, 102.0, 202.0)
            .await
            .unwrap();
        assert_eq!(first.sequence, duplicate.sequence);
        assert_eq!(first.sequence, 1);
        assert_eq!(second.sequence, 2);

        assert_eq!(
            store
                .claim_next_device_schedule_ticket(103.0, 130.0)
                .await
                .unwrap()
                .unwrap()
                .ticket_id,
            "ticket-1"
        );
        assert!(
            store
                .claim_next_device_schedule_ticket(104.0, 131.0)
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .requeue_device_schedule_ticket("ticket-1")
                .await
                .unwrap()
        );
        let claimed = store
            .claim_next_device_schedule_ticket(105.0, 135.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(claimed.ticket_id, "ticket-1");
        assert!(
            store
                .complete_device_schedule_ticket("ticket-1", test_gpu_grant())
                .await
                .unwrap()
        );
        assert_eq!(
            store
                .claim_next_device_schedule_ticket(106.0, 136.0)
                .await
                .unwrap()
                .unwrap()
                .ticket_id,
            "ticket-2"
        );
    }

    #[tokio::test]
    async fn gpu_grants_are_unique_and_transition_with_expected_state() {
        let store = InMemoryStateStore::default();
        let mut grant = test_gpu_grant();
        assert_eq!(
            store
                .reserve_gpu_grant("user-1", "free", &grant, 100.0)
                .await
                .unwrap(),
            Some(grant.clone())
        );
        assert_eq!(
            store
                .reserve_gpu_grant("user-1", "free", &grant, 100.0)
                .await
                .unwrap(),
            Some(grant.clone())
        );
        assert_eq!(
            store
                .get_quota_window("user-1")
                .await
                .unwrap()
                .unwrap()
                .reserved_secs,
            grant.reserved_quota_secs
        );

        grant.node_id = Some("node-a".into());
        grant.slice_id = Some("slot/0".into());
        grant.device_uuid = Some("MIG-device-a".into());
        grant.nvidia_index = Some(0);
        grant.state = GpuGrantLifecycle::Admitted;
        grant.granted_at_secs = Some(100.0);
        assert!(
            store
                .update_gpu_grant(&grant, &[GpuGrantLifecycle::Queued])
                .await
                .unwrap()
        );
        assert!(
            !store
                .update_gpu_grant(&grant, &[GpuGrantLifecycle::Queued])
                .await
                .unwrap()
        );

        let persisted = store
            .get_gpu_grant(
                "user-1",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(persisted, grant);
        assert_eq!(store.list_gpu_grants().await.unwrap(), vec![grant]);
    }

    #[tokio::test]
    async fn gpu_grant_updates_cannot_skip_states_or_rebind_identity() {
        let store = InMemoryStateStore::default();
        let grant = test_gpu_grant();
        store
            .reserve_gpu_grant("user-1", "free", &grant, 100.0)
            .await
            .unwrap()
            .unwrap();

        let mut skipped = grant.clone();
        skipped.state = GpuGrantLifecycle::Released;
        assert!(
            !store
                .update_gpu_grant(&skipped, &[GpuGrantLifecycle::Queued])
                .await
                .unwrap()
        );

        let mut rebound = grant.clone();
        rebound.state = GpuGrantLifecycle::Admitted;
        rebound.space_id = "attacker/other".into();
        assert!(
            !store
                .update_gpu_grant(&rebound, &[GpuGrantLifecycle::Queued])
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn gpu_grant_cannot_enter_running_without_a_bound_non_init_pid() {
        let store = InMemoryStateStore::default();
        let mut grant = test_gpu_grant();
        store
            .reserve_gpu_grant("user-1", "free", &grant, 100.0)
            .await
            .unwrap()
            .unwrap();

        grant.node_id = Some("node-a".into());
        grant.slice_id = Some("slot/0".into());
        grant.device_uuid = Some("MIG-device-a".into());
        grant.nvidia_index = Some(0);
        grant.granted_at_secs = Some(100.0);
        grant.state = GpuGrantLifecycle::Admitted;
        assert!(
            store
                .update_gpu_grant(&grant, &[GpuGrantLifecycle::Queued])
                .await
                .unwrap()
        );

        grant.state = GpuGrantLifecycle::Running;
        grant.allow_required = false;
        grant.pid = Some(1);
        grant.allowed_at_secs = Some(101.0);
        grant.billing_started_at_secs = Some(101.0);
        assert!(
            !store
                .update_gpu_grant(&grant, &[GpuGrantLifecycle::Admitted])
                .await
                .unwrap()
        );

        grant.pid = Some(12345);
        assert!(
            store
                .update_gpu_grant(&grant, &[GpuGrantLifecycle::Admitted])
                .await
                .unwrap()
        );
        grant.pid = Some(12346);
        assert!(
            !store
                .update_gpu_grant(&grant, &[GpuGrantLifecycle::Running])
                .await
                .unwrap()
        );
        grant.pid = Some(12345);
        grant.state = GpuGrantLifecycle::Revoked;
        assert!(
            store
                .update_gpu_grant(&grant, &[GpuGrantLifecycle::Running])
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn gpu_grant_reservation_rejects_raw_tokens_and_wrong_quota_multiplier() {
        let store = InMemoryStateStore::default();
        let mut grant = test_gpu_grant();
        grant.token_hash = "raw-allow-token".into();
        assert!(
            store
                .reserve_gpu_grant("user-1", "free", &grant, 100.0)
                .await
                .is_err()
        );

        grant = test_gpu_grant();
        grant.gpu_size = "xlarge".into();
        assert!(
            store
                .reserve_gpu_grant("user-1", "free", &grant, 100.0)
                .await
                .is_err()
        );

        grant.reserved_quota_secs = 120;
        assert!(
            store
                .reserve_gpu_grant("user-1", "free", &grant, 100.0)
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn grant_quota_reservation_and_release_are_atomic_and_idempotent() {
        let store = InMemoryStateStore::default();
        let grant = test_gpu_grant();
        store
            .reserve_gpu_grant("user-1", "free", &grant, 100.0)
            .await
            .unwrap()
            .unwrap();

        let settled = store
            .settle_gpu_grant(
                "user-1",
                &grant.token_hash,
                &grant.grant_id,
                &[GpuGrantLifecycle::Queued],
                40,
                false,
                140.0,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(settled.state, GpuGrantLifecycle::Released);
        assert_eq!(settled.released_at_secs, Some(140.0));

        let duplicate_release = store
            .settle_gpu_grant(
                "user-1",
                &grant.token_hash,
                &grant.grant_id,
                &[GpuGrantLifecycle::Queued],
                300,
                false,
                150.0,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(duplicate_release, settled);
        let quota = store.get_quota_window("user-1").await.unwrap().unwrap();
        assert_eq!(quota.reserved_secs, 0);
        assert_eq!(quota.used_secs, 40);
    }

    #[tokio::test]
    async fn rejected_gpu_grant_does_not_leave_quota_reserved() {
        let store = InMemoryStateStore::default();
        let mut grant = test_gpu_grant();
        grant.reserved_quota_secs = 301;
        grant.requested_secs = 301;
        assert!(
            store
                .reserve_gpu_grant("user-1", "free", &grant, 100.0)
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .get_gpu_grant("user-1", &grant.token_hash)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(
            store
                .get_quota_window("user-1")
                .await
                .unwrap()
                .unwrap()
                .reserved_secs,
            0
        );
    }

    #[tokio::test]
    async fn space_placement_claims_are_idempotent_fenced_and_restartable() {
        let store = InMemoryStateStore::default();
        let starting = store
            .claim_space_placement("owner/demo", 4, "node-a", "http://node-a:8080", 10.0)
            .await
            .unwrap()
            .unwrap();
        let duplicate = store
            .claim_space_placement("owner/demo", 4, "node-b", "http://node-b:8080", 11.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(duplicate, starting);
        assert!(
            store
                .claim_space_placement("owner/demo", 5, "node-b", "http://node-b:8080", 11.0)
                .await
                .unwrap()
                .is_none()
        );

        let ready = store
            .transition_space_placement(&starting, SpacePlacementState::Ready, 12.0)
            .await
            .unwrap()
            .unwrap();
        let stopping = store
            .transition_space_placement(&ready, SpacePlacementState::Stopping, 13.0)
            .await
            .unwrap()
            .unwrap();
        let stopped = store
            .transition_space_placement(&stopping, SpacePlacementState::Stopped, 14.0)
            .await
            .unwrap()
            .unwrap();
        assert!(
            store
                .transition_space_placement(&starting, SpacePlacementState::Ready, 15.0)
                .await
                .unwrap()
                .is_none()
        );

        let restarted = store
            .claim_space_placement("owner/demo", 5, "node-b", "http://node-b:8080", 16.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(restarted.epoch, stopped.epoch + 1);
        assert_eq!(restarted.state, SpacePlacementState::Starting);
    }

    #[tokio::test]
    async fn quota_reservations_are_persistent_idempotent_and_settle_actual_usage() {
        let store = InMemoryStateStore::default();
        let first = store
            .reserve_quota("user-1", "grant-1", "free", 200, 100.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.reserved_secs, 200);
        assert!((first.remaining_ratio() - 1.0 / 3.0).abs() < 1e-9);

        let duplicate = store
            .reserve_quota("user-1", "grant-1", "free", 200, 101.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(duplicate.reserved_secs, 200);
        assert!(
            store
                .reserve_quota("user-1", "grant-2", "free", 101, 101.0)
                .await
                .unwrap()
                .is_none()
        );

        assert!(
            store
                .settle_quota("user-1", "grant-1", 70, 120.0)
                .await
                .unwrap()
        );
        assert!(
            store
                .settle_quota("user-1", "grant-1", 70, 121.0)
                .await
                .unwrap()
        );
        let settled = store.get_quota_window("user-1").await.unwrap().unwrap();
        assert_eq!(settled.reserved_secs, 0);
        assert_eq!(settled.used_secs, 70);
        assert_eq!(settled.anchor_at_secs, Some(120.0));
        assert_eq!(settled.reset_at_secs, Some(86_520.0));
    }

    #[tokio::test]
    async fn quota_window_resets_after_24_hours_from_first_charge() {
        let store = InMemoryStateStore::default();
        store
            .reserve_quota("user-1", "grant-1", "pro", 100, 10.0)
            .await
            .unwrap()
            .unwrap();
        store
            .settle_quota("user-1", "grant-1", 80, 20.0)
            .await
            .unwrap();

        let reset = store
            .reserve_quota("user-1", "grant-2", "pro", 2_400, 86_421.0)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(reset.used_secs, 0);
        assert_eq!(reset.reserved_secs, 2_400);
        assert_eq!(reset.anchor_at_secs, None);
    }

    fn test_inventory(node_id: &str, large: u32, xlarge: u32) -> Vec<MigDevice> {
        [("large", large, "2g.48gb"), ("xlarge", xlarge, "4g.96gb")]
            .into_iter()
            .flat_map(|(gpu_size, count, profile)| {
                (0..count).map(move |index| {
                    let uuid = format!("MIG-TEST-{node_id}-{gpu_size}-{index}");
                    MigDevice {
                        slice_id: format!("slot/{node_id}/{gpu_size}/{index}"),
                        device_uuid: uuid,
                        gpu_size: gpu_size.into(),
                        profile: profile.into(),
                    }
                })
            })
            .collect()
    }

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
                Some("node-a:large:0".into()),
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
                mig_devices: test_inventory("node-stale", 32, 4),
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
                mig_devices: test_inventory("node-degraded", 8, 1),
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
                mig_devices: test_inventory("node-healthy", 6, 1),
            },
        );

        let lease = store
            .best_node_for("job-healthy", &GpuSize::Large, false, None)
            .await
            .unwrap();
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
                mig_devices: test_inventory("node-degraded-a", 2, 0),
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
                mig_devices: test_inventory("node-degraded-b", 3, 1),
            },
        );

        assert!(
            store
                .best_node_for("job-soft", &GpuSize::Large, false, None)
                .await
                .is_err()
        );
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
                mig_devices: test_inventory("node-degraded-a", 2, 0),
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
                mig_devices: test_inventory("node-degraded-b", 3, 1),
            },
        );

        let lease = store
            .best_node_for("job-hard", &GpuSize::Large, true, None)
            .await
            .unwrap();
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
                mig_devices: test_inventory("node-nvml-fail", 32, 4),
            },
        );
        // Regardless of allow_degraded=true, this node must be skipped.
        assert!(
            store
                .best_node_for("job-unhealthy", &GpuSize::Large, true, None)
                .await
                .is_err(),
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

    #[tokio::test]
    async fn device_lease_prevents_double_dispatch_and_releases_by_job() {
        let store = InMemoryStateStore::default();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        store.nodes.write().await.insert(
            "node-single-slot".into(),
            NodeState {
                node_id: "node-single-slot".into(),
                large_free: 1,
                xlarge_free: 0,
                utilization: 0.0,
                execution_endpoint: "http://127.0.0.1:60100".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 1,
                running_jobs: 0,
                avg_utilization: 0.0,
                min_utilization: 0.0,
                avg_gpu_temp: 50,
                avg_gpu_power: 100,
                is_healthy: true,
                mig_devices: test_inventory("node-single-slot", 1, 0),
            },
        );

        let (first, second) = tokio::join!(
            store.best_node_for("job-first", &GpuSize::Large, false, None),
            store.best_node_for("job-second", &GpuSize::Large, false, None)
        );
        assert_ne!(first.is_ok(), second.is_ok());
        let (owner_job, waiting_job) = if let Ok(lease) = first {
            assert_eq!(lease.device_uuid, "MIG-TEST-node-single-slot-large-0");
            ("job-first", "job-second")
        } else {
            let lease = second.unwrap();
            assert_eq!(lease.device_uuid, "MIG-TEST-node-single-slot-large-0");
            ("job-second", "job-first")
        };

        store.release_job_lease(owner_job).await.unwrap();
        let next = store
            .best_node_for(waiting_job, &GpuSize::Large, false, None)
            .await
            .unwrap();
        assert_eq!(next.device_uuid, "MIG-TEST-node-single-slot-large-0");
    }

    #[tokio::test]
    async fn assigned_job_keeps_hardware_uuid_separate_from_slice_id() {
        let store = InMemoryStateStore::default();
        let clock = gittins_engine::MockClock::default();
        let job = JobMeta::new(
            JobMetaInput {
                user_id: "user".into(),
                space_id: "space".into(),
                tier: gittins_engine::UserTier::Pro,
                size: GpuSize::Large,
                hint: 10.0,
                image_ref: "image".into(),
                env_vars: std::collections::HashMap::new(),
                secrets: std::collections::HashMap::new(),
            },
            &clock,
        );
        store.upsert_job(&job).await.unwrap();

        let mut legacy_json = serde_json::to_value(PersistedJob::from(&job)).unwrap();
        legacy_json.as_object_mut().unwrap().remove("device_uuid");
        let legacy_job: PersistedJob = serde_json::from_value(legacy_json).unwrap();
        assert!(legacy_job.device_uuid.is_none());

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        store.nodes.write().await.insert(
            "node-slot".into(),
            NodeState {
                node_id: "node-slot".into(),
                large_free: 1,
                xlarge_free: 0,
                utilization: 0.0,
                execution_endpoint: "http://127.0.0.1:60101".into(),
                last_heartbeat_secs: now,
                worker_pool_health: 1,
                running_jobs: 0,
                avg_utilization: 0.0,
                min_utilization: 0.0,
                avg_gpu_temp: 50,
                avg_gpu_power: 100,
                is_healthy: true,
                mig_devices: test_inventory("node-slot", 1, 0),
            },
        );

        let lease = store
            .best_node_for(&job.job_id, &GpuSize::Large, false, None)
            .await
            .unwrap();
        store
            .assign_device_lease(
                &job.job_id,
                lease.node_id,
                lease.slice_id.clone(),
                lease.device_uuid.clone(),
                "normal".into(),
            )
            .await
            .unwrap();

        let persisted = store.get_job_status(&job.job_id).await.unwrap().unwrap();
        assert_eq!(persisted.slice_id.as_deref(), Some(lease.slice_id.as_str()));
        assert!(lease.slice_id.starts_with("slot/"));
        assert_eq!(
            persisted.device_uuid.as_deref(),
            Some("MIG-TEST-node-slot-large-0")
        );

        store.release_job_lease(&job.job_id).await.unwrap();
        assert!(
            store
                .best_node_for("next-job", &GpuSize::Large, false, None)
                .await
                .is_ok()
        );
    }
}
