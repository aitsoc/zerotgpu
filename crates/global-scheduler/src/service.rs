use std::sync::Arc;

use gittins_engine::{Clock, GpuSize, RealClock, UserTier};
use proto_definitions::scheduler::scheduler_control_server::SchedulerControl;
use proto_definitions::scheduler::{
    Ack, AllowDeviceGrantRequest, AllowDeviceGrantResponse, ClaimSpacePlacementRequest,
    ClusterStatusResponse, CompleteTaskRequest, DeviceGrantResponse, DeviceScheduleTicketResponse,
    EnqueueDeviceScheduleTicketRequest, GetClusterStatusRequest, GetDeviceGrantRequest,
    GetDeviceScheduleTicketRequest, GetSpacePlacementRequest, GetTaskStatusRequest,
    ListDeviceGrantsRequest, ListDeviceGrantsResponse, NodeHeartbeat, NodeSummary,
    PersistedDeviceGrant, ReleaseDeviceGrantRequest, ReleaseDeviceGrantResponse,
    ReportTaskEventRequest, RevokeDeviceGrantRequest, RevokeDeviceGrantResponse,
    ScheduleDeviceGrantRequest, ScheduleDeviceGrantResponse, SpacePlacementResponse,
    SubmitTaskRequest, SubmitTaskResponse, TaskEvent, TaskEventsResponse, TaskStatusResponse,
    TransitionSpacePlacementRequest, UpdateTaskStatusRequest,
};
use tokio_stream::{StreamExt, wrappers::BroadcastStream};
use tonic::{Request, Response, Status};
use uuid::Uuid;

use crate::{GlobalScheduler, SubmitJobRequest};

#[derive(Clone)]
pub struct SchedulerGrpcService<C: Clock = RealClock> {
    scheduler: Arc<GlobalScheduler<C>>,
}

impl<C: Clock> SchedulerGrpcService<C> {
    pub fn new(scheduler: Arc<GlobalScheduler<C>>) -> Self {
        Self { scheduler }
    }
}

fn schedule_response(
    grant: &crate::state::PersistedGpuGrant,
    allow_token: String,
    idle: bool,
) -> ScheduleDeviceGrantResponse {
    ScheduleDeviceGrantResponse {
        allow_token,
        grant_id: grant.grant_id.clone(),
        space_id: grant.space_id.clone(),
        space_revision: grant.space_revision,
        space_epoch: grant.space_epoch,
        node_id: grant.node_id.clone().unwrap_or_default(),
        slice_id: grant.slice_id.clone().unwrap_or_default(),
        device_uuid: grant.device_uuid.clone().unwrap_or_default(),
        nvidia_index: grant.nvidia_index.unwrap_or_default(),
        gpu_size: grant.gpu_size.clone(),
        idle,
        requested_secs: grant.requested_secs,
        reserved_quota_secs: grant.reserved_quota_secs,
        granted_at_secs: grant.granted_at_secs.unwrap_or_default(),
        expires_at_secs: grant.expires_at_secs,
    }
}

fn size_from_request(value: &str) -> Result<GpuSize, Status> {
    match value {
        "large" => Ok(GpuSize::Large),
        "xlarge" => Ok(GpuSize::XLarge),
        _ => Err(Status::invalid_argument("gpu_size must be large or xlarge")),
    }
}

fn device_schedule_ticket_response<C: Clock>(
    scheduler: &GlobalScheduler<C>,
    ticket: crate::state::PersistedDeviceScheduleTicket,
    queue_position: u64,
) -> Result<DeviceScheduleTicketResponse, Status> {
    let status = match ticket.status {
        crate::state::DeviceScheduleTicketStatus::Queued
        | crate::state::DeviceScheduleTicketStatus::Processing => "queued",
        crate::state::DeviceScheduleTicketStatus::Succeeded => "succeeded",
        crate::state::DeviceScheduleTicketStatus::Failed => "failed",
    };
    let grant = ticket
        .grant
        .map(|grant| {
            scheduler
                .device_grant_token_for_ticket(&ticket.ticket_id, &ticket.request.quota_scope_id)
                .map(|token| schedule_response(&grant, token, false))
                .map_err(|error| Status::internal(error.to_string()))
        })
        .transpose()?;
    Ok(DeviceScheduleTicketResponse {
        found: true,
        ticket_id: ticket.ticket_id,
        sequence: ticket.sequence,
        status: status.into(),
        queued_at_secs: ticket.queued_at_secs,
        expires_at_secs: ticket.expires_at_secs,
        failure: ticket.failure.unwrap_or_default(),
        grant,
        queue_position,
    })
}

#[tonic::async_trait]
impl<C: Clock> SchedulerControl for SchedulerGrpcService<C> {
    type StreamTaskEventsStream =
        std::pin::Pin<Box<dyn tokio_stream::Stream<Item = Result<TaskEvent, Status>> + Send>>;

    async fn submit_task(
        &self,
        request: Request<SubmitTaskRequest>,
    ) -> Result<Response<SubmitTaskResponse>, Status> {
        let req = request.into_inner();
        let tier = match req.tier.as_str() {
            "enterprise" => UserTier::Enterprise,
            "pro" => UserTier::Pro,
            _ => UserTier::Free,
        };
        let size = match req.gpu_size.as_str() {
            "xlarge" => GpuSize::XLarge,
            _ => GpuSize::Large,
        };
        if matches!(
            self.scheduler.admission_decision(&tier).await,
            crate::AdmissionDecision::Reject
        ) {
            return Err(Status::resource_exhausted(
                "scheduler admission rejected by tier-aware pressure policy",
            ));
        }
        let rx = self
            .scheduler
            .submit(SubmitJobRequest {
                user_id: req.user_id,
                space_id: req.space_id,
                tier,
                size,
                hint_secs: req.duration_hint_secs,
                image_ref: req.image_ref,
                env_vars: req.env_vars,
                secrets: req.secrets,
            })
            .await
            .map_err(|error| match error {
                crate::quota::QuotaError::Daily => Status::resource_exhausted(error.to_string()),
                crate::quota::QuotaError::InvalidDuration => {
                    Status::invalid_argument(error.to_string())
                }
                crate::quota::QuotaError::Storage(_) => Status::internal(error.to_string()),
            })?;
        let cmd = rx
            .await
            .map_err(|_| Status::internal("dispatch channel closed"))?;
        Ok(Response::new(SubmitTaskResponse {
            job_id: cmd.job_id,
            node_id: cmd.node_id,
            slice_id: cmd.slice_id,
            timeout_secs: cmd.timeout_secs,
        }))
    }

    async fn report_heartbeat(
        &self,
        request: Request<NodeHeartbeat>,
    ) -> Result<Response<Ack>, Status> {
        self.scheduler.register_node(request.into_inner()).await;
        Ok(Response::new(Ack {
            ok: true,
            message: "heartbeat accepted".into(),
        }))
    }

    async fn complete_task(
        &self,
        request: Request<CompleteTaskRequest>,
    ) -> Result<Response<Ack>, Status> {
        let req = request.into_inner();
        if !req.actual_secs.is_finite() || req.actual_secs < 0.0 {
            return Err(Status::invalid_argument(
                "actual_secs must be finite and non-negative",
            ));
        }
        let job = self
            .scheduler
            .get_job(&req.job_id)
            .ok_or_else(|| Status::not_found("job not found"))?;
        self.scheduler.complete(&job, req.actual_secs).await;
        Ok(Response::new(Ack {
            ok: true,
            message: "task completion recorded".into(),
        }))
    }

    async fn get_task_status(
        &self,
        request: Request<GetTaskStatusRequest>,
    ) -> Result<Response<TaskStatusResponse>, Status> {
        let req = request.into_inner();
        let job = self
            .scheduler
            .get_job_status(&req.job_id)
            .await
            .ok_or_else(|| Status::not_found("job not found"))?;
        Ok(Response::new(TaskStatusResponse {
            job_id: job.job_id,
            status: format!("{:?}", job.status).to_lowercase(),
            node_id: job.node_id.unwrap_or_default(),
            slice_id: job.slice_id.unwrap_or_default(),
            actual_secs: job.actual_secs.unwrap_or_default(),
            dispatch_mode: job.dispatch_mode.unwrap_or_else(|| "unknown".into()),
        }))
    }

    async fn update_task_status(
        &self,
        request: Request<UpdateTaskStatusRequest>,
    ) -> Result<Response<Ack>, Status> {
        let req = request.into_inner();
        let lifecycle = match req.status.as_str() {
            "running" => crate::state::JobLifecycle::Running,
            "failed" => crate::state::JobLifecycle::Failed,
            "completed" => crate::state::JobLifecycle::Completed,
            "dispatched" => crate::state::JobLifecycle::Dispatched,
            _ => crate::state::JobLifecycle::Queued,
        };
        if matches!(&lifecycle, crate::state::JobLifecycle::Failed)
            && !req
                .actual_secs
                .is_some_and(|actual_secs| actual_secs.is_finite() && actual_secs >= 0.0)
        {
            return Err(Status::invalid_argument(
                "failed task status requires a finite non-negative actual_secs",
            ));
        }
        self.scheduler
            .update_job_status(
                &req.job_id,
                lifecycle,
                (!req.node_id.is_empty()).then_some(req.node_id),
                (!req.slice_id.is_empty()).then_some(req.slice_id),
                req.actual_secs,
                None,
            )
            .await;
        Ok(Response::new(Ack {
            ok: true,
            message: "task status updated".into(),
        }))
    }

    async fn report_task_event(
        &self,
        request: Request<ReportTaskEventRequest>,
    ) -> Result<Response<Ack>, Status> {
        let req = request.into_inner();
        self.scheduler
            .report_task_event(&req.job_id, &req.kind, &req.message)
            .await;
        Ok(Response::new(Ack {
            ok: true,
            message: "task event recorded".into(),
        }))
    }

    async fn stream_task_events(
        &self,
        request: Request<GetTaskStatusRequest>,
    ) -> Result<Response<Self::StreamTaskEventsStream>, Status> {
        let req = request.into_inner();
        let history = self.scheduler.task_event_history(&req.job_id).await;
        let receiver = self.scheduler.subscribe_task_events(&req.job_id);
        let history_stream = tokio_stream::iter(history.into_iter().map(Ok));
        let live_stream = BroadcastStream::new(receiver).filter_map(|event| match event {
            Ok(event) => Some(Ok(event)),
            Err(tokio_stream::wrappers::errors::BroadcastStreamRecvError::Lagged(_)) => None,
        });
        let stream = history_stream.chain(live_stream);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn get_task_events(
        &self,
        request: Request<GetTaskStatusRequest>,
    ) -> Result<Response<TaskEventsResponse>, Status> {
        let req = request.into_inner();
        let events = self.scheduler.task_event_history(&req.job_id).await;
        if events.is_empty() && self.scheduler.get_job(&req.job_id).is_none() {
            return Err(Status::not_found("job not found"));
        }
        Ok(Response::new(TaskEventsResponse { events }))
    }

    async fn get_cluster_status(
        &self,
        _request: Request<GetClusterStatusRequest>,
    ) -> Result<Response<ClusterStatusResponse>, Status> {
        let stats = self.scheduler.queue_stats().await;
        let capacity = self.scheduler.capacity_summary().await;
        let dispatches = self.scheduler.dispatch_mode_summary().await;
        let (level, reason) = self.scheduler.admission_state().await;
        let (free_admission, pro_admission, enterprise_admission) =
            self.scheduler.tier_admission_labels().await;
        let nodes = self
            .scheduler
            .node_summaries()
            .await
            .into_iter()
            .map(|n| NodeSummary {
                node_id: n.node_id,
                utilization: n.utilization,
                large_free: n.large_free,
                xlarge_free: n.xlarge_free,
                execution_endpoint: n.execution_endpoint,
                last_heartbeat_secs: n.last_heartbeat_secs,
                health: n.health,
                worker_pool_health: n.worker_pool_health,
                running_jobs: n.running_jobs,
                avg_utilization: n.avg_utilization,
                min_utilization: n.min_utilization,
                avg_gpu_temp: n.avg_gpu_temp,
                avg_gpu_power: n.avg_gpu_power,
                is_healthy: n.is_healthy,
            })
            .collect();
        Ok(Response::new(ClusterStatusResponse {
            queue_depth: stats.total as u64,
            cluster_load: self.scheduler.cluster_load().await,
            free_queue_depth: stats.free as u64,
            pro_queue_depth: stats.pro as u64,
            enterprise_queue_depth: stats.enterprise as u64,
            large_queue_depth: stats.large as u64,
            xlarge_queue_depth: stats.xlarge as u64,
            active_nodes: capacity.active_nodes as u64,
            free_large_capacity: capacity.free_large_capacity as u64,
            free_xlarge_capacity: capacity.free_xlarge_capacity as u64,
            total_free_capacity: capacity.total_free_capacity as u64,
            nodes,
            normal_dispatches: dispatches.normal_dispatches as u64,
            degraded_dispatches: dispatches.degraded_dispatches as u64,
            fallback_dispatches: dispatches.fallback_dispatches as u64,
            backpressure_level: shared_utils::admission::backpressure_level_label(level).into(),
            admission_reason: reason,
            free_admission,
            pro_admission,
            enterprise_admission,
            xlarge_p95_wait_secs: self.scheduler.xlarge_p95_wait_secs().await,
        }))
    }

    async fn get_space_placement(
        &self,
        request: Request<GetSpacePlacementRequest>,
    ) -> Result<Response<SpacePlacementResponse>, Status> {
        let space_id = request.into_inner().space_id;
        if space_id.trim().is_empty() {
            return Err(Status::invalid_argument("space_id is required"));
        }
        let placement = self
            .scheduler
            .get_space_placement(&space_id)
            .await
            .map_err(|error| Status::internal(error.to_string()))?;
        Ok(Response::new(space_placement_response(placement)))
    }

    async fn claim_space_placement(
        &self,
        request: Request<ClaimSpacePlacementRequest>,
    ) -> Result<Response<SpacePlacementResponse>, Status> {
        let req = request.into_inner();
        let placement = self
            .scheduler
            .claim_space_placement(&req.space_id, req.revision, Some(&req.preferred_node_id))
            .await
            .map_err(|error| Status::unavailable(error.to_string()))?
            .ok_or_else(|| {
                Status::already_exists("Space has a placement for a different revision")
            })?;
        Ok(Response::new(space_placement_response(Some(placement))))
    }

    async fn transition_space_placement(
        &self,
        request: Request<TransitionSpacePlacementRequest>,
    ) -> Result<Response<SpacePlacementResponse>, Status> {
        let req = request.into_inner();
        let expected_state = parse_space_placement_state(&req.expected_state)?;
        let next_state = parse_space_placement_state(&req.next_state)?;
        let expected = crate::state::PersistedSpacePlacement {
            space_id: req.space_id,
            revision: req.revision,
            epoch: req.epoch,
            node_id: req.node_id,
            execution_endpoint: String::new(),
            state: expected_state,
            created_at_secs: 0.0,
            updated_at_secs: 0.0,
        };
        let placement = self
            .scheduler
            .transition_space_placement(&expected, next_state)
            .await
            .map_err(|error| Status::internal(error.to_string()))?;
        Ok(Response::new(space_placement_response(placement)))
    }

    async fn schedule_device_grant(
        &self,
        request: Request<ScheduleDeviceGrantRequest>,
    ) -> Result<Response<ScheduleDeviceGrantResponse>, Status> {
        let request = request.into_inner();
        let size = size_from_request(&request.gpu_size)?;
        if !matches!(request.tier.as_str(), "free" | "pro" | "enterprise") {
            return Err(Status::invalid_argument(
                "tier must be free, pro, or enterprise",
            ));
        }
        let quota_scope_id = request.quota_scope_id.clone();
        let grant = self
            .scheduler
            .schedule_device_grant(crate::DeviceGrantRequest {
                space_id: request.space_id,
                space_revision: request.space_revision,
                quota_scope_id: request.quota_scope_id,
                principal_id: request.principal_id,
                tier: request.tier,
                cgroup_path: request.cgroup_path,
                size,
                requested_secs: request.requested_secs,
                allow_ttl_secs: request.allow_ttl_secs,
                queue_ticket_id: request.queue_ticket_id,
            })
            .await;
        let grant = match grant {
            Ok(grant) => grant,
            Err(error) => {
                let message = error.to_string();
                if message == "GPU quota exceeded" {
                    let mut status = Status::resource_exhausted(message);
                    let window = self
                        .scheduler
                        .get_quota_window(&quota_scope_id)
                        .await
                        .map_err(|error| Status::internal(error.to_string()))?
                        .ok_or_else(|| {
                            Status::internal("quota rejection has no persisted quota window")
                        })?;
                    let left = window
                        .base_secs
                        .saturating_sub(window.used_secs.saturating_add(window.reserved_secs));
                    let reset_at = window
                        .reset_at_secs
                        .or_else(|| {
                            window
                                .reservation_window_started_at_secs
                                .map(|started_at| started_at + 86_400.0)
                        })
                        .ok_or_else(|| {
                            Status::internal("quota rejection has no reset timestamp")
                        })?;
                    let wait = (reset_at - crate::wall_clock_now_secs()).ceil().max(0.0) as u64;
                    let left = tonic::metadata::MetadataValue::try_from(left.to_string())
                        .map_err(|error| Status::internal(error.to_string()))?;
                    let wait = tonic::metadata::MetadataValue::try_from(wait.to_string())
                        .map_err(|error| Status::internal(error.to_string()))?;
                    status.metadata_mut().insert("x-quota-left", left);
                    status.metadata_mut().insert("x-quota-wait", wait);
                    return Err(status);
                } else if message.contains("no GPU is available") {
                    return Err(Status::unavailable(message));
                } else {
                    return Err(Status::failed_precondition(message));
                }
            }
        };
        let persisted = grant.grant;
        Ok(Response::new(schedule_response(
            &persisted,
            grant.allow_token,
            grant.idle,
        )))
    }

    async fn enqueue_device_schedule_ticket(
        &self,
        request: Request<EnqueueDeviceScheduleTicketRequest>,
    ) -> Result<Response<DeviceScheduleTicketResponse>, Status> {
        let request = request.into_inner();
        let Some(schedule) = request.request else {
            return Err(Status::invalid_argument("schedule request is required"));
        };
        if Uuid::parse_str(&request.ticket_id).is_err()
            || request.ttl_secs == 0
            || request.ttl_secs > 3600
        {
            return Err(Status::invalid_argument("invalid queue ticket id or TTL"));
        }
        if !schedule.queue_ticket_id.is_empty() && schedule.queue_ticket_id != request.ticket_id {
            return Err(Status::invalid_argument(
                "schedule ticket id does not match queue ticket id",
            ));
        }
        let size = size_from_request(&schedule.gpu_size)?;
        if !matches!(schedule.tier.as_str(), "free" | "pro" | "enterprise") {
            return Err(Status::invalid_argument(
                "tier must be free, pro, or enterprise",
            ));
        }
        let ticket = self
            .scheduler
            .enqueue_device_schedule_ticket(
                &request.ticket_id,
                crate::DeviceGrantRequest {
                    space_id: schedule.space_id,
                    space_revision: schedule.space_revision,
                    quota_scope_id: schedule.quota_scope_id,
                    principal_id: schedule.principal_id,
                    tier: schedule.tier,
                    cgroup_path: schedule.cgroup_path,
                    size,
                    requested_secs: schedule.requested_secs,
                    allow_ttl_secs: schedule.allow_ttl_secs,
                    queue_ticket_id: request.ticket_id.clone(),
                },
                request.ttl_secs,
            )
            .await
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        let position = self
            .scheduler
            .device_schedule_queue_position(&ticket)
            .await
            .map_err(|error| Status::internal(error.to_string()))?;
        Ok(Response::new(device_schedule_ticket_response(
            &self.scheduler,
            ticket,
            position,
        )?))
    }

    async fn get_device_schedule_ticket(
        &self,
        request: Request<GetDeviceScheduleTicketRequest>,
    ) -> Result<Response<DeviceScheduleTicketResponse>, Status> {
        let ticket_id = request.into_inner().ticket_id;
        if Uuid::parse_str(&ticket_id).is_err() {
            return Err(Status::invalid_argument("invalid queue ticket id"));
        }
        self.scheduler
            .process_next_device_schedule_ticket()
            .await
            .map_err(|error| Status::internal(error.to_string()))?;
        let Some(ticket) = self
            .scheduler
            .get_device_schedule_ticket(&ticket_id)
            .await
            .map_err(|error| Status::internal(error.to_string()))?
        else {
            return Ok(Response::new(DeviceScheduleTicketResponse {
                ticket_id,
                ..Default::default()
            }));
        };
        let position = self
            .scheduler
            .device_schedule_queue_position(&ticket)
            .await
            .map_err(|error| Status::internal(error.to_string()))?;
        Ok(Response::new(device_schedule_ticket_response(
            &self.scheduler,
            ticket,
            position,
        )?))
    }

    async fn get_device_grant(
        &self,
        request: Request<GetDeviceGrantRequest>,
    ) -> Result<Response<DeviceGrantResponse>, Status> {
        let request = request.into_inner();
        if request.quota_scope_id.trim().is_empty()
            || request.token_hash.len() != 64
            || !request
                .token_hash
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(Status::invalid_argument("invalid GPU grant lookup key"));
        }
        let grant = self
            .scheduler
            .get_gpu_grant(&request.quota_scope_id, &request.token_hash)
            .await
            .map_err(|error| Status::internal(error.to_string()))?;
        Ok(Response::new(match grant {
            Some(grant) => DeviceGrantResponse {
                found: true,
                grant_id: grant.grant_id,
                space_id: grant.space_id,
                space_revision: grant.space_revision,
                space_epoch: grant.space_epoch,
                node_id: grant.node_id.unwrap_or_default(),
                device_uuid: grant.device_uuid.unwrap_or_default(),
                state: format!("{:?}", grant.state).to_lowercase(),
                allow_required: grant.allow_required,
                pid: grant.pid.unwrap_or_default(),
                expires_at_secs: grant.expires_at_secs,
                billing_started_at_secs: grant.billing_started_at_secs.unwrap_or_default(),
            },
            None => DeviceGrantResponse {
                found: false,
                grant_id: String::new(),
                space_id: String::new(),
                space_revision: 0,
                space_epoch: 0,
                node_id: String::new(),
                device_uuid: String::new(),
                state: String::new(),
                allow_required: false,
                pid: 0,
                expires_at_secs: 0.0,
                billing_started_at_secs: 0.0,
            },
        }))
    }

    async fn release_device_grant(
        &self,
        request: Request<ReleaseDeviceGrantRequest>,
    ) -> Result<Response<ReleaseDeviceGrantResponse>, Status> {
        let request = request.into_inner();
        let released = self
            .scheduler
            .release_device_grant(
                &request.quota_scope_id,
                &request.token_hash,
                &request.grant_id,
                &request.space_id,
                request.space_revision,
                request.space_epoch,
                request.fail,
            )
            .await
            .map_err(|error| {
                if error
                    .to_string()
                    .contains("must be revoked by its Node Agent")
                {
                    Status::failed_precondition(error.to_string())
                } else {
                    Status::internal(error.to_string())
                }
            })?;
        Ok(Response::new(match released {
            Some((_, was_used, already_released)) => ReleaseDeviceGrantResponse {
                found: true,
                was_used,
                already_released,
            },
            None => ReleaseDeviceGrantResponse {
                found: false,
                was_used: false,
                already_released: false,
            },
        }))
    }

    async fn allow_device_grant(
        &self,
        request: Request<AllowDeviceGrantRequest>,
    ) -> Result<Response<AllowDeviceGrantResponse>, Status> {
        let request = request.into_inner();
        let result = self
            .scheduler
            .allow_device_grant(
                &request.quota_scope_id,
                &request.token_hash,
                &request.grant_id,
                &request.space_id,
                request.space_revision,
                request.space_epoch,
                &request.node_id,
                request.pid,
            )
            .await
            .map_err(|error| {
                let message = error.to_string();
                if message.contains("non-init PID") {
                    Status::permission_denied(message)
                } else if message.contains("expired") {
                    Status::deadline_exceeded(message)
                } else if message.contains("changed concurrently") {
                    Status::aborted(message)
                } else if message.contains("identity") || message.contains("placement") {
                    Status::failed_precondition(message)
                } else {
                    Status::failed_precondition(message)
                }
            })?;
        let (found, already_allowed) = result
            .map(|(_, already_allowed)| (true, already_allowed))
            .unwrap_or((false, false));
        Ok(Response::new(AllowDeviceGrantResponse {
            found,
            allowed: found,
            already_allowed,
        }))
    }

    async fn revoke_device_grant(
        &self,
        request: Request<RevokeDeviceGrantRequest>,
    ) -> Result<Response<RevokeDeviceGrantResponse>, Status> {
        let request = request.into_inner();
        let result = self
            .scheduler
            .revoke_device_grant(
                &request.quota_scope_id,
                &request.token_hash,
                &request.grant_id,
                &request.space_id,
                request.space_revision,
                request.space_epoch,
                &request.node_id,
            )
            .await
            .map_err(|error| Status::failed_precondition(error.to_string()))?;
        let (found, already_revoked) = result
            .map(|(_, already_revoked)| (true, already_revoked))
            .unwrap_or((false, false));
        Ok(Response::new(RevokeDeviceGrantResponse {
            found,
            revoked: found,
            already_revoked,
        }))
    }

    async fn list_device_grants(
        &self,
        request: Request<ListDeviceGrantsRequest>,
    ) -> Result<Response<ListDeviceGrantsResponse>, Status> {
        let request = request.into_inner();
        let grants = self
            .scheduler
            .list_device_grants(&request.space_id, &request.node_id)
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .into_iter()
            .map(|grant| PersistedDeviceGrant {
                quota_scope_id: grant.quota_scope_id,
                token_hash: grant.token_hash,
                grant: Some(DeviceGrantResponse {
                    found: true,
                    grant_id: grant.grant_id,
                    space_id: grant.space_id,
                    space_revision: grant.space_revision,
                    space_epoch: grant.space_epoch,
                    node_id: grant.node_id.unwrap_or_default(),
                    device_uuid: grant.device_uuid.unwrap_or_default(),
                    state: format!("{:?}", grant.state).to_lowercase(),
                    allow_required: grant.allow_required,
                    pid: grant.pid.unwrap_or_default(),
                    expires_at_secs: grant.expires_at_secs,
                    billing_started_at_secs: grant.billing_started_at_secs.unwrap_or_default(),
                }),
            })
            .collect();
        Ok(Response::new(ListDeviceGrantsResponse { grants }))
    }
}

fn parse_space_placement_state(state: &str) -> Result<crate::state::SpacePlacementState, Status> {
    match state {
        "starting" => Ok(crate::state::SpacePlacementState::Starting),
        "ready" => Ok(crate::state::SpacePlacementState::Ready),
        "stopping" => Ok(crate::state::SpacePlacementState::Stopping),
        "stopped" => Ok(crate::state::SpacePlacementState::Stopped),
        _ => Err(Status::invalid_argument("invalid Space placement state")),
    }
}

fn space_placement_response(
    placement: Option<crate::state::PersistedSpacePlacement>,
) -> SpacePlacementResponse {
    match placement {
        Some(placement) => SpacePlacementResponse {
            found: true,
            space_id: placement.space_id,
            revision: placement.revision,
            epoch: placement.epoch,
            node_id: placement.node_id,
            execution_endpoint: placement.execution_endpoint,
            state: format!("{:?}", placement.state).to_lowercase(),
            created_at_secs: placement.created_at_secs,
            updated_at_secs: placement.updated_at_secs,
        },
        None => SpacePlacementResponse {
            found: false,
            space_id: String::new(),
            revision: 0,
            epoch: 0,
            node_id: String::new(),
            execution_endpoint: String::new(),
            state: String::new(),
            created_at_secs: 0.0,
            updated_at_secs: 0.0,
        },
    }
}
