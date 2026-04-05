use std::sync::Arc;

use gittins_engine::{Clock, GpuSize, RealClock, UserTier};
use proto_definitions::scheduler::scheduler_control_server::SchedulerControl;
use proto_definitions::scheduler::{
    Ack, ClusterStatusResponse, CompleteTaskRequest, GetClusterStatusRequest, GetTaskStatusRequest,
    NodeHeartbeat, NodeSummary, ReportTaskEventRequest, SubmitTaskRequest, SubmitTaskResponse,
    TaskEvent, TaskEventsResponse, TaskStatusResponse, UpdateTaskStatusRequest,
};
use tokio_stream::{wrappers::BroadcastStream, StreamExt};
use tonic::{Request, Response, Status};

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
            .map_err(|e| Status::resource_exhausted(e.to_string()))?;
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
        self.scheduler
            .update_job_status(
                &req.job_id,
                lifecycle,
                (!req.node_id.is_empty()).then_some(req.node_id),
                (!req.slice_id.is_empty()).then_some(req.slice_id),
                None,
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
}
