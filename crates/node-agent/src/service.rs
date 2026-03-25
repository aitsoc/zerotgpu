use std::sync::Arc;
use std::time::Duration;

use proto_definitions::scheduler::node_execution_server::NodeExecution;
use proto_definitions::scheduler::{
    scheduler_control_client::SchedulerControlClient, Ack, CompleteTaskRequest, ExecuteTaskRequest,
    ExecuteTaskResponse, ReportTaskEventRequest, UpdateTaskStatusRequest,
};
use tokio::sync::Mutex;
use tonic::{Request, Response, Status};

use crate::uds::{execute_via_uds, WorkerExecuteRequest};
use crate::worker_pool::WorkerPool;

#[derive(Clone)]
pub struct NodeExecutionService {
    pool: Arc<Mutex<WorkerPool>>,
    scheduler_endpoint: Arc<String>,
    fail_all: bool,
}

impl NodeExecutionService {
    pub fn new(pool: Arc<Mutex<WorkerPool>>, scheduler_endpoint: Arc<String>) -> Self {
        Self {
            pool,
            scheduler_endpoint,
            fail_all: false,
        }
    }

    pub fn with_fail_all(mut self, fail_all: bool) -> Self {
        self.fail_all = fail_all;
        self
    }
}

#[tonic::async_trait]
impl NodeExecution for NodeExecutionService {
    async fn execute_task(
        &self,
        request: Request<ExecuteTaskRequest>,
    ) -> Result<Response<ExecuteTaskResponse>, Status> {
        let req = request.into_inner();
        let token = {
            let mut pool = self.pool.lock().await;
            pool.dispatch_execute(&req.slice_id, &req.job_id, req.timeout_secs)
        }
        .ok_or_else(|| Status::resource_exhausted("worker unavailable"))?;

        let scheduler_endpoint = self.scheduler_endpoint.clone();
        let pool = self.pool.clone();
        let worker_id = token.worker_id;
        let slice_id = token.slice_id.clone();
        let socket_path = token.socket_path.clone();
        let worker_slice = token.slice_id.clone();
        let node_id = req.node_id.clone();
        let job_id = req.job_id.clone();
        let fail_all = self.fail_all;
        let _ = update_status(
            &scheduler_endpoint,
            &job_id,
            "running",
            &node_id,
            &worker_slice,
        )
        .await;
        let _ = report_task_event(
            &scheduler_endpoint,
            &job_id,
            "worker_started",
            &format!("worker {worker_id} accepted {slice_id}"),
        )
        .await;
        let uds_response = execute_via_uds(
            &socket_path,
            &WorkerExecuteRequest {
                job_id: job_id.clone(),
                node_id: node_id.clone(),
                slice_id: worker_slice.clone(),
                timeout_secs: req.timeout_secs,
            },
        )
        .await
        .map_err(|e| Status::internal(e.to_string()))?;
        let _ = report_task_event(
            &scheduler_endpoint,
            &job_id,
            "worker_log",
            &uds_response.log_line,
        )
        .await;
        if let Some(cache_path) = uds_response.cache_path.as_deref() {
            let _ = report_task_event(
                &scheduler_endpoint,
                &job_id,
                "worker_cache_ready",
                cache_path,
            )
            .await;
        }
        if let Some(checkpoint_path) = uds_response.checkpoint_path.as_deref() {
            let _ = report_task_event(
                &scheduler_endpoint,
                &job_id,
                "worker_checkpoint_saved",
                checkpoint_path,
            )
            .await;
        }
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            if fail_all {
                let _ = report_task_event(
                    &scheduler_endpoint,
                    &job_id,
                    "worker_failed",
                    "worker execution failed",
                )
                .await;
                let _ = update_status(
                    &scheduler_endpoint,
                    &job_id,
                    "failed",
                    &node_id,
                    &worker_slice,
                )
                .await;
            } else {
                let _ = report_task_event(
                    &scheduler_endpoint,
                    &job_id,
                    "worker_completed",
                    "worker execution completed",
                )
                .await;
                let _ = report_completion(&scheduler_endpoint, &job_id, 1.0).await;
            }
            pool.lock().await.release(token);
        });

        Ok(Response::new(ExecuteTaskResponse {
            accepted: true,
            worker_id: worker_id.to_string(),
            slice_id,
        }))
    }
}

async fn report_completion(
    scheduler_endpoint: &str,
    job_id: &str,
    actual_secs: f64,
) -> Result<Ack, tonic::Status> {
    let mut client = SchedulerControlClient::connect(scheduler_endpoint.to_string())
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    let response = client
        .complete_task(CompleteTaskRequest {
            job_id: job_id.into(),
            actual_secs,
        })
        .await?;
    Ok(response.into_inner())
}

async fn update_status(
    scheduler_endpoint: &str,
    job_id: &str,
    status: &str,
    node_id: &str,
    slice_id: &str,
) -> Result<Ack, tonic::Status> {
    let mut client = SchedulerControlClient::connect(scheduler_endpoint.to_string())
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    let response = client
        .update_task_status(UpdateTaskStatusRequest {
            job_id: job_id.into(),
            status: status.into(),
            node_id: node_id.into(),
            slice_id: slice_id.into(),
        })
        .await?;
    Ok(response.into_inner())
}

async fn report_task_event(
    scheduler_endpoint: &str,
    job_id: &str,
    kind: &str,
    message: &str,
) -> Result<Ack, tonic::Status> {
    let mut client = SchedulerControlClient::connect(scheduler_endpoint.to_string())
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    let response = client
        .report_task_event(ReportTaskEventRequest {
            job_id: job_id.into(),
            kind: kind.into(),
            message: message.into(),
            emitted_at_secs: 0.0,
        })
        .await?;
    Ok(response.into_inner())
}
