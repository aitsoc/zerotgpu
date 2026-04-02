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

use crate::image_manager::ImageManager;
use crate::container_runtime::{PodmanRuntime, ContainerConfig};

#[derive(Clone)]
pub struct NodeExecutionService {
    pool: Arc<Mutex<WorkerPool>>,
    image_manager: Arc<ImageManager>,
    scheduler_endpoint: Arc<String>,
    fail_all: bool,
}

impl NodeExecutionService {
    pub fn new(
        pool: Arc<Mutex<WorkerPool>>,
        image_manager: Arc<ImageManager>,
        scheduler_endpoint: Arc<String>,
    ) -> Self {
        Self {
            pool,
            image_manager,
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

        // 1. Ensure the container image exists locally (Image Management)
        if !req.image_ref.is_empty() {
            self.image_manager
                .ensure_image_exists(&req.image_ref)
                .await
                .map_err(|e| Status::internal(format!("failed to pull image: {e}")))?;
        }

        // 2. Dispatch a worker slot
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
        let job_id = req.job_id.clone();
        let node_id = req.node_id.clone();
        let fail_all = self.fail_all;

        // 3. Start Secure OCI Container (Isolation & Security)
        let image_ref = if req.image_ref.is_empty() {
            "zerotgpu-worker:latest".to_string() // Fallback
        } else {
            req.image_ref.clone()
        };

        // Extract GPU device mapping (from slice metadata)
        let gpu_devices = self.pool.lock().await
            .worker_meta(&slice_id)
            .map(|w| w.cuda_visible_devices.clone())
            .unwrap_or_default();

        let mut container_child = PodmanRuntime::run_task(ContainerConfig {
            job_id: job_id.clone(),
            image_ref,
            slice_id: slice_id.clone(),
            gpu_devices,
            env_vars: req.env_vars,
            secrets: req.secrets,
            socket_path_host: socket_path.clone(),
            socket_path_container: "/tmp/zerotgpu/worker.sock".to_string(), // Fixed mount point in container
            timeout_secs: req.timeout_secs,
        })
        .await
        .map_err(|e| Status::internal(format!("container start failed: {e}")))?;

        // 4. Wait for worker to be ready (UDS) and execute
        let _ = update_status(
            &scheduler_endpoint,
            &job_id,
            "running",
            &node_id,
            &slice_id,
        )
        .await;

        let slice_id_resp = slice_id.clone();
        tokio::spawn(async move {
            let _ = report_task_event(
                &scheduler_endpoint,
                &job_id,
                "container_started",
                &format!("container for job {job_id} started on {slice_id}"),
            )
            .await;

            // Wait for the container to actually start the UDS listener
            // (In a real system, we might retry or use a readiness probe)
            if std::env::var("MOCK_PODMAN").is_err() {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }

            let uds_result = execute_via_uds(
                &socket_path,
                &WorkerExecuteRequest {
                    job_id: job_id.clone(),
                    node_id: node_id.clone(),
                    slice_id: slice_id.clone(),
                    timeout_secs: req.timeout_secs,
                },
            )
            .await;
            match uds_result {
                Ok(uds_response) => {
                    let _ = report_task_event(&scheduler_endpoint, &job_id, "worker_log", &uds_response.log_line).await;
                    if let Some(cache) = uds_response.cache_path {
                        let _ = report_task_event(&scheduler_endpoint, &job_id, "cache_artifact", &cache).await;
                    }
                    if let Some(ckpt) = uds_response.checkpoint_path {
                        let _ = report_task_event(&scheduler_endpoint, &job_id, "checkpoint_artifact", &ckpt).await;
                    }
                }
                Err(e) => {
                    let _ = report_task_event(&scheduler_endpoint, &job_id, "worker_error", &format!("UDS connection failed: {e}")).await;
                }
            }

            // Cleanup
            let _ = container_child.wait().await;
            
            if fail_all {
                let _ = update_status(&scheduler_endpoint, &job_id, "failed", &node_id, &slice_id).await;
            } else {
                let _ = report_task_event(&scheduler_endpoint, &job_id, "completed", "task execution finished").await;
                let _ = report_completion(&scheduler_endpoint, &job_id, 1.0).await;
            }
            pool.lock().await.release(token);
        });

        Ok(Response::new(ExecuteTaskResponse {
            accepted: true,
            worker_id: worker_id.to_string(),
            slice_id: slice_id_resp,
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
