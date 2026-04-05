use std::sync::Arc;
use std::time::Duration;
use std::{fs, path::PathBuf};

use proto_definitions::scheduler::node_execution_server::NodeExecution;
use proto_definitions::scheduler::{
    scheduler_control_client::SchedulerControlClient, Ack, CompleteTaskRequest, ExecuteTaskRequest,
    ExecuteTaskResponse, ReportTaskEventRequest, UpdateTaskStatusRequest,
};
use tokio::sync::Mutex;
use tonic::{Request, Response, Status};

use crate::uds::{execute_via_uds, WorkerExecuteRequest};
use crate::worker_pool::WorkerPool;

use crate::container_runtime::{ContainerConfig, PodmanRuntime};
use crate::image_manager::ImageManager;
use crate::checkpoint::{
    build_execution_plan, cleanup_checkpoint, restore_checkpoint_context, ResumeStrategy,
};
use proto_definitions::gittins::CheckpointHandle;
use shared_utils::config::RuntimeConfig;

#[cfg(test)]
fn inject_default_runtime_env(
    mut env_vars: std::collections::HashMap<String, String>,
) -> std::collections::HashMap<String, String> {
    inject_default_runtime_env_with_config(&mut env_vars, &RuntimeConfig::default());
    env_vars
}

fn inject_default_runtime_env_with_config(
    env_vars: &mut std::collections::HashMap<String, String>,
    runtime_config: &RuntimeConfig,
) {
    env_vars
        .entry("ZEROTGPU_MODEL_ADAPTER".into())
        .or_insert_with(|| runtime_config.model_adapter.clone());
    if let Some(model_class) = &runtime_config.torch_model_class {
        env_vars
            .entry("ZEROTGPU_TORCH_MODEL_CLASS".into())
            .or_insert_with(|| model_class.clone());
    }
    if let Some(state_dict_path) = &runtime_config.torch_state_dict_path {
        env_vars
            .entry("ZEROTGPU_TORCH_STATE_DICT_PATH".into())
            .or_insert_with(|| state_dict_path.clone());
    }
    env_vars
        .entry("ZEROTGPU_TORCH_DEVICE".into())
        .or_insert_with(|| runtime_config.torch_device.clone());
}

#[derive(Clone)]
pub struct NodeExecutionService {
    pool: Arc<Mutex<WorkerPool>>,
    image_manager: Arc<ImageManager>,
    scheduler_endpoint: Arc<String>,
    runtime_config: RuntimeConfig,
    fail_all: bool,
}

impl NodeExecutionService {
    pub fn new(
        pool: Arc<Mutex<WorkerPool>>,
        image_manager: Arc<ImageManager>,
        scheduler_endpoint: Arc<String>,
        runtime_config: RuntimeConfig,
    ) -> Self {
        Self {
            pool,
            image_manager,
            scheduler_endpoint,
            runtime_config,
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
        let runtime_config = self.runtime_config.clone();

        let checkpoint_handle = CheckpointHandle {
            job_id: job_id.clone(),
            node_id: node_id.clone(),
            checkpoint_path: format!("/tmp/zerotgpu/checkpoints/{job_id}.ckpt"),
        };
        let restore_context = restore_checkpoint_context(&checkpoint_handle).ok();
        let execution_plan = build_execution_plan(Some(&checkpoint_handle), restore_context.as_ref());
        let restore_manifest_path = if matches!(
            execution_plan.strategy,
            ResumeStrategy::HotResume | ResumeStrategy::ReplayResume
        ) {
            let runtime_dir = PathBuf::from(format!("/tmp/zerotgpu/runtime/{}", job_id));
            let manifest_path = runtime_dir.join("restore-plan.json");
            fs::create_dir_all(&runtime_dir)
                .map_err(|e| Status::internal(format!("restore runtime dir failed: {e}")))?;
            fs::write(
                &manifest_path,
                serde_json::to_vec_pretty(&execution_plan)
                    .map_err(|e| Status::internal(format!("serialize restore plan failed: {e}")))?,
            )
            .map_err(|e| Status::internal(format!("write restore plan failed: {e}")))?;
            Some(manifest_path.display().to_string())
        } else {
            None
        };

        // 3. Start Secure OCI Container (Isolation & Security)
        let image_ref = if req.image_ref.is_empty() {
            "zerotgpu-worker:latest".to_string() // Fallback
        } else {
            req.image_ref.clone()
        };

        // Extract GPU device mapping (from slice metadata)
        let gpu_devices = self
            .pool
            .lock()
            .await
            .worker_meta(&slice_id)
            .map(|w| w.cuda_visible_devices.clone())
            .unwrap_or_default();
        let default_worker_gpu_devices = gpu_devices.clone();

        let mut container_child = PodmanRuntime::run_task(ContainerConfig {
            job_id: job_id.clone(),
            image_ref,
            slice_id: slice_id.clone(),
            gpu_devices,
            env_vars: {
                let mut env_vars = req.env_vars;
                inject_default_runtime_env_with_config(&mut env_vars, &runtime_config);
                env_vars
            },
            secrets: req.secrets,
            socket_path_host: socket_path.clone(),
            socket_path_container: "/tmp/zerotgpu/worker.sock".to_string(), // Fixed mount point in container
            timeout_secs: req.timeout_secs,
            worker_command: runtime_config
                .worker_command
                .clone()
                .or_else(|| {
                    runtime_config
                        .worker_runtime_path
                        .clone()
                        .map(|value| {
                            vec![
                                "python3".into(),
                                value,
                                "--worker-id".into(),
                                worker_id.to_string(),
                                "--slice-id".into(),
                                slice_id.clone(),
                                "--socket-path".into(),
                                "/tmp/zerotgpu/worker.sock".into(),
                                "--cuda-visible-devices".into(),
                                default_worker_gpu_devices.clone(),
                            ]
                        })
                }),
            restore_strategy: Some(
                match execution_plan.strategy {
                    ResumeStrategy::FreshStart => "fresh_start",
                    ResumeStrategy::HotResume => "hot_resume",
                    ResumeStrategy::ReplayResume => "replay_resume",
                }
                .into(),
            ),
            restore_checkpoint_path: execution_plan.restore_checkpoint_path.clone(),
            replay_from_layer: Some(execution_plan.replay_from_layer),
            restore_manifest: restore_manifest_path.clone(),
        })
        .await
        .map_err(|e| Status::internal(format!("container start failed: {e}")))?;

        // 4. Wait for worker to be ready (UDS) and execute
        let _ = update_status(&scheduler_endpoint, &job_id, "running", &node_id, &slice_id).await;

        let slice_id_resp = slice_id.clone();
        tokio::spawn(async move {
            if let Some(meta) = &restore_context {
                let _ = report_task_event(
                    &scheduler_endpoint,
                    &job_id,
                    "checkpoint_restored",
                    &serde_json::json!({
                        "job_id": job_id,
                        "layer_index": meta.layer_index,
                        "elapsed_secs": meta.elapsed_secs,
                        "complete": meta.is_complete,
                        "restored": meta.restored,
                        "resume_strategy": match execution_plan.strategy {
                            ResumeStrategy::FreshStart => "fresh_start",
                            ResumeStrategy::HotResume => "hot_resume",
                            ResumeStrategy::ReplayResume => "replay_resume",
                        },
                        "restore_manifest": restore_manifest_path,
                    })
                    .to_string(),
                )
                .await;
            }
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
                    restore_context: restore_context.clone(),
                },
            )
            .await;
            match uds_result {
                Ok(uds_response) => {
                    let _ = report_task_event(
                        &scheduler_endpoint,
                        &job_id,
                        "worker_log",
                        &uds_response.log_line,
                    )
                    .await;
                    if let Some(cache) = uds_response.cache_path {
                        let _ = report_task_event(
                            &scheduler_endpoint,
                            &job_id,
                            "cache_artifact",
                            &cache,
                        )
                        .await;
                    }
                    if let Some(ckpt) = uds_response.checkpoint_path {
                        let _ = report_task_event(
                            &scheduler_endpoint,
                            &job_id,
                            "checkpoint_artifact",
                            &ckpt,
                        )
                        .await;
                    }
                    if let Some(result_payload) = uds_response.result_payload {
                        let parsed_result = serde_json::from_str::<serde_json::Value>(&result_payload)
                            .unwrap_or_else(|_| serde_json::json!({ "message": result_payload }));
                        let _ = report_task_event(
                            &scheduler_endpoint,
                            &job_id,
                            "task_result",
                            &serde_json::json!({
                                "job_id": job_id,
                                "status": "completed",
                                "restore_context": restore_context,
                                "result": parsed_result,
                            })
                            .to_string(),
                        )
                        .await;
                        cleanup_checkpoint(&job_id);
                    }
                }
                Err(e) => {
                    let error_message = format!("UDS connection failed: {e}");
                    let _ = report_task_event(
                        &scheduler_endpoint,
                        &job_id,
                        "worker_log",
                        &error_message,
                    )
                    .await;
                    let _ = report_task_event(
                        &scheduler_endpoint,
                        &job_id,
                        "worker_error",
                        &error_message,
                    )
                    .await;
                    let _ = report_task_event(
                        &scheduler_endpoint,
                        &job_id,
                        "task_result",
                        &serde_json::json!({
                            "job_id": job_id,
                            "status": "failed",
                            "error": error_message,
                        })
                        .to_string(),
                    )
                    .await;
                }
            }

            // Cleanup
            let _ = container_child.wait().await;

            if fail_all {
                let _ = update_status(&scheduler_endpoint, &job_id, "failed", &node_id, &slice_id)
                    .await;
            } else {
                let _ = report_task_event(
                    &scheduler_endpoint,
                    &job_id,
                    "completed",
                    "task execution finished",
                )
                .await;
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

#[cfg(test)]
mod tests {
    use super::{inject_default_runtime_env, inject_default_runtime_env_with_config};
    use std::collections::HashMap;
    use shared_utils::config::RuntimeConfig;

    #[test]
    fn inject_default_runtime_env_sets_defaults_and_preserves_overrides() {
        let mut input = HashMap::new();
        input.insert("ZEROTGPU_MODEL_ADAPTER".into(), "custom:adapter".into());
        input.insert("EXISTING".into(), "value".into());

        let output = inject_default_runtime_env(input);

        assert_eq!(output.get("ZEROTGPU_MODEL_ADAPTER").map(String::as_str), Some("custom:adapter"));
        assert_eq!(output.get("EXISTING").map(String::as_str), Some("value"));
    }

    #[test]
    fn inject_default_runtime_env_uses_runtime_config() {
        let mut input = HashMap::new();
        let runtime_config = RuntimeConfig {
            worker_runtime_path: None,
            worker_command: None,
            model_adapter: "config:adapter".into(),
            torch_model_class: Some("demo.module:Model".into()),
            torch_state_dict_path: Some("/models/demo.pt".into()),
            torch_device: "cuda:0".into(),
        };

        inject_default_runtime_env_with_config(&mut input, &runtime_config);

        assert_eq!(input.get("ZEROTGPU_MODEL_ADAPTER").map(String::as_str), Some("config:adapter"));
        assert_eq!(
            input.get("ZEROTGPU_TORCH_MODEL_CLASS").map(String::as_str),
            Some("demo.module:Model")
        );
        assert_eq!(
            input.get("ZEROTGPU_TORCH_STATE_DICT_PATH").map(String::as_str),
            Some("/models/demo.pt")
        );
        assert_eq!(input.get("ZEROTGPU_TORCH_DEVICE").map(String::as_str), Some("cuda:0"));
    }
}
