use std::sync::Arc;
use std::time::Duration;
use std::{fs, path::PathBuf};

use proto_definitions::scheduler::node_execution_server::NodeExecution;
use proto_definitions::scheduler::{
    Ack, AllowDeviceGrantRequest, AllowDeviceGrantResponse, CompleteTaskRequest,
    ExecuteTaskRequest, ExecuteTaskResponse, GetDeviceGrantRequest, GetSpacePlacementRequest,
    ListDeviceGrantsRequest, ReleaseDeviceGrantRequest, ReportTaskEventRequest,
    RevokeDeviceGrantRequest, RevokeDeviceGrantResponse, StartSpaceRequest, StartSpaceResponse,
    StopSpaceRequest, StopSpaceResponse, UpdateTaskStatusRequest,
    scheduler_control_client::SchedulerControlClient,
};
use tokio::sync::Mutex;
use tonic::{Request, Response, Status};

use crate::uds::{WorkerExecuteRequest, execute_via_uds};
use crate::worker_pool::WorkerPool;

use crate::checkpoint::{
    ResumeStrategy, build_execution_plan, cleanup_checkpoint, restore_checkpoint_context,
};
use crate::container_runtime::{
    ContainerConfig, PodmanRuntime, SpaceContainerConfig, space_cgroup_key, validate_space_config,
};
use crate::image_manager::ImageManager;
use proto_definitions::gittins::CheckpointHandle;
use shared_utils::config::{GrpcTlsConfig, RuntimeConfig};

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
    grpc_tls: GrpcTlsConfig,
    node_id: Option<String>,
    device_access: Option<Arc<crate::device_access::DeviceAccessController>>,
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
            grpc_tls: GrpcTlsConfig::default(),
            node_id: None,
            device_access: None,
            runtime_config,
            fail_all: false,
        }
    }

    pub fn with_fail_all(mut self, fail_all: bool) -> Self {
        self.fail_all = fail_all;
        self
    }

    pub fn with_node_id(mut self, node_id: String) -> Self {
        self.node_id = Some(node_id);
        self
    }

    pub fn with_device_access(
        mut self,
        device_access: Arc<crate::device_access::DeviceAccessController>,
    ) -> Self {
        self.device_access = Some(device_access);
        self
    }

    pub fn with_grpc_tls(mut self, grpc_tls: GrpcTlsConfig) -> Self {
        self.grpc_tls = grpc_tls;
        self
    }

    async fn scheduler_client(
        &self,
    ) -> Result<SchedulerControlClient<tonic::transport::Channel>, Status> {
        let channel = self
            .grpc_tls
            .connect_with_server_name(
                self.scheduler_endpoint.as_ref(),
                self.grpc_tls.scheduler_server_name.as_deref(),
            )
            .await
            .map_err(|error| {
                Status::unavailable(format!("scheduler connection failed: {error}"))
            })?;
        Ok(SchedulerControlClient::new(channel))
    }

    fn remove_space_device_policy(&self, path: Option<&std::path::Path>) -> Result<(), Status> {
        let (Some(path), Some(controller)) = (path, self.device_access.as_ref()) else {
            return Ok(());
        };
        controller.remove_space(path).map_err(|error| {
            Status::internal(format!("failed to remove Space GPU device policy: {error}"))
        })
    }

    async fn drain_space_gpu_grants(
        &self,
        space_id: &str,
        revision: u64,
        epoch: u64,
    ) -> Result<(), Status> {
        let node_id = self
            .node_id
            .as_deref()
            .ok_or_else(|| Status::failed_precondition("Node Agent identity is not configured"))?;
        let mut scheduler = self.scheduler_client().await?;
        let grants = tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.list_device_grants(ListDeviceGrantsRequest {
                space_id: space_id.to_string(),
                node_id: node_id.to_string(),
            }),
        )
        .await
        .map_err(|_| Status::unavailable("scheduler GPU grant listing timed out"))?
        .map_err(|error| {
            Status::unavailable(format!("scheduler GPU grant listing failed: {error}"))
        })?
        .into_inner()
        .grants;

        for persisted in grants {
            let Some(grant) = persisted.grant else {
                return Err(Status::data_loss(
                    "scheduler returned a GPU grant without details",
                ));
            };
            if grant.space_revision != revision || grant.space_epoch != epoch {
                continue;
            }
            if matches!(
                grant.state.as_str(),
                "released" | "failed" | "expired" | "rejected"
            ) {
                continue;
            }
            if grant.state == "running" {
                let controller = self.device_access.as_ref().ok_or_else(|| {
                    Status::failed_precondition("cgroup v2 device revocation is unavailable")
                })?;
                let container_cgroup =
                    PodmanRuntime::space_container_cgroup_path(space_id, revision, epoch)
                        .await
                        .map_err(|error| {
                            Status::failed_precondition(format!(
                                "Space container cgroup lookup failed: {error}"
                            ))
                        })?;
                let grant_cgroup = controller
                    .grant_cgroup_path(&container_cgroup, &grant.grant_id)
                    .map_err(|error| Status::failed_precondition(error.to_string()))?;
                controller.revoke_process(&grant_cgroup).map_err(|error| {
                    Status::internal(format!("GPU process revocation failed: {error}"))
                })?;
                let revoked = tokio::time::timeout(
                    Duration::from_secs(5),
                    scheduler.revoke_device_grant(RevokeDeviceGrantRequest {
                        quota_scope_id: persisted.quota_scope_id.clone(),
                        token_hash: persisted.token_hash.clone(),
                        grant_id: grant.grant_id.clone(),
                        space_id: space_id.to_string(),
                        space_revision: revision,
                        space_epoch: epoch,
                        node_id: node_id.to_string(),
                    }),
                )
                .await
                .map_err(|_| Status::unavailable("scheduler GPU revocation commit timed out"))?
                .map_err(|error| {
                    Status::unavailable(format!("scheduler GPU revocation commit failed: {error}"))
                })?
                .into_inner();
                if !revoked.found || !revoked.revoked {
                    return Err(Status::failed_precondition(
                        "scheduler did not confirm GPU grant revocation",
                    ));
                }
            }
            let released = tokio::time::timeout(
                Duration::from_secs(5),
                scheduler.release_device_grant(ReleaseDeviceGrantRequest {
                    quota_scope_id: persisted.quota_scope_id,
                    token_hash: persisted.token_hash,
                    grant_id: grant.grant_id,
                    space_id: space_id.to_string(),
                    space_revision: revision,
                    space_epoch: epoch,
                    fail: true,
                }),
            )
            .await
            .map_err(|_| Status::unavailable("scheduler GPU release timed out"))?
            .map_err(|error| Status::unavailable(format!("scheduler GPU release failed: {error}")))?
            .into_inner();
            if !released.found {
                return Err(Status::failed_precondition(
                    "scheduler did not confirm GPU grant release",
                ));
            }
        }
        Ok(())
    }

    async fn validate_space_placement(
        &self,
        space_id: &str,
        revision: u64,
        epoch: u64,
        accepted_states: &[&str],
    ) -> Result<(), Status> {
        let mut client = self.scheduler_client().await?;
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            client.get_space_placement(GetSpacePlacementRequest {
                space_id: space_id.into(),
            }),
        )
        .await
        .map_err(|_| Status::unavailable("scheduler placement lookup timed out"))?
        .map_err(|error| {
            Status::unavailable(format!("scheduler placement lookup failed: {error}"))
        })?
        .into_inner();
        if !response.found
            || response.space_id != space_id
            || response.revision != revision
            || response.epoch != epoch
            || !accepted_states.contains(&response.state.as_str())
            || self
                .node_id
                .as_deref()
                .is_some_and(|node_id| response.node_id != node_id)
        {
            return Err(Status::failed_precondition(
                "Space placement is stale or does not authorize this Node Agent operation",
            ));
        }
        Ok(())
    }
}

#[tonic::async_trait]
impl NodeExecution for NodeExecutionService {
    async fn start_space(
        &self,
        request: Request<StartSpaceRequest>,
    ) -> Result<Response<StartSpaceResponse>, Status> {
        let req = request.into_inner();
        if req.space_id.trim().is_empty()
            || req.revision == 0
            || req.epoch == 0
            || req.image_ref.trim().is_empty()
        {
            return Err(Status::invalid_argument(
                "space_id, non-zero revision and epoch, and image_ref are required",
            ));
        }
        self.validate_space_placement(
            &req.space_id,
            req.revision,
            req.epoch,
            &["starting", "ready"],
        )
        .await?;
        let (gpu_cdi_devices, device_cgroup_parent) = if req.zero_gpu_enabled {
            let mut devices = self
                .pool
                .lock()
                .await
                .workers()
                .into_iter()
                .map(|worker| worker.cdi_device)
                .collect::<Vec<_>>();
            devices.sort();
            devices.dedup();
            if devices.is_empty() {
                return Err(Status::failed_precondition(
                    "ZeroGPU Space requires a non-empty discovered GPU CDI inventory",
                ));
            }
            if !crate::container_runtime::mock_podman_mode_enabled() {
                for device in &devices {
                    crate::device_access::cdi_device_nodes(device).map_err(|error| {
                        Status::failed_precondition(format!(
                            "ZeroGPU Space CDI device inventory is invalid: {error}"
                        ))
                    })?;
                }
            }
            let space_key = space_cgroup_key(&req.space_id, req.revision, req.epoch)
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            if crate::container_runtime::mock_podman_mode_enabled() {
                (
                    devices,
                    Some(PathBuf::from("/sys/fs/cgroup/zerotgpu/spaces").join(space_key)),
                )
            } else {
                let controller = self.device_access.as_ref().ok_or_else(|| {
                    Status::failed_precondition(
                        "ZeroGPU Space startup requires an active cgroup v2 device controller",
                    )
                })?;
                let path = controller.prepare_space(&space_key).map_err(|error| {
                    Status::internal(format!(
                        "failed to prepare deny-by-default GPU policy: {error}"
                    ))
                })?;
                (devices, Some(path))
            }
        } else {
            (Vec::new(), None)
        };
        let config = SpaceContainerConfig {
            space_id: req.space_id.clone(),
            revision: req.revision,
            epoch: req.epoch,
            image_ref: req.image_ref.clone(),
            env_vars: req.env_vars,
            device_api_url: req.device_api_url.clone(),
            zero_gpu_enabled: req.zero_gpu_enabled,
            app_port: u16::try_from(req.app_port)
                .map_err(|_| Status::invalid_argument("app_port must fit in 16 bits"))?,
            gpu_cdi_devices,
            device_cgroup_parent: device_cgroup_parent.clone(),
        };
        if let Err(error) = validate_space_config(&config) {
            self.remove_space_device_policy(device_cgroup_parent.as_deref())?;
            return Err(Status::invalid_argument(error.to_string()));
        }
        self.image_manager
            .ensure_image_exists(&config.image_ref)
            .await
            .map_err(|error| {
                if let Err(cleanup_error) =
                    self.remove_space_device_policy(device_cgroup_parent.as_deref())
                {
                    tracing::error!(error = %cleanup_error, "failed to clean up GPU policy after image pull failure");
                }
                Status::internal(format!("failed to pull Space image: {error}"))
            })?;
        self.validate_space_placement(
            &config.space_id,
            config.revision,
            config.epoch,
            &["starting", "ready"],
        )
        .await?;
        let handle = match PodmanRuntime::start_space(config).await {
            Ok(handle) => handle,
            Err(error) => {
                if let Err(cleanup_error) =
                    PodmanRuntime::stop_space(&req.space_id, req.revision, req.epoch).await
                {
                    tracing::error!(
                        space_id = %req.space_id,
                        error = %cleanup_error,
                        "failed to stop partially started Space container"
                    );
                }
                if let Err(cleanup_error) =
                    self.remove_space_device_policy(device_cgroup_parent.as_deref())
                {
                    tracing::error!(error = %cleanup_error, "failed to clean up GPU policy after Space startup failure");
                }
                return Err(Status::internal(format!(
                    "failed to start Space container: {error}"
                )));
            }
        };
        if let Err(error) = self
            .validate_space_placement(
                &req.space_id,
                req.revision,
                req.epoch,
                &["starting", "ready"],
            )
            .await
        {
            if let Err(cleanup_error) =
                PodmanRuntime::stop_space(&req.space_id, req.revision, req.epoch).await
            {
                tracing::error!(
                    space_id = %req.space_id,
                    epoch = req.epoch,
                    error = %cleanup_error,
                    "failed to clean up stale Space container after placement validation"
                );
            }
            if let Err(cleanup_error) =
                self.remove_space_device_policy(device_cgroup_parent.as_deref())
            {
                tracing::error!(
                    space_id = %req.space_id,
                    epoch = req.epoch,
                    error = %cleanup_error,
                    "failed to remove stale Space GPU device policy"
                );
            }
            return Err(error);
        }
        Ok(Response::new(StartSpaceResponse {
            accepted: true,
            container_id: handle.container_id,
            container_name: handle.container_name,
        }))
    }

    async fn stop_space(
        &self,
        request: Request<StopSpaceRequest>,
    ) -> Result<Response<StopSpaceResponse>, Status> {
        let req = request.into_inner();
        if req.space_id.trim().is_empty() || req.revision == 0 || req.epoch == 0 {
            return Err(Status::invalid_argument(
                "space_id and non-zero revision and epoch are required",
            ));
        }
        self.validate_space_placement(
            &req.space_id,
            req.revision,
            req.epoch,
            &["stopping", "stopped"],
        )
        .await?;
        self.drain_space_gpu_grants(&req.space_id, req.revision, req.epoch)
            .await?;
        let stopped = PodmanRuntime::stop_space(&req.space_id, req.revision, req.epoch)
            .await
            .map_err(|error| {
                Status::internal(format!("failed to stop Space container: {error}"))
            })?;
        let space_key = space_cgroup_key(&req.space_id, req.revision, req.epoch)
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        if let Some(controller) = &self.device_access {
            let path = crate::device_access::DeviceAccessController::space_cgroup_path(&space_key)
                .map_err(|error| Status::internal(error.to_string()))?;
            controller.remove_space(&path).map_err(|error| {
                Status::internal(format!("failed to remove Space GPU policy: {error}"))
            })?;
        }
        Ok(Response::new(StopSpaceResponse { stopped }))
    }

    async fn authorize_device_grant(
        &self,
        request: Request<AllowDeviceGrantRequest>,
    ) -> Result<Response<AllowDeviceGrantResponse>, Status> {
        let req = request.into_inner();
        if req.quota_scope_id.trim().is_empty()
            || req.token_hash.len() != 64
            || !req.token_hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            || req.grant_id.trim().is_empty()
            || req.space_id.trim().is_empty()
            || req.space_revision == 0
            || req.space_epoch == 0
            || req.pid <= 1
        {
            return Err(Status::invalid_argument(
                "GPU grant identity and a non-init PID are required",
            ));
        }
        let node_id = self
            .node_id
            .as_deref()
            .ok_or_else(|| Status::failed_precondition("Node Agent identity is not configured"))?;
        if req.node_id != node_id {
            return Err(Status::permission_denied(
                "GPU grant request targets a different Node Agent",
            ));
        }
        self.validate_space_placement(
            &req.space_id,
            req.space_revision,
            req.space_epoch,
            &["ready"],
        )
        .await?;
        let mut scheduler = self.scheduler_client().await?;
        let grant = tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.get_device_grant(GetDeviceGrantRequest {
                quota_scope_id: req.quota_scope_id.clone(),
                token_hash: req.token_hash.clone(),
            }),
        )
        .await
        .map_err(|_| Status::unavailable("scheduler grant lookup timed out"))?
        .map_err(|error| Status::unavailable(format!("scheduler grant lookup failed: {error}")))?
        .into_inner();
        if !grant.found
            || grant.grant_id != req.grant_id
            || grant.space_id != req.space_id
            || grant.space_revision != req.space_revision
            || grant.space_epoch != req.space_epoch
            || grant.node_id != node_id
            || grant.device_uuid.is_empty()
        {
            return Err(Status::not_found(
                "GPU grant does not match this Space placement",
            ));
        }
        let already_allowed = grant.state == "running" && grant.pid == req.pid;
        if grant.state != "admitted" && !already_allowed {
            return Err(Status::failed_precondition(
                "GPU grant is not awaiting authorization for this PID",
            ));
        }
        if grant.state == "running" && grant.pid != req.pid {
            return Err(Status::already_exists(
                "GPU grant is already bound to another PID",
            ));
        }

        let worker = self
            .pool
            .lock()
            .await
            .workers()
            .into_iter()
            .find(|worker| worker.cuda_visible_devices == grant.device_uuid)
            .ok_or_else(|| {
                Status::failed_precondition(
                    "scheduled GPU UUID is no longer present in the Node Agent inventory",
                )
            })?;
        let device_nodes =
            crate::device_access::cdi_device_nodes(&worker.cdi_device).map_err(|error| {
                Status::failed_precondition(format!("invalid GPU CDI inventory: {error}"))
            })?;
        let container_cgroup = PodmanRuntime::space_container_cgroup_path(
            &req.space_id,
            req.space_revision,
            req.space_epoch,
        )
        .await
        .map_err(|error| {
            Status::failed_precondition(format!("Space container cgroup lookup failed: {error}"))
        })?;
        let controller = self.device_access.as_ref().ok_or_else(|| {
            Status::failed_precondition("cgroup v2 device authorization is unavailable")
        })?;
        let grant_cgroup = controller
            .authorize_process(&container_cgroup, &req.grant_id, req.pid, &device_nodes)
            .map_err(|error| {
                Status::permission_denied(format!("GPU process authorization failed: {error}"))
            })?;

        if already_allowed {
            return Ok(Response::new(AllowDeviceGrantResponse {
                found: true,
                allowed: true,
                already_allowed: true,
            }));
        }
        let commit_result = tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.allow_device_grant(req.clone()),
        )
        .await;
        let committed = match commit_result {
            Ok(Ok(response)) => response.into_inner(),
            Ok(Err(error)) => {
                controller.revoke_process(&grant_cgroup).map_err(|cleanup_error| {
                    Status::internal(format!(
                        "scheduler rejected GPU authorization ({error}); rollback failed: {cleanup_error}"
                    ))
                })?;
                return Err(Status::failed_precondition(format!(
                    "scheduler rejected GPU authorization: {error}"
                )));
            }
            Err(_) => {
                controller
                    .revoke_process(&grant_cgroup)
                    .map_err(|cleanup_error| {
                        Status::internal(format!(
                            "scheduler authorization timed out; rollback failed: {cleanup_error}"
                        ))
                    })?;
                return Err(Status::unavailable(
                    "scheduler authorization commit timed out",
                ));
            }
        };
        if !committed.found || !committed.allowed {
            controller.revoke_process(&grant_cgroup).map_err(|error| {
                Status::internal(format!("GPU authorization rollback failed: {error}"))
            })?;
            return Err(Status::failed_precondition(
                "scheduler did not commit GPU process authorization",
            ));
        }
        Ok(Response::new(AllowDeviceGrantResponse {
            found: true,
            allowed: true,
            already_allowed: committed.already_allowed,
        }))
    }

    async fn revoke_device_grant(
        &self,
        request: Request<RevokeDeviceGrantRequest>,
    ) -> Result<Response<RevokeDeviceGrantResponse>, Status> {
        let req = request.into_inner();
        if req.quota_scope_id.trim().is_empty()
            || req.token_hash.len() != 64
            || !req.token_hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            || req.grant_id.trim().is_empty()
            || req.space_id.trim().is_empty()
            || req.space_revision == 0
            || req.space_epoch == 0
        {
            return Err(Status::invalid_argument(
                "invalid GPU grant revocation identity",
            ));
        }
        let node_id = self
            .node_id
            .as_deref()
            .ok_or_else(|| Status::failed_precondition("Node Agent identity is not configured"))?;
        if req.node_id != node_id {
            return Err(Status::permission_denied(
                "GPU grant request targets a different Node Agent",
            ));
        }
        self.validate_space_placement(
            &req.space_id,
            req.space_revision,
            req.space_epoch,
            &["ready", "stopping", "stopped"],
        )
        .await?;
        let mut scheduler = self.scheduler_client().await?;
        let grant = tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.get_device_grant(GetDeviceGrantRequest {
                quota_scope_id: req.quota_scope_id.clone(),
                token_hash: req.token_hash.clone(),
            }),
        )
        .await
        .map_err(|_| Status::unavailable("scheduler grant lookup timed out"))?
        .map_err(|error| Status::unavailable(format!("scheduler grant lookup failed: {error}")))?
        .into_inner();
        if !grant.found
            || grant.grant_id != req.grant_id
            || grant.space_id != req.space_id
            || grant.space_revision != req.space_revision
            || grant.space_epoch != req.space_epoch
            || grant.node_id != node_id
        {
            return Err(Status::not_found(
                "GPU grant does not match this Node Agent",
            ));
        }
        if grant.state != "running" && grant.state != "revoked" {
            return Err(Status::failed_precondition(
                "GPU grant is not running and cannot be revoked",
            ));
        }
        let controller = self.device_access.as_ref().ok_or_else(|| {
            Status::failed_precondition("cgroup v2 device revocation is unavailable")
        })?;
        let container_cgroup = PodmanRuntime::space_container_cgroup_path(
            &req.space_id,
            req.space_revision,
            req.space_epoch,
        )
        .await
        .map_err(|error| {
            Status::failed_precondition(format!("Space container cgroup lookup failed: {error}"))
        })?;
        let grant_cgroup = controller
            .grant_cgroup_path(&container_cgroup, &req.grant_id)
            .map_err(|error| Status::failed_precondition(error.to_string()))?;
        controller
            .revoke_process(&grant_cgroup)
            .map_err(|error| Status::internal(format!("GPU process revocation failed: {error}")))?;
        let revoked =
            tokio::time::timeout(Duration::from_secs(5), scheduler.revoke_device_grant(req))
                .await
                .map_err(|_| Status::unavailable("scheduler revocation commit timed out"))?
                .map_err(|error| {
                    Status::failed_precondition(format!(
                        "scheduler rejected GPU revocation: {error}"
                    ))
                })?
                .into_inner();
        if !revoked.found || !revoked.revoked {
            return Err(Status::failed_precondition(
                "scheduler did not commit GPU revocation",
            ));
        }
        Ok(Response::new(revoked))
    }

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

        let job_id = req.job_id.clone();
        let node_id = req.node_id.clone();
        let checkpoint_handle = CheckpointHandle {
            job_id: job_id.clone(),
            node_id: node_id.clone(),
            checkpoint_path: format!("/tmp/zerotgpu/checkpoints/{job_id}.ckpt"),
        };
        let restore_context = restore_checkpoint_context(&checkpoint_handle).ok();
        let execution_plan =
            build_execution_plan(Some(&checkpoint_handle), restore_context.as_ref());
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

        // 2. Dispatch a worker slot
        let (token, gpu_devices, cdi_device) = {
            let mut pool = self.pool.lock().await;
            let (gpu_devices, cdi_device) = pool
                .worker_meta(&req.slice_id)
                .map(|worker| {
                    (
                        worker.cuda_visible_devices.clone(),
                        worker.cdi_device.clone(),
                    )
                })
                .ok_or_else(|| {
                    Status::failed_precondition(format!(
                        "requested MIG slot {} has no discovered worker metadata",
                        req.slice_id
                    ))
                })?;
            let token = pool
                .dispatch_execute(&req.slice_id, &req.job_id, req.timeout_secs)
                .ok_or_else(|| Status::resource_exhausted("worker unavailable"))?;
            (token, gpu_devices, cdi_device)
        };
        let default_worker_gpu_devices = gpu_devices.clone();

        let scheduler_endpoint = self.scheduler_endpoint.clone();
        let pool = self.pool.clone();
        let worker_id = token.worker_id;
        let slice_id = token.slice_id.clone();
        let socket_path = token.socket_path.clone();
        let fail_all = self.fail_all;
        let runtime_config = self.runtime_config.clone();

        // 3. Start Secure OCI Container (Isolation & Security)
        let image_ref = if req.image_ref.is_empty() {
            "zerotgpu-worker:latest".to_string() // Fallback
        } else {
            req.image_ref.clone()
        };

        let task_started = tokio::time::Instant::now();
        let container_result = PodmanRuntime::run_task(ContainerConfig {
            job_id: job_id.clone(),
            image_ref,
            slice_id: slice_id.clone(),
            gpu_devices,
            cdi_device,
            env_vars: {
                let mut env_vars = req.env_vars;
                inject_default_runtime_env_with_config(&mut env_vars, &runtime_config);
                env_vars
            },
            secrets: req.secrets,
            socket_path_host: socket_path.clone(),
            socket_path_container: "/tmp/zerotgpu/worker.sock".to_string(), // Fixed mount point in container
            timeout_secs: req.timeout_secs,
            worker_command: runtime_config.worker_command.clone().or_else(|| {
                runtime_config.worker_runtime_path.clone().map(|value| {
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
        .await;
        let mut container_child = match container_result {
            Ok(child) => child,
            Err(error) => {
                self.pool.lock().await.release(token);
                return Err(Status::internal(format!("container start failed: {error}")));
            }
        };

        // 4. Wait for worker to be ready (UDS) and execute
        if let Err(error) = update_status(
            &self.grpc_tls,
            &scheduler_endpoint,
            &job_id,
            "running",
            &node_id,
            &slice_id,
            0.0,
        )
        .await
        {
            tracing::warn!(job_id = %job_id, error = %error, "failed to report running task status");
        }

        let slice_id_resp = slice_id.clone();
        let grpc_tls = self.grpc_tls.clone();
        tokio::spawn(async move {
            let task_deadline = task_started + Duration::from_secs(req.timeout_secs.max(1));
            if let Some(meta) = &restore_context {
                let _ = report_task_event(
                    &grpc_tls,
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
                &grpc_tls,
                &scheduler_endpoint,
                &job_id,
                "container_started",
                &format!("container for job {job_id} started on {slice_id}"),
            )
            .await;

            // Wait for the container to actually start the UDS listener
            // (In a real system, we might retry or use a readiness probe)
            if !crate::container_runtime::mock_podman_mode_enabled() {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }

            let uds_result = match tokio::time::timeout_at(
                task_deadline,
                execute_via_uds(
                    &socket_path,
                    &WorkerExecuteRequest {
                        job_id: job_id.clone(),
                        node_id: node_id.clone(),
                        slice_id: slice_id.clone(),
                        timeout_secs: req.timeout_secs,
                        restore_context: restore_context.clone(),
                    },
                ),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => Err(anyhow::anyhow!(
                    "worker execution exceeded the {} second task deadline",
                    req.timeout_secs.max(1)
                )),
            };
            let worker_result = match uds_result {
                Ok(uds_response) => {
                    let _ = report_task_event(
                        &grpc_tls,
                        &scheduler_endpoint,
                        &job_id,
                        "worker_log",
                        &uds_response.log_line,
                    )
                    .await;
                    if let Some(cache) = uds_response.cache_path {
                        let _ = report_task_event(
                            &grpc_tls,
                            &scheduler_endpoint,
                            &job_id,
                            "cache_artifact",
                            &cache,
                        )
                        .await;
                    }
                    if let Some(ckpt) = uds_response.checkpoint_path {
                        let _ = report_task_event(
                            &grpc_tls,
                            &scheduler_endpoint,
                            &job_id,
                            "checkpoint_artifact",
                            &ckpt,
                        )
                        .await;
                    }
                    if let Some(result_payload) = uds_response.result_payload {
                        let parsed_result =
                            serde_json::from_str::<serde_json::Value>(&result_payload)
                                .unwrap_or_else(
                                    |_| serde_json::json!({ "message": result_payload }),
                                );
                        let _ = report_task_event(
                            &grpc_tls,
                            &scheduler_endpoint,
                            &job_id,
                            "task_result",
                            &serde_json::json!({
                                "job_id": job_id,
                                "restore_context": restore_context,
                                "result": parsed_result,
                            })
                            .to_string(),
                        )
                        .await;
                    }
                    if uds_response.accepted {
                        Ok(true)
                    } else {
                        Err("worker rejected task execution".to_string())
                    }
                }
                Err(e) => {
                    let error_message = format!("UDS connection failed: {e}");
                    let _ = report_task_event(
                        &grpc_tls,
                        &scheduler_endpoint,
                        &job_id,
                        "worker_log",
                        &error_message,
                    )
                    .await;
                    let _ = report_task_event(
                        &grpc_tls,
                        &scheduler_endpoint,
                        &job_id,
                        "worker_error",
                        &error_message,
                    )
                    .await;
                    let _ = report_task_event(
                        &grpc_tls,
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
                    Err(error_message)
                }
            };

            // Cleanup
            let (container_result, container_stopped) = match tokio::time::timeout_at(
                task_deadline,
                container_child.wait(),
            )
            .await
            {
                Ok(Ok(status)) => (Ok(status.success()), true),
                Ok(Err(error)) => (
                    Err(format!("failed to wait for task container: {error}")),
                    false,
                ),
                Err(_) => {
                    let container_stop_confirmed = match PodmanRuntime::stop_task(&job_id).await {
                        Ok(()) => true,
                        Err(error) => {
                            tracing::warn!(job_id = %job_id, error = %error, "failed to stop timed-out task container");
                            false
                        }
                    };
                    match tokio::time::timeout(Duration::from_secs(10), container_child.wait())
                        .await
                    {
                        Ok(Ok(_)) => (
                            Err("task container exceeded its execution deadline".into()),
                            container_stop_confirmed,
                        ),
                        Ok(Err(error)) => (
                            Err(format!(
                                "failed to wait for stopped task container: {error}"
                            )),
                            false,
                        ),
                        Err(_) => {
                            if let Err(error) = container_child.kill().await {
                                tracing::warn!(job_id = %job_id, error = %error, "failed to kill timed-out podman process");
                            }
                            let _ = tokio::time::timeout(
                                Duration::from_secs(2),
                                container_child.wait(),
                            )
                            .await;
                            (
                                Err("task container did not stop after timeout".into()),
                                container_stop_confirmed,
                            )
                        }
                    }
                }
            };
            if container_stopped {
                pool.lock().await.release(token);
            } else {
                tracing::error!(job_id = %job_id, slice_id = %slice_id, "retaining local MIG slot because container termination could not be confirmed");
            }
            let actual_secs = task_started.elapsed().as_secs_f64();
            match classify_task_outcome(fail_all, worker_result, container_result) {
                Ok(()) => {
                    cleanup_checkpoint(&job_id);
                    if let Err(error) = report_task_event(
                        &grpc_tls,
                        &scheduler_endpoint,
                        &job_id,
                        "completed",
                        "task execution finished",
                    )
                    .await
                    {
                        tracing::warn!(job_id = %job_id, error = %error, "failed to report task completion event");
                    }
                    if let Err(error) =
                        report_completion(&grpc_tls, &scheduler_endpoint, &job_id, actual_secs)
                            .await
                    {
                        tracing::error!(job_id = %job_id, error = %error, "failed to report task completion");
                    }
                }
                Err(reason) => {
                    if let Err(error) = update_status(
                        &grpc_tls,
                        &scheduler_endpoint,
                        &job_id,
                        "failed",
                        &node_id,
                        &slice_id,
                        actual_secs,
                    )
                    .await
                    {
                        tracing::error!(job_id = %job_id, error = %error, "failed to report task failure");
                    }
                    if let Err(error) = report_task_event(
                        &grpc_tls,
                        &scheduler_endpoint,
                        &job_id,
                        "worker_error",
                        &reason,
                    )
                    .await
                    {
                        tracing::warn!(job_id = %job_id, error = %error, "failed to report task failure event");
                    }
                }
            }
        });

        Ok(Response::new(ExecuteTaskResponse {
            accepted: true,
            worker_id: worker_id.to_string(),
            slice_id: slice_id_resp,
        }))
    }
}

fn classify_task_outcome(
    force_failure: bool,
    worker_result: Result<bool, String>,
    container_result: Result<bool, String>,
) -> Result<(), String> {
    if force_failure {
        return Err("task failed by configured test override".into());
    }
    match worker_result {
        Err(reason) => Err(reason),
        Ok(false) => Err("worker rejected task execution".into()),
        Ok(true) => match container_result {
            Ok(true) => Ok(()),
            Ok(false) => Err("task container exited unsuccessfully".into()),
            Err(reason) => Err(reason),
        },
    }
}

async fn report_completion(
    grpc_tls: &GrpcTlsConfig,
    scheduler_endpoint: &str,
    job_id: &str,
    actual_secs: f64,
) -> Result<Ack, tonic::Status> {
    let channel = grpc_tls
        .connect_with_server_name(
            scheduler_endpoint,
            grpc_tls.scheduler_server_name.as_deref(),
        )
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    let mut client = SchedulerControlClient::new(channel);
    let response = client
        .complete_task(CompleteTaskRequest {
            job_id: job_id.into(),
            actual_secs,
        })
        .await?;
    Ok(response.into_inner())
}

async fn update_status(
    grpc_tls: &GrpcTlsConfig,
    scheduler_endpoint: &str,
    job_id: &str,
    status: &str,
    node_id: &str,
    slice_id: &str,
    actual_secs: f64,
) -> Result<Ack, tonic::Status> {
    let channel = grpc_tls
        .connect_with_server_name(
            scheduler_endpoint,
            grpc_tls.scheduler_server_name.as_deref(),
        )
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    let mut client = SchedulerControlClient::new(channel);
    let response = client
        .update_task_status(UpdateTaskStatusRequest {
            job_id: job_id.into(),
            status: status.into(),
            node_id: node_id.into(),
            slice_id: slice_id.into(),
            actual_secs: Some(actual_secs),
        })
        .await?;
    Ok(response.into_inner())
}

async fn report_task_event(
    grpc_tls: &GrpcTlsConfig,
    scheduler_endpoint: &str,
    job_id: &str,
    kind: &str,
    message: &str,
) -> Result<Ack, tonic::Status> {
    let channel = grpc_tls
        .connect_with_server_name(
            scheduler_endpoint,
            grpc_tls.scheduler_server_name.as_deref(),
        )
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    let mut client = SchedulerControlClient::new(channel);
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
    use super::{
        classify_task_outcome, inject_default_runtime_env, inject_default_runtime_env_with_config,
    };
    use shared_utils::config::RuntimeConfig;
    use std::collections::HashMap;

    #[test]
    fn inject_default_runtime_env_sets_defaults_and_preserves_overrides() {
        let mut input = HashMap::new();
        input.insert("ZEROTGPU_MODEL_ADAPTER".into(), "custom:adapter".into());
        input.insert("EXISTING".into(), "value".into());

        let output = inject_default_runtime_env(input);

        assert_eq!(
            output.get("ZEROTGPU_MODEL_ADAPTER").map(String::as_str),
            Some("custom:adapter")
        );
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

        assert_eq!(
            input.get("ZEROTGPU_MODEL_ADAPTER").map(String::as_str),
            Some("config:adapter")
        );
        assert_eq!(
            input.get("ZEROTGPU_TORCH_MODEL_CLASS").map(String::as_str),
            Some("demo.module:Model")
        );
        assert_eq!(
            input
                .get("ZEROTGPU_TORCH_STATE_DICT_PATH")
                .map(String::as_str),
            Some("/models/demo.pt")
        );
        assert_eq!(
            input.get("ZEROTGPU_TORCH_DEVICE").map(String::as_str),
            Some("cuda:0")
        );
    }

    #[test]
    fn task_is_completed_only_after_worker_and_container_succeed() {
        assert_eq!(classify_task_outcome(false, Ok(true), Ok(true)), Ok(()));
        assert!(classify_task_outcome(false, Err("worker unavailable".into()), Ok(true)).is_err());
        assert!(classify_task_outcome(false, Ok(true), Ok(false)).is_err());
        assert!(classify_task_outcome(true, Ok(true), Ok(true)).is_err());
    }
}
