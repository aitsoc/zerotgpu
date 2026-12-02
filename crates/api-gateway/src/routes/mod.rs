use std::sync::Arc;
use std::{
    collections::HashMap,
    time::{Duration, Instant, SystemTime},
};

use crate::auth::tier_from_bearer;
use crate::backpressure::{AdmissionDecision, decide, decide_admission};
use crate::device_identity::{issue_device_identity, verify_device_identity};
use crate::rpc_wrapper::{
    fetch_cluster_status_with_retry, get_task_events_with_retry, get_task_status_with_retry,
    stream_task_events_with_timeout, submit_task_with_retry,
};
use crate::scheduler_client_pool::SchedulerClientPool;
use crate::space_store::{SpaceAuditFilter, SpaceAuditRecord, SpaceRecord, SpaceStore};
use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::{get, post},
};
use futures::stream;
use proto_definitions::scheduler::{
    AllowDeviceGrantRequest, ClaimSpacePlacementRequest, EnqueueDeviceScheduleTicketRequest,
    GetDeviceGrantRequest, GetDeviceScheduleTicketRequest, GetSpacePlacementRequest,
    ReleaseDeviceGrantRequest, RevokeDeviceGrantRequest, ScheduleDeviceGrantRequest,
    StartSpaceRequest, StopSpaceRequest, SubmitTaskRequest, TransitionSpacePlacementRequest,
    node_execution_client::NodeExecutionClient, scheduler_control_client::SchedulerControlClient,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use shared_utils::config::GatewayConfig;
use std::convert::Infallible;
use tokio::sync::RwLock;
use tokio_stream::StreamExt;
use tonic::transport::Channel;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub scheduler_client_pool: Arc<SchedulerClientPool>,
    pub gateway_config: GatewayConfig,
    pub spaces: Arc<RwLock<HashMap<String, SpaceStatus>>>,
    pub space_store: Arc<dyn SpaceStore>,
}

async fn connect_node_execution(
    state: &AppState,
    endpoint: &str,
) -> anyhow::Result<NodeExecutionClient<Channel>> {
    let channel = state
        .gateway_config
        .grpc_tls
        .connect_with_server_name(
            endpoint,
            state
                .gateway_config
                .grpc_tls
                .node_agent_server_name
                .as_deref(),
        )
        .await?;
    Ok(NodeExecutionClient::new(channel))
}

async fn startup_report(
    Path(identity_token): Path<String>,
    State(state): State<AppState>,
) -> Response {
    let identity = match verify_device_identity(
        &state.gateway_config.device_api_signing_secret,
        &identity_token,
    ) {
        Ok(identity) => identity,
        Err(error) => {
            tracing::warn!(error = %error, "rejected invalid Space startup identity");
            return api_error(StatusCode::UNAUTHORIZED, "invalid Space runtime identity");
        }
    };
    let Some(status) = (match load_space_status(&state, &identity.space_id).await {
        Ok(status) => status,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("failed to load Space readiness state: {error}"),
            );
        }
    }) else {
        return api_error(StatusCode::NOT_FOUND, "Space is not registered");
    };
    if status.revision != identity.revision
        || status.runtime_revision != Some(identity.revision)
        || !status.zero_gpu_enabled
        || status.runtime_state.as_deref() == Some("stopped")
    {
        return api_error(
            StatusCode::CONFLICT,
            "Space revision is not awaiting startup readiness",
        );
    }
    let Some(node_id) = status.runtime_node_id.as_deref() else {
        return api_error(StatusCode::CONFLICT, "Space has no assigned runtime");
    };
    let mut scheduler = match state.scheduler_client_pool.get_client().await {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler connection failed: {error}"),
            );
        }
    };
    let placement = match scheduler
        .get_space_placement(GetSpacePlacementRequest {
            space_id: identity.space_id.clone(),
        })
        .await
    {
        Ok(response) => response.into_inner(),
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler placement lookup failed: {error}"),
            );
        }
    };
    if !placement.found {
        return api_error(StatusCode::NOT_FOUND, "Space placement is not registered");
    }
    if placement.revision != identity.revision
        || placement.epoch != identity.epoch
        || placement.node_id != node_id
    {
        return api_error(StatusCode::CONFLICT, "Space runtime identity is stale");
    }
    let ready_placement = match placement.state.as_str() {
        "starting" => match scheduler
            .transition_space_placement(TransitionSpacePlacementRequest {
                space_id: placement.space_id.clone(),
                revision: placement.revision,
                epoch: placement.epoch,
                node_id: placement.node_id.clone(),
                expected_state: "starting".into(),
                next_state: "ready".into(),
            })
            .await
        {
            Ok(response) if response.get_ref().found => response.into_inner(),
            Ok(_) => {
                return api_error(
                    StatusCode::CONFLICT,
                    "Space placement changed during startup",
                );
            }
            Err(error) => {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("failed to persist Scheduler readiness: {error}"),
                );
            }
        },
        "ready" => placement,
        "stopping" | "stopped" => {
            return api_error(StatusCode::CONFLICT, "Space is stopping or stopped");
        }
        _ => return api_error(StatusCode::BAD_GATEWAY, "invalid Scheduler placement state"),
    };
    if ready_placement.epoch != identity.epoch || ready_placement.state != "ready" {
        return api_error(
            StatusCode::CONFLICT,
            "Scheduler did not confirm Space readiness",
        );
    }
    let expected = SpaceRecord::from(&status);
    let record = match state
        .space_store
        .mark_runtime_ready(&expected, now_secs())
        .await
    {
        Ok(Some(record)) => record,
        Ok(None) => {
            return api_error(
                StatusCode::CONFLICT,
                "Space runtime changed before readiness could be committed",
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("failed to commit Space readiness: {error}"),
            );
        }
    };
    if let Err(error) = state
        .space_store
        .append_audit(&SpaceAuditRecord::from_space(
            "space_startup_reported",
            &record,
        ))
        .await
    {
        tracing::error!(
            space_id = %identity.space_id,
            error = %error,
            "failed to persist Space startup audit event"
        );
    }
    state
        .spaces
        .write()
        .await
        .insert(identity.space_id, SpaceStatus::from(record));
    StatusCode::OK.into_response()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeviceScheduleQuery {
    cgroup_path: Option<String>,
    task_id: Option<i64>,
    enable_queue: Option<bool>,
    token_version: Option<u32>,
    duration_seconds: Option<i64>,
    gpu_size: Option<String>,
    token: Option<String>,
}

async fn device_schedule(
    Path(identity_token): Path<String>,
    Query(query): Query<DeviceScheduleQuery>,
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    let identity = match verify_device_identity(
        &state.gateway_config.device_api_signing_secret,
        &identity_token,
    ) {
        Ok(identity) => identity,
        Err(error) => {
            tracing::warn!(error = %error, "rejected invalid Space Device API identity");
            return api_error(StatusCode::UNAUTHORIZED, "invalid Space runtime identity");
        }
    };

    let header_token = headers
        .get("x-ip-token")
        .and_then(|value| value.to_str().ok());
    if matches!((&query.token, header_token), (Some(query_token), Some(header_token)) if query_token != header_token)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "token query parameter and X-IP-Token header do not match",
        );
    }

    let Some(cgroup_path) = query.cgroup_path.as_deref() else {
        return api_error(StatusCode::BAD_REQUEST, "cgroupPath is required");
    };
    if !valid_cgroup_path(cgroup_path) {
        return api_error(StatusCode::BAD_REQUEST, "cgroupPath is invalid");
    }
    if !query.task_id.is_some_and(|task_id| task_id >= 0) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "taskId must be a non-negative integer",
        );
    }
    if query.enable_queue != Some(true) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "enableQueue must be true; queue bypass is not supported",
        );
    }
    if query.token_version != Some(2) {
        return api_error(StatusCode::BAD_REQUEST, "tokenVersion must be 2");
    }
    if query
        .gpu_size
        .as_deref()
        .is_some_and(|gpu_size| !matches!(gpu_size, "large" | "xlarge"))
    {
        return api_error(StatusCode::BAD_REQUEST, "gpuSize must be large or xlarge");
    }
    let requested_secs = query.duration_seconds.unwrap_or(60);
    if requested_secs <= 0
        || requested_secs as u64 > state.gateway_config.device_api_max_duration_secs
        || u32::try_from(requested_secs).is_err()
    {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [
                ("content-type", "application/json"),
                ("x-approve-result", "illegal-duration"),
            ],
            Json(serde_json::json!({
                "left": 0,
                "wait": -1
            })),
        )
            .into_response();
    }

    let Some(space) = (match load_space_status(&state, &identity.space_id).await {
        Ok(space) => space,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("failed to load Space state: {error}"),
            );
        }
    }) else {
        return api_error(StatusCode::NOT_FOUND, "Space is not registered");
    };
    if space.revision != identity.revision
        || space.runtime_revision != Some(identity.revision)
        || space.runtime_node_id.is_none()
        || !space.zero_gpu_enabled
    {
        return api_error(
            StatusCode::CONFLICT,
            "Space revision is not eligible for Device API scheduling",
        );
    }
    if space.runtime_state.as_deref() != Some("ready") {
        return api_error(StatusCode::CONFLICT, "Space runtime is not ready");
    }

    let bearer_token = query.token.as_deref().or(header_token);
    let (tier, authenticated) = match tier_from_bearer(bearer_token) {
        Ok(tier) => (tier, bearer_token.is_some()),
        Err(_) => (gittins_engine::UserTier::Free, false),
    };
    let quota_scope_id = device_quota_scope(bearer_token, authenticated);
    let tier = match tier {
        gittins_engine::UserTier::Free => "free",
        gittins_engine::UserTier::Pro => "pro",
        gittins_engine::UserTier::Enterprise => "enterprise",
    };
    let request = ScheduleDeviceGrantRequest {
        space_id: identity.space_id,
        space_revision: identity.revision,
        quota_scope_id: quota_scope_id.clone(),
        principal_id: quota_scope_id,
        tier: tier.to_string(),
        cgroup_path: cgroup_path.to_string(),
        gpu_size: query.gpu_size.unwrap_or_else(|| "large".to_string()),
        requested_secs: requested_secs as u32,
        allow_ttl_secs: 60,
        queue_ticket_id: String::new(),
    };
    let mut scheduler = match state.scheduler_client_pool.get_client().await {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler is unavailable: {error}"),
            );
        }
    };
    if let Some(cursor) = headers.get("last-event-id") {
        let Ok(ticket_id) = cursor.to_str() else {
            return api_error(StatusCode::BAD_REQUEST, "invalid queue cursor");
        };
        if Uuid::parse_str(ticket_id).is_err() {
            return api_error(StatusCode::BAD_REQUEST, "invalid queue cursor");
        }
        return match device_schedule_queue(scheduler, request, authenticated, ticket_id.to_string())
            .await
        {
            Ok(response) => response,
            Err(error) => api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("failed to resume GPU queue: {error}"),
            ),
        };
    }
    let grant = match scheduler.schedule_device_grant(request.clone()).await {
        Ok(response) => response.into_inner(),
        Err(error) if error.code() == tonic::Code::ResourceExhausted => {
            let Some(left) = error
                .metadata()
                .get("x-quota-left")
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u32>().ok())
            else {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    "scheduler omitted quota remaining value",
                );
            };
            let Some(wait) = error
                .metadata()
                .get("x-quota-wait")
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u64>().ok())
            else {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    "scheduler omitted quota reset time",
                );
            };
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [
                    ("content-type", "application/json"),
                    ("x-approve-result", "quota-exceeded"),
                ],
                Json(serde_json::json!({ "left": left, "wait": wait })),
            )
                .into_response();
        }
        Err(error)
            if error.code() == tonic::Code::Unavailable
                && error.message().contains("no GPU is available") =>
        {
            return match device_schedule_queue(
                scheduler,
                request,
                authenticated,
                Uuid::new_v4().to_string(),
            )
            .await
            {
                Ok(response) => response,
                Err(error) => api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("failed to enqueue GPU request: {error}"),
                ),
            };
        }
        Err(error) if error.code() == tonic::Code::Unavailable => {
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "No GPU was available");
        }
        Err(error) if error.code() == tonic::Code::InvalidArgument => {
            return api_error(StatusCode::BAD_REQUEST, error.message().to_string());
        }
        Err(error) if error.code() == tonic::Code::FailedPrecondition => {
            return api_error(StatusCode::CONFLICT, error.message().to_string());
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler failed to allocate GPU grant: {error}"),
            );
        }
    };
    let mut response = Json(DeviceScheduleResponse {
        idle: grant.idle,
        nvidia_index: grant.nvidia_index,
        nvidia_uuid: grant.device_uuid,
        allow_token: grant.allow_token,
    })
    .into_response();
    response.headers_mut().insert(
        "x-approve-result",
        axum::http::HeaderValue::from_static("approved"),
    );
    if authenticated {
        response.headers_mut().insert(
            "x-authenticated",
            axum::http::HeaderValue::from_static("regular"),
        );
    }
    response
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeviceReleaseQuery {
    allow_token: Option<String>,
    fail: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeviceAllowQuery {
    allow_token: Option<String>,
    pid: Option<i64>,
}

async fn device_allow(
    Path(identity_token): Path<String>,
    Query(query): Query<DeviceAllowQuery>,
    State(state): State<AppState>,
) -> Response {
    let identity = match verify_device_identity(
        &state.gateway_config.device_api_signing_secret,
        &identity_token,
    ) {
        Ok(identity) => identity,
        Err(error) => {
            tracing::warn!(error = %error, "rejected invalid Space Device API allow identity");
            return api_error(StatusCode::UNAUTHORIZED, "invalid Space runtime identity");
        }
    };
    let Some(pid) = query.pid else {
        return api_error(StatusCode::BAD_REQUEST, "pid is required");
    };
    if pid <= 0 || u32::try_from(pid).is_err() {
        return api_error(StatusCode::BAD_REQUEST, "pid must be a positive integer");
    }
    if pid == 1 {
        return api_error(
            StatusCode::FORBIDDEN,
            "PID 1 cannot be granted GPU device access",
        );
    }
    let Some(allow_token) = query.allow_token.as_deref() else {
        return api_error(StatusCode::BAD_REQUEST, "allowToken is required");
    };
    let Some(quota_scope_id) = device_token_scope(allow_token) else {
        return api_error(StatusCode::NOT_FOUND, "GPU grant was not found");
    };
    let token_hash = sha256_hex(allow_token.as_bytes());
    let Some(space) = (match load_space_status(&state, &identity.space_id).await {
        Ok(space) => space,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("failed to load Space state: {error}"),
            );
        }
    }) else {
        return api_error(StatusCode::NOT_FOUND, "Space is not registered");
    };
    if space.revision != identity.revision
        || space.runtime_revision != Some(identity.revision)
        || space.runtime_state.as_deref() != Some("ready")
        || !space.zero_gpu_enabled
    {
        return api_error(
            StatusCode::CONFLICT,
            "Space runtime is not ready for GPU access",
        );
    }
    let mut scheduler = match state.scheduler_client_pool.get_client().await {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler is unavailable: {error}"),
            );
        }
    };
    let grant = match scheduler
        .get_device_grant(GetDeviceGrantRequest {
            quota_scope_id: quota_scope_id.clone(),
            token_hash: token_hash.clone(),
        })
        .await
    {
        Ok(response) => response.into_inner(),
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler grant lookup failed: {error}"),
            );
        }
    };
    if !grant.found
        || grant.space_id != identity.space_id
        || grant.space_revision != identity.revision
        || grant.space_epoch != identity.epoch
    {
        return api_error(StatusCode::NOT_FOUND, "GPU grant was not found");
    }
    let placement = match scheduler
        .get_space_placement(GetSpacePlacementRequest {
            space_id: identity.space_id.clone(),
        })
        .await
    {
        Ok(response) => response.into_inner(),
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler placement lookup failed: {error}"),
            );
        }
    };
    if !placement.found
        || placement.revision != identity.revision
        || placement.epoch != identity.epoch
        || placement.node_id != grant.node_id
        || placement.state != "ready"
        || space.runtime_node_id.as_deref() != Some(placement.node_id.as_str())
    {
        return api_error(StatusCode::CONFLICT, "GPU grant placement is stale");
    }
    let mut node = match connect_node_execution(&state, &placement.execution_endpoint).await {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("Node Agent connection failed: {error}"),
            );
        }
    };
    match node
        .authorize_device_grant(AllowDeviceGrantRequest {
            quota_scope_id,
            token_hash,
            grant_id: grant.grant_id,
            space_id: identity.space_id,
            space_revision: identity.revision,
            space_epoch: identity.epoch,
            pid: pid as u32,
            node_id: placement.node_id,
        })
        .await
    {
        Ok(response) if response.get_ref().found && response.get_ref().allowed => {
            StatusCode::OK.into_response()
        }
        Ok(_) => api_error(
            StatusCode::CONFLICT,
            "Node Agent did not confirm GPU process authorization",
        ),
        Err(error) => match error.code() {
            tonic::Code::PermissionDenied => {
                api_error(StatusCode::FORBIDDEN, error.message().to_string())
            }
            tonic::Code::NotFound => api_error(StatusCode::NOT_FOUND, error.message().to_string()),
            tonic::Code::AlreadyExists | tonic::Code::FailedPrecondition => {
                api_error(StatusCode::CONFLICT, error.message().to_string())
            }
            tonic::Code::InvalidArgument => {
                api_error(StatusCode::BAD_REQUEST, error.message().to_string())
            }
            tonic::Code::DeadlineExceeded => {
                api_error(StatusCode::GONE, error.message().to_string())
            }
            _ => api_error(
                StatusCode::BAD_GATEWAY,
                format!("Node Agent authorization failed: {error}"),
            ),
        },
    }
}

async fn device_release(
    Path(identity_token): Path<String>,
    Query(query): Query<DeviceReleaseQuery>,
    State(state): State<AppState>,
) -> Response {
    let identity = match verify_device_identity(
        &state.gateway_config.device_api_signing_secret,
        &identity_token,
    ) {
        Ok(identity) => identity,
        Err(error) => {
            tracing::warn!(error = %error, "rejected invalid Space Device API release identity");
            return api_error(StatusCode::UNAUTHORIZED, "invalid Space runtime identity");
        }
    };
    let fail = match query.fail.as_deref().unwrap_or("false") {
        "true" | "1" => true,
        "false" | "0" => false,
        _ => return api_error(StatusCode::BAD_REQUEST, "fail must be true, false, 1, or 0"),
    };
    let Some(allow_token) = query.allow_token.as_deref() else {
        return api_error(StatusCode::BAD_REQUEST, "allowToken is required");
    };
    let Some(quota_scope_id) = device_token_scope(allow_token) else {
        return api_error(StatusCode::NOT_FOUND, "GPU grant was not found");
    };
    let token_hash = sha256_hex(allow_token.as_bytes());
    let mut scheduler = match state.scheduler_client_pool.get_client().await {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler is unavailable: {error}"),
            );
        }
    };
    let grant = match scheduler
        .get_device_grant(GetDeviceGrantRequest {
            quota_scope_id: quota_scope_id.clone(),
            token_hash: token_hash.clone(),
        })
        .await
    {
        Ok(response) => response.into_inner(),
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler grant lookup failed: {error}"),
            );
        }
    };
    if !grant.found
        || grant.space_id != identity.space_id
        || grant.space_revision != identity.revision
        || grant.space_epoch != identity.epoch
    {
        return api_error(StatusCode::NOT_FOUND, "GPU grant was not found");
    }
    if grant.state == "running" {
        let placement = match scheduler
            .get_space_placement(GetSpacePlacementRequest {
                space_id: identity.space_id.clone(),
            })
            .await
        {
            Ok(response) => response.into_inner(),
            Err(error) => {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("scheduler placement lookup failed: {error}"),
                );
            }
        };
        if !placement.found
            || placement.revision != identity.revision
            || placement.epoch != identity.epoch
            || placement.node_id != grant.node_id
        {
            return api_error(StatusCode::CONFLICT, "GPU grant placement is stale");
        }
        let mut node = match connect_node_execution(&state, &placement.execution_endpoint).await {
            Ok(client) => client,
            Err(error) => {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("Node Agent connection failed: {error}"),
                );
            }
        };
        match node
            .revoke_device_grant(RevokeDeviceGrantRequest {
                quota_scope_id: quota_scope_id.clone(),
                token_hash: token_hash.clone(),
                grant_id: grant.grant_id.clone(),
                space_id: identity.space_id.clone(),
                space_revision: identity.revision,
                space_epoch: identity.epoch,
                node_id: placement.node_id,
            })
            .await
        {
            Ok(response) if response.get_ref().found && response.get_ref().revoked => {}
            Ok(_) => {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Node Agent did not confirm GPU process revocation",
                );
            }
            Err(error) => {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Node Agent failed to revoke GPU process: {error}"),
                );
            }
        }
    } else if !matches!(
        grant.state.as_str(),
        "admitted" | "revoked" | "released" | "failed"
    ) {
        return api_error(
            StatusCode::CONFLICT,
            "GPU grant cannot be released in its current state",
        );
    }

    let released = match scheduler
        .release_device_grant(ReleaseDeviceGrantRequest {
            quota_scope_id,
            token_hash,
            grant_id: grant.grant_id,
            space_id: identity.space_id,
            space_revision: identity.revision,
            space_epoch: identity.epoch,
            fail,
        })
        .await
    {
        Ok(response) => response.into_inner(),
        Err(error) if error.code() == tonic::Code::FailedPrecondition => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "GPU process revocation is required before this grant can be released",
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler failed to release GPU grant: {error}"),
            );
        }
    };
    if !released.found {
        return api_error(StatusCode::NOT_FOUND, "GPU grant was not found");
    }
    if released.already_released || released.was_used {
        StatusCode::OK.into_response()
    } else {
        StatusCode::NO_CONTENT.into_response()
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DeviceScheduleResponse {
    idle: bool,
    nvidia_index: u32,
    #[serde(rename = "nvidiaUUID")]
    nvidia_uuid: String,
    allow_token: String,
}

struct DeviceScheduleQueue {
    scheduler: SchedulerControlClient<Channel>,
    ticket_id: String,
    started_at: Instant,
    last_ping_at: Instant,
    queue_position: u64,
    announced: bool,
}

async fn device_schedule_queue(
    scheduler: SchedulerControlClient<Channel>,
    mut request: ScheduleDeviceGrantRequest,
    authenticated: bool,
    ticket_id: String,
) -> anyhow::Result<Response> {
    request.queue_ticket_id = ticket_id.clone();
    let queued = scheduler
        .clone()
        .enqueue_device_schedule_ticket(EnqueueDeviceScheduleTicketRequest {
            ticket_id: ticket_id.clone(),
            request: Some(request),
            ttl_secs: 1800,
        })
        .await?
        .into_inner();
    if !queued.found {
        anyhow::bail!("scheduler did not persist the queue ticket");
    }
    Ok(device_schedule_queue_response(
        scheduler,
        ticket_id,
        queued.queue_position,
        authenticated,
    ))
}

fn device_schedule_queue_response(
    scheduler: SchedulerControlClient<Channel>,
    ticket_id: String,
    queue_position: u64,
    authenticated: bool,
) -> Response {
    let now = Instant::now();
    let state = DeviceScheduleQueue {
        scheduler,
        ticket_id,
        started_at: now,
        last_ping_at: now,
        queue_position,
        announced: false,
    };
    let events = stream::unfold(Some(state), |state| async move {
        let mut state = state?;
        if !state.announced {
            state.announced = true;
            let data = serde_json::json!({"position": state.queue_position}).to_string();
            return Some((
                Ok::<_, Infallible>(
                    Event::default()
                        .id(state.ticket_id.clone())
                        .event("queued")
                        .data(data),
                ),
                Some(state),
            ));
        }
        loop {
            if state.started_at.elapsed() >= Duration::from_secs(1800) {
                return Some((Ok(Event::default().event("failed")), None));
            }
            match state
                .scheduler
                .clone()
                .get_device_schedule_ticket(GetDeviceScheduleTicketRequest {
                    ticket_id: state.ticket_id.clone(),
                })
                .await
            {
                Ok(response) => {
                    let ticket = response.into_inner();
                    match ticket.status.as_str() {
                        "succeeded" => {
                            let Some(grant) = ticket.grant else {
                                tracing::error!(
                                    ticket_id = %state.ticket_id,
                                    "completed GPU queue ticket omitted grant"
                                );
                                return Some((Ok(Event::default().event("failed")), None));
                            };
                            let payload = DeviceScheduleResponse {
                                idle: grant.idle,
                                nvidia_index: grant.nvidia_index,
                                nvidia_uuid: grant.device_uuid,
                                allow_token: grant.allow_token,
                            };
                            let data = match serde_json::to_string(&payload) {
                                Ok(data) => data,
                                Err(error) => {
                                    tracing::error!(error = %error, "failed to encode queued GPU grant event");
                                    return Some((Ok(Event::default().event("failed")), None));
                                }
                            };
                            return Some((
                                Ok(Event::default()
                                    .id(state.ticket_id.clone())
                                    .event("succeeded")
                                    .data(data)),
                                None,
                            ));
                        }
                        "failed" => {
                            return Some((
                                Ok(Event::default().event("failed").data(ticket.failure)),
                                None,
                            ));
                        }
                        "queued" => state.queue_position = ticket.queue_position,
                        _ => return Some((Ok(Event::default().event("failed")), None)),
                    }
                }
                Err(error) => {
                    tracing::error!(ticket_id = %state.ticket_id, error = %error, "failed to read GPU queue ticket");
                    return Some((Ok(Event::default().event("failed")), None));
                }
            }
            if state.last_ping_at.elapsed() >= Duration::from_secs(10) {
                state.last_ping_at = Instant::now();
                return Some((
                    Ok(Event::default().id(state.ticket_id.clone()).event("ping")),
                    Some(state),
                ));
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    });
    let mut response = Sse::new(events).into_response();
    response.headers_mut().insert(
        "x-approve-result",
        axum::http::HeaderValue::from_static("approved"),
    );
    response.headers_mut().insert(
        "x-queuing-reason",
        axum::http::HeaderValue::from_static("node"),
    );
    response.headers_mut().insert(
        "cache-control",
        axum::http::HeaderValue::from_static("no-cache"),
    );
    response.headers_mut().insert(
        "x-accel-buffering",
        axum::http::HeaderValue::from_static("no"),
    );
    if authenticated {
        response.headers_mut().insert(
            "x-authenticated",
            axum::http::HeaderValue::from_static("regular"),
        );
    }
    response
}

fn device_token_scope(token: &str) -> Option<String> {
    if token.len() > 8192 {
        return None;
    }
    let token = token.strip_prefix("zt_lease_")?;
    let (entropy, scope_tag) = token.split_once('.')?;
    if entropy.len() != 128
        || !entropy.bytes().all(|byte| byte.is_ascii_hexdigit())
        || scope_tag.is_empty()
        || scope_tag.len() % 2 != 0
        || !scope_tag.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return None;
    }
    let scope_bytes = scope_tag
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let high = (pair[0] as char).to_digit(16)?;
            let low = (pair[1] as char).to_digit(16)?;
            Some(((high << 4) | low) as u8)
        })
        .collect::<Option<Vec<_>>>()?;
    let quota_scope_id = String::from_utf8(scope_bytes).ok()?;
    (!quota_scope_id.trim().is_empty()).then_some(quota_scope_id)
}

fn sha256_hex(value: &[u8]) -> String {
    Sha256::digest(value)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn device_quota_scope(token: Option<&str>, authenticated: bool) -> String {
    if !authenticated {
        return "hf-device-anonymous".to_string();
    }
    let token_hash = sha256_hex(token.unwrap_or_default().as_bytes());
    format!("hf-device-token-sha256:{token_hash}")
}

fn valid_cgroup_path(path: &str) -> bool {
    path.starts_with('/')
        && path != "/"
        && path.len() <= 4096
        && !path.chars().any(char::is_control)
        && !path.split('/').any(|component| component == "..")
}

#[derive(Serialize)]
pub struct StatusResponse {
    pub service: &'static str,
    pub status: &'static str,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SpaceStatus {
    pub space_id: String,
    pub image_ref: String,
    #[serde(default)]
    pub zero_gpu_enabled: bool,
    #[serde(default = "default_app_port")]
    pub app_port: u16,
    pub desired_state: String,
    pub current_state: String,
    pub deployment_status: String,
    pub revision: u64,
    pub updated_at_secs: f64,
    pub last_deployed_at_secs: Option<f64>,
    pub last_job_id: Option<String>,
    pub last_completed_job_id: Option<String>,
    pub env_vars: std::collections::HashMap<String, String>,
    #[serde(default)]
    pub runtime_node_id: Option<String>,
    #[serde(default)]
    pub runtime_state: Option<String>,
    #[serde(default)]
    pub runtime_revision: Option<u64>,
    #[serde(default)]
    pub runtime_container_id: Option<String>,
}

#[derive(Deserialize)]
pub struct SpaceUpsertPayload {
    pub image_ref: String,
    #[serde(default)]
    pub zero_gpu_enabled: bool,
    #[serde(default = "default_app_port")]
    pub app_port: u16,
    #[serde(default = "default_space_state")]
    pub desired_state: String,
    #[serde(default)]
    pub env_vars: std::collections::HashMap<String, String>,
}

fn default_space_state() -> String {
    "running".into()
}

fn default_app_port() -> u16 {
    7860
}

fn compute_space_current_state(desired_state: &str) -> String {
    match desired_state {
        "paused" => "paused".into(),
        "stopped" => "stopped".into(),
        _ => "configured".into(),
    }
}

#[derive(Deserialize)]
pub struct PredictPayload {
    pub user_id: String,
    pub space_id: String,
    pub tier: String,
    pub gpu_size: String,
    pub duration_hint_secs: f64,
    #[serde(default)]
    pub image_ref: String,
    #[serde(default)]
    pub env_vars: std::collections::HashMap<String, String>,
    #[serde(default)]
    pub secrets: std::collections::HashMap<String, String>,
}

#[derive(Deserialize)]
struct AuditQuery {
    #[serde(default = "default_audit_limit")]
    limit: usize,
    event: Option<String>,
    since_secs: Option<f64>,
    until_secs: Option<f64>,
    cursor: Option<String>,
}

fn default_audit_limit() -> usize {
    50
}

impl From<SpaceRecord> for SpaceStatus {
    fn from(value: SpaceRecord) -> Self {
        Self {
            space_id: value.space_id,
            image_ref: value.image_ref,
            zero_gpu_enabled: value.zero_gpu_enabled,
            app_port: value.app_port,
            desired_state: value.desired_state,
            current_state: value.current_state,
            deployment_status: value.deployment_status,
            revision: value.revision,
            updated_at_secs: value.updated_at_secs,
            last_deployed_at_secs: value.last_deployed_at_secs,
            last_job_id: value.last_job_id,
            last_completed_job_id: value.last_completed_job_id,
            env_vars: value.env_vars,
            runtime_node_id: value.runtime_node_id,
            runtime_state: value.runtime_state,
            runtime_revision: value.runtime_revision,
            runtime_container_id: value.runtime_container_id,
        }
    }
}

impl From<&SpaceStatus> for SpaceRecord {
    fn from(value: &SpaceStatus) -> Self {
        Self {
            space_id: value.space_id.clone(),
            image_ref: value.image_ref.clone(),
            zero_gpu_enabled: value.zero_gpu_enabled,
            app_port: value.app_port,
            desired_state: value.desired_state.clone(),
            current_state: value.current_state.clone(),
            deployment_status: value.deployment_status.clone(),
            revision: value.revision,
            updated_at_secs: value.updated_at_secs,
            last_deployed_at_secs: value.last_deployed_at_secs,
            last_job_id: value.last_job_id.clone(),
            last_completed_job_id: value.last_completed_job_id.clone(),
            env_vars: value.env_vars.clone(),
            runtime_node_id: value.runtime_node_id.clone(),
            runtime_state: value.runtime_state.clone(),
            runtime_revision: value.runtime_revision,
            runtime_container_id: value.runtime_container_id.clone(),
        }
    }
}

fn device_api_url(
    config: &GatewayConfig,
    space_id: &str,
    revision: u64,
    epoch: u64,
) -> anyhow::Result<String> {
    let base_url = config.device_api_base_url.trim().trim_end_matches('/');
    let local_http = base_url.starts_with("http://127.0.0.1:")
        || base_url.starts_with("http://localhost:")
        || base_url.starts_with("http://[::1]:");
    if !(base_url.starts_with("https://") || local_http)
        || base_url.contains('?')
        || base_url.contains('#')
        || base_url.contains(char::is_whitespace)
    {
        anyhow::bail!("Device API base URL must use HTTPS or a loopback HTTP endpoint");
    }
    let token =
        issue_device_identity(&config.device_api_signing_secret, space_id, revision, epoch)?;
    Ok(format!("{base_url}/device/{token}/"))
}

async fn persist_space_update(state: &AppState, status: &SpaceStatus, event: &str) {
    let record = SpaceRecord::from(status);
    let audit = SpaceAuditRecord::from_space(event, &record);
    let _ = state.space_store.upsert_space(&record).await;
    let _ = state.space_store.append_audit(&audit).await;
}

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/status", get(status))
        .route("/admission", get(admission_status))
        .route("/metrics", get(metrics))
        .route("/predict", post(predict))
        .route(
            "/spaces/{space_id}",
            get(get_space_status).put(upsert_space),
        )
        .route("/spaces/{space_id}/deploy", post(deploy_space))
        .route("/spaces/{space_id}/stop", post(stop_space))
        .route("/device/{identity}/startup-report", post(startup_report))
        .route("/device/{identity}/schedule", post(device_schedule))
        .route("/device/{identity}/allow", post(device_allow))
        .route("/device/{identity}/release", post(device_release))
        .route("/spaces/{space_id}/audit", get(get_space_audit))
        .route("/queue-size", get(queue_size))
        .route("/tasks/{job_id}", get(task_status))
        .route("/tasks/{job_id}/result", get(task_result))
        .route("/tasks/{job_id}/events", get(task_events))
        .route("/tasks/{job_id}/events/stream", get(task_events_stream))
        .route("/results/{job_id}", get(task_result))
}

pub fn app(state: AppState) -> Router {
    router().with_state(state)
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn api_error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({"error": message.into()}))).into_response()
}

async fn status() -> Json<StatusResponse> {
    Json(StatusResponse {
        service: "api-gateway",
        status: "ok",
    })
}

async fn admission_status(
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let cluster = fetch_cluster_status(&state).await?;
    Ok(Json(serde_json::json!({
        "queue_depth": cluster.queue_depth,
        "cluster_load": cluster.cluster_load,
        "backpressure_level": cluster.backpressure_level,
        "admission_reason": cluster.admission_reason,
        "free_admission": cluster.free_admission,
        "pro_admission": cluster.pro_admission,
        "enterprise_admission": cluster.enterprise_admission,
        "normal_dispatches": cluster.normal_dispatches,
        "degraded_dispatches": cluster.degraded_dispatches,
        "fallback_dispatches": cluster.fallback_dispatches,
        "xlarge_p95_wait_secs": cluster.xlarge_p95_wait_secs,
    })))
}

async fn metrics(State(state): State<AppState>) -> Result<impl IntoResponse, StatusCode> {
    let cluster = fetch_cluster_status(&state).await?;
    let free = u8::from(cluster.free_admission == "allow");
    let pro = u8::from(cluster.pro_admission == "allow");
    let enterprise = u8::from(cluster.enterprise_admission == "allow");
    let body = format!(
        concat!(
            "# TYPE zerotgpu_gateway_backpressure_level gauge\n",
            "zerotgpu_gateway_backpressure_level{{level=\"{}\"}} 1\n",
            "# TYPE zerotgpu_gateway_admission_tier gauge\n",
            "zerotgpu_gateway_admission_tier{{tier=\"free\",decision=\"{}\"}} {}\n",
            "zerotgpu_gateway_admission_tier{{tier=\"pro\",decision=\"{}\"}} {}\n",
            "zerotgpu_gateway_admission_tier{{tier=\"enterprise\",decision=\"{}\"}} {}\n",
            "# TYPE zerotgpu_gateway_dispatch_mode_total gauge\n",
            "zerotgpu_gateway_dispatch_mode_total{{mode=\"normal\"}} {}\n",
            "zerotgpu_gateway_dispatch_mode_total{{mode=\"degraded_fallback\"}} {}\n",
            "zerotgpu_gateway_dispatch_mode_total{{mode=\"fallback\"}} {}\n",
            "# TYPE zerotgpu_gateway_cluster_load gauge\n",
            "zerotgpu_gateway_cluster_load {}\n",
            "# TYPE zerotgpu_gateway_queue_depth gauge\n",
            "zerotgpu_gateway_queue_depth {}\n",
            "# TYPE zerotgpu_gateway_admission_reason_info gauge\n",
            "zerotgpu_gateway_admission_reason_info{{reason=\"{}\"}} 1\n"
        ),
        cluster.backpressure_level,
        cluster.free_admission,
        free,
        cluster.pro_admission,
        pro,
        cluster.enterprise_admission,
        enterprise,
        cluster.normal_dispatches,
        cluster.degraded_dispatches,
        cluster.fallback_dispatches,
        cluster.cluster_load,
        cluster.queue_depth,
        cluster.admission_reason,
    );
    Ok((
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    ))
}

async fn fetch_cluster_status(
    state: &AppState,
) -> Result<proto_definitions::scheduler::ClusterStatusResponse, StatusCode> {
    let client = state
        .scheduler_client_pool
        .get_client()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    fetch_cluster_status_with_retry(client)
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)
}

async fn load_space_status(
    state: &AppState,
    space_id: &str,
) -> anyhow::Result<Option<SpaceStatus>> {
    let status = state
        .space_store
        .get_space(space_id)
        .await?
        .map(SpaceStatus::from);
    if let Some(status) = &status {
        state
            .spaces
            .write()
            .await
            .insert(space_id.to_string(), status.clone());
    }
    Ok(status)
}

async fn queue_size(State(state): State<AppState>) -> Result<Json<u64>, StatusCode> {
    let cluster = fetch_cluster_status(&state).await?;
    Ok(Json(cluster.queue_depth))
}

async fn predict(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<PredictPayload>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let PredictPayload {
        user_id,
        space_id,
        tier,
        gpu_size,
        duration_hint_secs,
        image_ref,
        env_vars,
        secrets,
    } = payload;
    let cluster = fetch_cluster_status(&state).await.ok();
    let queue_depth = headers
        .get("x-queue-depth")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| cluster.as_ref().map(|c| c.queue_depth as usize))
        .unwrap_or(0);
    let cluster_load = headers
        .get("x-cluster-load")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<f64>().ok())
        .or_else(|| cluster.as_ref().map(|c| c.cluster_load))
        .unwrap_or(0.3);
    let degraded_dispatches = headers
        .get("x-degraded-dispatches")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| cluster.as_ref().map(|c| c.degraded_dispatches as usize))
        .unwrap_or(0);
    let fallback_dispatches = headers
        .get("x-fallback-dispatches")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| cluster.as_ref().map(|c| c.fallback_dispatches as usize))
        .unwrap_or(0);
    let bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let effective_tier = match tier_from_bearer(bearer).map_err(|_| StatusCode::UNAUTHORIZED)? {
        gittins_engine::UserTier::Enterprise => "enterprise",
        gittins_engine::UserTier::Pro => "pro",
        gittins_engine::UserTier::Free => tier.as_str(),
    }
    .to_string();
    let backpressure = decide(
        queue_depth,
        cluster_load,
        degraded_dispatches,
        fallback_dispatches,
        state.gateway_config.admission.queue_depth_soft_limit,
    );
    if matches!(
        decide_admission(backpressure, effective_tier.as_str()),
        AdmissionDecision::Reject
    ) {
        return Err(StatusCode::TOO_MANY_REQUESTS);
    }

    let client = state
        .scheduler_client_pool
        .get_client()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let response = submit_task_with_retry(
        client,
        SubmitTaskRequest {
            user_id,
            space_id: space_id.clone(),
            tier: effective_tier,
            gpu_size,
            duration_hint_secs,
            image_ref: image_ref.clone(),
            env_vars: env_vars.clone(),
            secrets,
        },
    )
    .await
    .map_err(|err| {
        let message = err.to_string();
        if message.contains("ResourceExhausted") {
            StatusCode::TOO_MANY_REQUESTS
        } else if message.contains("DeadlineExceeded") || message.contains("timeout") {
            StatusCode::REQUEST_TIMEOUT
        } else {
            StatusCode::BAD_GATEWAY
        }
    })?;
    {
        let mut spaces = state.spaces.write().await;
        let updated_at_secs = now_secs();
        let desired_state = "running".to_string();
        let current_state = compute_space_current_state(&desired_state);
        let space_entry = spaces
            .entry(space_id.clone())
            .or_insert_with(|| SpaceStatus {
                space_id: space_id.clone(),
                image_ref: image_ref.clone(),
                zero_gpu_enabled: false,
                app_port: default_app_port(),
                desired_state: desired_state.clone(),
                current_state: current_state.clone(),
                deployment_status: "active".into(),
                revision: 1,
                updated_at_secs,
                last_deployed_at_secs: Some(updated_at_secs),
                last_job_id: None,
                last_completed_job_id: None,
                env_vars: env_vars.clone(),
                runtime_node_id: None,
                runtime_state: None,
                runtime_revision: None,
                runtime_container_id: None,
            });
        space_entry.image_ref = image_ref;
        space_entry.desired_state = desired_state;
        space_entry.current_state = current_state;
        space_entry.deployment_status = "active".into();
        space_entry.updated_at_secs = updated_at_secs;
        space_entry.last_job_id = Some(response.job_id.clone());
        space_entry.env_vars = env_vars;
        let space_snapshot = space_entry.clone();
        drop(spaces);
        persist_space_update(&state, &space_snapshot, "task_submitted").await;
    }

    Ok(Json(serde_json::json!({
        "job_id": response.job_id,
        "node_id": response.node_id,
        "slice_id": response.slice_id,
        "timeout_secs": response.timeout_secs,
        "scheduler_loop_ms": shared_utils::config::SchedulerConfig::default().scheduler_loop_ms,
        "cluster_status": {
            "queue_depth": cluster.as_ref().map(|c| c.queue_depth).unwrap_or(0),
            "cluster_load": cluster.as_ref().map(|c| c.cluster_load).unwrap_or(0.3),
            "free_queue_depth": cluster.as_ref().map(|c| c.free_queue_depth).unwrap_or(0),
            "pro_queue_depth": cluster.as_ref().map(|c| c.pro_queue_depth).unwrap_or(0),
            "enterprise_queue_depth": cluster.as_ref().map(|c| c.enterprise_queue_depth).unwrap_or(0),
            "large_queue_depth": cluster.as_ref().map(|c| c.large_queue_depth).unwrap_or(0),
            "xlarge_queue_depth": cluster.as_ref().map(|c| c.xlarge_queue_depth).unwrap_or(0),
            "active_nodes": cluster.as_ref().map(|c| c.active_nodes).unwrap_or(0),
            "free_large_capacity": cluster.as_ref().map(|c| c.free_large_capacity).unwrap_or(0),
            "free_xlarge_capacity": cluster.as_ref().map(|c| c.free_xlarge_capacity).unwrap_or(0),
            "total_free_capacity": cluster.as_ref().map(|c| c.total_free_capacity).unwrap_or(0),
            "normal_dispatches": cluster.as_ref().map(|c| c.normal_dispatches).unwrap_or(0),
            "degraded_dispatches": cluster.as_ref().map(|c| c.degraded_dispatches).unwrap_or(0),
            "fallback_dispatches": cluster.as_ref().map(|c| c.fallback_dispatches).unwrap_or(0),
            "backpressure_level": cluster.as_ref().map(|c| c.backpressure_level.as_str()).unwrap_or("normal"),
            "admission_reason": cluster.as_ref().map(|c| c.admission_reason.as_str()).unwrap_or("normal"),
            "free_admission": cluster.as_ref().map(|c| c.free_admission.as_str()).unwrap_or("allow"),
            "pro_admission": cluster.as_ref().map(|c| c.pro_admission.as_str()).unwrap_or("allow"),
            "enterprise_admission": cluster.as_ref().map(|c| c.enterprise_admission.as_str()).unwrap_or("allow"),
            "nodes": cluster.as_ref().map(|c| {
                c.nodes.iter().map(|n| serde_json::json!({
                    "node_id": n.node_id,
                    "utilization": n.utilization,
                    "large_free": n.large_free,
                    "xlarge_free": n.xlarge_free,
                    "execution_endpoint": n.execution_endpoint,
                    "last_heartbeat_secs": n.last_heartbeat_secs,
                    "health": n.health,
                    "worker_pool_health": n.worker_pool_health,
                    "running_jobs": n.running_jobs
                })).collect::<Vec<_>>()
            }).unwrap_or_default()
        }
    })))
}

async fn get_space_status(
    Path(space_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<SpaceStatus>, StatusCode> {
    let status = load_space_status(&state, &space_id)
        .await
        .map_err(|error| {
            tracing::error!(space_id, error = %error, "failed to load Space status");
            StatusCode::BAD_GATEWAY
        })?
        .ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(status))
}

async fn upsert_space(
    Path(space_id): Path<String>,
    State(state): State<AppState>,
    Json(payload): Json<SpaceUpsertPayload>,
) -> Result<Json<SpaceStatus>, StatusCode> {
    if payload.app_port == 0 {
        return Err(StatusCode::BAD_REQUEST);
    }
    let mut spaces = state.spaces.write().await;
    let previous_status = spaces.get(&space_id).cloned();
    let current_revision = previous_status
        .as_ref()
        .map(|status| status.revision)
        .unwrap_or(0);
    let status = SpaceStatus {
        space_id: space_id.clone(),
        image_ref: payload.image_ref,
        zero_gpu_enabled: payload.zero_gpu_enabled,
        app_port: payload.app_port,
        desired_state: payload.desired_state.clone(),
        current_state: compute_space_current_state(&payload.desired_state),
        deployment_status: match payload.desired_state.as_str() {
            "paused" => "paused".into(),
            "stopped" => "stopped".into(),
            _ => "configured".into(),
        },
        revision: current_revision + 1,
        updated_at_secs: now_secs(),
        last_deployed_at_secs: None,
        last_job_id: None,
        last_completed_job_id: None,
        env_vars: payload.env_vars,
        runtime_node_id: previous_status
            .as_ref()
            .and_then(|status| status.runtime_node_id.clone()),
        runtime_state: previous_status
            .as_ref()
            .and_then(|status| status.runtime_state.clone()),
        runtime_revision: previous_status
            .as_ref()
            .and_then(|status| status.runtime_revision),
        runtime_container_id: previous_status
            .as_ref()
            .and_then(|status| status.runtime_container_id.clone()),
    };
    spaces.insert(space_id, status.clone());
    drop(spaces);
    persist_space_update(&state, &status, "space_upserted").await;
    Ok(Json(status))
}

async fn deploy_space(Path(space_id): Path<String>, State(state): State<AppState>) -> Response {
    let status = match load_space_status(&state, &space_id).await {
        Ok(Some(status)) => status,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, "Space not found"),
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("failed to load Space status: {error}"),
            );
        }
    };
    if status.runtime_state.as_deref() != Some("stopped")
        && status
            .runtime_revision
            .is_some_and(|revision| revision != status.revision)
    {
        return api_error(
            StatusCode::CONFLICT,
            "Stop the active revision before deploying a new revision",
        );
    }
    let active_same_revision = status.runtime_revision == Some(status.revision)
        && status.runtime_state.as_deref() != Some("stopped");
    if active_same_revision
        && status
            .runtime_node_id
            .as_deref()
            .map_or(true, |node_id| node_id.trim().is_empty())
    {
        return api_error(
            StatusCode::CONFLICT,
            "active Space placement has no assigned Node Agent",
        );
    }

    let mut scheduler = match state.scheduler_client_pool.get_client().await {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler connection failed: {error}"),
            );
        }
    };
    let scheduler_placement = match scheduler
        .claim_space_placement(ClaimSpacePlacementRequest {
            space_id: status.space_id.clone(),
            revision: status.revision,
            preferred_node_id: if active_same_revision {
                status.runtime_node_id.clone().unwrap_or_default()
            } else {
                String::new()
            },
        })
        .await
    {
        Ok(response) => response.into_inner(),
        Err(error) if error.code() == tonic::Code::AlreadyExists => {
            return api_error(
                StatusCode::CONFLICT,
                "Space revision already has a conflicting runtime placement",
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler failed to claim Space placement: {error}"),
            );
        }
    };
    if !scheduler_placement.found
        || scheduler_placement.space_id != status.space_id
        || scheduler_placement.revision != status.revision
        || scheduler_placement.node_id.trim().is_empty()
        || scheduler_placement.execution_endpoint.trim().is_empty()
        || scheduler_placement.epoch == 0
    {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "scheduler returned an incomplete Space placement",
        );
    }
    if !matches!(scheduler_placement.state.as_str(), "starting" | "ready") {
        return api_error(
            StatusCode::CONFLICT,
            "Space placement is stopping or stopped",
        );
    }
    let device_api_url = if status.zero_gpu_enabled {
        match device_api_url(
            &state.gateway_config,
            &status.space_id,
            scheduler_placement.revision,
            scheduler_placement.epoch,
        ) {
            Ok(url) => url,
            Err(error) => {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Space Device API identity is not configured: {error}"),
                );
            }
        }
    } else {
        String::new()
    };
    let mut placement_candidate = SpaceRecord::from(&status);
    placement_candidate.desired_state = "running".into();
    placement_candidate.current_state = "starting".into();
    placement_candidate.deployment_status = "starting".into();
    placement_candidate.updated_at_secs = now_secs();
    placement_candidate.runtime_node_id = Some(scheduler_placement.node_id.clone());
    placement_candidate.runtime_state = Some("starting".into());
    placement_candidate.runtime_revision = Some(status.revision);
    placement_candidate.runtime_container_id = None;
    let placement = match state
        .space_store
        .claim_runtime_placement(&placement_candidate)
        .await
    {
        Ok(Some(placement)) => placement,
        Ok(None) => {
            return api_error(
                StatusCode::CONFLICT,
                "Space revision already has a conflicting runtime placement",
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("failed to claim persistent Space placement: {error}"),
            );
        }
    };
    state.spaces.write().await.insert(
        placement.space_id.clone(),
        SpaceStatus::from(placement.clone()),
    );
    if placement.runtime_node_id.as_deref() != Some(scheduler_placement.node_id.as_str())
        || placement.runtime_revision != Some(scheduler_placement.revision)
    {
        return api_error(
            StatusCode::CONFLICT,
            "Gateway and Scheduler placement records disagree",
        );
    }
    if placement.runtime_state.as_deref() == Some("ready") {
        let status = SpaceStatus::from(placement);
        return (StatusCode::OK, Json(status)).into_response();
    }
    let mut node_client =
        match connect_node_execution(&state, &scheduler_placement.execution_endpoint).await {
            Ok(client) => client,
            Err(error) => {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("Node Agent connection failed: {error}"),
                );
            }
        };
    let start_request = StartSpaceRequest {
        space_id: placement.space_id.clone(),
        revision: scheduler_placement.revision,
        epoch: scheduler_placement.epoch,
        image_ref: placement.image_ref.clone(),
        env_vars: placement.env_vars.clone(),
        device_api_url,
        zero_gpu_enabled: placement.zero_gpu_enabled,
        app_port: u32::from(placement.app_port),
    };
    let start_response = match tokio::time::timeout(
        Duration::from_secs(30),
        node_client.start_space(start_request),
    )
    .await
    {
        Ok(Ok(response)) => response.into_inner(),
        Ok(Err(error)) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("Node Agent failed to start Space: {error}"),
            );
        }
        Err(_) => {
            return api_error(
                StatusCode::GATEWAY_TIMEOUT,
                "timed out waiting for Node Agent to start Space",
            );
        }
    };
    if !start_response.accepted || start_response.container_id.is_empty() {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "Node Agent did not confirm a running Space container",
        );
    }

    let deployed_at = now_secs();
    let mut updated = SpaceStatus::from(placement.clone());
    updated.desired_state = "running".into();
    updated.current_state = "starting".into();
    updated.deployment_status = "starting".into();
    updated.runtime_state = Some("starting".into());
    updated.updated_at_secs = deployed_at;
    updated.last_deployed_at_secs = Some(deployed_at);
    updated.runtime_node_id = Some(scheduler_placement.node_id.clone());
    updated.runtime_revision = Some(updated.revision);
    updated.runtime_container_id = Some(start_response.container_id);
    let record = SpaceRecord::from(&updated);
    let commit_failure = match state
        .space_store
        .commit_runtime_placement(&placement, &record)
        .await
    {
        Ok(true) => None,
        Ok(false) => Some((
            StatusCode::CONFLICT,
            "Space placement changed while starting".to_string(),
        )),
        Err(error) => Some((
            StatusCode::BAD_GATEWAY,
            format!("failed to commit Space runtime placement: {error}"),
        )),
    };
    if let Some((status_code, message)) = commit_failure {
        match scheduler
            .transition_space_placement(TransitionSpacePlacementRequest {
                space_id: scheduler_placement.space_id.clone(),
                revision: scheduler_placement.revision,
                epoch: scheduler_placement.epoch,
                node_id: scheduler_placement.node_id.clone(),
                expected_state: "starting".into(),
                next_state: "stopping".into(),
            })
            .await
        {
            Ok(response) if response.get_ref().found => {}
            Ok(_) => tracing::warn!(
                space_id = %updated.space_id,
                "scheduler placement changed before runtime compensation"
            ),
            Err(error) => tracing::warn!(
                space_id = %updated.space_id,
                error = %error,
                "failed to transition scheduler placement before runtime compensation"
            ),
        }
        let cleanup_result = tokio::time::timeout(
            Duration::from_secs(10),
            node_client.stop_space(StopSpaceRequest {
                space_id: updated.space_id.clone(),
                revision: scheduler_placement.revision,
                epoch: scheduler_placement.epoch,
            }),
        )
        .await;
        let cleanup_message = match cleanup_result {
            Ok(Ok(response)) => {
                let stopped = response.into_inner().stopped;
                let scheduler_stopped = scheduler
                    .transition_space_placement(TransitionSpacePlacementRequest {
                        space_id: scheduler_placement.space_id.clone(),
                        revision: scheduler_placement.revision,
                        epoch: scheduler_placement.epoch,
                        node_id: scheduler_placement.node_id.clone(),
                        expected_state: "stopping".into(),
                        next_state: "stopped".into(),
                    })
                    .await
                    .is_ok_and(|response| response.get_ref().found);
                if !scheduler_stopped {
                    "runtime compensation completed but Scheduler placement remains unresolved"
                        .to_string()
                } else if stopped {
                    "compensation stopped the runtime".to_string()
                } else {
                    "runtime was already absent during compensation".to_string()
                }
            }
            Ok(Err(cleanup_error)) => {
                tracing::error!(
                space_id = %updated.space_id,
                error = %cleanup_error,
                "failed to compensate Space start after state persistence failure"
                );
                format!("runtime compensation failed: {cleanup_error}")
            }
            Err(_) => {
                tracing::error!(
                    space_id = %updated.space_id,
                    "timed out compensating Space start after state persistence failure"
                );
                "runtime compensation timed out".to_string()
            }
        };
        return api_error(status_code, format!("{message}; {cleanup_message}"));
    }
    if let Err(error) = state
        .space_store
        .append_audit(&SpaceAuditRecord::from_space(
            "space_deploy_started",
            &record,
        ))
        .await
    {
        tracing::error!(
            space_id = %updated.space_id,
            error = %error,
            "failed to persist Space deployment audit event"
        );
    }
    state
        .spaces
        .write()
        .await
        .insert(updated.space_id.clone(), updated.clone());
    (StatusCode::ACCEPTED, Json(updated)).into_response()
}

async fn stop_space(Path(space_id): Path<String>, State(state): State<AppState>) -> Response {
    let status = match load_space_status(&state, &space_id).await {
        Ok(Some(status)) => status,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, "Space not found"),
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("failed to load Space status: {error}"),
            );
        }
    };
    let (node_id, runtime_revision) =
        match (status.runtime_node_id.clone(), status.runtime_revision) {
            (Some(node_id), Some(revision)) => (node_id, revision),
            (None, None) => {
                let now = now_secs();
                let expected = SpaceRecord::from(&status);
                let mut updated = status;
                updated.desired_state = "stopped".into();
                updated.current_state = "stopped".into();
                updated.deployment_status = "stopped".into();
                updated.runtime_state = Some("stopped".into());
                updated.updated_at_secs = now;
                let record = SpaceRecord::from(&updated);
                match state
                    .space_store
                    .replace_space_if_unchanged(&expected, &record)
                    .await
                {
                    Ok(true) => {}
                    Ok(false) => {
                        return api_error(
                            StatusCode::CONFLICT,
                            "Space state changed while stopping",
                        );
                    }
                    Err(error) => {
                        return api_error(
                            StatusCode::BAD_GATEWAY,
                            format!("failed to persist Space stop state: {error}"),
                        );
                    }
                }
                if let Err(error) = state
                    .space_store
                    .append_audit(&SpaceAuditRecord::from_space("space_stopped", &record))
                    .await
                {
                    tracing::error!(
                        space_id = %updated.space_id,
                        error = %error,
                        "failed to persist Space stop audit event"
                    );
                }
                state
                    .spaces
                    .write()
                    .await
                    .insert(updated.space_id.clone(), updated.clone());
                return (StatusCode::OK, Json(updated)).into_response();
            }
            _ => {
                return api_error(
                    StatusCode::CONFLICT,
                    "Space runtime placement is incomplete; refusing to report it stopped",
                );
            }
        };
    let mut scheduler = match state.scheduler_client_pool.get_client().await {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler connection failed: {error}"),
            );
        }
    };
    let scheduler_placement = match scheduler
        .get_space_placement(GetSpacePlacementRequest {
            space_id: status.space_id.clone(),
        })
        .await
    {
        Ok(response) => response.into_inner(),
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("scheduler placement lookup failed: {error}"),
            );
        }
    };
    let scheduler_placement = if scheduler_placement.found {
        scheduler_placement
    } else {
        match scheduler
            .claim_space_placement(ClaimSpacePlacementRequest {
                space_id: status.space_id.clone(),
                revision: runtime_revision,
                preferred_node_id: node_id.clone(),
            })
            .await
        {
            Ok(response) => response.into_inner(),
            Err(error) => {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("failed to adopt existing Space placement: {error}"),
                );
            }
        }
    };
    if !scheduler_placement.found
        || scheduler_placement.revision != runtime_revision
        || scheduler_placement.node_id != node_id
        || scheduler_placement.execution_endpoint.trim().is_empty()
        || scheduler_placement.epoch == 0
    {
        return api_error(
            StatusCode::CONFLICT,
            "Scheduler and Gateway runtime placements disagree; Space was not marked stopped",
        );
    }
    if !matches!(
        scheduler_placement.state.as_str(),
        "starting" | "ready" | "stopping" | "stopped"
    ) {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "Scheduler returned an invalid Space placement state",
        );
    }
    let mut placement = scheduler_placement;
    if placement.state != "stopping" && placement.state != "stopped" {
        placement = match scheduler
            .transition_space_placement(TransitionSpacePlacementRequest {
                space_id: placement.space_id.clone(),
                revision: placement.revision,
                epoch: placement.epoch,
                node_id: placement.node_id.clone(),
                expected_state: placement.state.clone(),
                next_state: "stopping".into(),
            })
            .await
        {
            Ok(response) if response.get_ref().found => response.into_inner(),
            Ok(_) => {
                return api_error(
                    StatusCode::CONFLICT,
                    "Space placement changed before stop could begin",
                );
            }
            Err(error) => {
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("failed to persist Space stopping state: {error}"),
                );
            }
        };
    }
    let mut node_client = match connect_node_execution(&state, &placement.execution_endpoint).await
    {
        Ok(client) => client,
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("Node Agent connection failed: {error}"),
            );
        }
    };
    match tokio::time::timeout(
        Duration::from_secs(15),
        node_client.stop_space(StopSpaceRequest {
            space_id: status.space_id.clone(),
            revision: runtime_revision,
            epoch: placement.epoch,
        }),
    )
    .await
    {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("Node Agent failed to stop Space: {error}"),
            );
        }
        Err(_) => {
            return api_error(
                StatusCode::GATEWAY_TIMEOUT,
                "timed out waiting for Node Agent to stop Space",
            );
        }
    }

    let stopped_placement = match scheduler
        .transition_space_placement(TransitionSpacePlacementRequest {
            space_id: placement.space_id.clone(),
            revision: placement.revision,
            epoch: placement.epoch,
            node_id: placement.node_id.clone(),
            expected_state: placement.state.clone(),
            next_state: "stopped".into(),
        })
        .await
    {
        Ok(response) if response.get_ref().found => response.into_inner(),
        Ok(_) => {
            return api_error(
                StatusCode::CONFLICT,
                "Node Agent stopped Space but Scheduler placement changed concurrently",
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("Space stopped but Scheduler state update failed: {error}"),
            );
        }
    };
    if stopped_placement.state != "stopped" {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "Scheduler did not confirm the stopped placement state",
        );
    }

    let expected = SpaceRecord::from(&status);
    let record = match state
        .space_store
        .mark_runtime_stopped(&expected, now_secs())
        .await
    {
        Ok(Some(record)) => record,
        Ok(None) => {
            return api_error(
                StatusCode::CONFLICT,
                "Space runtime stopped but its persisted state changed concurrently",
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                format!("Space stopped but failed to persist runtime state: {error}"),
            );
        }
    };
    let updated = SpaceStatus::from(record.clone());
    if let Err(error) = state
        .space_store
        .append_audit(&SpaceAuditRecord::from_space("space_stopped", &record))
        .await
    {
        tracing::error!(
            space_id = %updated.space_id,
            error = %error,
            "failed to persist Space stop audit event"
        );
    }
    state
        .spaces
        .write()
        .await
        .insert(updated.space_id.clone(), updated.clone());
    (StatusCode::OK, Json(updated)).into_response()
}

async fn get_space_audit(
    Path(space_id): Path<String>,
    Query(query): Query<AuditQuery>,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let limit = query.limit.clamp(1, 200);
    let filter = SpaceAuditFilter {
        event: query.event,
        since_secs: query.since_secs,
        until_secs: query.until_secs,
        cursor: query.cursor,
    };
    let audit = state
        .space_store
        .list_audit(&space_id, &filter, limit)
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(Json(serde_json::json!({
        "space_id": space_id,
        "events": audit.events,
        "next_cursor": audit.next_cursor,
    })))
}

async fn task_status(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let client = state
        .scheduler_client_pool
        .get_client()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let response = get_task_status_with_retry(client, job_id)
        .await
        .map_err(|err| {
            if err.to_string().contains("NotFound") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_GATEWAY
            }
        })?;
    Ok(Json(serde_json::json!({
        "job_id": response.job_id,
        "status": response.status,
        "node_id": response.node_id,
        "slice_id": response.slice_id,
        "actual_secs": response.actual_secs,
        "dispatch_mode": response.dispatch_mode,
    })))
}

async fn task_events(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let client = state
        .scheduler_client_pool
        .get_client()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let response = get_task_events_with_retry(client, job_id)
        .await
        .map_err(|err| {
            if err.to_string().contains("NotFound") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_GATEWAY
            }
        })?;
    Ok(Json(serde_json::json!({
        "events": response.events.into_iter().map(|event| serde_json::json!({
            "job_id": event.job_id,
            "seq": event.seq,
            "kind": event.kind,
            "message": event.message,
            "emitted_at_secs": event.emitted_at_secs,
        })).collect::<Vec<_>>()
    })))
}

async fn task_result(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let client = state
        .scheduler_client_pool
        .get_client()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let response = get_task_events_with_retry(client, job_id.clone())
        .await
        .map_err(|err| {
            if err.to_string().contains("NotFound") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_GATEWAY
            }
        })?;

    let result_event = response
        .events
        .into_iter()
        .filter(|event| event.kind == "task_result")
        .max_by_key(|event| event.seq);

    match result_event {
        Some(event) => {
            let parsed = serde_json::from_str::<serde_json::Value>(&event.message)
                .unwrap_or_else(|_| serde_json::json!({ "message": event.message }));
            {
                let mut spaces = state.spaces.write().await;
                let snapshot = spaces
                    .values_mut()
                    .find(|space| space.last_job_id.as_deref() == Some(job_id.as_str()))
                    .map(|space| {
                        space.last_completed_job_id = Some(job_id.clone());
                        space.updated_at_secs = now_secs();
                        space.clone()
                    });
                drop(spaces);
                if let Some(snapshot) = snapshot {
                    persist_space_update(&state, &snapshot, "task_completed").await;
                }
            }
            Ok(Json(serde_json::json!({
                "job_id": job_id,
                "result": parsed,
                "emitted_at_secs": event.emitted_at_secs,
            })))
        }
        None => Err(StatusCode::NOT_FOUND),
    }
}

async fn task_events_stream(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>>, StatusCode> {
    let client = state
        .scheduler_client_pool
        .get_client()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let stream = stream_task_events_with_timeout(client, job_id)
        .await
        .map_err(|err| {
            if err.to_string().contains("NotFound") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_GATEWAY
            }
        })?
        .filter_map(|item| match item {
            Ok(event) => Some(Ok(Event::default().event(event.kind).data(
                serde_json::json!({
                    "job_id": event.job_id,
                    "seq": event.seq,
                    "message": event.message,
                    "emitted_at_secs": event.emitted_at_secs,
                })
                .to_string(),
            ))),
            Err(_) => None,
        });
    Ok(Sse::new(stream))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space_store::InMemorySpaceStore;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use gittins_engine::MockClock;
    use global_scheduler::{GlobalScheduler, service::SchedulerGrpcService};
    use node_agent::service::NodeExecutionService;
    use node_agent::worker_pool::WorkerPool;
    use proto_definitions::scheduler::node_execution_server::NodeExecutionServer;
    use proto_definitions::scheduler::scheduler_control_server::SchedulerControlServer;
    use proto_definitions::scheduler::{MigDevice, NodeHeartbeat};
    use shared_utils::config::RuntimeConfig;
    use shared_utils::config::{SchedulerConfig, StateBackend};
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use tonic::transport::Server;

    #[test]
    fn router_accepts_path_parameter_templates() {
        let _router = router();
    }

    #[test]
    fn device_schedule_response_uses_official_json_field_names() {
        let response = DeviceScheduleResponse {
            idle: false,
            nvidia_index: 3,
            nvidia_uuid: "MIG-device-uuid".into(),
            allow_token: "zt_lease_secret".into(),
        };
        assert_eq!(
            serde_json::to_value(response).unwrap(),
            serde_json::json!({
                "idle": false,
                "nvidiaIndex": 3,
                "nvidiaUUID": "MIG-device-uuid",
                "allowToken": "zt_lease_secret"
            })
        );
    }

    #[test]
    fn device_quota_scope_hashes_authenticated_tokens_and_shares_anonymous_scope() {
        let scope = device_quota_scope(Some("pro-token"), true);
        assert!(scope.starts_with("hf-device-token-sha256:"));
        assert!(!scope.contains("pro-token"));
        assert_eq!(scope, device_quota_scope(Some("pro-token"), true));
        assert_ne!(scope, device_quota_scope(Some("enterprise-token"), true));
        assert_eq!(
            device_quota_scope(None, false),
            device_quota_scope(Some("untrusted-token"), false)
        );
    }

    #[test]
    fn device_allow_token_carries_only_the_quota_lookup_scope() {
        let scope = "hf-device-anonymous";
        let encoded_scope = scope
            .as_bytes()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let token = format!("zt_lease_{}.{encoded_scope}", "a".repeat(128));
        assert_eq!(device_token_scope(&token).as_deref(), Some(scope));
        assert!(device_token_scope("zt_lease_not-a-random-token").is_none());
    }

    #[tokio::test]
    async fn device_schedule_queue_has_sse_headers_and_authentication_marker() {
        let channel =
            tonic::transport::Endpoint::from_static("http://127.0.0.1:50051").connect_lazy();
        let response = device_schedule_queue_response(
            SchedulerControlClient::new(channel),
            Uuid::new_v4().to_string(),
            1,
            true,
        );
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert_eq!(response.headers()["x-approve-result"], "approved");
        assert_eq!(response.headers()["x-authenticated"], "regular");
        assert_eq!(response.headers()["x-queuing-reason"], "node");
        assert_eq!(response.headers()["x-accel-buffering"], "no");
    }

    fn test_mig_inventory() -> Vec<MigDevice> {
        (0..6)
            .map(|index| {
                let uuid = format!("MIG-TEST-LARGE-{index}");
                MigDevice {
                    slice_id: format!("slot/{index}"),
                    device_uuid: uuid,
                    gpu_size: "large".into(),
                    profile: "2g.48gb".into(),
                }
            })
            .collect()
    }
    use tower::ServiceExt;

    fn test_scheduler_config() -> SchedulerConfig {
        SchedulerConfig {
            state_backend: StateBackend::InMemory,
            ..SchedulerConfig::default()
        }
    }

    fn current_heartbeat_secs() -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is before the Unix epoch")
            .as_secs_f64()
    }

    fn enable_mock_podman() {
        node_agent::container_runtime::set_mock_podman_mode_for_tests(true);
    }

    fn test_app_state(endpoint: &str, gateway_config: GatewayConfig) -> AppState {
        AppState {
            scheduler_client_pool: Arc::new(SchedulerClientPool::new(endpoint.into())),
            gateway_config,
            spaces: Arc::new(RwLock::new(HashMap::new())),
            space_store: Arc::new(InMemorySpaceStore::default()),
        }
    }

    #[tokio::test]
    async fn configured_space_is_not_reported_ready_before_runtime_startup() {
        let state = test_app_state("http://127.0.0.1:53251", GatewayConfig::default());
        let response = app(state.clone())
            .oneshot(
                Request::put("/spaces/demo")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "image_ref": "registry.example/demo:latest"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let status: SpaceStatus = serde_json::from_slice(&body).unwrap();
        assert_eq!(status.current_state, "configured");
        assert_eq!(status.deployment_status, "configured");
    }

    #[tokio::test]
    async fn space_upsert_rejects_zero_app_port() {
        let state = test_app_state("http://127.0.0.1:53251", GatewayConfig::default());
        let response = app(state.clone())
            .oneshot(
                Request::put("/spaces/demo")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "image_ref": "registry.example/demo:latest",
                            "app_port": 0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(!state.spaces.read().await.contains_key("demo"));
    }

    #[tokio::test]
    async fn device_schedule_reports_illegal_duration_in_official_quota_shape() {
        let signing_secret = "test-device-api-signing-secret-32-bytes-minimum";
        let state = test_app_state(
            "http://127.0.0.1:53251",
            GatewayConfig {
                device_api_signing_secret: signing_secret.into(),
                ..GatewayConfig::default()
            },
        );
        let identity = issue_device_identity(signing_secret, "demo", 1, 1).unwrap();
        let response = app(state)
            .oneshot(
                Request::post(format!(
                    "/device/{identity}/schedule?cgroupPath=%2Fkubepods%2Fdemo&taskId=42&enableQueue=true&tokenVersion=2&durationSeconds=0"
                ))
                .body(Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()["content-type"], "application/json");
        assert_eq!(response.headers()["x-approve-result"], "illegal-duration");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::json!({"left": 0, "wait": -1})
        );
    }

    #[tokio::test]
    async fn device_schedule_rejects_invalid_official_parameters() {
        let signing_secret = "test-device-api-signing-secret-32-bytes-minimum";
        let state = test_app_state(
            "http://127.0.0.1:53251",
            GatewayConfig {
                device_api_signing_secret: signing_secret.into(),
                ..GatewayConfig::default()
            },
        );
        let identity = issue_device_identity(signing_secret, "demo", 1, 1).unwrap();
        let response = app(state)
            .oneshot(
                Request::post(format!(
                    "/device/{identity}/schedule?cgroupPath=%2Fkubepods%2Fdemo&taskId=42&enableQueue=false&tokenVersion=1"
                ))
                .body(Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn device_allow_rejects_pid_one_before_scheduler_access() {
        let secret = "test-device-api-signing-secret-32-bytes-minimum";
        let identity = issue_device_identity(secret, "owner/demo", 1, 1).unwrap();
        let config = GatewayConfig {
            device_api_signing_secret: secret.into(),
            ..GatewayConfig::default()
        };
        let response = app(test_app_state("http://127.0.0.1:53251", config))
            .oneshot(
                Request::post(format!(
                    "/device/{identity}/allow?allowToken=zt_lease_invalid&pid=1"
                ))
                .body(Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn deploy_and_stop_drive_the_node_agent_space_runtime() {
        enable_mock_podman();
        let scheduler_addr = "127.0.0.1:53451".parse().unwrap();
        let node_addr = "127.0.0.1:53452".parse().unwrap();
        let scheduler = Arc::new(
            GlobalScheduler::new(MockClock::default(), test_scheduler_config())
                .await
                .unwrap(),
        );
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let scheduler_service = SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });
        let node_service = NodeExecutionService::new(
            Arc::new(Mutex::new(WorkerPool::with_default_layout())),
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:53451".into()),
            RuntimeConfig::default(),
        )
        .with_node_id("node-space".into());
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-space".into(),
                large_free: 2,
                xlarge_free: 1,
                utilization: 0.1,
                execution_endpoint: "http://127.0.0.1:53452".into(),
                worker_pool_health: 3,
                running_jobs: 0,
                avg_utilization: 0.1,
                min_utilization: 0.1,
                avg_gpu_temp: 50,
                avg_gpu_power: 100,
                is_healthy: true,
                mig_devices: test_mig_inventory(),
                heartbeat_at_secs: current_heartbeat_secs(),
            })
            .await;

        let state = test_app_state(
            "http://127.0.0.1:53451",
            GatewayConfig {
                device_api_base_url: "http://127.0.0.1:8080".into(),
                device_api_signing_secret: "test-device-api-signing-secret-32-bytes-minimum".into(),
                ..GatewayConfig::default()
            },
        );
        state.spaces.write().await.insert(
            "demo".into(),
            SpaceStatus {
                space_id: "demo".into(),
                image_ref: "registry.example/demo:latest".into(),
                zero_gpu_enabled: true,
                app_port: 7860,
                desired_state: "running".into(),
                current_state: "configured".into(),
                deployment_status: "configured".into(),
                revision: 1,
                updated_at_secs: 1.0,
                last_deployed_at_secs: None,
                last_job_id: None,
                last_completed_job_id: None,
                env_vars: HashMap::new(),
                runtime_node_id: None,
                runtime_state: None,
                runtime_revision: None,
                runtime_container_id: None,
            },
        );
        let record = SpaceRecord::from(&state.spaces.read().await["demo"]);
        state.space_store.upsert_space(&record).await.unwrap();

        let app = app(state.clone());
        let response = app
            .clone()
            .oneshot(
                Request::post("/spaces/demo/deploy")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let deployed: SpaceStatus = serde_json::from_slice(&body).unwrap();
        assert_eq!(deployed.current_state, "starting");
        assert_eq!(deployed.runtime_state.as_deref(), Some("starting"));
        assert_eq!(deployed.runtime_node_id.as_deref(), Some("node-space"));
        assert!(deployed.runtime_container_id.is_some());

        let placement = scheduler
            .get_space_placement("demo")
            .await
            .unwrap()
            .unwrap();
        let identity = issue_device_identity(
            &state.gateway_config.device_api_signing_secret,
            "demo",
            1,
            placement.epoch,
        )
        .unwrap();
        let response = app
            .clone()
            .oneshot(
                Request::post(format!("/device/{identity}/startup-report"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            state.spaces.read().await["demo"].runtime_state.as_deref(),
            Some("ready")
        );
        assert_eq!(
            scheduler
                .get_space_placement("demo")
                .await
                .unwrap()
                .unwrap()
                .state,
            global_scheduler::state::SpacePlacementState::Ready
        );

        let response = app
            .clone()
            .oneshot(
                Request::post(format!("/device/{identity}/startup-report"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let response = app
            .oneshot(
                Request::post("/spaces/demo/stop")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            state.spaces.read().await["demo"].runtime_state.as_deref(),
            Some("stopped")
        );
        let persisted = state.space_store.load_spaces().await.unwrap();
        assert_eq!(persisted["demo"].runtime_state.as_deref(), Some("stopped"));
    }

    #[tokio::test]
    async fn stop_refuses_incomplete_runtime_placement() {
        let state = test_app_state("http://127.0.0.1:53251", GatewayConfig::default());
        state.spaces.write().await.insert(
            "demo".into(),
            SpaceStatus {
                space_id: "demo".into(),
                image_ref: "registry.example/demo:latest".into(),
                zero_gpu_enabled: true,
                app_port: 7860,
                desired_state: "running".into(),
                current_state: "starting".into(),
                deployment_status: "starting".into(),
                revision: 1,
                updated_at_secs: 1.0,
                last_deployed_at_secs: None,
                last_job_id: None,
                last_completed_job_id: None,
                env_vars: HashMap::new(),
                runtime_node_id: Some("node-space".into()),
                runtime_state: Some("starting".into()),
                runtime_revision: None,
                runtime_container_id: None,
            },
        );
        let record = SpaceRecord::from(&state.spaces.read().await["demo"]);
        state.space_store.upsert_space(&record).await.unwrap();

        let response = app(state.clone())
            .oneshot(
                Request::post("/spaces/demo/stop")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert_eq!(state.spaces.read().await["demo"].current_state, "starting");
    }

    #[tokio::test]
    async fn http_predict_and_task_status_work() {
        enable_mock_podman();
        let scheduler_addr = "127.0.0.1:53051".parse().unwrap();
        let node_addr = "127.0.0.1:53052".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(MockClock::default(), test_scheduler_config())
                .await
                .unwrap(),
        );
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let scheduler_service = SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        let pool = Arc::new(Mutex::new(WorkerPool::with_uds_root(
            "/tmp/zerotgpu-gateway-task-status-test",
        )));
        {
            let guard = pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:53051".into()),
            RuntimeConfig::default(),
        );
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-http".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:53052".into(),
                worker_pool_health: 6,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.2,
                avg_gpu_temp: 60,
                avg_gpu_power: 150,
                is_healthy: true,
                mig_devices: test_mig_inventory(),
                heartbeat_at_secs: current_heartbeat_secs(),
            })
            .await;

        let app = app(test_app_state(
            "http://127.0.0.1:53051",
            GatewayConfig::default(),
        ));

        let response = app
            .clone()
            .oneshot(
                Request::post("/predict")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "user_id": "http-user",
                            "space_id": "http-space",
                            "tier": "pro",
                            "gpu_size": "large",
                            "duration_hint_secs": 5.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let job_id = payload["job_id"].as_str().unwrap().to_string();
        assert_eq!(payload["cluster_status"]["active_nodes"], 1);
        assert_eq!(payload["cluster_status"]["free_large_capacity"], 6);
        assert_eq!(payload["cluster_status"]["free_xlarge_capacity"], 1);
        assert_eq!(payload["cluster_status"]["normal_dispatches"], 0);
        assert_eq!(payload["cluster_status"]["degraded_dispatches"], 0);
        assert_eq!(payload["cluster_status"]["fallback_dispatches"], 0);
        assert_eq!(payload["cluster_status"]["backpressure_level"], "normal");
        assert_eq!(payload["cluster_status"]["admission_reason"], "normal");
        assert_eq!(payload["cluster_status"]["free_admission"], "allow");
        assert_eq!(payload["cluster_status"]["pro_admission"], "allow");
        assert_eq!(payload["cluster_status"]["enterprise_admission"], "allow");
        assert_eq!(
            payload["cluster_status"]["nodes"].as_array().unwrap().len(),
            1
        );
        assert_eq!(
            payload["cluster_status"]["nodes"][0]["node_id"],
            "node-http"
        );
        assert_eq!(payload["cluster_status"]["nodes"][0]["health"], "healthy");
        assert_eq!(
            payload["cluster_status"]["nodes"][0]["worker_pool_health"],
            6
        );
        assert_eq!(payload["cluster_status"]["nodes"][0]["running_jobs"], 0);
        assert!(
            payload["cluster_status"]["nodes"][0]["last_heartbeat_secs"]
                .as_f64()
                .is_some()
        );

        tokio::time::sleep(std::time::Duration::from_millis(120)).await;

        let response = app
            .clone()
            .oneshot(
                Request::get(format!("/tasks/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["job_id"], job_id);
        assert!(payload["status"].as_str().is_some());
        assert!(payload["dispatch_mode"].as_str().is_some());

        let mut saw_worker_log = false;
        let mut saw_completed = false;
        for _ in 0..20 {
            let response = app
                .clone()
                .oneshot(
                    Request::get(format!("/tasks/{job_id}/events"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let events = payload["events"].as_array().unwrap();
            assert!(events.iter().any(|event| event["kind"] == "queued"));
            saw_worker_log = events.iter().any(|event| event["kind"] == "worker_log");
            saw_completed = events.iter().any(|event| event["kind"] == "completed");
            if saw_worker_log && saw_completed {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        }
        assert!(saw_worker_log);
        assert!(saw_completed);
    }

    #[tokio::test]
    async fn http_predict_hard_throttle_returns_429() {
        let app = app(test_app_state(
            "http://127.0.0.1:59999",
            GatewayConfig {
                admission: shared_utils::config::AdmissionConfig {
                    queue_depth_soft_limit: 10,
                },
                ..GatewayConfig::default()
            },
        ));

        let response = app
            .clone()
            .oneshot(
                Request::post("/predict")
                    .header("content-type", "application/json")
                    .header("x-queue-depth", "50")
                    .header("x-cluster-load", "0.99")
                    .body(Body::from(
                        serde_json::json!({
                            "user_id": "http-user",
                            "space_id": "http-space",
                            "tier": "free",
                            "gpu_size": "large",
                            "duration_hint_secs": 5.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn http_admission_endpoint_reports_current_policy() {
        let scheduler_addr = "127.0.0.1:53251".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(MockClock::default(), test_scheduler_config())
                .await
                .unwrap(),
        );
        let scheduler_service = SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        let app = app(test_app_state(
            "http://127.0.0.1:53251",
            GatewayConfig::default(),
        ));

        let response = app
            .clone()
            .oneshot(Request::get("/queue-size").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let queue_size: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(queue_size.is_number());
        assert_eq!(queue_size.as_u64(), Some(0));

        let response = app
            .oneshot(Request::get("/admission").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["backpressure_level"], "normal");
        assert_eq!(payload["admission_reason"], "normal");
        assert_eq!(payload["free_admission"], "allow");
        assert_eq!(payload["pro_admission"], "allow");
        assert_eq!(payload["enterprise_admission"], "allow");
    }

    #[tokio::test]
    async fn http_metrics_endpoint_exposes_admission_metrics() {
        let scheduler_addr = "127.0.0.1:53351".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(MockClock::default(), test_scheduler_config())
                .await
                .unwrap(),
        );
        let scheduler_service = SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        let app = app(test_app_state(
            "http://127.0.0.1:53351",
            GatewayConfig::default(),
        ));

        let response = app
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let metrics = String::from_utf8(body.to_vec()).unwrap();
        assert!(metrics.contains("zerotgpu_gateway_backpressure_level"));
        assert!(metrics.contains("zerotgpu_gateway_admission_tier"));
        assert!(metrics.contains("zerotgpu_gateway_dispatch_mode_total"));
    }

    #[tokio::test]
    async fn http_predict_hard_throttle_on_fallback_dispatches() {
        let app = app(test_app_state(
            "http://127.0.0.1:59999",
            GatewayConfig::default(),
        ));

        let response = app
            .oneshot(
                Request::post("/predict")
                    .header("content-type", "application/json")
                    .header("x-fallback-dispatches", "1")
                    .body(Body::from(
                        serde_json::json!({
                            "user_id": "http-user",
                            "space_id": "http-space",
                            "tier": "free",
                            "gpu_size": "large",
                            "duration_hint_secs": 5.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn http_predict_soft_throttle_rejects_free_but_allows_pro() {
        let app = app(test_app_state(
            "http://127.0.0.1:59999",
            GatewayConfig::default(),
        ));

        let free_response = app
            .clone()
            .oneshot(
                Request::post("/predict")
                    .header("content-type", "application/json")
                    .header("x-degraded-dispatches", "1")
                    .body(Body::from(
                        serde_json::json!({
                            "user_id": "free-user",
                            "space_id": "free-space",
                            "tier": "free",
                            "gpu_size": "large",
                            "duration_hint_secs": 5.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(free_response.status(), StatusCode::TOO_MANY_REQUESTS);

        let pro_response = app
            .oneshot(
                Request::post("/predict")
                    .header("content-type", "application/json")
                    .header("x-degraded-dispatches", "1")
                    .body(Body::from(
                        serde_json::json!({
                            "user_id": "pro-user",
                            "space_id": "pro-space",
                            "tier": "pro",
                            "gpu_size": "large",
                            "duration_hint_secs": 5.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pro_response.status(), StatusCode::BAD_GATEWAY);
    }

    #[tokio::test]
    async fn http_predict_hard_throttle_allows_enterprise_override() {
        let app = app(test_app_state(
            "http://127.0.0.1:59999",
            GatewayConfig::default(),
        ));

        let response = app
            .oneshot(
                Request::post("/predict")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer enterprise-token")
                    .header("x-fallback-dispatches", "1")
                    .body(Body::from(
                        serde_json::json!({
                            "user_id": "ent-user",
                            "space_id": "ent-space",
                            "tier": "free",
                            "gpu_size": "large",
                            "duration_hint_secs": 5.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    }

    #[tokio::test]
    async fn http_predict_uses_bearer_tier_override() {
        enable_mock_podman();
        let scheduler_addr = "127.0.0.1:53151".parse().unwrap();
        let node_addr = "127.0.0.1:53152".parse().unwrap();

        let scheduler = Arc::new(
            GlobalScheduler::new(MockClock::default(), test_scheduler_config())
                .await
                .unwrap(),
        );
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        let scheduler_service = SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        let pool = Arc::new(Mutex::new(WorkerPool::with_uds_root(
            "/tmp/zerotgpu-gateway-tier-override-test",
        )));
        {
            let guard = pool.lock().await;
            node_agent::uds::start_mock_worker_pool(&guard);
        }
        let node_service = NodeExecutionService::new(
            pool,
            Arc::new(node_agent::image_manager::ImageManager::default()),
            Arc::new("http://127.0.0.1:53151".into()),
            RuntimeConfig::default(),
        );
        tokio::spawn(async move {
            Server::builder()
                .add_service(NodeExecutionServer::new(node_service))
                .serve(node_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        scheduler
            .register_node(NodeHeartbeat {
                node_id: "node-auth".into(),
                large_free: 6,
                xlarge_free: 1,
                utilization: 0.2,
                execution_endpoint: "http://127.0.0.1:53152".into(),
                worker_pool_health: 6,
                running_jobs: 0,
                avg_utilization: 0.2,
                min_utilization: 0.2,
                avg_gpu_temp: 60,
                avg_gpu_power: 150,
                is_healthy: true,
                mig_devices: test_mig_inventory(),
                heartbeat_at_secs: current_heartbeat_secs(),
            })
            .await;

        let app = app(test_app_state(
            "http://127.0.0.1:53151",
            GatewayConfig::default(),
        ));

        let response = app
            .oneshot(
                Request::post("/predict")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer enterprise-token")
                    .body(Body::from(
                        serde_json::json!({
                            "user_id": "auth-user",
                            "space_id": "auth-space",
                            "tier": "free",
                            "gpu_size": "large",
                            "duration_hint_secs": 5.0
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn http_space_audit_endpoint_filters_events() {
        let store = Arc::new(InMemorySpaceStore::default());
        let app = app(AppState {
            scheduler_client_pool: Arc::new(SchedulerClientPool::new(
                "http://127.0.0.1:59999".into(),
            )),
            gateway_config: GatewayConfig::default(),
            spaces: Arc::new(RwLock::new(HashMap::new())),
            space_store: store.clone(),
        });

        store
            .append_audit(&SpaceAuditRecord {
                event: "space_upserted".into(),
                space_id: "audit-space".into(),
                revision: 1,
                desired_state: "running".into(),
                current_state: "ready".into(),
                deployment_status: "configured".into(),
                updated_at_secs: 100.0,
                last_job_id: None,
                last_completed_job_id: None,
            })
            .await
            .unwrap();
        store
            .append_audit(&SpaceAuditRecord {
                event: "space_deployed".into(),
                space_id: "audit-space".into(),
                revision: 2,
                desired_state: "running".into(),
                current_state: "ready".into(),
                deployment_status: "deployed".into(),
                updated_at_secs: 200.0,
                last_job_id: None,
                last_completed_job_id: None,
            })
            .await
            .unwrap();

        let response = app
            .oneshot(
                Request::get(
                    "/spaces/audit-space/audit?event=space_deployed&since_secs=150&until_secs=250",
                )
                .body(Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let events = payload["events"].as_array().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["event"], "space_deployed");
    }

    #[tokio::test]
    async fn http_space_audit_endpoint_returns_next_cursor() {
        let store = Arc::new(InMemorySpaceStore::default());
        let app = app(AppState {
            scheduler_client_pool: Arc::new(SchedulerClientPool::new(
                "http://127.0.0.1:59999".into(),
            )),
            gateway_config: GatewayConfig::default(),
            spaces: Arc::new(RwLock::new(HashMap::new())),
            space_store: store.clone(),
        });

        for (revision, updated_at_secs) in [(1, 100.0), (2, 200.0)] {
            store
                .append_audit(&SpaceAuditRecord {
                    event: "space_deployed".into(),
                    space_id: "cursor-space".into(),
                    revision,
                    desired_state: "running".into(),
                    current_state: "ready".into(),
                    deployment_status: "deployed".into(),
                    updated_at_secs,
                    last_job_id: None,
                    last_completed_job_id: None,
                })
                .await
                .unwrap();
        }

        let response = app
            .clone()
            .oneshot(
                Request::get("/spaces/cursor-space/audit?limit=1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["events"].as_array().unwrap().len(), 1);
        let next_cursor = payload["next_cursor"].as_str().unwrap().to_string();

        let response = app
            .clone()
            .oneshot(
                Request::get(format!(
                    "/spaces/cursor-space/audit?limit=1&cursor={next_cursor}"
                ))
                .body(Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["events"].as_array().unwrap().len(), 1);
        assert!(payload["next_cursor"].is_null());
    }
}
