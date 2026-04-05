use std::sync::Arc;
use std::{collections::HashMap, time::SystemTime};

use crate::auth::tier_from_bearer;
use crate::backpressure::{decide, decide_admission, AdmissionDecision};
use crate::rpc_wrapper::{
    fetch_cluster_status_with_retry, get_task_events_with_retry, get_task_status_with_retry,
    stream_task_events_with_timeout, submit_task_with_retry,
};
use crate::scheduler_client_pool::SchedulerClientPool;
use crate::space_store::{SpaceAuditFilter, SpaceAuditRecord, SpaceRecord, SpaceStore};
use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse,
    },
    routing::{get, post},
    Json, Router,
};
use proto_definitions::scheduler::SubmitTaskRequest;
use serde::{Deserialize, Serialize};
use shared_utils::config::GatewayConfig;
use std::convert::Infallible;
use tokio::sync::RwLock;
use tokio_stream::StreamExt;

#[derive(Clone)]
pub struct AppState {
    pub scheduler_client_pool: Arc<SchedulerClientPool>,
    pub gateway_config: GatewayConfig,
    pub spaces: Arc<RwLock<HashMap<String, SpaceStatus>>>,
    pub space_store: Arc<dyn SpaceStore>,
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
    pub desired_state: String,
    pub current_state: String,
    pub deployment_status: String,
    pub revision: u64,
    pub updated_at_secs: f64,
    pub last_deployed_at_secs: Option<f64>,
    pub last_job_id: Option<String>,
    pub last_completed_job_id: Option<String>,
    pub env_vars: std::collections::HashMap<String, String>,
}

#[derive(Deserialize)]
pub struct SpaceUpsertPayload {
    pub image_ref: String,
    #[serde(default = "default_space_state")]
    pub desired_state: String,
    #[serde(default)]
    pub env_vars: std::collections::HashMap<String, String>,
}

fn default_space_state() -> String {
    "running".into()
}

fn compute_space_current_state(desired_state: &str) -> String {
    match desired_state {
        "paused" => "paused".into(),
        "stopped" => "stopped".into(),
        _ => "ready".into(),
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
            desired_state: value.desired_state,
            current_state: value.current_state,
            deployment_status: value.deployment_status,
            revision: value.revision,
            updated_at_secs: value.updated_at_secs,
            last_deployed_at_secs: value.last_deployed_at_secs,
            last_job_id: value.last_job_id,
            last_completed_job_id: value.last_completed_job_id,
            env_vars: value.env_vars,
        }
    }
}

impl From<&SpaceStatus> for SpaceRecord {
    fn from(value: &SpaceStatus) -> Self {
        Self {
            space_id: value.space_id.clone(),
            image_ref: value.image_ref.clone(),
            desired_state: value.desired_state.clone(),
            current_state: value.current_state.clone(),
            deployment_status: value.deployment_status.clone(),
            revision: value.revision,
            updated_at_secs: value.updated_at_secs,
            last_deployed_at_secs: value.last_deployed_at_secs,
            last_job_id: value.last_job_id.clone(),
            last_completed_job_id: value.last_completed_job_id.clone(),
            env_vars: value.env_vars.clone(),
        }
    }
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
        .route("/spaces/:space_id", get(get_space_status).put(upsert_space))
        .route("/spaces/:space_id/deploy", post(deploy_space))
        .route("/spaces/:space_id/audit", get(get_space_audit))
        .route("/tasks/:job_id", get(task_status))
        .route("/tasks/:job_id/result", get(task_result))
        .route("/tasks/:job_id/events", get(task_events))
        .route("/tasks/:job_id/events/stream", get(task_events_stream))
        .route("/results/:job_id", get(task_result))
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
        let space_entry = spaces.entry(space_id.clone()).or_insert_with(|| SpaceStatus {
            space_id: space_id.clone(),
            image_ref: image_ref.clone(),
            desired_state: desired_state.clone(),
            current_state: current_state.clone(),
            deployment_status: "active".into(),
            revision: 1,
            updated_at_secs,
            last_deployed_at_secs: Some(updated_at_secs),
            last_job_id: None,
            last_completed_job_id: None,
            env_vars: env_vars.clone(),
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
    let spaces = state.spaces.read().await;
    let status = spaces.get(&space_id).cloned().ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(status))
}

async fn upsert_space(
    Path(space_id): Path<String>,
    State(state): State<AppState>,
    Json(payload): Json<SpaceUpsertPayload>,
) -> Result<Json<SpaceStatus>, StatusCode> {
    let mut spaces = state.spaces.write().await;
    let current_revision = spaces.get(&space_id).map(|status| status.revision).unwrap_or(0);
    let status = SpaceStatus {
        space_id: space_id.clone(),
        image_ref: payload.image_ref,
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
    };
    spaces.insert(space_id, status.clone());
    drop(spaces);
    persist_space_update(&state, &status, "space_upserted").await;
    Ok(Json(status))
}

async fn deploy_space(
    Path(space_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<SpaceStatus>, StatusCode> {
    let mut spaces = state.spaces.write().await;
    let response = {
        let status = spaces.get_mut(&space_id).ok_or(StatusCode::NOT_FOUND)?;
        status.revision += 1;
        status.desired_state = "running".into();
        status.current_state = "ready".into();
        status.deployment_status = "deployed".into();
        status.updated_at_secs = now_secs();
        status.last_deployed_at_secs = Some(status.updated_at_secs);
        status.clone()
    };
    drop(spaces);
    persist_space_update(&state, &response, "space_deployed").await;
    Ok(Json(response))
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
                        space.deployment_status = "ready".into();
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
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use crate::space_store::InMemorySpaceStore;
    use gittins_engine::MockClock;
    use global_scheduler::{service::SchedulerGrpcService, GlobalScheduler};
    use node_agent::service::NodeExecutionService;
    use node_agent::worker_pool::WorkerPool;
    use proto_definitions::scheduler::node_execution_server::NodeExecutionServer;
    use proto_definitions::scheduler::scheduler_control_server::SchedulerControlServer;
    use proto_definitions::scheduler::NodeHeartbeat;
    use shared_utils::config::{SchedulerConfig, StateBackend};
    use shared_utils::config::RuntimeConfig;
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use tonic::transport::Server;
    use tower::ServiceExt;

    fn test_scheduler_config() -> SchedulerConfig {
        SchedulerConfig {
            state_backend: StateBackend::InMemory,
            ..SchedulerConfig::default()
        }
    }

    fn enable_mock_podman() {
        std::env::set_var("MOCK_PODMAN", "1");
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

        let pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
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
        assert!(payload["cluster_status"]["nodes"][0]["last_heartbeat_secs"]
            .as_f64()
            .is_some());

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

        let pool = Arc::new(Mutex::new(WorkerPool::with_default_layout()));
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
