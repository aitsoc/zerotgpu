use std::sync::Arc;

use crate::auth::tier_from_bearer;
use crate::backpressure::{decide, decide_admission, AdmissionDecision};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse,
    },
    routing::{get, post},
    Json, Router,
};
use proto_definitions::scheduler::scheduler_control_client::SchedulerControlClient;
use proto_definitions::scheduler::{
    GetClusterStatusRequest, GetTaskStatusRequest, SubmitTaskRequest,
};
use serde::{Deserialize, Serialize};
use shared_utils::config::GatewayConfig;
use std::convert::Infallible;
use tokio_stream::StreamExt;

#[derive(Clone)]
pub struct AppState {
    pub scheduler_endpoint: Arc<String>,
    pub gateway_config: GatewayConfig,
}

#[derive(Serialize)]
pub struct StatusResponse {
    pub service: &'static str,
    pub status: &'static str,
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

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/status", get(status))
        .route("/admission", get(admission_status))
        .route("/metrics", get(metrics))
        .route("/predict", post(predict))
        .route("/tasks/:job_id", get(task_status))
        .route("/tasks/:job_id/events", get(task_events))
        .route("/tasks/:job_id/events/stream", get(task_events_stream))
}

pub fn app(state: AppState) -> Router {
    router().with_state(state)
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
        "backpressure_level": cluster.backpressure_level,
        "admission_reason": cluster.admission_reason,
        "free_admission": cluster.free_admission,
        "pro_admission": cluster.pro_admission,
        "enterprise_admission": cluster.enterprise_admission,
        "normal_dispatches": cluster.normal_dispatches,
        "degraded_dispatches": cluster.degraded_dispatches,
        "fallback_dispatches": cluster.fallback_dispatches,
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
    let mut client = SchedulerControlClient::connect((*state.scheduler_endpoint).clone())
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    client
        .get_cluster_status(GetClusterStatusRequest {})
        .await
        .map(|resp| resp.into_inner())
        .map_err(|_| StatusCode::BAD_GATEWAY)
}

async fn predict(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<PredictPayload>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let cluster = match SchedulerControlClient::connect((*state.scheduler_endpoint).clone()).await {
        Ok(mut client) => client
            .get_cluster_status(GetClusterStatusRequest {})
            .await
            .ok()
            .map(|resp| resp.into_inner()),
        Err(_) => None,
    };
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
    let effective_tier = match tier_from_bearer(bearer) {
        gittins_engine::UserTier::Enterprise => "enterprise",
        gittins_engine::UserTier::Pro => "pro",
        gittins_engine::UserTier::Free => payload.tier.as_str(),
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

    let mut client = SchedulerControlClient::connect((*state.scheduler_endpoint).clone())
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let response = client
        .submit_task(SubmitTaskRequest {
            user_id: payload.user_id,
            space_id: payload.space_id,
            tier: effective_tier,
            gpu_size: payload.gpu_size,
            duration_hint_secs: payload.duration_hint_secs,
            image_ref: payload.image_ref,
            env_vars: payload.env_vars,
            secrets: payload.secrets,
        })
        .await
        .map_err(|status| match status.code() {
            tonic::Code::ResourceExhausted => StatusCode::TOO_MANY_REQUESTS,
            tonic::Code::DeadlineExceeded => StatusCode::REQUEST_TIMEOUT,
            _ => StatusCode::BAD_GATEWAY,
        })?
        .into_inner();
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

async fn task_status(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let mut client = SchedulerControlClient::connect((*state.scheduler_endpoint).clone())
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let response = client
        .get_task_status(GetTaskStatusRequest { job_id })
        .await
        .map_err(|status| match status.code() {
            tonic::Code::NotFound => StatusCode::NOT_FOUND,
            _ => StatusCode::BAD_GATEWAY,
        })?
        .into_inner();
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
    let mut client = SchedulerControlClient::connect((*state.scheduler_endpoint).clone())
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let response = client
        .get_task_events(GetTaskStatusRequest { job_id })
        .await
        .map_err(|status| match status.code() {
            tonic::Code::NotFound => StatusCode::NOT_FOUND,
            _ => StatusCode::BAD_GATEWAY,
        })?
        .into_inner();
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

async fn task_events_stream(
    Path(job_id): Path<String>,
    State(state): State<AppState>,
) -> Result<Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>>, StatusCode> {
    let mut client = SchedulerControlClient::connect((*state.scheduler_endpoint).clone())
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let stream = client
        .stream_task_events(GetTaskStatusRequest { job_id })
        .await
        .map_err(|status| match status.code() {
            tonic::Code::NotFound => StatusCode::NOT_FOUND,
            _ => StatusCode::BAD_GATEWAY,
        })?
        .into_inner()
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
    use gittins_engine::MockClock;
    use global_scheduler::{service::SchedulerGrpcService, GlobalScheduler};
    use node_agent::service::NodeExecutionService;
    use node_agent::worker_pool::WorkerPool;
    use proto_definitions::scheduler::node_execution_server::NodeExecutionServer;
    use proto_definitions::scheduler::scheduler_control_server::SchedulerControlServer;
    use proto_definitions::scheduler::NodeHeartbeat;
    use shared_utils::config::SchedulerConfig;
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use tonic::transport::Server;
    use tower::ServiceExt;

    #[tokio::test]
    async fn http_predict_and_task_status_work() {
        let scheduler_addr = "127.0.0.1:53051".parse().unwrap();
        let node_addr = "127.0.0.1:53052".parse().unwrap();

        let scheduler = Arc::new(GlobalScheduler::new(
            MockClock::default(),
            SchedulerConfig::default(),
        ));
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
        let node_service =
            NodeExecutionService::new(pool, Arc::new("http://127.0.0.1:53051".into()));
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
            })
            .await;

        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:53051".into()),
            gateway_config: GatewayConfig::default(),
        });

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
        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:59999".into()),
            gateway_config: GatewayConfig {
                admission: shared_utils::config::AdmissionConfig {
                    queue_depth_soft_limit: 10,
                },
                ..GatewayConfig::default()
            },
        });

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

        let scheduler = Arc::new(GlobalScheduler::new(
            MockClock::default(),
            SchedulerConfig::default(),
        ));
        let scheduler_service = SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:53251".into()),
            gateway_config: GatewayConfig::default(),
        });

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

        let scheduler = Arc::new(GlobalScheduler::new(
            MockClock::default(),
            SchedulerConfig::default(),
        ));
        let scheduler_service = SchedulerGrpcService::new(scheduler.clone());
        tokio::spawn(async move {
            Server::builder()
                .add_service(SchedulerControlServer::new(scheduler_service))
                .serve(scheduler_addr)
                .await
                .unwrap();
        });

        tokio::time::sleep(std::time::Duration::from_millis(150)).await;

        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:53351".into()),
            gateway_config: GatewayConfig::default(),
        });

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
        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:59999".into()),
            gateway_config: GatewayConfig::default(),
        });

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
        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:59999".into()),
            gateway_config: GatewayConfig::default(),
        });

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
        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:59999".into()),
            gateway_config: GatewayConfig::default(),
        });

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
        let scheduler_addr = "127.0.0.1:53151".parse().unwrap();
        let node_addr = "127.0.0.1:53152".parse().unwrap();

        let scheduler = Arc::new(GlobalScheduler::new(
            MockClock::default(),
            SchedulerConfig::default(),
        ));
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
        let node_service =
            NodeExecutionService::new(pool, Arc::new("http://127.0.0.1:53151".into()));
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
            })
            .await;

        let app = app(AppState {
            scheduler_endpoint: Arc::new("http://127.0.0.1:53151".into()),
            gateway_config: GatewayConfig::default(),
        });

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
}
