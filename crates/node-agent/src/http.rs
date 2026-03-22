use std::sync::Arc;

use axum::{
    extract::State, http::header::CONTENT_TYPE, response::IntoResponse, routing::get, Router,
};
use tokio::sync::Mutex;

use crate::heartbeat::build_heartbeat;
use crate::worker_pool::WorkerPool;
use crate::worker_supervisor::WorkerSupervisor;
use shared_utils::config::NodeAgentConfig;

pub struct AppState {
    pub pool: Arc<Mutex<WorkerPool>>,
    pub supervisor: WorkerSupervisor,
    pub config: NodeAgentConfig,
    pub execution_endpoint: String,
}

impl Clone for AppState {
    fn clone(&self) -> Self {
        Self {
            pool: self.pool.clone(),
            supervisor: self.supervisor.clone(),
            config: self.config.clone(),
            execution_endpoint: self.execution_endpoint.clone(),
        }
    }
}

pub fn app(state: AppState) -> Router {
    Router::new()
        .route("/metrics", get(metrics))
        .with_state(state)
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    let healthy_workers = state.supervisor.healthy_workers().await;
    let worker_restarts = state.supervisor.restart_count().await;
    let worker_summaries = state.supervisor.summaries().await;
    let heartbeat = {
        let pool = state.pool.lock().await;
        build_heartbeat(
            &state.config,
            &state.execution_endpoint,
            &pool,
            Some(healthy_workers),
        )
    };
    let mut body = format!(
        concat!(
            "# TYPE zerotgpu_node_agent_worker_pool_health gauge\n",
            "zerotgpu_node_agent_worker_pool_health {}\n",
            "# TYPE zerotgpu_node_agent_running_jobs gauge\n",
            "zerotgpu_node_agent_running_jobs {}\n",
            "# TYPE zerotgpu_node_agent_large_free gauge\n",
            "zerotgpu_node_agent_large_free {}\n",
            "# TYPE zerotgpu_node_agent_xlarge_free gauge\n",
            "zerotgpu_node_agent_xlarge_free {}\n",
            "# TYPE zerotgpu_node_agent_utilization gauge\n",
            "zerotgpu_node_agent_utilization {}\n",
            "# TYPE zerotgpu_node_agent_worker_process_healthy gauge\n",
            "zerotgpu_node_agent_worker_process_healthy {}\n",
            "# TYPE zerotgpu_node_agent_worker_process_restarts gauge\n",
            "zerotgpu_node_agent_worker_process_restarts {}\n",
            "# TYPE zerotgpu_node_agent_heartbeat_info gauge\n",
            "zerotgpu_node_agent_heartbeat_info{{node_id=\"{}\",execution_endpoint=\"{}\"}} 1\n"
        ),
        heartbeat.worker_pool_health,
        heartbeat.running_jobs,
        heartbeat.large_free,
        heartbeat.xlarge_free,
        heartbeat.utilization,
        healthy_workers,
        worker_restarts,
        heartbeat.node_id,
        heartbeat.execution_endpoint,
    );
    for summary in worker_summaries {
        body.push_str(&format!(
            "zerotgpu_node_agent_worker_process_info{{worker_id=\"{}\",healthy=\"{}\",pid=\"{}\"}} 1\n",
            summary.worker_id,
            summary.healthy,
            summary.pid.unwrap_or_default()
        ));
    }
    ([(CONTENT_TYPE, "text/plain; version=0.0.4")], body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    #[tokio::test]
    async fn metrics_endpoint_exposes_node_metrics() {
        let app = app(AppState {
            pool: Arc::new(Mutex::new(WorkerPool::with_default_layout())),
            supervisor: WorkerSupervisor::default(),
            config: NodeAgentConfig::default(),
            execution_endpoint: "http://127.0.0.1:50052".into(),
        });
        let response = app
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let metrics = String::from_utf8(body.to_vec()).unwrap();
        assert!(metrics.contains("zerotgpu_node_agent_worker_pool_health"));
        assert!(metrics.contains("zerotgpu_node_agent_running_jobs"));
        assert!(metrics.contains("zerotgpu_node_agent_heartbeat_info"));
        assert!(metrics.contains("zerotgpu_node_agent_worker_process_healthy"));
    }
}
