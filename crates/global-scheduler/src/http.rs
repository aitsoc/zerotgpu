use std::sync::Arc;

use axum::{
    Router, extract::State, http::header::CONTENT_TYPE, response::IntoResponse, routing::get,
};
use gittins_engine::{Clock, RealClock};

use crate::GlobalScheduler;

pub struct AppState<C: Clock = RealClock> {
    pub scheduler: Arc<GlobalScheduler<C>>,
}

impl<C: Clock> Clone for AppState<C> {
    fn clone(&self) -> Self {
        Self {
            scheduler: self.scheduler.clone(),
        }
    }
}

pub fn app<C: Clock + Send + Sync + 'static>(state: AppState<C>) -> Router {
    Router::new()
        .route("/metrics", get(metrics))
        .with_state(state)
}

async fn metrics<C: Clock + Send + Sync + 'static>(
    State(state): State<AppState<C>>,
) -> impl IntoResponse {
    let stats = state.scheduler.queue_stats().await;
    let capacity = state.scheduler.capacity_summary().await;
    let dispatches = state.scheduler.dispatch_mode_summary().await;
    let (level, reason) = state.scheduler.admission_state().await;
    let (free_admission, pro_admission, enterprise_admission) =
        state.scheduler.tier_admission_labels().await;
    let load = state.scheduler.cluster_load().await;

    // Base metrics (hand-formatted for stable output in tests)
    let mut body = format!(
        concat!(
            "# TYPE zerotgpu_scheduler_backpressure_level gauge\n",
            "zerotgpu_scheduler_backpressure_level{{level=\"{}\"}} 1\n",
            "# TYPE zerotgpu_scheduler_admission_tier gauge\n",
            "zerotgpu_scheduler_admission_tier{{tier=\"free\",decision=\"{}\"}} {}\n",
            "zerotgpu_scheduler_admission_tier{{tier=\"pro\",decision=\"{}\"}} {}\n",
            "zerotgpu_scheduler_admission_tier{{tier=\"enterprise\",decision=\"{}\"}} {}\n",
            "# TYPE zerotgpu_scheduler_dispatch_mode_total gauge\n",
            "zerotgpu_scheduler_dispatch_mode_total{{mode=\"normal\"}} {}\n",
            "zerotgpu_scheduler_dispatch_mode_total{{mode=\"degraded_fallback\"}} {}\n",
            "zerotgpu_scheduler_dispatch_mode_total{{mode=\"fallback\"}} {}\n",
            "# TYPE zerotgpu_scheduler_cluster_load gauge\n",
            "zerotgpu_scheduler_cluster_load {}\n",
            "# TYPE zerotgpu_scheduler_queue_depth gauge\n",
            "zerotgpu_scheduler_queue_depth {}\n",
            "# TYPE zerotgpu_scheduler_free_large_capacity gauge\n",
            "zerotgpu_scheduler_free_large_capacity {}\n",
            "# TYPE zerotgpu_scheduler_free_xlarge_capacity gauge\n",
            "zerotgpu_scheduler_free_xlarge_capacity {}\n",
            "# TYPE zerotgpu_scheduler_active_nodes gauge\n",
            "zerotgpu_scheduler_active_nodes {}\n",
            "# TYPE zerotgpu_scheduler_admission_reason_info gauge\n",
            "zerotgpu_scheduler_admission_reason_info{{reason=\"{}\"}} 1\n",
            "# TYPE zerotgpu_scheduler_queue_tier_depth gauge\n",
            "zerotgpu_scheduler_queue_tier_depth{{tier=\"free\"}} {}\n",
            "zerotgpu_scheduler_queue_tier_depth{{tier=\"pro\"}} {}\n",
            "zerotgpu_scheduler_queue_tier_depth{{tier=\"enterprise\"}} {}\n"
        ),
        shared_utils::admission::backpressure_level_label(level),
        free_admission,
        u8::from(free_admission == "allow"),
        pro_admission,
        u8::from(pro_admission == "allow"),
        enterprise_admission,
        u8::from(enterprise_admission == "allow"),
        dispatches.normal_dispatches,
        dispatches.degraded_dispatches,
        dispatches.fallback_dispatches,
        load,
        stats.total,
        capacity.free_large_capacity,
        capacity.free_xlarge_capacity,
        capacity.active_nodes,
        reason,
        stats.free,
        stats.pro,
        stats.enterprise,
    );

    // Append Prometheus registry output (Gittins engine metrics)
    body.push_str(&state.scheduler.metrics_render());

    ([(CONTENT_TYPE, "text/plain; version=0.0.4")], body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use gittins_engine::MockClock;
    use shared_utils::config::SchedulerConfig;
    use tower::ServiceExt;

    #[tokio::test]
    async fn metrics_endpoint_exposes_scheduler_metrics() {
        let scheduler = Arc::new(
            GlobalScheduler::new(
                MockClock::default(),
                SchedulerConfig {
                    state_backend: shared_utils::config::StateBackend::InMemory,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        let app = app(AppState { scheduler });
        let response = app
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let metrics = String::from_utf8(body.to_vec()).unwrap();
        assert!(metrics.contains("zerotgpu_scheduler_backpressure_level"));
        assert!(metrics.contains("zerotgpu_scheduler_admission_tier"));
        assert!(metrics.contains("zerotgpu_scheduler_dispatch_mode_total"));
    }
}
