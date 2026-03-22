mod auth;
mod backpressure;
mod routes;

use std::sync::Arc;

use axum::Router;
use shared_utils::{config::GatewayConfig, tracing_support};

#[tokio::main]
async fn main() {
    tracing_support::init("api-gateway");
    let gateway = GatewayConfig::default();
    let app: Router = routes::app(routes::AppState {
        scheduler_endpoint: Arc::new(gateway.scheduler_endpoint.clone()),
        gateway_config: gateway.clone(),
    });
    let listener = tokio::net::TcpListener::bind(&gateway.bind_addr)
        .await
        .expect("bind gateway");
    axum::serve(listener, app).await.expect("serve gateway");
}
