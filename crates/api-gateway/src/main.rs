mod auth;
mod backpressure;
mod device_identity;
mod routes;
mod rpc_wrapper;
mod scheduler_client_pool;
mod space_store;

use std::sync::Arc;

use axum::Router;
use scheduler_client_pool::SchedulerClientPool;
use shared_utils::{
    config::{GatewayConfig, StateBackend, load_config_or_default},
    graceful_shutdown::GracefulShutdown,
    tracing_support,
};
use space_store::{InMemorySpaceStore, SpaceStore, TiKVSpaceStore};
use tokio::sync::RwLock;

#[tokio::main]
async fn main() {
    tracing_support::init("api-gateway");
    let gateway: GatewayConfig =
        load_config_or_default(std::env::var("ZEROTGPU_GATEWAY_CONFIG").ok().as_deref())
            .expect("load gateway config");
    gateway
        .grpc_tls
        .validate_client_config()
        .expect("validate gateway gRPC mTLS identity");
    assert!(
        gateway.device_api_max_duration_secs > 0,
        "device_api_max_duration_secs must be positive"
    );
    let shutdown = GracefulShutdown::new(30);
    let signal_task = shutdown.install_signal_task();
    let space_store: Arc<dyn SpaceStore> = match gateway.state_backend {
        StateBackend::InMemory => Arc::new(InMemorySpaceStore::default()),
        StateBackend::TiKV => Arc::new(
            TiKVSpaceStore::connect(
                gateway.tikv_pd_endpoints.clone(),
                gateway.space_store_prefix.clone(),
            )
            .await
            .expect("connect gateway space store"),
        ),
    };
    let spaces = space_store
        .load_spaces()
        .await
        .expect("load spaces from store")
        .into_iter()
        .map(|(space_id, record)| (space_id, record.into()))
        .collect();
    let app: Router = routes::app(routes::AppState {
        scheduler_client_pool: Arc::new(SchedulerClientPool::with_tls_config(
            gateway.scheduler_endpoint.clone(),
            gateway.grpc_tls.clone(),
        )),
        gateway_config: gateway.clone(),
        spaces: Arc::new(RwLock::new(spaces)),
        space_store,
    });
    let listener = tokio::net::TcpListener::bind(&gateway.bind_addr)
        .await
        .expect("bind gateway");
    let server_shutdown = shutdown.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            server_shutdown.wait_for_shutdown().await;
        })
        .await
        .expect("serve gateway");
    signal_task.abort();
}
