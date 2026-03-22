use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use gittins_engine::RealClock;
use global_scheduler::{http, service::SchedulerGrpcService, state, GlobalScheduler};
use proto_definitions::scheduler::scheduler_control_server::SchedulerControlServer;
use shared_utils::{
    config::{SchedulerConfig, StateBackend},
    tracing_support,
};
use tonic::transport::Server;

#[tokio::main]
async fn main() {
    tracing_support::init("global-scheduler");
    let config = SchedulerConfig::default();
    let addr: SocketAddr = config
        .grpc_bind_addr
        .parse()
        .expect("valid scheduler grpc addr");
    let metrics_addr: SocketAddr = config
        .metrics_bind_addr
        .parse()
        .expect("valid scheduler metrics addr");
    let scheduler = match config.state_backend {
        StateBackend::InMemory => Arc::new(GlobalScheduler::new(RealClock, config.clone())),
        StateBackend::Etcd => {
            let endpoints: Vec<&str> = config.etcd_endpoints.iter().map(String::as_str).collect();
            let store = state::EtcdStateStore::connect(
                &endpoints,
                config.etcd_prefix.clone(),
                config.node_lease_ttl_secs,
            )
            .await
            .expect("connect etcd state store");
            Arc::new(GlobalScheduler::with_state_store(
                RealClock,
                config.clone(),
                Arc::new(store),
            ))
        }
    };
    match config.state_backend {
        StateBackend::InMemory => {
            tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        }
        StateBackend::Etcd => {
            let endpoints: Vec<&str> = config.etcd_endpoints.iter().map(String::as_str).collect();
            let elector = state::EtcdLeaderElector::connect(
                &endpoints,
                format!("{}/leader", config.etcd_prefix),
                config.scheduler_id.clone(),
                config.election_lease_ttl_secs,
            )
            .await
            .expect("connect etcd leader elector");
            let leadership_rx = elector.spawn();
            tokio::spawn(GlobalScheduler::run_loop_with_leadership(
                scheduler.clone(),
                leadership_rx,
            ));
        }
    }
    let metrics_app: Router = http::app(http::AppState {
        scheduler: scheduler.clone(),
    });
    tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind(metrics_addr)
            .await
            .expect("bind scheduler metrics");
        axum::serve(listener, metrics_app)
            .await
            .expect("serve scheduler metrics");
    });
    Server::builder()
        .add_service(SchedulerControlServer::new(SchedulerGrpcService::new(
            scheduler,
        )))
        .serve(addr)
        .await
        .expect("serve scheduler grpc");
}
