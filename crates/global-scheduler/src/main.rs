use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use gittins_engine::RealClock;
use global_scheduler::tikv_raft::RaftServiceHandler;
use global_scheduler::{GlobalScheduler, http, service::SchedulerGrpcService};
use proto_definitions::scheduler::raft_service_server::RaftServiceServer;
use proto_definitions::scheduler::scheduler_control_server::SchedulerControlServer;
use shared_utils::{
    config::{SchedulerConfig, StateBackend, load_config_or_default},
    graceful_shutdown::GracefulShutdown,
    tracing_support,
};
use tonic::transport::Server;

#[tokio::main]
async fn main() {
    tracing_support::init("global-scheduler");
    let config: SchedulerConfig =
        load_config_or_default(std::env::var("ZEROTGPU_SCHEDULER_CONFIG").ok().as_deref())
            .expect("load scheduler config");
    config
        .grpc_tls
        .validate_client_config()
        .expect("validate scheduler gRPC mTLS client identity");
    let shutdown = GracefulShutdown::new(30);
    let signal_task = shutdown.install_signal_task();
    let addr: SocketAddr = config.grpc_bind_addr.parse().expect("valid bind addr");
    let metrics_addr: SocketAddr = config.metrics_bind_addr.parse().expect("valid bind addr");

    let mut scheduler_obj = GlobalScheduler::new(RealClock, config.clone())
        .await
        .expect("initialize global scheduler");

    if let StateBackend::TiKV = config.state_backend {
        let discovery = Arc::new(
            global_scheduler::discovery::ChitchatDiscovery::new(
                config.scheduler_id.clone(),
                &config.chitchat_listen_addr,
                config.chitchat_seeds.clone(),
            )
            .await
            .expect("initialize chitchat discovery"),
        );
        scheduler_obj.set_discovery(discovery);

        let elector = Arc::new(
            global_scheduler::coordination::DEngineElector::connect(&config.d_engine_config_raw)
                .await
                .expect("initialize d-engine elector"),
        );
        scheduler_obj.set_elector(elector.clone());

        let tikv_client = tikv_client::TransactionClient::new(config.tikv_pd_endpoints.clone())
            .await
            .expect("tikv client for openraft");

        let mut node_endpoints = std::collections::HashMap::new();
        for peer in &config.raft_peers {
            if let Some((id_str, endpoint)) = peer.split_once('=') {
                if let Ok(id) = id_str.parse::<u64>() {
                    node_endpoints.insert(id, endpoint.to_string());
                }
            }
        }

        let raft_manager = global_scheduler::coordination::RaftManager::new(
            config.raft_node_id,
            node_endpoints,
            tikv_client,
            config.grpc_tls.clone(),
        )
        .await
        .expect("initialize openraft manager");

        let raft = raft_manager.raft.clone();

        let scheduler = Arc::new(scheduler_obj);
        let leadership_rx = elector.leadership_receiver();
        tokio::spawn(GlobalScheduler::run_loop_with_leadership(
            scheduler.clone(),
            leadership_rx,
        ));

        let metrics_app: Router = http::app(http::AppState {
            scheduler: scheduler.clone(),
        });
        start_metrics_server(metrics_addr, metrics_app, shutdown.clone()).await;

        start_grpc_server(
            addr,
            scheduler,
            Some(raft),
            config.grpc_tls.clone(),
            shutdown.clone(),
        )
        .await;
    } else {
        let scheduler = Arc::new(scheduler_obj);
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));

        let metrics_app: Router = http::app(http::AppState {
            scheduler: scheduler.clone(),
        });
        start_metrics_server(metrics_addr, metrics_app, shutdown.clone()).await;

        start_grpc_server(
            addr,
            scheduler,
            None,
            config.grpc_tls.clone(),
            shutdown.clone(),
        )
        .await;
    }
    signal_task.abort();
}

async fn start_metrics_server(addr: SocketAddr, app: Router, shutdown: GracefulShutdown) {
    tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .expect("bind scheduler metrics");
        let server_shutdown = shutdown.clone();
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                server_shutdown.wait_for_shutdown().await;
            })
            .await
            .expect("serve scheduler metrics");
    });
}

async fn start_grpc_server<C: gittins_engine::Clock + 'static>(
    addr: SocketAddr,
    scheduler: Arc<GlobalScheduler<C>>,
    raft: Option<
        openraft::Raft<
            global_scheduler::coordination::TypeConfig,
            global_scheduler::tikv_raft::TiKVRaftStore,
        >,
    >,
    grpc_tls: shared_utils::config::GrpcTlsConfig,
    shutdown: GracefulShutdown,
) {
    let mut builder = Server::builder();
    if let Some(tls) = grpc_tls
        .server_tls_config_for_bind_addr(&addr)
        .expect("validate scheduler gRPC transport")
    {
        builder = builder
            .tls_config(tls)
            .expect("configure scheduler gRPC mTLS");
    }
    let scheduler_auth = grpc_tls.clone();
    let scheduler_service = tonic::service::interceptor::InterceptedService::new(
        SchedulerControlServer::new(SchedulerGrpcService::new(scheduler)),
        move |request| scheduler_auth.authenticate_peer(request),
    );
    let shutdown_signal = async move {
        shutdown.wait_for_shutdown().await;
    };
    if let Some(raft) = raft {
        let raft_auth = grpc_tls.clone();
        builder
            .add_service(scheduler_service)
            .add_service(tonic::service::interceptor::InterceptedService::new(
                RaftServiceServer::new(RaftServiceHandler { raft }),
                move |request| raft_auth.authenticate_peer(request),
            ))
            .serve_with_shutdown(addr, shutdown_signal)
            .await
            .expect("serve scheduler grpc");
    } else {
        builder
            .add_service(scheduler_service)
            .serve_with_shutdown(addr, shutdown_signal)
            .await
            .expect("serve scheduler grpc");
    }
}
