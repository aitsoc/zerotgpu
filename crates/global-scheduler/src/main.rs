use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use gittins_engine::RealClock;
use global_scheduler::{http, service::SchedulerGrpcService, GlobalScheduler};
use proto_definitions::scheduler::scheduler_control_server::SchedulerControlServer;
use global_scheduler::tikv_raft::RaftServiceHandler;
use proto_definitions::scheduler::raft_service_server::RaftServiceServer;
use shared_utils::{
    config::{SchedulerConfig, StateBackend},
    tracing_support,
};
use tonic::transport::Server;

#[tokio::main]
async fn main() {
    tracing_support::init("global-scheduler");
    let config = SchedulerConfig::default();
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
        start_metrics_server(metrics_addr, metrics_app).await;
        
        start_grpc_server(addr, scheduler, Some(raft)).await;
    } else {
        let scheduler = Arc::new(scheduler_obj);
        tokio::spawn(GlobalScheduler::run_loop(scheduler.clone()));
        
        let metrics_app: Router = http::app(http::AppState {
            scheduler: scheduler.clone(),
        });
        start_metrics_server(metrics_addr, metrics_app).await;
        
        start_grpc_server(addr, scheduler, None).await;
    }
}

async fn start_metrics_server(addr: SocketAddr, app: Router) {
    tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .expect("bind scheduler metrics");
        axum::serve(listener, app)
            .await
            .expect("serve scheduler metrics");
    });
}

async fn start_grpc_server<C: gittins_engine::Clock + 'static>(
    addr: SocketAddr, 
    scheduler: Arc<GlobalScheduler<C>>,
    raft: Option<openraft::Raft<global_scheduler::coordination::TypeConfig>>
) {
    let mut builder = Server::builder()
        .add_service(SchedulerControlServer::new(SchedulerGrpcService::new(
            scheduler,
        )));

    if let Some(r) = raft {
        builder = builder.add_service(RaftServiceServer::new(RaftServiceHandler { raft: r }));
    }

    builder.serve(addr)
        .await
        .expect("serve scheduler grpc");
}
