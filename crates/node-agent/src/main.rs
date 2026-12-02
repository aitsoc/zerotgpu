use axum::Router;

use node_agent::http;
use node_agent::service::NodeExecutionService;
use node_agent::uds;
use node_agent::worker_pool::WorkerPool;
use node_agent::worker_supervisor::WorkerSupervisor;
use proto_definitions::scheduler::node_execution_server::NodeExecutionServer;
use shared_utils::{
    config::{NodeAgentConfig, load_config_or_default},
    graceful_shutdown::GracefulShutdown,
    metrics::Metrics,
    tracing_support,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tonic::transport::Server;
use tracing::info;

#[tokio::main]
async fn main() {
    tracing_support::init("node-agent");
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--worker-process") {
        run_worker_process_from_args(&args).await;
        return;
    }
    let config: NodeAgentConfig =
        load_config_or_default(std::env::var("ZEROTGPU_NODE_AGENT_CONFIG").ok().as_deref())
            .expect("load node-agent config");
    config
        .grpc_tls
        .validate_client_config()
        .expect("validate node-agent gRPC mTLS client identity");
    let shutdown = GracefulShutdown::new(30);
    let signal_task = shutdown.install_signal_task();
    let metrics = Metrics::new("zerogpu_node_agent");
    let mig_devices =
        node_agent::mig::enumerate_mig_devices().expect("discover NVIDIA GPU inventory");
    let pool = Arc::new(Mutex::new(
        WorkerPool::from_mig_devices(&config.uds_root, mig_devices)
            .expect("node requires at least one supported GPU resource"),
    ));
    let workers = pool.lock().await.workers();
    let supervisor = WorkerSupervisor::new(&workers);
    let available = pool.lock().await.available();
    metrics.worker_pool_health.set(available as i64);
    let scheduler_endpoint = Arc::new(config.scheduler_endpoint.clone());
    let execution_endpoint = config.execution_endpoint.clone();
    let metrics_addr: SocketAddr = config
        .metrics_bind_addr
        .parse()
        .expect("valid node agent metrics addr");
    let gossip_addr: SocketAddr = config
        .chitchat_listen_addr
        .parse()
        .expect("valid join addr");
    let chitchat_id = chitchat::ChitchatId {
        node_id: Arc::from(config.node_id.clone()),
        generation_id: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        gossip_advertise_addr: gossip_addr,
    };
    let chitchat_config = chitchat::ChitchatConfig {
        chitchat_id,
        listen_addr: gossip_addr,
        seed_nodes: config.chitchat_seeds.clone(),
        extra_cluster_ids: Default::default(),
        failure_detector_config: chitchat::FailureDetectorConfig::default(),
        cluster_id: "default-cluster".into(),
        gossip_interval: std::time::Duration::from_millis(500),
        marked_for_deletion_grace_period: std::time::Duration::from_millis(10000),
        catchup_callback: None,
        extra_liveness_predicate: None,
        protocol_version: chitchat::ProtocolVersion::V0,
    };
    let transport = chitchat::transport::UdpTransport;
    let chitchat_handle = chitchat::spawn_chitchat(chitchat_config, vec![], &transport)
        .await
        .expect("spawn chitchat");

    let heartbeat_handle = tokio::spawn(heartbeat_loop(
        pool.clone(),
        supervisor.clone(),
        metrics.clone(),
        config.clone(),
        chitchat_handle,
        execution_endpoint.clone(),
    ));

    let image_manager = Arc::new(node_agent::image_manager::ImageManager::default());
    let device_access = Arc::new(
        node_agent::device_access::DeviceAccessController::new()
            .expect("initialize rootful cgroup v2 GPU device enforcement"),
    );

    // Reaper for stale containers (every 5 minutes)
    let reaper = Arc::new(node_agent::reaper::Reaper::new(Duration::from_secs(300)));
    let reaper_clone = reaper.clone();
    let reaper_handle = tokio::spawn(async move {
        reaper_clone.run_forever().await;
    });

    let service = NodeExecutionService::new(
        pool.clone(),
        image_manager,
        scheduler_endpoint,
        config.runtime.clone(),
    )
    .with_node_id(config.node_id.clone())
    .with_device_access(device_access)
    .with_grpc_tls(config.grpc_tls.clone());
    let addr: SocketAddr = config
        .execution_bind_addr
        .parse()
        .expect("valid node agent execution addr");
    let metrics_app: Router = http::app(http::AppState {
        pool: pool.clone(),
        supervisor: supervisor.clone(),
        config: config.clone(),
        execution_endpoint: execution_endpoint.clone(),
    });
    let metrics_shutdown = shutdown.clone();
    let metrics_handle = tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind(metrics_addr)
            .await
            .expect("bind node-agent metrics");
        axum::serve(listener, metrics_app)
            .with_graceful_shutdown(async move {
                metrics_shutdown.wait_for_shutdown().await;
            })
            .await
            .expect("serve node-agent metrics");
    });
    let node_auth = config.grpc_tls.clone();
    let service = tonic::service::interceptor::InterceptedService::new(
        NodeExecutionServer::new(service),
        move |request| node_auth.authenticate_peer(request),
    );
    let shutdown_watch = shutdown.clone();
    let pool_shutdown = pool.clone();
    let shutdown_coordinator = tokio::spawn(async move {
        shutdown_watch.wait_for_shutdown().await;
        info!("shutdown requested, draining node-agent resources");
        pool_shutdown.lock().await.drain_all();
        shutdown_watch
            .delay_before_exit(Duration::from_secs(2))
            .await;
        shutdown_watch
            .cancel_services(vec![heartbeat_handle, reaper_handle, metrics_handle])
            .await;
        info!("node-agent graceful shutdown complete");
    });

    println!(
        "node-agent={} uds_root={} workers={}",
        config.node_id, config.uds_root, available
    );
    let grpc_shutdown = shutdown.clone();
    let mut grpc_server = Server::builder();
    if let Some(tls) = config
        .grpc_tls
        .server_tls_config_for_bind_addr(&addr)
        .expect("validate node-agent gRPC transport")
    {
        grpc_server = grpc_server
            .tls_config(tls)
            .expect("configure node-agent gRPC mTLS");
    }
    grpc_server
        .add_service(service)
        .serve_with_shutdown(addr, async move {
            grpc_shutdown.wait_for_shutdown().await;
        })
        .await
        .expect("serve node execution grpc");
    let _ = shutdown_coordinator.await;
    signal_task.abort();
}

async fn run_worker_process_from_args(args: &[String]) {
    fn arg_value(args: &[String], flag: &str) -> String {
        args.windows(2)
            .find(|window| window[0] == flag)
            .map(|window| window[1].clone())
            .unwrap_or_default()
    }

    let worker_id = arg_value(args, "--worker-id")
        .parse::<usize>()
        .expect("valid worker id");
    let slice_id = arg_value(args, "--slice-id");
    let socket_path = arg_value(args, "--socket-path");
    let cuda_visible_devices = arg_value(args, "--cuda-visible-devices");
    let uds_root = arg_value(args, "--uds-root");
    uds::run_worker_process(
        worker_id,
        slice_id,
        socket_path,
        cuda_visible_devices,
        uds_root,
    )
    .await
    .expect("run worker process");
}

async fn heartbeat_loop(
    pool: Arc<Mutex<WorkerPool>>,
    _supervisor: WorkerSupervisor,
    metrics: Metrics,
    config: NodeAgentConfig,
    chitchat_handle: chitchat::ChitchatHandle,
    execution_endpoint: String,
) {
    let mut ticker = tokio::time::interval(Duration::from_millis(config.heartbeat_interval_ms));
    loop {
        ticker.tick().await;
        let heartbeat = {
            let pool = pool.lock().await;
            node_agent::heartbeat::build_heartbeat(&config, &execution_endpoint, &pool, None)
        };
        metrics
            .worker_pool_health
            .set(heartbeat.worker_pool_health as i64);

        let chitchat_arc = chitchat_handle.chitchat();
        let mut chitchat = chitchat_arc.lock().await;
        let heartbeat_json = serde_json::to_string(&heartbeat).unwrap_or_default();
        chitchat
            .self_node_state()
            .set("node_heartbeat", &heartbeat_json);
    }
}
