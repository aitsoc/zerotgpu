use axum::Router;
use node_agent::client;
use node_agent::heartbeat::build_heartbeat;
use node_agent::http;
use node_agent::service::NodeExecutionService;
use node_agent::uds;
use node_agent::worker_pool::WorkerPool;
use node_agent::worker_supervisor::WorkerSupervisor;
use proto_definitions::scheduler::node_execution_server::NodeExecutionServer;
use shared_utils::{config::NodeAgentConfig, metrics::Metrics, tracing_support};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tonic::transport::Server;

#[tokio::main]
async fn main() {
    tracing_support::init("node-agent");
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--worker-process") {
        run_worker_process_from_args(&args).await;
        return;
    }
    let config = NodeAgentConfig::default();
    let metrics = Metrics::new("zerogpu_node_agent");
    let pool = Arc::new(Mutex::new(WorkerPool::with_uds_root(&config.uds_root)));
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
    supervisor
        .clone()
        .spawn(workers, config.uds_root.clone())
        .expect("spawn worker subprocesses");
    tokio::spawn(heartbeat_loop(
        pool.clone(),
        supervisor.clone(),
        metrics.clone(),
        config.clone(),
        scheduler_endpoint.clone(),
        execution_endpoint.clone(),
    ));
    let service = NodeExecutionService::new(pool.clone(), scheduler_endpoint);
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
    tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind(metrics_addr)
            .await
            .expect("bind node-agent metrics");
        axum::serve(listener, metrics_app)
            .await
            .expect("serve node-agent metrics");
    });
    println!(
        "node-agent={} uds_root={} workers={}",
        config.node_id, config.uds_root, available
    );
    Server::builder()
        .add_service(NodeExecutionServer::new(service))
        .serve(addr)
        .await
        .expect("serve node execution grpc");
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
    supervisor: WorkerSupervisor,
    metrics: Metrics,
    config: NodeAgentConfig,
    scheduler_endpoint: Arc<String>,
    execution_endpoint: String,
) {
    let mut ticker = tokio::time::interval(Duration::from_millis(config.heartbeat_interval_ms));
    loop {
        ticker.tick().await;
        let healthy_workers = supervisor.healthy_workers().await;
        let heartbeat = {
            let pool = pool.lock().await;
            build_heartbeat(&config, &execution_endpoint, &pool, Some(healthy_workers))
        };
        metrics
            .worker_pool_health
            .set(heartbeat.worker_pool_health as i64);
        let _ = client::report_heartbeat(scheduler_endpoint.as_str(), heartbeat).await;
    }
}
