use proto_definitions::scheduler::NodeHeartbeat;
use proto_definitions::scheduler::scheduler_control_client::SchedulerControlClient;
use shared_utils::config::GrpcTlsConfig;

pub async fn report_heartbeat(
    grpc_tls: &GrpcTlsConfig,
    endpoint: &str,
    heartbeat: NodeHeartbeat,
) -> Result<(), tonic::Status> {
    let channel = grpc_tls
        .connect_with_server_name(endpoint, grpc_tls.scheduler_server_name.as_deref())
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    let mut client = SchedulerControlClient::new(channel);
    client.report_heartbeat(heartbeat).await?;
    Ok(())
}
