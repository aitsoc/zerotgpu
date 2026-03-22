use proto_definitions::scheduler::scheduler_control_client::SchedulerControlClient;
use proto_definitions::scheduler::NodeHeartbeat;

pub async fn report_heartbeat(
    endpoint: &str,
    heartbeat: NodeHeartbeat,
) -> Result<(), tonic::Status> {
    let mut client = SchedulerControlClient::connect(endpoint.to_string())
        .await
        .map_err(|e| tonic::Status::unavailable(e.to_string()))?;
    client.report_heartbeat(heartbeat).await?;
    Ok(())
}
