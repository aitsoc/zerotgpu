use anyhow::Result;
use proto_definitions::scheduler::scheduler_control_client::SchedulerControlClient;
use proto_definitions::scheduler::{
    GetClusterStatusRequest, GetTaskStatusRequest, SubmitTaskRequest,
};
/// RPC call wrappers that provide retry and timeout behavior.
use std::time::Duration;
use tonic::transport::Channel;
use tracing::{debug, error, info, warn};

pub const RPC_TIMEOUT: Duration = Duration::from_secs(10);
pub const RPC_MAX_RETRIES: u32 = 3;

/// Wrap a gRPC call with timeout and retry behavior.
pub async fn call_with_timeout_and_retry<F, T>(
    mut f: F,
    operation_name: &str,
    max_retries: u32,
) -> Result<T>
where
    F: FnMut() -> futures::future::BoxFuture<'static, Result<T>>,
    T: 'static,
{
    let mut backoff = Duration::from_millis(100);
    let max_backoff = Duration::from_secs(5);

    for attempt in 0..max_retries {
        match tokio::time::timeout(RPC_TIMEOUT, f()).await {
            Ok(Ok(result)) => {
                if attempt > 0 {
                    info!(
                        operation = operation_name,
                        attempt = attempt + 1,
                        "RPC call succeeded after retries"
                    );
                }
                return Ok(result);
            }
            Ok(Err(e)) if attempt < max_retries - 1 => {
                warn!(
                    operation = operation_name,
                    attempt = attempt + 1,
                    max_retries = max_retries,
                    error = %e,
                    backoff_ms = backoff.as_millis(),
                    "RPC call failed, retrying..."
                );
                tokio::time::sleep(backoff).await;
                backoff = (backoff.mul_f64(1.5)).min(max_backoff);
            }
            Ok(Err(e)) => {
                error!(
                    operation = operation_name,
                    attempt = attempt + 1,
                    max_retries = max_retries,
                    error = %e,
                    "RPC call failed after all retries"
                );
                return Err(anyhow::anyhow!("RPC error in {operation_name}: {e}"));
            }
            Err(_) => {
                if attempt < max_retries - 1 {
                    warn!(
                        operation = operation_name,
                        attempt = attempt + 1,
                        timeout_secs = RPC_TIMEOUT.as_secs(),
                        "RPC call timeout, retrying..."
                    );
                    tokio::time::sleep(backoff).await;
                    backoff = (backoff.mul_f64(1.5)).min(max_backoff);
                } else {
                    error!(
                        operation = operation_name,
                        attempt = attempt + 1,
                        timeout_secs = RPC_TIMEOUT.as_secs(),
                        "RPC call timeout after all retries"
                    );
                    return Err(anyhow::anyhow!(
                        "RPC timeout in {operation_name} after {max_retries} retries"
                    ));
                }
            }
        }
    }

    unreachable!()
}

/// Fetch cluster status with retry and timeout handling.
pub async fn fetch_cluster_status_with_retry(
    client: SchedulerControlClient<Channel>,
) -> Result<proto_definitions::scheduler::ClusterStatusResponse> {
    let result = call_with_timeout_and_retry(
        || {
            let client = client.clone();
            Box::pin(async move {
                match client
                    .clone()
                    .get_cluster_status(GetClusterStatusRequest {})
                    .await
                {
                    Ok(response) => Ok(response.into_inner()),
                    Err(e) => Err(anyhow::anyhow!(e)),
                }
            })
        },
        "get_cluster_status",
        RPC_MAX_RETRIES,
    )
    .await;

    debug!(operation = "get_cluster_status", success = result.is_ok());
    result
}

/// Submit a task with retry and timeout handling.
pub async fn submit_task_with_retry(
    client: SchedulerControlClient<Channel>,
    request: SubmitTaskRequest,
) -> Result<proto_definitions::scheduler::SubmitTaskResponse> {
    let result = call_with_timeout_and_retry(
        || {
            let client = client.clone();
            let req = request.clone();
            Box::pin(async move {
                match client.clone().submit_task(req).await {
                    Ok(response) => Ok(response.into_inner()),
                    Err(e) => Err(anyhow::anyhow!(e)),
                }
            })
        },
        "submit_task",
        RPC_MAX_RETRIES,
    )
    .await;

    debug!(operation = "submit_task", success = result.is_ok());
    result
}

/// Fetch task status with retry and timeout handling.
pub async fn get_task_status_with_retry(
    client: SchedulerControlClient<Channel>,
    job_id: String,
) -> Result<proto_definitions::scheduler::TaskStatusResponse> {
    let result = call_with_timeout_and_retry(
        || {
            let client = client.clone();
            let job_id = job_id.clone();
            Box::pin(async move {
                match client
                    .clone()
                    .get_task_status(GetTaskStatusRequest { job_id })
                    .await
                {
                    Ok(response) => Ok(response.into_inner()),
                    Err(e) => Err(anyhow::anyhow!(e)),
                }
            })
        },
        "get_task_status",
        RPC_MAX_RETRIES,
    )
    .await;

    debug!(operation = "get_task_status", success = result.is_ok());
    result
}

/// Fetch task events with retry and timeout handling.
pub async fn get_task_events_with_retry(
    client: SchedulerControlClient<Channel>,
    job_id: String,
) -> Result<proto_definitions::scheduler::TaskEventsResponse> {
    let result = call_with_timeout_and_retry(
        || {
            let client = client.clone();
            let job_id = job_id.clone();
            Box::pin(async move {
                match client
                    .clone()
                    .get_task_events(GetTaskStatusRequest { job_id })
                    .await
                {
                    Ok(response) => Ok(response.into_inner()),
                    Err(e) => Err(anyhow::anyhow!(e)),
                }
            })
        },
        "get_task_events",
        RPC_MAX_RETRIES,
    )
    .await;

    debug!(operation = "get_task_events", success = result.is_ok());
    result
}

/// Open a task event stream with a timeout but without retries.
pub async fn stream_task_events_with_timeout(
    mut client: SchedulerControlClient<Channel>,
    job_id: String,
) -> Result<tonic::Streaming<proto_definitions::scheduler::TaskEvent>> {
    match tokio::time::timeout(
        RPC_TIMEOUT,
        client.stream_task_events(GetTaskStatusRequest { job_id }),
    )
    .await
    {
        Ok(Ok(response)) => Ok(response.into_inner()),
        Ok(Err(e)) => {
            error!(operation = "stream_task_events", error = %e, "Stream creation failed");
            Err(anyhow::anyhow!("stream error: {e}"))
        }
        Err(_) => {
            error!(operation = "stream_task_events", "Stream creation timeout");
            Err(anyhow::anyhow!("stream timeout"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backoff_calculation() {
        let mut backoff = Duration::from_millis(100);
        let max_backoff = Duration::from_secs(5);

        let mut prev = backoff;
        for _i in 0..10 {
            backoff = (backoff.mul_f64(1.5)).min(max_backoff);
            // The backoff should grow monotonically and stay below the cap.
            assert!(backoff >= prev);
            assert!(backoff <= max_backoff);
            prev = backoff;
        }

        // The sequence should eventually reach the cap and stay there.
        assert_eq!(backoff, max_backoff);
    }

    #[tokio::test]
    async fn test_timeout_detection() {
        let start = std::time::Instant::now();
        let result: Result<()> = call_with_timeout_and_retry(
            || {
                Box::pin(async {
                    tokio::time::sleep(RPC_TIMEOUT + Duration::from_secs(1)).await;
                    Ok::<(), anyhow::Error>(())
                })
            },
            "test_timeout",
            1,
        )
        .await;

        let elapsed = start.elapsed();
        // The call should time out near RPC_TIMEOUT instead of waiting for the full sleep.
        assert!(result.is_err());
        assert!(elapsed >= RPC_TIMEOUT);
        assert!(elapsed < RPC_TIMEOUT + Duration::from_secs(2));
    }
}
