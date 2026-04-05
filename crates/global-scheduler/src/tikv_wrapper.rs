/// Timeout and retry wrapper for TiKV operations.
use std::time::Duration;
use tracing::{error, info, warn};

pub const TIKV_OPERATION_TIMEOUT: Duration = Duration::from_secs(5);
pub const TIKV_MAX_RETRIES: u32 = 3;
pub const TIKV_HEALTH_CHECK_INTERVAL: Duration = Duration::from_secs(30);

/// Wrap TiKV RPC calls with timeout and retry behavior.
pub async fn call_tikv_with_timeout_and_retry<F, T>(
    mut f: F,
    operation_name: &str,
    max_retries: u32,
) -> anyhow::Result<T>
where
    F: FnMut() -> futures::future::BoxFuture<'static, anyhow::Result<T>>,
    T: 'static,
{
    let mut backoff = Duration::from_millis(50);
    let max_backoff = Duration::from_secs(5);

    for attempt in 0..max_retries {
        match tokio::time::timeout(TIKV_OPERATION_TIMEOUT, f()).await {
            Ok(Ok(result)) => {
                if attempt > 0 {
                    info!(
                        operation = operation_name,
                        attempts = attempt + 1,
                        "TiKV operation succeeded after retries"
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
                    "TiKV operation failed, retrying..."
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
                    "TiKV operation failed after all retries"
                );
                return Err(anyhow::anyhow!(
                    "TiKV operation '{}' failed after {} retries: {}",
                    operation_name,
                    max_retries,
                    e
                ));
            }
            Err(_) => {
                if attempt < max_retries - 1 {
                    warn!(
                        operation = operation_name,
                        attempt = attempt + 1,
                        timeout_secs = TIKV_OPERATION_TIMEOUT.as_secs(),
                        "TiKV operation timeout, retrying..."
                    );
                    tokio::time::sleep(backoff).await;
                    backoff = (backoff.mul_f64(1.5)).min(max_backoff);
                } else {
                    error!(
                        operation = operation_name,
                        attempt = attempt + 1,
                        timeout_secs = TIKV_OPERATION_TIMEOUT.as_secs(),
                        "TiKV operation timeout after all retries"
                    );
                    return Err(anyhow::anyhow!(
                        "TiKV operation '{}' timeout after {} retries",
                        operation_name,
                        max_retries
                    ));
                }
            }
        }
    }

    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tikv_backoff_calculation() {
        let mut backoff = Duration::from_millis(50);
        let max_backoff = Duration::from_secs(5);

        let mut prev = backoff;
        for _i in 0..10 {
            backoff = (backoff.mul_f64(1.5)).min(max_backoff);
            assert!(backoff >= prev);
            assert!(backoff <= max_backoff);
            prev = backoff;
        }

        assert!(backoff < max_backoff);
    }

    #[tokio::test]
    async fn test_tikv_timeout_detection() {
        let start = std::time::Instant::now();
        let result: anyhow::Result<()> = call_tikv_with_timeout_and_retry(
            || {
                Box::pin(async {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Ok(())
                })
            },
            "test_timeout",
            1,
        )
        .await;

        let elapsed = start.elapsed();
        assert!(result.is_err());
        // Should timeout after ~5 seconds
        assert!(elapsed >= Duration::from_secs(5));
        assert!(elapsed < Duration::from_secs(7));
    }
}
