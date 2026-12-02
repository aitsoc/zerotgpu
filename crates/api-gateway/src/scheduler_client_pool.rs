use anyhow::{Result, anyhow};
use proto_definitions::scheduler::GetClusterStatusRequest;
use proto_definitions::scheduler::scheduler_control_client::SchedulerControlClient;
use shared_utils::config::GrpcTlsConfig;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use tonic::transport::Channel;
use tracing::{debug, error, info, warn};

/// Reusable client pool backed by a single live gRPC connection.
pub struct SchedulerClientPool {
    client: Arc<Mutex<Option<SchedulerControlClient<Channel>>>>,
    endpoint: String,
    grpc_tls: GrpcTlsConfig,
    health_check_interval: Duration,
    last_health_check: Arc<Mutex<Instant>>,
    max_connection_age: Duration,
    created_at: Arc<Mutex<Instant>>,
}

impl SchedulerClientPool {
    pub fn new(endpoint: String) -> Self {
        Self::with_tls_config(endpoint, GrpcTlsConfig::default())
    }

    pub fn with_tls_config(endpoint: String, grpc_tls: GrpcTlsConfig) -> Self {
        Self {
            client: Arc::new(Mutex::new(None)),
            endpoint,
            grpc_tls,
            health_check_interval: Duration::from_secs(30),
            last_health_check: Arc::new(Mutex::new(Instant::now())),
            max_connection_age: Duration::from_secs(300), // Force a reconnect after five minutes.
            created_at: Arc::new(Mutex::new(Instant::now())),
        }
    }

    /// Return a healthy gRPC client and reconnect when needed.
    pub async fn get_client(&self) -> Result<SchedulerControlClient<Channel>> {
        // 1. Check whether the existing connection should be rotated.
        if self.should_rotate_connection().await {
            debug!("Connection age limit reached, forcing reconnection");
            let mut client = self.client.lock().await;
            *client = None;
        }

        // 2. Reuse the existing connection when possible.
        {
            let mut client = self.client.lock().await;
            if let Some(c) = &*client {
                // A cached connection exists, so run a periodic health probe when required.
                if self.should_health_check().await {
                    debug!("Performing health check on existing connection");
                    match self.health_check_internal(c).await {
                        Ok(_) => {
                            // The health probe succeeded, so refresh the last-check timestamp.
                            *self.last_health_check.lock().await = Instant::now();
                            if let Some(c) = &*client {
                                return Ok(c.clone());
                            }
                        }
                        Err(e) => {
                            warn!("Health check failed: {}, will reconnect", e);
                            *client = None; // Mark the connection unhealthy and force a reconnect.
                        }
                    }
                } else {
                    // No health probe is needed, so return the cached connection.
                    if let Some(c) = &*client {
                        return Ok(c.clone());
                    }
                }
            }
        }

        // 3. Establish a new connection.
        info!("Establishing new gRPC connection to {}", self.endpoint);
        match tokio::time::timeout(
            Duration::from_secs(5),
            self.grpc_tls.connect_with_server_name(
                &self.endpoint,
                self.grpc_tls.scheduler_server_name.as_deref(),
            ),
        )
        .await
        {
            Ok(Ok(channel)) => {
                let new_client = SchedulerControlClient::new(channel);
                let mut client = self.client.lock().await;
                *client = Some(new_client.clone());
                *self.last_health_check.lock().await = Instant::now();
                *self.created_at.lock().await = Instant::now();
                info!("Successfully created gRPC connection to {}", self.endpoint);
                Ok(new_client)
            }
            Ok(Err(e)) => {
                error!("Failed to establish gRPC connection: {}", e);
                Err(e.into())
            }
            Err(_) => {
                error!("gRPC connection timeout (5s)");
                Err(anyhow!("connection timeout"))
            }
        }
    }

    async fn should_health_check(&self) -> bool {
        let last = *self.last_health_check.lock().await;
        last.elapsed() > self.health_check_interval
    }

    async fn should_rotate_connection(&self) -> bool {
        let created = *self.created_at.lock().await;
        created.elapsed() > self.max_connection_age
    }

    async fn health_check_internal(&self, client: &SchedulerControlClient<Channel>) -> Result<()> {
        tokio::time::timeout(
            Duration::from_secs(2),
            client
                .clone()
                .get_cluster_status(GetClusterStatusRequest {}),
        )
        .await
        .map_err(|_| anyhow!("health check timeout"))?
        .map(|_| ())
        .map_err(|e| anyhow!("health check RPC failed: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_pool_creation() {
        let pool = SchedulerClientPool::new("http://127.0.0.1:50051".to_string());
        assert_eq!(pool.endpoint, "http://127.0.0.1:50051");
    }

    #[test]
    fn test_retry_backoff_calculation() {
        let mut backoff = Duration::from_millis(100);
        let max_backoff = Duration::from_secs(5);

        for i in 0..5 {
            backoff = (backoff.mul_f64(1.5)).min(max_backoff);
            println!("Retry {}: backoff = {:?}", i, backoff);
            assert!(backoff <= max_backoff);
        }
    }
}
