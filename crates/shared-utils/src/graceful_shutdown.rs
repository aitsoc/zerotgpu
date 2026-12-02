use std::sync::Arc;
/// Graceful shutdown coordinator.
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::signal;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

pub struct GracefulShutdown {
    shutdown_signal: Arc<AtomicBool>,
    shutdown_timeout: Duration,
}

impl GracefulShutdown {
    pub fn new(timeout_secs: u64) -> Self {
        Self {
            shutdown_signal: Arc::new(AtomicBool::new(false)),
            shutdown_timeout: Duration::from_secs(timeout_secs),
        }
    }

    /// Return a clone of the shutdown signal.
    pub fn signal(&self) -> Arc<AtomicBool> {
        self.shutdown_signal.clone()
    }

    /// Trigger shutdown explicitly.
    pub fn trigger(&self) {
        self.shutdown_signal.store(true, Ordering::Release);
    }

    /// Check whether shutdown has been requested.
    pub fn is_shutdown_requested(&self) -> bool {
        self.shutdown_signal.load(Ordering::Relaxed)
    }

    /// Start the signal listener.
    pub async fn listen_for_signals(&self) -> anyhow::Result<()> {
        let mut sigterm = signal::unix::signal(signal::unix::SignalKind::terminate())?;
        let mut sigint = signal::unix::signal(signal::unix::SignalKind::interrupt())?;

        tokio::select! {
            _ = sigterm.recv() => {
                info!("Received SIGTERM signal");
            },
            _ = sigint.recv() => {
                info!("Received SIGINT signal");
            },
        }

        self.trigger();
        info!("Shutdown signal acknowledged, beginning graceful shutdown");
        Ok(())
    }

    /// Block until shutdown is requested.
    pub async fn wait_for_shutdown(&self) {
        while !self.is_shutdown_requested() {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Install the signal listener in the background.
    pub fn install_signal_task(&self) -> JoinHandle<anyhow::Result<()>> {
        let shutdown = self.clone();
        tokio::spawn(async move { shutdown.listen_for_signals().await })
    }

    /// Return the configured shutdown timeout.
    pub fn timeout(&self) -> Duration {
        self.shutdown_timeout
    }

    /// Wait briefly before exit so state changes can propagate.
    pub async fn delay_before_exit(&self, delay: Duration) {
        if delay.is_zero() {
            return;
        }
        tokio::time::sleep(delay.min(self.shutdown_timeout)).await;
    }

    /// Wait for all tasks to complete or time out.
    pub async fn wait_for_tasks<F>(
        &self,
        mut check_active_fn: F,
        phase_name: &str,
    ) -> anyhow::Result<()>
    where
        F: FnMut() -> usize,
    {
        let start = Instant::now();
        let mut logged_once = false;

        loop {
            let active = check_active_fn();

            if active == 0 {
                info!(
                    phase = phase_name,
                    elapsed_secs = start.elapsed().as_secs(),
                    "All tasks completed"
                );
                return Ok(());
            }

            if start.elapsed() > self.shutdown_timeout {
                warn!(
                    phase = phase_name,
                    timeout_secs = self.shutdown_timeout.as_secs(),
                    remaining_tasks = active,
                    "Timeout waiting for tasks to complete, forcing shutdown"
                );
                return Ok(());
            }

            if !logged_once {
                info!(
                    phase = phase_name,
                    active_tasks = active,
                    timeout_secs = self.shutdown_timeout.as_secs(),
                    "Waiting for tasks to complete"
                );
                logged_once = true;
            }

            debug!(
                phase = phase_name,
                active_tasks = active,
                "Still waiting for task completion"
            );

            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Cancel all join handles.
    pub async fn cancel_services<T>(&self, services: Vec<JoinHandle<T>>) {
        info!("Canceling all services");

        for (idx, handle) in services.into_iter().enumerate() {
            handle.abort();
            debug!("Aborted service {}", idx);
        }
    }
}

impl Clone for GracefulShutdown {
    fn clone(&self) -> Self {
        Self {
            shutdown_signal: self.shutdown_signal.clone(),
            shutdown_timeout: self.shutdown_timeout,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_shutdown_signal() {
        let shutdown = GracefulShutdown::new(10);

        assert!(!shutdown.is_shutdown_requested());

        shutdown.shutdown_signal.store(true, Ordering::Release);

        assert!(shutdown.is_shutdown_requested());
    }

    #[tokio::test]
    async fn test_timeout_on_active_tasks() {
        let shutdown = GracefulShutdown::new(1);

        let result: anyhow::Result<()> = shutdown.wait_for_tasks(|| 5, "test").await;

        assert!(result.is_ok()); // Returning an error here would delay shutdown.
    }

    #[tokio::test]
    async fn test_completion_before_timeout() {
        let shutdown = GracefulShutdown::new(5);
        let mut count = 10;

        let result: anyhow::Result<()> = shutdown
            .wait_for_tasks(
                || {
                    count -= 1;
                    count
                },
                "test",
            )
            .await;

        assert!(result.is_ok());
        assert_eq!(count, 0);
    }
}
