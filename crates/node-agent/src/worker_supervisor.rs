/// Worker subprocess monitor.
///
/// Features:
///   - Track each Worker's PID, health status, restart count
///   - Record exit reasons (normal completion / SIGTERM / SIGKILL / crash)
///   - Exponential backoff rate-limited restart (prevents crash loops from overwhelming system)
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::process::Command;
use tokio::sync::RwLock;

use crate::worker_pool::Worker;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WorkerExitReason {
    /// Exited after normal task completion
    NormalCompletion,
    /// Received SIGTERM (soft preemption Level-2)
    Sigterm,
    /// Received SIGKILL (timeout fallback Level-3)
    Sigkill,
    /// Abnormal crash (non-zero exit code)
    Crash,
    /// Not yet exited (still running)
    Running,
}

#[derive(Debug, Clone)]
pub struct WorkerProcessSummary {
    pub worker_id: usize,
    pub pid: Option<u32>,
    pub healthy: bool,
    pub restarts: u32,
    pub last_exit_reason: WorkerExitReason,
    pub last_exit_at: Option<f64>,
    /// Current backoff delay (seconds), exponential growth
    pub backoff_secs: f64,
}

impl Default for WorkerProcessSummary {
    fn default() -> Self {
        Self {
            worker_id: 0,
            pid: None,
            healthy: false,
            restarts: 0,
            last_exit_reason: WorkerExitReason::Running,
            last_exit_at: None,
            backoff_secs: 0.25,
        }
    }
}

#[derive(Clone, Default)]
pub struct WorkerSupervisor {
    inner: Arc<RwLock<HashMap<usize, WorkerProcessSummary>>>,
}

impl WorkerSupervisor {
    /// Maximum backoff delay (seconds)
    const MAX_BACKOFF_SECS: f64 = 30.0;
    /// Initial backoff delay (seconds)
    const INIT_BACKOFF_SECS: f64 = 0.25;
    /// After this many consecutive crashes, use maximum backoff
    const CRASH_THRESHOLD: u32 = 5;

    pub fn new(workers: &[Worker]) -> Self {
        let mut entries = HashMap::new();
        for worker in workers {
            entries.insert(
                worker.worker_id,
                WorkerProcessSummary {
                    worker_id: worker.worker_id,
                    ..WorkerProcessSummary::default()
                },
            );
        }
        Self {
            inner: Arc::new(RwLock::new(entries)),
        }
    }

    pub async fn summaries(&self) -> Vec<WorkerProcessSummary> {
        let mut summaries: Vec<_> = self.inner.read().await.values().cloned().collect();
        summaries.sort_by_key(|s| s.worker_id);
        summaries
    }

    pub async fn healthy_workers(&self) -> usize {
        self.inner
            .read()
            .await
            .values()
            .filter(|s| s.healthy)
            .count()
    }

    pub async fn restart_count(&self) -> u32 {
        self.inner.read().await.values().map(|s| s.restarts).sum()
    }

    pub async fn total_workers(&self) -> usize {
        self.inner.read().await.len()
    }

    /// Start monitoring loop for all Workers.
    pub fn spawn(self, workers: Vec<Worker>, uds_root: String) -> Result<()> {
        let current_exe = std::env::current_exe().context("resolve node-agent binary path")?;
        for worker in workers {
            let supervisor = self.clone();
            let current_exe = current_exe.clone();
            let uds_root = uds_root.clone();
            tokio::spawn(async move {
                supervisor
                    .run_worker_loop(worker, current_exe, uds_root)
                    .await;
            });
        }
        Ok(())
    }

    async fn run_worker_loop(
        self,
        worker: Worker,
        current_exe: std::path::PathBuf,
        uds_root: String,
    ) {
        loop {
            let backoff = self.current_backoff(worker.worker_id).await;
            if backoff > Self::INIT_BACKOFF_SECS {
                tokio::time::sleep(Duration::from_secs_f64(backoff)).await;
            }

            let start = Instant::now();
            let child = Command::new(&current_exe)
                .arg("--worker-process")
                .arg("--worker-id")
                .arg(worker.worker_id.to_string())
                .arg("--slice-id")
                .arg(&worker.slice_id)
                .arg("--socket-path")
                .arg(&worker.socket_path)
                .arg("--cuda-visible-devices")
                .arg(&worker.cuda_visible_devices)
                .arg("--uds-root")
                .arg(&uds_root)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();

            match child {
                Ok(mut child) => {
                    self.mark_started(worker.worker_id, child.id()).await;
                    let status = child.wait().await;
                    let reason = match status {
                        Ok(s) if s.success() => WorkerExitReason::NormalCompletion,
                        Ok(s) => {
                            // Distinguish SIGTERM(143) / SIGKILL(137) / crash by exit code
                            match s.code() {
                                Some(143) => WorkerExitReason::Sigterm,
                                Some(137) => WorkerExitReason::Sigkill,
                                _ => WorkerExitReason::Crash,
                            }
                        }
                        Err(_) => WorkerExitReason::Crash,
                    };
                    let uptime = start.elapsed().as_secs_f64();
                    self.mark_exited(worker.worker_id, reason, uptime).await;
                }
                Err(_) => {
                    self.mark_exited(worker.worker_id, WorkerExitReason::Crash, 0.0)
                        .await;
                }
            }
        }
    }

    async fn current_backoff(&self, worker_id: usize) -> f64 {
        self.inner
            .read()
            .await
            .get(&worker_id)
            .map(|s| s.backoff_secs)
            .unwrap_or(Self::INIT_BACKOFF_SECS)
    }

    async fn mark_started(&self, worker_id: usize, pid: Option<u32>) {
        if let Some(summary) = self.inner.write().await.get_mut(&worker_id) {
            summary.pid = pid;
            summary.healthy = true;
            summary.last_exit_reason = WorkerExitReason::Running;
        }
    }

    async fn mark_exited(&self, worker_id: usize, reason: WorkerExitReason, uptime_secs: f64) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        if let Some(summary) = self.inner.write().await.get_mut(&worker_id) {
            let was_running = summary.pid.is_some() || summary.healthy;
            if was_running {
                summary.restarts = summary.restarts.saturating_add(1);
            }
            summary.pid = None;
            summary.healthy = false;
            summary.last_exit_reason = reason;
            summary.last_exit_at = Some(now);

            // Exponential backoff: double on crash, reset on normal exit
            summary.backoff_secs = match reason {
                WorkerExitReason::Crash => {
                    if summary.restarts >= Self::CRASH_THRESHOLD {
                        Self::MAX_BACKOFF_SECS
                    } else {
                        (summary.backoff_secs * 2.0).min(Self::MAX_BACKOFF_SECS)
                    }
                }
                WorkerExitReason::NormalCompletion if uptime_secs > 5.0 => {
                    // After running > 5s and normal exit, reset backoff
                    Self::INIT_BACKOFF_SECS
                }
                _ => (summary.backoff_secs * 1.5).min(Self::MAX_BACKOFF_SECS),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_worker(id: usize) -> Worker {
        Worker {
            worker_id: id,
            slice_id: format!("large:{id}"),
            gpu_size: "large".into(),
            profile: "test-48gb".into(),
            parent_gpu_index: 0,
            mig_device_index: id,
            cdi_device: format!("nvidia.com/gpu=0:{id}"),
            cuda_visible_devices: format!("MIG-TEST-GPU/large/{id}"),
            socket_path: format!("/tmp/worker-{id}.sock"),
        }
    }

    #[tokio::test]
    async fn supervisor_tracks_health_and_restarts() {
        let workers = vec![make_worker(1)];
        let supervisor = WorkerSupervisor::new(&workers);
        assert_eq!(supervisor.healthy_workers().await, 0);

        supervisor.mark_started(1, Some(42)).await;
        assert_eq!(supervisor.healthy_workers().await, 1);

        supervisor
            .mark_exited(1, WorkerExitReason::Crash, 0.1)
            .await;
        let summary = supervisor.summaries().await.remove(0);
        assert!(!summary.healthy);
        assert_eq!(summary.restarts, 1);
        assert_eq!(summary.last_exit_reason, WorkerExitReason::Crash);
    }

    #[tokio::test]
    async fn supervisor_backoff_doubles_on_crash() {
        let workers = vec![make_worker(2)];
        let supervisor = WorkerSupervisor::new(&workers);
        supervisor.mark_started(2, Some(100)).await;

        // First crash
        supervisor
            .mark_exited(2, WorkerExitReason::Crash, 0.1)
            .await;
        let s1 = supervisor.summaries().await.remove(0);
        assert!(s1.backoff_secs > WorkerSupervisor::INIT_BACKOFF_SECS);

        supervisor.mark_started(2, Some(101)).await;
        // Second crash
        supervisor
            .mark_exited(2, WorkerExitReason::Crash, 0.1)
            .await;
        let s2 = supervisor.summaries().await.remove(0);
        assert!(s2.backoff_secs >= s1.backoff_secs);
    }

    #[tokio::test]
    async fn supervisor_backoff_resets_on_normal_exit() {
        let workers = vec![make_worker(3)];
        let supervisor = WorkerSupervisor::new(&workers);
        supervisor.mark_started(3, Some(200)).await;
        // Crash a few times first
        for _ in 0..3 {
            supervisor
                .mark_exited(3, WorkerExitReason::Crash, 0.1)
                .await;
            supervisor.mark_started(3, Some(201)).await;
        }
        // Run normally for 10s then exit
        supervisor
            .mark_exited(3, WorkerExitReason::NormalCompletion, 10.0)
            .await;
        let s = supervisor.summaries().await.remove(0);
        assert_eq!(s.backoff_secs, WorkerSupervisor::INIT_BACKOFF_SECS);
    }

    #[tokio::test]
    async fn supervisor_records_exit_reason_and_timestamp() {
        let workers = vec![make_worker(4)];
        let supervisor = WorkerSupervisor::new(&workers);
        supervisor.mark_started(4, Some(300)).await;
        supervisor
            .mark_exited(4, WorkerExitReason::Sigterm, 5.0)
            .await;
        let s = supervisor.summaries().await.remove(0);
        assert_eq!(s.last_exit_reason, WorkerExitReason::Sigterm);
        assert!(s.last_exit_at.is_some());
    }
}
