use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::process::Command;
use tokio::sync::RwLock;

use crate::worker_pool::Worker;

#[derive(Debug, Clone, Default)]
pub struct WorkerProcessSummary {
    pub worker_id: usize,
    pub pid: Option<u32>,
    pub healthy: bool,
    pub restarts: u32,
}

#[derive(Clone, Default)]
pub struct WorkerSupervisor {
    inner: Arc<RwLock<HashMap<usize, WorkerProcessSummary>>>,
}

impl WorkerSupervisor {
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
        summaries.sort_by_key(|summary| summary.worker_id);
        summaries
    }

    pub async fn healthy_workers(&self) -> usize {
        self.inner
            .read()
            .await
            .values()
            .filter(|summary| summary.healthy)
            .count()
    }

    pub async fn restart_count(&self) -> u32 {
        self.inner
            .read()
            .await
            .values()
            .map(|summary| summary.restarts)
            .sum()
    }

    pub async fn total_workers(&self) -> usize {
        self.inner.read().await.len()
    }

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
            let child = Command::new(&current_exe)
                .arg("--worker-process")
                .arg("--worker-id")
                .arg(worker.worker_id.to_string())
                .arg("--slice-id")
                .arg(worker.slice_id.clone())
                .arg("--socket-path")
                .arg(worker.socket_path.clone())
                .arg("--cuda-visible-devices")
                .arg(worker.cuda_visible_devices.clone())
                .arg("--uds-root")
                .arg(uds_root.clone())
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();

            match child {
                Ok(mut child) => {
                    self.mark_started(worker.worker_id, child.id()).await;
                    let _ = child.wait().await;
                    self.mark_exited(worker.worker_id).await;
                }
                Err(_) => {
                    self.mark_exited(worker.worker_id).await;
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    async fn mark_started(&self, worker_id: usize, pid: Option<u32>) {
        if let Some(summary) = self.inner.write().await.get_mut(&worker_id) {
            summary.pid = pid;
            summary.healthy = true;
        }
    }

    async fn mark_exited(&self, worker_id: usize) {
        if let Some(summary) = self.inner.write().await.get_mut(&worker_id) {
            if summary.pid.is_some() || summary.healthy {
                summary.restarts = summary.restarts.saturating_add(1);
            }
            summary.pid = None;
            summary.healthy = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn supervisor_tracks_health_and_restarts() {
        let workers = vec![Worker {
            worker_id: 1,
            slice_id: "3g.71gb:0".into(),
            cuda_visible_devices: "MIG-GPU-0/0/0".into(),
            socket_path: "/tmp/worker-1.sock".into(),
            busy: false,
        }];
        let supervisor = WorkerSupervisor::new(&workers);
        assert_eq!(supervisor.healthy_workers().await, 0);
        supervisor.mark_started(1, Some(42)).await;
        assert_eq!(supervisor.healthy_workers().await, 1);
        supervisor.mark_exited(1).await;
        let summary = supervisor.summaries().await.remove(0);
        assert!(!summary.healthy);
        assert_eq!(summary.restarts, 1);
    }
}
