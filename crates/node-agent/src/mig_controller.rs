use anyhow::Result;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::mig::{apply_mig_layout, MigLayout, ReconfigRateLimiter};
use crate::worker_pool::WorkerPool;
use proto_definitions::scheduler::scheduler_control_client::SchedulerControlClient;
use proto_definitions::scheduler::GetClusterStatusRequest;

pub struct MigController {
    pool: Arc<Mutex<WorkerPool>>,
    scheduler_endpoint: Arc<String>,
    layout: Mutex<MigLayout>,
    limiter: Mutex<ReconfigRateLimiter>,
    last_xlarge_busy: Mutex<std::time::Instant>,
    gpu_index: u32,
}

impl MigController {
    pub fn new(
        pool: Arc<Mutex<WorkerPool>>,
        scheduler_endpoint: Arc<String>,
        gpu_index: u32,
    ) -> Self {
        Self {
            pool,
            scheduler_endpoint,
            layout: Mutex::new(MigLayout::default()),
            limiter: Mutex::new(ReconfigRateLimiter::default()),
            last_xlarge_busy: Mutex::new(std::time::Instant::now()),
            gpu_index,
        }
    }

    pub async fn run_forever(&self) {
        let mut ticker = tokio::time::interval(Duration::from_secs(60));
        loop {
            ticker.tick().await;
            if let Err(e) = self.rebalance_if_needed().await {
                warn!(error = %e, "mig rebalance check failed");
            }
        }
    }

    async fn rebalance_if_needed(&self) -> Result<()> {
        // 1. Get cluster status from scheduler
        let mut client =
            SchedulerControlClient::connect(self.scheduler_endpoint.as_str().to_string()).await?;
        let status = client
            .get_cluster_status(GetClusterStatusRequest {})
            .await?
            .into_inner();

        let self_node_id = std::env::var("NODE_ID").unwrap_or_else(|_| "node-local".to_string());
        let xlarge_free = status
            .nodes
            .iter()
            .find(|n| n.node_id == self_node_id)
            .map(|n| n.xlarge_free)
            .unwrap_or(0);

        // 2. Evaluate if reconfiguration is recommended
        let next_layout = {
            let layout = self.layout.lock().await;

            let total_xlarge = layout.xlarge_slices as u32;
            let active_xlarge = total_xlarge.saturating_sub(xlarge_free);

            let local_xlarge_utilization = if total_xlarge > 0 {
                active_xlarge as f64 / total_xlarge as f64
            } else {
                0.0
            };

            let local_idle_minutes = if local_xlarge_utilization > 0.0 {
                *self.last_xlarge_busy.lock().await = std::time::Instant::now();
                0.0
            } else {
                self.last_xlarge_busy.lock().await.elapsed().as_secs_f64() / 60.0
            };

            // Use real metrics for reconfiguration decisions
            layout.should_reconfigure(
                status.xlarge_queue_depth as usize,
                status.xlarge_p95_wait_secs,
                local_xlarge_utilization,
                local_idle_minutes,
            )
        };

        if let Some(next) = next_layout {
            if !self.limiter.lock().await.try_acquire() {
                info!("reconfiguration recommended but rate limited");
                return Ok(());
            }

            info!(new_layout = ?next, "starting dynamic MIG reconfiguration");
            self.perform_reconfig(next).await?;
        }

        Ok(())
    }

    async fn perform_reconfig(&self, next: MigLayout) -> Result<()> {
        // 1. Mark all slices as drained to prevent new tasks
        {
            let mut pool = self.pool.lock().await;
            for w in &pool.workers() {
                pool.mark_drain(&w.slice_id);
            }
        }

        // 2. Wait for active jobs to drain
        info!("draining active jobs for MIG reconfiguration...");
        loop {
            let running = self.pool.lock().await.running_jobs();
            if running == 0 {
                break;
            }
            info!(running_jobs = %running, "waiting for jobs to finish");
            tokio::time::sleep(Duration::from_secs(5)).await;
        }

        // 3. Apply new MIG layout
        info!("applying new MIG layout via nvidia-smi...");
        let new_uuids = apply_mig_layout(self.gpu_index, &next).map_err(anyhow::Error::msg)?;

        // 4. Atomically rebuild the WorkerPool with new UUIDs and profiles
        let mut new_workers = Vec::new();
        for (idx, uuid) in new_uuids.into_iter().enumerate() {
            // Determine profile based on the layout index
            let profile = if idx < next.large_slices {
                "3g.71gb"
            } else {
                "7g.141gb"
            };

            let slice_id = format!("{}:{}", profile, idx);
            new_workers.push(crate::worker_pool::Worker {
                worker_id: idx,
                slice_id: slice_id.clone(),
                cuda_visible_devices: uuid.clone(), // Use MIG UUID directly
                socket_path: format!("/tmp/zerotgpu/worker-{}.sock", idx),
            });
        }

        let mut pool = self.pool.lock().await;
        pool.rebuild(new_workers);
        *self.layout.lock().await = next;

        info!("dynamic MIG reconfiguration complete and pool rebuilt");
        Ok(())
    }
}
