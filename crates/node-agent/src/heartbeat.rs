use proto_definitions::scheduler::NodeHeartbeat;
use shared_utils::config::NodeAgentConfig;

use crate::worker_pool::WorkerPool;

pub fn build_heartbeat(
    config: &NodeAgentConfig,
    execution_endpoint: &str,
    pool: &WorkerPool,
    healthy_workers: Option<usize>,
) -> NodeHeartbeat {
    let total_workers = healthy_workers.unwrap_or_else(|| pool.total_workers());
    let capacity_limit = pool.available().min(total_workers);
    let xlarge_free = pool.available_for("xlarge").min(capacity_limit) as u32;
    let large_free = pool
        .available_for("large")
        .min(capacity_limit.saturating_sub(xlarge_free as usize)) as u32;
    let effective_available = large_free as usize + xlarge_free as usize;

    let running_jobs = pool.running_jobs();

    // ── Try multi-GPU aggregated sampling ──────────────────────────────────
    let gpu_sample = runtime_bridge::nvml::sample_all_gpus();
    let (is_healthy, avg_utilization, min_utilization, avg_gpu_temp, avg_gpu_power) =
        match gpu_sample {
            Ok(agg) => (
                true,
                agg.avg_utilization,
                agg.min_utilization,
                agg.avg_temperature_c,
                agg.avg_power_w,
            ),
            Err(_) => {
                // NVML unavailable or failed → circuit-breaker fires
                (false, 0.0, 0.0, 0, 0)
            }
        };

    // Legacy single `utilization` field: prefer the avg GPU reading; fall back to job-based ratio
    // so old scheduler code that only reads this field still gets a meaningful value.
    let utilization = if avg_utilization > 0.0 {
        avg_utilization
    } else if !is_healthy {
        // NVML failed: use job-based proxy (but node is still marked unhealthy)
        if total_workers == 0 {
            0.0
        } else {
            running_jobs as f64 / total_workers as f64
        }
    } else {
        0.0
    };

    NodeHeartbeat {
        node_id: config.node_id.clone(),
        large_free,
        xlarge_free,
        utilization,
        execution_endpoint: execution_endpoint.into(),
        worker_pool_health: effective_available as u32,
        running_jobs: running_jobs as u32,
        avg_utilization,
        min_utilization,
        avg_gpu_temp,
        avg_gpu_power,
        is_healthy,
        mig_devices: pool.mig_inventory(),
        heartbeat_at_secs: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is before the Unix epoch")
            .as_secs_f64(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heartbeat_reflects_busy_workers() {
        let config = NodeAgentConfig::default();
        let mut pool = WorkerPool::with_default_layout();
        let initial = build_heartbeat(&config, "http://127.0.0.1:50052", &pool, None);
        assert_eq!(initial.worker_pool_health, 7);
        assert_eq!(initial.running_jobs, 0);
        assert_eq!(initial.large_free, 6);
        assert_eq!(initial.xlarge_free, 1);
        assert_eq!(initial.mig_devices.len(), 7);
        assert_eq!(initial.mig_devices[0].slice_id, "slot/0");
        // no GPU in CI → is_healthy = false, utilization = 0.0
        assert_eq!(initial.utilization, 0.0);
        assert!(!initial.is_healthy);

        let token = pool
            .dispatch_execute("node-local:large:0", "job-1", 5)
            .expect("worker available");
        let running = build_heartbeat(&config, "http://127.0.0.1:50052", &pool, None);
        assert_eq!(running.worker_pool_health, 6);
        assert_eq!(running.running_jobs, 1);
        assert_eq!(running.large_free, 5);
        assert_eq!(running.xlarge_free, 1);
        // job-based fallback: 1/7 ≈ 0.14
        assert!(running.utilization > 0.0);
        // is_healthy remains false in non-GPU CI
        assert!(!running.is_healthy);

        pool.release(token);
        let released = build_heartbeat(&config, "http://127.0.0.1:50052", &pool, None);
        assert_eq!(released.worker_pool_health, 7);
        assert_eq!(released.running_jobs, 0);
        assert_eq!(released.utilization, 0.0);
    }

    #[test]
    fn heartbeat_caps_capacity_by_healthy_workers() {
        let config = NodeAgentConfig::default();
        let pool = WorkerPool::with_default_layout();
        let heartbeat = build_heartbeat(&config, "http://127.0.0.1:50052", &pool, Some(3));
        assert_eq!(heartbeat.worker_pool_health, 3);
        assert_eq!(heartbeat.large_free, 2);
        assert_eq!(heartbeat.xlarge_free, 1);
    }

    #[test]
    fn heartbeat_unhealthy_zeros_aggregated_fields() {
        // In CI (no GPU), sample_all_gpus() returns Err → is_healthy = false
        let config = NodeAgentConfig::default();
        let pool = WorkerPool::with_default_layout();
        let hb = build_heartbeat(&config, "http://127.0.0.1:50052", &pool, None);
        if !hb.is_healthy {
            assert_eq!(hb.avg_utilization, 0.0);
            assert_eq!(hb.min_utilization, 0.0);
            assert_eq!(hb.avg_gpu_temp, 0);
            assert_eq!(hb.avg_gpu_power, 0);
        }
    }
}
