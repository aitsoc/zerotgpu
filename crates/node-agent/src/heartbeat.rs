use proto_definitions::scheduler::NodeHeartbeat;
use shared_utils::config::NodeAgentConfig;

use crate::worker_pool::WorkerPool;

pub fn build_heartbeat(
    config: &NodeAgentConfig,
    execution_endpoint: &str,
    pool: &WorkerPool,
    healthy_workers: Option<usize>,
) -> NodeHeartbeat {
    let available = pool.available();
    let running_jobs = pool.running_jobs();
    let total_workers = healthy_workers.unwrap_or_else(|| pool.total_workers());
    let effective_available = available.min(total_workers);
    let large_free = effective_available.min(total_workers.saturating_sub(1)) as u32;
    let xlarge_free = usize::from(effective_available > 0) as u32;
    let utilization = if total_workers == 0 {
        0.0
    } else {
        running_jobs as f64 / total_workers as f64
    };
    NodeHeartbeat {
        node_id: config.node_id.clone(),
        large_free,
        xlarge_free,
        utilization,
        execution_endpoint: execution_endpoint.into(),
        worker_pool_health: effective_available as u32,
        running_jobs: running_jobs as u32,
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
        assert_eq!(initial.utilization, 0.0);

        let worker = pool
            .dispatch_execute("node-local:3g.71gb:0", "job-1", 5)
            .expect("worker available");
        let running = build_heartbeat(&config, "http://127.0.0.1:50052", &pool, None);
        assert_eq!(running.worker_pool_health, 6);
        assert_eq!(running.running_jobs, 1);
        assert_eq!(running.large_free, 6);
        assert_eq!(running.xlarge_free, 1);
        assert!(running.utilization > 0.0);

        pool.release(&worker.slice_id);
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
}
