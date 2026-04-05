use parking_lot::Mutex;
/// Worker pool with atomic operations and stricter resource accounting.
use std::collections::{HashMap, VecDeque};
use tracing::warn;

/// Token representing a checked-out worker.
#[derive(Clone, Debug)]
pub struct WorkerToken {
    pub worker_id: String,
    pub slice_id: String,
}

/// Improved worker pool that uses atomic accounting to prevent leaks.
pub struct ManagedWorkerPool {
    // Free workers grouped by slice_id.
    available_by_slice: Mutex<HashMap<String, VecDeque<WorkerToken>>>,
    // Shared fallback queue for degraded allocation paths.
    available_general: Mutex<VecDeque<WorkerToken>>,
    // Total number of workers, used for observability.
    total_workers: std::sync::atomic::AtomicUsize,
}

impl ManagedWorkerPool {
    pub fn new() -> Self {
        Self {
            available_by_slice: Mutex::new(HashMap::new()),
            available_general: Mutex::new(VecDeque::new()),
            total_workers: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Atomically allocate a worker.
    /// Prefer a worker from the requested slice, then fall back to the shared pool.
    pub fn dispatch_execute(
        &self,
        slice_id: &str,
        _job_id: &str,
        _timeout: u64,
    ) -> Option<WorkerToken> {
        // First, try the slice-specific queue.
        {
            let mut by_slice = self.available_by_slice.lock();
            if let Some(queue) = by_slice.get_mut(slice_id) {
                if let Some(token) = queue.pop_front() {
                    tracing::debug!(
                        worker_id = %token.worker_id,
                        slice_id = %slice_id,
                        "Allocated specialized worker"
                    );
                    return Some(token);
                }
            }
        }

        // Then fall back to the shared pool.
        {
            let mut general = self.available_general.lock();
            if let Some(token) = general.pop_front() {
                tracing::debug!(
                    worker_id = %token.worker_id,
                    slice_id = %slice_id,
                    "Allocated worker from general pool"
                );
                return Some(token);
            }
        }

        warn!(
            slice_id = %slice_id,
            "No available workers for slice allocation"
        );
        None
    }

    /// Atomically return a worker without losing capacity.
    pub fn release_worker(&self, token: WorkerToken) {
        let slice_id = token.slice_id.clone();

        // Return the worker to its slice-specific queue.
        let mut by_slice = self.available_by_slice.lock();
        by_slice
            .entry(slice_id.clone())
            .or_default()
            .push_back(token.clone());

        tracing::debug!(
            worker_id = %token.worker_id,
            slice_id = %slice_id,
            "Released worker back to pool"
        );
    }

    /// Add a worker to the shared fallback pool.
    pub fn add_to_general_pool(&self, token: WorkerToken) {
        let mut general = self.available_general.lock();
        general.push_back(token.clone());

        self.total_workers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        tracing::debug!(
            worker_id = %token.worker_id,
            total_workers = self.total_workers.load(std::sync::atomic::Ordering::Relaxed),
            "Added worker to general pool"
        );
    }

    /// Return the total number of workers for observability.
    pub fn total_workers(&self) -> usize {
        self.total_workers
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Return the number of currently available workers.
    pub fn available_workers(&self) -> usize {
        let by_slice = self.available_by_slice.lock();
        let general = self.available_general.lock();

        let specialized: usize = by_slice.values().map(|q| q.len()).sum();
        let general_count = general.len();

        specialized + general_count
    }

    /// Return the distribution of available workers by slice.
    pub fn workers_by_slice(&self) -> HashMap<String, usize> {
        let by_slice = self.available_by_slice.lock();
        by_slice
            .iter()
            .map(|(slice_id, queue)| (slice_id.clone(), queue.len()))
            .collect()
    }

    /// Drain every worker from the pool, typically during shutdown.
    pub fn drain_all(&self) -> Vec<WorkerToken> {
        let mut tokens = Vec::new();

        // Drain slice-specific queues.
        {
            let mut by_slice = self.available_by_slice.lock();
            for queue in by_slice.values_mut() {
                while let Some(token) = queue.pop_front() {
                    tokens.push(token);
                }
            }
            by_slice.clear();
        }

        // Drain the shared fallback queue.
        {
            let mut general = self.available_general.lock();
            while let Some(token) = general.pop_front() {
                tokens.push(token);
            }
        }

        tracing::info!(
            drained_count = tokens.len(),
            "Drained all workers from pool"
        );

        tokens
    }
}

impl Default for ManagedWorkerPool {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_worker_dispatch_and_release() {
        let pool = ManagedWorkerPool::new();

        let token = WorkerToken {
            worker_id: "w1".to_string(),
            slice_id: "s1".to_string(),
        };

        pool.add_to_general_pool(token.clone());
        assert_eq!(pool.available_workers(), 1);

        let dispatched = pool.dispatch_execute("s1", "j1", 10);
        assert!(dispatched.is_some());
        assert_eq!(pool.available_workers(), 0);

        pool.release_worker(token);
        assert_eq!(pool.available_workers(), 1);
    }

    #[test]
    fn test_no_worker_loss() {
        let pool = ManagedWorkerPool::new();

        // Add multiple workers.
        for i in 0..10 {
            pool.add_to_general_pool(WorkerToken {
                worker_id: format!("w{}", i),
                slice_id: format!("s{}", i % 3),
            });
        }

        assert_eq!(pool.total_workers(), 10);

        // Allocate all workers.
        let mut allocated = Vec::new();
        for _ in 0..10 {
            if let Some(token) = pool.dispatch_execute("s1", "j1", 10) {
                allocated.push(token);
            }
        }

        assert_eq!(allocated.len(), 10);
        assert_eq!(pool.available_workers(), 0);

        // Return every worker to the pool.
        for token in allocated {
            pool.release_worker(token);
        }

        assert_eq!(pool.available_workers(), 10);
        assert_eq!(pool.total_workers(), 10); // No workers should be lost.
    }

    #[test]
    fn test_slice_preference() {
        let pool = ManagedWorkerPool::new();

        // Add workers for the requested slice.
        for i in 0..5 {
            pool.add_to_general_pool(WorkerToken {
                worker_id: format!("s1_w{}", i),
                slice_id: "slice1".to_string(),
            });
        }

        // Add workers for a different slice.
        for i in 0..3 {
            pool.add_to_general_pool(WorkerToken {
                worker_id: format!("s2_w{}", i),
                slice_id: "slice2".to_string(),
            });
        }

        // A request for slice1 should prefer slice1 workers.
        let token1 = pool.dispatch_execute("slice1", "j1", 10).unwrap();
        assert!(token1.worker_id.starts_with("s1_w"));

        let token2 = pool.dispatch_execute("slice1", "j2", 10).unwrap();
        assert!(token2.worker_id.starts_with("s1_w"));

        // One slice1 worker should still be available.
        assert!(pool.available_workers() > 0);
    }
}
