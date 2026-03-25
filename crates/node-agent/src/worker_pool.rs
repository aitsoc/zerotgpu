/// GPU MIG slice slot pool.
///
/// Uses async_channel::bounded for natural backpressure:
///   - acquire() returns immediately when free slices available
///   - acquire() automatically .await when no free slices, no busy waiting
///   - release() returns slice and automatically wakes waiters
///
/// Also maintains HashMap index for O(1) Worker metadata lookup by slice_id.
use std::collections::HashMap;

use async_channel::{bounded, Receiver, Sender};

#[derive(Debug, Clone)]
pub struct Worker {
    pub worker_id: usize,
    pub slice_id: String,
    pub cuda_visible_devices: String,
    pub socket_path: String,
}

/// Slot token taken from channel, does not auto-return on Drop (requires explicit release).
#[derive(Debug, Clone)]
pub struct SlotToken {
    pub worker_id: usize,
    pub slice_id: String,
    pub socket_path: String,
}

pub struct WorkerPool {
    /// Free slot channel (bounded = total MIG slices)
    tx: Sender<SlotToken>,
    rx: Receiver<SlotToken>,
    /// Metadata index: slice_id → Worker (read-only, no lock needed)
    meta: HashMap<String, Worker>,
}

impl WorkerPool {
    pub fn with_default_layout() -> Self {
        Self::with_uds_root("/tmp/zerotgpu")
    }

    pub fn with_uds_root(uds_root: &str) -> Self {
        let mut meta = HashMap::new();
        let mut slots = Vec::new();

        for idx in 0..6 {
            let slice_id = format!("3g.71gb:{idx}");
            let worker = Worker {
                worker_id: idx,
                slice_id: slice_id.clone(),
                cuda_visible_devices: format!("MIG-GPU-0/{idx}/0"),
                socket_path: format!("{uds_root}/worker-{idx}.sock"),
            };
            slots.push(SlotToken {
                worker_id: idx,
                slice_id: slice_id.clone(),
                socket_path: worker.socket_path.clone(),
            });
            meta.insert(slice_id, worker);
        }

        let xlarge_slice = "7g.141gb:0".to_string();
        let xlarge_worker = Worker {
            worker_id: 6,
            slice_id: xlarge_slice.clone(),
            cuda_visible_devices: "MIG-GPU-0/6/0".into(),
            socket_path: format!("{uds_root}/worker-6.sock"),
        };
        slots.push(SlotToken {
            worker_id: 6,
            slice_id: xlarge_slice.clone(),
            socket_path: xlarge_worker.socket_path.clone(),
        });
        meta.insert(xlarge_slice, xlarge_worker);

        let (tx, rx) = bounded(slots.len());
        for slot in slots {
            tx.try_send(slot).expect("channel not full at init");
        }

        Self { tx, rx, meta }
    }

    /// Asynchronously acquire a free slot. Automatically .await when no slots available, no busy waiting.
    pub async fn acquire(&self) -> SlotToken {
        self.rx.recv().await.expect("slot pool closed")
    }

    /// Try synchronous acquire (for tests and non-async contexts).
    pub fn try_acquire(&self) -> Option<SlotToken> {
        self.rx.try_recv().ok()
    }

    /// Synchronous dispatch by slice_id prefix (compatible with old call paths, used by service.rs).
    /// slice_id format: `node-id:profile:index`, extract profile:index part for matching.
    pub fn dispatch_execute(
        &mut self,
        slice_id: &str,
        _job_id: &str,
        _timeout_secs: u64,
    ) -> Option<SlotToken> {
        // Extract profile:index part from slice_id
        let key = slice_id
            .splitn(2, ':')
            .nth(1)
            .unwrap_or(slice_id)
            .to_string();
        // Try to find matching slot in channel
        // Since channel is FIFO, need to poll until finding target slice or exhausting
        let capacity = self.tx.capacity().unwrap_or(7);
        let mut returned = Vec::new();
        let mut found = None;
        for _ in 0..capacity {
            match self.rx.try_recv() {
                Ok(token) if token.slice_id == key => {
                    found = Some(token);
                    break;
                }
                Ok(token) => returned.push(token),
                Err(_) => break,
            }
        }
        // Return mismatched slots
        for token in returned {
            let _ = self.tx.try_send(token);
        }
        found
    }

    /// Return slot, automatically wake waiting acquire().
    pub fn release(&self, token: SlotToken) {
        let _ = self.tx.try_send(token);
    }

    /// Current number of free slots.
    pub fn available(&self) -> usize {
        self.rx.len()
    }

    /// Total number of slots.
    pub fn total_workers(&self) -> usize {
        self.meta.len()
    }

    /// Number of executing tasks (total - free).
    pub fn running_jobs(&self) -> usize {
        self.total_workers().saturating_sub(self.available())
    }

    /// List of all Worker metadata (sorted by worker_id).
    pub fn workers(&self) -> Vec<Worker> {
        let mut workers: Vec<_> = self.meta.values().cloned().collect();
        workers.sort_by_key(|w| w.worker_id);
        workers
    }

    /// Query Worker metadata for specified slice_id.
    pub fn worker_meta(&self, slice_id: &str) -> Option<&Worker> {
        self.meta.get(slice_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn slot_pool_acquire_and_release_roundtrip() {
        let pool = WorkerPool::with_default_layout();
        assert_eq!(pool.total_workers(), 7);
        assert_eq!(pool.available(), 7);

        let token = pool.acquire().await;
        assert_eq!(pool.available(), 6);
        assert_eq!(pool.running_jobs(), 1);

        pool.release(token);
        assert_eq!(pool.available(), 7);
        assert_eq!(pool.running_jobs(), 0);
    }

    #[tokio::test]
    async fn slot_pool_exhaustion_blocks_then_unblocks() {
        let pool = std::sync::Arc::new(WorkerPool::with_default_layout());
        // Take all 7 slots
        let mut tokens = Vec::new();
        for _ in 0..7 {
            tokens.push(pool.acquire().await);
        }
        assert_eq!(pool.available(), 0);

        // Wait for slots in another task
        let pool2 = pool.clone();
        let handle = tokio::spawn(async move {
            let token = pool2.acquire().await;
            token.worker_id
        });

        // Return a slot, waiter should be woken
        let returned = tokens.remove(0);
        let returned_id = returned.worker_id;
        pool.release(returned);

        let acquired_id = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            handle,
        )
        .await
        .expect("timeout")
        .expect("task panicked");

        assert_eq!(acquired_id, returned_id);
    }

    #[test]
    fn dispatch_execute_finds_specific_slice() {
        let mut pool = WorkerPool::with_default_layout();
        let token = pool.dispatch_execute("node-1:3g.71gb:0", "job-1", 10);
        assert!(token.is_some());
        let t = token.unwrap();
        assert_eq!(t.slice_id, "3g.71gb:0");
    }

    #[test]
    fn dispatch_execute_returns_none_when_slice_busy() {
        let mut pool = WorkerPool::with_default_layout();
        // Take all large slots
        for i in 0..6 {
            pool.dispatch_execute(&format!("node-1:3g.71gb:{i}"), "job", 10);
        }
        // Requesting large slot again should return None (only xlarge remains)
        let token = pool.dispatch_execute("node-1:3g.71gb:0", "job-x", 10);
        assert!(token.is_none());
    }
}
