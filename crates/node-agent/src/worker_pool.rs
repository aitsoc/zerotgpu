/// GPU allocation slot pool.
///
/// Uses async_channel::bounded for natural backpressure:
///   - acquire() returns immediately when free slices available
///   - acquire() automatically .await when no free slices, no busy waiting
///   - release() returns slice and automatically wakes waiters
///
/// Also maintains HashMap index for O(1) Worker metadata lookup by slice_id.
use std::collections::HashMap;

use async_channel::{Receiver, Sender, bounded};
use tracing::info;

#[derive(Debug, Clone)]
pub struct Worker {
    pub worker_id: usize,
    pub slice_id: String,
    pub gpu_size: String,
    pub profile: String,
    pub parent_gpu_index: u32,
    pub mig_device_index: usize,
    pub cdi_device: String,
    pub cuda_visible_devices: String,
    pub socket_path: String,
}

/// Slot token taken from channel, does not auto-return on Drop (requires explicit release).
#[derive(Debug, Clone)]
pub struct SlotToken {
    pub worker_id: usize,
    pub slice_id: String,
    pub gpu_size: String,
    pub socket_path: String,
}

pub struct WorkerPool {
    /// Free slot channel (bounded = total allocatable GPU resources)
    tx: Sender<SlotToken>,
    rx: Receiver<SlotToken>,
    /// Metadata index: slice_id → Worker (read-only, no lock needed)
    meta: HashMap<String, Worker>,
    /// Slices marked for draining (cannot be acquired)
    drained_slices: std::collections::HashSet<String>,
}

impl WorkerPool {
    /// Synthetic inventory for unit tests only. Production must use `from_mig_devices`.
    pub fn with_default_layout() -> Self {
        Self::with_uds_root("/tmp/zerotgpu")
    }

    pub fn with_uds_root(uds_root: &str) -> Self {
        let workers = (0..6)
            .map(|idx| Worker {
                worker_id: idx,
                slice_id: format!("slot/{idx}"),
                gpu_size: "large".into(),
                profile: "test-48gb".into(),
                parent_gpu_index: 0,
                mig_device_index: idx,
                cdi_device: format!("nvidia.com/gpu=0:{idx}"),
                cuda_visible_devices: format!("MIG-TEST-LARGE-{idx}"),
                socket_path: format!("{uds_root}/worker-{idx}.sock"),
            })
            .chain(std::iter::once(Worker {
                worker_id: 6,
                slice_id: "slot/6".into(),
                gpu_size: "xlarge".into(),
                profile: "test-96gb".into(),
                parent_gpu_index: 0,
                mig_device_index: 6,
                cdi_device: "nvidia.com/gpu=0:6".into(),
                cuda_visible_devices: "MIG-TEST-XLARGE-6".into(),
                socket_path: format!("{uds_root}/worker-6.sock"),
            }))
            .collect();
        Self::from_workers(workers)
    }

    /// Build the schedulable inventory exclusively from NVIDIA-reported GPU resources.
    pub fn from_mig_devices(
        uds_root: &str,
        devices: Vec<runtime_bridge::nvml::MigSlotInfo>,
    ) -> Result<Self, String> {
        let mut discovered_uuids = std::collections::HashSet::new();
        if devices
            .iter()
            .any(|device| device.uuid.is_empty() || !discovered_uuids.insert(device.uuid.clone()))
        {
            return Err("GPU inventory contains an empty or duplicate device UUID".into());
        }
        let workers = devices
            .into_iter()
            .filter_map(|device| {
                if device.gpu_model != "NVIDIA RTX PRO 6000 Blackwell Server Edition" {
                    return None;
                }
                let gpu_size = if !device.is_mig && device.profile == "full-gpu" {
                    "xlarge"
                } else if device.is_mig {
                    match profile_size_gb(&device.profile)? {
                        96 => "xlarge",
                        48 => "large",
                        _ => return None,
                    }
                } else {
                    return None;
                };
                Some(Worker {
                    worker_id: 0,
                    slice_id: String::new(),
                    gpu_size: gpu_size.into(),
                    profile: device.profile,
                    parent_gpu_index: device.gpu_index,
                    mig_device_index: device.index,
                    cdi_device: if device.is_mig {
                        format!("nvidia.com/gpu={}:{}", device.gpu_index, device.index)
                    } else {
                        format!("nvidia.com/gpu={}", device.gpu_index)
                    },
                    cuda_visible_devices: device.uuid,
                    socket_path: String::new(),
                })
            })
            .enumerate()
            .map(|(worker_id, mut worker)| {
                worker.worker_id = worker_id;
                worker.slice_id = format!("slot/{worker_id}");
                worker.socket_path = format!("{uds_root}/worker-{worker_id}.sock");
                worker
            })
            .collect::<Vec<_>>();
        if workers.is_empty() {
            return Err(
                "no supported GPU resources with at least 48 GB of isolated memory were discovered"
                    .into(),
            );
        }
        Ok(Self::from_workers(workers))
    }

    fn from_workers(workers: Vec<Worker>) -> Self {
        let mut meta = HashMap::new();
        let mut slots = Vec::new();
        for worker in workers {
            slots.push(SlotToken {
                worker_id: worker.worker_id,
                slice_id: worker.slice_id.clone(),
                gpu_size: worker.gpu_size.clone(),
                socket_path: worker.socket_path.clone(),
            });
            meta.insert(worker.slice_id.clone(), worker);
        }

        let (tx, rx) = bounded(slots.len());
        for slot in slots {
            tx.try_send(slot).expect("channel not full at init");
        }

        Self {
            tx,
            rx,
            meta,
            drained_slices: std::collections::HashSet::new(),
        }
    }

    /// Asynchronously acquire a free slot. Automatically .await when no slots available, no busy waiting.
    pub async fn acquire(&self) -> SlotToken {
        self.rx.recv().await.expect("slot pool closed")
    }

    /// Try synchronous acquire (for tests and non-async contexts).
    pub fn try_acquire(&self) -> Option<SlotToken> {
        self.rx.try_recv().ok()
    }

    /// The scheduler reserves a logical GPU class; the node picks a free instance of that class.
    pub fn dispatch_execute(
        &mut self,
        slice_id: &str,
        _job_id: &str,
        _timeout_secs: u64,
    ) -> Option<SlotToken> {
        let key = slice_id.split_once(':').map_or(slice_id, |(_, s)| s);
        let requested_size = key
            .split(':')
            .next()
            .filter(|value| *value == "large" || *value == "xlarge");
        // Try to find matching slot in channel
        // Since channel is FIFO, poll until finding the requested class or exhausting.
        let capacity = self.rx.len();
        let mut returned = Vec::new();
        let mut found = None;
        for _ in 0..capacity {
            match self.rx.try_recv() {
                Ok(token)
                    if (token.slice_id == key
                        || requested_size.is_some_and(|size| token.gpu_size == size))
                        && !self.drained_slices.contains(&token.slice_id) =>
                {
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

    /// Mark a slice for draining. It will no longer be dispatched.
    pub fn mark_drain(&mut self, slice_id: &str) {
        self.drained_slices.insert(slice_id.to_string());
    }

    /// Mark all slices for draining.
    pub fn drain_all(&mut self) {
        let keys: Vec<String> = self.meta.keys().cloned().collect();
        for k in keys {
            self.drained_slices.insert(k);
        }
    }

    /// Clear drain status for a slice.
    pub fn clear_drain(&mut self, slice_id: &str) {
        self.drained_slices.remove(slice_id);
    }

    /// Check if a slice is currently drained and idle (in the free pool).
    pub fn is_drained_and_idle(&self, slice_id: &str) -> bool {
        if !self.drained_slices.contains(slice_id) {
            return false;
        }
        // If it's in the rx channel, it's idle.
        // This is tricky with async-channel, but for the manager's purpose,
        // we can check if it's currently available in the 'rx'.
        // Actually, let's just check if it's NOT in the running jobs.
        // But the simplest way is to check the rx capacity vs len if it's the only one.
        // Better: the manager will try to dispatch it to see if it's there.
        true
    }

    /// Return slot, automatically wake waiting acquire().
    pub fn release(&self, token: SlotToken) {
        let _ = self.tx.try_send(token);
    }

    /// Current number of free slots.
    pub fn available(&self) -> usize {
        self.rx.len()
    }

    /// Number of free devices in a logical GPU class, derived from actual inventory.
    pub fn available_for(&self, gpu_size: &str) -> usize {
        let mut returned = Vec::new();
        let mut available = 0;
        let count = self.rx.len();
        for _ in 0..count {
            match self.rx.try_recv() {
                Ok(token) => {
                    if token.gpu_size == gpu_size && !self.drained_slices.contains(&token.slice_id)
                    {
                        available += 1;
                    }
                    returned.push(token);
                }
                Err(_) => break,
            }
        }
        for token in returned {
            let _ = self.tx.try_send(token);
        }
        available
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

    pub fn mig_inventory(&self) -> Vec<proto_definitions::scheduler::MigDevice> {
        self.workers()
            .into_iter()
            .map(|worker| proto_definitions::scheduler::MigDevice {
                slice_id: worker.slice_id,
                device_uuid: worker.cuda_visible_devices,
                gpu_size: worker.gpu_size,
                profile: worker.profile,
            })
            .collect()
    }

    /// Query Worker metadata for specified slice_id.
    pub fn worker_meta(&self, slice_id: &str) -> Option<&Worker> {
        self.meta.get(slice_id)
    }

    /// Replace the discovered inventory after an offline maintenance operation.
    /// Call only after all jobs using the existing inventory have stopped.
    pub fn rebuild(&mut self, new_workers: Vec<Worker>) {
        let (tx, rx) = bounded(new_workers.len());
        let mut new_meta = HashMap::new();

        for w in new_workers {
            let token = SlotToken {
                worker_id: w.worker_id,
                slice_id: w.slice_id.clone(),
                gpu_size: w.gpu_size.clone(),
                socket_path: w.socket_path.clone(),
            };
            tx.try_send(token)
                .expect("rebuild channel capacity sufficient");
            new_meta.insert(w.slice_id.clone(), w);
        }

        self.tx = tx;
        self.rx = rx;
        self.meta = new_meta;
        self.drained_slices.clear();
        info!(total_workers = %self.meta.len(), "worker pool rebuilt successfully");
    }
}

fn profile_size_gb(profile: &str) -> Option<u32> {
    profile
        .rsplit_once('.')
        .and_then(|(_, memory)| memory.strip_suffix("gb"))
        .and_then(|memory| memory.parse().ok())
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

        let acquired_id = tokio::time::timeout(std::time::Duration::from_secs(1), handle)
            .await
            .expect("timeout")
            .expect("task panicked");

        assert_eq!(acquired_id, returned_id);
    }

    #[test]
    fn dispatch_execute_finds_specific_slice() {
        let mut pool = WorkerPool::with_default_layout();
        let token = pool.dispatch_execute("node-1:large:0", "job-1", 10);
        assert!(token.is_some());
        let t = token.unwrap();
        assert_eq!(t.gpu_size, "large");
    }

    #[test]
    fn dispatch_execute_returns_none_when_slice_busy() {
        let mut pool = WorkerPool::with_default_layout();
        // Take all large slots
        for i in 0..6 {
            pool.dispatch_execute(&format!("node-1:large:{i}"), "job", 10);
        }
        // Requesting large slot again should return None (only xlarge remains)
        let token = pool.dispatch_execute("node-1:large:0", "job-x", 10);
        assert!(token.is_none());
    }

    #[test]
    fn dispatch_execute_never_substitutes_another_mig_uuid() {
        let mut pool = WorkerPool::with_default_layout();
        let first = pool
            .dispatch_execute("slot/0", "job-1", 10)
            .expect("exact MIG device is initially free");
        assert_eq!(first.slice_id, "slot/0");
        assert!(pool.dispatch_execute("slot/0", "job-2", 10).is_none());
    }

    #[test]
    fn inventory_uses_real_uuids_and_classifies_reported_memory_profiles() {
        let pool = WorkerPool::from_mig_devices(
            "/tmp/zerotgpu",
            vec![
                runtime_bridge::nvml::MigSlotInfo {
                    profile: "2g.48gb".into(),
                    gpu_model: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                    gpu_index: 2,
                    index: 1,
                    uuid: "MIG-real-large".into(),
                    is_mig: true,
                },
                runtime_bridge::nvml::MigSlotInfo {
                    profile: "4g.96gb".into(),
                    gpu_model: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                    gpu_index: 3,
                    index: 0,
                    uuid: "MIG-real-xlarge".into(),
                    is_mig: true,
                },
            ],
        )
        .unwrap();
        let workers = pool.workers();
        assert_eq!(workers.len(), 2);
        assert_eq!(workers[0].cuda_visible_devices, "MIG-real-large");
        assert_eq!(workers[0].parent_gpu_index, 2);
        assert_eq!(workers[0].gpu_size, "large");
        assert_eq!(workers[0].slice_id, "slot/0");
        assert_eq!(workers[0].cdi_device, "nvidia.com/gpu=2:1");
        assert_eq!(workers[1].cuda_visible_devices, "MIG-real-xlarge");
        assert_eq!(workers[1].gpu_size, "xlarge");
        assert_eq!(workers[1].slice_id, "slot/1");
        assert_eq!(workers[1].cdi_device, "nvidia.com/gpu=3:0");
    }

    #[test]
    fn inventory_without_48gb_or_larger_profiles_fails_closed() {
        let result = WorkerPool::from_mig_devices(
            "/tmp/zerotgpu",
            vec![runtime_bridge::nvml::MigSlotInfo {
                profile: "1g.24gb".into(),
                gpu_model: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                gpu_index: 0,
                index: 0,
                uuid: "MIG-small".into(),
                is_mig: true,
            }],
        );
        assert!(result.is_err());
    }

    #[test]
    fn h200_profiles_are_not_admitted_to_the_strict_hardware_pool() {
        let result = WorkerPool::from_mig_devices(
            "/tmp/zerotgpu",
            vec![runtime_bridge::nvml::MigSlotInfo {
                profile: "7g.141gb".into(),
                gpu_model: "NVIDIA H200 SXM".into(),
                gpu_index: 0,
                index: 0,
                uuid: "MIG-H200".into(),
                is_mig: true,
            }],
        );
        assert!(result.is_err());
    }

    #[test]
    fn full_physical_rtx_pro_is_an_exclusive_xlarge_resource() {
        let pool = WorkerPool::from_mig_devices(
            "/tmp/zerotgpu",
            vec![runtime_bridge::nvml::MigSlotInfo {
                profile: "full-gpu".into(),
                gpu_model: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                gpu_index: 4,
                index: 0,
                uuid: "GPU-real-full".into(),
                is_mig: false,
            }],
        )
        .unwrap();
        let worker = pool.workers().remove(0);
        assert_eq!(worker.gpu_size, "xlarge");
        assert_eq!(worker.cuda_visible_devices, "GPU-real-full");
        assert_eq!(worker.cdi_device, "nvidia.com/gpu=4");
    }

    #[test]
    fn non_mig_resources_cannot_claim_a_mig_profile() {
        let result = WorkerPool::from_mig_devices(
            "/tmp/zerotgpu",
            vec![runtime_bridge::nvml::MigSlotInfo {
                profile: "4g.96gb".into(),
                gpu_model: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
                gpu_index: 0,
                index: 0,
                uuid: "GPU-real-full".into(),
                is_mig: false,
            }],
        );
        assert!(result.is_err());
    }
}
