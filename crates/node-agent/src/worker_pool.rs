use std::collections::HashMap;

use proto_definitions::scheduler::ScheduleCommand;

#[derive(Debug, Clone)]
pub struct Worker {
    pub worker_id: usize,
    pub slice_id: String,
    pub cuda_visible_devices: String,
    pub socket_path: String,
    pub busy: bool,
}

#[derive(Default)]
pub struct WorkerPool {
    workers: HashMap<String, Worker>,
}

impl WorkerPool {
    pub fn with_default_layout() -> Self {
        Self::with_uds_root("/tmp/zerotgpu")
    }

    pub fn with_uds_root(uds_root: &str) -> Self {
        let mut workers = HashMap::new();
        for idx in 0..6 {
            let slice_id = format!("3g.71gb:{idx}");
            workers.insert(
                slice_id.clone(),
                Worker {
                    worker_id: idx,
                    slice_id,
                    cuda_visible_devices: format!("MIG-GPU-0/{idx}/0"),
                    socket_path: format!("{uds_root}/worker-{idx}.sock"),
                    busy: false,
                },
            );
        }
        workers.insert(
            "7g.141gb:0".into(),
            Worker {
                worker_id: 6,
                slice_id: "7g.141gb:0".into(),
                cuda_visible_devices: "MIG-GPU-0/6/0".into(),
                socket_path: format!("{uds_root}/worker-6.sock"),
                busy: false,
            },
        );
        Self { workers }
    }

    pub fn dispatch(&mut self, command: &ScheduleCommand) -> Option<Worker> {
        let key = command
            .slice_id
            .split(':')
            .skip(1)
            .collect::<Vec<_>>()
            .join(":");
        let worker = self.workers.get_mut(&key)?;
        if worker.busy {
            return None;
        }
        worker.busy = true;
        Some(worker.clone())
    }

    pub fn dispatch_execute(
        &mut self,
        slice_id: &str,
        job_id: &str,
        timeout_secs: u64,
    ) -> Option<Worker> {
        let command = ScheduleCommand {
            job_id: job_id.into(),
            node_id: String::new(),
            slice_id: slice_id.into(),
            timeout_secs,
        };
        self.dispatch(&command)
    }

    pub fn release(&mut self, slice_id: &str) {
        if let Some(worker) = self.workers.get_mut(slice_id) {
            worker.busy = false;
        }
    }

    pub fn available(&self) -> usize {
        self.workers.values().filter(|w| !w.busy).count()
    }

    pub fn total_workers(&self) -> usize {
        self.workers.len()
    }

    pub fn running_jobs(&self) -> usize {
        self.workers.values().filter(|w| w.busy).count()
    }

    pub fn workers(&self) -> Vec<Worker> {
        let mut workers: Vec<_> = self.workers.values().cloned().collect();
        workers.sort_by_key(|worker| worker.worker_id);
        workers
    }
}
