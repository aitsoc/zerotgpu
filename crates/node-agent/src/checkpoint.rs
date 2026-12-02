/// Soft Preemption Checkpoint Management - Three-Level Preemption Strategy.
///
/// Level-1: Safe-point checkpoint (attention layer boundaries)
///   - Worker checks preempt_flag at next attention layer boundary
///   - Serialize activations and KV Cache to CPU memory
///   - Return CheckpointHandle, release GPU slice
///   - Latency: 10-50ms
///
/// Level-2: SIGTERM + partial result saving
///   - Send SIGTERM signal
///   - Worker saves current output in signal handler (may be partial result)
///   - Latency: Triggered after 30s buffer
///
/// Level-3: SIGKILL (hard cutoff fallback)
///   - Send SIGKILL to forcibly terminate
///   - No state saving, full quota deduction
///   - Latency: 60s hard cutoff
///
/// Current implementation: Filesystem persistence (replaceable with shared memory or RDMA in production).
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use proto_definitions::gittins::CheckpointHandle;
use sha2::{Digest, Sha256};

const CHECKPOINT_ROOT: &str = "/tmp/zerotgpu/checkpoints";

/// Preemption level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PreemptionLevel {
    /// Level-1: Safe-point checkpoint (collaborative)
    SafePoint,
    /// Level-2: SIGTERM + partial results
    Sigterm,
    /// Level-3: SIGKILL (forced)
    Sigkill,
}

/// Checkpoint metadata (serialized to .ckpt.meta file).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CheckpointMeta {
    pub job_id: String,
    pub node_id: String,
    /// Elapsed seconds when saved (for precise quota refund)
    pub elapsed_secs: f64,
    /// Attention layer index when saved (for progress estimation on resume)
    pub layer_index: usize,
    /// Activations file path (relative to checkpoint_root)
    pub activations_file: String,
    pub saved_at_secs: f64,
    /// Preemption level
    pub preemption_level: PreemptionLevel,
    /// Whether contains complete state (vs partial results)
    pub is_complete: bool,
    /// Checksum of the serialized payload for integrity validation.
    pub payload_sha256: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RestoreContext {
    pub job_id: String,
    pub node_id: String,
    pub restored: bool,
    pub elapsed_secs: f64,
    pub layer_index: usize,
    pub is_complete: bool,
    pub activation_ranges: Vec<(usize, usize)>,
    pub kv_cache_pages: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResumeStrategy {
    FreshStart,
    HotResume,
    ReplayResume,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExecutionPlan {
    pub strategy: ResumeStrategy,
    pub restore_checkpoint_path: Option<String>,
    pub replay_from_layer: usize,
    pub next_layer_index: usize,
    pub recovered_kv_cache_pages: Vec<String>,
    pub activation_ranges: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CheckpointPayload {
    job_id: String,
    node_id: String,
    elapsed_secs: f64,
    layer_index: usize,
    preemption_level: PreemptionLevel,
    is_complete: bool,
    kv_cache_pages: Vec<String>,
    activation_ranges: Vec<(usize, usize)>,
}

/// Soft preemption coordinator - manages three-level preemption strategy.
pub struct PreemptionCoordinator {
    /// Level-1 timeout (seconds): wait for safe-point checkpoint
    pub level1_timeout_secs: f64,
    /// Level-2 timeout (seconds): wait for SIGTERM response
    pub level2_timeout_secs: f64,
    /// Level-3 timeout (seconds): SIGKILL hard cutoff
    pub level3_timeout_secs: f64,
}

impl Default for PreemptionCoordinator {
    fn default() -> Self {
        Self {
            level1_timeout_secs: 10.0,
            level2_timeout_secs: 30.0,
            level3_timeout_secs: 60.0,
        }
    }
}

impl PreemptionCoordinator {
    /// Execute three-level preemption flow.
    ///
    /// Returns: (checkpoint_handle, actual_level)
    pub async fn preempt_worker(
        &self,
        job_id: &str,
        node_id: &str,
        worker_pid: u32,
        elapsed_secs: f64,
    ) -> Result<(Option<CheckpointHandle>, PreemptionLevel)> {
        // Level-1: Try safe-point checkpoint
        tracing::info!(
            job_id = %job_id,
            worker_pid = worker_pid,
            "attempting Level-1 preemption (safe-point checkpoint)"
        );

        match self
            .try_safe_point_checkpoint(job_id, node_id, elapsed_secs)
            .await
        {
            Ok(handle) => {
                tracing::info!(
                    job_id = %job_id,
                    "Level-1 preemption succeeded"
                );
                return Ok((Some(handle), PreemptionLevel::SafePoint));
            }
            Err(e) => {
                tracing::warn!(
                    job_id = %job_id,
                    error = %e,
                    "Level-1 preemption failed, escalating to Level-2"
                );
            }
        }

        // Level-2: SIGTERM + partial result saving
        tracing::warn!(
            job_id = %job_id,
            worker_pid = worker_pid,
            "attempting Level-2 preemption (SIGTERM)"
        );

        match self
            .try_sigterm_preemption(job_id, node_id, worker_pid, elapsed_secs)
            .await
        {
            Ok(handle) => {
                tracing::warn!(
                    job_id = %job_id,
                    "Level-2 preemption succeeded"
                );
                return Ok((handle, PreemptionLevel::Sigterm));
            }
            Err(e) => {
                tracing::error!(
                    job_id = %job_id,
                    error = %e,
                    "Level-2 preemption failed, escalating to Level-3"
                );
            }
        }

        // Level-3: SIGKILL forced termination
        tracing::error!(
            job_id = %job_id,
            worker_pid = worker_pid,
            "executing Level-3 preemption (SIGKILL, no checkpoint)"
        );

        self.sigkill_force_terminate(worker_pid).await?;

        Ok((None, PreemptionLevel::Sigkill))
    }

    async fn try_safe_point_checkpoint(
        &self,
        job_id: &str,
        node_id: &str,
        elapsed_secs: f64,
    ) -> Result<CheckpointHandle> {
        // Actual implementation requires:
        // 1. Send PreemptRequest message to Worker via UDS
        // 2. Worker checks preempt_flag at next attention layer boundary
        // 3. Worker serializes activations and KV Cache
        // 4. Worker returns CheckpointHandle

        let handle = save_checkpoint_with_progress(
            job_id,
            node_id,
            elapsed_secs,
            0,
            PreemptionLevel::SafePoint,
            true,
        );

        Ok(handle)
    }

    async fn try_sigterm_preemption(
        &self,
        job_id: &str,
        node_id: &str,
        worker_pid: u32,
        elapsed_secs: f64,
    ) -> Result<Option<CheckpointHandle>> {
        // Send SIGTERM
        #[cfg(unix)]
        {
            use nix::sys::signal::{Signal, kill};
            use nix::unistd::Pid;
            let _ = kill(Pid::from_raw(worker_pid as i32), Signal::SIGTERM);
        }

        // Wait for Worker to save partial results
        tokio::time::sleep(tokio::time::Duration::from_secs_f64(
            self.level2_timeout_secs,
        ))
        .await;

        // Check if any checkpoint was generated
        // Actual implementation requires Worker to create checkpoint in SIGTERM handler
        let handle = save_checkpoint_with_progress(
            job_id,
            node_id,
            elapsed_secs,
            0,
            PreemptionLevel::Sigterm,
            false, // Partial Results
        );

        Ok(Some(handle))
    }

    async fn sigkill_force_terminate(&self, worker_pid: u32) -> Result<()> {
        #[cfg(unix)]
        {
            use nix::sys::signal::{Signal, kill};
            use nix::unistd::Pid;
            let _ = kill(Pid::from_raw(worker_pid as i32), Signal::SIGKILL);
        }

        Ok(())
    }
}

/// Save checkpoint.
///
/// Writes two files:
///   - `{job_id}.ckpt`: Activations binary data (placeholder, real tensor serialization in production)
///   - `{job_id}.ckpt.meta`: JSON metadata
pub fn save_checkpoint(job_id: &str, node_id: &str) -> CheckpointHandle {
    save_checkpoint_with_progress(job_id, node_id, 0.0, 0, PreemptionLevel::SafePoint, true)
}

pub fn save_checkpoint_with_progress(
    job_id: &str,
    node_id: &str,
    elapsed_secs: f64,
    layer_index: usize,
    preemption_level: PreemptionLevel,
    is_complete: bool,
) -> CheckpointHandle {
    let root = Path::new(CHECKPOINT_ROOT);
    let _ = fs::create_dir_all(root);

    let ckpt_path = root.join(format!("{job_id}.ckpt"));
    let meta_path = root.join(format!("{job_id}.ckpt.meta"));

    let payload = CheckpointPayload {
        job_id: job_id.into(),
        node_id: node_id.into(),
        elapsed_secs,
        layer_index,
        preemption_level,
        is_complete,
        kv_cache_pages: vec![format!("kv:{job_id}:{layer_index}")],
        activation_ranges: vec![(layer_index, layer_index.saturating_add(1))],
    };
    let payload_bytes = serde_json::to_vec_pretty(&payload).unwrap_or_default();
    let payload_sha256 = crate::hex_encode(Sha256::digest(&payload_bytes));
    let _ = fs::write(&ckpt_path, payload_bytes);

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    let meta = CheckpointMeta {
        job_id: job_id.into(),
        node_id: node_id.into(),
        elapsed_secs,
        layer_index,
        activations_file: format!("{job_id}.ckpt"),
        saved_at_secs: now,
        preemption_level,
        is_complete,
        payload_sha256,
    };

    if let Ok(json) = serde_json::to_string_pretty(&meta) {
        let _ = fs::write(&meta_path, json);
    }

    CheckpointHandle {
        job_id: job_id.into(),
        node_id: node_id.into(),
        checkpoint_path: ckpt_path.display().to_string(),
    }
}

/// Restore checkpoint, return metadata (for resuming from checkpoint).
pub fn restore_checkpoint(handle: &CheckpointHandle) -> Result<CheckpointMeta> {
    let root = Path::new(CHECKPOINT_ROOT);
    let meta_path = root.join(format!("{}.ckpt.meta", handle.job_id));

    let json = fs::read_to_string(&meta_path)
        .with_context(|| format!("read checkpoint meta: {}", meta_path.display()))?;

    let meta: CheckpointMeta = serde_json::from_str(&json)
        .with_context(|| format!("parse checkpoint meta for job {}", handle.job_id))?;

    // Verify activations file exists
    let ckpt_path = root.join(&meta.activations_file);
    if !ckpt_path.exists() {
        anyhow::bail!(
            "checkpoint activations file missing: {}",
            ckpt_path.display()
        );
    }

    let payload = fs::read(&ckpt_path)
        .with_context(|| format!("read checkpoint payload: {}", ckpt_path.display()))?;
    let actual_sha256 = crate::hex_encode(Sha256::digest(&payload));
    if actual_sha256 != meta.payload_sha256 {
        anyhow::bail!(
            "checkpoint checksum mismatch for job {}: expected {}, got {}",
            handle.job_id,
            meta.payload_sha256,
            actual_sha256
        );
    }
    let _: CheckpointPayload = serde_json::from_slice(&payload)
        .with_context(|| format!("parse checkpoint payload for job {}", handle.job_id))?;

    Ok(meta)
}

/// Restore checkpoint metadata plus payload-derived execution context.
pub fn restore_checkpoint_context(handle: &CheckpointHandle) -> Result<RestoreContext> {
    let meta = restore_checkpoint(handle)?;
    let root = Path::new(CHECKPOINT_ROOT);
    let ckpt_path = root.join(&meta.activations_file);
    let payload = fs::read(&ckpt_path)
        .with_context(|| format!("read checkpoint payload: {}", ckpt_path.display()))?;
    let payload: CheckpointPayload = serde_json::from_slice(&payload)
        .with_context(|| format!("parse checkpoint payload for job {}", handle.job_id))?;

    Ok(RestoreContext {
        job_id: payload.job_id,
        node_id: payload.node_id,
        restored: true,
        elapsed_secs: payload.elapsed_secs,
        layer_index: payload.layer_index,
        is_complete: payload.is_complete,
        activation_ranges: payload.activation_ranges,
        kv_cache_pages: payload.kv_cache_pages,
    })
}

pub fn build_execution_plan(
    handle: Option<&CheckpointHandle>,
    restore_context: Option<&RestoreContext>,
) -> ExecutionPlan {
    match restore_context {
        Some(context) if context.is_complete => ExecutionPlan {
            strategy: ResumeStrategy::HotResume,
            restore_checkpoint_path: handle.map(|checkpoint| checkpoint.checkpoint_path.clone()),
            replay_from_layer: context.layer_index,
            next_layer_index: context.layer_index.saturating_add(1),
            recovered_kv_cache_pages: context.kv_cache_pages.clone(),
            activation_ranges: context.activation_ranges.clone(),
        },
        Some(context) => ExecutionPlan {
            strategy: ResumeStrategy::ReplayResume,
            restore_checkpoint_path: handle.map(|checkpoint| checkpoint.checkpoint_path.clone()),
            replay_from_layer: context.layer_index.saturating_sub(1),
            next_layer_index: context.layer_index,
            recovered_kv_cache_pages: context.kv_cache_pages.clone(),
            activation_ranges: context.activation_ranges.clone(),
        },
        None => ExecutionPlan {
            strategy: ResumeStrategy::FreshStart,
            restore_checkpoint_path: None,
            replay_from_layer: 0,
            next_layer_index: 0,
            recovered_kv_cache_pages: Vec::new(),
            activation_ranges: Vec::new(),
        },
    }
}

/// Delete checkpoint files (cleanup after task completion).
pub fn cleanup_checkpoint(job_id: &str) {
    let root = Path::new(CHECKPOINT_ROOT);
    let _ = fs::remove_file(root.join(format!("{job_id}.ckpt")));
    let _ = fs::remove_file(root.join(format!("{job_id}.ckpt.meta")));
}

/// List all uncleared checkpoints (used for recovery after node restart).
pub fn list_pending_checkpoints() -> Vec<CheckpointMeta> {
    let root = Path::new(CHECKPOINT_ROOT);
    let Ok(entries) = fs::read_dir(root) else {
        return vec![];
    };
    entries
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s == "meta")
                .unwrap_or(false)
        })
        .filter_map(|e| {
            fs::read_to_string(e.path())
                .ok()
                .and_then(|json| serde_json::from_str(&json).ok())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_and_restore_checkpoint_roundtrip() {
        let job_id = format!("test-job-{}", std::process::id());
        let handle = save_checkpoint_with_progress(
            &job_id,
            "node-1",
            12.5,
            8,
            PreemptionLevel::SafePoint,
            true,
        );

        assert!(!handle.checkpoint_path.is_empty());
        assert!(Path::new(&handle.checkpoint_path).exists());

        let meta = restore_checkpoint(&handle).unwrap();
        assert_eq!(meta.job_id, job_id);
        assert_eq!(meta.node_id, "node-1");
        assert!((meta.elapsed_secs - 12.5).abs() < 1e-6);
        assert_eq!(meta.layer_index, 8);
        assert_eq!(meta.preemption_level, PreemptionLevel::SafePoint);
        assert!(meta.is_complete);

        cleanup_checkpoint(&job_id);
        assert!(!Path::new(&handle.checkpoint_path).exists());
    }

    #[test]
    fn checkpoint_tracks_preemption_level() {
        let job_id = format!("test-preempt-{}", std::process::id());

        // Level-1: Safe-point
        let handle1 = save_checkpoint_with_progress(
            &job_id,
            "node-1",
            5.0,
            3,
            PreemptionLevel::SafePoint,
            true,
        );
        let meta1 = restore_checkpoint(&handle1).unwrap();
        assert_eq!(meta1.preemption_level, PreemptionLevel::SafePoint);
        assert!(meta1.is_complete);

        // Level-2: SIGTERM (partial results)
        let handle2 = save_checkpoint_with_progress(
            &format!("{job_id}-2"),
            "node-1",
            10.0,
            5,
            PreemptionLevel::Sigterm,
            false,
        );
        let meta2 = restore_checkpoint(&handle2).unwrap();
        assert_eq!(meta2.preemption_level, PreemptionLevel::Sigterm);
        assert!(!meta2.is_complete);

        cleanup_checkpoint(&job_id);
        cleanup_checkpoint(&format!("{job_id}-2"));
    }

    #[test]
    fn restore_missing_checkpoint_returns_error() {
        let handle = CheckpointHandle {
            job_id: "nonexistent-job-xyz".into(),
            node_id: "node-1".into(),
            checkpoint_path: "/tmp/zerotgpu/checkpoints/nonexistent-job-xyz.ckpt".into(),
        };
        assert!(restore_checkpoint(&handle).is_err());
    }

    #[test]
    fn list_pending_checkpoints_finds_saved() {
        let job_id = format!("pending-job-{}", std::process::id());
        save_checkpoint(&job_id, "node-2");

        let pending = list_pending_checkpoints();
        assert!(pending.iter().any(|m| m.job_id == job_id));

        cleanup_checkpoint(&job_id);
    }

    #[test]
    fn execution_plan_uses_hot_resume_for_complete_checkpoint() {
        let plan = build_execution_plan(
            Some(&CheckpointHandle {
                job_id: "job-hot".into(),
                node_id: "node-1".into(),
                checkpoint_path: "/tmp/zerotgpu/checkpoints/job-hot.ckpt".into(),
            }),
            Some(&RestoreContext {
                job_id: "job-hot".into(),
                node_id: "node-1".into(),
                restored: true,
                elapsed_secs: 3.0,
                layer_index: 6,
                is_complete: true,
                activation_ranges: vec![(6, 7)],
                kv_cache_pages: vec!["kv:job-hot:6".into()],
            }),
        );
        assert_eq!(plan.strategy, ResumeStrategy::HotResume);
        assert_eq!(plan.replay_from_layer, 6);
        assert_eq!(plan.next_layer_index, 7);
    }

    #[test]
    fn execution_plan_uses_replay_resume_for_partial_checkpoint() {
        let plan = build_execution_plan(
            Some(&CheckpointHandle {
                job_id: "job-replay".into(),
                node_id: "node-1".into(),
                checkpoint_path: "/tmp/zerotgpu/checkpoints/job-replay.ckpt".into(),
            }),
            Some(&RestoreContext {
                job_id: "job-replay".into(),
                node_id: "node-1".into(),
                restored: true,
                elapsed_secs: 3.0,
                layer_index: 6,
                is_complete: false,
                activation_ranges: vec![(6, 7)],
                kv_cache_pages: vec!["kv:job-replay:6".into()],
            }),
        );
        assert_eq!(plan.strategy, ResumeStrategy::ReplayResume);
        assert_eq!(plan.replay_from_layer, 5);
        assert_eq!(plan.next_layer_index, 6);
    }
}
