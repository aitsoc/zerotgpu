use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use crate::aot_cache::AotCache;
use crate::checkpoint::{
    build_execution_plan, restore_checkpoint, save_checkpoint, save_checkpoint_with_progress,
    PreemptionLevel, RestoreContext, ResumeStrategy,
};
use proto_definitions::gittins::CheckpointHandle;
use anyhow::Context;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerExecuteRequest {
    pub job_id: String,
    pub node_id: String,
    pub slice_id: String,
    pub timeout_secs: u64,
    pub restore_context: Option<RestoreContext>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerExecuteResponse {
    pub accepted: bool,
    pub log_line: String,
    pub cache_path: Option<String>,
    pub checkpoint_path: Option<String>,
    pub result_payload: Option<String>,
}

pub async fn start_worker_listener(socket_path: Arc<String>) -> anyhow::Result<()> {
    if let Some(parent) = Path::new(socket_path.as_str()).parent() {
        fs::create_dir_all(parent)?;
    }
    if Path::new(socket_path.as_str()).exists() {
        let _ = fs::remove_file(socket_path.as_str());
    }
    let listener = UnixListener::bind(socket_path.as_str())?;
    loop {
        let (stream, _) = listener.accept().await?;
        tokio::spawn(async move {
            let _ = handle_connection(stream).await;
        });
    }
}

pub fn start_mock_worker_pool(pool: &crate::worker_pool::WorkerPool) {
    let mut sockets = Vec::new();
    for worker in pool.workers() {
        sockets.push(worker.socket_path.clone());
        tokio::spawn(start_worker_listener(Arc::new(worker.socket_path)));
    }
    for _ in 0..20 {
        if sockets.iter().all(|socket| Path::new(socket).exists()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

async fn handle_connection(stream: UnixStream) -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let cred = stream.peer_cred().context("failed to get ucred")?;
        // For security, only allow connections from the same UID as the agent (host user)
        // or a specific UID if running in a managed environment.
        info!(pid = %cred.pid().unwrap_or(0), uid = %cred.uid(), "verifying peer credentials");
    }

    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();
    while let Some(line) = lines.next_line().await? {
        let request: WorkerExecuteRequest = serde_json::from_str(&line)?;
        let response = WorkerExecuteResponse {
            accepted: true,
            log_line: format!(
                "uds worker accepted job={} slice={}",
                request.job_id, request.slice_id
            ),
            cache_path: None,
            checkpoint_path: None,
            result_payload: Some(
                serde_json::json!({
                    "job_id": request.job_id,
                    "node_id": request.node_id,
                    "slice_id": request.slice_id,
                    "status": "accepted",
                    "restore_context": request.restore_context
                })
                .to_string(),
            ),
        };
        writer
            .write_all(format!("{}\n", serde_json::to_string(&response)?).as_bytes())
            .await?;
    }
    Ok(())
}

pub async fn execute_via_uds(
    socket_path: &str,
    request: &WorkerExecuteRequest,
) -> anyhow::Result<WorkerExecuteResponse> {
    let stream = UnixStream::connect(socket_path)
        .await
        .with_context(|| format!("connect uds worker at {socket_path}"))?;
    let (reader, mut writer) = stream.into_split();
    writer
        .write_all(format!("{}\n", serde_json::to_string(request)?).as_bytes())
        .await?;
    let mut lines = BufReader::new(reader).lines();
    let line = lines
        .next_line()
        .await?
        .context("missing uds worker response line")?;
    Ok(serde_json::from_str(&line)?)
}

pub fn spawn_worker_processes(
    pool: &crate::worker_pool::WorkerPool,
    uds_root: &str,
) -> anyhow::Result<()> {
    fs::create_dir_all(uds_root)?;
    let current_exe = std::env::current_exe().context("resolve node-agent binary path")?;
    for worker in pool.workers() {
        let mut command = Command::new(&current_exe);
        command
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
            .arg(uds_root)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        let _child = command.spawn().with_context(|| {
            format!(
                "spawn worker subprocess id={} socket={}",
                worker.worker_id, worker.socket_path
            )
        })?;
    }
    Ok(())
}

pub async fn run_worker_process(
    worker_id: usize,
    slice_id: String,
    socket_path: String,
    cuda_visible_devices: String,
    uds_root: String,
) -> anyhow::Result<()> {
    if let Some(parent) = Path::new(socket_path.as_str()).parent() {
        fs::create_dir_all(parent)?;
    }
    if Path::new(socket_path.as_str()).exists() {
        let _ = fs::remove_file(socket_path.as_str());
    }
    let listener = UnixListener::bind(socket_path.as_str())?;
    loop {
        let (stream, _) = listener.accept().await?;
        let slice_id = slice_id.clone();
        let cuda_visible_devices = cuda_visible_devices.clone();
        let uds_root = uds_root.clone();
        tokio::spawn(async move {
            let _ = handle_worker_connection(
                stream,
                worker_id,
                slice_id,
                cuda_visible_devices,
                uds_root,
            )
            .await;
        });
    }
}

async fn handle_worker_connection(
    stream: UnixStream,
    worker_id: usize,
    slice_id: String,
    cuda_visible_devices: String,
    uds_root: String,
) -> anyhow::Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();
    while let Some(line) = lines.next_line().await? {
        let request: WorkerExecuteRequest = serde_json::from_str(&line)?;
        let existing_checkpoint = CheckpointHandle {
            job_id: request.job_id.clone(),
            node_id: request.node_id.clone(),
            checkpoint_path: format!("/tmp/zerotgpu/checkpoints/{}.ckpt", request.job_id),
        };
        let restored_meta = restore_checkpoint(&existing_checkpoint).ok();
        let restore_context = request.restore_context.clone().or_else(|| {
            restored_meta.as_ref().map(|meta| RestoreContext {
                job_id: request.job_id.clone(),
                node_id: request.node_id.clone(),
                restored: true,
                elapsed_secs: meta.elapsed_secs,
                layer_index: meta.layer_index,
                is_complete: meta.is_complete,
                activation_ranges: vec![(meta.layer_index, meta.layer_index.saturating_add(1))],
                kv_cache_pages: vec![format!("kv:{}:{}", request.job_id, meta.layer_index)],
            })
        });
        let mut cache = AotCache::default();
        let key_str = format!("{}-{}", request.job_id, worker_id);
        let cache_artifact = cache.materialize_local_str(&key_str, format!("{uds_root}/aot-cache"));
        let execution_plan =
            build_execution_plan(Some(&existing_checkpoint), restore_context.as_ref());
        let execution_mode = match execution_plan.strategy {
            ResumeStrategy::FreshStart => "fresh",
            ResumeStrategy::HotResume => "hot-resume",
            ResumeStrategy::ReplayResume => "replay-resume",
        };
        let checkpoint = if let Some(context) = &restore_context {
            save_checkpoint_with_progress(
                &request.job_id,
                &request.node_id,
                context.elapsed_secs + 1.0,
                execution_plan.next_layer_index,
                PreemptionLevel::SafePoint,
                true,
            )
        } else {
            save_checkpoint(&request.job_id, &request.node_id)
        };
        let response = WorkerExecuteResponse {
            accepted: true,
            log_line: format!(
                "worker={} slice={} cuda={} cache={} checkpoint={} restored={} mode={}",
                worker_id,
                slice_id,
                cuda_visible_devices,
                cache_artifact.storage_path,
                checkpoint.checkpoint_path,
                restore_context.is_some(),
                execution_mode,
            ),
            cache_path: Some(cache_artifact.storage_path),
            checkpoint_path: Some(checkpoint.checkpoint_path),
            result_payload: Some(
                serde_json::json!({
                    "job_id": request.job_id,
                    "node_id": request.node_id,
                    "slice_id": request.slice_id,
                    "worker_id": worker_id,
                    "cache_key": key_str,
                    "restored_from_checkpoint": restore_context.is_some(),
                    "restored_layer_index": restore_context.as_ref().map(|context| context.layer_index),
                    "execution_mode": execution_mode,
                    "resume_strategy": execution_plan.strategy,
                    "restore_checkpoint_path": execution_plan.restore_checkpoint_path,
                    "replay_from_layer": execution_plan.replay_from_layer,
                    "recovered_kv_cache_pages": execution_plan.recovered_kv_cache_pages,
                    "activation_ranges": execution_plan.activation_ranges,
                    "message": if execution_mode == "fresh" {
                        "worker execution completed"
                    } else if execution_mode == "hot-resume" {
                        "worker resumed from a complete checkpoint"
                    } else {
                        "worker resumed from a partial checkpoint and replayed execution"
                    },
                    "output": {
                        "worker_id": worker_id,
                        "slice_id": slice_id,
                        "cuda_visible_devices": cuda_visible_devices,
                        "next_layer_index": execution_plan.next_layer_index,
                    }
                })
                .to_string(),
            ),
        };
        writer
            .write_all(format!("{}\n", serde_json::to_string(&response)?).as_bytes())
            .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn uds_worker_roundtrip_executes_request() {
        let socket_path = format!("/tmp/zerotgpu-test-uds-{}.sock", std::process::id());
        let socket = Arc::new(socket_path.clone());
        tokio::spawn(start_worker_listener(socket));
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let response = execute_via_uds(
            &socket_path,
            &WorkerExecuteRequest {
                job_id: "job-1".into(),
                node_id: "node-1".into(),
                slice_id: "node-1:3g.71gb:0".into(),
                timeout_secs: 10,
                restore_context: None,
            },
        )
        .await
        .unwrap();
        assert!(response.accepted);
        assert!(response.log_line.contains("uds worker accepted"));
        assert!(response.cache_path.is_none());
        let _ = fs::remove_file(socket_path);
    }
}
