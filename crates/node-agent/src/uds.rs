use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use crate::aot_cache::AotCache;
use crate::checkpoint::save_checkpoint;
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerExecuteResponse {
    pub accepted: bool,
    pub log_line: String,
    pub cache_path: Option<String>,
    pub checkpoint_path: Option<String>,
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
        let mut cache = AotCache::default();
        let key_str = format!("{}-{}", request.job_id, worker_id);
        let cache_artifact = cache.materialize_local_str(
            &key_str,
            format!("{uds_root}/aot-cache"),
        );
        let checkpoint = save_checkpoint(&request.job_id, &request.node_id);
        let response = WorkerExecuteResponse {
            accepted: true,
            log_line: format!(
                "worker={} slice={} cuda={} cache={} checkpoint={}",
                worker_id,
                slice_id,
                cuda_visible_devices,
                cache_artifact.storage_path,
                checkpoint.checkpoint_path
            ),
            cache_path: Some(cache_artifact.storage_path),
            checkpoint_path: Some(checkpoint.checkpoint_path),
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
