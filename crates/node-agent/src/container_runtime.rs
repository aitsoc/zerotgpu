use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::process::Command;
use tracing::info;

#[derive(Debug, Clone)]
pub struct ContainerConfig {
    pub job_id: String,
    pub image_ref: String,
    pub slice_id: String,
    pub gpu_devices: String,
    pub env_vars: HashMap<String, String>,
    pub secrets: HashMap<String, String>,
    pub socket_path_host: String,
    pub socket_path_container: String,
    pub timeout_secs: u64,
    pub worker_command: Option<Vec<String>>,
    pub restore_strategy: Option<String>,
    pub restore_checkpoint_path: Option<String>,
    pub replay_from_layer: Option<usize>,
    pub restore_manifest: Option<String>,
}

pub struct PodmanRuntime;

impl PodmanRuntime {
    pub async fn run_task(config: ContainerConfig) -> Result<tokio::process::Child> {
        if std::env::var("MOCK_PODMAN").is_ok() {
            let child = tokio::process::Command::new("true").spawn()?;
            return Ok(child);
        }

        let mut cmd = Command::new("podman");
        cmd.arg("run")
            .arg("--name")
            .arg(format!("zerotgpu-{}", config.job_id))
            .arg("--rm") // Automatically remove container on exit
            .arg("--label")
            .arg("managed-by=zerotgpu")
            .arg("--label")
            .arg(format!("job-id={}", config.job_id))
            // Security: No network access by default
            .arg("--network")
            .arg("none")
            // Security: No new privileges
            .arg("--security-opt")
            .arg("no-new-privileges")
            // Security: Run as current user (rootless podman)
            .arg("--userns")
            .arg("keep-id");

        // GPU mapping via nvidia-container-toolkit (assuming it's configured for podman)
        // Note: podman uses --device or --gpus depending on the version/hook
        if !config.gpu_devices.is_empty() {
            cmd.arg("--env")
                .arg(format!("NVIDIA_VISIBLE_DEVICES={}", config.gpu_devices));
            cmd.arg("--env")
                .arg("NVIDIA_DRIVER_CAPABILITIES=compute,utility");
        }

        // Mount the UDS socket
        cmd.arg("-v").arg(format!(
            "{}:{}",
            config.socket_path_host, config.socket_path_container
        ));

        // Inject environment variables
        for (k, v) in config.env_vars {
            cmd.arg("--env").arg(format!("{}={}", k, v));
        }

        cmd.arg("--env")
            .arg(format!("ZEROTGPU_SOCKET_PATH={}", config.socket_path_container));
        cmd.arg("--env")
            .arg(format!("ZEROTGPU_JOB_ID={}", config.job_id));
        cmd.arg("--env")
            .arg(format!("ZEROTGPU_SLICE_ID={}", config.slice_id));
        cmd.arg("--env")
            .arg(format!("ZEROTGPU_TIMEOUT_SECS={}", config.timeout_secs));
        if let Some(strategy) = &config.restore_strategy {
            cmd.arg("--env")
                .arg(format!("ZEROTGPU_RESTORE_STRATEGY={strategy}"));
        }
        if let Some(layer) = config.replay_from_layer {
            cmd.arg("--env")
                .arg(format!("ZEROTGPU_REPLAY_FROM_LAYER={layer}"));
        }

        if let Some(path) = &config.restore_checkpoint_path {
            let container_path = format!(
                "/tmp/zerotgpu/checkpoints/{}",
                PathBuf::from(path)
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or("restore.ckpt")
            );
            cmd.arg("-v").arg(format!("{path}:{container_path}:ro"));
            cmd.arg("--env")
                .arg(format!("ZEROTGPU_RESTORE_CHECKPOINT_PATH={container_path}"));
        }

        if let Some(manifest) = &config.restore_manifest {
            let container_path = format!(
                "/tmp/zerotgpu/runtime/{}",
                PathBuf::from(manifest)
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or("restore-plan.json")
            );
            cmd.arg("-v").arg(format!("{manifest}:{container_path}:ro"));
            cmd.arg("--env")
                .arg(format!("ZEROTGPU_RESTORE_MANIFEST={container_path}"));
        }

        // Inject secrets as env vars and mounted files so runtimes have an explicit contract.
        let mut secret_mounts: Vec<PathBuf> = Vec::new();
        for (k, v) in config.secrets {
            cmd.arg("--env").arg(format!("{}={}", k, v));
            let secret_dir = PathBuf::from(format!("/tmp/zerotgpu/secrets/{}", config.job_id));
            std::fs::create_dir_all(&secret_dir)
                .with_context(|| format!("create secret dir for job {}", config.job_id))?;
            let secret_file = secret_dir.join(&k);
            std::fs::write(&secret_file, &v)
                .with_context(|| format!("write secret file {}", secret_file.display()))?;
            secret_mounts.push(secret_file);
        }
        for path in &secret_mounts {
            if let Some(name) = path.file_name().and_then(|value| value.to_str()) {
                cmd.arg("-v").arg(format!(
                    "{}:/run/secrets/{}:ro",
                    path.display(),
                    name
                ));
            }
        }

        // Set memory limits (example: 4GB)
        cmd.arg("--memory").arg("4g");

        cmd.arg(&config.image_ref);
        if let Some(worker_command) = config.worker_command {
            for arg in worker_command {
                cmd.arg(arg);
            }
        }

        info!(job_id = %config.job_id, "spawning podman container");

        let child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn podman for job {}", config.job_id))?;
        Ok(child)
    }

    pub async fn pull_image(image_ref: &str) -> Result<()> {
        if std::env::var("MOCK_PODMAN").is_ok() {
            return Ok(());
        }
        info!(image = %image_ref, "pulling image");
        let status = Command::new("podman")
            .arg("pull")
            .arg(image_ref)
            .status()
            .await
            .with_context(|| format!("failed to pull image {}", image_ref))?;

        if status.success() {
            Ok(())
        } else {
            anyhow::bail!("podman pull failed for {}", image_ref)
        }
    }
}
