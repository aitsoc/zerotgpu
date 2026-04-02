use anyhow::{Context, Result};
use std::collections::HashMap;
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
}

pub struct PodmanRuntime;

impl PodmanRuntime {
    pub async fn run_task(config: ContainerConfig) -> Result<tokio::process::Child> {
        if std::env::var("MOCK_PODMAN").is_ok() {
            let child = tokio::process::Command::new("true")
                .spawn()?;
            return Ok(child);
        }

        let mut cmd = Command::new("podman");
        cmd.arg("run")
            .arg("--name")
            .arg(format!("zerotgpu-{}", config.job_id))
            .arg("--rm") // Automatically remove container on exit
            .arg("--label").arg("managed-by=zerotgpu")
            .arg("--label").arg(format!("job-id={}", config.job_id))
            // Security: No network access by default
            .arg("--network").arg("none")
            // Security: No new privileges
            .arg("--security-opt").arg("no-new-privileges")
            // Security: Run as current user (rootless podman)
            .arg("--userns").arg("keep-id");

        // GPU mapping via nvidia-container-toolkit (assuming it's configured for podman)
        // Note: podman uses --device or --gpus depending on the version/hook
        if !config.gpu_devices.is_empty() {
            cmd.arg("--env").arg(format!("NVIDIA_VISIBLE_DEVICES={}", config.gpu_devices));
            cmd.arg("--env").arg("NVIDIA_DRIVER_CAPABILITIES=compute,utility");
        }

        // Mount the UDS socket
        cmd.arg("-v").arg(format!("{}:{}", config.socket_path_host, config.socket_path_container));

        // Inject environment variables
        for (k, v) in config.env_vars {
            cmd.arg("--env").arg(format!("{}={}", k, v));
        }

        // Inject secrets (as env vars for now, but could be files)
        for (k, v) in config.secrets {
            cmd.arg("--env").arg(format!("{}={}", k, v));
        }

        // Set memory limits (example: 4GB)
        cmd.arg("--memory").arg("4g");

        // Image and Command
        // We assume the image has an entrypoint that communicates via the UDS socket
        cmd.arg(&config.image_ref);

        info!(job_id = %config.job_id, "spawning podman container");
        
        let child = cmd.spawn().with_context(|| format!("failed to spawn podman for job {}", config.job_id))?;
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
