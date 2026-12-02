use anyhow::Result;
use std::time::Duration;
use tokio::process::Command;
use tracing::{info, warn};

pub struct Reaper {
    interval: Duration,
}

impl Reaper {
    pub fn new(interval: Duration) -> Self {
        Self { interval }
    }

    pub async fn run_forever(&self) {
        let mut ticker = tokio::time::interval(self.interval);
        loop {
            ticker.tick().await;
            if let Err(e) = self.reap_orphans().await {
                warn!(error = %e, "reap failed");
            }
        }
    }

    pub async fn reap_orphans(&self) -> Result<()> {
        // Find all containers with label managed-by=zerotgpu
        let output = Command::new("podman")
            .arg("ps")
            .arg("-a")
            .arg("--filter")
            .arg("label=managed-by=zerotgpu")
            .arg("--filter")
            .arg("label=job-id")
            .arg("--format")
            .arg("{{.ID}} {{.Status}}")
            .output()
            .await?;

        if !output.status.success() {
            anyhow::bail!(
                "podman ps failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 2 {
                continue;
            }
            let id = parts[0];
            let status = parts[1];

            // If status is Exited or Created (unstarted for long time), remove it.
            // In ZeroTGPU, containers should be ephemeral (--rm is used, but can fail).
            if status.contains("Exited") || status.contains("Created") {
                info!(container_id = %id, status = %status, "reaping stale container");
                let _ = Command::new("podman")
                    .arg("rm")
                    .arg("-f")
                    .arg(id)
                    .status()
                    .await;
            }
        }
        Ok(())
    }
}
