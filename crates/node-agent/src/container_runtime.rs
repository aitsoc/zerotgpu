use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::process::Command;
use tracing::info;

static MOCK_PODMAN_ENABLED: AtomicBool = AtomicBool::new(false);

#[doc(hidden)]
pub fn set_mock_podman_mode_for_tests(enabled: bool) {
    MOCK_PODMAN_ENABLED.store(enabled, Ordering::Relaxed);
}

pub(crate) fn mock_podman_mode_enabled() -> bool {
    MOCK_PODMAN_ENABLED.load(Ordering::Relaxed) || std::env::var_os("MOCK_PODMAN").is_some()
}

#[derive(Debug, Clone)]
pub struct ContainerConfig {
    pub job_id: String,
    pub image_ref: String,
    pub slice_id: String,
    pub gpu_devices: String,
    pub cdi_device: String,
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

#[derive(Debug, Clone)]
pub struct SpaceContainerConfig {
    pub space_id: String,
    pub revision: u64,
    pub epoch: u64,
    pub image_ref: String,
    pub env_vars: HashMap<String, String>,
    pub device_api_url: String,
    pub zero_gpu_enabled: bool,
    pub app_port: u16,
    pub gpu_cdi_devices: Vec<String>,
    pub device_cgroup_parent: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceContainerHandle {
    pub container_id: String,
    pub container_name: String,
}

pub struct PodmanRuntime;

fn space_identity(space_id: &str, revision: u64, epoch: u64) -> (String, String) {
    let space_hash = crate::hex_encode(Sha256::digest(space_id.as_bytes()));
    let container_name = format!("zerotgpu-space-{space_hash}-r{revision}-e{epoch}");
    (space_hash, container_name)
}

pub fn space_cgroup_key(space_id: &str, revision: u64, epoch: u64) -> Result<String> {
    if space_id.trim().is_empty() || revision == 0 || epoch == 0 {
        anyhow::bail!("Space ID and non-zero revision and epoch are required");
    }
    let (space_hash, _) = space_identity(space_id, revision, epoch);
    Ok(format!("space-{space_hash}-r{revision}-e{epoch}"))
}

pub(crate) fn validate_space_config(config: &SpaceContainerConfig) -> Result<()> {
    if config.space_id.trim().is_empty() {
        anyhow::bail!("Space ID must not be empty");
    }
    if config
        .space_id
        .chars()
        .any(|ch| matches!(ch, '\0' | '\n' | '\r'))
    {
        anyhow::bail!("Space ID contains an unsupported control character");
    }
    if config.revision == 0 || config.epoch == 0 {
        anyhow::bail!("Space revision and placement epoch must be greater than zero");
    }
    if config.image_ref.trim().is_empty() {
        anyhow::bail!("Space image reference must not be empty");
    }
    if config.zero_gpu_enabled
        && !(config.device_api_url.starts_with("https://")
            || config.device_api_url.starts_with("http://127.0.0.1:")
            || config.device_api_url.starts_with("http://localhost:")
            || config.device_api_url.starts_with("http://[::1]:"))
    {
        anyhow::bail!("Space Device API URL must use HTTPS or a loopback HTTP endpoint");
    }
    if config.zero_gpu_enabled
        && (config.gpu_cdi_devices.is_empty() || config.device_cgroup_parent.is_none())
    {
        anyhow::bail!(
            "ZeroGPU Space requires CDI device inventory and a pre-attached cgroup v2 device policy"
        );
    }
    if !config.zero_gpu_enabled
        && (!config.gpu_cdi_devices.is_empty() || config.device_cgroup_parent.is_some())
    {
        anyhow::bail!("non-ZeroGPU Space cannot receive GPU devices or a GPU cgroup policy");
    }
    if config.app_port == 0 {
        anyhow::bail!("Space application port must be non-zero");
    }
    for (key, value) in &config.env_vars {
        let mut chars = key.chars();
        let valid_key = chars
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
            && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_');
        if !valid_key {
            anyhow::bail!("invalid environment variable name: {key}");
        }
        if matches!(
            key.as_str(),
            "CUDA_VISIBLE_DEVICES"
                | "NVIDIA_VISIBLE_DEVICES"
                | "NVIDIA_DRIVER_CAPABILITIES"
                | "SPACES_ZERO_GPU"
                | "SPACES_ZERO_DEVICE_API_URL"
                | "PORT"
                | "GRADIO_SERVER_PORT"
        ) || key.starts_with("ZEROTGPU_")
        {
            anyhow::bail!("environment variable {key} is controlled by ZeroTGPU");
        }
        if value.chars().any(|ch| matches!(ch, '\0' | '\n' | '\r')) {
            anyhow::bail!("environment variable {key} contains an unsupported control character");
        }
    }
    Ok(())
}

fn space_run_args(config: &SpaceContainerConfig, space_hash: &str, name: &str) -> Vec<String> {
    let mut args = vec![
        "run".into(),
        "--detach".into(),
        "--name".into(),
        name.into(),
        "--security-opt".into(),
        "no-new-privileges".into(),
        "--cgroup-manager".into(),
        "cgroupfs".into(),
        "--userns".into(),
        "keep-id".into(),
        "--label".into(),
        "managed-by=zerotgpu".into(),
        "--label".into(),
        format!("zerotgpu.space-id-hash={space_hash}"),
        "--label".into(),
        format!("zerotgpu.space-revision={}", config.revision),
        "--label".into(),
        format!("zerotgpu.space-epoch={}", config.epoch),
        "--env".into(),
        format!("ZEROTGPU_SPACE_ID={}", config.space_id),
        "--env".into(),
        format!("ZEROTGPU_SPACE_REVISION={}", config.revision),
        "--env".into(),
        format!("ZEROTGPU_SPACE_EPOCH={}", config.epoch),
        "--env".into(),
        format!("PORT={}", config.app_port),
        "--env".into(),
        format!("GRADIO_SERVER_PORT={}", config.app_port),
    ];
    if let Some(cgroup_parent) = &config.device_cgroup_parent {
        let parent = cgroup_parent
            .strip_prefix("/sys/fs/cgroup")
            .unwrap_or(cgroup_parent.as_path())
            .to_string_lossy()
            .trim_start_matches('/')
            .to_string();
        args.extend(["--cgroup-parent".into(), parent]);
    }
    if config.zero_gpu_enabled {
        args.extend([
            "--env".into(),
            "SPACES_ZERO_GPU=true".into(),
            "--env".into(),
            format!("SPACES_ZERO_DEVICE_API_URL={}", config.device_api_url),
            "--env".into(),
            "NVIDIA_VISIBLE_DEVICES=void".into(),
            "--env".into(),
            "CUDA_VISIBLE_DEVICES=".into(),
        ]);
        for device in &config.gpu_cdi_devices {
            args.extend(["--device".into(), device.clone()]);
        }
    }
    let mut env_vars = config.env_vars.iter().collect::<Vec<_>>();
    env_vars.sort_by(|(left, _), (right, _)| left.cmp(right));
    for (key, value) in env_vars {
        args.push("--env".into());
        args.push(format!("{key}={value}"));
    }
    args.push(config.image_ref.clone());
    args
}

fn validate_gpu_device_config(
    gpu_uuid: &str,
    cdi_device: &str,
    env_vars: &HashMap<String, String>,
) -> Result<()> {
    if gpu_uuid.is_empty() || cdi_device.is_empty() {
        anyhow::bail!("GPU task requires a discovered GPU/MIG UUID and CDI device name");
    }
    if env_vars.keys().any(|key| {
        matches!(
            key.as_str(),
            "NVIDIA_VISIBLE_DEVICES" | "CUDA_VISIBLE_DEVICES" | "NVIDIA_DRIVER_CAPABILITIES"
        )
    }) {
        anyhow::bail!("GPU visibility environment variables are controlled by ZeroTGPU");
    }
    Ok(())
}

impl PodmanRuntime {
    pub async fn start_space(config: SpaceContainerConfig) -> Result<SpaceContainerHandle> {
        validate_space_config(&config)?;
        let (space_hash, container_name) =
            space_identity(&config.space_id, config.revision, config.epoch);
        if mock_podman_mode_enabled() {
            return Ok(SpaceContainerHandle {
                container_id: format!("mock-{container_name}"),
                container_name,
            });
        }

        if !Self::space_container_exists(&container_name).await? {
            let args = space_run_args(&config, &space_hash, &container_name);
            let result = Command::new("podman")
                .args(&args)
                .output()
                .await
                .with_context(|| format!("failed to spawn Space container {container_name}"))?;
            if !result.status.success() && !Self::space_container_exists(&container_name).await? {
                anyhow::bail!(
                    "podman run failed for Space container {container_name}: {}",
                    String::from_utf8_lossy(&result.stderr).trim()
                );
            }
        }

        let (_, running) = Self::inspect_space_container(
            &container_name,
            &space_hash,
            config.revision,
            config.epoch,
        )
        .await?;
        if !running {
            let result = Command::new("podman")
                .arg("start")
                .arg(&container_name)
                .output()
                .await
                .with_context(|| format!("failed to start Space container {container_name}"))?;
            if !result.status.success() {
                let (_, running_after_retry) = Self::inspect_space_container(
                    &container_name,
                    &space_hash,
                    config.revision,
                    config.epoch,
                )
                .await?;
                if !running_after_retry {
                    anyhow::bail!(
                        "podman start failed for Space container {container_name}: {}",
                        String::from_utf8_lossy(&result.stderr).trim()
                    );
                }
            }
        }

        let (container_id, running) = Self::inspect_space_container(
            &container_name,
            &space_hash,
            config.revision,
            config.epoch,
        )
        .await?;
        if !running {
            anyhow::bail!("Space container {container_name} did not enter running state");
        }
        if let Some(expected_parent) = &config.device_cgroup_parent {
            let actual_cgroup = Self::inspect_space_container_cgroup_path(
                &container_name,
                &space_hash,
                config.revision,
                config.epoch,
            )
            .await?;
            let expected_parent = expected_parent.canonicalize().with_context(|| {
                format!(
                    "Space cgroup parent {} does not exist",
                    expected_parent.display()
                )
            })?;
            if !actual_cgroup.starts_with(expected_parent) {
                anyhow::bail!(
                    "Podman placed Space container outside its protected cgroup v2 parent"
                );
            }
        }
        Ok(SpaceContainerHandle {
            container_id,
            container_name,
        })
    }

    pub async fn stop_space(space_id: &str, revision: u64, epoch: u64) -> Result<bool> {
        if space_id.trim().is_empty() || revision == 0 || epoch == 0 {
            anyhow::bail!("Space ID, non-zero revision, and placement epoch are required");
        }
        let (space_hash, container_name) = space_identity(space_id, revision, epoch);
        if mock_podman_mode_enabled() {
            return Ok(true);
        }
        if !Self::space_container_exists(&container_name).await? {
            return Ok(false);
        }

        let result = Command::new("podman")
            .arg("stop")
            .arg("--time")
            .arg("10")
            .arg(&container_name)
            .output()
            .await
            .with_context(|| format!("failed to stop Space container {container_name}"))?;
        if result.status.success() {
            return Ok(true);
        }
        if Self::inspect_space_container(&container_name, &space_hash, revision, epoch)
            .await
            .is_ok_and(|(_, running)| !running)
        {
            return Ok(true);
        }
        anyhow::bail!(
            "podman stop failed for Space container {container_name}: {}",
            String::from_utf8_lossy(&result.stderr).trim()
        )
    }

    async fn space_container_exists(container_name: &str) -> Result<bool> {
        let result = Command::new("podman")
            .arg("container")
            .arg("exists")
            .arg(container_name)
            .output()
            .await
            .with_context(|| format!("failed to inspect Space container {container_name}"))?;
        match result.status.code() {
            Some(0) => Ok(true),
            Some(1) => Ok(false),
            code => anyhow::bail!(
                "podman container exists failed for {container_name} (exit code {code:?}): {}",
                String::from_utf8_lossy(&result.stderr).trim()
            ),
        }
    }

    async fn inspect_space_container(
        container_name: &str,
        expected_space_hash: &str,
        expected_revision: u64,
        expected_epoch: u64,
    ) -> Result<(String, bool)> {
        let format = "{{.Id}}|{{.State.Running}}|{{index .Config.Labels \"managed-by\"}}|{{index .Config.Labels \"zerotgpu.space-id-hash\"}}|{{index .Config.Labels \"zerotgpu.space-revision\"}}|{{index .Config.Labels \"zerotgpu.space-epoch\"}}";
        let result = Command::new("podman")
            .arg("inspect")
            .arg("--format")
            .arg(format)
            .arg(container_name)
            .output()
            .await
            .with_context(|| format!("failed to inspect Space container {container_name}"))?;
        if !result.status.success() {
            anyhow::bail!(
                "podman inspect failed for Space container {container_name}: {}",
                String::from_utf8_lossy(&result.stderr).trim()
            );
        }
        let output = String::from_utf8(result.stdout)
            .context("podman inspect returned non-UTF-8 Space container metadata")?;
        let fields = output.trim().split('|').collect::<Vec<_>>();
        if fields.len() != 6 || fields[0].is_empty() {
            anyhow::bail!("podman inspect returned malformed metadata for {container_name}");
        }
        if fields[2] != "zerotgpu"
            || fields[3] != expected_space_hash
            || fields[4] != expected_revision.to_string()
            || fields[5] != expected_epoch.to_string()
        {
            anyhow::bail!(
                "Space container {container_name} has labels that do not match this deployment"
            );
        }
        let running = fields[1]
            .parse::<bool>()
            .context("podman inspect returned an invalid running state")?;
        Ok((fields[0].into(), running))
    }

    pub async fn space_container_cgroup_path(
        space_id: &str,
        revision: u64,
        epoch: u64,
    ) -> Result<PathBuf> {
        if space_id.trim().is_empty() || revision == 0 || epoch == 0 {
            anyhow::bail!("Space ID and non-zero revision and epoch are required");
        }
        let (space_hash, container_name) = space_identity(space_id, revision, epoch);
        Self::inspect_space_container_cgroup_path(&container_name, &space_hash, revision, epoch)
            .await
    }

    async fn inspect_space_container_cgroup_path(
        container_name: &str,
        space_hash: &str,
        revision: u64,
        epoch: u64,
    ) -> Result<PathBuf> {
        let _ = Self::inspect_space_container(container_name, space_hash, revision, epoch).await?;
        let result = Command::new("podman")
            .arg("inspect")
            .arg("--format")
            .arg("{{.State.Pid}}")
            .arg(container_name)
            .output()
            .await
            .with_context(|| format!("failed to read Space container PID for {container_name}"))?;
        if !result.status.success() {
            anyhow::bail!(
                "podman could not inspect Space container PID: {}",
                String::from_utf8_lossy(&result.stderr).trim()
            );
        }
        let pid = String::from_utf8(result.stdout)
            .context("podman returned non-UTF-8 Space PID")?
            .trim()
            .parse::<u32>()
            .context("podman returned an invalid Space PID")?;
        if pid <= 1 {
            anyhow::bail!("Space container has no valid init PID");
        }
        let cgroup = std::fs::read_to_string(format!("/proc/{pid}/cgroup"))
            .with_context(|| format!("failed to read cgroup for Space init PID {pid}"))?;
        let path = cgroup
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .context("Space container is not in the cgroup v2 hierarchy")?;
        let path = PathBuf::from("/sys/fs/cgroup").join(path.trim_start_matches('/'));
        path.canonicalize()
            .with_context(|| format!("Space container cgroup {} is missing", path.display()))
    }

    pub async fn run_task(config: ContainerConfig) -> Result<tokio::process::Child> {
        if mock_podman_mode_enabled() {
            let child = tokio::process::Command::new("true").spawn()?;
            return Ok(child);
        }
        validate_gpu_device_config(&config.gpu_devices, &config.cdi_device, &config.env_vars)?;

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

        // CDI binds only the selected MIG instance into this container.
        cmd.arg("--device").arg(&config.cdi_device);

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
            .arg(format!("CUDA_VISIBLE_DEVICES={}", config.gpu_devices));
        cmd.arg("--env")
            .arg("NVIDIA_DRIVER_CAPABILITIES=compute,utility");

        cmd.arg("--env").arg(format!(
            "ZEROTGPU_SOCKET_PATH={}",
            config.socket_path_container
        ));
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
                cmd.arg("-v")
                    .arg(format!("{}:/run/secrets/{}:ro", path.display(), name));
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

    pub async fn stop_task(job_id: &str) -> Result<()> {
        if mock_podman_mode_enabled() {
            return Ok(());
        }
        let container_name = format!("zerotgpu-{job_id}");
        let mut stop_command = Command::new("podman");
        let mut child = stop_command
            .arg("stop")
            .arg("--time")
            .arg("5")
            .arg(container_name)
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed to stop container for job {job_id}"))?;
        let status = match tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
            .await
        {
            Ok(status) => status?,
            Err(_) => {
                if let Err(error) = child.kill().await {
                    tracing::warn!(job_id = %job_id, error = %error, "failed to kill timed-out podman stop process");
                }
                let _ = tokio::time::timeout(std::time::Duration::from_secs(2), child.wait()).await;
                anyhow::bail!("timed out stopping container for job {job_id}");
            }
        };
        if !status.success() {
            anyhow::bail!("podman stop failed for job {job_id}");
        }
        Ok(())
    }

    pub async fn pull_image(image_ref: &str) -> Result<()> {
        if mock_podman_mode_enabled() {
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

#[cfg(test)]
mod tests {
    use super::{
        SpaceContainerConfig, space_identity, space_run_args, validate_gpu_device_config,
        validate_space_config,
    };
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn space_config(env_vars: HashMap<String, String>) -> SpaceContainerConfig {
        SpaceContainerConfig {
            space_id: "owner/demo-space".into(),
            revision: 3,
            epoch: 1,
            image_ref: "registry.example/demo-space:revision-3".into(),
            env_vars,
            device_api_url: "https://gateway.example/device/token/".into(),
            zero_gpu_enabled: true,
            app_port: 7860,
            gpu_cdi_devices: vec!["nvidia.com/gpu=0:0".into()],
            device_cgroup_parent: Some(PathBuf::from("/sys/fs/cgroup/zerotgpu/spaces/demo")),
        }
    }

    #[test]
    fn space_container_is_stable_per_space_revision() {
        let (_, first) = space_identity("owner/demo-space", 3, 1);
        let (_, same) = space_identity("owner/demo-space", 3, 1);
        let (_, next_epoch) = space_identity("owner/demo-space", 3, 2);
        let (_, next_revision) = space_identity("owner/demo-space", 4, 1);
        let (_, other_space) = space_identity("owner/other-space", 3, 1);

        assert_eq!(first, same);
        assert_ne!(first, next_epoch);
        assert_ne!(first, next_revision);
        assert_ne!(first, other_space);
    }

    #[test]
    fn space_container_runs_the_image_entrypoint_as_a_long_lived_container() {
        let config = space_config(HashMap::from([("MODEL_ID".into(), "org/model".into())]));
        validate_space_config(&config).unwrap();
        let (space_hash, name) = space_identity(&config.space_id, config.revision, config.epoch);
        let args = space_run_args(&config, &space_hash, &name);

        assert!(args.contains(&"--detach".into()));
        assert!(args.contains(&"no-new-privileges".into()));
        assert!(args.contains(&"cgroupfs".into()));
        assert!(args.contains(&"--cgroup-parent".into()));
        assert!(args.contains(&"zerotgpu/spaces/demo".into()));
        assert!(args.contains(&name));
        assert!(args.contains(&format!("zerotgpu.space-id-hash={space_hash}")));
        assert!(args.contains(&"zerotgpu.space-epoch=1".into()));
        assert!(args.contains(&"SPACES_ZERO_GPU=true".into()));
        assert!(args.contains(&format!(
            "SPACES_ZERO_DEVICE_API_URL={}",
            config.device_api_url
        )));
        assert!(args.contains(&"MODEL_ID=org/model".into()));
        assert_eq!(args.last(), Some(&config.image_ref));
        assert!(!args.iter().any(|arg| arg == "--rm"));
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "--device" && pair[1] == "nvidia.com/gpu=0:0")
        );
        assert!(args.contains(&"NVIDIA_VISIBLE_DEVICES=void".into()));
        assert!(args.contains(&"CUDA_VISIBLE_DEVICES=".into()));
        assert!(!args.iter().any(|arg| arg == "none" || arg == "worker"));
    }

    #[test]
    fn space_container_rejects_reserved_or_invalid_environment_variables() {
        let reserved = space_config(HashMap::from([("CUDA_VISIBLE_DEVICES".into(), "0".into())]));
        assert!(validate_space_config(&reserved).is_err());

        let invalid = space_config(HashMap::from([("BAD-NAME".into(), "value".into())]));
        assert!(validate_space_config(&invalid).is_err());
    }

    #[test]
    fn non_zero_gpu_space_does_not_receive_zero_gpu_client_settings() {
        let mut config = space_config(HashMap::new());
        config.zero_gpu_enabled = false;
        config.device_api_url.clear();
        config.gpu_cdi_devices.clear();
        config.device_cgroup_parent = None;
        validate_space_config(&config).unwrap();
        let (space_hash, name) = space_identity(&config.space_id, config.revision, config.epoch);
        let args = space_run_args(&config, &space_hash, &name);
        assert!(!args.iter().any(|arg| arg == "SPACES_ZERO_GPU=true"));
        assert!(
            !args
                .iter()
                .any(|arg| arg.starts_with("SPACES_ZERO_DEVICE_API_URL="))
        );
    }

    #[test]
    fn requires_a_real_uuid_and_specific_cdi_device() {
        assert!(validate_gpu_device_config("", "nvidia.com/gpu=0:0", &HashMap::new()).is_err());
        assert!(validate_gpu_device_config("MIG-uuid", "", &HashMap::new()).is_err());
        assert!(
            validate_gpu_device_config("MIG-uuid", "nvidia.com/gpu=0:0", &HashMap::new()).is_ok()
        );
        assert!(
            validate_gpu_device_config("GPU-uuid", "nvidia.com/gpu=4", &HashMap::new()).is_ok()
        );
    }

    #[test]
    fn rejects_user_gpu_visibility_overrides() {
        for key in [
            "NVIDIA_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_DRIVER_CAPABILITIES",
        ] {
            let env_vars = HashMap::from([(key.to_string(), "all".to_string())]);
            assert!(
                validate_gpu_device_config("MIG-uuid", "nvidia.com/gpu=0:0", &env_vars).is_err()
            );
        }
    }
}
