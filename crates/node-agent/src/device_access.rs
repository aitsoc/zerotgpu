use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct CdiSpec {
    kind: String,
    devices: Vec<CdiDevice>,
}

#[derive(Debug, Deserialize)]
struct CdiDevice {
    name: String,
    #[serde(rename = "containerEdits")]
    container_edits: Option<CdiContainerEdits>,
}

#[derive(Debug, Deserialize)]
struct CdiContainerEdits {
    #[serde(rename = "deviceNodes", default)]
    device_nodes: Vec<CdiDeviceNode>,
}

#[derive(Debug, Deserialize)]
struct CdiDeviceNode {
    path: String,
    #[serde(rename = "hostPath")]
    host_path: Option<String>,
}

pub fn cdi_device_nodes(cdi_name: &str) -> Result<Vec<PathBuf>> {
    let (kind, name) = cdi_name
        .split_once('=')
        .context("CDI device name must use kind=name syntax")?;
    if kind != "nvidia.com/gpu" || name.is_empty() {
        anyhow::bail!("unsupported CDI device name");
    }

    let mut files = Vec::new();
    for directory in ["/etc/cdi", "/var/run/cdi"] {
        let directory = Path::new(directory);
        if !directory.exists() {
            continue;
        }
        for entry in std::fs::read_dir(directory)
            .with_context(|| format!("failed to read CDI directory {}", directory.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if matches!(
                path.extension().and_then(|extension| extension.to_str()),
                Some("yaml" | "yml")
            ) {
                files.push(path);
            }
        }
    }
    files.sort();

    for path in files {
        let contents = std::fs::read(&path)
            .with_context(|| format!("failed to read CDI spec {}", path.display()))?;
        let spec: CdiSpec = serde_yaml_ng::from_slice(&contents)
            .with_context(|| format!("failed to parse CDI spec {}", path.display()))?;
        if spec.kind != kind {
            continue;
        }
        let Some(device) = spec.devices.into_iter().find(|device| device.name == name) else {
            continue;
        };
        let mut nodes = device
            .container_edits
            .unwrap_or(CdiContainerEdits {
                device_nodes: Vec::new(),
            })
            .device_nodes
            .into_iter()
            .map(|node| PathBuf::from(node.host_path.unwrap_or(node.path)))
            .collect::<Vec<_>>();
        nodes.sort();
        nodes.dedup();
        if nodes.is_empty() {
            anyhow::bail!("CDI device {cdi_name} has no device nodes");
        }
        for node in &nodes {
            let canonical = node
                .canonicalize()
                .with_context(|| format!("CDI host device {} does not exist", node.display()))?;
            if !canonical.starts_with("/dev/nvidia") {
                anyhow::bail!("CDI device {cdi_name} contains a non-NVIDIA device node");
            }
        }
        return Ok(nodes);
    }
    anyhow::bail!("CDI device {cdi_name} was not found in current NVIDIA CDI specs")
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use anyhow::Context;
    use aya::Ebpf;
    use aya::maps::HashMap as BpfHashMap;
    use aya::programs::{CgroupAttachMode, CgroupDevice, CgroupDeviceLinkId};
    use std::collections::{HashMap, HashSet};
    use std::fs::{self, File, OpenOptions};
    use std::io::Write;
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    const CGROUP_ROOT: &str = "/sys/fs/cgroup";
    const ZEROTGPU_CGROUP: &str = "/sys/fs/cgroup/zerotgpu";
    const ACCESS_READ_WRITE_MKNOD: u32 = 0x7;
    const DEVICE_TYPE_CHAR: u32 = 0x0002_0000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AllowedDeviceKey {
        cgroup_id: u64,
        major: u32,
        minor: u32,
        device_type: u32,
        reserved: u32,
    }

    unsafe impl aya::Pod for AllowedDeviceKey {}

    pub struct DeviceAccessController {
        ebpf: Mutex<Ebpf>,
        _root_link: CgroupDeviceLinkId,
        grants: Mutex<HashMap<PathBuf, Vec<AllowedDeviceKey>>>,
        protected_majors: HashSet<u32>,
    }

    impl DeviceAccessController {
        pub fn space_cgroup_path(space_key: &str) -> Result<PathBuf> {
            let key = safe_key(space_key)?;
            Ok(PathBuf::from(CGROUP_ROOT)
                .join("zerotgpu")
                .join("spaces")
                .join(key))
        }

        pub fn new() -> Result<Self> {
            if !Path::new(CGROUP_ROOT).join("cgroup.controllers").is_file() {
                anyhow::bail!("Node Agent requires a mounted cgroup v2 hierarchy");
            }
            if !effective_uid_is_root()? {
                anyhow::bail!("Node Agent must run as root to enforce GPU cgroup device policy");
            }
            let protected_majors = nvidia_device_majors()?;
            let mut ebpf = Ebpf::load(include_bytes!(env!("ZEROTGPU_DEVICE_BPF_OBJECT")))
                .context("failed to load cgroup-device eBPF object")?;
            {
                let map = ebpf
                    .map_mut("NVIDIA_DEVICE_MAJORS")
                    .context("eBPF NVIDIA_DEVICE_MAJORS map is missing")?;
                let mut majors =
                    BpfHashMap::<_, u32, u32>::try_from(map).context("invalid NVIDIA major map")?;
                for major in &protected_majors {
                    majors
                        .insert(major, 1, 0)
                        .context("failed to protect NVIDIA device major")?;
                }
            }
            {
                let program: &mut CgroupDevice = ebpf
                    .program_mut("zerotgpu_device_access")
                    .context("cgroup-device program is missing")?
                    .try_into()
                    .context("eBPF program has the wrong type")?;
                program
                    .load()
                    .context("failed to load cgroup-device eBPF program")?;
            }
            fs::create_dir_all(ZEROTGPU_CGROUP)
                .context("failed to create ZeroTGPU cgroup v2 root")?;
            let root_cgroup =
                File::open(ZEROTGPU_CGROUP).context("failed to open ZeroTGPU cgroup v2 root")?;
            let root_link = {
                let program: &mut CgroupDevice = ebpf
                    .program_mut("zerotgpu_device_access")
                    .context("cgroup-device program is missing")?
                    .try_into()
                    .context("eBPF program has the wrong type")?;
                program
                    .attach(root_cgroup, CgroupAttachMode::Single)
                    .context(
                        "failed to attach the fail-closed GPU policy to ZeroTGPU cgroup root",
                    )?
            };
            Ok(Self {
                ebpf: Mutex::new(ebpf),
                _root_link: root_link,
                grants: Mutex::new(HashMap::new()),
                protected_majors,
            })
        }

        pub fn prepare_space(&self, space_key: &str) -> Result<PathBuf> {
            let path = Self::space_cgroup_path(space_key)?;
            if path.exists() {
                return Ok(path);
            }
            fs::create_dir_all(path.parent().expect("space cgroup has a parent"))
                .context("failed to create ZeroTGPU cgroup parent")?;
            fs::create_dir(&path)
                .with_context(|| format!("failed to create Space cgroup {}", path.display()))?;
            Ok(path)
        }

        pub fn authorize_process(
            &self,
            container_cgroup: &Path,
            grant_id: &str,
            pid: u32,
            device_nodes: &[PathBuf],
        ) -> Result<PathBuf> {
            if pid <= 1 || device_nodes.is_empty() {
                anyhow::bail!(
                    "GPU grant requires a non-init PID and discovered NVIDIA device nodes"
                );
            }
            let container_cgroup = canonical_cgroup(container_cgroup)?;
            if !container_cgroup.starts_with(ZEROTGPU_CGROUP) {
                anyhow::bail!("container cgroup does not belong to a protected ZeroTGPU Space");
            }
            let observed_cgroup = process_cgroup(pid)?;
            if !observed_cgroup.starts_with(&container_cgroup) {
                anyhow::bail!("PID is not in the requested Space container cgroup");
            }
            if process_uid(pid)? != process_uid(process_cgroup_pid(&container_cgroup)?)? {
                anyhow::bail!("GPU process UID does not match the Space container UID");
            }

            let grant_key = safe_key(grant_id)?;
            let grant_cgroup = container_cgroup.join(format!("zerotgpu-{grant_key}"));
            let existing = grant_cgroup.exists();
            if !existing {
                fs::create_dir(&grant_cgroup).with_context(|| {
                    format!("failed to create grant cgroup {}", grant_cgroup.display())
                })?;
                if let Err(error) = fs::write(grant_cgroup.join("cgroup.procs"), pid.to_string()) {
                    let _ = fs::remove_dir(&grant_cgroup);
                    return Err(error).context("failed to move GPU process into its grant cgroup");
                }
            } else if process_cgroup(pid)? != grant_cgroup {
                anyhow::bail!("GPU grant cgroup already belongs to a different process");
            }

            let mut keys = Vec::new();
            let configured = (|| -> Result<()> {
                let cgroup_id = fs::metadata(&grant_cgroup)
                    .with_context(|| {
                        format!("failed to inspect grant cgroup {}", grant_cgroup.display())
                    })?
                    .ino();
                for path in device_nodes {
                    let canonical = path.canonicalize().with_context(|| {
                        format!("NVIDIA device node {} is missing", path.display())
                    })?;
                    let metadata = fs::metadata(&canonical)?;
                    if !metadata.file_type().is_char_device() {
                        anyhow::bail!(
                            "GPU policy target {} is not a character device",
                            canonical.display()
                        );
                    }
                    let (major, minor) = decode_device_number(metadata.rdev());
                    if !self.protected_majors.contains(&major) {
                        anyhow::bail!("GPU device node has an unrecognized device major");
                    }
                    let key = AllowedDeviceKey {
                        cgroup_id,
                        major,
                        minor,
                        device_type: DEVICE_TYPE_CHAR,
                        reserved: 0,
                    };
                    keys.push(key);
                }
                let mut ebpf = self
                    .ebpf
                    .lock()
                    .map_err(|_| anyhow::anyhow!("eBPF state mutex is poisoned"))?;
                let map = ebpf
                    .map_mut("ALLOWED_DEVICES")
                    .context("eBPF ALLOWED_DEVICES map is missing")?;
                let mut allowed = BpfHashMap::<_, AllowedDeviceKey, u32>::try_from(map)
                    .context("invalid allowed device map")?;
                for key in &keys {
                    allowed
                        .insert(*key, ACCESS_READ_WRITE_MKNOD, 0)
                        .context("failed to install GPU device allow rule")?;
                }
                Ok(())
            })();
            if let Err(error) = configured {
                if let Err(cleanup_error) = self.remove_keys(&keys) {
                    return Err(error.context(format!(
                        "failed to roll back partial GPU device policy: {cleanup_error}"
                    )));
                }
                if let Err(cleanup_error) = terminate_cgroup(&grant_cgroup) {
                    return Err(error.context(format!(
                        "failed to terminate unauthorized GPU process: {cleanup_error}"
                    )));
                }
                if let Err(cleanup_error) = fs::remove_dir(&grant_cgroup) {
                    return Err(error.context(format!(
                        "failed to remove unauthorized grant cgroup: {cleanup_error}"
                    )));
                }
                return Err(error);
            }
            self.grants
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU grant mutex is poisoned"))?
                .insert(grant_cgroup.clone(), keys);
            Ok(grant_cgroup)
        }

        pub fn grant_cgroup_path(
            &self,
            container_cgroup: &Path,
            grant_id: &str,
        ) -> Result<PathBuf> {
            let container_cgroup = canonical_cgroup(container_cgroup)?;
            if !container_cgroup.starts_with(ZEROTGPU_CGROUP) {
                anyhow::bail!("container cgroup is outside the protected ZeroTGPU subtree");
            }
            Ok(container_cgroup.join(format!("zerotgpu-{}", safe_key(grant_id)?)))
        }

        pub fn revoke_process(&self, grant_cgroup: &Path) -> Result<()> {
            let grant_cgroup = match grant_cgroup.canonicalize() {
                Ok(path) => path,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(error) => return Err(error.into()),
            };
            if !grant_cgroup.starts_with(CGROUP_ROOT) || grant_cgroup == Path::new(CGROUP_ROOT) {
                anyhow::bail!("grant cgroup is outside the cgroup v2 hierarchy");
            }
            terminate_cgroup(&grant_cgroup)?;
            let keys = self
                .grants
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU grant mutex is poisoned"))?
                .remove(&grant_cgroup)
                .unwrap_or_default();
            self.remove_keys(&keys)?;
            fs::remove_dir(&grant_cgroup).with_context(|| {
                format!("failed to remove grant cgroup {}", grant_cgroup.display())
            })
        }

        pub fn remove_space(&self, path: &Path) -> Result<()> {
            if !path.exists() {
                return Ok(());
            }
            let path = canonical_cgroup(path)?;
            if !path.starts_with(format!("{ZEROTGPU_CGROUP}/spaces")) {
                anyhow::bail!("Space cgroup is outside the protected ZeroTGPU cgroup subtree");
            }
            let grants = self
                .grants
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU grant mutex is poisoned"))?
                .keys()
                .filter(|grant_cgroup| grant_cgroup.starts_with(&path))
                .cloned()
                .collect::<Vec<_>>();
            for grant_cgroup in grants {
                self.revoke_process(&grant_cgroup)?;
            }
            fs::remove_dir(&path)
                .with_context(|| format!("failed to remove Space cgroup {}", path.display()))
        }

        fn remove_keys(&self, keys: &[AllowedDeviceKey]) -> Result<()> {
            let mut ebpf = self
                .ebpf
                .lock()
                .map_err(|_| anyhow::anyhow!("eBPF state mutex is poisoned"))?;
            let map = ebpf
                .map_mut("ALLOWED_DEVICES")
                .context("eBPF ALLOWED_DEVICES map is missing")?;
            let mut allowed = BpfHashMap::<_, AllowedDeviceKey, u32>::try_from(map)
                .context("invalid allowed device map")?;
            for key in keys {
                if allowed.get(key, 0).is_ok() {
                    allowed
                        .remove(key)
                        .context("failed to remove GPU device allow rule")?;
                }
            }
            Ok(())
        }
    }

    fn safe_key(value: &str) -> Result<String> {
        if value.is_empty()
            || value.len() > 128
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            anyhow::bail!("invalid cgroup identity key");
        }
        Ok(value.to_string())
    }

    fn effective_uid_is_root() -> Result<bool> {
        let status = fs::read_to_string("/proc/self/status")?;
        let uid_line = status
            .lines()
            .find(|line| line.starts_with("Uid:"))
            .context("process UID is unavailable")?;
        let effective_uid = uid_line
            .split_whitespace()
            .nth(2)
            .context("effective UID is unavailable")?
            .parse::<u32>()?;
        Ok(effective_uid == 0)
    }

    fn nvidia_device_majors() -> Result<HashSet<u32>> {
        let mut paths = Vec::new();
        for entry in fs::read_dir("/dev").context("failed to read /dev")? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with("nvidia") && path.exists() {
                paths.push(path);
            } else if entry.file_name() == "nvidia-caps" && path.is_dir() {
                for cap in fs::read_dir(&path)? {
                    paths.push(cap?.path());
                }
            }
        }
        let mut majors = HashSet::new();
        for path in paths {
            let metadata = fs::metadata(&path)?;
            if metadata.file_type().is_char_device() {
                majors.insert(decode_device_number(metadata.rdev()).0);
            }
        }
        if majors.is_empty() {
            anyhow::bail!("no NVIDIA character devices were discovered under /dev");
        }
        Ok(majors)
    }

    fn decode_device_number(device: u64) -> (u32, u32) {
        let major = (((device >> 8) & 0x0fff) | ((device >> 32) & 0xffff_f000)) as u32;
        let minor = ((device & 0x00ff) | ((device >> 12) & 0xffff_ff00)) as u32;
        (major, minor)
    }

    fn canonical_cgroup(path: &Path) -> Result<PathBuf> {
        let canonical = path
            .canonicalize()
            .with_context(|| format!("cgroup path {} does not exist", path.display()))?;
        if !canonical.starts_with(CGROUP_ROOT) || canonical == Path::new(CGROUP_ROOT) {
            anyhow::bail!("cgroup path is outside the cgroup v2 hierarchy");
        }
        Ok(canonical)
    }

    fn process_cgroup(pid: u32) -> Result<PathBuf> {
        if pid <= 1 {
            anyhow::bail!("PID 1 and lower cannot receive a GPU grant");
        }
        let cgroup = fs::read_to_string(format!("/proc/{pid}/cgroup"))
            .with_context(|| format!("failed to read cgroup membership for PID {pid}"))?;
        let path = cgroup
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .context("PID is not in a unified cgroup v2 hierarchy")?;
        canonical_cgroup(&Path::new(CGROUP_ROOT).join(path.trim_start_matches('/')))
    }

    fn process_uid(pid: u32) -> Result<u32> {
        let status = fs::read_to_string(format!("/proc/{pid}/status"))
            .with_context(|| format!("failed to read UID for PID {pid}"))?;
        status
            .lines()
            .find(|line| line.starts_with("Uid:"))
            .and_then(|line| line.split_whitespace().nth(1))
            .context("process real UID is unavailable")?
            .parse::<u32>()
            .context("process real UID is invalid")
    }

    fn process_cgroup_pid(cgroup: &Path) -> Result<u32> {
        fs::read_to_string(cgroup.join("cgroup.procs"))
            .with_context(|| format!("failed to read Space cgroup {}", cgroup.display()))?
            .lines()
            .find_map(|line| line.parse().ok())
            .context("Space container cgroup has no process")
    }

    fn terminate_cgroup(path: &Path) -> Result<()> {
        let kill_file = path.join("cgroup.kill");
        if !kill_file.exists() {
            anyhow::bail!("cgroup.kill is required for safe GPU lease revocation");
        }
        OpenOptions::new()
            .write(true)
            .open(&kill_file)
            .and_then(|mut file| file.write_all(b"1"))
            .with_context(|| format!("failed to terminate GPU grant cgroup {}", path.display()))?;

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let processes = fs::read_to_string(path.join("cgroup.procs"))?;
            if processes.trim().is_empty() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                anyhow::bail!("GPU grant cgroup did not become empty after cgroup.kill");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    pub use DeviceAccessController as Controller;
}

#[cfg(not(target_os = "linux"))]
mod non_linux {
    use super::*;

    pub struct Controller;

    impl Controller {
        pub fn new() -> Result<Self> {
            anyhow::bail!("GPU cgroup device enforcement is only supported on Linux")
        }

        pub fn authorize_process(
            &self,
            _container_cgroup: &Path,
            _grant_id: &str,
            _pid: u32,
            _device_nodes: &[PathBuf],
        ) -> Result<PathBuf> {
            anyhow::bail!("GPU cgroup device enforcement is only supported on Linux")
        }

        pub fn revoke_process(&self, _grant_cgroup: &Path) -> Result<()> {
            anyhow::bail!("GPU cgroup device enforcement is only supported on Linux")
        }

        pub fn space_cgroup_path(_space_key: &str) -> Result<PathBuf> {
            anyhow::bail!("GPU cgroup device enforcement is only supported on Linux")
        }

        pub fn prepare_space(&self, _space_key: &str) -> Result<PathBuf> {
            anyhow::bail!("GPU cgroup device enforcement is only supported on Linux")
        }

        pub fn grant_cgroup_path(
            &self,
            _container_cgroup: &Path,
            _grant_id: &str,
        ) -> Result<PathBuf> {
            anyhow::bail!("GPU cgroup device enforcement is only supported on Linux")
        }

        pub fn remove_space(&self, _path: &Path) -> Result<()> {
            anyhow::bail!("GPU cgroup device enforcement is only supported on Linux")
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux::Controller as DeviceAccessController;
#[cfg(not(target_os = "linux"))]
pub use non_linux::Controller as DeviceAccessController;
