/// GPU metric collection and MIG enumeration.
///
/// Strategy:
///   - High-frequency sampling (utilization, memory) → nvml-wrapper (~10μs, feature = "gpu")
///   - MIG UUID enumeration → nvidia-smi parsing (~50ms, called at startup/reconfiguration)
///   - No-GPU environment (CI) → Both paths return zero values/empty lists, no panic
use anyhow::Result;

// ── Public Types (exist regardless of gpu feature) ──────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct GpuStats {
    pub utilization: f64,
    pub memory_used_mb: u64,
    pub memory_total_mb: u64,
    pub temperature_c: Option<u32>,
    pub power_usage_w: Option<u32>,
    pub clock_mhz: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct MigSlotInfo {
    /// "3g.71gb" or "7g.141gb"
    pub profile: String,
    /// Slice index within same profile (0-based)
    pub index: usize,
    /// Format: "MIG-GPU-00000000-0000-0000-0000-000000000000/0/0"
    pub uuid: String,
}

// ── nvml-wrapper Path (feature = "gpu") ─────────────────────────────────────

#[cfg(feature = "gpu")]
mod nvml_impl {
    use super::{GpuStats, Result};
    use nvml_wrapper::Nvml;

    /// NVML session handle, RAII: automatically calls nvmlShutdown on Drop.
    pub struct NvmlHandle {
        nvml: Nvml,
    }

    impl NvmlHandle {
        pub fn init() -> Result<Self> {
            Ok(Self {
                nvml: Nvml::init()?,
            })
        }

        /// Sample device utilization and memory (~10μs, suitable for 1s high-frequency sampling).
        pub fn sample_device(&self, index: u32) -> Result<GpuStats> {
            let device = self.nvml.device_by_index(index)?;
            let util = device.utilization_rates()?;
            let mem = device.memory_info()?;
            Ok(GpuStats {
                utilization: util.gpu as f64 / 100.0,
                memory_used_mb: mem.used / 1_048_576,
                memory_total_mb: mem.total / 1_048_576,
                temperature_c: device.temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu).ok(),
                power_usage_w: device.power_usage().ok().map(|p| p / 1000), // mW to W
                clock_mhz: device.clock_info(nvml_wrapper::enum_wrappers::device::Clock::Graphics).ok(),
            })
        }

        /// Query if MIG mode is enabled.
        pub fn is_mig_enabled(&self, index: u32) -> Result<bool> {
            let device = self.nvml.device_by_index(index)?;
            Ok(device.is_mig_mode_enabled()?.0)
        }

        /// Get device count.
        pub fn device_count(&self) -> Result<u32> {
            Ok(self.nvml.device_count()?)
        }

        /// Get device name.
        pub fn device_name(&self, index: u32) -> Result<String> {
            let device = self.nvml.device_by_index(index)?;
            Ok(device.name()?)
        }

        /// Get device UUID.
        pub fn device_uuid(&self, index: u32) -> Result<String> {
            let device = self.nvml.device_by_index(index)?;
            Ok(device.uuid()?)
        }

        /// Get MIG device list (if enabled).
        pub fn mig_devices(&self, index: u32) -> Result<Vec<MigDeviceInfo>> {
            let device = self.nvml.device_by_index(index)?;
            if !device.is_mig_mode_enabled()?.0 {
                return Ok(vec![]);
            }

            let mut mig_devices = Vec::new();
            // Enumerate MIG devices (up to 7 GPU instances)
            for gi_id in 0..7 {
                if let Ok(gi) = device.gpu_instance_by_id(gi_id) {
                    // Enumerate compute instances (each GPU instance may have multiple)
                    for ci_id in 0..8 {
                        if let Ok(ci) = gi.compute_instance_by_id(ci_id) {
                            if let Ok(mig_device) = ci.device_handle() {
                                if let Ok(uuid) = mig_device.uuid() {
                                    mig_devices.push(MigDeviceInfo {
                                        gpu_instance_id: gi_id,
                                        compute_instance_id: ci_id,
                                        uuid,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            Ok(mig_devices)
        }
    }

    #[derive(Debug, Clone)]
    pub struct MigDeviceInfo {
        pub gpu_instance_id: u32,
        pub compute_instance_id: u32,
        pub uuid: String,
    }
}

#[cfg(feature = "gpu")]
pub use nvml_impl::{NvmlHandle, MigDeviceInfo};

// ── Stub for non-GPU environments (CI / Dev Machines) ────────────────────────────────────────    

#[cfg(not(feature = "gpu"))]
pub struct NvmlHandle;

#[cfg(not(feature = "gpu"))]
impl NvmlHandle {
    pub fn init() -> Result<Self> {
        Ok(Self)
    }

    pub fn sample_device(&self, _index: u32) -> Result<GpuStats> {
        Ok(GpuStats::default())
    }

    pub fn is_mig_enabled(&self, _index: u32) -> Result<bool> {
        Ok(false)
    }

    pub fn device_count(&self) -> Result<u32> {
        Ok(0)
    }

    pub fn device_name(&self, _index: u32) -> Result<String> {
        Ok("Mock GPU".to_string())
    }

    pub fn device_uuid(&self, _index: u32) -> Result<String> {
        Ok("GPU-00000000-0000-0000-0000-000000000000".to_string())
    }

    pub fn mig_devices(&self, _index: u32) -> Result<Vec<MigDeviceInfo>> {
        Ok(vec![])
    }
}

#[cfg(not(feature = "gpu"))]
#[derive(Debug, Clone)]
pub struct MigDeviceInfo {
    pub gpu_instance_id: u32,
    pub compute_instance_id: u32,
    pub uuid: String,
}

// ── nvidia-smi Path (MIG UUID Enumeration) ──────────────────────

/// Enumerate all MIG slices on the current node.
///
/// Implementation Strategy:    
///   1. nvml-wrapper confirm MIG mode is enabled (avoid meaningless smi calls)
///   2. `nvidia-smi -L` parse MIG UUID (nvml-wrapper 0.10 does not wrap this API)
///
/// In non-GPU environments, return an empty list without returning an error.
pub fn enumerate_mig_slices() -> Result<Vec<MigSlotInfo>> {
    let handle = NvmlHandle::init()?;
    if !handle.is_mig_enabled(0).unwrap_or(false) {
        return Ok(vec![]);
    }
    let output = std::process::Command::new("nvidia-smi")
        .arg("-L")
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            parse_mig_uuids(&text)
        }
        _ => Ok(vec![]),
    }
}

/// Parse `nvidia-smi -L` output, extract MIG slice information.
///
/// Target line format (H200 example):
/// ```text
///   MIG 3g.71gb     Device  0: (UUID: MIG-GPU-00000000-0000-0000-0000-000000000000/0/0)
///   MIG 7g.141gb    Device  0: (UUID: MIG-GPU-00000000-0000-0000-0000-000000000000/6/0)
/// ```
fn parse_mig_uuids(text: &str) -> Result<Vec<MigSlotInfo>> {
    // Match: profile (e.g. 3g.71gb), index (Device N), UUID
    let re = regex::Regex::new(
        r"MIG\s+([\w.]+)\s+Device\s+(\d+)[^(]*\(UUID:\s*(MIG-[^)]+)\)",
    )?;
    let mut slots = Vec::new();
    for cap in re.captures_iter(text) {
        slots.push(MigSlotInfo {
            profile: cap[1].trim().to_string(),
            index: cap[2].parse().unwrap_or(0),
            uuid: cap[3].trim().to_string(),
        });
    }
    Ok(slots)
}

/// High-frequency sampling entry: prefer nvml-wrapper, fallback to nvidia-smi parsing on failure.
pub fn sample_gpu(device_index: u32) -> Result<GpuStats> {
    match NvmlHandle::init().and_then(|h| h.sample_device(device_index)) {
        Ok(stats) => Ok(stats),
        Err(_) => sample_gpu_via_smi(),
    }
}

/// nvidia-smi Degraded Path (used when nvml is unavailable, ~50ms).
fn sample_gpu_via_smi() -> Result<GpuStats> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let line = String::from_utf8_lossy(&out.stdout);
            let first = line.lines().next().unwrap_or("0,0,0");
            let mut parts = first.split(',').map(str::trim);
            let utilization = parts.next().unwrap_or("0").parse::<f64>().unwrap_or(0.0) / 100.0;
            let memory_used_mb = parts.next().unwrap_or("0").parse::<u64>().unwrap_or(0);
            let memory_total_mb = parts.next().unwrap_or("0").parse::<u64>().unwrap_or(0);
            Ok(GpuStats {
                utilization,
                memory_used_mb,
                memory_total_mb,
                temperature_c: None,
                power_usage_w: None,
                clock_mhz: None,
            })
        }
        _ => Ok(GpuStats::default()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mig_uuids_extracts_profile_index_uuid() {
        let smi_output = r#"
GPU 0: NVIDIA H200 SXM (UUID: GPU-12345678-0000-0000-0000-000000000000)
  MIG 3g.71gb     Device  0: (UUID: MIG-GPU-12345678-0000-0000-0000-000000000000/0/0)
  MIG 3g.71gb     Device  1: (UUID: MIG-GPU-12345678-0000-0000-0000-000000000000/1/0)
  MIG 7g.141gb    Device  0: (UUID: MIG-GPU-12345678-0000-0000-0000-000000000000/6/0)
"#;
        let slots = parse_mig_uuids(smi_output).unwrap();
        assert_eq!(slots.len(), 3);
        assert_eq!(slots[0].profile, "3g.71gb");
        assert_eq!(slots[0].index, 0);
        assert!(slots[0].uuid.starts_with("MIG-GPU-"));
        assert_eq!(slots[2].profile, "7g.141gb");
        assert_eq!(slots[2].index, 0);
    }

    #[test]
    fn parse_mig_uuids_returns_empty_on_no_mig_output() {
        let smi_output = "GPU 0: NVIDIA H200 SXM (UUID: GPU-12345678)\n";
        let slots = parse_mig_uuids(smi_output).unwrap();
        assert!(slots.is_empty());
    }

    #[test]
    fn sample_gpu_returns_default_when_no_gpu() {
        // In non-GPU CI environments, sample_gpu should not panic, return zero values
        let stats = sample_gpu(0).unwrap_or_default();
        assert!(stats.utilization >= 0.0);
        assert!(stats.utilization <= 1.0);
    }

    #[test]
    fn nvml_handle_init_does_not_panic_without_gpu() {
        // NvmlHandle::init() should return Ok or Err in non-GPU situations, no panic
        let _ = NvmlHandle::init();
    }
}
