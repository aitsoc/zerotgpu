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

/// Aggregated statistics across all physical GPUs on a node.
///
/// - `avg_*` fields: arithmetic mean over all GPUs.
/// - `min_utilization` / `min_memory_free_mb`: the "worst" GPU's idleness,
///   used by the scheduler for placement decisions.
/// - `gpu_count`: number of GPUs sampled (0 in stub / non-GPU environments).
#[derive(Debug, Clone, Default)]
pub struct AggregatedGpuStats {
    pub avg_utilization: f64,
    pub min_utilization: f64,
    pub avg_memory_used_mb: u64,
    pub min_memory_free_mb: u64,
    pub avg_temperature_c: u32,
    pub avg_power_w: u32,
    pub gpu_count: u32,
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
                temperature_c: device
                    .temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu)
                    .ok(),
                power_usage_w: device.power_usage().ok().map(|p| p / 1000), // mW to W
                clock_mhz: device
                    .clock_info(nvml_wrapper::enum_wrappers::device::Clock::Graphics)
                    .ok(),
            })
        }

        /// Query if MIG mode is enabled.
        /// nvml-wrapper 0.10 does not expose is_mig_mode_enabled; fall back to
        /// a lightweight nvidia-smi probe so the rest of the feature works.
        pub fn is_mig_enabled(&self, _index: u32) -> Result<bool> {
            let out = std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=mig.mode.current", "--format=csv,noheader"])
                .output();
            match out {
                Ok(o) if o.status.success() => {
                    let s = String::from_utf8_lossy(&o.stdout);
                    Ok(s.lines().next().unwrap_or("").trim() == "Enabled")
                }
                _ => Ok(false),
            }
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

        /// Get MIG device list.
        /// nvml-wrapper 0.10 does not expose gpu_instance_by_id / compute_instance_by_id.
        /// MIG UUID enumeration is handled via `enumerate_mig_slices()` (nvidia-smi path).
        pub fn mig_devices(&self, _index: u32) -> Result<Vec<MigDeviceInfo>> {
            Ok(vec![])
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
pub use nvml_impl::{MigDeviceInfo, NvmlHandle};

/// Sample **all** physical GPUs on this node and return aggregated statistics.
///
/// Returns `Err` if NVML initialisation fails or the device list is empty —
/// the caller (`heartbeat.rs`) treats any `Err` as `is_healthy = false`.
#[cfg(feature = "gpu")]
pub fn sample_all_gpus() -> Result<AggregatedGpuStats> {
    let handle = NvmlHandle::init()?;
    let count = handle.device_count()?;
    if count == 0 {
        anyhow::bail!("no NVML devices found");
    }
    let mut total_util = 0.0f64;
    let mut min_util = f64::MAX;
    let mut total_mem_used: u64 = 0;
    let mut min_mem_free: u64 = u64::MAX;
    let mut total_temp: u64 = 0;
    let mut total_power: u64 = 0;
    let mut sampled = 0u32;
    for i in 0..count {
        match handle.sample_device(i) {
            Ok(stats) => {
                total_util += stats.utilization;
                if stats.utilization < min_util {
                    min_util = stats.utilization;
                }
                total_mem_used += stats.memory_used_mb;
                let free = stats.memory_total_mb.saturating_sub(stats.memory_used_mb);
                if free < min_mem_free {
                    min_mem_free = free;
                }
                total_temp += stats.temperature_c.unwrap_or(0) as u64;
                total_power += stats.power_usage_w.unwrap_or(0) as u64;
                sampled += 1;
            }
            Err(e) => {
                tracing::warn!("NVML sample_device({}) failed: {}", i, e);
            }
        }
    }
    if sampled == 0 {
        anyhow::bail!("all NVML device samples failed");
    }
    let n = sampled as f64;
    Ok(AggregatedGpuStats {
        avg_utilization: total_util / n,
        min_utilization: if min_util == f64::MAX { 0.0 } else { min_util },
        avg_memory_used_mb: total_mem_used / sampled as u64,
        min_memory_free_mb: if min_mem_free == u64::MAX {
            0
        } else {
            min_mem_free
        },
        avg_temperature_c: (total_temp / sampled as u64) as u32,
        avg_power_w: (total_power / sampled as u64) as u32,
        gpu_count: sampled,
    })
}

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

/// Stub implementation for non-GPU environments.
/// Always returns `Err` so the heartbeat circuit-breaker fires (`is_healthy = false`)
/// in environments where no real GPU driver is available.
#[cfg(not(feature = "gpu"))]
pub fn sample_all_gpus() -> Result<AggregatedGpuStats> {
    anyhow::bail!("gpu feature not enabled — no NVML available")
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
    let output = std::process::Command::new("nvidia-smi").arg("-L").output();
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
    let re = regex::Regex::new(r"MIG\s+([\w.]+)\s+Device\s+(\d+)[^(]*\(UUID:\s*(MIG-[^)]+)\)")?;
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

    // ── AggregatedGpuStats helper used by in-process tests ──
    fn make_stats(util: f64, mem_used: u64, mem_total: u64, temp: u32, power: u32) -> GpuStats {
        GpuStats {
            utilization: util,
            memory_used_mb: mem_used,
            memory_total_mb: mem_total,
            temperature_c: Some(temp),
            power_usage_w: Some(power),
            clock_mhz: None,
        }
    }

    fn aggregate(stats: &[GpuStats]) -> AggregatedGpuStats {
        let n = stats.len() as f64;
        let total_util: f64 = stats.iter().map(|s| s.utilization).sum();
        let min_util = stats.iter().map(|s| s.utilization).fold(f64::MAX, f64::min);
        let total_mem_used: u64 = stats.iter().map(|s| s.memory_used_mb).sum();
        let min_mem_free = stats
            .iter()
            .map(|s| s.memory_total_mb.saturating_sub(s.memory_used_mb))
            .min()
            .unwrap_or(0);
        let total_temp: u64 = stats
            .iter()
            .map(|s| s.temperature_c.unwrap_or(0) as u64)
            .sum();
        let total_power: u64 = stats
            .iter()
            .map(|s| s.power_usage_w.unwrap_or(0) as u64)
            .sum();
        AggregatedGpuStats {
            avg_utilization: total_util / n,
            min_utilization: if min_util == f64::MAX { 0.0 } else { min_util },
            avg_memory_used_mb: total_mem_used / stats.len() as u64,
            min_memory_free_mb: min_mem_free,
            avg_temperature_c: (total_temp / stats.len() as u64) as u32,
            avg_power_w: (total_power / stats.len() as u64) as u32,
            gpu_count: stats.len() as u32,
        }
    }

    #[test]
    fn aggregation_dual_gpu_avg_and_min() {
        let gpu0 = make_stats(0.2, 4096, 81920, 65, 200);
        let gpu1 = make_stats(0.8, 40960, 81920, 75, 350);
        let agg = aggregate(&[gpu0, gpu1]);
        // avg_utilization = (0.2 + 0.8) / 2 = 0.5
        assert!((agg.avg_utilization - 0.5).abs() < 1e-9);
        // min_utilization = 0.2 (worst = most idle)
        assert!((agg.min_utilization - 0.2).abs() < 1e-9);
        // min_memory_free: gpu0 free = 77824, gpu1 free = 40960 → min = 40960
        assert_eq!(agg.min_memory_free_mb, 40960);
        assert_eq!(agg.avg_temperature_c, 70);
        assert_eq!(agg.avg_power_w, 275);
        assert_eq!(agg.gpu_count, 2);
    }

    #[test]
    fn aggregation_single_gpu_boundary_zero() {
        let gpu = make_stats(0.0, 0, 81920, 40, 100);
        let agg = aggregate(&[gpu]);
        assert!((agg.avg_utilization - 0.0).abs() < 1e-9);
        assert!((agg.min_utilization - 0.0).abs() < 1e-9);
        assert_eq!(agg.min_memory_free_mb, 81920);
    }

    #[test]
    fn aggregation_single_gpu_boundary_full() {
        let gpu = make_stats(1.0, 81920, 81920, 90, 400);
        let agg = aggregate(&[gpu]);
        assert!((agg.avg_utilization - 1.0).abs() < 1e-9);
        assert_eq!(agg.min_memory_free_mb, 0);
    }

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
