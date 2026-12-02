//! Read-only GPU inventory. NVIDIA GPU Operator owns MIG profile provisioning.

pub use runtime_bridge::nvml::MigSlotInfo;

/// Enumerate supported MIG instances and exclusive full-GPU resources.
pub fn enumerate_mig_devices() -> Result<Vec<MigSlotInfo>, String> {
    runtime_bridge::nvml::enumerate_mig_slices()
        .map_err(|error| format!("GPU inventory discovery failed: {error}"))
}
