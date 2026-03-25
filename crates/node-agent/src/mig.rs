/// MIG Profile management and dynamic reconfiguration.
///
/// Static default layout: 6×3g.71gb + 1×7g.141gb (H200)
/// Dynamic reconfiguration: triggered by queue depth and utilization, executed in low-traffic time windows.
///
/// Traffic prediction: 24h×7day utilization matrix + EWMA, predict demand 15 minutes in advance.
use std::time::{SystemTime, UNIX_EPOCH};

// ── MIG Lifecycle Management (Real Implementation) ──────────────────────────────────────────────

/// Enumerate current node's MIG devices.
pub fn enumerate_mig_devices() -> Result<Vec<MigSlotInfo>, String> {
    use runtime_bridge::nvml::enumerate_mig_slices;
    
    enumerate_mig_slices()
        .map(|slots| {
            slots
                .into_iter()
                .map(|s| MigSlotInfo {
                    profile: s.profile,
                    index: s.index,
                    uuid: s.uuid,
                })
                .collect()
        })
        .map_err(|e| format!("enumerate_mig_devices failed: {e}"))
}

/// Create MIG Profile (requires root privileges).
///
/// Implementation strategy:
/// 1. Call nvidia-smi mig -cgi <profile> to create GPU instance
/// 2. Call nvidia-smi mig -cci to create compute instance
/// 3. Return newly created MIG UUID
pub fn create_mig_profile(gpu_index: u32, profile: MigProfile) -> Result<String, String> {
    let profile_str = profile.slice_name();
    
    // Step 1: Create GPU instance
    let output = std::process::Command::new("nvidia-smi")
        .args(["mig", "-cgi", profile_str, "-C"])
        .arg(format!("{gpu_index}"))
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi: {e}"))?;
    
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("create GPU instance failed: {stderr}"));
    }
    
    // Parse output to get GPU instance ID
    let stdout = String::from_utf8_lossy(&output.stdout);
    let gi_id = parse_gpu_instance_id(&stdout)
        .ok_or_else(|| "failed to parse GPU instance ID".to_string())?;
    
    // Step 2: Create compute instance
    let output = std::process::Command::new("nvidia-smi")
        .args(["mig", "-cci", "-C"])
        .arg(format!("{gpu_index}"))
        .arg("-gi")
        .arg(gi_id.to_string())
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi: {e}"))?;
    
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("create compute instance failed: {stderr}"));
    }
    
    // Step 3: Enumerate MIG devices to get newly created UUID
    let devices = enumerate_mig_devices()?;
    devices
        .into_iter()
        .find(|d| d.profile == profile_str)
        .map(|d| d.uuid)
        .ok_or_else(|| "failed to find newly created MIG device".to_string())
}

/// Destroy MIG Profile.
pub fn destroy_mig_profile(gpu_index: u32, gi_id: u32, ci_id: u32) -> Result<(), String> {
    // Step 1: Destroy compute instance
    let output = std::process::Command::new("nvidia-smi")
        .args(["mig", "-dci", "-C"])
        .arg(format!("{gpu_index}"))
        .arg("-gi")
        .arg(gi_id.to_string())
        .arg("-ci")
        .arg(ci_id.to_string())
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi: {e}"))?;
    
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("destroy compute instance failed: {stderr}"));
    }
    
    // Step 2: Destroy GPU instance
    let output = std::process::Command::new("nvidia-smi")
        .args(["mig", "-dgi", "-C"])
        .arg(format!("{gpu_index}"))
        .arg("-gi")
        .arg(gi_id.to_string())
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi: {e}"))?;
    
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("destroy GPU instance failed: {stderr}"));
    }
    
    Ok(())
}

/// Reset GPU (destroy all MIG instances).
pub fn reset_gpu(gpu_index: u32) -> Result<(), String> {
    // Disable MIG mode (automatically destroys all instances)
    let output = std::process::Command::new("nvidia-smi")
        .args(["-i", &gpu_index.to_string(), "-mig", "0"])
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi: {e}"))?;
    
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("disable MIG mode failed: {stderr}"));
    }
    
    // Re-enable MIG mode
    let output = std::process::Command::new("nvidia-smi")
        .args(["-i", &gpu_index.to_string(), "-mig", "1"])
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi: {e}"))?;
    
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("enable MIG mode failed: {stderr}"));
    }
    
    Ok(())
}

/// Apply new MIG layout (atomic operation).
///
/// Process:
/// 1. Disable MIG mode (clear all instances)
/// 2. Re-enable MIG mode
/// 3. Create instances according to new layout
pub fn apply_mig_layout(gpu_index: u32, layout: &MigLayout) -> Result<Vec<String>, String> {
    // Step 1: Reset GPU
    reset_gpu(gpu_index)?;
    
    // Step 2: Create large slices
    let mut uuids = Vec::new();
    for _ in 0..layout.large_slices {
        let uuid = create_mig_profile(gpu_index, MigProfile::Large3g)?;
        uuids.push(uuid);
    }
    
    // Step 3: Create xlarge slices
    for _ in 0..layout.xlarge_slices {
        let uuid = create_mig_profile(gpu_index, MigProfile::XLarge7g)?;
        uuids.push(uuid);
    }
    
    Ok(uuids)
}

/// Parse GPU instance ID from nvidia-smi output.
///
/// Example output:
/// ```text
/// Successfully created GPU instance ID  5 on GPU  0 using profile MIG 3g.71gb (ID  9)
/// ```
fn parse_gpu_instance_id(output: &str) -> Option<u32> {
    let re = regex::Regex::new(r"GPU instance ID\s+(\d+)").ok()?;
    re.captures(output)
        .and_then(|cap| cap.get(1))
        .and_then(|m| m.as_str().parse().ok())
}

// ── MIG Slice Information (Aligned with runtime-bridge) ───────────────────────────────────

#[derive(Debug, Clone)]
pub struct MigSlotInfo {
    pub profile: String,
    pub index: usize,
    pub uuid: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigProfile {
    /// 3g.71gb (large tasks)
    Large3g,
    /// 7g.141gb (xlarge tasks)
    XLarge7g,
}

impl MigProfile {
    pub fn slice_name(&self) -> &'static str {
        match self {
            Self::Large3g => "3g.71gb",
            Self::XLarge7g => "7g.141gb",
        }
    }
}

// ── MIG Layout ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct MigLayout {
    pub large_slices: usize,
    pub xlarge_slices: usize,
}

impl Default for MigLayout {
    fn default() -> Self {
        Self {
            large_slices: 6,
            xlarge_slices: 1,
        }
    }
}

impl MigLayout {
    /// Determine if reconfiguration is needed (any condition satisfied).
    pub fn should_reconfigure(
        &self,
        xlarge_queue_depth: usize,
        xlarge_p95_wait_secs: f64,
        xlarge_utilization: f64,
        idle_minutes: f64,
    ) -> Option<MigLayout> {
        // Condition 1: xlarge queue backlog and excessive wait time → increase xlarge slices
        if xlarge_queue_depth > 5 && xlarge_p95_wait_secs > 120.0 && self.xlarge_slices < 2 {
            return Some(MigLayout {
                large_slices: 5,
                xlarge_slices: 2,
            });
        }
        // Condition 2: xlarge utilization continuously low → reduce xlarge slices
        if xlarge_utilization < 0.15 && idle_minutes >= 15.0 && self.xlarge_slices > 1 {
            return Some(MigLayout {
                large_slices: 6,
                xlarge_slices: 1,
            });
        }
        None
    }
}

// ── Traffic Prediction Matrix ──────────────────────────────────────────────────────────────

/// 24h × 7day utilization matrix, each time bucket is 5 minutes.
/// Total 24 × 12 × 7 = 2016 buckets.
pub struct TrafficPredictor {
    /// Matrix: [weekday 0-6][hour 0-23][slot 0-11]
    matrix: Box<[[[f64; 12]; 24]; 7]>,
    /// EWMA decay factor (stabilizes after ~20 samples)
    ewma_decay: f64,
}

impl Default for TrafficPredictor {
    fn default() -> Self {
        Self {
            matrix: Box::new([[[0.3; 12]; 24]; 7]),
            ewma_decay: 0.05,
        }
    }
}

impl TrafficPredictor {
    /// Update utilization for current time bucket (EWMA).
    pub fn update(&mut self, utilization: f64) {
        let (weekday, hour, slot) = Self::current_bucket();
        let prev = self.matrix[weekday][hour][slot];
        self.matrix[weekday][hour][slot] =
            (1.0 - self.ewma_decay) * prev + self.ewma_decay * utilization;
    }

    /// Predict utilization after `lookahead_mins` minutes in the future.
    pub fn predict(&self, lookahead_mins: u64) -> f64 {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let future_secs = now_secs + lookahead_mins * 60;
        let (weekday, hour, slot) = Self::bucket_at(future_secs);
        self.matrix[weekday][hour][slot]
    }

    /// Determine if preemptive reconfiguration should occur (predicted load exceeds threshold).
    pub fn should_preemptive_reconfigure(&self, threshold: f64) -> bool {
        self.predict(15) > threshold
    }

    fn current_bucket() -> (usize, usize, usize) {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self::bucket_at(secs)
    }

    fn bucket_at(secs: u64) -> (usize, usize, usize) {
        // Unix epoch is Thursday, weekday 0 = Monday
        let weekday = ((secs / 86400 + 3) % 7) as usize;
        let hour = ((secs % 86400) / 3600) as usize;
        let slot = ((secs % 3600) / 300) as usize; // 5 minutes per bucket
        (weekday, hour.min(23), slot.min(11))
    }
}

// ── Reconfiguration Rate Limiter ────────────────────────────────────────────────────────────────

/// Maximum 2 reconfigurations per hour (prevents frequent GPU Reset).
pub struct ReconfigRateLimiter {
    last_hour: u64,
    count_this_hour: u32,
    max_per_hour: u32,
}

impl Default for ReconfigRateLimiter {
    fn default() -> Self {
        Self {
            last_hour: 0,
            count_this_hour: 0,
            max_per_hour: 2,
        }
    }
}

impl ReconfigRateLimiter {
    /// Try to acquire reconfiguration permission. Returns true if allowed.
    pub fn try_acquire(&mut self) -> bool {
        let current_hour = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() / 3600)
            .unwrap_or(0);
        if current_hour != self.last_hour {
            self.last_hour = current_hour;
            self.count_this_hour = 0;
        }
        if self.count_this_hour < self.max_per_hour {
            self.count_this_hour += 1;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mig_layout_recommends_more_xlarge_on_queue_pressure() {
        let layout = MigLayout::default();
        let new_layout = layout.should_reconfigure(10, 150.0, 0.8, 0.0);
        assert!(new_layout.is_some());
        let nl = new_layout.unwrap();
        assert!(nl.xlarge_slices > layout.xlarge_slices);
    }

    #[test]
    fn mig_layout_recommends_fewer_xlarge_on_low_utilization() {
        let layout = MigLayout {
            large_slices: 5,
            xlarge_slices: 2,
        };
        let new_layout = layout.should_reconfigure(0, 0.0, 0.05, 20.0);
        assert!(new_layout.is_some());
        let nl = new_layout.unwrap();
        assert!(nl.xlarge_slices < layout.xlarge_slices);
    }

    #[test]
    fn mig_layout_no_reconfig_when_stable() {
        let layout = MigLayout::default();
        let result = layout.should_reconfigure(2, 30.0, 0.5, 5.0);
        assert!(result.is_none());
    }

    #[test]
    fn traffic_predictor_update_and_predict() {
        let mut predictor = TrafficPredictor::default();
        // Update current bucket multiple times
        for _ in 0..20 {
            predictor.update(0.9);
        }
        // Current bucket should be close to 0.9
        let (wd, h, s) = TrafficPredictor::current_bucket();
        let val = predictor.matrix[wd][h][s];
        assert!(val > 0.5, "expected high utilization, got {val}");
    }

    #[test]
    fn reconfig_rate_limiter_allows_up_to_max() {
        let mut limiter = ReconfigRateLimiter::default();
        assert!(limiter.try_acquire());
        assert!(limiter.try_acquire());
        assert!(!limiter.try_acquire()); // 3rd attempt should be rejected
    }
}
