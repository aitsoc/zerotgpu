#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigProfile {
    Large3g,
    XLarge7g,
}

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
    pub fn should_reconfigure(&self, xlarge_depth: usize, xlarge_p95_wait_secs: f64) -> bool {
        xlarge_depth > 5 && xlarge_p95_wait_secs > 120.0
    }
}
