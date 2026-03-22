#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorMode {
    ColdStart,
    LogNormal,
    Weibull,
    Pareto,
    MixtureGaussian,
    LasFallback,
}

#[derive(Debug, Clone)]
pub struct PriorSelector {
    pub mode: PriorMode,
    pub sample_count: usize,
}

impl Default for PriorSelector {
    fn default() -> Self {
        Self {
            mode: PriorMode::ColdStart,
            sample_count: 0,
        }
    }
}

impl PriorSelector {
    pub fn observe(&mut self, value: f64) {
        if value.is_finite() && value > 0.0 {
            self.sample_count += 1;
        }
        self.mode = if self.sample_count < 5 {
            PriorMode::ColdStart
        } else {
            PriorMode::LogNormal
        };
    }

    pub fn degrade_to_las(&mut self) {
        self.mode = PriorMode::LasFallback;
    }
}
