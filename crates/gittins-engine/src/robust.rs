#[derive(Debug, Clone, Default)]
pub struct OverrunTracker {
    pub ewma_rate: f64,
    ewma_decay: f64,
    cusum: f64,
}

impl OverrunTracker {
    pub fn new() -> Self {
        Self {
            ewma_decay: 0.1,
            ..Default::default()
        }
    }

    pub fn update(&mut self, hint: f64, actual: f64) -> bool {
        let rate = (actual - hint) / hint.max(1.0);
        let old = self.ewma_rate;
        self.ewma_rate =
            ((1.0 - self.ewma_decay) * self.ewma_rate + self.ewma_decay * rate).clamp(-0.5, 3.0);
        let deviation = rate - old;
        self.cusum = (self.cusum + deviation - 0.5).max(0.0);
        if self.cusum > 5.0 {
            self.cusum = 0.0;
            true
        } else {
            false
        }
    }

    pub fn robust_denom(&self, lambda: f64) -> f64 {
        1.0 + lambda * self.ewma_rate.max(0.0)
    }
}
