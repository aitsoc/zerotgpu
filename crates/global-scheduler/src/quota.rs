use gittins_engine::UserTier;

#[derive(Debug)]
pub struct QuotaBuckets {
    tier: UserTier,
    burst: f64,
    burst_max: f64,
    refill_rate: f64,
    last_refill: f64,
    daily_used: u64,
    window_start: f64,
}

impl QuotaBuckets {
    pub fn new(tier: UserTier, now: f64) -> Self {
        let burst_max = match tier {
            UserTier::Free => 60.0,
            UserTier::Pro => 300.0,
            UserTier::Enterprise => 600.0,
        };
        Self {
            tier,
            burst: burst_max,
            burst_max,
            refill_rate: burst_max / 300.0,
            last_refill: now,
            daily_used: 0,
            window_start: now,
        }
    }

    pub fn try_consume(&mut self, cost: u64, now: f64) -> Result<f64, QuotaError> {
        self.refresh(now);
        let daily_limit = match self.tier {
            UserTier::Free => 200,
            UserTier::Pro => 1_500,
            UserTier::Enterprise => 10_000,
        };
        if self.daily_used + cost > daily_limit {
            return Err(QuotaError::Daily);
        }
        if cost as f64 > self.burst {
            return Err(QuotaError::Burst);
        }
        self.burst -= cost as f64;
        self.daily_used += cost;
        Ok(1.0 - self.daily_used as f64 / daily_limit as f64)
    }

    pub fn refund(&mut self, actual: u64, estimated: u64) {
        let delta = estimated.saturating_sub(actual);
        self.daily_used = self.daily_used.saturating_sub(delta);
        self.burst = (self.burst + delta as f64).min(self.burst_max);
    }

    pub fn remaining_ratio(&self) -> f64 {
        let daily_limit = match self.tier {
            UserTier::Free => 200.0,
            UserTier::Pro => 1_500.0,
            UserTier::Enterprise => 10_000.0,
        };
        1.0 - self.daily_used as f64 / daily_limit
    }

    fn refresh(&mut self, now: f64) {
        let delta = (now - self.last_refill).max(0.0);
        self.burst = (self.burst + delta * self.refill_rate).min(self.burst_max);
        self.last_refill = now;
        if now - self.window_start >= 86_400.0 {
            self.daily_used = 0;
            self.window_start = now;
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum QuotaError {
    #[error("daily quota exceeded")]
    Daily,
    #[error("burst quota exceeded")]
    Burst,
}
