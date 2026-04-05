/// Dual-Bucket Quota System.
///
/// Token bucket (burst): Prevents instantaneous traffic spikes, automatically refills over time.
/// Sliding window (daily): Daily total limit, precise f64 tracking (avoids integer truncation errors).
///
/// Precise refund: Returns the difference (estimated - actual) after task completion,
/// using f64 instead of u64 to preserve decimal parts.
use gittins_engine::UserTier;

#[derive(Debug)]
pub struct QuotaBuckets {
    tier: UserTier,
    burst: f64,
    burst_max: f64,
    refill_rate: f64,
    last_refill: f64,
    /// Daily consumed quota (f64 precise tracking)
    daily_used: f64,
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
            daily_used: 0.0,
            window_start: now,
        }
    }

    /// Try to consume `cost` units of quota.
    /// Returns Ok(remaining_ratio) or Err(QuotaError).
    pub fn try_consume(&mut self, cost: f64, now: f64) -> Result<f64, QuotaError> {
        self.refresh(now);
        let daily_limit = self.daily_limit();
        if self.daily_used + cost > daily_limit {
            return Err(QuotaError::Daily);
        }
        if cost > self.burst {
            return Err(QuotaError::Burst);
        }
        self.burst -= cost;
        self.daily_used += cost;
        Ok(1.0 - self.daily_used / daily_limit)
    }

    /// Precise refund: returns the difference (estimated - actual).
    /// Uses f64 to preserve decimals, avoiding systematic quota loss from integer truncation.
    pub fn refund(&mut self, actual: f64, estimated: f64) {
        let delta = (estimated - actual).max(0.0);
        self.daily_used = (self.daily_used - delta).max(0.0);
        self.burst = (self.burst + delta).min(self.burst_max);
    }

    /// Current remaining quota ratio [0.0, 1.0].
    pub fn remaining_ratio(&self) -> f64 {
        let limit = self.daily_limit();
        (1.0 - self.daily_used / limit).clamp(0.0, 1.0)
    }

    /// Quota weight: linearly maps remaining ratio to [0.2, 1.0] for F-dimension fairness calculation.
    pub fn quota_weight(&self) -> f64 {
        let r = self.remaining_ratio();
        // Linear interpolation: r=0 → 0.2, r=1 → 1.0
        (0.2 + 0.8 * r).clamp(0.2, 1.0)
    }

    fn daily_limit(&self) -> f64 {
        match self.tier {
            UserTier::Free => 200.0,
            UserTier::Pro => 1_500.0,
            UserTier::Enterprise => 10_000.0,
        }
    }

    fn refresh(&mut self, now: f64) {
        let delta = (now - self.last_refill).max(0.0);
        self.burst = (self.burst + delta * self.refill_rate).min(self.burst_max);
        self.last_refill = now;
        if now - self.window_start >= 86_400.0 {
            self.daily_used = 0.0;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_consume_and_remaining_ratio() {
        let mut q = QuotaBuckets::new(UserTier::Pro, 0.0);
        let ratio = q.try_consume(100.0, 0.0).unwrap();
        assert!((ratio - (1.0 - 100.0 / 1500.0)).abs() < 1e-9);
    }

    #[test]
    fn quota_precise_refund_f64() {
        let mut q = QuotaBuckets::new(UserTier::Pro, 0.0);
        // Estimated 10.7s, actual 7.3s → refund 3.4s
        q.try_consume(10.7, 0.0).unwrap();
        q.refund(7.3, 10.7);
        // daily_used should be exactly 7.3, not integer-truncated 7
        assert!((q.daily_used - 7.3).abs() < 1e-9);
    }

    #[test]
    fn quota_refund_does_not_exceed_burst_max() {
        let mut q = QuotaBuckets::new(UserTier::Free, 0.0);
        q.try_consume(30.0, 0.0).unwrap();
        // Refund exceeds consumption, burst should not exceed burst_max
        q.refund(0.0, 30.0);
        assert!(q.burst <= q.burst_max);
    }

    #[test]
    fn quota_daily_limit_rejects_over_limit() {
        let mut q = QuotaBuckets::new(UserTier::Free, 0.0);
        // Free daily limit 200, burst 60 → consume 60 first (burst limit)
        let _ = q.try_consume(60.0, 0.0);
        // Replenish burst
        let _ = q.try_consume(0.0, 300.0); // Wait 300s for replenishment
                                           // Consume again until approaching daily limit
        let _ = q.try_consume(60.0, 300.0);
        let _ = q.try_consume(60.0, 600.0);
        let _ = q.try_consume(20.0, 900.0);
        // At this point daily_used = 200, further consumption should fail
        let result = q.try_consume(1.0, 900.0);
        assert!(matches!(result, Err(QuotaError::Daily)));
    }

    #[test]
    fn quota_weight_maps_remaining_to_range() {
        let mut q = QuotaBuckets::new(UserTier::Pro, 0.0);
        // Weight = 1.0 when fully allocated
        assert!((q.quota_weight() - 1.0).abs() < 1e-9);
        // Consume about half daily limit (750/1500), in two steps (each ≤ burst_max=300)
        // First consume 300, wait for burst replenishment, then consume another 300
        q.try_consume(300.0, 0.0).unwrap();
        q.try_consume(300.0, 300.0).unwrap(); // Wait 300s for burst replenishment
        let w = q.quota_weight();
        assert!(w > 0.2 && w < 1.0, "weight={w} not in (0.2, 1.0)");
    }

    #[test]
    fn quota_daily_window_resets_after_24h() {
        let mut q = QuotaBuckets::new(UserTier::Free, 0.0);
        // Free burst_max=60, consume 60
        q.try_consume(60.0, 0.0).unwrap();
        assert!(q.daily_used > 0.0);
        // Advance 24h+1s, window resets
        let _ = q.try_consume(0.0, 86_401.0);
        assert!(
            q.daily_used < 1.0,
            "daily_used should reset, got {}",
            q.daily_used
        );
    }
}
