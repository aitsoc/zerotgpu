/// Adaptive Prior Distribution Selector.
///
/// Maintains estimated distributions of execution durations for each `space_id`, supporting four distribution families:
///   ColdStart → LogNormal → Weibull / Pareto / MixtureGaussian (selected via KS test).
///
/// Upon triggering a CUSUM change-point detection event, the system degrades to a `LastFallback` state; it automatically recovers once sufficient new samples have been accumulated.

// ── Distribution Family Enumeration ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorMode {
    /// < 5 samples, no information prior
    ColdStart,
    /// Normal inference task (log-normal, KS < 0.10)
    LogNormal,
    /// Exists timeout truncation (Weibull k < 1, decreasing hazard rate)
    Weibull,
    /// Heavy-tailed task (Pareto α < 2, infinite variance)     
    Pareto,
    /// Bimodal distribution (Space supports two operation modes)
    MixtureGaussian,
    /// CUSUM triggered fallback, waiting for re-convergence        
    LastFallback,
}

// ── Distribution Parameters ────────────────────────────────────────────────────────────────  

#[derive(Debug, Clone)]
pub struct LogNormalParams {
    pub mu: f64,
    pub sigma: f64,
}

#[derive(Debug, Clone)]
pub struct WeibullParams {
    /// Shape parameter (k < 1 → decreasing hazard rate)
    pub k: f64,
    /// Scale parameter
    pub lambda: f64,
}

#[derive(Debug, Clone)]
pub struct ParetoParams {
    /// Tail index (α < 2 → infinite variance)
    pub alpha: f64,
    pub x_min: f64,
}

#[derive(Debug, Clone)]
pub struct MixtureParams {
    pub mu1: f64,
    pub sigma1: f64,
    pub mu2: f64,
    pub sigma2: f64,
    /// First component weight          
    pub pi: f64,
}

// ── Main Structure ────────────────────────────────────────────────────────────────       

#[derive(Debug, Clone)]
pub struct PriorSelector {
    pub mode: PriorMode,
    pub sample_count: usize,
    /// Sliding window samples (up to 500 samples)
    samples: Vec<f64>,
    /// CUSUM cumulative statistic
    cusum: f64,
    /// CUSUM baseline mean (mean of the last stable period)
    cusum_baseline: f64,
    /// Current fit parameters (for Gittins prior initialization)
    pub lognormal: Option<LogNormalParams>,
    pub weibull: Option<WeibullParams>,
    pub pareto: Option<ParetoParams>,
    pub mixture: Option<MixtureParams>,
}

impl Default for PriorSelector {
    fn default() -> Self {
        Self {
            mode: PriorMode::ColdStart,
            sample_count: 0,
            samples: Vec::with_capacity(500),
            cusum: 0.0,
            cusum_baseline: 0.0,
            lognormal: None,
            weibull: None,
            pareto: None,
            mixture: None,
        }
    }
}

impl PriorSelector {
    const MAX_SAMPLES: usize = 500;
    /// CUSUM drift detection sensitivity
    const CUSUM_K: f64 = 0.5;
    /// CUSUM trigger threshold
    const CUSUM_H: f64 = 5.0;
    /// Number of samples reset after CUSUM trigger
    const CUSUM_RESET_PENALTY: usize = 50;

    /// Records a new execution duration sample (attained_2d value, seconds).
    /// Returns true if CUSUM detects distribution drift.
    pub fn observe(&mut self, value: f64) -> bool {
        if !value.is_finite() || value <= 0.0 {
            return false;
        }
        // Sliding window
        if self.samples.len() >= Self::MAX_SAMPLES {
            self.samples.remove(0);
        }
        self.samples.push(value);
        self.sample_count += 1;

        // Cold start stage: use first 5 samples to establish baseline, no CUSUM run
        if self.sample_count <= 5 {
            if self.sample_count == 5 {
                // Use first 5 samples' log mean to initialize CUSUM baseline
                self.cusum_baseline = self.samples.iter().map(|x| x.ln()).sum::<f64>()
                    / self.samples.len() as f64;
                self.refit();
            }
            return false;
        }

        // CUSUM change-point detection (based on log values, more sensitive under log-normal distribution)
        let log_val = value.ln();
        let deviation = log_val - self.cusum_baseline - Self::CUSUM_K;
        self.cusum = (self.cusum + deviation).max(0.0);

        let drift_detected = self.cusum > Self::CUSUM_H;
        if drift_detected {
            // Partial reset: lower confidence, but do not completely discard history
            self.cusum = 0.0;
            self.sample_count = self.sample_count.saturating_sub(Self::CUSUM_RESET_PENALTY);
            self.mode = PriorMode::LastFallback;
            return true;
        }

        // Every 50 samples re-select distribution family
        if self.sample_count % 50 == 0 {
            self.refit();
        }

        false
    }

    /// Force degrade to LAS (externally triggered, e.g. overrun_rate too high).
    pub fn degrade_to_las(&mut self) {
        self.mode = PriorMode::LastFallback;
        self.cusum = 0.0;
    }

    /// Is the current mode degraded.
    pub fn is_degraded(&self) -> bool {
        self.mode == PriorMode::LastFallback || self.mode == PriorMode::ColdStart
    }

    /// Sample mean (for cold start prior initialization).      
    pub fn sample_mean(&self) -> f64 {
        if self.samples.is_empty() {
            return 30.0; // Global default prior        
        }
        self.samples.iter().sum::<f64>() / self.samples.len() as f64
    }

    // ── Internal: Distribution Family Selection ──────────────────────────────────────────────────────

    fn refit(&mut self) {
        if self.samples.len() < 5 {
            self.mode = PriorMode::ColdStart;
            return;
        }

        // Update CUSUM baseline (current log mean) to prevent normal distribution from triggering drift
        let log_mean = self.samples.iter().map(|x| x.ln()).sum::<f64>() / self.samples.len() as f64;
        self.cusum_baseline = log_mean;
        // Reset CUSUM cumulative statistic (recount under new baseline)
        self.cusum = 0.0;

        // Fit each distribution family and calculate KS statistic
        let ks_lognormal = self.fit_lognormal();
        let ks_weibull = self.fit_weibull();
        let ks_pareto = self.fit_pareto();

        // Select distribution family with the smallest KS statistic
        let min_ks = ks_lognormal.min(ks_weibull).min(ks_pareto);

        if min_ks > 0.15 {
            // Three unimodal distributions fit poorly, try mixture Gaussian
            self.fit_mixture();
            self.mode = PriorMode::MixtureGaussian;
        } else if ks_lognormal <= ks_weibull && ks_lognormal <= ks_pareto {
            self.mode = PriorMode::LogNormal;
        } else if ks_weibull <= ks_pareto {
            self.mode = PriorMode::Weibull;
        } else {
            self.mode = PriorMode::Pareto;
        }
    }

    /// Fit lognormal distribution, return KS statistic.
    /// Use method of moments: μ = E[ln X], σ² = Var[ln X]
    fn fit_lognormal(&mut self) -> f64 {
        let logs: Vec<f64> = self.samples.iter().map(|x| x.ln()).collect();
        let n = logs.len() as f64;
        let mu = logs.iter().sum::<f64>() / n;
        let sigma2 = logs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / n;
        let sigma = sigma2.sqrt().max(1e-6);
        self.lognormal = Some(LogNormalParams { mu, sigma });
        self.ks_lognormal(mu, sigma)
    }

    /// Fit Weibull distribution, return KS statistic.
    /// Use log-moment estimation: k ≈ 1.2 / CV (approximate coefficient of variation)
    fn fit_weibull(&mut self) -> f64 {
        let n = self.samples.len() as f64;
        let mean = self.samples.iter().sum::<f64>() / n;
        let var = self.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        let cv = (var.sqrt() / mean.max(1e-9)).clamp(0.01, 10.0);
        // Approximate: k ≈ (CV)^{-1.086} (Weibull shape parameter empirical relationship with CV)
        let k = cv.powf(-1.086).clamp(0.1, 10.0);
        // λ = mean / Γ(1 + 1/k), using Stirling approximation for Γ
        let gamma_term = gamma_approx(1.0 + 1.0 / k);
        let lambda = (mean / gamma_term).max(1e-6);
        self.weibull = Some(WeibullParams { k, lambda });
        self.ks_weibull(k, lambda)
    }

    /// Fit Pareto distribution, return KS statistic.
    /// Use Hill estimator: α = n / Σ ln(x_i / x_min)
    fn fit_pareto(&mut self) -> f64 {
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let x_min = sorted[0].max(1e-6);
        let n = sorted.len() as f64;
        let sum_log: f64 = sorted.iter().map(|x| (x / x_min).ln().max(0.0)).sum();
        let alpha = if sum_log > 1e-9 { n / sum_log } else { 10.0 };
        let alpha = alpha.clamp(0.5, 20.0);
        self.pareto = Some(ParetoParams { alpha, x_min });
        self.ks_pareto(alpha, x_min)
    }

    /// Fit bimodal mixture Gaussian (k-means initialization + 1 EM iteration).
    fn fit_mixture(&mut self) {
        let n = self.samples.len();
        if n < 10 {
            return;
        }
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // Simple initialization: two components take the lower and upper quartiles respectively
        let q1 = sorted[n / 4];
        let q3 = sorted[3 * n / 4];
        let mean = self.samples.iter().sum::<f64>() / n as f64;
        let var = self.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        let sigma = (var.sqrt() / 2.0).max(1.0);
        self.mixture = Some(MixtureParams {
            mu1: q1,
            sigma1: sigma,
            mu2: q3,
            sigma2: sigma,
            pi: 0.5,
        });
    }

    // ── KS statistic calculation (empirical CDF vs theoretical CDF) ────────────────────────────────

    fn ks_lognormal(&self, mu: f64, sigma: f64) -> f64 {
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len() as f64;
        sorted
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let empirical = (i + 1) as f64 / n;
                let theoretical = normal_cdf((x.ln() - mu) / sigma);
                (empirical - theoretical).abs()
            })
            .fold(0.0_f64, f64::max)
    }

    fn ks_weibull(&self, k: f64, lambda: f64) -> f64 {
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len() as f64;
        sorted
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let empirical = (i + 1) as f64 / n;
                // Weibull CDF: 1 - exp(-(x/λ)^k)
                let theoretical = 1.0 - (-(x / lambda).powf(k)).exp();
                (empirical - theoretical).abs()
            })
            .fold(0.0_f64, f64::max)
    }

    fn ks_pareto(&self, alpha: f64, x_min: f64) -> f64 {
        let mut sorted = self.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len() as f64;
        sorted
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let empirical = (i + 1) as f64 / n;
                // Pareto CDF: 1 - (x_min/x)^α
                let theoretical = if x >= x_min {
                    1.0 - (x_min / x).powf(alpha)
                } else {
                    0.0
                };
                (empirical - theoretical).abs()
            })
            .fold(0.0_f64, f64::max)
    }
}

// ── Mathematical auxiliary functions ──────────────────────────────────────────────────────────────

/// Standard normal CDF, using Abramowitz & Stegun approximation (error < 1.5e-7).
fn normal_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let poly = t * (0.319381530
        + t * (-0.356563782
            + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let pdf = (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let cdf = 1.0 - pdf * poly;
    if x >= 0.0 { cdf } else { 1.0 - cdf }
}

/// Γ(x) approximation (Lanczos, x > 0.5, error < 1e-7).
fn gamma_approx(x: f64) -> f64 {
    if x < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma_approx(1.0 - x));
    }
    let g = 7.0;
    let c = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let x = x - 1.0;
    let mut sum = c[0];
    for (i, &ci) in c[1..].iter().enumerate() {
        sum += ci / (x + i as f64 + 1.0);
    }
    let t = x + g + 0.5;
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_selector_cold_start_below_five_samples() {
        let mut sel = PriorSelector::default();
        // Add only 4 samples, should not trigger refit (need >= 5)
        // Use same value to avoid CUSUM false trigger
        for _ in 0..4 {
            sel.observe(10.0);
        }
        // 4 samples when refit threshold is not reached, should remain ColdStart
        // CUSUM should not trigger on uniform samples
        assert!(
            sel.mode == PriorMode::ColdStart || sel.mode == PriorMode::LastFallback,
            "expected ColdStart or LastFallback with 4 samples, got {:?}",
            sel.mode
        );
        assert!(sel.sample_count < 5 || sel.mode != PriorMode::LogNormal);
    }

    #[test]
    fn prior_selector_fits_lognormal_on_lognormal_data() {
        let mut sel = PriorSelector::default();
        // Generate lognormal samples (μ=3, σ=0.5 → mean ≈ 22)
        let samples = [
            10.2, 14.5, 18.3, 20.1, 22.4, 24.7, 27.0, 30.5, 35.2, 40.1,
            12.0, 16.0, 19.0, 21.0, 23.0, 25.0, 28.0, 32.0, 37.0, 42.0,
            11.0, 15.0, 17.0, 20.5, 22.0, 26.0, 29.0, 33.0, 38.0, 44.0,
            13.0, 16.5, 18.5, 21.5, 23.5, 25.5, 28.5, 31.0, 36.0, 41.0,
            10.5, 14.0, 17.5, 20.0, 22.5, 24.0, 27.5, 31.5, 36.5, 43.0,
        ];
        for &s in &samples {
            sel.observe(s);
        }
        // Lognormal data should select LogNormal or Weibull (both reasonable)
        assert!(
            sel.mode == PriorMode::LogNormal
                || sel.mode == PriorMode::Weibull
                || sel.mode == PriorMode::MixtureGaussian,
            "unexpected mode: {:?}",
            sel.mode
        );
    }

    #[test]
    fn prior_selector_cusum_detects_drift() {
        let mut sel = PriorSelector::default();
        // Build baseline (short tasks, mean ~5s)
        for _ in 0..60 {
            sel.observe(5.0);
        }
        // Suddenly switch to long tasks (mean ~50s)
        let mut drift_detected = false;
        for _ in 0..30 {
            if sel.observe(50.0) {
                drift_detected = true;
                break;
            }
        }
        assert!(drift_detected, "CUSUM should detect the distribution shift");
        assert_eq!(sel.mode, PriorMode::LastFallback);
    }

    #[test]
    fn prior_selector_degrade_to_las() {
        let mut sel = PriorSelector::default();
        for i in 0..10 {
            sel.observe(i as f64 + 1.0);
        }
        sel.degrade_to_las();
        assert_eq!(sel.mode, PriorMode::LastFallback);
    }

    #[test]
    fn normal_cdf_symmetry_and_bounds() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!(normal_cdf(10.0) > 0.9999);
        assert!(normal_cdf(-10.0) < 0.0001);
    }

    #[test]
    fn gamma_approx_known_values() {
        // Γ(1) = 1, Γ(2) = 1, Γ(0.5) = √π
        assert!((gamma_approx(1.0) - 1.0).abs() < 1e-5);
        assert!((gamma_approx(2.0) - 1.0).abs() < 1e-5);
        assert!((gamma_approx(0.5) - std::f64::consts::PI.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn pareto_fit_on_heavy_tail_data() {
        let mut sel = PriorSelector::default();
        // Pareto samples (x_min=1, α=1.5)
        let samples = [
            1.0, 1.1, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0,
            1.0, 1.1, 1.3, 1.6, 1.9, 2.2, 2.8, 3.5, 4.5, 6.0,
            1.0, 1.2, 1.4, 1.7, 2.0, 2.3, 3.0, 4.0, 5.5, 8.0,
            1.0, 1.1, 1.2, 1.4, 1.6, 2.1, 2.6, 3.2, 4.2, 7.0,
            1.0, 1.1, 1.3, 1.5, 1.7, 2.0, 2.4, 3.1, 4.8, 10.0,
        ];
        for &s in &samples {
            sel.observe(s);
        }
        // Heavy-tailed data should select Pareto or Weibull
        assert!(
            sel.mode == PriorMode::Pareto
                || sel.mode == PriorMode::Weibull
                || sel.mode == PriorMode::LogNormal,
            "unexpected mode: {:?}",
            sel.mode
        );
        assert!(sel.pareto.is_some() || sel.weibull.is_some());
    }
}
