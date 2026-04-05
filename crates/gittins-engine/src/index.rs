use std::cmp::Ordering;
use std::collections::VecDeque;

pub const B: usize = 20;

#[derive(Debug, Clone)]
pub struct AdaptiveBuckets {
    pub boundaries: Vec<f64>,
    pub freq: Vec<u64>,
    samples: VecDeque<f64>,
    max_samples: usize,
    pub sample_count: u64,
    last_rebuild: f64,
}

impl Default for AdaptiveBuckets {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveBuckets {
    pub fn new() -> Self {
        let boundaries = (0..=B).map(|i| i as f64 * 240.0 / B as f64).collect();
        Self {
            boundaries,
            freq: vec![0; B],
            samples: VecDeque::with_capacity(500),
            max_samples: 500,
            sample_count: 0,
            last_rebuild: 0.0,
        }
    }

    pub fn add_sample(&mut self, value: f64, now: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        if self.samples.len() >= self.max_samples {
            if let Some(old) = self.samples.pop_front() {
                let k = self.bucket_of(old);
                self.freq[k] = self.freq[k].saturating_sub(1);
            }
        }
        let k = self.bucket_of(value);
        self.freq[k] += 1;
        self.samples.push_back(value);
        self.sample_count += 1;
        if self.sample_count.is_multiple_of(50) || now - self.last_rebuild > 300.0 {
            self.rebuild(now);
        }
    }

    pub fn bucket_of(&self, value: f64) -> usize {
        Self::find_bucket(&self.boundaries, value)
    }

    pub fn confidence(&self) -> f64 {
        (1.0 - (-(self.sample_count as f64) / 30.0).exp()).clamp(0.0, 1.0)
    }

    pub fn cdf_conditional(&self, value: f64, bucket: usize) -> f64 {
        let start = self.bucket_of(value);
        let denom: u64 = self.freq[start..].iter().sum();
        if denom == 0 {
            return 1.0;
        }
        let numer: u64 = self.freq[start..=bucket.min(B - 1)].iter().sum();
        (numer as f64 / denom as f64).clamp(0.0, 1.0)
    }

    pub fn expected_remaining(&self, value: f64, tau: f64) -> f64 {
        if tau <= 0.0 {
            return 1e-12;
        }
        let start = self.bucket_of(value);
        let denom: u64 = self.freq[start..].iter().sum();
        if denom == 0 {
            return tau * 0.5;
        }
        let mut integral = 0.0;
        let mut t_prev = 0.0;
        let mut s_prev = 1.0;
        for k in start..B {
            let upper = self.boundaries[k + 1];
            let t_k = (upper - value).clamp(0.0, tau);
            if t_k <= t_prev {
                continue;
            }
            let cum: u64 = self.freq[start..=k].iter().sum();
            let surv = (1.0 - cum as f64 / denom as f64).clamp(0.0, 1.0);
            integral += (s_prev + surv) * 0.5 * (t_k - t_prev);
            t_prev = t_k;
            s_prev = surv;
            if t_k >= tau {
                break;
            }
        }
        if t_prev < tau {
            integral += s_prev * (tau - t_prev);
        }
        integral.max(1e-12)
    }

    fn rebuild(&mut self, now: f64) {
        if self.samples.len() < 10 {
            return;
        }
        let mut samples: Vec<f64> = self.samples.iter().copied().collect();
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let n = samples.len();
        let mut boundaries: Vec<f64> = (0..=B).map(|i| samples[(i * (n - 1)) / B]).collect();
        boundaries[B] = (samples[n - 1] * 1.5).max(boundaries[B]);
        let mut freq = vec![0; B];
        for &value in &self.samples {
            freq[Self::find_bucket(&boundaries, value)] += 1;
        }
        self.boundaries = boundaries;
        self.freq = freq;
        self.last_rebuild = now;
    }

    fn find_bucket(boundaries: &[f64], value: f64) -> usize {
        match boundaries[1..=B]
            .binary_search_by(|b| b.partial_cmp(&value).unwrap_or(Ordering::Equal))
        {
            Ok(i) | Err(i) => i.min(B - 1),
        }
    }
}

pub struct AdaptGittins;

impl AdaptGittins {
    pub fn compute(v: f64, buckets: &AdaptiveBuckets, confidence: f64) -> f64 {
        let gittins = Self::gittins_index(v, buckets);
        let las = Self::las_score(v);
        (confidence * gittins + (1.0 - confidence) * las).max(1e-12)
    }

    fn gittins_index(v: f64, buckets: &AdaptiveBuckets) -> f64 {
        if v >= buckets.boundaries[B] {
            return Self::las_score(v);
        }
        let start = buckets.bucket_of(v);
        let mut best = 0.0_f64;
        for k in start..B {
            let upper = buckets.boundaries[k + 1];
            let tau = upper - v;
            if tau <= 0.0 {
                continue;
            }
            let p = buckets.cdf_conditional(v, k);
            if p < 1e-12 {
                continue;
            }
            let expected = buckets.expected_remaining(v, tau);
            best = best.max(p / (expected / tau));
        }
        if best < 1e-12 {
            Self::las_score(v)
        } else {
            best
        }
    }

    fn las_score(v: f64) -> f64 {
        1.0 / (v + 1.0)
    }
}
