use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct VftRegistry {
    user_vft: HashMap<String, f64>,
    pub global_vt: f64,
    max_done: f64,
}

impl VftRegistry {
    pub fn assign(&mut self, user_id: &str, hint: f64, weight: f64) -> f64 {
        let prev = self
            .user_vft
            .get(user_id)
            .copied()
            .unwrap_or(self.global_vt);
        let vft = prev.max(self.global_vt) + hint / weight.max(1e-9);
        self.user_vft.insert(user_id.to_string(), vft);
        vft
    }

    pub fn normalized(&self, vft: f64, p95_hint: f64) -> f64 {
        ((vft - self.global_vt) / (p95_hint * 1.5).max(1.0)).max(0.0)
    }

    pub fn advance_on_complete(&mut self, done_vft: f64, active_vfts: &[f64]) {
        self.max_done = self.max_done.max(done_vft);
        let next = if active_vfts.is_empty() {
            self.max_done
        } else {
            active_vfts
                .iter()
                .copied()
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(self.global_vt)
        };
        self.global_vt = self.global_vt.max(next);
    }

    pub fn allow_candidate(&self, vft: f64, p95_hint: f64) -> bool {
        vft < self.global_vt + p95_hint * 1.5
    }
}
