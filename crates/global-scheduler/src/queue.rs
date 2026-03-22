#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TotalOrdScore(f64);

impl TotalOrdScore {
    pub fn new(value: f64) -> Self {
        Self(if value.is_nan() || value < 0.0 {
            f64::NEG_INFINITY
        } else {
            value
        })
    }
}

impl Eq for TotalOrdScore {}

impl PartialOrd for TotalOrdScore {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TotalOrdScore {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}
