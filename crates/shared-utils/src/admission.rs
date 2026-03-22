#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackpressureLevel {
    Normal,
    SoftThrottle,
    HardThrottle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionDecision {
    Allow,
    Reject,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PressureSnapshot {
    pub queue_depth: usize,
    pub cluster_load: f64,
    pub degraded_dispatches: usize,
    pub fallback_dispatches: usize,
}

pub fn evaluate_backpressure(snapshot: PressureSnapshot, soft_limit: usize) -> BackpressureLevel {
    if snapshot.queue_depth > soft_limit * 2
        || snapshot.cluster_load > 0.95
        || snapshot.fallback_dispatches > 0
        || snapshot.degraded_dispatches > soft_limit / 2
    {
        BackpressureLevel::HardThrottle
    } else if snapshot.queue_depth > soft_limit
        || snapshot.cluster_load > 0.80
        || snapshot.degraded_dispatches > 0
    {
        BackpressureLevel::SoftThrottle
    } else {
        BackpressureLevel::Normal
    }
}

pub fn backpressure_reason(snapshot: PressureSnapshot, soft_limit: usize) -> &'static str {
    if snapshot.fallback_dispatches > 0 {
        "fallback_dispatches_present"
    } else if snapshot.degraded_dispatches > soft_limit / 2 {
        "degraded_dispatches_exceeded"
    } else if snapshot.cluster_load > 0.95 {
        "cluster_load_critical"
    } else if snapshot.queue_depth > soft_limit * 2 {
        "queue_depth_critical"
    } else if snapshot.degraded_dispatches > 0 {
        "degraded_dispatches_present"
    } else if snapshot.cluster_load > 0.80 {
        "cluster_load_elevated"
    } else if snapshot.queue_depth > soft_limit {
        "queue_depth_elevated"
    } else {
        "normal"
    }
}

pub fn backpressure_level_label(level: BackpressureLevel) -> &'static str {
    match level {
        BackpressureLevel::Normal => "normal",
        BackpressureLevel::SoftThrottle => "soft_throttle",
        BackpressureLevel::HardThrottle => "hard_throttle",
    }
}

pub fn decide_admission(level: BackpressureLevel, tier: &str) -> AdmissionDecision {
    match (level, tier) {
        (BackpressureLevel::HardThrottle, "enterprise") => AdmissionDecision::Allow,
        (BackpressureLevel::HardThrottle, _) => AdmissionDecision::Reject,
        (BackpressureLevel::SoftThrottle, "free") => AdmissionDecision::Reject,
        (BackpressureLevel::SoftThrottle, _) => AdmissionDecision::Allow,
        (BackpressureLevel::Normal, _) => AdmissionDecision::Allow,
    }
}

pub fn admission_decision_label(decision: AdmissionDecision) -> &'static str {
    match decision {
        AdmissionDecision::Allow => "allow",
        AdmissionDecision::Reject => "reject",
    }
}
