pub use shared_utils::admission::{decide_admission, AdmissionDecision, BackpressureLevel};
use shared_utils::admission::{evaluate_backpressure, PressureSnapshot};

pub fn decide(
    queue_depth: usize,
    cluster_load: f64,
    degraded_dispatches: usize,
    fallback_dispatches: usize,
    soft_limit: usize,
) -> BackpressureLevel {
    evaluate_backpressure(
        PressureSnapshot {
            queue_depth,
            cluster_load,
            degraded_dispatches,
            fallback_dispatches,
        },
        soft_limit,
    )
}
