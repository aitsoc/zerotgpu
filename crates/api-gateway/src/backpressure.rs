pub use shared_utils::admission::{AdmissionDecision, BackpressureLevel, decide_admission};
use shared_utils::admission::{PressureSnapshot, evaluate_backpressure};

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
