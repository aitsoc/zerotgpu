/// Prometheus metric registration.
///
/// Three layers of metrics:
///   Scheduling Performance: queue depth, dispatch latency, Gittins score distribution
///   Resource Status: Worker health, MIG utilization, backpressure level
///   Quota & Fairness: per-space overrun rate, prior mode, VFT slack
use prometheus::{
    register_gauge_vec_with_registry, register_histogram_with_registry,
    register_int_gauge_with_registry, register_int_gauge_vec_with_registry, Gauge, GaugeVec,
    Histogram, HistogramOpts, IntGauge, IntGaugeVec, Opts, Registry,
};

#[derive(Clone)]
pub struct Metrics {
    pub registry: Registry,

    // ── Scheduling Performance ───────────────────────────────────────────────
    /// Current queue depth (soft queue + hard queue)
    pub queue_depth: IntGauge,
    /// Dispatch end-to-end latency (seconds)
    pub dispatch_latency: Histogram,
    /// Scheduler loop execution time (seconds)
    pub scheduler_loop_duration: Histogram,

    // ── Resource Status ──────────────────────────────────────────────────────
    /// Worker Pool healthy worker count
    pub worker_pool_health: IntGauge,
    /// Per-worker restart count {worker_id}
    pub worker_restarts: IntGaugeVec,
    /// Cluster load (0.0–1.0)
    pub cluster_load: Gauge,
    /// Backpressure level {level="normal|soft_throttle|hard_throttle"}
    pub backpressure_level: IntGaugeVec,

    // ── Quota & Fairness ─────────────────────────────────────────────────────
    /// Per-space overrun rate EWMA {space_id}
    pub overrun_rate: GaugeVec,
    /// Per-space current prior mode {space_id, mode}
    pub prior_mode: IntGaugeVec,
    /// Per-space whether in LAS degradation {space_id}
    pub las_degraded: IntGaugeVec,
    /// Per-space Gittins confidence {space_id}
    pub gittins_confidence: GaugeVec,
    /// VFT candidate set coverage (fairness health)
    pub vft_slack_ratio: Gauge,
}

impl Metrics {
    pub fn new(prefix: &str) -> Self {
        let registry = Registry::new();

        macro_rules! int_gauge {
            ($name:expr, $help:expr) => {
                register_int_gauge_with_registry!(
                    Opts::new(format!("{prefix}_{}", $name), $help),
                    registry
                )
                .unwrap()
            };
        }
        macro_rules! gauge {
            ($name:expr, $help:expr) => {
                prometheus::register_gauge_with_registry!(
                    Opts::new(format!("{prefix}_{}", $name), $help),
                    registry
                )
                .unwrap()
            };
        }
        macro_rules! int_gauge_vec {
            ($name:expr, $help:expr, $labels:expr) => {
                register_int_gauge_vec_with_registry!(
                    Opts::new(format!("{prefix}_{}", $name), $help),
                    $labels,
                    registry
                )
                .unwrap()
            };
        }
        macro_rules! gauge_vec {
            ($name:expr, $help:expr, $labels:expr) => {
                register_gauge_vec_with_registry!(
                    Opts::new(format!("{prefix}_{}", $name), $help),
                    $labels,
                    registry
                )
                .unwrap()
            };
        }
        macro_rules! histogram {
            ($name:expr, $help:expr, $buckets:expr) => {
                register_histogram_with_registry!(
                    HistogramOpts::new(format!("{prefix}_{}", $name), $help)
                        .buckets($buckets),
                    registry
                )
                .unwrap()
            };
        }

        Self {
            queue_depth: int_gauge!("queue_depth", "Current scheduler queue depth"),
            dispatch_latency: histogram!(
                "dispatch_latency_seconds",
                "End-to-end dispatch latency",
                vec![0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
            ),
            scheduler_loop_duration: histogram!(
                "scheduler_loop_duration_seconds",
                "Scheduler loop execution time",
                vec![0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
            ),
            worker_pool_health: int_gauge!("worker_pool_health", "Healthy worker count"),
            worker_restarts: int_gauge_vec!(
                "worker_restarts_total",
                "Worker process restart count",
                &["worker_id"]
            ),
            cluster_load: gauge!("cluster_load", "Average cluster GPU utilization"),
            backpressure_level: int_gauge_vec!(
                "backpressure_level",
                "Current backpressure level (1=active)",
                &["level"]
            ),
            overrun_rate: gauge_vec!(
                "overrun_rate",
                "Per-space EWMA overrun rate",
                &["space_id"]
            ),
            prior_mode: int_gauge_vec!(
                "prior_mode",
                "Per-space current prior distribution mode (1=active)",
                &["space_id", "mode"]
            ),
            las_degraded: int_gauge_vec!(
                "las_degraded",
                "Per-space LAS degradation flag",
                &["space_id"]
            ),
            gittins_confidence: gauge_vec!(
                "gittins_confidence",
                "Per-space Gittins confidence [0,1]",
                &["space_id"]
            ),
            vft_slack_ratio: gauge!("vft_slack_ratio", "VFT candidate set coverage ratio"),
            registry,
        }
    }

    /// Update backpressure level metric (only current level is 1, others are 0).
    pub fn set_backpressure(&self, level: &str) {
        for l in &["normal", "soft_throttle", "hard_throttle"] {
            self.backpressure_level
                .with_label_values(&[l])
                .set(if *l == level { 1 } else { 0 });
        }
    }

    /// Update per-space prior mode metrics.
    pub fn set_prior_mode(&self, space_id: &str, mode: &str) {
        for m in &[
            "cold_start",
            "log_normal",
            "weibull",
            "pareto",
            "mixture_gaussian",
            "las_fallback",
        ] {
            self.prior_mode
                .with_label_values(&[space_id, m])
                .set(if *m == mode { 1 } else { 0 });
        }
    }

    /// Render Prometheus text format.
    pub fn render(&self) -> String {
        use prometheus::Encoder;
        let encoder = prometheus::TextEncoder::new();
        let mut buf = Vec::new();
        encoder.encode(&self.registry.gather(), &mut buf).unwrap();
        String::from_utf8(buf).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_render_contains_expected_names() {
        let m = Metrics::new("zerotgpu_test");
        m.queue_depth.set(5);
        m.worker_pool_health.set(7);
        m.cluster_load.set(0.42);
        m.set_backpressure("normal");
        m.set_prior_mode("space-a", "log_normal");
        m.overrun_rate.with_label_values(&["space-a"]).set(0.1);
        m.gittins_confidence.with_label_values(&["space-a"]).set(0.85);
        m.vft_slack_ratio.set(0.9);

        let output = m.render();
        assert!(output.contains("zerotgpu_test_queue_depth 5"));
        assert!(output.contains("zerotgpu_test_worker_pool_health 7"));
        assert!(output.contains("zerotgpu_test_cluster_load 0.42"));
        assert!(output.contains("level=\"normal\""));
        assert!(output.contains("zerotgpu_test_overrun_rate"));
        assert!(output.contains("zerotgpu_test_gittins_confidence"));
        assert!(output.contains("zerotgpu_test_vft_slack_ratio"));
    }

    #[test]
    fn backpressure_only_one_level_active() {
        let m = Metrics::new("zerotgpu_bp");
        m.set_backpressure("soft_throttle");
        let output = m.render();
        // soft_throttle=1, others=0
        assert!(output.contains("level=\"soft_throttle\"} 1"));
        assert!(output.contains("level=\"normal\"} 0"));
        assert!(output.contains("level=\"hard_throttle\"} 0"));
    }
}
