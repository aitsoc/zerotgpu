use prometheus::{Histogram, IntGauge, Registry};

#[derive(Clone)]
pub struct Metrics {
    pub registry: Registry,
    pub queue_depth: IntGauge,
    pub worker_pool_health: IntGauge,
    pub dispatch_latency: Histogram,
}

impl Metrics {
    pub fn new(prefix: &str) -> Self {
        let registry = Registry::new();
        let queue_depth =
            IntGauge::new(format!("{prefix}_queue_depth"), "Current queue depth").unwrap();
        let worker_pool_health =
            IntGauge::new(format!("{prefix}_worker_pool_health"), "Available workers").unwrap();
        let dispatch_latency = Histogram::with_opts(prometheus::HistogramOpts::new(
            format!("{prefix}_dispatch_latency_seconds"),
            "Dispatch latency",
        ))
        .unwrap();
        registry.register(Box::new(queue_depth.clone())).unwrap();
        registry
            .register(Box::new(worker_pool_health.clone()))
            .unwrap();
        registry
            .register(Box::new(dispatch_latency.clone()))
            .unwrap();
        Self {
            registry,
            queue_depth,
            worker_pool_health,
            dispatch_latency,
        }
    }
}
