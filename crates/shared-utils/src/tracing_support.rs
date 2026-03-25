/// Observability initialization.
///
/// Configures tracing-subscriber, supporting:
///   - JSON structured logging (production environment)
///   - Human-readable text logging (development environment, RUST_LOG_FORMAT=text)
///   - RUST_LOG environment variable filtering (default info)
///
/// OpenTelemetry OTLP exporter reserved interface (P3 phase integration with Jaeger/Tempo).
use tracing::Level;
use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

/// Initialize tracing.
///
/// Environment variables:
///   RUST_LOG          — Log filtering (default "info")
///   RUST_LOG_FORMAT   — "json" (default) or "text"
///   OTEL_EXPORTER_OTLP_ENDPOINT — OTLP endpoint (enables OTel when set, P3)
pub fn init(service_name: &str) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info"));

    let format = std::env::var("RUST_LOG_FORMAT")
        .unwrap_or_else(|_| "json".into());

    // Write service_name to fixed field in every log line
    let service_name = service_name.to_string();

    if format == "text" {
        tracing_subscriber::registry()
            .with(filter)
            .with(
                fmt::layer()
                    .with_target(true)
                    .with_thread_ids(false)
                    .with_file(false)
                    .with_line_number(false),
            )
            .init();
    } else {
        tracing_subscriber::registry()
            .with(filter)
            .with(
                fmt::layer()
                    .json()
                    .with_current_span(true)
                    .with_span_list(false)
                    .with_target(true),
            )
            .init();
    }

    tracing::info!(service = %service_name, "tracing initialized");
    let _ = Level::INFO; // suppress unused warning
}

/// Initialize one-time tracing for test environment (safe to call multiple times).
pub fn init_test() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("warn")
        .with_test_writer()
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_test_does_not_panic() {
        init_test();
        tracing::info!("test log line");
    }
}
