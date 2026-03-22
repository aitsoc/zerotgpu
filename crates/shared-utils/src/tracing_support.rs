use tracing::Level;

pub fn init(service_name: &str) {
    let _ = (service_name, Level::INFO);
}
