pub mod aot_cache;
pub mod checkpoint;
pub mod client;
pub mod container_runtime;
pub mod device_access;
pub mod heartbeat;
pub mod http;
pub mod image_manager;
pub mod managed_worker_pool;
pub mod mig;
pub mod reaper;
pub mod service;
pub mod uds;
pub mod worker_pool;
pub mod worker_supervisor;

pub(crate) fn hex_encode(bytes: impl AsRef<[u8]>) -> String {
    use std::fmt::Write;

    let bytes = bytes.as_ref();
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut encoded, "{byte:02x}").expect("writing to a String cannot fail");
    }
    encoded
}
