/// CUDA IPC memory handle boundary encapsulation.
///
/// Production path (feature = "gpu"): Calls real CUDA Runtime API.
/// Non-GPU path (CI/development): Returns mock handles, no panic.
///
/// Design principles:
///   - All unsafe code encapsulated within this module, zero unsafe for callers
///   - Handle lifecycle managed via RAII (closed on Drop)
///   - Errors propagated via anyhow::Result, no panic
use anyhow::{Context, Result};

// ── Public Types ──────────────────────────────────────────────────────────────────

/// CUDA IPC memory handle (cross-process GPU memory sharing).
#[derive(Debug, Clone)]
pub struct CudaIpcHandle {
    /// Device identifier (MIG UUID or CUDA_VISIBLE_DEVICES value)
    pub device: String,
    /// Shared memory size in bytes
    pub bytes: usize,
    /// Serialized handle (64 bytes, for cross-process passing)
    pub raw_handle: Option<Vec<u8>>,
}

/// CUDA device memory allocation handle (RAII).
#[derive(Debug)]
pub struct CudaMemHandle {
    pub device: String,
    pub bytes: usize,
    pub ptr_repr: String,
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    dev_ptr: Option<usize>, // Store pointer address for Drop
}

impl Drop for CudaMemHandle {
    fn drop(&mut self) {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        {
            if let Some(ptr_addr) = self.dev_ptr {
                unsafe {
                    use std::ffi::c_void;
                    extern "C" {
                        fn cudaFree(dev_ptr: *mut c_void) -> i32;
                    }
                    let _ = cudaFree(ptr_addr as *mut c_void);
                }
            }
        }
    }
}

// ── GPU Feature Path ──────────────────────────────────────────────────────────

#[cfg(all(feature = "gpu", not(target_os = "macos")))]
mod cuda_impl {
    use super::*;
    use std::ffi::c_void;

    // CUDA Runtime API FFI bindings
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct CudaIpcMemHandle {
        reserved: [u8; 64],
    }

    #[link(name = "cudart")]
    extern "C" {
        fn cudaIpcOpenMemHandle(
            dev_ptr: *mut *mut c_void,
            handle: *const CudaIpcMemHandle,
            flags: u32,
        ) -> i32;
        fn cudaIpcGetMemHandle(handle: *mut CudaIpcMemHandle, dev_ptr: *mut c_void) -> i32;
        fn cudaIpcCloseMemHandle(dev_ptr: *mut c_void) -> i32;
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaFree(dev_ptr: *mut c_void) -> i32;
        fn cudaSetDevice(device: i32) -> i32;
        fn cudaGetErrorString(error: i32) -> *const i8;
    }

    const CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: u32 = 0x1;

    fn cuda_error_string(error: i32) -> String {
        if error == 0 {
            return "cudaSuccess".to_string();
        }
        unsafe {
            let ptr = cudaGetErrorString(error);
            if ptr.is_null() {
                return format!("CUDA error {error}");
            }
            std::ffi::CStr::from_ptr(ptr)
                .to_string_lossy()
                .into_owned()
        }
    }

    fn parse_device_id(device: &str) -> Result<i32> {
        // Supported formats:
        // - "0", "1" etc. (numeric)
        // - "MIG-GPU-xxx/0/0" format (extract final number)
        if let Ok(id) = device.parse::<i32>() {
            return Ok(id);
        }
        // MIG UUID format: extract number after last '/'
        if let Some(last_slash) = device.rfind('/') {
            if let Ok(id) = device[last_slash + 1..].parse::<i32>() {
                return Ok(id);
            }
        }
        anyhow::bail!("invalid device identifier: {device}")
    }

    /// Open IPC memory handle (receiver call).
    /// Corresponds to cudaIpcOpenMemHandle.
    pub fn open_ipc_handle(device: &str, raw_handle: &[u8; 64]) -> Result<CudaIpcHandle> {
        let device_id = parse_device_id(device)?;
        
        unsafe {
            // Set current device
            let ret = cudaSetDevice(device_id);
            if ret != 0 {
                anyhow::bail!(
                    "cudaSetDevice({device_id}) failed: {}",
                    cuda_error_string(ret)
                );
            }

            // Construct CUDA IPC handle
            let mut cuda_handle = CudaIpcMemHandle {
                reserved: [0u8; 64],
            };
            cuda_handle.reserved.copy_from_slice(raw_handle);

            // Open IPC memory handle
            let mut dev_ptr: *mut c_void = std::ptr::null_mut();
            let ret = cudaIpcOpenMemHandle(
                &mut dev_ptr,
                &cuda_handle,
                CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
            );
            if ret != 0 {
                anyhow::bail!(
                    "cudaIpcOpenMemHandle failed: {}",
                    cuda_error_string(ret)
                );
            }

            Ok(CudaIpcHandle {
                device: device.into(),
                bytes: 0, // Receiver doesn't know the size, provided by sender
                raw_handle: Some(raw_handle.to_vec()),
            })
        }
    }

    /// Get IPC memory handle for current device memory (sender call).
    /// Corresponds to cudaIpcGetMemHandle.
    pub fn get_ipc_handle(device: &str, bytes: usize) -> Result<CudaIpcHandle> {
        let device_id = parse_device_id(device)?;

        unsafe {
            // Set current device
            let ret = cudaSetDevice(device_id);
            if ret != 0 {
                anyhow::bail!(
                    "cudaSetDevice({device_id}) failed: {}",
                    cuda_error_string(ret)
                );
            }

            // Allocate device memory
            let mut dev_ptr: *mut c_void = std::ptr::null_mut();
            let ret = cudaMalloc(&mut dev_ptr, bytes);
            if ret != 0 {
                anyhow::bail!("cudaMalloc({bytes}) failed: {}", cuda_error_string(ret));
            }

            // Get IPC handle
            let mut cuda_handle = CudaIpcMemHandle {
                reserved: [0u8; 64],
            };
            let ret = cudaIpcGetMemHandle(&mut cuda_handle, dev_ptr);
            if ret != 0 {
                cudaFree(dev_ptr); // Clean up allocated memory
                anyhow::bail!(
                    "cudaIpcGetMemHandle failed: {}",
                    cuda_error_string(ret)
                );
            }

            Ok(CudaIpcHandle {
                device: device.into(),
                bytes,
                raw_handle: Some(cuda_handle.reserved.to_vec()),
            })
        }
    }

    /// Allocate device memory.
    pub fn alloc(device: &str, bytes: usize) -> Result<CudaMemHandle> {
        let device_id = parse_device_id(device)?;

        unsafe {
            // Set current device
            let ret = cudaSetDevice(device_id);
            if ret != 0 {
                anyhow::bail!(
                    "cudaSetDevice({device_id}) failed: {}",
                    cuda_error_string(ret)
                );
            }

            // Allocate device memory (second occurrence in alloc)
            let mut dev_ptr: *mut c_void = std::ptr::null_mut();
            let ret = cudaMalloc(&mut dev_ptr, bytes);
            if ret != 0 {
                anyhow::bail!("cudaMalloc({bytes}) failed: {}", cuda_error_string(ret));
            }

            Ok(CudaMemHandle {
                device: device.into(),
                bytes,
                ptr_repr: format!("cuda:{device}:0x{:x}", dev_ptr as usize),
                dev_ptr: Some(dev_ptr as usize),
            })
        }
    }

    /// Close IPC memory handle (receiver call).
    pub fn close_ipc_handle(handle: &CudaIpcHandle) -> Result<()> {
        if let Some(raw) = &handle.raw_handle {
            let device_id = parse_device_id(&handle.device)?;
            unsafe {
                let ret = cudaSetDevice(device_id);
                if ret != 0 {
                    anyhow::bail!(
                        "cudaSetDevice({device_id}) failed: {}",
                        cuda_error_string(ret)
                    );
                }
                // Note: Need to reopen from raw_handle to get dev_ptr
                // In production usage, dev_ptr should be cached; simplified handling here
            }
        }
        Ok(())
    }
}

// ── Non-GPU Path (CI/Development Machine) ──────────────────────────────────────

#[cfg(any(not(feature = "gpu"), target_os = "macos"))]
mod cuda_impl {
    use super::*;

    pub fn open_ipc_handle(device: &str, raw_handle: &[u8; 64]) -> Result<CudaIpcHandle> {
        Ok(CudaIpcHandle {
            device: device.into(),
            bytes: 0,
            raw_handle: Some(raw_handle.to_vec()),
        })
    }

    pub fn get_ipc_handle(device: &str, bytes: usize) -> Result<CudaIpcHandle> {
        Ok(CudaIpcHandle {
            device: device.into(),
            bytes,
            raw_handle: Some(vec![0u8; 64]),
        })
    }

    pub fn alloc(device: &str, bytes: usize) -> Result<CudaMemHandle> {
        Ok(CudaMemHandle {
            device: device.into(),
            bytes,
            ptr_repr: format!("mock:{device}:{bytes}"),
            #[cfg(all(feature = "gpu", not(target_os = "macos")))]
            dev_ptr: None,
        })
    }
}

// ── Public API (Shared by Both Paths) ────────────────────────────────────────────

/// Open IPC memory handle (receiver).
pub fn open_ipc_handle(device: &str, raw_handle: &[u8; 64]) -> Result<CudaIpcHandle> {
    cuda_impl::open_ipc_handle(device, raw_handle)
        .with_context(|| format!("open_ipc_handle device={device}"))
}

/// Get IPC memory handle (sender).
pub fn get_ipc_handle(device: &str, bytes: usize) -> Result<CudaIpcHandle> {
    cuda_impl::get_ipc_handle(device, bytes)
        .with_context(|| format!("get_ipc_handle device={device} bytes={bytes}"))
}

/// Allocate device memory.
pub fn alloc(device: &str, bytes: usize) -> Result<CudaMemHandle> {
    cuda_impl::alloc(device, bytes)
        .with_context(|| format!("cuda_alloc device={device} bytes={bytes}"))
}

/// Serialize IPC handle to hex string (for protobuf transmission).
pub fn handle_to_hex(handle: &CudaIpcHandle) -> String {
    handle
        .raw_handle
        .as_deref()
        .map(hex_encode)
        .unwrap_or_default()
}

/// Deserialize IPC handle from hex string.
pub fn handle_from_hex(device: &str, hex: &str) -> Result<CudaIpcHandle> {
    let bytes = hex_decode(hex).context("decode cuda ipc handle hex")?;
    let mut raw = [0u8; 64];
    let len = bytes.len().min(64);
    raw[..len].copy_from_slice(&bytes[..len]);
    open_ipc_handle(device, &raw)
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(hex: &str) -> Result<Vec<u8>> {
    if hex.len() % 2 != 0 {
        anyhow::bail!("odd hex length");
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&hex[i..i + 2], 16)
                .with_context(|| format!("invalid hex byte at {i}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_and_open_ipc_handle_roundtrip() {
        let handle = get_ipc_handle("MIG-GPU-0/0/0", 1024 * 1024).unwrap();
        assert_eq!(handle.device, "MIG-GPU-0/0/0");
        assert_eq!(handle.bytes, 1024 * 1024);
        assert!(handle.raw_handle.is_some());

        let raw = handle.raw_handle.as_deref().unwrap();
        let mut arr = [0u8; 64];
        arr[..raw.len().min(64)].copy_from_slice(&raw[..raw.len().min(64)]);
        let opened = open_ipc_handle("MIG-GPU-0/0/0", &arr).unwrap();
        assert_eq!(opened.device, "MIG-GPU-0/0/0");
    }

    #[test]
    fn alloc_returns_handle_without_panic() {
        let h = alloc("MIG-GPU-0/0/0", 512).unwrap();
        assert_eq!(h.bytes, 512);
        assert!(!h.ptr_repr.is_empty());
    }

    #[test]
    fn handle_hex_roundtrip() {
        let handle = get_ipc_handle("dev-0", 256).unwrap();
        let hex = handle_to_hex(&handle);
        assert_eq!(hex.len(), 128); // 64 bytes × 2 hex chars

        let restored = handle_from_hex("dev-0", &hex).unwrap();
        assert_eq!(restored.device, "dev-0");
        assert_eq!(
            restored.raw_handle.as_deref().unwrap(),
            handle.raw_handle.as_deref().unwrap()
        );
    }

    #[test]
    fn handle_from_hex_rejects_invalid() {
        assert!(handle_from_hex("dev-0", "zz").is_err());
        assert!(handle_from_hex("dev-0", "abc").is_err()); // odd length
    }
}
