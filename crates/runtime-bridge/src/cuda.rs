use anyhow::{Context, Result};

#[derive(Debug, Clone)]
pub struct CudaHandle {
    pub device: String,
    pub bytes: usize,
    pub raw_handle: Option<String>,
}

pub fn open_ipc_handle(device: &str, bytes: usize) -> Result<CudaHandle> {
    let output = std::process::Command::new("sh")
        .arg("-lc")
        .arg(format!("printf 'cuda-ipc:{}:{}'", device, bytes))
        .output()
        .context("open cuda ipc handle command")?;
    let raw_handle = String::from_utf8(output.stdout).ok();
    Ok(CudaHandle {
        device: device.into(),
        bytes,
        raw_handle,
    })
}
