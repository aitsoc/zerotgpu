use anyhow::{Context, Result};

#[derive(Debug, Clone)]
pub struct GpuStats {
    pub utilization: f64,
    pub memory_used_mb: u64,
}

pub fn sample_gpu() -> Result<GpuStats> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match output {
        Ok(output) if output.status.success() => {
            let line = String::from_utf8(output.stdout).context("decode nvidia-smi output")?;
            let first = line.lines().next().unwrap_or("0,0");
            let mut parts = first.split(',').map(str::trim);
            let utilization = parts.next().unwrap_or("0").parse::<f64>().unwrap_or(0.0) / 100.0;
            let memory_used_mb = parts.next().unwrap_or("0").parse::<u64>().unwrap_or(0);
            Ok(GpuStats {
                utilization,
                memory_used_mb,
            })
        }
        _ => Ok(GpuStats {
            utilization: 0.0,
            memory_used_mb: 0,
        }),
    }
}
