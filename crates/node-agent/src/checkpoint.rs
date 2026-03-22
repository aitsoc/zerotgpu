use std::fs;
use std::path::PathBuf;

use proto_definitions::gittins::CheckpointHandle;

pub fn save_checkpoint(job_id: &str, node_id: &str) -> CheckpointHandle {
    let mut path = PathBuf::from("/tmp/zerotgpu/checkpoints");
    let _ = fs::create_dir_all(&path);
    path.push(format!("{job_id}.ckpt"));
    let _ = fs::write(&path, format!("checkpoint job={job_id} node={node_id}\n"));
    CheckpointHandle {
        job_id: job_id.into(),
        node_id: node_id.into(),
        checkpoint_path: path.display().to_string(),
    }
}
