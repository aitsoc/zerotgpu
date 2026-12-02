use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/device_access.bpf.c");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    let output = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set"))
        .join("zerotgpu_device_access.bpf.o");
    let status = Command::new(env::var_os("CLANG").unwrap_or_else(|| "clang".into()))
        .args([
            "-target",
            "bpfel",
            "-O2",
            "-g",
            "-c",
            "src/device_access.bpf.c",
            "-o",
        ])
        .arg(&output)
        .status()
        .expect("clang is required to build the Linux cgroup-device eBPF program");
    assert!(
        status.success(),
        "failed to compile cgroup-device eBPF program"
    );
    println!(
        "cargo:rustc-env=ZEROTGPU_DEVICE_BPF_OBJECT={}",
        output.display()
    );
}
