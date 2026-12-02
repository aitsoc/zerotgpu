fn main() {
    tonic_prost_build::configure()
        .type_attribute(".", "#[derive(serde::Serialize, serde::Deserialize)]")
        .field_attribute(
            "zerotgpu.scheduler.NodeHeartbeat.mig_devices",
            "#[serde(default)]",
        )
        .build_server(true)
        .build_client(true)
        .compile_protos(
            &["proto/scheduler.proto", "proto/gittins.proto"],
            &["proto"],
        )
        .expect("compile protos");
}
