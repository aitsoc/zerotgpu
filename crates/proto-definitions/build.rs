fn main() {
    tonic_build::configure()
        .type_attribute(".", "#[derive(serde::Serialize, serde::Deserialize)]")
        .build_server(true)
        .build_client(true)
        .compile_protos(
            &["proto/scheduler.proto", "proto/gittins.proto"],
            &["proto"],
        )
        .expect("compile protos");
}
