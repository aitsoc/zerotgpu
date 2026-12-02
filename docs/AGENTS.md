# ZeroTGPU Repository Guidelines

## Project Structure & Module Organization

This repository is a Cargo workspace declared in `Cargo.toml`.

- `crates/api-gateway/`: HTTP routes, API contracts, and SSE.
- `crates/global-scheduler/`: queueing, dispatch, and cluster state.
- `crates/node-agent/`: node-local execution and worker supervision.
- `crates/gittins-engine/`: scheduling policy and scoring.
- `crates/proto-definitions/`: gRPC/protobuf contracts.
- `crates/runtime-bridge/`: CUDA/NVML boundary.
- `crates/shared-utils/`: shared configuration, tracing, and metrics.
- `worker-runtime/`: Python worker and model adapters.
- `python-sdk/`: experimental SDK, not a drop-in replacement for official
  Hugging Face `spaces`.
- `docs/HF_ZEROGPU_COMPAT_SPEC.md`: compatibility target, gap analysis, and
  phased acceptance criteria.

## Build, Test, and Development Commands

- `cargo fmt --all -- --check`: check Rust formatting.
- `cargo test --workspace`: run Rust workspace tests.
- `cargo clippy --workspace --all-targets`: run Rust lint checks.
- `python3 worker-runtime/test_python_worker.py`: run Python worker tests.
- `python3 worker-runtime/test_torch_adapter.py`: run Torch adapter tests.

Cargo commands may require access to the configured Cargo registry and
configuration. If the sandbox denies that access, report the exact blocked
path; do not retry through another tool.

## Coding Style & Naming Conventions

Use existing crate-local Rust and Python conventions:

- Four-space indentation.
- `CamelCase` for types and enums, `snake_case` for functions, methods, fields, and tests.
- Keep public APIs small and explicit; prefer names such as `attained_2d`, `dynamic_alpha`, and `quota_multiplier`.
- Add short comments only where the scheduling math or a regression fix is not obvious from the code.

## Testing Guidelines

Add focused tests beside the affected crate or worker module. Rust tests follow
the owning crate's existing structure; Python worker tests live under
`worker-runtime/`.

- Name tests after the behavior being protected.
- Add regression tests for each behavior change.
- Cover relevant edge cases around scheduler ordering, quota/lease behavior,
  worker failures, and explicit runtime configuration.

## Commit & Pull Request Guidelines

Git history is not available here, so use a clean conventional style:

- Commit titles should be imperative and specific, for example `fix EDF batch dispatch ordering`.
- Keep commits focused: code, tests, and spec updates for one change should land together.
- PRs should include a short summary, impacted files, test evidence, and any updated algorithm or architecture docs.

## Documentation Sync

Any change to scoring, fairness, quota, lease, Device API, or worker behavior
must update the relevant normative design document and conformance tests.
