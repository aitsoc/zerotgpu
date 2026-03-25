# Repository Guidelines

## Project Structure & Module Organization

This repository is a compact Rust design workspace, not yet a full Cargo package.

- `lib.rs`: primary implementation of the ADAPT scheduler, including core types, scoring logic, quota handling, and inline tests.
- `ALGORITHM.md`: algorithm specification for ADAPT, including scheduling theory and scoring formulas.
- `ARCHITECTURE_v4_FINAL.md`: system-level architecture and deployment design for the broader ZeroGPU platform.

Keep new scheduler logic in `lib.rs` unless you first introduce `src/` and `tests/`. Update the Markdown specs alongside behavior changes.

## Build, Test, and Development Commands

There is no `Cargo.toml`, so use direct Rust tooling:

- `rustfmt lib.rs`: format the Rust source file.
- `rustc --edition=2021 --test lib.rs -o /tmp/zerotgpu-tests && /tmp/zerotgpu-tests`: compile and run the inline unit and async tests.
- `rustc --edition=2021 lib.rs`: quick syntax check; this may fail when external crates are needed.

If this becomes a Cargo crate, standardize on `cargo fmt`, `cargo clippy`, and `cargo test`.

## Coding Style & Naming Conventions

Use Rust conventions already present in `lib.rs`:

- Four-space indentation.
- `CamelCase` for types and enums, `snake_case` for functions, methods, fields, and tests.
- Keep public APIs small and explicit; prefer names such as `attained_2d`, `dynamic_alpha`, and `quota_multiplier`.
- Add short comments only where the scheduling math or a regression fix is not obvious from the code.

## Testing Guidelines

Tests live in the inline `mod tests` block near the end of `lib.rs`. Follow the existing pattern:

- Name tests after the behavior being protected, for example `urgency_exact_continuity_at_breakpoints`.
- Add regression tests for each bug fix or scoring rule change.
- Cover edge cases around NaN handling, monotonicity, fairness floors, quota limits, and EDF dispatch behavior.

## Commit & Pull Request Guidelines

Git history is not available here, so use a clean conventional style:

- Commit titles should be imperative and specific, for example `fix EDF batch dispatch ordering`.
- Keep commits focused: code, tests, and spec updates for one change should land together.
- PRs should include a short summary, impacted files, test evidence, and any updated algorithm or architecture docs.

## Documentation Sync

Any change to scoring, fairness, quotas, or queue behavior should update both `lib.rs` and the relevant design doc.
