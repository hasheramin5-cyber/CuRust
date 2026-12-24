## Summary

Describe the change and why it is needed.

## Scope

- [ ] Rust (`crates/`)
- [ ] Native C++/CUDA (`crates/cuda-backend/native/`)
- [ ] Build / CI (`CMakeLists.txt`, `build.rs`, `.github/`)
- [ ] Documentation / Tests

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `CURUST_ENABLE_CUDA=OFF cargo test --workspace`
- [ ] `CURUST_REQUIRE_CUDA=1 cargo test --workspace` (if native CUDA changes were made and GPU hardware is available)

## Notes

Include hardware/CUDA toolkit details if reporting GPU test results, or note if only CPU-only checks were run.
