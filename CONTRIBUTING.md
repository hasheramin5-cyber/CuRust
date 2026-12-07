# Contributing to CuRust

Thank you for your interest in contributing to CuRust. Contributors do not need NVIDIA GPU hardware or a CUDA Toolkit installation to work on documentation, CI/tooling, `curust-core`, `curust-cpu-backend`, or CPU-only tests.

## Repository Architecture

CuRust is organized into four Rust workspace crates and two native layers:

- `crates/core` (`curust-core`): Backend-independent traits, error types, `LaunchConfig`, and validation.
- `crates/cpu-backend` (`curust-cpu-backend`): Pure-Rust CPU fallback implementation.
- `crates/cuda-backend` (`curust-cuda-backend`): `build.rs` CMake orchestration, `#[repr(C)]` FFI bindings, and safe RAII wrappers (`CudaContext`, `CudaDeviceBuffer`, `CudaBackend`).
- `crates/sdk` (`curust-sdk`): Public `Executor` API and workspace integration/parity/benchmark wiring.
- `native/bridge`: C ABI header (`curust_ffi.h`) and C++ CUDA resource-management bridge (`curust_bridge.cpp`).
- `native/cuda`: CUDA kernel headers and `vector_ops.cu`.

See [docs/architecture.md](docs/architecture.md) and [docs/ffi.md](docs/ffi.md) before modifying cross-language interfaces.

## Development Prerequisites

### CPU-Only Setup (All Platforms)

- Stable Rust toolchain (`rustc`, `cargo`, `rustfmt`, `clippy`)
- On Windows: Visual Studio Build Tools with C++ (`link.exe` on `PATH`, e.g., via `vcvars64.bat`)

### CUDA Setup (Required Only for Native GPU Changes)

- CMake `>= 3.20`
- NVIDIA CUDA Toolkit (`nvcc` and `cudart`)
- C++17-compatible host compiler
- Compatible NVIDIA GPU and driver for runtime parity verification

## Formatting, Linting, and Testing

Run these checks before opening a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
CURUST_ENABLE_CUDA=OFF cargo test --workspace
```

To verify the standalone CMake CPU-stub build:

```bash
cmake -S . -B build -DCURUST_ENABLE_CUDA=OFF
cmake --build build --parallel
```

## Native CUDA Change Requirements

Changes touching `native/bridge/`, `native/cuda/`, or `crates/cuda-backend/` must:

1. Preserve C++ exception containment across all `extern "C"` entry points.
2. Keep `native/bridge/include/curust_ffi.h` and `crates/cuda-backend/src/ffi.rs` strictly aligned.
3. Preserve CPU-only stub compilation (`CURUST_ENABLE_CUDA=OFF`).
4. Report in the pull request whether native CUDA compilation and GPU parity tests (`tests/correctness/cpu_gpu_parity.rs`) were run on local hardware.

## Pull Request Expectations

- Keep pull requests focused and scoped to a single change.
- Do not add unnecessary dependencies or alter public APIs without justification.
- Ensure CI checks in `.github/workflows/ci.yml` pass.

## Repository Access

Repository permissions and collaborator invitations are managed exclusively by the repository owner through standard GitHub repository settings.
