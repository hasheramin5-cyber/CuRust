# Contributing to CuRust

Thank you for your interest in contributing to CuRust. Contributors do not need NVIDIA GPU hardware or a CUDA Toolkit installation to work on documentation, CI/tooling, `curust-core`, `curust-cpu-backend`, or CPU-only tests.

## Repository Architecture

CuRust is organized into four Rust workspace crates and two native layers:

- `crates/core` (`curust-core`): Backend-independent traits, error types, `DType`, sealed `NumericElement`, `DeviceCopy`, `TypeLayout`, N-D `TensorLayout`/`HostTensor`/`TensorView`/`TensorViewMut`, `LaunchConfig`, and validation.
- `crates/cpu-backend` (`curust-cpu-backend`): Pure-Rust CPU fallback implementation (`f32`/`f64`/`i32`/`i64` slices and strided tensors).
- `crates/cuda-backend` (`curust-cuda-backend`): `build.rs` CMake orchestration, `#[repr(C)]` FFI bindings (ABI v2), thread-safe `StreamPool` and `DeviceBufferPool` (`pool.rs`, lock covers pool bookkeeping only), and safe RAII wrappers (`CudaContext`, `CudaDeviceBuffer`, `DeviceBuffer<T>`, `PinnedBuffer<T>`, `PendingTransfer<T>`, `EventGuardedBuffer<T>`, `CudaStream`, `CudaEvent`, `CudaBackend`).
- `crates/sdk` (`curust-sdk`): Public `Executor` API and workspace integration/parity/benchmark/example wiring.
- `crates/python` (`curust-python`): PyO3 + maturin Python bindings (`curust._curust`), PEP 3118 buffer protocol, GIL-released execution, type stubs, and `pytest` suite (`crates/python/tests/`).
- `crates/cuda-backend/native/bridge`: C ABI header (`curust_ffi.h`, v2), C++ CUDA resource-management bridge (`curust_bridge.cpp`), and dependency-free CTest suite (`crates/cuda-backend/native/bridge/tests/bridge_tests.cpp`).
- `crates/cuda-backend/native/cuda`: CUDA kernel headers and explicitly instantiated templated `vector_ops.cu` (`float`, `double`, `int32_t`, `int64_t`, contiguous and strided).

See [AGENTS.md](AGENTS.md), [docs/architecture.md](docs/architecture.md), [docs/memory-model.md](docs/memory-model.md), and [docs/ffi.md](docs/ffi.md) before modifying cross-language interfaces.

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

To verify the standalone CMake CPU-stub build and C++ bridge unit tests:

```bash
cmake -S . -B build -DCURUST_ENABLE_CUDA=OFF -DCURUST_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

GitHub Actions (`.github/workflows/ci.yml`) also runs:

- `cmake-asan-ubsan`: `curust_bridge_tests` compiled with AddressSanitizer and UndefinedBehaviorSanitizer.
- `miri-check`: `cargo miri test -p curust-core -p curust-cpu-backend -p curust-cuda-backend --lib` (CPU-only mode).
- `python-wheel-cpu`: builds `pip install .` from source in CPU-only mode, runs `pytest crates/python/tests -v`, and runs `examples/python_hybrid_ops.py`.
- `cuda-compile-only`: native CUDA 12.4 compilation, `ctest`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace --no-run` (no GPU runtime).
- `cargo-deny`: checks Rust dependencies for known advisories, allowed licenses, and approved sources (`deny.toml`).
- `dependency-review` (`.github/workflows/dependency-review.yml`): scans pull requests for dependency vulnerabilities (`fail-on-severity: moderate`).

## Code Review Policy (Advisory AI Review vs. CI Gate)

- **Required CI checks are the merge gate.** AI review (CodeRabbit, configured in `.coderabbit.yaml`) is **advisory only** and never replaces required GitHub Actions checks or human judgment.
- Automated dependency PRs are opened by Dependabot for `cargo`, `github-actions`, and `pip`. Auto-merge is disabled.
- **Triggering CodeRabbit manually**: CodeRabbit is free for public open-source repositories, though small repositories (for example, fewer than 10 stars) may not receive automatic reviews on every PR. Comment `@coderabbitai review` on a PR to trigger an incremental review, or `@coderabbitai full review` to force a complete review (including on Dependabot PRs).

## Native CUDA Change Requirements

GitHub Actions CI has **no NVIDIA GPU runtime**. Changes touching `crates/cuda-backend/native/`, `crates/cuda-backend/`, or Python pinned/stream code (`crates/python/src/pinned.rs`, `crates/python/src/buffer.rs`, or pinned/stream tests) must:

1. Preserve C++ exception containment across all `extern "C"` entry points.
2. Keep `crates/cuda-backend/native/bridge/include/curust_ffi.h` and `crates/cuda-backend/src/ffi.rs` strictly aligned.
3. Preserve CPU-only stub compilation (`CURUST_ENABLE_CUDA=OFF`).
4. Run `scripts/verify_gpu.sh` on an NVIDIA GPU host (for example, a Colab T4) and paste its PASS/FAIL summary (including commit, GPU, CUDA version, and `compute-sanitizer memcheck` status) in the pull request before merging.

## Pull Request Expectations

- Keep pull requests focused and scoped to a single change.
- Do not add unnecessary dependencies or alter public APIs without justification.
- Ensure CI checks in `.github/workflows/ci.yml` pass.

## Repository Access

Repository permissions and collaborator invitations are managed exclusively by the repository owner through standard GitHub repository settings.
