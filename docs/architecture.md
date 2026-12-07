# CuRust Architecture

CuRust is structured as a layered hybrid CPU/GPU computing framework with strict ownership boundaries between safe Rust orchestration and native CUDA execution.

## Execution Layers

| Layer | Crate / Path | Responsibility |
|---|---|---|
| Rust Public API | `crates/sdk` (`curust-sdk`) | User-facing `Executor`, `ExecutorConfig`, and re-exports |
| Rust Core | `crates/core` (`curust-core`) | `ComputeBackend` trait, `CuRustError`, `LaunchConfig`, slice/config validation |
| CPU Backend | `crates/cpu-backend` (`curust-cpu-backend`) | Pure-Rust deterministic CPU execution and fallback |
| FFI & Safe Wrapper | `crates/cuda-backend` (`curust-cuda-backend`) | `#[repr(C)]` bindings, `CudaContext`, `CudaDeviceBuffer`, `CudaBackend` |
| C ABI Contract | `native/bridge/include/curust_ffi.h` | Stable C-compatible opaque handles and status codes |
| C++ CUDA Bridge | `native/bridge/src/curust_bridge.cpp` | CUDA stream/memory lifecycle and C++ exception containment |
| CUDA Kernels | `native/cuda/kernels/vector_ops.cu` | Coalesced grid-stride GPU kernels (`axpy`, `vector_add`) |
| Build Orchestrator | `crates/cuda-backend/build.rs` + `CMakeLists.txt` | Toolchain detection, NVCC compilation, and static/dynamic linking |

Workspace-level `tests/`, `benches/`, and `examples/` targets are wired through `crates/sdk/Cargo.toml`.

## Hybrid Dispatch Model

`Executor::with_config` resolves the active backend according to `BackendPreference`:

- `BackendPreference::Auto`: Probes `is_cuda_available()`; uses `CudaBackend` if a CUDA device and native bridge are present, otherwise falls back to `CpuBackend`.
- `BackendPreference::Cpu`: Forces `CpuBackend` without touching CUDA.
- `BackendPreference::Cuda`: Requires `CudaBackend` and returns `CuRustError::BackendUnavailable` if CUDA is missing or disabled.

## Build-Time Adaptation

`crates/cuda-backend/build.rs` inspects `CURUST_ENABLE_CUDA`, `CURUST_REQUIRE_CUDA`, `cmake`, and `nvcc` / `CUDA_PATH`. When CUDA is unavailable and not explicitly required, `curust-cuda-backend` compiles in CPU-only stub mode so CPU-only development and CI environments build without an NVIDIA toolkit.
