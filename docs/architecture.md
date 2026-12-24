# CuRust Architecture

CuRust is structured as a layered hybrid CPU/GPU computing framework with strict ownership boundaries between safe Rust orchestration and native CUDA execution.

## Execution Layers

| Layer | Crate / Path | Responsibility |
|---|---|---|
| Python Bindings | `crates/python` (`curust-python`) | PyO3 + maturin module (`curust._curust`), PEP 3118 buffer protocol, GIL-released execution, typed exception hierarchy |
| Rust Public API | `crates/sdk` (`curust-sdk`) | User-facing `Executor`, `ExecutorConfig`, and re-exports |
| Rust Core | `crates/core` (`curust-core`) | `ComputeBackend` trait, `CuRustError`, `LaunchConfig`, slice/config validation |
| CPU Backend | `crates/cpu-backend` (`curust-cpu-backend`) | Pure-Rust deterministic CPU execution and fallback |
| FFI & Safe Wrapper | `crates/cuda-backend` (`curust-cuda-backend`) | `#[repr(C)]` bindings, `CudaContext`, `CudaDeviceBuffer`, `CudaBackend` |
| C ABI Contract | `crates/cuda-backend/native/bridge/include/curust_ffi.h` | Stable C-compatible opaque handles and status codes |
| C++ CUDA Bridge | `crates/cuda-backend/native/bridge/src/curust_bridge.cpp` | CUDA stream/memory lifecycle and C++ exception containment |
| CUDA Kernels | `crates/cuda-backend/native/cuda/kernels/vector_ops.cu` | Coalesced grid-stride GPU kernels (`axpy`, `vector_add`) |
| Build Orchestrator | `crates/cuda-backend/build.rs` + `crates/cuda-backend/native/CMakeLists.txt` | Toolchain detection, NVCC compilation, and static/dynamic linking |

Crate-level `tests/`, `benches/`, and `examples/` targets live inside `crates/sdk/` (`examples/python_hybrid_ops.py` stays at the repository root).

## Hybrid Dispatch Model

`Executor::with_config` resolves the active backend according to `BackendPreference`:

- `BackendPreference::Auto`: Probes `is_cuda_available()`; uses `CudaBackend` if a CUDA device and native bridge are present, otherwise falls back to `CpuBackend`.
- `BackendPreference::Cpu`: Forces `CpuBackend` without touching CUDA.
- `BackendPreference::Cuda`: Requires `CudaBackend` and returns `CuRustError::BackendUnavailable` if CUDA is missing or disabled.

## Concurrency & Memory Reuse

`CudaBackend` no longer serializes normal kernel and copy execution behind a single `Mutex<CudaContext>`:

- **Stream Pool (`StreamPool` / `StreamLease`)**: Fixed-size pool of non-blocking CUDA streams (`cudaStreamNonBlocking`). The pool mutex is held only while popping/returning leases — never during GPU submission or execution.
- **Cross-Stream Dependencies (`EventGuardedBuffer<T>`)**: Producers record a `CudaEvent` before handing off a `DeviceBuffer<T>`; consumers call `wait_event` before reading or mutating it.
- **Per-Stream Error Handling**: Errors are stored per `CurustStream` and cleared on every new call. Streams encountering a CUDA runtime error are marked poisoned and replaced outside the pool mutex when returned.
- **Device Buffer Pool (`DeviceBufferPool` / `PooledDeviceBuffer`)**: Bucketed cache of reusable device allocations keyed by `(dtype, elem_size, next_pow2_len)` so steady-state operations avoid per-call `cudaMalloc`/`cudaFree` (which can implicitly synchronize the device).

The legacy `CudaBackend::with_context` path remains available for explicit single-context phase benchmarks.

## Build-Time Adaptation

`crates/cuda-backend/build.rs` inspects `CURUST_ENABLE_CUDA`, `CURUST_REQUIRE_CUDA`, `cmake`, and `nvcc` / `CUDA_PATH`. When CUDA is unavailable and not explicitly required, `curust-cuda-backend` compiles in CPU-only stub mode so CPU-only development and CI environments build without an NVIDIA toolkit.
