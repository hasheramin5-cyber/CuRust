# CuRust

**Bridging Rust's Safety with CUDA's Parallel Computing Power.**

[![Rust](https://img.shields.io/badge/Rust-2021%20Edition-000000?logo=rust)](https://www.rust-lang.org/)
[![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![CMake](https://img.shields.io/badge/CMake-%3E%3D3.20-064F8C?logo=cmake)](https://cmake.org/)
[![CI](https://github.com/hasheramin5-cyber/CuRust/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hasheramin5-cyber/CuRust/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

CuRust is an initial modular Rust and NVIDIA CUDA framework for hybrid CPU/GPU computing. It addresses the challenge of combining Rust's memory safety and explicit ownership guarantees with CUDA's parallel execution model without leaking raw pointers, C++ exceptions, or CUDA-toolchain build requirements across language boundaries.

CuRust separates public Rust interfaces, backend-independent contracts, CPU fallback execution, FFI bindings, C++ resource management, and CUDA kernels into distinct layers so CPU-only development and GPU acceleration share one consistent API.

## Key Capabilities

- **Safe Rust Public API (`curust-sdk`)**: Unified `Executor` and `ExecutorConfig` for hybrid CPU/GPU dispatch (`axpy`, `vector_add`, `axpy_typed`, `vector_add_typed`, `tensor_axpy`, `tensor_add`).
- **Backend-Independent Contracts (`curust-core`)**: Trait-based `ComputeBackend` abstraction, `DType`, sealed `NumericElement` (`f32`, `f64`, `i32`, `i64`), `DeviceCopy` (`bytemuck::Pod + Zeroable`), `TypeLayout`/`FieldLayout`, `assert_device_layout!`, N-D `TensorLayout`/`HostTensor`/`TensorView`/`TensorViewMut`, input validation, `LaunchConfig`, and structured `CuRustError` reporting.
- **Zero-Dependency CPU Fallback (`curust-cpu-backend`)**: Pure-Rust CPU backend that builds and passes tests without an NVIDIA GPU or CUDA toolkit.
- **ABI v2 C Interface & C++ Bridge (`native/bridge`)**: Opaque handles (`CurustContext`, `CurustDeviceBuffer`, `CurustPinnedBuffer`, `CurustStream`, `CurustEvent`), `#[repr(C)]` descriptors (`CurustScalar`, `CurustStridedTensorDesc`, `CurustTypeLayout`), checked size/bounds validation, `std::unique_ptr` rollback, C++ exception containment, and dependency-free CTest tests (`curust_bridge_tests`).
- **Typed & Strided CUDA Kernels (`native/cuda`)**: Explicitly instantiated templated contiguous and strided `axpy`/`vector_add` kernels for `float`, `double`, `int32_t`, and `int64_t` (unsigned wrapping integer math, `fma`/`fmaf`).
- **Pinned Memory & Concurrent Stream Pool (`curust-cuda-backend`)**: Ownership-transfer `PendingTransfer<T>` for async pinned H2D/D2H, lock-free `StreamPool` with poisoned-stream replacement, `EventGuardedBuffer<T>` cross-stream handoff, and bucketed `DeviceBufferPool`.
- **Separated Benchmark Harness**: Criterion benchmarks isolating CPU baselines (`cpu_compute`, `cpu_typed_compute`, `cpu_strided_tensor`) and GPU-gated phases (`cuda_initialization`, `cuda_separated_phases`, `cuda_async_pinned`).

## Architecture

```mermaid
flowchart LR
    API["Rust Public API (crates/sdk)"] --> Core["Rust Core (crates/core)"]
    Core --> CPU["CPU Backend (crates/cpu-backend)"]
    Core --> CUDA_RS["CUDA Backend (crates/cuda-backend)"]
    CUDA_RS --> FFI["FFI Bindings (crates/cuda-backend/src/ffi.rs)"]
    FFI --> ABI["C ABI (native/bridge/include/curust_ffi.h)"]
    ABI --> Bridge["C++ CUDA Bridge (native/bridge/src/curust_bridge.cpp)"]
    Bridge --> Kernels["CUDA Kernels (native/cuda/kernels/vector_ops.cu)"]
    Kernels --> GPU["GPU Execution"]

    Build["Build Orchestrator (crates/cuda-backend/build.rs + CMakeLists.txt + NVCC)"] -.-> Bridge
    Build -.-> Kernels
```

## Repository Structure

```text
CuRust/
├── Cargo.toml                  # Cargo workspace manifest
├── CMakeLists.txt              # Top-level native C++/CUDA CMake configuration
├── LICENSE                     # MIT License
├── crates/
│   ├── core/                   # ComputeBackend, DType, NumericElement, DeviceCopy, TensorLayout
│   ├── cpu-backend/            # Pure-Rust CPU implementation (f32/f64/i32/i64 & strided tensors)
│   ├── cuda-backend/           # build.rs, ABI v2 FFI, StreamPool, DeviceBufferPool, RAII handles
│   ├── python/                 # PyO3 + maturin Python bindings, type stubs, and pytest suite
│   └── sdk/                    # Public Executor API and workspace test/bench/example wiring
├── native/
│   ├── bridge/                 # C ABI v2 header, C++ bridge, and CTest bridge_tests.cpp
│   └── cuda/                   # CUDA kernel headers and templated vector_ops.cu
├── tests/
│   ├── integration/            # Hybrid dispatch, lifecycle, layout, async, and stress tests
│   └── correctness/            # CPU vs. CUDA parity, special values, and strided property tests
├── benches/compute_bench.rs    # Separated-phase Criterion benchmarks
├── examples/                   # hybrid_vector_ops.rs, typed_strided_tensors.rs, python_hybrid_ops.py
├── scripts/                    # Build/test helper scripts (PowerShell and Bash)
└── docs/                       # Architecture, FFI, memory model, benchmarks, and upgrade status
```

## System Requirements

- **Operating Systems**: Linux, Windows, or macOS (CPU-only mode). CUDA GPU execution requires a supported NVIDIA GPU and driver on Linux or Windows.
- **Rust**: Stable Rust toolchain (2021 edition) with `cargo`, `rustfmt`, and `clippy`.
- **Optional (CUDA Builds)**:
  - CMake `>= 3.20`
  - NVIDIA CUDA Toolkit (`nvcc` and `cudart`)
  - C++17 host compiler (MSVC on Windows, GCC or Clang on Linux)

## Installation and Prerequisites

Clone the repository:

```bash
git clone https://github.com/hasheramin5-cyber/CuRust.git
cd CuRust
```

On Windows, run Cargo commands from a Developer PowerShell or a shell with MSVC `link.exe` on `PATH` (for example, after calling `vcvars64.bat`).

## Build Instructions

Build the full workspace with automatic CUDA detection:

```bash
cargo build --workspace
```

### CPU-Only Configuration

Force CPU-only mode even if CMake or CUDA is installed:

```bash
CURUST_ENABLE_CUDA=OFF cargo build --workspace
```

In PowerShell:

```powershell
$env:CURUST_ENABLE_CUDA = "OFF"
cargo build --workspace
```

When CUDA is disabled or not detected, `crates/cuda-backend/build.rs` compiles `curust-cuda-backend` in CPU-only stub mode without linking `cudart`.

### CUDA-Enabled Configuration

Require CUDA and specify target SM architectures:

```bash
CURUST_REQUIRE_CUDA=1 CURUST_CUDA_ARCHITECTURES="80;86;89" cargo build --workspace
```

To build the native C++/CUDA libraries directly with CMake:

```bash
cmake -S . -B build -DCURUST_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89"
cmake --build build --parallel
```

## Basic Rust Usage Example

```rust
use curust_sdk::{BackendPreference, Executor};

fn main() -> curust_sdk::Result<()> {
    let executor = Executor::new(BackendPreference::Auto)?;
    let x = vec![1.0_f32, 2.0, 3.0, 4.0];
    let mut y = vec![10.0_f32, 20.0, 30.0, 40.0];

    executor.axpy(2.0, &x, &mut y)?;
    println!("Active backend: {:?}, y = {y:?}", executor.active_backend());
    Ok(())
}
```

Run the included examples:

```bash
cargo run -p curust-sdk --example hybrid_vector_ops
cargo run -p curust-sdk --example typed_strided_tensors
```

## Available Operations

`ComputeBackend` and `Executor` expose contiguous and strided operations over `f32`, `f64`, `i32`, and `i64`:

- **`axpy(alpha: f32, x: &[f32], y: &mut [f32])`**: Computes `y[i] = alpha * x[i] + y[i]` (`f32::mul_add` on CPU, `fmaf` on CUDA).
- **`vector_add(a: &[f32], b: &[f32], out: &mut [f32])`**: Computes `out[i] = a[i] + b[i]`.
- **`axpy_typed<T: NumericElement>(alpha: T, x: &[T], y: &mut [T])`**: Typed contiguous AXPY (`mul_add` for floats, wrapping arithmetic for signed integers).
- **`vector_add_typed<T: NumericElement>(a: &[T], b: &[T], out: &mut [T])`**: Typed contiguous addition (IEEE-754 for floats, wrapping arithmetic for signed integers).
- **`tensor_axpy<T: NumericElement>(alpha: T, x: &TensorView<T>, y: &mut TensorViewMut<T>)`**: N-D strided tensor AXPY (up to rank 8, no broadcasting, mutable overlap rejected).
- **`tensor_add<T: NumericElement>(a: &TensorView<T>, b: &TensorView<T>, out: &mut TensorViewMut<T>)`**: N-D strided tensor addition (up to rank 8, no broadcasting, mutable overlap rejected).

## Python Bindings (`curust`)

CuRust provides optional Python bindings in `crates/python` built with PyO3 (`0.29`) and `maturin` for CPython 3.9+ (not published to PyPI). Install from source with:

```bash
# CPU-only build (no CUDA toolkit required)
CURUST_ENABLE_CUDA=OFF pip install .

# Opt-in CUDA build (requires CMake >= 3.20, CUDA Toolkit / nvcc, and C++17 compiler)
CURUST_ENABLE_CUDA=ON CURUST_REQUIRE_CUDA=1 CURUST_CUDA_ARCHITECTURES="75;80;86;89" pip install .
```

```python
import numpy as np
import curust

exec_obj = curust.Executor("auto")  # falls back to CPU; Executor("cuda") raises if unavailable
x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
y = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
exec_obj.axpy(2.0, x, y)

out = exec_obj.vector_add(x, y)       # returns a new contiguous curust.Tensor
view = np.asarray(out)                # zero-copy mutable NumPy view
```

Run the Python example and test suite:

```bash
python examples/python_hybrid_ops.py
pytest crates/python/tests -v
```

### Copy vs. View Semantics

| Operation | Behavior |
|---|---|
| `np.asarray(tensor)` / `memoryview(tensor)` | **Zero-copy mutable view** sharing memory with `Tensor`. |
| `np.asarray(pinned)` / `memoryview(pinned)` | **Zero-copy mutable view** when not in flight; async transfers reject buffers with active views. While in flight, `memoryview(pin)` raises `InvalidInputError` (`np.asarray(pin)` falls back to a 0-d `object` array exposing no memory). |
| `Tensor.from_numpy(arr)` / `Tensor.from_buffer(obj)` | **Explicit copy** into owned contiguous host memory. |
| `PinnedBuffer.from_buffer(obj)` | **Explicit copy** into owned page-locked host memory. |
| `executor.axpy(alpha, x, y)` / `vector_add(a, b, out=...)` | **In-place** over PEP 3118 buffers (contiguous or strided); GIL released; overlapping inputs/outputs and aliasing mutable views are rejected. |
| `executor.vector_add(a, b)` (no `out`) | Allocates and returns a new contiguous `Tensor`. |

Errors map to subclasses of `curust.CuRustError`: `InvalidInputError`, `LengthMismatchError`, `BackendUnavailableError`, `CudaRuntimeError`, `OutOfMemoryError`, `FfiError`, and `UnsupportedError`.

## Supported Hardware / CUDA / OS Matrix

| Target | Mode | Status | Notes |
|---|---|---|---|
| NVIDIA Tesla T4 (CUDA 13.0) | Rust CUDA tests + `memcheck` (commit `dd6a8c9`) | Tested | `CURUST_REQUIRE_CUDA=1 cargo test --workspace` exited `0` (1 test skipped: requires 2 GPUs); `compute-sanitizer --tool memcheck` leak check (`--report-api-errors no`): `0` errors, `0` leaks on `cuda-backend`, `sdk`, `cpu_gpu_parity`, and `hybrid_execution` binaries (`core`/`cpu-backend` exited `255` with no error summary; CPU-only crates) |
| Linux x86_64 (GitHub Actions) | CPU-only (`CURUST_ENABLE_CUDA=OFF`) | Tested | `cargo fmt`, `clippy -D warnings`, `cargo test --workspace`, CMake + CTest |
| Linux x86_64 (GitHub Actions) | Python wheel (CPU-only) | Tested | `pip install .`, `pytest crates/python/tests -v`, `examples/python_hybrid_ops.py` |
| Linux x86_64 (GitHub Actions) | CMake ASan + UBSan | Tested | `curust_bridge_tests` under AddressSanitizer and UndefinedBehaviorSanitizer |
| Linux x86_64 (GitHub Actions) | Miri (CPU crates) | Tested | `curust-core`, `curust-cpu-backend`, `curust-cuda-backend --lib` |
| Linux x86_64 (GitHub Actions) | CUDA 12.4 compile-only (`SM 75;80;86;89`) | Tested (compile-only) | `nvcc` build, `ctest`, `clippy`, `cargo test --no-run`; no GPU runtime |
| Windows x86_64 (MSVC 2022) | CPU-only (`CURUST_ENABLE_CUDA=OFF`) | Tested | `fmt`, `clippy`, `cargo test`, Rust/Python examples, CPU wheel `pip install .` + `pytest`, CMake + CTest, Criterion CPU benches |
| CUDA Python wheel runtime | GPU execution via Python | Untested | No local GPU; verify in Colab/GPU host before claiming runtime parity |
| `compute-sanitizer` `racecheck`/`initcheck`/`synccheck` | GPU sanitizer checks | Untested | Not yet run on GPU hardware |
| Multi-GPU (`cross_device_buffer_mismatch_is_rejected`) | >= 2 NVIDIA GPUs | Untested | Skipped on single-GPU Tesla T4 |
| GPU benchmarks & multi-stream overlap (`nsys`) | Profiling | Untested | Multiple streams remove host serialization; hardware overlap unmeasured |
| macOS (CPU-only) | CPU-only | Untested | Expected to build in stub mode; not exercised in CI |
| CUDA Toolkit < 12.4 | CUDA build | Untested | CI compiles against `nvidia/cuda:12.4.1-devel-ubuntu22.04` |

## Backend Selection and Execution Flow

`Executor::with_config(ExecutorConfig)` selects a backend using `BackendPreference`:

- **`BackendPreference::Auto`** (default): Checks `is_cuda_available()`. If the native CUDA bridge is compiled and at least one CUDA device is present, `CudaBackend` is initialized; otherwise it falls back to `CpuBackend`.
- **`BackendPreference::Cpu`**: Always uses `CpuBackend`.
- **`BackendPreference::Cuda`**: Requires `CudaBackend` and returns `CuRustError::BackendUnavailable` if CUDA is unavailable or disabled.

Across the FFI boundary (`native/bridge/include/curust_ffi.h`, ABI v2), Rust never passes raw heap ownership to C++. `CudaContext`, `CudaDeviceBuffer`, `DeviceBuffer<T>`, `PinnedBuffer<T>`, `CudaStream`, and `CudaEvent` wrap opaque native handles with `Drop` cleanup. `CudaBackend` dispatches work through a lock-free `StreamPool` and bucketed `DeviceBufferPool` (retaining `with_context` for legacy phase benchmarks), while `PendingTransfer<T>` enforces ownership transfer for async pinned H2D/D2H copies. `curust_bridge.cpp` catches all C++ exceptions before returning raw `i32` status codes converted with `CurustStatus::try_from`. See [docs/architecture.md](docs/architecture.md), [docs/memory-model.md](docs/memory-model.md), and [docs/ffi.md](docs/ffi.md) for details.

## Testing Instructions

Run the workspace test suite in CPU-only mode:

```bash
CURUST_ENABLE_CUDA=OFF cargo test --workspace
```

Run with CUDA enabled (requires an NVIDIA GPU, driver, and CUDA Toolkit):

```bash
CURUST_REQUIRE_CUDA=1 cargo test --workspace
```

**Verification status note:** CPU-only builds, formatting, unit tests, integration tests, and CPU fallback paths are verified in CPU-only mode (`CURUST_ENABLE_CUDA=OFF`). Native CUDA kernel execution and GPU parity checks in `tests/correctness/cpu_gpu_parity.rs` execute CUDA assertions only when `is_cuda_available()` is true at runtime and require local GPU hardware for verification.

## Benchmark Instructions and Methodology

Run the Criterion benchmark suite:

```bash
cargo bench -p curust-sdk
```

`benches/compute_bench.rs` separates CPU baselines (`cpu_compute`, `cpu_typed_compute`, `cpu_strided_tensor`) from individual CUDA execution phases (`cuda_initialization`, `cuda_separated_phases`, and `cuda_async_pinned`). CUDA benchmark groups are skipped automatically when no CUDA device is available. See [docs/performance.md](docs/performance.md), [docs/benchmarks/baseline.md](docs/benchmarks/baseline.md), and [docs/benchmarks/phase6.md](docs/benchmarks/phase6.md) for methodology and raw CPU results.

## Configuration and Environment Variables

| Variable / Type | Purpose | Default |
|---|---|---|
| `BackendPreference` | `Auto`, `Cpu`, or `Cuda` backend selection | `Auto` |
| `LaunchConfig` | CUDA `block_size` and `grid_size` (`0` = auto) | `256` / `0` |
| `CURUST_ENABLE_CUDA` | Set to `OFF`, `0`, `false`, or `no` to disable CUDA | Auto-detected |
| `CURUST_REQUIRE_CUDA` | Set to `1`, `ON`, `true`, or `yes` to fail if CUDA/CMake missing | Unset |
| `CURUST_CUDA_ARCHITECTURES` | Semicolon-separated SM targets passed to CMake/NVCC | `75;80;86;89` |

## Current Implementation Limitations

- `CURUST_REQUIRE_CUDA=1 cargo test --workspace` and `compute-sanitizer --tool memcheck` (0 errors, 0 leaks) passed on a single Tesla T4 (CUDA 13.0, commit `dd6a8c9`), while `racecheck`, `initcheck`, `synccheck`, GPU benchmarks, multi-GPU tests, multi-stream hardware overlap, and the CUDA Python wheel runtime remain unverified.
- Supported compute kernel types are limited to `f32`, `f64`, `i32`, and `i64`; custom `DeviceCopy` types support allocation and copy only (Rust API).
- Elementwise tensor operations support up to rank 8 and require identical shapes (no broadcasting).
- Packages are not published to PyPI or crates.io.

## Contributing

Contributions are welcome for both CPU-only and CUDA components. You do not need an NVIDIA GPU to contribute to documentation, Rust core/CPU crates, or build/CI tooling. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

CuRust is licensed under the [MIT License](LICENSE).

## Acknowledgements

CuRust builds on the Rust standard toolchain, [CMake](https://cmake.org/), [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit), and [Criterion.rs](https://github.com/bheisler/criterion.rs) for benchmarking.
