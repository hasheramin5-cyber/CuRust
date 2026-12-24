# CuRust

**Bridging Rust's Safety with CUDA's Parallel Computing Power.**

[![Release](https://img.shields.io/github/v/release/hasheramin5-cyber/CuRust?label=Release)](https://github.com/hasheramin5-cyber/CuRust/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/curust?label=PyPI)](https://pypi.org/project/curust/)
[![crates.io](https://img.shields.io/crates/v/curust-sdk?label=crates.io)](https://crates.io/crates/curust-sdk)
[![CI](https://github.com/hasheramin5-cyber/CuRust/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hasheramin5-cyber/CuRust/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2021%20Edition-000000?logo=rust)](https://www.rust-lang.org/)
[![PyO3](https://img.shields.io/badge/PyO3-0.29-DEA584?logo=rust)](https://github.com/hasheramin5-cyber/CuRust/blob/main/crates/python/Cargo.toml)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-3776AB?logo=python&logoColor=white)](https://github.com/hasheramin5-cyber/CuRust/blob/main/pyproject.toml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://github.com/hasheramin5-cyber/CuRust/blob/main/CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![GPU Tested](https://img.shields.io/badge/GPU%20Tested-Tesla%20T4%20%7C%20CUDA%2013.0-76B900?logo=nvidia)](https://github.com/hasheramin5-cyber/CuRust#gpu-verification)
[![CMake](https://img.shields.io/badge/CMake-%3E%3D3.20-064F8C?logo=cmake)](https://cmake.org/)
[![Platforms](https://img.shields.io/badge/Platforms-Linux%20%7C%20Windows-555555)](https://github.com/hasheramin5-cyber/CuRust#supported-hardware--cuda--os-matrix)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/hasheramin5-cyber/CuRust/blob/main/LICENSE)

## Overview

CuRust is a modular Rust and NVIDIA CUDA library for hybrid CPU/GPU computing. It separates public Rust APIs, backend contracts, CPU fallback execution, FFI bindings, C++ resource management, and CUDA kernels so CPU-only builds and GPU acceleration share one consistent interface without leaking raw pointers or C++ exceptions across language boundaries.

Deep design and contract details live in [docs/architecture.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/architecture.md), [docs/ffi.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/ffi.md), [docs/memory-model.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/memory-model.md), and [docs/performance.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/performance.md).

## Key Capabilities

- **Safe Rust API (`curust-sdk`)**: `Executor` and `ExecutorConfig` for hybrid CPU/GPU dispatch (`axpy`, `vector_add`, typed slices, and N-D strided tensors).
- **Backend Contracts (`curust-core`)**: `ComputeBackend`, `DType`, sealed `NumericElement` (`f32`, `f64`, `i32`, `i64`), `DeviceCopy` (`bytemuck::Pod + Zeroable`), `TypeLayout`, `TensorLayout`/`HostTensor`/`TensorView`/`TensorViewMut`, and validation helpers.
- **CPU Fallback (`curust-cpu-backend`)**: Pure-Rust backend that builds and passes tests with no GPU or CUDA toolkit.
- **ABI v2 C++ Bridge (`crates/cuda-backend/native/bridge`)**: Opaque handles, checked size/bounds validation, `std::unique_ptr` rollback, exception containment, and CTest tests (`curust_bridge_tests`).
- **Typed & Strided Kernels (`crates/cuda-backend/native/cuda`)**: Templated contiguous and strided `axpy`/`vector_add` kernels for `float`, `double`, `int32_t`, and `int64_t` (unsigned wrapping int math, `fma`/`fmaf`).
- **Pinned Memory & Pooling (`curust-cuda-backend`)**: Ownership-transfer `PendingTransfer<T>` for async pinned H2D/D2H, thread-safe `StreamPool` and bucketed `DeviceBufferPool` (the lock covers pool bookkeeping only), and `EventGuardedBuffer<T>`.
- **Benchmark Harness**: Criterion benchmarks separating CPU baselines from GPU-gated CUDA phases (`crates/sdk/benches/compute_bench.rs`).

## Architecture

```mermaid
flowchart LR
    API["Rust Public API (crates/sdk)"] --> Core["Rust Core (crates/core)"]
    Core --> CPU["CPU Backend (crates/cpu-backend)"]
    Core --> CUDA_RS["CUDA Backend (crates/cuda-backend)"]
    CUDA_RS --> FFI["FFI Bindings (crates/cuda-backend/src/ffi.rs)"]
    FFI --> ABI["C ABI v2 (crates/cuda-backend/native/bridge/include/curust_ffi.h)"]
    ABI --> Bridge["C++ CUDA Bridge (crates/cuda-backend/native/bridge/src/curust_bridge.cpp)"]
    Bridge --> Kernels["CUDA Kernels (crates/cuda-backend/native/cuda/kernels/vector_ops.cu)"]
    Kernels --> GPU["GPU Execution"]

    Build["Build Orchestrator (build.rs + native/CMakeLists.txt + NVCC)"] -.-> Bridge
    Build -.-> Kernels
```

## Repository Structure

```text
CuRust/
├── Cargo.toml                  # Cargo workspace manifest
├── CMakeLists.txt              # Top-level CMake wrapper delegating to crates/cuda-backend/native
├── deny.toml                   # cargo-deny policy (advisories, licenses, sources)
├── LICENSE                     # MIT License
├── crates/
│   ├── core/                   # Traits, DType, NumericElement, DeviceCopy, TensorLayout
│   ├── cpu-backend/            # Pure-Rust CPU backend
│   ├── cuda-backend/           # build.rs, ABI v2 FFI, pools, RAII handles, native/ (bridge + cuda)
│   ├── python/                 # PyO3 + maturin bindings, stubs, and pytest suite (publish = false)
│   └── sdk/                    # Public Executor API, tests/, benches/, and Rust examples/
├── examples/                   # Python example (python_hybrid_ops.py)
├── scripts/                    # Helper scripts including verify_gpu.sh
└── docs/                       # Architecture, FFI, memory model, benchmarks, status
```

## System Requirements

- **OS**: Linux or Windows (CUDA and CPU-only); macOS is expected to work in CPU-only mode (untested).
- **Rust**: Stable Rust toolchain (2021 edition) with `cargo`, `rustfmt`, and `clippy`.
- **Optional (CUDA Builds)**: CMake `>= 3.20`, NVIDIA CUDA Toolkit (`nvcc` and `cudart`), C++17 compiler (MSVC, GCC, or Clang).

## Installation and Prerequisites

**Rust (crates.io):**

```bash
cargo add curust-sdk
```

Or add to `Cargo.toml`:

```toml
[dependencies]
curust-sdk = "0.8.1"
```

Published crates: [curust-core](https://crates.io/crates/curust-core), [curust-cpu-backend](https://crates.io/crates/curust-cpu-backend), [curust-cuda-backend](https://crates.io/crates/curust-cuda-backend), and [curust-sdk](https://crates.io/crates/curust-sdk). Set `CURUST_ENABLE_CUDA=OFF` for CPU-only builds, or `CURUST_REQUIRE_CUDA=1` to fail loudly if CMake/CUDA (`nvcc`) is unavailable.

**Python (PyPI):**

Prebuilt PyPI wheels (Linux x86_64 `manylinux_2_28` and Windows x86_64, CPython `3.9`–`3.15`) are **CPU-only**. For CUDA execution in Python, build from the PyPI `sdist`:

```bash
# CPU-only prebuilt wheel
pip install curust

# CUDA source build (requires CMake >= 3.20, CUDA Toolkit / nvcc, C++17 compiler)
CURUST_ENABLE_CUDA=ON CURUST_REQUIRE_CUDA=1 pip install curust --no-binary curust
```

**From source:**

```bash
git clone https://github.com/hasheramin5-cyber/CuRust.git
cd CuRust
```

On Windows, run Cargo and CMake commands from a Developer PowerShell or after calling `vcvars64.bat`.

## Build Instructions

```bash
# Auto-detect CUDA (falls back to CPU stub if missing)
cargo build --workspace

# Force CPU-only mode
CURUST_ENABLE_CUDA=OFF cargo build --workspace

# Require CUDA with explicit SM architectures (fails loudly if nvcc/CMake missing)
CURUST_REQUIRE_CUDA=1 CURUST_CUDA_ARCHITECTURES="75;80;86;89" cargo build --workspace
```

In PowerShell:

```powershell
$env:CURUST_ENABLE_CUDA = "OFF"
cargo build --workspace
```

Standalone native CMake build:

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

```bash
cargo run -p curust-sdk --example hybrid_vector_ops
cargo run -p curust-sdk --example typed_strided_tensors
```

## Available Operations

`ComputeBackend` and `Executor` support `f32`, `f64`, `i32`, and `i64`:

- `axpy(alpha, x, y)`: `y[i] = alpha * x[i] + y[i]` (`f32::mul_add` / `fmaf`).
- `vector_add(a, b, out)`: `out[i] = a[i] + b[i]`.
- `axpy_typed<T: NumericElement>(alpha, x, y)`: `mul_add` for floats, wrapping arithmetic for signed integers.
- `vector_add_typed<T: NumericElement>(a, b, out)`: IEEE-754 floats, wrapping signed integers.
- `tensor_axpy<T: NumericElement>(alpha, x, y)` and `tensor_add<T: NumericElement>(a, b, out)`: N-D strided views up to rank 8, identical shapes only (no broadcasting), mutable overlap rejected.

## Python Bindings (`curust`)

Optional bindings in `crates/python` (PyO3 `0.29` + `maturin`, CPython `>=3.9`). **Prebuilt wheels (Linux x86_64 `manylinux_2_28` and Windows x86_64, CPython `3.9`–`3.15`) are CPU-only**; build from source for CUDA execution:

```bash
# CPU-only prebuilt wheels (Linux x86_64 manylinux_2_28 & Windows x86_64, CPython 3.9–3.15)
pip install curust

# CUDA source build from PyPI sdist (requires CMake >= 3.20, CUDA Toolkit / nvcc, C++17 compiler)
CURUST_ENABLE_CUDA=ON CURUST_REQUIRE_CUDA=1 pip install curust --no-binary curust

# CPU-only from local checkout
CURUST_ENABLE_CUDA=OFF pip install .

# Opt-in CUDA from local checkout
CURUST_ENABLE_CUDA=ON CURUST_REQUIRE_CUDA=1 CURUST_CUDA_ARCHITECTURES="75;80;86;89" pip install .
```

```python
import numpy as np
import curust

exec_obj = curust.Executor("auto")  # falls back to CPU; "cuda" raises if unavailable
x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
y = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
exec_obj.axpy(2.0, x, y)

out = exec_obj.vector_add(x, y)       # new contiguous curust.Tensor
view = np.asarray(out)                # zero-copy mutable NumPy view
```

```bash
python examples/python_hybrid_ops.py
pytest crates/python/tests -v
```

### Copy vs. View Semantics

| Operation | Behavior |
|---|---|
| `np.asarray(tensor)` / `memoryview(tensor)` | Zero-copy mutable view sharing memory with `Tensor`. |
| `np.asarray(pinned)` / `memoryview(pinned)` | Zero-copy mutable view when idle. While in flight, `memoryview(pin)` raises `InvalidInputError` (`np.asarray(pin)` falls back to a 0-d `object` array exposing no memory). |
| `Tensor.from_numpy(arr)` / `Tensor.from_buffer(obj)` | Explicit copy into owned contiguous host memory. |
| `PinnedBuffer.from_buffer(obj)` | Explicit copy into owned page-locked host memory. |
| `executor.axpy(alpha, x, y)` / `vector_add(a, b, out=...)` | In-place over PEP 3118 buffers (contiguous or strided); GIL released; overlapping/aliasing outputs rejected. |
| `executor.vector_add(a, b)` (no `out`) | Allocates and returns a new contiguous `Tensor`. |

Errors map to `curust.CuRustError` subclasses: `InvalidInputError`, `LengthMismatchError`, `BackendUnavailableError`, `CudaRuntimeError`, `OutOfMemoryError`, `FfiError`, and `UnsupportedError`.

## GPU Verification

Verified with `scripts/verify_gpu.sh` (`RESULT: PASS`):

- **Latest — Kaggle 2× Tesla T4 (`0.8.1` packaging, `b53595a`, `2026-12-24`)**:
  - Hardware / Toolkit: 2× NVIDIA Tesla T4 (driver `580.178.04`), CUDA `13.0`, Python `3.13.16`.
  - `scripts/verify_gpu.sh`: `RESULT: PASS`; `memcheck` OK on `curust_cuda_backend`, `curust_sdk`, `cpu_gpu_parity`, and `hybrid_execution`. `cross_device_buffer_mismatch_is_rejected` ran with 2 GPUs and passed.
  - `sdist` CUDA install (using `virtualenv`, since `python -m venv` failed at `ensurepip` on Kaggle): `curust 0.8.1`, CUDA available, `2` devices, `37` pytest passed, `python_hybrid_ops.py` on the `cuda` backend: `PASS`.
- **Prior — Single Tesla T4 (`v0.8.0`, `e297692`, `2026-12-23T19:56:11Z`)**:
  - NVIDIA Tesla T4 (`15360 MiB`, driver `580.82.07`, SM `75`), CUDA `13.0`, `rustc 1.100.1`, `Python 3.13.18`.
  - `CURUST_REQUIRE_CUDA=1 cargo test --workspace` (9 `compile_fail` doctests passed; `cross_device_buffer_mismatch_is_rejected` skipped on 1 GPU), Rust examples on `Cuda (Tesla T4)`, CUDA wheel + `37` pytest + `examples/python_hybrid_ops.py`, and `compute-sanitizer --tool memcheck --leak-check full --report-api-errors no` (`0` errors, `0` leaks on all 4 GPU binaries).
- **Still unverified**: `compute-sanitizer` `racecheck`, `initcheck`, and `synccheck`; GPU Criterion benchmarks; multi-GPU execution in general (only `cross_device_buffer_mismatch_is_rejected` has been verified on 2 GPUs); multi-stream hardware overlap (`nsys`); macOS CPU-only builds; CUDA Toolkit `< 12.4`.

## Supported Hardware / CUDA / OS Matrix

| Target | Mode | Status | Notes |
|---|---|---|---|
| Kaggle 2× Tesla T4 (CUDA 13.0) | `verify_gpu.sh`, `sdist` CUDA install, 2-GPU rejection test | Tested | `b53595a` (`2026-12-24`); `cross_device_buffer_mismatch_is_rejected` passed on 2 GPUs; see [GPU Verification](https://github.com/hasheramin5-cyber/CuRust#gpu-verification) |
| NVIDIA Tesla T4 (CUDA 13.0) | Rust CUDA tests, Python CUDA wheel, `memcheck` | Tested | `e297692` (`scripts/verify_gpu.sh`, `2026-12-23T19:56:11Z`); see [GPU Verification](https://github.com/hasheramin5-cyber/CuRust#gpu-verification) |
| Linux x86_64 (GitHub Actions) | CPU-only (`CURUST_ENABLE_CUDA=OFF`) | Tested | `fmt`, `clippy -D warnings`, `cargo test`, `cargo package`, CMake + CTest, `cargo-deny`, `dependency-review` |
| Linux x86_64 (GitHub Actions) | Python wheel & sdist (CPU-only) | Tested | `maturin sdist`/`build`, clean venv installs, `pytest crates/python/tests -v`, `examples/python_hybrid_ops.py` |
| Linux x86_64 (GitHub Actions) | CMake ASan + UBSan | Tested | `curust_bridge_tests` under AddressSanitizer and UndefinedBehaviorSanitizer |
| Linux x86_64 (GitHub Actions) | Miri (CPU crates) | Tested | `curust-core`, `curust-cpu-backend`, `curust-cuda-backend --lib` |
| Linux x86_64 (GitHub Actions) | CUDA 12.4 compile-only (`SM 75;80;86;89`) | Tested (compile-only) | `nvcc` build (incl. packaged `.crate` & `sdist`), `ctest`, `clippy`, `cargo test --no-run`; no GPU runtime |
| Windows x86_64 (MSVC 2022) | CPU-only (`CURUST_ENABLE_CUDA=OFF`) | Tested | `fmt`, `clippy`, `cargo test`, examples, CPU wheel + sdist + `pytest`, CMake + CTest, Criterion CPU benches |
| `racecheck` / `initcheck` / `synccheck` | GPU sanitizers | Untested | Not yet run on GPU hardware |
| Multi-GPU execution (general) | Multi-device compute/transfers | Untested | Only `cross_device_buffer_mismatch_is_rejected` passed on 2 GPUs |
| GPU benchmarks & stream overlap (`nsys`) | Profiling | Untested | Hardware overlap unmeasured |
| macOS (CPU-only) | CPU-only stub build | Untested | Not exercised in CI |
| CUDA Toolkit `< 12.4` | CUDA build | Untested | CI compiles against `nvidia/cuda:12.4.1-devel-ubuntu22.04` |

## Backend Selection and Execution Flow

`Executor::with_config(ExecutorConfig)` selects a backend using `BackendPreference`:

- **`Auto`** (default): initializes `CudaBackend` when the native bridge is compiled and a CUDA device is present, otherwise falls back to `CpuBackend`.
- **`Cpu`**: always uses `CpuBackend`.
- **`Cuda`**: requires `CudaBackend`; returns `CuRustError::BackendUnavailable` if unavailable.

Across ABI v2 (`curust_ffi.h`), Rust wraps opaque native handles with `Drop` cleanup, executes work via `StreamPool` and `DeviceBufferPool`, and transfers ownership of pinned/device buffers into `PendingTransfer<T>` for async copies. All C++ exceptions are caught and mapped to raw `i32` status codes converted via `CurustStatus::try_from`. See [docs/architecture.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/architecture.md), [docs/ffi.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/ffi.md), and [docs/memory-model.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/memory-model.md).

## Testing Instructions

```bash
CURUST_ENABLE_CUDA=OFF cargo test --workspace
CURUST_REQUIRE_CUDA=1 cargo test --workspace
```

For full GPU verification (tests, examples, CUDA Python wheel, `pytest`, and `memcheck`), run `bash scripts/verify_gpu.sh` on an NVIDIA GPU host.

## Benchmark Instructions and Methodology

```bash
cargo bench -p curust-sdk
```

`crates/sdk/benches/compute_bench.rs` separates CPU baselines from GPU-gated CUDA phases. See [docs/performance.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/performance.md), [docs/benchmarks/baseline.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/benchmarks/baseline.md), and [docs/benchmarks/phase6.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/docs/benchmarks/phase6.md) for methodology and raw CPU results.

## Configuration and Environment Variables

| Variable / Type | Purpose | Default |
|---|---|---|
| `BackendPreference` | `Auto`, `Cpu`, or `Cuda` backend selection | `Auto` |
| `LaunchConfig` | CUDA `block_size` and `grid_size` (`0` = auto) | `256` / `0` |
| `CURUST_ENABLE_CUDA` | Set to `OFF`, `0`, `false`, or `no` to disable CUDA | Auto-detected |
| `CURUST_REQUIRE_CUDA` | Set to `1`, `ON`, `true`, or `yes` to fail if CUDA/CMake missing | Unset |
| `CURUST_CUDA_ARCHITECTURES` | Semicolon-separated SM targets passed to CMake/NVCC | `75;80;86;89` |

## Current Implementation Limitations

- Compute kernels support `f32`, `f64`, `i32`, and `i64` only; custom `DeviceCopy` types support allocation and copy (Rust API).
- Elementwise tensor operations support up to rank 8 with identical shapes (no broadcasting).
- Prebuilt PyPI wheels are CPU-only (Linux x86_64 `manylinux_2_28` and Windows x86_64, CPython `3.9`–`3.15`); CUDA execution in Python requires building from the PyPI `sdist` (`--no-binary curust`) or local source.
- See [GPU Verification](https://github.com/hasheramin5-cyber/CuRust#gpu-verification) for the exact list of unverified GPU sanitizers, profiling, multi-GPU, and platform items.

## Contributing

Contributions are welcome with or without an NVIDIA GPU. See [CONTRIBUTING.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](https://github.com/hasheramin5-cyber/CuRust/blob/main/CODE_OF_CONDUCT.md).

## License

CuRust is licensed under the [MIT License](https://github.com/hasheramin5-cyber/CuRust/blob/main/LICENSE).

## Acknowledgements

CuRust builds on the Rust standard toolchain, [CMake](https://cmake.org/), [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit), and [Criterion.rs](https://github.com/bheisler/criterion.rs).
