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

- **Safe Rust Public API (`curust-sdk`)**: Unified `Executor` and `ExecutorConfig` for hybrid CPU/GPU dispatch.
- **Backend-Independent Contracts (`curust-core`)**: Trait-based `ComputeBackend` abstraction, input validation, `LaunchConfig`, and structured `CuRustError` reporting.
- **Zero-Dependency CPU Fallback (`curust-cpu-backend`)**: Pure-Rust CPU backend that builds and passes tests without an NVIDIA GPU or CUDA toolkit.
- **Minimal C ABI & C++ Bridge (`native/bridge`)**: Opaque handles (`CurustContext`, `CurustDeviceBuffer`), `#[repr(C)]` descriptors, explicit teardown, and C++ exception containment.
- **Coalesced CUDA Kernels (`native/cuda`)**: Grid-stride `axpy` and `vector_add` kernels with configurable block/grid geometry and SM architecture targets.
- **Separated Benchmark Harness**: Criterion benchmarks isolating initialization, host-to-device transfer, kernel launch, synchronization, and device-to-host transfer.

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
│   ├── core/                   # ComputeBackend trait, errors, LaunchConfig, validation
│   ├── cpu-backend/            # Pure-Rust CPU implementation
│   ├── cuda-backend/           # build.rs, #[repr(C)] FFI, CudaContext/CudaDeviceBuffer
│   └── sdk/                    # Public Executor API and workspace test/bench/example wiring
├── native/
│   ├── bridge/                 # C ABI header and C++ CUDA resource-management bridge
│   └── cuda/                   # CUDA kernel headers and vector_ops.cu
├── tests/
│   ├── integration/            # Hybrid dispatch, validation, and lifecycle tests
│   └── correctness/            # CPU vs. CUDA output parity tests
├── benches/compute_bench.rs    # Separated-phase Criterion benchmarks
├── examples/                   # Example binary (hybrid_vector_ops.rs)
├── scripts/                    # Build/test helper scripts (PowerShell and Bash)
└── docs/                       # Architecture, FFI contract, and performance methodology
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

Run the included example:

```bash
cargo run -p curust-sdk --example hybrid_vector_ops
```

## Available Operations

`ComputeBackend` and `Executor` currently expose two `f32` vector primitives:

- **`axpy(alpha: f32, x: &[f32], y: &mut [f32])`**: Computes `y[i] = alpha * x[i] + y[i]` (using `f32::mul_add` on CPU and `fmaf` on CUDA).
- **`vector_add(a: &[f32], b: &[f32], out: &mut [f32])`**: Computes `out[i] = a[i] + b[i]`.

## Backend Selection and Execution Flow

`Executor::with_config(ExecutorConfig)` selects a backend using `BackendPreference`:

- **`BackendPreference::Auto`** (default): Checks `is_cuda_available()`. If the native CUDA bridge is compiled and at least one CUDA device is present, `CudaBackend` is initialized; otherwise it falls back to `CpuBackend`.
- **`BackendPreference::Cpu`**: Always uses `CpuBackend`.
- **`BackendPreference::Cuda`**: Requires `CudaBackend` and returns `CuRustError::BackendUnavailable` if CUDA is unavailable or disabled.

Across the FFI boundary (`native/bridge/include/curust_ffi.h`), Rust never passes raw heap ownership to C++. `CudaContext` and `CudaDeviceBuffer` wrap opaque native handles with `Drop` cleanup, `CudaBackend` serializes context access via `std::sync::Mutex`, and `curust_bridge.cpp` catches all C++ exceptions before returning `CurustStatus` codes. See [docs/architecture.md](docs/architecture.md) and [docs/ffi.md](docs/ffi.md) for details.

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

`benches/compute_bench.rs` separates CPU baselines from individual CUDA execution phases (`context_create_destroy`, `h2d_transfer`, `kernel_axpy_launch`, `kernel_axpy_plus_sync`, `d2h_transfer`, and `e2e_axpy`). CUDA benchmark groups are skipped automatically when no CUDA device is available. See [docs/performance.md](docs/performance.md) for methodology details.

## Configuration and Environment Variables

| Variable / Type | Purpose | Default |
|---|---|---|
| `BackendPreference` | `Auto`, `Cpu`, or `Cuda` backend selection | `Auto` |
| `LaunchConfig` | CUDA `block_size` and `grid_size` (`0` = auto) | `256` / `0` |
| `CURUST_ENABLE_CUDA` | Set to `OFF`, `0`, `false`, or `no` to disable CUDA | Auto-detected |
| `CURUST_REQUIRE_CUDA` | Set to `1`, `ON`, `true`, or `yes` to fail if CUDA/CMake missing | Unset |
| `CURUST_CUDA_ARCHITECTURES` | Semicolon-separated SM targets passed to CMake/NVCC | `75;80;86;89` |

## Current Implementation Limitations

- Only `f32` `axpy` and `vector_add` kernels are implemented.
- `CudaContext` uses a single non-blocking CUDA stream guarded by a `Mutex`; multi-stream concurrency and pinned host memory are not yet implemented.
- Native CUDA runtime execution requires an NVIDIA GPU and has not been verified in CI (GitHub Actions runs CPU-only and CMake stub checks).

## Contributing

Contributions are welcome for both CPU-only and CUDA components. You do not need an NVIDIA GPU to contribute to documentation, Rust core/CPU crates, or build/CI tooling. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

CuRust is licensed under the [MIT License](LICENSE).

## Acknowledgements

CuRust builds on the Rust standard toolchain, [CMake](https://cmake.org/), [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit), and [Criterion.rs](https://github.com/bheisler/criterion.rs) for benchmarking.
