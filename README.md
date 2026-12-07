# CuRust

**Bridging Rust's Safety with CUDA's Parallel Computing Power.**

CuRust is a modular, performance-oriented hybrid CPU/GPU computing framework that combines Rust's memory safety and explicit ownership model with NVIDIA CUDA's parallel execution architecture.

## Key Capabilities

- **Safe Rust Public API (`curust-sdk`)**: Unified `Executor` with explicit `Auto`, `Cpu`, and `Cuda` backend selection.
- **Backend-Independent Contracts (`curust-core`)**: Trait-based `ComputeBackend` abstraction, input validation, and structured `CuRustError` handling.
- **Independent CPU Fallback (`curust-cpu-backend`)**: Zero-dependency pure-Rust execution path that builds and runs without a CUDA toolkit.
- **Minimal C ABI & C++ Bridge (`native/bridge`)**: Opaque handles, `#[repr(C)]` POD descriptors, explicit resource lifecycle, and full C++ exception containment.
- **Optimized Baseline CUDA Kernels (`native/cuda`)**: Coalesced grid-stride kernels (`axpy`, `vector_add`) with configurable block/grid launch geometry and target SM architectures.
- **Separated Performance Benchmarking**: Criterion benchmarks isolating initialization, H2D transfer, kernel launch, synchronization, and D2H transfer costs.

## Architecture

```mermaid
flowchart LR
    API["Rust Public API (crates/sdk)"] --> Core["Rust Core (crates/core)"]
    Core --> CPU["CPU Backend (crates/cpu-backend)"]
    Core --> FFI["FFI Boundary (crates/cuda-backend/src/ffi.rs)"]
    FFI --> ABI["C ABI (native/bridge/include/curust_ffi.h)"]
    ABI --> Bridge["C++/CUDA Bridge (native/bridge/src/curust_bridge.cpp)"]
    Bridge --> Kernels["CUDA Kernels (native/cuda/kernels/vector_ops.cu)"]
    Kernels --> GPU["GPU Execution"]

    Build["Build Orchestrator (build.rs + CMakeLists.txt + NVCC)"] -.-> Bridge
    Build -.-> Kernels
```

## Repository Structure

```text
CuRust/
├── Cargo.toml
├── CMakeLists.txt
├── LICENSE
├── README.md
├── .github/workflows/ci.yml
├── crates/
│   ├── core/               # Traits, error types, LaunchConfig, validation
│   ├── cpu-backend/        # Pure-Rust CPU ComputeBackend
│   ├── cuda-backend/       # build.rs, #[repr(C)] FFI, safe CudaContext/CudaDeviceBuffer
│   └── sdk/                # Public Executor API and re-exports
├── native/
│   ├── bridge/
│   │   ├── CMakeLists.txt
│   │   ├── include/curust_ffi.h
│   │   └── src/curust_bridge.cpp
│   └── cuda/
│       ├── CMakeLists.txt
│       ├── include/curust_kernels.cuh
│       └── kernels/vector_ops.cu
├── tests/
│   ├── integration/hybrid_execution.rs
│   └── correctness/cpu_gpu_parity.rs
├── benches/compute_bench.rs
├── examples/hybrid_vector_ops.rs
├── scripts/
│   ├── build_and_test.ps1
│   └── build_and_test.sh
└── docs/
    ├── architecture.md
    ├── ffi.md
    └── performance.md
```

## Installation Requirements

- **Required (CPU & Core)**: Rust toolchain (`rustc` / `cargo`, edition 2021).
- **Optional (CUDA GPU Execution)**:
  - CMake `>= 3.20`
  - NVIDIA CUDA Toolkit (`nvcc` and `cudart`)
  - C++17-compatible host compiler (MSVC on Windows, GCC/Clang on Linux)

## Build Instructions

### Automatic Detection (Uses CUDA if installed, otherwise CPU-only mode)

```bash
cargo build --workspace
```

### Explicit CPU-Only Build

```bash
CURUST_ENABLE_CUDA=OFF cargo build --workspace
```

### Require CUDA & Target Specific SM Architectures

```bash
CURUST_REQUIRE_CUDA=1 CURUST_CUDA_ARCHITECTURES="80;86;89" cargo build --workspace
```

### Standalone Native CMake Build

```bash
cmake -S . -B build -DCURUST_ENABLE_CUDA=ON
cmake --build build --parallel
```

## Usage Example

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

## Testing & Benchmarks

Run all unit, integration, and CPU/GPU parity tests:

```bash
cargo test --workspace
```

Run Criterion benchmarks:

```bash
cargo bench -p curust-sdk
```

## Backend Configuration

| Variable / Type | Purpose | Default |
|---|---|---|
| `BackendPreference` | `Auto`, `Cpu`, or `Cuda` dispatch policy | `Auto` |
| `LaunchConfig` | `block_size` and `grid_size` (`0` = auto) | `256` / `0` |
| `CURUST_ENABLE_CUDA` | Set to `OFF` / `0` to disable CUDA detection | Enabled if found |
| `CURUST_REQUIRE_CUDA` | Set to `1` to fail build if CUDA/CMake missing | Unset |
| `CURUST_CUDA_ARCHITECTURES` | Semicolon-separated SM targets for `nvcc` | `75;80;86;89` |

See [docs/architecture.md](docs/architecture.md), [docs/ffi.md](docs/ffi.md), and [docs/performance.md](docs/performance.md) for detailed design notes.
