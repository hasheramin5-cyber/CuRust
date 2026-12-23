# CuRust Performance & Benchmarking

This document describes CuRust's kernel baseline design and benchmarking methodology. No measured GPU or CPU benchmark numbers are claimed or included here; run `cargo bench -p curust-sdk` on target hardware to collect measurements.

## Kernel Design

The representative kernels in `native/cuda/kernels/vector_ops.cu` establish a clean, coalesced baseline:

- **Coalesced Global Memory Access**: Adjacent threads (`threadIdx.x`) access contiguous `float` elements (`idx = blockIdx.x * blockDim.x + threadIdx.x`).
- **Grid-Stride Loops**: Kernels iterate with stride `blockDim.x * gridDim.x`, supporting arbitrary vector lengths without exceeding hardware grid limits.
- **`__restrict__` Qualifiers**: Read-only input pointers are annotated with `const float* __restrict__` to enable compiler read-only/non-aliasing optimizations.
- **Fused Multiply-Add**: `axpy_kernel` uses `fmaf(alpha, x[i], y[i])`, matching Rust's `f32::mul_add` in `CpuBackend`.

## Separated Benchmark Phases

`benches/compute_bench.rs` uses Criterion (`1_024`, `65_536`, and `1_048_576` elements) to isolate each cost component rather than conflating setup, PCIe transfer, and compute:

1. **CPU Baseline**: `cpu_compute/axpy` and `cpu_compute/vector_add`
2. **Initialization**: `cuda_initialization/context_create_destroy`
3. **Host-to-Device Transfer**: `cuda_separated_phases/h2d_transfer`
4. **Kernel Launch (async)**: `cuda_separated_phases/kernel_axpy_launch`
5. **Kernel Launch + Stream Sync**: `cuda_separated_phases/kernel_axpy_plus_sync`
6. **Device-to-Host Transfer**: `cuda_separated_phases/d2h_transfer`
7. **End-to-End**: `cuda_separated_phases/e2e_axpy` (includes allocation, H2D, kernel, and D2H)

Run benchmarks with:

```bash
cargo bench -p curust-sdk
```

## Multi-Stream Concurrency vs. Hardware Overlap

Multiple non-blocking CUDA streams enable concurrent submission and remove host-side serialization, and the reusable `DeviceBufferPool` avoids `cudaFree` implicit synchronization. **However, multiple streams do not guarantee hardware kernel overlap** — actual overlap depends on GPU SM/copy-engine utilization, pinned host memory, kernel duration, and driver scheduling.

Do not claim GPU overlap without measuring it on target hardware using a profiler (for example NVIDIA Nsight Systems, `nsys profile --stats=true ...`) or comparing single-stream vs. multi-stream total elapsed wall time including synchronization. As of `v0.5.0`, GPU runtime overlap has **not** been measured locally or in CI.
