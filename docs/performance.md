# CuRust Performance & Benchmarking

## Kernel Design

The representative kernels in `native/cuda/kernels/vector_ops.cu` establish a clean, coalesced baseline:

- **Coalesced Global Memory Access**: Adjacent threads (`threadIdx.x`) access contiguous `float` elements (`idx = blockIdx.x * blockDim.x + threadIdx.x`).
- **Grid-Stride Loops**: Kernels iterate with stride `blockDim.x * gridDim.x`, supporting arbitrary vector lengths without exceeding hardware grid limits.
- **`__restrict__` Qualifiers**: Read-only input pointers are annotated with `const float* __restrict__` to enable compiler read-only/non-aliasing optimizations.
- **Fused Multiply-Add**: `axpy_kernel` uses `fmaf(alpha, x[i], y[i])`, matching Rust's `f32::mul_add` in `CpuBackend`.

## Separated Benchmark Phases

`benches/compute_bench.rs` uses Criterion to isolate each cost component rather than conflating setup, PCIe transfer, and compute:

1. **Initialization**: `cuda_initialization/context_create_destroy`
2. **Host-to-Device Transfer**: `cuda_separated_phases/h2d_transfer`
3. **Kernel Launch (async)**: `cuda_separated_phases/kernel_axpy_launch`
4. **Kernel Launch + Stream Sync**: `cuda_separated_phases/kernel_axpy_plus_sync`
5. **Device-to-Host Transfer**: `cuda_separated_phases/d2h_transfer`
6. **End-to-End**: `cuda_separated_phases/e2e_axpy` (includes allocation + H2D + kernel + D2H)

Run benchmarks with:

```bash
cargo bench -p curust-sdk
```
