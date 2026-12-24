# CuRust Performance & Benchmarking

This document describes CuRust's kernel baseline design, benchmarking methodology, and measured CPU-only results. **No GPU benchmark numbers are included or claimed** because no NVIDIA GPU was available locally or in CI; run `cargo bench -p curust-sdk` on target NVIDIA hardware to collect CUDA measurements.

## Kernel Design

The kernels in `crates/cuda-backend/native/cuda/kernels/vector_ops.cu` are explicitly instantiated for `float`, `double`, `int32_t`, and `int64_t`:

- **Coalesced Global Memory Access**: Adjacent threads (`threadIdx.x`) access contiguous elements (`idx = blockIdx.x * blockDim.x + threadIdx.x`).
- **Grid-Stride Loops**: Kernels iterate with stride `blockDim.x * gridDim.x`, supporting arbitrary vector lengths without exceeding hardware grid limits.
- **`__restrict__` Qualifiers**: Read-only input pointers are annotated with `const T* __restrict__` to enable compiler read-only/non-aliasing optimizations.
- **Exact Scalar Semantics**: Floating-point `axpy` uses `fmaf`/`fma` matching Rust's `mul_add`; signed integer ops use unsigned wrapping arithmetic matching Rust's `wrapping_mul`/`wrapping_add`.

## Separated Benchmark Phases

`crates/sdk/benches/compute_bench.rs` uses Criterion (`1_024`, `65_536`, and `1_048_576` elements) to isolate each cost component rather than conflating setup, PCIe transfer, and compute:

1. **CPU `f32` Baseline**: `cpu_compute/axpy` and `cpu_compute/vector_add`
2. **CPU Typed & Strided**: `cpu_typed_compute` (`f64`, `i32`, `i64` for `1_024`, `65_536`) and `cpu_strided_tensor/tensor_add_transposed_256x256_f32`
3. **CUDA Initialization (GPU-gated)**: `cuda_initialization/context_create_destroy`
4. **CUDA Separated Phases (GPU-gated)**: `h2d_transfer`, `kernel_axpy_launch`, `kernel_axpy_plus_sync`, `d2h_transfer`, `e2e_axpy`
5. **CUDA Async Pinned & Pooled (GPU-gated)**: `cuda_async_pinned/pinned_h2d_axpy_d2h_synced` (including `wait()` sync) and `cuda_async_pinned/pooled_e2e_axpy`

## Measured CPU Results: Phase 0 (`v0.1.0`) vs. Phase 6

Full raw outputs and host specs: [docs/benchmarks/baseline.md](benchmarks/baseline.md) and [docs/benchmarks/phase6.md](benchmarks/phase6.md).

| Benchmark | Phase 0 (`v0.1.0`) Median | Phase 6 Median | Delta vs. Phase 0 |
|---|---|---|---|
| `cpu_compute/axpy/1024` | `654.50 ns` | `766.21 ns` | `+17.1%` |
| `cpu_compute/vector_add/1024` | `78.062 ns` | `76.355 ns` | `-2.2%` |
| `cpu_compute/axpy/65536` | `49.878 µs` | `103.14 µs` | `+106.8%` |
| `cpu_compute/vector_add/65536` | `6.3781 µs` | `22.332 µs` | `+250.1%` |
| `cpu_compute/axpy/1048576` | `806.75 µs` | `1.0052 ms` | `+24.6%` |
| `cpu_compute/vector_add/1048576` | `392.74 µs` | `377.67 µs` | `-3.8%` |

Large positive deltas on `65536` in this run are accompanied by heavy scheduler/host variance observed across identical reruns on Windows 11 with Intel Raptor Lake hybrid P+E cores (for example `axpy/65536` ranging from `42.17 µs` to `103.14 µs` and `vector_add/65536` from `6.97 µs` to `22.33 µs`). The table reports the single full run captured after adding `#[inline]` to `NumericElement` without cherry-picking.

## Multi-Stream Concurrency vs. Hardware Overlap

Multiple non-blocking CUDA streams enable concurrent submission and remove host-side serialization, and the reusable `DeviceBufferPool` avoids `cudaFree` implicit synchronization. **However, multiple streams do not guarantee hardware kernel overlap** — actual overlap depends on GPU SM/copy-engine utilization, pinned host memory, kernel duration, and driver scheduling.

Do not claim GPU overlap without measuring it on target hardware using a profiler (for example NVIDIA Nsight Systems, `nsys profile --stats=true ...`) or comparing single-stream vs. multi-stream total elapsed wall time including synchronization. GPU runtime overlap has **not** been measured locally or in CI.

## GPU Hardware Verification Status

### Latest — Kaggle 2× Tesla T4 (`0.8.1` Packaging, `b53595a`, `2026-12-24`)

- **Hardware / Toolkit**: 2× NVIDIA Tesla T4 (driver `580.178.04`), CUDA `13.0`, Python `3.13.16`.
- **`scripts/verify_gpu.sh`**: `RESULT: PASS`; `memcheck` OK on `curust_cuda_backend`, `curust_sdk`, `cpu_gpu_parity`, and `hybrid_execution`. `cross_device_buffer_mismatch_is_rejected` ran with 2 GPUs and passed for the first time.
- **`sdist` CUDA install** (via `virtualenv`, as `python -m venv` failed at `ensurepip` on Kaggle): `curust 0.8.1`, CUDA available, `2` devices, `37` pytest passed, `python_hybrid_ops.py` on the `cuda` backend: `PASS`.

### Prior — Single Tesla T4 (`v0.8.0`, `e297692`, `2026-12-23T19:56:11Z`)

- **Hardware / Toolchains**: NVIDIA Tesla T4 (`15360 MiB`, driver `580.82.07`, SM `75`), CUDA `13.0`, `rustc 1.100.1`, `Python 3.13.18`.
- **Passed**: `CURUST_REQUIRE_CUDA=1 cargo test --workspace` (1 test skipped: `cross_device_buffer_mismatch_is_rejected`, required 2 GPUs), Rust examples (`hybrid_vector_ops`, `typed_strided_tensors`) on `Cuda (Tesla T4)`, CUDA Python wheel + `pytest` (`37 passed`) + `examples/python_hybrid_ops.py` on `cuda (Tesla T4)`, and `compute-sanitizer --tool memcheck --leak-check full --report-api-errors no` (`0` errors, `0` leaks on `curust_cuda_backend`, `curust_sdk`, `cpu_gpu_parity`, and `hybrid_execution`).

Still **unverified**: `racecheck`, `initcheck`, `synccheck`, GPU Criterion benchmarks, multi-GPU execution in general (only `cross_device_buffer_mismatch_is_rejected` passed on 2 GPUs), multi-stream hardware overlap (`nsys`), macOS CPU-only builds, and CUDA Toolkit `< 12.4`.

## Commands for Real NVIDIA GPU Verification

```bash
# 1. Require CUDA and run all unit, integration, parity, and stress tests
CURUST_REQUIRE_CUDA=1 cargo test --workspace -- --nocapture

# 2. Run CUDA memory, race, init, and sync sanitizers against compiled test binaries
compute-sanitizer --tool memcheck <test-binary>
compute-sanitizer --tool racecheck <test-binary>
compute-sanitizer --tool initcheck <test-binary>
compute-sanitizer --tool synccheck <test-binary>

# 3. Collect real GPU benchmark numbers (including cuda_separated_phases and cuda_async_pinned)
CURUST_REQUIRE_CUDA=1 cargo bench -p curust-sdk --bench compute_bench

# 4. Profile multi-stream concurrency / overlap
nsys profile --stats=true CURUST_REQUIRE_CUDA=1 cargo test -p curust-sdk --test hybrid_execution concurrent_stream_pool_and_event_handoff -- --nocapture
```
