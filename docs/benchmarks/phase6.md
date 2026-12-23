# CuRust Phase 6 Benchmarks

Recorded on branch `phase-6-validation-benchmarks` (after adding `#[inline]` to `NumericElement` impl methods in `crates/core/src/dtype.rs`).

## Snapshot

- **Date**: 2026-12-23
- **Branch**: `phase-6-validation-benchmarks` (base `main` @ `d9cc831`, `v0.5.0`)
- **Command**:
  ```cmd
  cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && set CURUST_ENABLE_CUDA=OFF && cargo bench -p curust-sdk --bench compute_bench --jobs 4'
  ```

## Environment & Toolchain Versions

Same host and toolchain as [baseline.md](baseline.md):

| Component | Version / Detail |
|---|---|
| OS | `Microsoft Windows NT 10.0.26300.0` |
| CPU | `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel` (12 logical processors, hybrid P+E cores) |
| `rustc` | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| `cargo` | `cargo 1.100.1 (3acc79c0c 2026-11-05)` |
| `cl.exe` (MSVC) | `Microsoft (R) C/C++ Optimizing Compiler Version 19.44.35229 for x64` |
| `criterion` | `0.8.2` |
| `nvcc` / `nvidia-smi` | Not installed |

## Executed vs. Skipped Benchmark Groups

- **Executed**: `cpu_compute`, `cpu_typed_compute`, `cpu_strided_tensor`.
- **Not executed (no CUDA toolkit / NVIDIA GPU)**: `cuda_initialization`, `cuda_separated_phases`, `cuda_async_pinned`.

## Phase 0 (`v0.1.0`) vs. Phase 6 CPU Comparison

Comparison of median point estimates against the recorded Phase 0 baseline (`83f1067`) in [baseline.md](baseline.md). (Criterion's `change:` line in the raw log below compares against the immediately preceding local run prior to adding `#[inline]`, not against `83f1067`.)

| Benchmark | Phase 0 (`v0.1.0`) Median [95% CI] | Phase 6 Median [95% CI] | Delta vs. Phase 0 | Outliers (Phase 6) |
|---|---|---|---|---|
| `cpu_compute/axpy/1024` | `654.50 ns` `[649.35, 659.64]` | `766.21 ns` `[754.16, 778.42]` | `+17.1%` (slower) | 8 (6 mild, 2 severe) |
| `cpu_compute/vector_add/1024` | `78.062 ns` `[77.036, 79.142]` | `76.355 ns` `[74.970, 77.790]` | `-2.2%` (faster) | 4 (4 mild) |
| `cpu_compute/axpy/65536` | `49.878 µs` `[48.894, 51.041]` | `103.14 µs` `[73.179, 135.01]` | `+106.8%` (slower) | 15 (15 severe) |
| `cpu_compute/vector_add/65536` | `6.3781 µs` `[6.2507, 6.5344]` | `22.332 µs` `[20.622, 23.931]` | `+250.1%` (slower) | 0 |
| `cpu_compute/axpy/1048576` | `806.75 µs` `[783.06, 830.98]` | `1.0052 ms` `[0.9791, 1.0353]` | `+24.6%` (slower) | 5 (4 mild, 1 severe) |
| `cpu_compute/vector_add/1048576` | `392.74 µs` `[379.70, 407.47]` | `377.67 µs` `[362.14, 397.40]` | `-3.8%` (faster) | 3 (3 mild) |

**Variance note**: Earlier unrecorded runs of the same code on this Windows 11 Intel Raptor Lake hybrid P+E core host showed large run-to-run swings (for example `cpu_compute/axpy/65536` measuring `42.17 µs`, `cpu_compute/vector_add/65536` measuring `6.97 µs`, and `cpu_compute/axpy/1048576` spiking to `2.53 ms`–`5.47 ms` with 15–20 severe outliers) without any change to the loop algorithm (`y[i] = alpha.mul_add(x[i], y[i])`). The table above reports the single full run captured after adding `#[inline]` to `NumericElement` without cherry-picking; CPU-bound microbenchmarks on this host should be interpreted with that OS/scheduler variance in mind. No CUDA performance numbers exist yet.

## New Phase 6 Benchmark Groups

| Benchmark | Median [95% CI] | Outliers |
|---|---|---|
| `cpu_typed_compute/axpy_f64/1024` | `4.5857 µs` `[4.4352, 4.7302]` | 15 (4 low severe, 2 low mild, 6 high mild, 3 high severe) |
| `cpu_typed_compute/axpy_i32/1024` | `197.86 ns` `[186.70, 212.37]` | 0 |
| `cpu_typed_compute/axpy_i64/1024` | `402.99 ns` `[390.89, 416.81]` | 6 (6 high mild) |
| `cpu_typed_compute/axpy_f64/65536` | `74.667 µs` `[66.329, 83.083]` | 16 (6 high mild, 10 high severe) |
| `cpu_typed_compute/axpy_i32/65536` | `25.613 µs` `[24.844, 26.472]` | 1 (1 high mild) |
| `cpu_typed_compute/axpy_i64/65536` | `28.232 µs` `[27.474, 29.052]` | 6 (2 high mild, 4 high severe) |
| `cpu_strided_tensor/tensor_add_transposed_256x256_f32` | `1.5253 ms` `[1.3539, 1.7007]` | 0 |

## Verbatim Raw Criterion Output

```text
   Compiling curust-core v0.5.0 (C:\Users\User\Desktop\Github\CuRust\crates\core)
warning: curust-cuda-backend@0.5.0: CuRust: CUDA disabled via CURUST_ENABLE_CUDA; building in CPU-only mode.
   Compiling curust-cuda-backend v0.5.0 (C:\Users\User\Desktop\Github\CuRust\crates\cuda-backend)
   Compiling curust-cpu-backend v0.5.0 (C:\Users\User\Desktop\Github\CuRust\crates\cpu-backend)
   Compiling curust-sdk v0.5.0 (C:\Users\User\Desktop\Github\CuRust\crates\sdk)
    Finished `bench` profile [optimized] target(s) in 32.13s
     Running ..\..\benches\compute_bench.rs (target\release\build\curust-sdk/0b490ff1878b9d8e\out\compute_bench-0b490ff1878b9d8e.exe)
Gnuplot not found, using plotters backend
Benchmarking cpu_compute/axpy/1024
Benchmarking cpu_compute/axpy/1024: Warming up for 3.0000 s
Benchmarking cpu_compute/axpy/1024: Collecting 100 samples in estimated 5.0019 s (5.7M iterations)
Benchmarking cpu_compute/axpy/1024: Analyzing
cpu_compute/axpy/1024   time:   [754.16 ns 766.21 ns 778.42 ns]
                        change: [−20.467% −16.155% −12.062%] (p = 0.00 < 0.05)
                        Performance has improved.
Found 8 outliers among 100 measurements (8.00%)
  6 (6.00%) high mild
  2 (2.00%) high severe
Benchmarking cpu_compute/vector_add/1024
Benchmarking cpu_compute/vector_add/1024: Warming up for 3.0000 s
Benchmarking cpu_compute/vector_add/1024: Collecting 100 samples in estimated 5.0000 s (62M iterations)
Benchmarking cpu_compute/vector_add/1024: Analyzing
cpu_compute/vector_add/1024
                        time:   [74.970 ns 76.355 ns 77.790 ns]
                        change: [+10.561% +12.577% +14.723%] (p = 0.00 < 0.05)
                        Performance has regressed.
Found 4 outliers among 100 measurements (4.00%)
  4 (4.00%) high mild
Benchmarking cpu_compute/axpy/65536
Benchmarking cpu_compute/axpy/65536: Warming up for 3.0000 s
Benchmarking cpu_compute/axpy/65536: Collecting 100 samples in estimated 5.1472 s (96k iterations)
Benchmarking cpu_compute/axpy/65536: Analyzing
cpu_compute/axpy/65536  time:   [73.179 µs 103.14 µs 135.01 µs]
                        change: [+41.801% +77.387% +123.99%] (p = 0.00 < 0.05)
                        Performance has regressed.
Found 15 outliers among 100 measurements (15.00%)
  15 (15.00%) high severe
Benchmarking cpu_compute/vector_add/65536
Benchmarking cpu_compute/vector_add/65536: Warming up for 3.0000 s
Benchmarking cpu_compute/vector_add/65536: Collecting 100 samples in estimated 5.0016 s (616k iterations)
Benchmarking cpu_compute/vector_add/65536: Analyzing
cpu_compute/vector_add/65536
                        time:   [20.622 µs 22.332 µs 23.931 µs]
                        change: [+103.52% +132.06% +161.38%] (p = 0.00 < 0.05)
                        Performance has regressed.
Benchmarking cpu_compute/axpy/1048576
Benchmarking cpu_compute/axpy/1048576: Warming up for 3.0000 s
Benchmarking cpu_compute/axpy/1048576: Collecting 100 samples in estimated 5.0867 s (1400 iterations)
Benchmarking cpu_compute/axpy/1048576: Analyzing
cpu_compute/axpy/1048576
                        time:   [979.12 µs 1.0052 ms 1.0353 ms]
                        change: [−82.951% −81.639% −80.075%] (p = 0.00 < 0.05)
                        Performance has improved.
Found 5 outliers among 100 measurements (5.00%)
  4 (4.00%) high mild
  1 (1.00%) high severe
Benchmarking cpu_compute/vector_add/1048576
Benchmarking cpu_compute/vector_add/1048576: Warming up for 3.0000 s
Benchmarking cpu_compute/vector_add/1048576: Collecting 100 samples in estimated 7.7712 s (10k iterations)
Benchmarking cpu_compute/vector_add/1048576: Analyzing
cpu_compute/vector_add/1048576
                        time:   [362.14 µs 377.67 µs 397.40 µs]
                        change: [+11.357% +22.004% +33.983%] (p = 0.00 < 0.05)
                        Performance has regressed.
Found 3 outliers among 100 measurements (3.00%)
  3 (3.00%) high mild

Benchmarking cpu_typed_compute/axpy_f64/1024
Benchmarking cpu_typed_compute/axpy_f64/1024: Warming up for 3.0000 s
Benchmarking cpu_typed_compute/axpy_f64/1024: Collecting 100 samples in estimated 5.0076 s (3.2M iterations)
Benchmarking cpu_typed_compute/axpy_f64/1024: Analyzing
cpu_typed_compute/axpy_f64/1024
                        time:   [4.4352 µs 4.5857 µs 4.7302 µs]
                        change: [+53.129% +80.127% +115.32%] (p = 0.00 < 0.05)
                        Performance has regressed.
Found 15 outliers among 100 measurements (15.00%)
  4 (4.00%) low severe
  2 (2.00%) low mild
  6 (6.00%) high mild
  3 (3.00%) high severe
Benchmarking cpu_typed_compute/axpy_i32/1024
Benchmarking cpu_typed_compute/axpy_i32/1024: Warming up for 3.0000 s
Benchmarking cpu_typed_compute/axpy_i32/1024: Collecting 100 samples in estimated 5.0012 s (12M iterations)
Benchmarking cpu_typed_compute/axpy_i32/1024: Analyzing
cpu_typed_compute/axpy_i32/1024
                        time:   [186.70 ns 197.86 ns 212.37 ns]
                        change: [+15.039% +32.810% +54.324%] (p = 0.00 < 0.05)
                        Performance has regressed.
Benchmarking cpu_typed_compute/axpy_i64/1024
Benchmarking cpu_typed_compute/axpy_i64/1024: Warming up for 3.0000 s
Benchmarking cpu_typed_compute/axpy_i64/1024: Collecting 100 samples in estimated 5.0009 s (12M iterations)
Benchmarking cpu_typed_compute/axpy_i64/1024: Analyzing
cpu_typed_compute/axpy_i64/1024
                        time:   [390.89 ns 402.99 ns 416.81 ns]
                        change: [−56.226% −50.370% −43.145%] (p = 0.00 < 0.05)
                        Performance has improved.
Found 6 outliers among 100 measurements (6.00%)
  6 (6.00%) high mild
Benchmarking cpu_typed_compute/axpy_f64/65536
Benchmarking cpu_typed_compute/axpy_f64/65536: Warming up for 3.0000 s
Benchmarking cpu_typed_compute/axpy_f64/65536: Collecting 100 samples in estimated 5.4363 s (56k iterations)
Benchmarking cpu_typed_compute/axpy_f64/65536: Analyzing
cpu_typed_compute/axpy_f64/65536
                        time:   [66.329 µs 74.667 µs 83.083 µs]
                        change: [−33.845% −22.184% −8.5266%] (p = 0.01 < 0.05)
                        Performance has improved.
Found 16 outliers among 100 measurements (16.00%)
  6 (6.00%) high mild
  10 (10.00%) high severe
Benchmarking cpu_typed_compute/axpy_i32/65536
Benchmarking cpu_typed_compute/axpy_i32/65536: Warming up for 3.0000 s
Benchmarking cpu_typed_compute/axpy_i32/65536: Collecting 100 samples in estimated 5.1060 s (172k iterations)
Benchmarking cpu_typed_compute/axpy_i32/65536: Analyzing
cpu_typed_compute/axpy_i32/65536
                        time:   [24.844 µs 25.613 µs 26.472 µs]
                        change: [+30.732% +40.551% +51.904%] (p = 0.00 < 0.05)
                        Performance has regressed.
Found 1 outliers among 100 measurements (1.00%)
  1 (1.00%) high mild
Benchmarking cpu_typed_compute/axpy_i64/65536
Benchmarking cpu_typed_compute/axpy_i64/65536: Warming up for 3.0000 s
Benchmarking cpu_typed_compute/axpy_i64/65536: Collecting 100 samples in estimated 5.2504 s (86k iterations)
Benchmarking cpu_typed_compute/axpy_i64/65536: Analyzing
cpu_typed_compute/axpy_i64/65536
                        time:   [27.474 µs 28.232 µs 29.052 µs]
                        change: [−16.803% −11.115% −4.6746%] (p = 0.00 < 0.05)
                        Performance has improved.
Found 6 outliers among 100 measurements (6.00%)
  2 (2.00%) high mild
  4 (4.00%) high severe

Benchmarking cpu_strided_tensor/tensor_add_transposed_256x256_f32
Benchmarking cpu_strided_tensor/tensor_add_transposed_256x256_f32: Warming up for 3.0000 s
Benchmarking cpu_strided_tensor/tensor_add_transposed_256x256_f32: Collecting 100 samples in estimated 5.0913 s (1900 iterations)
Benchmarking cpu_strided_tensor/tensor_add_transposed_256x256_f32: Analyzing
cpu_strided_tensor/tensor_add_transposed_256x256_f32
                        time:   [1.3539 ms 1.5253 ms 1.7007 ms]
                        change: [−32.711% −20.159% −6.4743%] (p = 0.01 < 0.05)
                        Performance has improved.
```
