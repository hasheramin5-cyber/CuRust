# CuRust Phase 0 Baseline Benchmarks

Recorded BEFORE any Phase 0 code changes.

## Snapshot

- **Date**: 2026-12-23
- **Git commit**: `83f1067` (tag `v0.1.0`, `main`)
- **Command**:
  ```cmd
  cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && set CURUST_ENABLE_CUDA=OFF && cargo bench -p curust-sdk --bench compute_bench --jobs 4'
  ```

## Environment & Toolchain Versions

| Component | Version / Detail |
|---|---|
| OS | `Microsoft Windows NT 10.0.26300.0` |
| CPU | `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel` (12 logical processors) |
| `rustc` | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| `cargo` | `cargo 1.100.1 (3acc79c0c 2026-11-05)` |
| `cl.exe` (MSVC) | `Microsoft (R) C/C++ Optimizing Compiler Version 19.44.35229 for x64` |
| `cmake` | `cmake version 4.4.4` |
| `git` | `git version 2.54.0.windows.1` |
| `gh` | `gh version 2.108.0 (2026-12-16)` |
| `python` | `Python 3.12.10` |
| `criterion` | `0.8.2` |
| `nvcc` | Not installed |
| `nvidia-smi` | Not installed |

## Baseline Verification Results (Pre-Change)

| Check | Result |
|---|---|
| `cargo fmt --all -- --check` | Passed |
| `cargo clippy --workspace --all-targets -- -D warnings` | Passed |
| `cargo test --workspace` (`CURUST_ENABLE_CUDA=OFF`) | Passed (`curust-core`: 3, `curust-cpu-backend`: 4, `curust-cuda-backend`: 2, `curust-sdk`: 3, `cpu_gpu_parity`: 2 [GPU assertions silently skipped pre-fix], `hybrid_execution`: 3) |
| CMake CPU-stub build (`-DCURUST_ENABLE_CUDA=OFF -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded`) | Passed (`curust_bridge.lib` built with MSVC 19.44.35229) |

Note: An initial `cargo bench` run hit a transient `only metadata stub found for rlib dependency core` error; re-running with `--jobs 4` completed cleanly.

## Executed vs. Skipped Benchmark Groups

- **Executed**: `cpu_compute` (`axpy` and `vector_add` for `1024`, `65536`, `1048576` `f32` elements).
- **Not executed (no CUDA toolkit / NVIDIA GPU)**: `cuda_initialization` and `cuda_separated_phases`.

## Raw Criterion Output

```text
     Running ..\..\benches\compute_bench.rs (target\release\build\curust-sdk/32b69949607b5c4e\out\compute_bench-32b69949607b5c4e.exe)
Gnuplot not found, using plotters backend
Benchmarking cpu_compute/axpy/1024
Benchmarking cpu_compute/axpy/1024: Warming up for 3.0000 s
Benchmarking cpu_compute/axpy/1024: Collecting 100 samples in estimated 5.0035 s (6.8M iterations)
Benchmarking cpu_compute/axpy/1024: Analyzing
cpu_compute/axpy/1024   time:   [649.35 ns 654.50 ns 659.64 ns]
Found 1 outliers among 100 measurements (1.00%)
  1 (1.00%) high severe
Benchmarking cpu_compute/vector_add/1024
Benchmarking cpu_compute/vector_add/1024: Warming up for 3.0000 s
Benchmarking cpu_compute/vector_add/1024: Collecting 100 samples in estimated 5.0001 s (67M iterations)
Benchmarking cpu_compute/vector_add/1024: Analyzing
cpu_compute/vector_add/1024
                        time:   [77.036 ns 78.062 ns 79.142 ns]
Found 3 outliers among 100 measurements (3.00%)
  3 (3.00%) high mild
Benchmarking cpu_compute/axpy/65536
Benchmarking cpu_compute/axpy/65536: Warming up for 3.0000 s
Benchmarking cpu_compute/axpy/65536: Collecting 100 samples in estimated 5.0890 s (76k iterations)
Benchmarking cpu_compute/axpy/65536: Analyzing
cpu_compute/axpy/65536  time:   [48.894 µs 49.878 µs 51.041 µs]
Found 10 outliers among 100 measurements (10.00%)
  8 (8.00%) high mild
  2 (2.00%) high severe
Benchmarking cpu_compute/vector_add/65536
Benchmarking cpu_compute/vector_add/65536: Warming up for 3.0000 s
Benchmarking cpu_compute/vector_add/65536: Collecting 100 samples in estimated 5.0023 s (566k iterations)
Benchmarking cpu_compute/vector_add/65536: Analyzing
cpu_compute/vector_add/65536
                        time:   [6.2507 µs 6.3781 µs 6.5344 µs]
Found 5 outliers among 100 measurements (5.00%)
  2 (2.00%) high mild
  3 (3.00%) high severe
Benchmarking cpu_compute/axpy/1048576
Benchmarking cpu_compute/axpy/1048576: Warming up for 3.0000 s
Benchmarking cpu_compute/axpy/1048576: Collecting 100 samples in estimated 8.4816 s (10k iterations)
Benchmarking cpu_compute/axpy/1048576: Analyzing
cpu_compute/axpy/1048576
                        time:   [783.06 µs 806.75 µs 830.98 µs]
Found 3 outliers among 100 measurements (3.00%)
  2 (2.00%) high mild
  1 (1.00%) high severe
Benchmarking cpu_compute/vector_add/1048576
Benchmarking cpu_compute/vector_add/1048576: Warming up for 3.0000 s
Benchmarking cpu_compute/vector_add/1048576: Collecting 100 samples in estimated 7.4687 s (15k iterations)
Benchmarking cpu_compute/vector_add/1048576: Analyzing
cpu_compute/vector_add/1048576
                        time:   [379.70 µs 392.74 µs 407.47 µs]
Found 5 outliers among 100 measurements (5.00%)
  4 (4.00%) high mild
  1 (1.00%) high severe
```
