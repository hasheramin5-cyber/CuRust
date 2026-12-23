# CuRust Upgrade Status

Read this file first when resuming work.

## Environment Summary (Recorded Phase 0)

- Host OS: `Microsoft Windows NT 10.0.26300.0`
- CPU: `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel` (12 logical processors)
- Rust: `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1 (3acc79c0c 2026-11-05)`
- MSVC: `19.44.35229 for x64`
- CMake: `4.4.4`
- Git: `2.54.0.windows.1`
- GitHub CLI: `2.108.0` (authenticated as `hasheramin5-cyber`)
- Python: `3.12.10`
- CUDA Toolkit (`nvcc`) / NVIDIA driver (`nvidia-smi`): **Not installed on this machine**
- **GPU runtime status**: **Unverified locally (no NVIDIA GPU)**

## Phase Tracker

| Phase | Title | Status | Verified How | Pending |
|---|---|---|---|---|
| 0 | Audit, baseline, and safety fixes | Done (merged PR #3, `c25abf9`) | Baseline `fmt`/`clippy`/`test`, CMake CPU-stub build, and Criterion CPU benchmark recorded in `docs/benchmarks/baseline.md`. Fixes (a)–(f) passed locally and in GitHub Actions CI (including CTest `curust_bridge_tests` and `CURUST_REQUIRE_CUDA=1` exit 101). | GPU runtime tests unverified locally. |
| 1 | Memory model and layout | Done (merged PR #4, `c76e6c2`) | Sealed `NumericElement`, `DeviceCopy` (`bytemuck::Pod + Zeroable`), `DType`, `TypeLayout`/`FieldLayout`, `assert_device_layout!`, C ABI & C++ bridge validation, `compile_fail` doctests (3/3 passed), `cargo fmt`/`clippy`/`test`, CTest `curust_bridge_tests` (`1/1`), and `docs/memory-model.md`. | GPU runtime tests unverified locally. |
| 2 | Ownership and FFI | Done (merged PR #5 & #6, `v0.2.0` prerelease) | `CURUST_ABI_VERSION=2`, `CurustDeviceInfo::max_grid_dim_x`, exception-safe `unique_ptr` rollback, zero-init `PinnedBuffer<T>`, `DeviceBuffer<T>`, `CudaStream`, `CudaEvent`, ABI v2 layout tests, CI green, released as `v0.2.0` (`--prerelease`). | GPU runtime unverified locally. |
| 3 | Data types and tensors | Done (merged PR #7 & #8, `v0.3.0` prerelease) | `f32`/`f64`/`i32`/`i64` CPU & templated CUDA kernels (unsigned wrapping ints, `fma`/`fmaf`), N-D `TensorLayout`/`HostTensor`/`TensorView`/`TensorViewMut`, overlap/bounds validation, `Executor` APIs, CI green, released as `v0.3.0` (`--prerelease`). | GPU runtime unverified locally. |
| 4 | Pinned host memory | Done (merged PR #9 & #10, `v0.4.0` prerelease) | `PinnedBuffer<T>` ergonomics, async H2D/D2H C ABI, ownership-transfer `PendingTransfer<T>` + `TransferError<T>`, 6/6 `compile_fail` doctests, mock drop-order test, CI green, released as `v0.4.0` (`--prerelease`). | GPU runtime unverified locally. |
| 5 | Stream pool and concurrency | Done (merged PR #11, `c0930ce`; released `v0.5.0`) | `ResourcePool` & `BucketedBufferPool`, `StreamPool`/`StreamLease`, `DeviceBufferPool`/`PooledDeviceBuffer`, `EventGuardedBuffer`, stream-scoped C ABI ops, lock-free `CudaBackend`, 6/6 multi-threaded pool tests, CI green, released as `v0.5.0` (`--prerelease`). | GPU runtime & stream overlap unverified locally. |
| 6 | Validation and benchmarks | In progress (PR open) | Exhaustive dtype/special-value/strided tests, 320-case deterministic property test, 8-thread & 12-thread stress tests, 500-iter C++ error-injection loop, `#[inline]` on `NumericElement`, `typed_strided_tensors` example, Phase 6 CPU benchmarks in `docs/benchmarks/phase6.md`, CI expanded with `cmake-asan-ubsan`, `miri-check`, and `cuda-compile-only`. | Verify new CI jobs pass, merge, release `v0.6.0` (`--prerelease`). GPU runtime & `compute-sanitizer` unverified locally. |
| 7 | Python (PyO3 + maturin) | Gated | — | **GATE**: requires real NVIDIA GPU test pass before starting |

## Baseline Results Reference

See [docs/benchmarks/baseline.md](benchmarks/baseline.md) for raw Criterion CPU output and toolchain versions recorded at `83f1067` (`v0.1.0`).
