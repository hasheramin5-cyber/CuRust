# AGENTS.md — CuRust Engineering Guide

This file documents the architecture, build/test commands, safety invariants, and workflow rules for contributors and coding agents working on CuRust. Keep it updated in every upgrade phase.

## Architecture Map

| Layer | Path | Responsibility |
|---|---|---|
| Core contracts | `crates/core` (`curust-core`) | `ComputeBackend` trait, `BackendKind`, `BackendPreference`, `LaunchConfig`, `DeviceLaunchLimits`, `CuRustError`, `DType`, sealed `NumericElement` (with wrapping int & `mul_add` ops), `DeviceCopy` (`bytemuck::Pod + Zeroable`), `TypeLayout`/`FieldLayout`, `assert_device_layout!`, N-D `TensorLayout`/`HostTensor`/`TensorView`/`TensorViewMut`, validation helpers |
| CPU backend | `crates/cpu-backend` (`curust-cpu-backend`) | Pure-Rust deterministic CPU implementation (`f32` trait + typed `f32`/`f64`/`i32`/`i64` slices & strided tensors) |
| CUDA backend & FFI | `crates/cuda-backend` (`curust-cuda-backend`) | `build.rs` CMake orchestrator, `#[repr(C)]`/`#[repr(i32)]` FFI bindings (`ffi.rs`, ABI v2), thread-safe `StreamPool` & `DeviceBufferPool` (`pool.rs`, lock covers pool bookkeeping only), RAII wrappers (`CudaContext`, `CudaDeviceBuffer`, `DeviceBuffer<T>`, `PinnedBuffer<T>`, `PendingTransfer<T>`, `TransferError<T>`, `EventGuardedBuffer<T>`, `CudaStream`, `CudaEvent`, `CudaBackend`), async pinned H2D/D2H, typed & strided tensor launchers, `validate_type_layout_ffi`, stub mode when CUDA is disabled/missing |
| Public SDK | `crates/sdk` (`curust-sdk`) | `Executor` (`axpy`, `vector_add`, `axpy_typed`, `vector_add_typed`, `tensor_axpy`, `tensor_add`), `ExecutorConfig`, re-exports, workspace tests/benches/examples wiring |
| Python bindings | `crates/python` (`curust-python`), `pyproject.toml` | PyO3 (`0.29`) + maturin bindings (`curust._curust`), PEP 3118 buffer protocol (`AcquiredBuffer`, `Tensor`, `PinnedBuffer`), ownership-transfer `PendingTransfer`, `py.detach` GIL release, exception hierarchy, type stubs (`__init__.pyi`, `py.typed`), `crates/python/tests/test_curust.py` |
| C ABI header | `crates/cuda-backend/native/bridge/include/curust_ffi.h` | Stable C ABI v2 (`CURUST_ABI_VERSION=2`, `CurustScalar`, `CurustStridedTensorDesc`, `CurustStatus`, `CurustDType`, `CurustFieldLayout`, `CurustTypeLayout`, `CurustSampleParticle`, `CurustDeviceInfo` w/ `max_grid_dim_x`, `CurustLaunchConfig`, opaque handles) |
| C++ bridge | `crates/cuda-backend/native/bridge/src/curust_bridge.cpp` | CUDA lifecycle with exception-safe `unique_ptr` rollback, zero-init pinned memory, exception containment, dtype/layout/strided validation (`static_assert`s, portable checked `uint64_t` math — no `__int128`), parameter/device/overflow checks |
| C++ bridge tests | `crates/cuda-backend/native/bridge/tests/bridge_tests.cpp` | Dependency-free CTest suite verifying ABI v2, overflow, device mismatch, raw status messages, null checks, launch limits, dtype/layout validation, typed/pinned/stream/event handles, and strided tensor checks |
| CUDA kernels | `crates/cuda-backend/native/cuda/include/curust_kernels.cuh`, `crates/cuda-backend/native/cuda/kernels/vector_ops.cu` | Explicitly instantiated templated contiguous & strided `axpy`/`vector_add` kernels for `float`, `double`, `int32_t`, `int64_t` (unsigned wrapping int math, `fma`/`fmaf`) |
| Integration & parity tests | `crates/sdk/tests/hybrid_execution.rs`, `crates/sdk/tests/cpu_gpu_parity.rs` | Hybrid dispatch, lifecycle, dtype/layout checks, multi-threaded stress tests, deterministic strided-layout property tests, and CPU/GPU parity tests |
| Benchmarks | `crates/sdk/benches/compute_bench.rs` | Criterion benchmarks (`cpu_compute`, `cpu_typed_compute`, `cpu_strided_tensor`, and GPU-gated `cuda_initialization`, `cuda_separated_phases`, `cuda_async_pinned`) |
| Examples | `crates/sdk/examples/hybrid_vector_ops.rs`, `crates/sdk/examples/typed_strided_tensors.rs`, `examples/python_hybrid_ops.py` | End-to-end hybrid dispatch, typed/strided tensor, and Python/NumPy examples |
| CI & governance | `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.github/workflows/dependency-review.yml`, `.github/workflows/pages.yml`, `deny.toml`, `.coderabbit.yaml`, `.github/dependabot.yml` | `rust-cpu`, `cmake-stub-check`, `cmake-asan-ubsan`, `miri-check`, `cuda-compile-only`, `python-wheel-cpu`, `cargo-deny`, `dependency-review` (`v5`), PyPI & crates.io OIDC Trusted Publishing, GitHub Pages deploy, Dependabot (`cargo`, `github-actions`, `pip`), advisory CodeRabbit config |
| Scripts & site | `scripts/verify_gpu.sh`, `site/index.html` | One-command GPU verification script (Tesla T4 CUDA 13.0) and static GitHub Pages documentation site |
| Docs & status | `docs/architecture.md`, `docs/ffi.md`, `docs/memory-model.md`, `docs/performance.md`, `docs/UPGRADE_STATUS.md`, `docs/benchmarks/baseline.md`, `docs/benchmarks/phase6.md` | Design docs, memory model, upgrade tracking, raw baseline and Phase 6 benchmarks |

## Build and Test Commands

### Linux / macOS (CPU-only)

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
CURUST_ENABLE_CUDA=OFF cargo test --workspace -- --nocapture
cmake -S . -B build -DCURUST_ENABLE_CUDA=OFF -DCURUST_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Windows (PowerShell + MSVC 2022)

Always initialize MSVC environment (`vcvars64.bat`) for Cargo/CMake commands. Note: `CURUST_ENABLE_CUDA=OFF` builds the CPU-only stub without requiring `nvcc`. On Windows with CMake >= 3.20 and NMake, pass `-DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded` to avoid `mspdbsrv.exe` (`C1902`) issues in restricted environments.

```cmd
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && set CURUST_ENABLE_CUDA=OFF && cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace -- --nocapture'
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded -DCURUST_ENABLE_CUDA=OFF -DCURUST_BUILD_TESTS=ON && cmake --build build --parallel && ctest --test-dir build --output-on-failure'
```

### CUDA-enabled (requires NVIDIA GPU + CUDA Toolkit)

```bash
CURUST_REQUIRE_CUDA=1 cargo test --workspace -- --nocapture
CURUST_REQUIRE_CUDA=1 cargo bench -p curust-sdk --bench compute_bench
```

For CUDA memory/race checking on real GPU hardware, run `compute-sanitizer --tool memcheck`, `racecheck`, `initcheck`, and `synccheck` against the compiled test binaries.

## Engineering Rules

1. Read the whole repository before modifying; extend working code, do not rewrite it.
2. Keep existing public signatures working (`Executor`, `ComputeBackend`, `axpy`, `vector_add`, `f32` buffers). Add new APIs beside them. Any unavoidable break goes in the changelog with a reason.
3. CPU-only builds (`CURUST_ENABLE_CUDA=OFF`) must always build and pass. CUDA stays optional and feature-gated.
4. Add dependencies only when justified (expected: `bytemuck`, `pyo3`, `maturin`). Commit `Cargo.lock`.
5. Every `unsafe` block gets a `SAFETY` comment stating a true invariant. No C++ exception or Rust panic crosses FFI.
6. Never claim what you did not run. Never invent benchmark numbers. A skipped test is not a passed test.
7. Never delete or weaken a test to make it pass. Never force-push, rewrite history, move an existing tag, or commit secrets.
8. One agent writes to a given file at a time.
9. Maintain `docs/UPGRADE_STATUS.md` (phase, done, verified how, pending). Read it first when resuming.

## FFI and Ownership Invariants

- **Opaque handles**: `CurustContext` and `CurustDeviceBuffer` are allocated and freed only by the C++ bridge. Rust RAII wrappers release each handle exactly once via `Drop`.
- **Exception & panic containment**: Every `extern "C"` entry point in `curust_bridge.cpp` catches all C++ exceptions (`catch (...)`) and returns `CURUST_STATUS_INTERNAL_EXCEPTION`. Rust never unwinds across FFI.
- **Raw integer status codes**: FFI functions return `CurustRawStatus` (`i32`) across the ABI, verified with `static_assert(sizeof(CurustStatus) == sizeof(int32_t))` on C++ and converted via `CurustStatus::try_from` in Rust so unknown status values cannot cause UB.
- **Checked size arithmetic**: Byte-size multiplications (`len_elements * elem_size`) are checked on both Rust (`checked_byte_size`) and C++ (`curust_internal_checked_mul_size`) before allocation or transfer.
- **Safe borrowed host transfers**: `CudaContext::copy_from_host` synchronizes the stream before returning so borrowed host slices are never accessed after the call returns.
- **Device ownership checks**: Copies and kernel launches reject any buffer whose `device_id` does not match the context's `device_id` (checked in both Rust and C++).
- **Launch geometry validation**: Both `block_size` and `grid_size` are validated against device limits (`maxThreadsPerBlock`, `maxGridSize[0]`) in Rust and C++. Auto grid-size calculation avoids integer overflow.
- **Explicit GPU test gating**: GPU tests print `SKIPPED [...]` when no CUDA device is available and FAIL when `CURUST_REQUIRE_CUDA=1` is set.

## Commit and Release Conventions

- Branch per phase: `phase-N-name`.
- Small Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Push, open a PR against `main`, wait for CI checks to pass, merge via `gh pr merge`. Never bypass checks.
- Release tags (`v0.2.0` through `v0.7.0`) after merging each milestone; if native CUDA tests did not run on real GPU hardware, mark the release `--prerelease` and state `"GPU runtime unverified"` in its notes.
