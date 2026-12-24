# Changelog

All notable changes to CuRust are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.1] - 2026-12-24

First published release on **PyPI** (`curust`) and **crates.io** (`curust-core`, `curust-cpu-backend`, `curust-cuda-backend`, `curust-sdk`). Packaging and release-automation release only — no new features, dtypes, kernels, or API changes.

### Added
- `.github/workflows/release.yml` (PR #33, PR #34): OIDC Trusted Publishing workflow for **TestPyPI**, **PyPI**, and **crates.io** (`dry-run`, `testpypi`, `pypi`, `crates-io`), using protected GitHub environments (`testpypi`, `pypi`, `crates-io`) that require manual approval.
- Prebuilt CPU-only Python wheels for **Linux x86_64 (`manylinux_2_28`)** and **Windows x86_64** across **CPython `3.9`–`3.15`**, plus source distribution (`sdist`) for CUDA source builds (`CURUST_ENABLE_CUDA=ON CURUST_REQUIRE_CUDA=1 pip install curust --no-binary curust`).
- crates.io Trusted Publishing jobs (`package-crates` and `publish-crates-io` via `rust-lang/crates-io-auth-action@v1`) publishing in dependency order (`curust-core` -> `curust-cpu-backend`, `curust-cuda-backend` -> `curust-sdk`).
- Expanded CI packaging checks (`.github/workflows/ci.yml`): `cargo package --workspace --exclude curust-python --locked`, unpacked `.crate` CPU-only & CUDA 12.4 compile-only builds, `CURUST_REQUIRE_CUDA=1` loud-failure check, clean `sdist` & wheel venv installs, and CUDA 12.4 `sdist` compile-only build.
- Live PyPI & crates.io badges and install instructions in `README.md` and `site/index.html`.

### Changed
- **Self-contained crates (PR #32)**: moved `native/` into `crates/cuda-backend/native/` (standalone `crates/cuda-backend/native/CMakeLists.txt`; root `CMakeLists.txt` is a thin wrapper) and moved Rust tests, benches, and examples into `crates/sdk/{tests,benches,examples}/`.
- Updated `crates/cuda-backend/build.rs` to build solely from `CARGO_MANIFEST_DIR/native`, pass `-DCURUST_REQUIRE_CUDA=ON`, and panic loudly if native libs or CUDA prerequisites are missing.
- Added `version = "0.8.1"` beside `path` on internal workspace deps, added crates.io metadata (`homepage`, `readme`, `keywords`, `categories`) to the 4 publishable crates, set `publish = false` on `crates/python/Cargo.toml`, and switched `pyproject.toml` to `sdist-generator = "cargo"` with explicit includes for `CMakeLists.txt` and `crates/python/tests/test_*.py`.
- Converted relative links in `README.md` to absolute GitHub URLs so they render properly on PyPI and crates.io.
- Replaced hardcoded `'0.8.1'` Python version assertions in `.github/workflows/release.yml` with dynamic lookup from `Cargo.toml`.

### Fixed
- Documentation accuracy (PR #29, PR #30): replaced `"lock-free"` pool claims with `"thread-safe; the lock covers pool bookkeeping only"` and removed `"zero-dependency"` for `curust-cpu-backend`.

### Verification Status
- **GPU PASS — Kaggle 2× Tesla T4 (`b53595a713e1590e90554df4f592ee1c25cf421e`, `2026-12-24`)**:
  - 2× NVIDIA Tesla T4 (driver `580.178.04`), CUDA `13.0`, Python `3.13.16`.
  - `scripts/verify_gpu.sh`: `RESULT: PASS`; `memcheck` OK on `curust_cuda_backend`, `curust_sdk`, `cpu_gpu_parity`, and `hybrid_execution`. `cross_device_buffer_mismatch_is_rejected` ran with 2 GPUs and **passed for the first time**.
  - `sdist` CUDA install (via `virtualenv`, since `python -m venv` failed at `ensurepip` on Kaggle): `curust 0.8.1`, CUDA available, `2` devices, `37` pytest passed, `python_hybrid_ops.py` on the `cuda` backend: `PASS`.
- **PyPI (`https://pypi.org/project/curust/0.8.1/`, run `51591732051`)**:
  - 15/15 files live (`curust-0.8.1.tar.gz` + 7 `manylinux_2_28_x86_64` wheels + 7 `win_amd64` wheels, `cp39`–`cp315`).
  - `sdist` SHA-256 verified (`99ebd2fbdc51f2aa63d6a4a878d2191feadd1aaeebd1aaf299dcd4be22bbab24`), `52` files, root `CMakeLists.txt` + 9 `crates/cuda-backend/native/` files, zero `.pyc`.
  - Clean venv TestPyPI (`51589791117`) and PyPI (`pip install curust`) installs passed (`curust 0.8.1`, `37 passed` in `pytest`, `examples/python_hybrid_ops.py` on CPU).
- **crates.io (`curust-core`, `curust-cpu-backend`, `curust-cuda-backend`, `curust-sdk` `0.8.1`)**:
  - Published by maintainer (`hasheramin5-cyber`); token revoked and `cargo logout` completed.
  - Verified in a fresh external Cargo project depending only on `curust-sdk = "0.8.1"` (no `[patch.crates-io]` or `path` deps): `Cargo.lock` resolved all 4 crates from `registry+https://github.com/rust-lang/crates.io-index`; `axpy`, `vector_add`, `f64` `axpy_typed`, `i32` wrapping `vector_add_typed`, and transposed `tensor_add` passed (`CRATES_IO_VERIFY_OK`).
  - Verified `CURUST_REQUIRE_CUDA=1` on crates.io-downloaded `curust-cuda-backend-0.8.1` panics loudly (exit `101`, missing `nvcc/CUDA_PATH`) instead of falling back to CPU stub.
  - Known packaging warning: `serde`, `serde_core`, and `serde_derive` `1.0.229` in `Cargo.lock` are yanked (transitive dev-dependencies via `criterion`; not runtime dependencies of the published crates).
- **Remaining unverified items**:
  - `compute-sanitizer` `racecheck`, `initcheck`, and `synccheck`
  - GPU Criterion benchmarks (`cuda_initialization`, `cuda_separated_phases`, `cuda_async_pinned`)
  - Multi-GPU execution in general (only `cross_device_buffer_mismatch_is_rejected` has been verified on 2 GPUs)
  - Multi-stream hardware overlap profiling (`nsys`)
  - macOS CPU-only builds
  - CUDA Toolkit `< 12.4`
  - crates.io OIDC Trusted Publishing job (`release.yml`) will be exercised on the next release after Trusted Publisher entries are added on crates.io.

## [0.8.0] - 2026-12-24 (Final)

Final wrap-up release under feature freeze (no new features, dtypes, kernels, or refactors). All native, `cuda-backend`, and Python binding source code matches the verified Tesla T4 GPU PASS commit `e297692`.

### Fixed
- `crates/python/tests/test_curust.py` (`test_pinned_and_async_transfer_safety`, PR #20): asserted `memoryview(pin)` raises `InvalidInputError` while in flight and `np.asarray(pin)` exposes no backing memory (raises or returns a 0-d `object` array wrapping `pin`, since NumPy swallows buffer-export exceptions). Documented this behavior in `docs/ffi.md` and `README.md`.
- `pyproject.toml`: set `sdist-generator = "git"` under `[tool.maturin]` so Python source distributions (`sdist`) include `CMakeLists.txt` and all `native/bridge/` and `native/cuda/` sources instead of omitting them under the default `cargo` generator.

### Added
- `scripts/verify_gpu.sh` and `.gitattributes` (`*.sh text eol=lf`, PR #20): one-command GPU verification script for fresh NVIDIA GPU hosts (`CURUST_REQUIRE_CUDA=1 cargo test --workspace`, Rust examples, CUDA Python wheel build/install, full `pytest` suite, Python example, and `compute-sanitizer --tool memcheck --leak-check full`).
- PR safety & governance (PR #21, PR #22): added `pip` ecosystem to `.github/dependabot.yml` (no auto-merge), enabled Dependabot vulnerability alerts and automated security fixes, added `deny.toml` and `cargo-deny` CI job (`advisories licenses sources`), added `.github/workflows/dependency-review.yml` (`actions/dependency-review-action@v5`, `fail-on-severity: moderate`), added `.coderabbit.yaml` (advisory review verdict/impact/coding-agent prompt format), updated `CONTRIBUTING.md` (`@coderabbitai review` manual trigger and `scripts/verify_gpu.sh` requirement), and protected `main` (PR required, all 8 CI checks required, branch up to date, 0 approving reviews required, force-push and deletion blocked).
- Static GitHub Pages documentation site (`site/index.html`) and deployment workflow (`.github/workflows/pages.yml`), live at `https://hasheramin5-cyber.github.io/CuRust/`.

### Changed
- Cleaned up `README.md` (PR #25): removed repetition, added true-fact shields.io badges, added **GPU Verification** section with exact `e297692` facts and unverified items, and synced `docs/performance.md`.
- Updated GitHub repository description, Pages homepage URL, and topics (`rust`, `cuda`, `gpu-computing`, `python`, `pyo3`, `hpc`, `tensor`, `ffi`).

### Verification Status
- **GPU PASS (`scripts/verify_gpu.sh`, commit `e297692`, `2026-12-23T19:56:11Z`)**:
  - NVIDIA Tesla T4 (`15360 MiB`, driver `580.82.07`, SM `75`), CUDA `13.0`, `rustc 1.100.1`, `Python 3.13.18`.
  - `CURUST_REQUIRE_CUDA=1 cargo test --workspace`: passed (1 test skipped: `cross_device_buffer_mismatch_is_rejected`, requires 2 GPUs; 9 `compile_fail` doctests passed).
  - Rust examples (`hybrid_vector_ops`, `typed_strided_tensors`): ran on `Cuda (Tesla T4)`.
  - CUDA Python wheel built and installed; `pytest crates/python/tests -v`: `37 passed`; `examples/python_hybrid_ops.py`: ran on `cuda (Tesla T4)`.
  - `compute-sanitizer --tool memcheck --leak-check full --report-api-errors no`: `0` errors, `0` leaks on `curust_cuda_backend`, `curust_sdk`, `cpu_gpu_parity`, and `hybrid_execution`.
- **Packaging**: `curust-0.8.0.tar.gz` (`sdist`) and wheel built with `CURUST_ENABLE_CUDA=OFF`; verified `CMakeLists.txt` and `native/` C++/CUDA sources are included in the sdist; clean-directory install from `sdist` passed `pytest` (`37 passed`). Not published to PyPI or crates.io.
- **CI**: all 8/8 required GitHub Actions checks passed (`Rust CPU Build & Tests`, `Native CMake CPU-Stub Build`, `Native CMake ASan/UBSan Tests`, `Miri Undefined Behavior Check (CPU Crates)`, `CUDA Compile-Only (No GPU Runtime)`, `Python Wheel Build & Tests (CPU-Only)`, `Cargo Deny (Advisories, Licenses, Sources)`, `Dependency Review`).
- **Remaining unverified items**:
  - `compute-sanitizer` `racecheck`, `initcheck`, and `synccheck`
  - GPU Criterion benchmarks (`cuda_initialization`, `cuda_separated_phases`, `cuda_async_pinned`)
  - Multi-GPU tests (`cross_device_buffer_mismatch_is_rejected`, requires >= 2 GPUs)
  - Multi-stream hardware overlap profiling (`nsys`)
  - macOS CPU-only builds
  - CUDA Toolkit `< 12.4`

## [0.7.1] - 2026-12-24 (Prerelease — CUDA Python wheel GPU runtime unverified)

### Security
- Upgraded `pyo3` from `0.24.2` to `0.29.3` (PR #18, superseding Dependabot PR #17), resolving the two RustSec security vulnerabilities fixed in PyO3 `0.29.0` (missing `Sync` bound on `PyCFunction::new_closure` closures, and possible out-of-bounds read in `BoundTupleIterator::nth_back` / `BoundListIterator::nth_back`) and related soundness fixes. Security alerts were not dismissed.

### Changed
- Migrated `crates/python` per the official PyO3 0.25–0.29 migration guide:
  - `Python::with_gil` -> `Python::attach` in `crates/python/src/buffer.rs`.
  - `py.allow_threads` -> `py.detach` in `crates/python/src/lib.rs` and `crates/python/src/pinned.rs`.
  - Updated `extract_scalar` to PyO3 `0.29`'s two-lifetime `FromPyObject<'a, 'py>` trait with `T::Error: Into<PyErr>`.
  - Opted into `#[pyclass(name = "DType", frozen, eq, from_py_object)]` in `crates/python/src/tensor.rs`.
  - Removed the PyO3 `0.24` Python `3.12` workaround pin from `rust-cpu` CI job (now exercises runner default Python `3.14`); kept Python `3.12` in `python-wheel-cpu` and `requires-python = ">=3.9"` in `pyproject.toml`.
  - Removed unused transitive crates (`indoc`, `memoffset`, `unindent`) from `Cargo.lock`.
- Strengthened `unsafe` PEP 3118 buffer acquisition in `crates/python/src/buffer.rs`: validated `raw.len >= numel * itemsize`, verified `storage_bytes` and `offset_bytes` fit in `isize::MAX`, and preserved pointer provenance using `byte_sub` instead of integer-to-pointer casting.
- Preserved `SendPtr<T>` strictly `Send` (not `Sync`) and all `std::sync::Mutex` wrappers around `!Sync` CUDA handles.

### Verification Status
- All 6/6 GitHub Actions CI jobs passed on PR #18 (`Rust CPU Build & Tests` on default Python `3.14`, `Native CMake CPU-Stub Build`, `Native CMake ASan/UBSan Tests`, `Miri Undefined Behavior Check (CPU Crates)`, `Python Wheel Build & Tests (CPU-Only)` on Python `3.12`, and `CUDA Compile-Only (No GPU Runtime)`).
- Verified locally on Windows 11 / MSVC 2022 / Python 3.12.10 (`CURUST_ENABLE_CUDA=OFF`): `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, CMake CPU-stub + CTest, `pip install --force-reinstall .`, `pytest` (`37 passed`), and `examples/python_hybrid_ops.py`.
- **CUDA Python wheel GPU runtime unverified** (no local GPU). Prior Tesla T4 (CUDA 13.0) verification applies to commit `dd6a8c9` (`v0.6.0`).

## [0.7.0] - 2026-12-23 (Prerelease — CUDA Python wheel GPU runtime unverified)

### Added
- New crate `crates/python` (`curust-python`) and root `pyproject.toml` (PyO3 `0.24` + `maturin`), building cleanly via `pip install .` with no CUDA toolkit required (`CURUST_ENABLE_CUDA=OFF`) and supporting opt-in CUDA builds (`CURUST_ENABLE_CUDA=ON`).
- PEP 3118 buffer-protocol interoperability (`AcquiredBuffer`, `Tensor`, `PinnedBuffer`): native-endian format checks (`f32`, `f64`, `i32`, `i64`), alignment/stride/rank checks, mutable internal-overlap rejection, and disjoint byte-span validation before constructing Rust slices or views.
- Zero-copy mutable NumPy/`memoryview` views over `Tensor` and `PinnedBuffer` (when not in flight); explicit copies via `Tensor.from_buffer`/`Tensor.from_numpy` and `PinnedBuffer.from_buffer`.
- Ownership-transfer async CUDA transfers in Python (`CudaStream.copy_h2d_async`, `copy_d2h_async`, `PendingTransfer.wait`): rejects active views, moves Rust handles out while in flight, restores them on `wait()` or submission error, and synchronizes before freeing if dropped unwaited.
- GIL release (`py.allow_threads`) during `Executor.axpy`, `Executor.vector_add`, `PendingTransfer.wait`, and `CudaStream.synchronize`.
- Python exception hierarchy under `curust.CuRustError` (`InvalidInputError`, `LengthMismatchError`, `BackendUnavailableError`, `CudaRuntimeError`, `OutOfMemoryError`, `FfiError`, `UnsupportedError`), type stubs (`__init__.pyi`), and PEP 561 `py.typed`.
- 37-test `pytest` suite (`crates/python/tests/test_curust.py`), runnable example (`examples/python_hybrid_ops.py`), and `python-wheel-cpu` GitHub Actions CI job.
- Recorded Phase 7 gate verification on NVIDIA Tesla T4 (CUDA 13.0, commit `dd6a8c9`) in `docs/UPGRADE_STATUS.md`, `docs/performance.md`, and `README.md`.

### Fixed
- Wrapped `PyPinnedBuffer`, `PyDeviceBuffer`, `PyPendingTransfer`, and `PyCudaStream` inner handles in `std::sync::Mutex` so they are genuinely `Send + Sync` when wrapping raw CUDA pointers (caught by `CUDA Compile-Only`).
- Pinned Python `3.12` in the `rust-cpu` CI job (runner default `3.14` exceeds PyO3 `0.24`'s maximum supported `3.13`).
- Updated `.gitignore` for Python cache artifacts and untracked `.pyc`.

### Verification Status
- **Rust GPU tests (Tesla T4, CUDA 13.0, commit `dd6a8c9`)**: `CURUST_REQUIRE_CUDA=1 cargo test --workspace` exited `0` (one test skipped: requires 2 GPUs). `compute-sanitizer --tool memcheck` with leak check (`--report-api-errors no`): `0` errors, `0` leaks on `cuda-backend`, `sdk`, `cpu_gpu_parity`, and `hybrid_execution` binaries (`core` and `cpu-backend` exited `255` with no error summary; CPU-only crates).
- **CI (PR #15)**: all 6/6 jobs passed (`Rust CPU Build & Tests`, `Native CMake CPU-Stub Build`, `Native CMake ASan/UBSan Tests`, `Miri Undefined Behavior Check (CPU Crates)`, `Python Wheel Build & Tests (CPU-Only)`, and `CUDA Compile-Only (No GPU Runtime)`).
- **Local (Windows 11, MSVC 2022, Python 3.12.10, `CURUST_ENABLE_CUDA=OFF`)**: `fmt`, `clippy -D warnings`, workspace tests, CMake + CTest, `pip install .`, `pytest` (`37 passed`), and `examples/python_hybrid_ops.py`.
- **Still unverified**: `racecheck`, `initcheck`, `synccheck`, GPU benchmarks, multi-GPU tests, multi-stream hardware overlap, and **CUDA Python wheel runtime execution**.

## [0.6.0] - 2026-12-23 (Prerelease — GPU runtime unverified)

### Added
- Exhaustive validation tests (`tests/correctness/cpu_gpu_parity.rs`) covering all four numeric dtypes (`f32`, `f64`, `i32`, `i64`) across `axpy_typed`, `vector_add_typed`, `tensor_axpy`, and `tensor_add`; sizes `0, 1, 7, 255, 256, 257, 4096, 65_537, 262_144`; wrapping `i32`/`i64` `MIN`/`MAX`; IEEE-754 `NaN`, `+Inf`, `-Inf`, `-0.0`, and subnormals; invalid shape/stride/offset/aliasing rejection; and a deterministic `xorshift64` property test over 320 randomized strided layouts up to rank 5.
- Concurrency and lifecycle stress tests: 8-thread × 40-iteration `Executor` stress test across all dtypes and transposed tensors (`tests/integration/hybrid_execution.rs`), GPU-gated 64-iteration alloc/teardown and pinned round-trip stress test, 12-thread `ResourcePool` stress test with periodic lease poisoning and leak accounting (`crates/cuda-backend/src/pool.rs`), and 500-iteration C++ error-injection stress loop (`native/bridge/tests/bridge_tests.cpp`).
- Expanded Criterion benchmark harness (`benches/compute_bench.rs`) with `cpu_typed_compute`, `cpu_strided_tensor`, and GPU-gated `cuda_async_pinned`; recorded verbatim Phase 6 CPU output and honest Phase 0 vs. Phase 6 comparison in `docs/benchmarks/phase6.md`.
- Expanded GitHub Actions CI (`.github/workflows/ci.yml`) with `cmake-asan-ubsan`, `miri-check` (CPU crates, strict leak checking enabled), and `cuda-compile-only` (`nvidia/cuda:12.4.1-devel-ubuntu22.04`, SM `75;80;86;89`, CTest, Clippy, `--no-run`, no GPU runtime).
- Runnable example `examples/typed_strided_tensors.rs` demonstrating `f64` AXPY, `i32` wrapping addition, and transposed `f32` strided tensor addition.

### Fixed
- `native_impl::CudaEvent::new` field initialization bug (`timing_enabled: enable_timing`) surfaced by the new `cuda-compile-only` CI job.
- `curust-sdk` `clippy::large_enum_variant` under `CURUST_ENABLE_CUDA=ON` by boxing `CudaBackend` inside `ActiveBackend`.
- Missing stream-scoped methods (`copy_from_host_typed`, `copy_to_host_typed`, `launch_axpy_typed`, `launch_vector_add_typed`, `launch_tensor_axpy`, `launch_tensor_add`) on `stub_impl::CudaStream` to maintain stub/native API parity.
- Guarded the intentional `std::mem::forget` leak test in `crates/cuda-backend/src/lib.rs` under `#[cfg(not(miri))]` so global Miri leak checking remains active across all unit tests.

### Changed
- Added `#[inline]` to `NumericElement` trait impl methods (`add_op`, `mul_add_op`, `to_raw_bits`, `from_raw_bits`) for all four numeric types in `crates/core/src/dtype.rs`.
- Updated `README.md` (with Supported Hardware / CUDA / OS Matrix), `CONTRIBUTING.md`, `docs/performance.md`, `AGENTS.md`, and `docs/UPGRADE_STATUS.md`.

### Verification Status
- All 5 GitHub Actions CI jobs passed on PR #13: `Rust CPU Build & Tests`, `Native CMake CPU-Stub Build`, `Native CMake ASan/UBSan Tests`, `Miri Undefined Behavior Check (CPU Crates)`, and `CUDA Compile-Only (No GPU Runtime)`.
- Verified locally on Windows 11 / MSVC 2022 (`CURUST_ENABLE_CUDA=OFF`): `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --nocapture`, both examples, CMake CPU-stub + CTest, and Criterion CPU benchmarks.
- **GPU runtime unverified**: no NVIDIA GPU is available locally or in CI; `compute-sanitizer`, real CUDA execution/parity, and multi-stream overlap remain unverified. Phase 7 (Python bindings) is gated on real GPU verification.

## [0.5.0] - 2026-12-23 (Prerelease — GPU runtime unverified)

### Added
- Standalone `curust_device_buffer_alloc`, `curust_stream_clear_error`, and stream-scoped copy/kernel C ABI entry points (`curust_stream_copy_{from,to}_host_bytes`, `curust_stream_launch_{axpy,vector_add}_typed` with explicit `len_elements` for pooled oversized buffers, and `curust_stream_launch_tensor_{axpy,add}`). Per-stream errors are cleared on every call; normal paths never invoke `cudaDeviceSynchronize()`.
- Thread-safe generic `ResourcePool` and `BucketedBufferPool` (`crates/cuda-backend/src/pool.rs`; the lock covers pool bookkeeping only), with poisoned stream replacement outside the pool mutex, deadlock-free waiter wakeup on replacement failure, and bounded bucketed buffer reuse.
- `StreamPool`, `StreamLease` (automatic poisoning on `CudaRuntime` errors, `handoff`/`receive`), `EventGuardedBuffer<T>`, `DeviceBufferPool`, and `PooledDeviceBuffer<T>`.
- Multi-threaded pool concurrency tests, stream-scoped CTest checks, and GPU-gated concurrent/handoff integration test.

### Changed
- `CudaBackend` now executes `axpy`, `vector_add`, `axpy_typed`, `vector_add_typed`, `tensor_axpy`, and `tensor_add` via `stream_pool` and `buffer_pool` instead of a global `Mutex<CudaContext>`. `with_context` remains available for legacy single-context phase benchmarks.
- Updated `docs/architecture.md`, `docs/ffi.md`, and `docs/performance.md` (explicitly noting that multiple streams do not guarantee hardware overlap until measured with a profiler).

### Verification Status
- Verified in CPU-only mode (`CURUST_ENABLE_CUDA=OFF`): `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --nocapture` (including 6/6 multi-threaded `pool::tests` and 9/9 `compile_fail` doctests), CMake CPU-stub build, and CTest `curust_bridge_tests`.
- **GPU runtime unverified**: no NVIDIA GPU or CUDA Toolkit is present locally or in CI; hardware stream overlap has not been measured.

## [0.4.0] - 2026-12-23 (Prerelease — GPU runtime unverified)

### Added
- Async pinned host-to-device and device-to-host C ABI entry points (`curust_stream_copy_h2d_async`, `curust_stream_copy_d2h_async`, `curust_context_copy_h2d_async`, `curust_context_copy_d2h_async`) with pre-CUDA validation and event completion recording without host blocking.
- Ownership-transfer async API: `TransferDirection`, `TransferError<T>` (returns both buffers on failure), and `PendingTransfer<T>` (`!Copy`, `!Clone`, `Send`) which owns both `PinnedBuffer<T>` and `DeviceBuffer<T>` while in flight, synchronizes before returning from `wait()` or releasing on `Drop`, and only leaks under `std::mem::forget`.
- `PinnedBuffer<T>` ergonomics: `from_slice`, `from_slice_on_device`, `copy_from_slice`, `to_vec`, `elem_size`, `byte_len`, `Deref`, and `DerefMut`.
- Six `compile_fail` doctests proving in-flight ownership invariants (`E0382`/`E0599`), deterministic mock sync/drop-order unit test, GPU-gated round-trip test, and CTest checks for async pinned transfers.

### Verification Status
- Verified in CPU-only mode (`CURUST_ENABLE_CUDA=OFF`): `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --nocapture` (including 9/9 `compile_fail` doctests), CMake CPU-stub build, and CTest `curust_bridge_tests`.
- **GPU runtime unverified**: no NVIDIA GPU or CUDA Toolkit is present locally or in CI.

## [0.3.0] - 2026-12-23 (Prerelease — GPU runtime unverified)

### Added
- Multi-dtype arithmetic on sealed `NumericElement` (`f32`, `f64`, `i32`, `i64`): `add_op`, `mul_add_op`, `to_raw_bits`, and `from_raw_bits` (wrapping signed integer semantics, `mul_add` for floats).
- N-dimensional tensor and view types in `curust-core` (`MAX_TENSOR_RANK = 8`, `MemoryOrder`, `TensorLayout`, `HostTensor<T>`, `TensorView<T>`, `TensorViewMut<T>`) with row-major, column-major, and custom element strides, rank-0 scalars, zero-sized tensors, transpose, slice with positive/negative step, strict equal-shape validation (no broadcasting), checked `i128` bounds math, and internal overlap rejection for mutable views.
- `axpy_typed`, `vector_add_typed`, `tensor_axpy`, and `tensor_add` across `CpuBackend`, `CudaContext`, `CudaBackend`, and `Executor`.
- `CurustScalar` (16 bytes, align 8) and `CurustStridedTensorDesc` (144 bytes, align 8) in C ABI, portable checked `uint64_t` validation in `curust_bridge.cpp` (no `__int128`), and explicitly instantiated templated contiguous & strided CUDA kernels for `float`, `double`, `int32_t`, `int64_t` using unsigned arithmetic for signed integers.
- Expanded Rust parity/edge-case tests (wrapping overflow, `NaN`/`Inf`, transposed strided tensors) and CTest validation for typed and strided tensor launches.

### Verification Status
- Verified in CPU-only mode (`CURUST_ENABLE_CUDA=OFF`): `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --nocapture` (including 3/3 `compile_fail` doctests), CMake CPU-stub build, and CTest `curust_bridge_tests`.
- **GPU runtime unverified**: no NVIDIA GPU or CUDA Toolkit is present locally or in CI.

## [0.2.0] - 2026-12-23 (Prerelease — GPU runtime unverified)

### Added
- Phase 0 baseline documentation: `AGENTS.md`, `docs/UPGRADE_STATUS.md`, and raw CPU baseline Criterion output in `docs/benchmarks/baseline.md`.
- Checked byte-size helper (`checked_byte_size`), device ownership validation (`validate_device_match`), device launch limits (`DeviceLaunchLimits`, `MAX_GRID_SIZE_X`, `validate_launch_config_for_device`), and explicit GPU test gating (`check_cuda_test_requirement`, `is_env_flag_truthy`).
- Dependency-free C++ bridge unit test suite (`native/bridge/tests/bridge_tests.cpp`) executed via CTest locally and in CI.
- Phase 1 memory model (`docs/memory-model.md`): `DType` (`F32 = 1`, `F64 = 2`, `I32 = 3`, `I64 = 4`, `Custom = 100`, `0` reserved invalid), sealed `NumericElement` (`f32`, `f64`, `i32`, `i64`), `DeviceCopy` (`bytemuck::Pod + Zeroable + Send + Sync + 'static`), `as_device_bytes` / `as_device_bytes_mut`, `FieldLayout`, `TypeLayout`, `validate_kernel_dtype`, `validate_type_layout`, `validate_layout_match`, `validate_type_layout_ffi`, and compile-time `assert_device_layout!`.
- Phase 2 ownership and RAII wrappers (`!Copy`, `!Clone`, `Send`) in native and CPU-stub modes: `DeviceBuffer<T>`, `PinnedBuffer<T>` (zero-initialized on allocation), `CudaStream`, and `CudaEvent`, plus typed allocation/copy and stream/event helpers on `CudaContext`.
- Exception-safe `std::unique_ptr` rollback on all native C++ `create`/`alloc` paths so partial construction does not leak handles.
- Cross-language `static_assert` and Rust `offset_of!` layout verification for `CurustStatus`, `CurustDType`, `CurustDeviceInfo`, `CurustLaunchConfig`, `CurustFieldLayout`, `CurustTypeLayout`, and `CurustSampleParticle`.

### Changed
- **C ABI version bumped from `1` to `2` (`CURUST_ABI_VERSION`)**: added `max_grid_dim_x` to `CurustDeviceInfo` (288 bytes, align 8) and added opaque handle APIs for generic typed device buffers, pinned host buffers, non-blocking streams, and events. Existing public Rust APIs (`Executor`, `ComputeBackend`, `axpy`, `vector_add`, `f32` `CudaDeviceBuffer`) remain compatible.
- `curust_buffer_copy_from_host` now synchronizes the context stream before returning so borrowed Rust host slices cannot be accessed after return.
- Rust `extern "C"` declarations receive raw `i32` (`CurustRawStatus`) and convert via `CurustStatus::try_from` to prevent UB on unknown status codes.
- GPU tests print explicit `SKIPPED [...]` messages when no CUDA device is available and fail when `CURUST_REQUIRE_CUDA=1`.
- Added `bytemuck = { version = "1", features = ["derive"] }` to workspace dependencies (`Cargo.lock` committed).

### Fixed
- Checked integer multiplication for buffer byte sizes on both Rust and C++ sides.
- Device ID ownership checks on copies, launches, stream waits, event records, and event timing.
- `grid_size` and `block_size` validation against device limits and overflow-safe auto grid-size calculation in `native/cuda/kernels/vector_ops.cu`.
- Legacy `f32` copy and kernel entry points reject non-`f32` typed buffers.

### Verification Status
- Verified in CPU-only mode (`CURUST_ENABLE_CUDA=OFF`): `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace -- --nocapture` (including 3/3 `compile_fail` doctests), `CURUST_REQUIRE_CUDA=1` failure gate (exit 101), CMake CPU-stub build, and CTest `curust_bridge_tests`.
- **GPU runtime unverified**: no NVIDIA GPU or CUDA Toolkit is present locally or in CI.

## [0.1.0] - 2026-12-07

### Added
- Initial modular workspace (`curust-core`, `curust-cpu-backend`, `curust-cuda-backend`, `curust-sdk`).
- Pure-Rust CPU backend and C++/CUDA bridge for `f32` `axpy` and `vector_add`.
- Separated-phase Criterion benchmark harness, integration/parity tests, and CPU-only GitHub Actions CI.
