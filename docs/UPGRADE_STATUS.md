# CuRust Upgrade Status

Read this file first when resuming work.

## Environment Summary (Local PC)

- Host OS: `Microsoft Windows NT 10.0.26300.0`
- CPU: `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel` (12 logical processors)
- Rust: `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1 (3acc79c0c 2026-11-05)`
- MSVC: `19.44.35229 for x64`
- CMake: `4.4.4`
- Git: `2.54.0.windows.1`
- GitHub CLI: `2.108.0` (authenticated as `hasheramin5-cyber`)
- Python: `3.12.10`
- CUDA Toolkit (`nvcc`) / NVIDIA driver (`nvidia-smi`): **Not installed on this machine**
- **Current status**: **`v0.8.1` published to PyPI (`curust`) and crates.io (`curust-core`, `curust-cpu-backend`, `curust-cuda-backend`, `curust-sdk`); GitHub release `v0.8.1` (Latest)**

## GPU Hardware Verification (`scripts/verify_gpu.sh`)

### Latest Run — Kaggle 2× Tesla T4 (`0.8.1` Packaging, `b53595a`)

Verified on commit `b53595a713e1590e90554df4f592ee1c25cf421e` on `2026-12-24`:

- **Hardware / Driver / Toolkit**: 2× NVIDIA Tesla T4 (driver `580.178.04`), CUDA `13.0`, Python `3.13.16`.
- **`scripts/verify_gpu.sh`**: `RESULT: PASS`; `memcheck` OK on `curust_cuda_backend`, `curust_sdk`, `cpu_gpu_parity`, and `hybrid_execution`. `cross_device_buffer_mismatch_is_rejected` ran with 2 GPUs and **passed for the first time**.
- **`sdist` CUDA install** (run separately using `virtualenv`, because `python -m venv` failed at `ensurepip` on Kaggle): `curust 0.8.1`, CUDA available, `2` devices, `37` pytest passed, `python_hybrid_ops.py` on the `cuda` backend: `PASS`.

### Prior Run — Single Tesla T4 (`v0.8.0`, `e297692`)

Verified on commit `e297692` (`e2976920233eca72003e8f45566235722b3d388d`) on `2026-12-23T19:56:11Z`:

- **Result**: `PASS (exit=0)`
- **Hardware / Driver**: NVIDIA Tesla T4 (`15360 MiB`, driver `580.82.07`, SM `75`), CUDA `13.0`, `rustc 1.100.1 (20ddd0171 2026-11-25)`, `Python 3.13.18`.
- **Rust tests**: `CURUST_REQUIRE_CUDA=1 cargo test --workspace` exited `0` (1 test skipped: `cross_device_buffer_mismatch_is_rejected`, required 2 GPUs; 9 `compile_fail` doctests passed; `Stream pool 4-thread run elapsed=5.08322ms, buffer_pool_hits=57, misses=7, cached=7`).
- **Rust examples**: `hybrid_vector_ops` and `typed_strided_tensors` ran on `Cuda (Tesla T4)`.
- **Python CUDA wheel**: `curust-0.7.1-cp313-cp313-linux_x86_64.whl` built and installed; `pytest crates/python/tests -v` (`37 passed in 0.53s`) and `examples/python_hybrid_ops.py` ran on `cuda (Tesla T4)`.
- **`compute-sanitizer --tool memcheck --leak-check full --report-api-errors no`**: `0` errors, `0` leaks on `curust_cuda_backend`, `curust_sdk`, `cpu_gpu_parity`, and `hybrid_execution`.

### Remaining Unverified Items

- `compute-sanitizer --tool racecheck`
- `compute-sanitizer --tool initcheck`
- `compute-sanitizer --tool synccheck`
- GPU Criterion benchmarks (`cuda_initialization`, `cuda_separated_phases`, `cuda_async_pinned`)
- Multi-GPU execution in general (only the `cross_device_buffer_mismatch_is_rejected` rejection test has been verified on 2 GPUs)
- Multi-stream hardware overlap profiling (`nsys`)
- macOS CPU-only builds
- CUDA Toolkit `< 12.4`

## Phase Tracker

| Phase | Title | Status | Verified How | Pending |
|---|---|---|---|---|
| 0 | Audit, baseline, and safety fixes | Done (PR #3, `c25abf9`) | Baseline `fmt`/`clippy`/`test`, CMake CPU-stub build, Criterion CPU benchmark (`docs/benchmarks/baseline.md`), CTest `curust_bridge_tests`, `CURUST_REQUIRE_CUDA=1` exit 101. | None. |
| 1 | Memory model and layout | Done (PR #4, `c76e6c2`) | Sealed `NumericElement`, `DeviceCopy`, `DType`, `TypeLayout`, `assert_device_layout!`, 3/3 `compile_fail` doctests, CTest, `docs/memory-model.md`. | None. |
| 2 | Ownership and FFI | Done (PR #5 & #6, `v0.2.0`) | `CURUST_ABI_VERSION=2`, `CurustDeviceInfo::max_grid_dim_x`, exception-safe `unique_ptr` rollback, zero-init `PinnedBuffer<T>`, `DeviceBuffer<T>`, `CudaStream`, `CudaEvent`, ABI v2 layout tests. | None. |
| 3 | Data types and tensors | Done (PR #7 & #8, `v0.3.0`) | `f32`/`f64`/`i32`/`i64` CPU & templated CUDA kernels, N-D `TensorLayout`/`HostTensor`/`TensorView`/`TensorViewMut`, overlap/bounds validation. | None. |
| 4 | Pinned host memory | Done (PR #9 & #10, `v0.4.0`) | `PinnedBuffer<T>` ergonomics, async H2D/D2H C ABI, ownership-transfer `PendingTransfer<T>` + `TransferError<T>`, 6/6 `compile_fail` doctests, mock drop-order test. | None. |
| 5 | Stream pool and concurrency | Done (PR #11, `v0.5.0`) | `ResourcePool` & `BucketedBufferPool`, `StreamPool`/`StreamLease`, `DeviceBufferPool`/`PooledDeviceBuffer`, `EventGuardedBuffer`, stream-scoped C ABI ops, thread-safe pooled `CudaBackend` (the lock covers pool bookkeeping only). | Hardware overlap profiling (`nsys`) unverified. |
| 6 | Validation and benchmarks | Done (PR #13, `v0.6.0`, `dd6a8c9`) | Exhaustive dtype/special-value/strided tests, 320-case deterministic property test, stress tests, 500-iter C++ error-injection loop, Phase 6 CPU benchmarks (`docs/benchmarks/phase6.md`), Tesla T4 `memcheck` & workspace tests. | `racecheck`/`initcheck`/`synccheck`, GPU benchmarks, general multi-GPU execution unverified. |
| 7 | Python (PyO3 + maturin) | Done (PR #15/#16 `v0.7.0`, PR #18/#19 `v0.7.1`) | `crates/python` (`pyo3 0.29.3`), PEP 3118 buffer protocol, `Python::attach` & `py.detach`, `Mutex`-wrapped CUDA handles, ownership-transfer `PendingTransfer`, `__init__.pyi` + `py.typed`, 37/37 `pytest`, all CI green. | None. |
| Final 1 | GPU test fix & `verify_gpu.sh` | Done (PR #20, `e297692`) | Fixed `np.asarray(pin)` 0-d `object` fallback assertion in `test_pinned_and_async_transfer_safety`; added `scripts/verify_gpu.sh`; full Tesla T4 CUDA 13.0 PASS (`2026-12-23T19:56:11Z`). | None. |
| Final 2 | PR safety & governance | Done (PR #21 `3c8cf97`, PR #22 `14b6e75`) | Dependabot `pip` + security alerts/fixes, `deny.toml` + `cargo-deny`, `dependency-review` (`v5`), `.coderabbit.yaml`, `CONTRIBUTING.md`, `main` branch protection (8 required checks, PR required, 0 approvals, no force-push/delete). | Owner installs CodeRabbit GitHub App. |
| Final 3 | README cleanup & badges | Done (PR #25, `a6645fd`) | Cleaned `README.md`, added true-fact shields.io badges, added GPU Verification section, synced `docs/performance.md`, verified all badges/links/anchors. | None. |
| Final 4 | GitHub Pages static site | Done (PR #26, `cf4428a`) | Static mobile-friendly `site/index.html` + `.github/workflows/pages.yml`; deployed and verified HTTP 200 at `https://hasheramin5-cyber.github.io/CuRust/`. | None. |
| Final 5 | Repository metadata | Done | Set description, Pages homepage URL, and topics (`rust`, `cuda`, `gpu-computing`, `python`, `pyo3`, `hpc`, `tensor`, `ffi`) via `gh repo edit`. | None. |
| Final 6 | Packaging & final `v0.8.0` | Done (PR #27, `fb274d7`; released `v0.8.0` Final/Latest) | Fixed `pyproject.toml` (`sdist-generator = "git"`) so native C++/CUDA sources and `CMakeLists.txt` ship in sdist; bumped version to `0.8.0`; clean-dir sdist install + 37/37 `pytest` + CTest; published `v0.8.0` Final/Latest (`isPrerelease: false`). | Superseded by `0.8.1` publishing track below. |
| Publish 1 | Self-contained `0.8.1` packaging & Kaggle 2× T4 gate | Done (PR #32, `b53595a`) | Moved `native/` into `crates/cuda-backend/native/` and Rust tests/benches/examples into `crates/sdk/`; hard `CURUST_REQUIRE_CUDA` failure; `sdist-generator = "cargo"` + explicit includes; absolute README links; 8/8 CI green (incl. packaged `.crate` & `sdist` CUDA compile-only); Kaggle 2× Tesla T4 PASS (`cross_device_buffer_mismatch_is_rejected` passed on 2 GPUs; `sdist` CUDA install via `virtualenv`, 37/37 `pytest`, `python_hybrid_ops.py` on `cuda`). | General multi-GPU execution remains unverified. |
| Publish 2 | PyPI Trusted Publishing (`release.yml`) | Done (PR #33 `f24b1fa`, PR #34 `9de160f`) | `dry-run` (`51589267069`), TestPyPI (`51589791117`, clean install + 37/37 `pytest`), and PyPI (`51591732051`, 15/15 files: `sdist` + Linux `manylinux_2_28_x86_64` & Windows `win_amd64` `cp39`–`cp315`, clean `pip install curust` + 37/37 `pytest` + `python_hybrid_ops.py`). | None. |
| Publish 3 | crates.io `0.8.1` & Trusted Publishing workflow | Done | All 4 crates (`curust-core`, `curust-cpu-backend`, `curust-cuda-backend`, `curust-sdk` `0.8.1`) published manually and token revoked; fresh external project (`curust-sdk = "0.8.1"`) resolved all 4 from crates.io and passed `CRATES_IO_VERIFY_OK`; `CURUST_REQUIRE_CUDA=1` panicked (exit `101`); protected `crates-io` GitHub environment created and added to `release.yml`. | Owner adds 4 Trusted Publisher entries on crates.io; OIDC job exercised on next release. |
| Publish 4 | Docs, badges, site, CHANGELOG, and `v0.8.1` Latest release | Done | Updated `README.md` (PyPI & crates.io badges + live install commands), `site/index.html`, `CHANGELOG.md` (`[0.8.1]`), `AGENTS.md`, and `docs/UPGRADE_STATUS.md`; merged via PR with 8/8 CI green; verified GitHub Pages updated; published GitHub release `v0.8.1` as Latest. | None. |

## Baseline Results Reference

See [docs/benchmarks/baseline.md](benchmarks/baseline.md) for raw Criterion CPU output and toolchain versions recorded at `83f1067` (`v0.1.0`).
