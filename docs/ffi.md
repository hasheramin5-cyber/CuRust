# CuRust FFI & Ownership Contract

The FFI boundary between `curust-cuda-backend` (`crates/cuda-backend/src/ffi.rs`) and the C++ bridge (`native/bridge/include/curust_ffi.h`) is designed to prevent undefined behavior, memory leaks, and cross-language unwinding.

## Ownership Rules

1. **Opaque Native Handles**: `CurustContext` and `CurustDeviceBuffer` are incomplete struct types in Rust. Only the C++ bridge allocates and frees them (`curust_context_create`/`curust_context_destroy`, `curust_buffer_alloc`/`curust_buffer_free`).
2. **RAII in Rust**: `CudaContext` and `CudaDeviceBuffer` implement `Drop` to guarantee deterministic teardown even on early error returns.
3. **No Arbitrary Heap Transfers**: Neither side transfers ownership of raw `malloc`/`Box`/`std::vector` pointers across the ABI. Host slices (`&[f32]`, `&mut [f32]`) remain owned by Rust; both `curust_buffer_copy_from_host` and `curust_buffer_copy_to_host` synchronize the context stream before returning so borrowed host memory is never accessed after return.
4. **Device Ownership Checks**: Copy and kernel-launch entry points verify that every buffer's `device_id` matches the target context's `device_id` on both sides of the ABI.
5. **Checked Size Arithmetic**: Byte-size calculations (`len_elements * elem_size`) use checked multiplication in both Rust (`checked_byte_size`) and C++ (`curust_internal_checked_mul_size`).
6. **Thread Safety**: `CudaBackend` wraps `CudaContext` in a `std::sync::Mutex<CudaContext>`, serializing stream submissions and error-buffer reads safely across threads.

## Error & Exception Containment

- Every `extern "C"` function in `curust_bridge.cpp` wraps its implementation in `try { ... } catch (...)` and returns `CURUST_STATUS_INTERNAL_EXCEPTION` on unexpected C++ exceptions.
- FFI functions return raw `i32` (`CurustRawStatus`) across Rust's `extern "C"` boundary; Rust validates the value via `CurustStatus::try_from` in `ffi::map_raw_status` so unknown integer codes map to `CuRustError::FfiError` without undefined behavior.
- Rust never panics across FFI; detailed CUDA driver/runtime error messages are stored per-context in `CurustContext::last_error` and retrieved via `curust_context_last_error`.

## ABI Stability

- `curust_abi_version()` returns `CURUST_ABI_VERSION` (`1`), verified at runtime by `curust-cuda-backend::device_count()`.
- `static_assert(sizeof(CurustStatus) == sizeof(int32_t))` in C++ and `#[repr(i32)]` in Rust enforce matching status width.
- All shared structs (`CurustDeviceInfo`, `CurustLaunchConfig`) use `#[repr(C)]` in Rust and fixed-width integer types (`int32_t`, `uint32_t`, `uint64_t`) in C.
