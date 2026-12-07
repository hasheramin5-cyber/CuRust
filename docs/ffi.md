# CuRust FFI & Ownership Contract

The FFI boundary between `curust-cuda-backend` (`crates/cuda-backend/src/ffi.rs`) and the C++ bridge (`native/bridge/include/curust_ffi.h`) is designed to prevent undefined behavior, memory leaks, and cross-language unwinding.

## Ownership Rules

1. **Opaque Native Handles**: `CurustContext` and `CurustDeviceBuffer` are incomplete struct types in Rust. Only the C++ bridge allocates and frees them (`curust_context_create`/`curust_context_destroy`, `curust_buffer_alloc`/`curust_buffer_free`).
2. **RAII in Rust**: `CudaContext` and `CudaDeviceBuffer` implement `Drop` to guarantee deterministic teardown even on early error returns.
3. **No Arbitrary Heap Transfers**: Neither side transfers ownership of raw `malloc`/`Box`/`std::vector` pointers across the ABI. Host slices (`&[f32]`, `&mut [f32]`) remain owned by Rust and are only borrowed for `cudaMemcpyAsync` transfers (`curust_buffer_copy_from_host` submits asynchronously on the context stream; `curust_buffer_copy_to_host` copies and synchronizes the stream).
4. **Thread Safety**: `CudaBackend` wraps `CudaContext` in a `std::sync::Mutex<CudaContext>`, serializing stream submissions and error-buffer reads safely across threads.

## Error & Exception Containment

- Every `extern "C"` function in `curust_bridge.cpp` wraps its implementation in `try { ... } catch (...)` and returns `CURUST_STATUS_INTERNAL_EXCEPTION` on unexpected C++ exceptions.
- Rust never panics across FFI; all `CurustStatus` codes are mapped to `CuRustError` via `ffi::map_status`.
- Detailed CUDA driver/runtime error messages are stored per-context in `CurustContext::last_error` and retrieved via `curust_context_last_error`.

## ABI Stability

- `curust_abi_version()` returns `CURUST_ABI_VERSION` (`1`), verified at runtime by `curust-cuda-backend::device_count()`.
- All shared structs (`CurustDeviceInfo`, `CurustLaunchConfig`) and enums (`CurustStatus`) use `#[repr(C)]` in Rust and fixed-width integer types (`int32_t`, `uint32_t`, `uint64_t`) in C.
