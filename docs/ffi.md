# CuRust FFI & Ownership Contract (ABI v2)

The FFI boundary between `curust-cuda-backend` (`crates/cuda-backend/src/ffi.rs`) and the C++ bridge (`crates/cuda-backend/native/bridge/include/curust_ffi.h`) enforces strict single-ownership, exception containment, and verified cross-language layouts.

## Ownership Rules

1. **Opaque Native Handles**: `CurustContext`, `CurustDeviceBuffer`, `CurustPinnedBuffer`, `CurustStream`, and `CurustEvent` are incomplete struct types in Rust. Only the C++ bridge allocates and frees them.
2. **Exception-Safe Partial Construction**: Every `curust_*_create` and `curust_*_alloc*` function wraps the newly allocated struct in `std::unique_ptr` with its corresponding destructor deleter until the call succeeds. If any CUDA call fails during initialization, the partial resource is destroyed immediately and `*out_*` remains `nullptr`.
3. **RAII in Rust (`!Copy`, `!Clone`, `Send`)**:
   - `CudaContext` -> `curust_context_destroy` (synchronizes and destroys its stream, then deletes handle)
   - `CudaDeviceBuffer` / `DeviceBuffer<T>` -> `curust_buffer_free` (`cudaSetDevice` + `cudaFree`)
   - `PinnedBuffer<T>` -> `curust_pinned_free` (`cudaSetDevice` + `cudaFreeHost`; zero-initialized with `memset` immediately after `cudaHostAlloc` so Rust slices never observe uninitialized memory)
   - `CudaStream` -> `curust_stream_destroy` (synchronizes non-blocking stream, destroys it)
   - `CudaEvent` -> `curust_event_destroy` (`cudaEventDestroy`)
   Each `Drop` implementation nulls its raw pointer after releasing it, and every C++ destructor accepts `nullptr` safely and suppresses all exceptions.
4. **No Arbitrary Heap Transfers**: Neither side transfers ownership of raw `malloc`/`Box`/`std::vector` pointers across the ABI. Regular host slices (`&[T]`, `&mut [T]`) remain owned by Rust and use synchronized transfers so borrowed host memory is never accessed after return. Asynchronous H2D/D2H transfers operate exclusively on `PinnedBuffer<T>` and transfer ownership of both `PinnedBuffer<T>` and `DeviceBuffer<T>` into `PendingTransfer<T>`, which synchronizes its completion event before returning (`wait()`) or dropping the buffers. `std::mem::forget(pending)` leaks both buffers safely instead of causing a use-after-free.
5. **Device Ownership & Type Checks**: Copy, kernel-launch, stream-wait, event-record, and event-elapsed entry points reject cross-device handle mismatches on both sides of the ABI. Legacy `f32` functions reject buffers whose `dtype` is not `CURUST_DTYPE_F32` or `elem_size != 4`.
6. **Checked Size Arithmetic**: Byte-size calculations (`len_elements * elem_size`) use checked multiplication in both Rust (`checked_byte_size`) and C++ (`curust_internal_checked_mul_size`).
7. **Thread Safety & Concurrency**: `CudaBackend` executes normal operations via a fixed-size `StreamPool` of non-blocking streams and a bucketed `DeviceBufferPool`. Mutexes protect only pool queue bookkeeping and never stay locked during GPU execution. Every native call binds `cudaSetDevice(device_id)` on the calling thread, and normal execution paths never invoke `cudaDeviceSynchronize()`. `CudaBackend::with_context` retains a separate legacy `Mutex<CudaContext>` for backward compatibility.

## Error & Exception Containment

- Every `extern "C"` function in `curust_bridge.cpp` wraps its implementation in `try { ... } catch (...)` and returns `CURUST_STATUS_INTERNAL_EXCEPTION` on unexpected C++ exceptions.
- FFI functions return raw `i32` (`CurustRawStatus`) across Rust's `extern "C"` boundary; Rust validates the value via `CurustStatus::try_from` in `ffi::map_raw_status` so unknown integer codes map to `CuRustError::FfiError` without undefined behavior.
- Rust never panics across FFI; detailed CUDA driver/runtime error messages are stored per-context (`curust_context_last_error`) or per-stream (`curust_stream_last_error`).

## ABI Stability & Layout Verification

- `curust_abi_version()` returns `CURUST_ABI_VERSION` (`2`), verified at runtime by `curust-cuda-backend::device_count()`.
- ABI v2 was bumped from v1 to add `max_grid_dim_x` to `CurustDeviceInfo` and introduce `CurustPinnedBuffer`, `CurustStream`, `CurustEvent`, and generic typed device buffer entry points.
- `static_assert` checks in `curust_bridge.cpp` and unit tests in `crates/cuda-backend/src/ffi.rs` verify `size`, `align`, and every field `offsetof` for `CurustStatus`, `CurustDType`, `CurustDeviceInfo` (`288` bytes, align `8`), `CurustLaunchConfig` (`8` bytes, align `4`), `CurustFieldLayout` (`16` bytes, align `4`), `CurustTypeLayout` (`24` bytes on 64-bit, align `8`), and `CurustSampleParticle` (`24` bytes, align `8`).

## Python Buffer Protocol & GIL Boundary (`crates/python`)

- **PEP 3118 Buffer Acquisition**: `AcquiredBuffer` calls `PyObject_GetBuffer` with `PyBUF_STRIDED | PyBUF_FORMAT` (plus `PyBUF_WRITABLE` for outputs) and always calls `PyBuffer_Release` in `Drop` via `Python::attach`.
- **Format & Safety Checks**: Validates native endianness, exact `itemsize` (`f32`/`f64`/`i32`/`i64` only), `ndim <= MAX_TENSOR_RANK`, minimum buffer byte length (`raw.len >= numel * itemsize`), `isize::MAX` bounds, pointer provenance preservation via `byte_sub`, pointer alignment, byte strides divisible by `itemsize`, non-aliasing mutable strides (`TensorLayout::with_strides_mut`), and disjoint byte spans between outputs and inputs before constructing any Rust slice/view.
- **Zero-Copy vs. Copy**: `Tensor` and `PinnedBuffer` export zero-copy mutable views via `__getbuffer__`/`__releasebuffer__` with heap-pinned `shape`/`strides` buffers and an `AtomicUsize` export counter. `Tensor.from_numpy`/`from_buffer` and `PinnedBuffer.from_buffer` explicitly copy into owned contiguous memory.
- **In-Flight Safety**: `CudaStream.copy_h2d_async` and `copy_d2h_async` reject any `PinnedBuffer` with `export_count > 0`, move the Rust buffer handles out of the Python wrappers into `PendingTransfer`, and restore them only on `wait()` (or on submission error). Dropping an unwaited `PendingTransfer` synchronizes the CUDA event before freeing both buffers. While in flight, `memoryview(pin)` raises `InvalidInputError`; note that `np.asarray(pin)` swallows buffer-export errors and falls back to a 0-d `object` array wrapping the Python `PinnedBuffer` object itself without exposing any backing memory (`export_count` remains `0`).
- **GIL Release / Runtime Detach**: `Executor.axpy`, `Executor.vector_add`, `PendingTransfer.wait`, and `CudaStream.synchronize` detach from the Python runtime (releasing the GIL on GIL-enabled builds) via `py.detach(...)` while keeping all participating buffers alive and disjoint.
