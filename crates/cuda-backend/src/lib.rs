pub mod ffi;
pub mod pool;

pub use pool::{BufferPoolStats, StreamPoolConfig, StreamPoolStats};

#[cfg(curust_has_native_bridge)]
use curust_core::{
    checked_byte_size, dtype_of, validate_device_match, validate_launch_config,
    validate_launch_config_for_device, DeviceLaunchLimits, MAX_GRID_SIZE_X,
};
use curust_core::{
    validate_type_layout, BackendCapabilities, BackendKind, ComputeBackend, CuRustError, DType,
    DeviceCopy, LaunchConfig, NumericElement, Result, TensorLayout, TensorView, TensorViewMut,
    TypeLayout,
};
use std::fmt;

/// Direction of an ownership-transfer asynchronous pinned memory copy.
///
/// Async H2D and D2H operations move both [`PinnedBuffer<T>`] and [`DeviceBuffer<T>`]
/// into a [`PendingTransfer<T>`], making it impossible in safe Rust to read, write,
/// alias, or free in-flight memory before completion.
///
/// # Compile-time lifetime invariants
///
/// Cannot read `PinnedBuffer` while H2D transfer is in flight:
///
/// ```compile_fail
/// use curust_cuda_backend::{CudaContext, PinnedBuffer};
///
/// fn bad(ctx: &mut CudaContext, host: PinnedBuffer<f32>) {
///     let dev = ctx.alloc_typed::<f32>(host.len()).unwrap();
///     let mut stream = ctx.create_stream().unwrap();
///     let _pending = stream.copy_h2d_async(host, dev).unwrap();
///     let _ = host.as_slice();
/// }
/// ```
///
/// Cannot write `PinnedBuffer` while D2H transfer is in flight:
///
/// ```compile_fail
/// use curust_cuda_backend::{CudaContext, PinnedBuffer};
///
/// fn bad(ctx: &mut CudaContext, host: PinnedBuffer<f32>) {
///     let dev = ctx.alloc_typed::<f32>(host.len()).unwrap();
///     let mut stream = ctx.create_stream().unwrap();
///     let _pending = stream.copy_d2h_async(dev, host).unwrap();
///     host.as_mut_slice()[0] = 1.0;
/// }
/// ```
///
/// Cannot drop `PinnedBuffer` while transfer is in flight:
///
/// ```compile_fail
/// use curust_cuda_backend::{CudaContext, PinnedBuffer};
///
/// fn bad(ctx: &mut CudaContext, host: PinnedBuffer<f32>) {
///     let dev = ctx.alloc_typed::<f32>(host.len()).unwrap();
///     let mut stream = ctx.create_stream().unwrap();
///     let _pending = stream.copy_h2d_async(host, dev).unwrap();
///     drop(host);
/// }
/// ```
///
/// Cannot reuse or drop `DeviceBuffer` for a second concurrent transfer while in flight:
///
/// ```compile_fail
/// use curust_cuda_backend::{CudaContext, PinnedBuffer};
///
/// fn bad(ctx: &mut CudaContext, h1: PinnedBuffer<f32>, h2: PinnedBuffer<f32>) {
///     let dev = ctx.alloc_typed::<f32>(h1.len()).unwrap();
///     let mut stream = ctx.create_stream().unwrap();
///     let _p1 = stream.copy_h2d_async(h1, dev).unwrap();
///     let _p2 = stream.copy_h2d_async(h2, dev).unwrap();
/// }
/// ```
///
/// Cannot clone a `PendingTransfer<T>` or `PinnedBuffer<T>`:
///
/// ```compile_fail
/// use curust_cuda_backend::PendingTransfer;
///
/// fn bad(pending: PendingTransfer<f32>) {
///     let _dup = pending.clone();
/// }
/// ```
///
/// Even after `std::mem::forget(pending)`, safe code still cannot access or free either buffer:
///
/// ```compile_fail
/// use curust_cuda_backend::{CudaContext, PinnedBuffer};
///
/// fn bad(ctx: &mut CudaContext, host: PinnedBuffer<f32>) {
///     let dev = ctx.alloc_typed::<f32>(host.len()).unwrap();
///     let mut stream = ctx.create_stream().unwrap();
///     let pending = stream.copy_h2d_async(host, dev).unwrap();
///     std::mem::forget(pending);
///     let _ = host.as_slice();
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferDirection {
    HostToDevice,
    DeviceToHost,
}

/// Error returned when submitting an asynchronous transfer fails, returning
/// ownership of both buffers so the caller never loses them.
pub struct TransferError<T: DeviceCopy> {
    pub error: CuRustError,
    pub host: PinnedBuffer<T>,
    pub device: DeviceBuffer<T>,
}

impl<T: DeviceCopy> TransferError<T> {
    /// Consumes the error and returns `(error, host_buffer, device_buffer)`.
    pub fn into_parts(self) -> (CuRustError, PinnedBuffer<T>, DeviceBuffer<T>) {
        (self.error, self.host, self.device)
    }
}

impl<T: DeviceCopy> fmt::Debug for TransferError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransferError")
            .field("error", &self.error)
            .field("host_len", &self.host.len())
            .field("device_len", &self.device.len())
            .finish()
    }
}

impl<T: DeviceCopy> fmt::Display for TransferError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "async transfer failed: {}", self.error)
    }
}

impl<T: DeviceCopy> std::error::Error for TransferError<T> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

#[cfg(curust_has_native_bridge)]
mod native_impl {
    use super::*;
    use ffi::{
        curust_abi_version, curust_buffer_alloc, curust_buffer_alloc_typed,
        curust_buffer_copy_from_host, curust_buffer_copy_from_host_bytes,
        curust_buffer_copy_to_host, curust_buffer_copy_to_host_bytes, curust_buffer_free,
        curust_buffer_len, curust_context_copy_d2h_async, curust_context_copy_h2d_async,
        curust_context_create, curust_context_destroy, curust_context_last_error,
        curust_context_synchronize, curust_device_buffer_alloc, curust_event_create,
        curust_event_destroy, curust_event_elapsed_ms, curust_event_query, curust_event_record,
        curust_event_synchronize, curust_get_device_count, curust_get_device_info,
        curust_launch_axpy, curust_launch_axpy_typed, curust_launch_tensor_add,
        curust_launch_tensor_axpy, curust_launch_vector_add, curust_launch_vector_add_typed,
        curust_pinned_alloc, curust_pinned_data, curust_pinned_data_const, curust_pinned_free,
        curust_stream_clear_error, curust_stream_copy_d2h_async,
        curust_stream_copy_from_host_bytes, curust_stream_copy_h2d_async,
        curust_stream_copy_to_host_bytes, curust_stream_create, curust_stream_destroy,
        curust_stream_last_error, curust_stream_launch_axpy_typed, curust_stream_launch_tensor_add,
        curust_stream_launch_tensor_axpy, curust_stream_launch_vector_add_typed,
        curust_stream_query, curust_stream_synchronize, curust_stream_wait_event, map_raw_status,
        CurustContext, CurustDeviceBuffer, CurustDeviceInfo, CurustEvent, CurustLaunchConfig,
        CurustPinnedBuffer, CurustRawStatus, CurustScalar, CurustStatus, CurustStream,
        CurustStridedTensorDesc, CurustTypeLayout, CURUST_ABI_VERSION, CURUST_MAX_TENSOR_RANK,
    };
    use pool::{BucketedBufferPool, BufferBucketKey, PoolLease, ResourcePool};
    use std::ffi::{c_void, CStr};
    use std::marker::PhantomData;
    use std::mem::{align_of, size_of};
    use std::ptr;
    use std::slice;
    use std::sync::Mutex;

    fn context_error_detail(ctx: *mut CurustContext) -> Option<String> {
        if ctx.is_null() {
            return None;
        }
        // SAFETY: `ctx` is a valid non-null CurustContext pointer; the returned string
        // is owned by `ctx` and valid until the next mutating call on `ctx`.
        let ptr = unsafe { curust_context_last_error(ctx) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: C++ bridge guarantees NUL-terminated string.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    fn stream_error_detail(stream: *mut CurustStream) -> Option<String> {
        if stream.is_null() {
            return None;
        }
        // SAFETY: `stream` is a valid non-null CurustStream pointer; returned string is
        // owned by `stream` and valid until the next mutating call on `stream`.
        let ptr = unsafe { curust_stream_last_error(stream) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: C++ bridge guarantees NUL-terminated string.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    fn check_status(ctx: *mut CurustContext, raw_status: CurustRawStatus) -> Result<()> {
        let detail = if raw_status == CurustStatus::Ok as CurustRawStatus {
            None
        } else {
            context_error_detail(ctx)
        };
        map_raw_status(raw_status, detail)
    }

    fn check_stream_status(stream: *mut CurustStream, raw_status: CurustRawStatus) -> Result<()> {
        let detail = if raw_status == CurustStatus::Ok as CurustRawStatus {
            None
        } else {
            stream_error_detail(stream)
        };
        map_raw_status(raw_status, detail)
    }

    fn to_ffi_layout(layout: &TypeLayout) -> Result<CurustTypeLayout> {
        validate_type_layout(layout)?;
        let size = u32::try_from(layout.size).map_err(|_| {
            CuRustError::InvalidInput(format!("type size {} exceeds u32::MAX", layout.size))
        })?;
        let align = u32::try_from(layout.align).map_err(|_| {
            CuRustError::InvalidInput(format!("type align {} exceeds u32::MAX", layout.align))
        })?;
        let field_count = u32::try_from(layout.fields.len()).map_err(|_| {
            CuRustError::InvalidInput(format!(
                "field count {} exceeds u32::MAX",
                layout.fields.len()
            ))
        })?;
        Ok(CurustTypeLayout {
            dtype: layout.dtype.as_raw(),
            size,
            align,
            field_count,
            fields: if layout.fields.is_empty() {
                ptr::null()
            } else {
                layout.fields.as_ptr()
            },
        })
    }

    fn verify_layout_matches_type<T: DeviceCopy>(layout: &TypeLayout) -> Result<()> {
        validate_type_layout(layout)?;
        let expected_dtype = dtype_of::<T>();
        if layout.dtype != expected_dtype
            || layout.size != size_of::<T>()
            || layout.align != align_of::<T>()
        {
            return Err(CuRustError::InvalidInput(format!(
                "layout mismatch for Rust type: expected (dtype={expected_dtype}, size={}, align={}), got (dtype={}, size={}, align={})",
                size_of::<T>(),
                align_of::<T>(),
                layout.dtype,
                layout.size,
                layout.align
            )));
        }
        Ok(())
    }

    fn to_ffi_scalar<T: NumericElement>(alpha: T) -> CurustScalar {
        CurustScalar {
            dtype: T::DTYPE.as_raw(),
            reserved: 0,
            bits: alpha.to_raw_bits(),
        }
    }

    fn to_ffi_strided_desc<T: NumericElement>(
        layout: &TensorLayout,
    ) -> Result<CurustStridedTensorDesc> {
        if layout.rank() > CURUST_MAX_TENSOR_RANK {
            return Err(CuRustError::InvalidInput(format!(
                "tensor rank {} exceeds CURUST_MAX_TENSOR_RANK ({CURUST_MAX_TENSOR_RANK})",
                layout.rank()
            )));
        }
        let mut shape = [0u64; CURUST_MAX_TENSOR_RANK];
        let mut strides = [0i64; CURUST_MAX_TENSOR_RANK];
        for (d, (&dim, &stride)) in layout
            .shape()
            .iter()
            .zip(layout.strides().iter())
            .enumerate()
        {
            shape[d] = dim as u64;
            strides[d] = stride as i64;
        }
        Ok(CurustStridedTensorDesc {
            dtype: T::DTYPE.as_raw(),
            rank: layout.rank() as u32,
            offset: layout.offset() as u64,
            shape,
            strides,
        })
    }

    fn raw_device_info(device_id: i32) -> Result<(usize, CurustDeviceInfo)> {
        let count = device_count()?;
        let mut info = CurustDeviceInfo::default();
        // SAFETY: `info` is a valid stack-allocated `CurustDeviceInfo`.
        let status = unsafe { curust_get_device_info(device_id, &mut info) };
        check_status(ptr::null_mut(), status)?;
        Ok((count, info))
    }

    /// Validates a [`TypeLayout`] via the native C++ bridge.
    pub fn validate_type_layout_ffi(layout: &TypeLayout) -> Result<()> {
        let ffi_layout = to_ffi_layout(layout)?;
        // SAFETY: `ffi_layout` and its borrowed `fields` slice remain valid for the duration
        // of the synchronous `curust_validate_type_layout` call.
        let status = unsafe { ffi::curust_validate_type_layout(&ffi_layout) };
        check_status(ptr::null_mut(), status)
    }

    /// Returns `true` if the native CUDA bridge is compiled and at least one CUDA device exists.
    pub fn is_cuda_available() -> bool {
        device_count().map(|c| c > 0).unwrap_or(false)
    }

    /// Returns the number of CUDA-capable devices detected by the native runtime.
    pub fn device_count() -> Result<usize> {
        // SAFETY: `curust_abi_version` is a pure function with no pointer arguments.
        let abi = unsafe { curust_abi_version() };
        if abi != CURUST_ABI_VERSION {
            return Err(CuRustError::FfiError {
                code: -1,
                message: format!("ABI mismatch: expected {CURUST_ABI_VERSION}, got {abi}"),
            });
        }
        let mut count: i32 = 0;
        // SAFETY: `count` is a valid stack-allocated `i32`.
        let status = unsafe { curust_get_device_count(&mut count) };
        check_status(ptr::null_mut(), status)?;
        Ok(count.max(0) as usize)
    }

    /// Queries device capabilities for `device_id`.
    pub fn device_info(device_id: i32) -> Result<BackendCapabilities> {
        let (count, info) = raw_device_info(device_id)?;
        Ok(BackendCapabilities {
            kind: BackendKind::Cuda,
            available: true,
            device_name: info.name_string(),
            device_count: count,
            compute_capability: Some((info.compute_major, info.compute_minor)),
            total_memory_bytes: Some(info.total_global_mem_bytes),
            max_threads_per_block: Some(info.max_threads_per_block),
        })
    }

    /// Owns a native CUDA stream and device context.
    pub struct CudaContext {
        raw: *mut CurustContext,
        device_id: i32,
    }

    // SAFETY: All FFI calls on `raw` bind the target CUDA device via `cudaSetDevice`
    // and `CudaBackend` serializes access through a `Mutex<CudaContext>`.
    unsafe impl Send for CudaContext {}

    impl CudaContext {
        /// Creates a CUDA context on `device_id`.
        pub fn new(device_id: i32) -> Result<Self> {
            let mut raw: *mut CurustContext = ptr::null_mut();
            // SAFETY: `raw` is a valid out-pointer.
            let status = unsafe { curust_context_create(device_id, &mut raw) };
            check_status(ptr::null_mut(), status)?;
            if raw.is_null() {
                return Err(CuRustError::FfiError {
                    code: -1,
                    message: "curust_context_create returned null context".to_owned(),
                });
            }
            Ok(Self { raw, device_id })
        }

        /// Blocks until all work queued on this context's stream has completed.
        pub fn synchronize(&mut self) -> Result<()> {
            // SAFETY: `self.raw` is a live `CurustContext`.
            let status = unsafe { curust_context_synchronize(self.raw) };
            check_status(self.raw, status)
        }

        /// Returns the device ID bound to this context.
        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        /// Allocates a device buffer of `len` `f32` elements.
        pub fn alloc_buffer(&mut self, len: usize) -> Result<CudaDeviceBuffer> {
            let _ = checked_byte_size::<f32>(len)?;
            let mut raw_buf: *mut CurustDeviceBuffer = ptr::null_mut();
            // SAFETY: `self.raw` is live and `raw_buf` is a valid out-pointer.
            let status = unsafe { curust_buffer_alloc(self.raw, len, &mut raw_buf) };
            check_status(self.raw, status)?;
            if raw_buf.is_null() {
                return Err(CuRustError::FfiError {
                    code: -1,
                    message: "curust_buffer_alloc returned null buffer".to_owned(),
                });
            }
            Ok(CudaDeviceBuffer {
                raw: raw_buf,
                device_id: self.device_id,
            })
        }

        /// Allocates a typed device buffer of `len` elements of `T: DeviceCopy`.
        pub fn alloc_typed<T: DeviceCopy>(&mut self, len: usize) -> Result<DeviceBuffer<T>> {
            let layout = TypeLayout::for_type::<T>();
            self.alloc_typed_with_layout(len, &layout)
        }

        /// Allocates a typed device buffer after verifying an explicit [`TypeLayout`] matches `T`.
        pub fn alloc_typed_with_layout<T: DeviceCopy>(
            &mut self,
            len: usize,
            layout: &TypeLayout,
        ) -> Result<DeviceBuffer<T>> {
            verify_layout_matches_type::<T>(layout)?;
            let _ = checked_byte_size::<T>(len)?;
            let ffi_layout = to_ffi_layout(layout)?;
            let mut raw_buf: *mut CurustDeviceBuffer = ptr::null_mut();
            // SAFETY: `self.raw`, `ffi_layout`, and `raw_buf` are valid for the duration of the call.
            let status =
                unsafe { curust_buffer_alloc_typed(self.raw, len, &ffi_layout, &mut raw_buf) };
            check_status(self.raw, status)?;
            if raw_buf.is_null() {
                return Err(CuRustError::FfiError {
                    code: -1,
                    message: "curust_buffer_alloc_typed returned null buffer".to_owned(),
                });
            }
            Ok(DeviceBuffer {
                raw: raw_buf,
                len,
                device_id: self.device_id,
                dtype: layout.dtype,
                _marker: PhantomData,
            })
        }

        /// Copies host slice data into `dst`, completing before return so any
        /// borrowed host memory may be safely mutated or dropped afterwards.
        pub fn copy_from_host(&mut self, dst: &mut CudaDeviceBuffer, src: &[f32]) -> Result<()> {
            validate_device_match(self.device_id, dst.device_id(), "dst")?;
            let _ = checked_byte_size::<f32>(src.len())?;
            if src.len() > dst.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: dst.len(),
                    actual: src.len(),
                });
            }
            // SAFETY: `self.raw`, `dst.raw`, and `src` are valid for `src.len()` elements,
            // `dst` belongs to `self.device_id`, and `curust_buffer_copy_from_host`
            // synchronizes the stream before returning so `src` is not accessed after return.
            let status =
                unsafe { curust_buffer_copy_from_host(self.raw, dst.raw, src.as_ptr(), src.len()) };
            check_status(self.raw, status)
        }

        /// Copies device buffer contents into `dst` and synchronizes the stream.
        pub fn copy_to_host(&mut self, src: &CudaDeviceBuffer, dst: &mut [f32]) -> Result<()> {
            validate_device_match(self.device_id, src.device_id(), "src")?;
            let _ = checked_byte_size::<f32>(dst.len())?;
            if dst.len() > src.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: src.len(),
                    actual: dst.len(),
                });
            }
            // SAFETY: `self.raw`, `src.raw`, and `dst` are valid for `dst.len()` elements,
            // `src` belongs to `self.device_id`, and the bridge synchronizes before returning.
            let status = unsafe {
                curust_buffer_copy_to_host(self.raw, src.raw, dst.as_mut_ptr(), dst.len())
            };
            check_status(self.raw, status)
        }

        /// Copies a typed host slice into a typed device buffer, synchronizing before return.
        pub fn copy_from_host_typed<T: DeviceCopy>(
            &mut self,
            dst: &mut DeviceBuffer<T>,
            src: &[T],
        ) -> Result<()> {
            validate_device_match(self.device_id, dst.device_id(), "dst")?;
            let _ = checked_byte_size::<T>(src.len())?;
            if src.len() > dst.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: dst.len(),
                    actual: src.len(),
                });
            }
            let layout = TypeLayout::for_type::<T>();
            let ffi_layout = to_ffi_layout(&layout)?;
            let src_ptr = src.as_ptr().cast::<c_void>();
            // SAFETY: `self.raw`, `dst.raw`, `src_ptr`, and `ffi_layout` are valid; the bridge
            // synchronizes the stream before returning so `src` is not accessed afterwards.
            let status = unsafe {
                curust_buffer_copy_from_host_bytes(
                    self.raw,
                    dst.raw,
                    src_ptr,
                    src.len(),
                    &ffi_layout,
                )
            };
            check_status(self.raw, status)
        }

        /// Copies a typed device buffer into a typed host slice, synchronizing before return.
        pub fn copy_to_host_typed<T: DeviceCopy>(
            &mut self,
            src: &DeviceBuffer<T>,
            dst: &mut [T],
        ) -> Result<()> {
            validate_device_match(self.device_id, src.device_id(), "src")?;
            let _ = checked_byte_size::<T>(dst.len())?;
            if dst.len() > src.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: src.len(),
                    actual: dst.len(),
                });
            }
            let layout = TypeLayout::for_type::<T>();
            let ffi_layout = to_ffi_layout(&layout)?;
            let dst_ptr = dst.as_mut_ptr().cast::<c_void>();
            // SAFETY: `self.raw`, `src.raw`, `dst_ptr`, and `ffi_layout` are valid; the bridge
            // synchronizes the stream before returning so `dst` is completely written on return.
            let status = unsafe {
                curust_buffer_copy_to_host_bytes(self.raw, src.raw, dst_ptr, dst.len(), &ffi_layout)
            };
            check_status(self.raw, status)
        }

        /// Creates a non-blocking [`CudaStream`] on this context's device.
        pub fn create_stream(&self) -> Result<CudaStream> {
            CudaStream::new(self.device_id)
        }

        /// Creates a [`CudaEvent`] on this context's device.
        pub fn create_event(&self, enable_timing: bool) -> Result<CudaEvent> {
            CudaEvent::new(self.device_id, enable_timing)
        }

        /// Submits an async pinned host-to-device copy for the full buffer length,
        /// transferring ownership of both buffers into the returned [`PendingTransfer`].
        pub fn copy_h2d_async<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if src.len() != dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: dst.len(),
                        actual: src.len(),
                    },
                    host: src,
                    device: dst,
                });
            }
            let len = src.len();
            self.copy_h2d_async_len(src, dst, len)
        }

        /// Submits an async pinned host-to-device copy of `len` elements.
        pub fn copy_h2d_async_len<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
            len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if let Err(error) = validate_device_match(self.device_id, src.device_id(), "src")
                .and_then(|_| validate_device_match(self.device_id, dst.device_id(), "dst"))
                .and_then(|_| checked_byte_size::<T>(len).map(|_| ()))
            {
                return Err(TransferError {
                    error,
                    host: src,
                    device: dst,
                });
            }
            if len > src.len() || len > dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: src.len().min(dst.len()),
                        actual: len,
                    },
                    host: src,
                    device: dst,
                });
            }
            let done = match CudaEvent::new(self.device_id, false) {
                Ok(ev) => ev,
                Err(error) => {
                    return Err(TransferError {
                        error,
                        host: src,
                        device: dst,
                    });
                }
            };
            // SAFETY: `self.raw`, `src.raw`, `dst.raw`, and `done.raw` are live handles on
            // `self.device_id`; ownership of `src`, `dst`, and `done` moves into `PendingTransfer`
            // which synchronizes `done` before releasing or returning either buffer.
            let status =
                unsafe { curust_context_copy_h2d_async(self.raw, src.raw, dst.raw, len, done.raw) };
            if let Err(error) = check_status(self.raw, status) {
                return Err(TransferError {
                    error,
                    host: src,
                    device: dst,
                });
            }
            Ok(PendingTransfer {
                host: Some(src),
                device: Some(dst),
                done: Some(done),
                direction: TransferDirection::HostToDevice,
                len,
                device_id: self.device_id,
            })
        }

        /// Submits an async device-to-pinned-host copy for the full buffer length,
        /// transferring ownership of both buffers into the returned [`PendingTransfer`].
        pub fn copy_d2h_async<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if src.len() != dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: src.len(),
                        actual: dst.len(),
                    },
                    host: dst,
                    device: src,
                });
            }
            let len = src.len();
            self.copy_d2h_async_len(src, dst, len)
        }

        /// Submits an async device-to-pinned-host copy of `len` elements.
        pub fn copy_d2h_async_len<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
            len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if let Err(error) = validate_device_match(self.device_id, src.device_id(), "src")
                .and_then(|_| validate_device_match(self.device_id, dst.device_id(), "dst"))
                .and_then(|_| checked_byte_size::<T>(len).map(|_| ()))
            {
                return Err(TransferError {
                    error,
                    host: dst,
                    device: src,
                });
            }
            if len > src.len() || len > dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: src.len().min(dst.len()),
                        actual: len,
                    },
                    host: dst,
                    device: src,
                });
            }
            let done = match CudaEvent::new(self.device_id, false) {
                Ok(ev) => ev,
                Err(error) => {
                    return Err(TransferError {
                        error,
                        host: dst,
                        device: src,
                    });
                }
            };
            // SAFETY: `self.raw`, `src.raw`, `dst.raw`, and `done.raw` are live handles on
            // `self.device_id`; ownership moves into `PendingTransfer`, preventing any safe access
            // or deallocation until `done` completes.
            let status =
                unsafe { curust_context_copy_d2h_async(self.raw, src.raw, dst.raw, len, done.raw) };
            if let Err(error) = check_status(self.raw, status) {
                return Err(TransferError {
                    error,
                    host: dst,
                    device: src,
                });
            }
            Ok(PendingTransfer {
                host: Some(dst),
                device: Some(src),
                done: Some(done),
                direction: TransferDirection::DeviceToHost,
                len,
                device_id: self.device_id,
            })
        }

        /// Launches the CUDA AXPY kernel (`y = alpha * x + y`) on device buffers.
        pub fn launch_axpy(
            &mut self,
            alpha: f32,
            x: &CudaDeviceBuffer,
            y: &mut CudaDeviceBuffer,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, x.device_id(), "x")?;
            validate_device_match(self.device_id, y.device_id(), "y")?;
            if x.len() != y.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: x.len(),
                    actual: y.len(),
                });
            }
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: `self.raw`, `x.raw`, and `y.raw` are valid live handles on `self.device_id`.
            let status = unsafe { curust_launch_axpy(self.raw, alpha, x.raw, y.raw, ffi_cfg) };
            check_status(self.raw, status)
        }

        /// Launches the CUDA vector addition kernel (`out = a + b`) on device buffers.
        pub fn launch_vector_add(
            &mut self,
            a: &CudaDeviceBuffer,
            b: &CudaDeviceBuffer,
            out: &mut CudaDeviceBuffer,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, a.device_id(), "a")?;
            validate_device_match(self.device_id, b.device_id(), "b")?;
            validate_device_match(self.device_id, out.device_id(), "out")?;
            if a.len() != b.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: a.len(),
                    actual: b.len(),
                });
            }
            if a.len() != out.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: a.len(),
                    actual: out.len(),
                });
            }
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: `self.raw`, `a.raw`, `b.raw`, and `out.raw` are valid live handles on `self.device_id`.
            let status =
                unsafe { curust_launch_vector_add(self.raw, a.raw, b.raw, out.raw, ffi_cfg) };
            check_status(self.raw, status)
        }

        /// Launches the typed CUDA AXPY kernel (`y = alpha * x + y`) for any [`NumericElement`].
        pub fn launch_axpy_typed<T: NumericElement>(
            &mut self,
            alpha: T,
            x: &DeviceBuffer<T>,
            y: &mut DeviceBuffer<T>,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, x.device_id(), "x")?;
            validate_device_match(self.device_id, y.device_id(), "y")?;
            if x.len() != y.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: x.len(),
                    actual: y.len(),
                });
            }
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: `self.raw`, `x.raw`, and `y.raw` are valid live handles with matching dtype `T`.
            let status = unsafe {
                curust_launch_axpy_typed(self.raw, to_ffi_scalar(alpha), x.raw, y.raw, ffi_cfg)
            };
            check_status(self.raw, status)
        }

        /// Launches the typed CUDA vector addition kernel (`out = a + b`) for any [`NumericElement`].
        pub fn launch_vector_add_typed<T: NumericElement>(
            &mut self,
            a: &DeviceBuffer<T>,
            b: &DeviceBuffer<T>,
            out: &mut DeviceBuffer<T>,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, a.device_id(), "a")?;
            validate_device_match(self.device_id, b.device_id(), "b")?;
            validate_device_match(self.device_id, out.device_id(), "out")?;
            if a.len() != b.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: a.len(),
                    actual: b.len(),
                });
            }
            if a.len() != out.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: a.len(),
                    actual: out.len(),
                });
            }
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: `self.raw`, `a.raw`, `b.raw`, and `out.raw` are valid live handles with dtype `T`.
            let status =
                unsafe { curust_launch_vector_add_typed(self.raw, a.raw, b.raw, out.raw, ffi_cfg) };
            check_status(self.raw, status)
        }

        /// Launches strided tensor AXPY (`y = alpha * x + y`) on device buffers.
        pub fn launch_tensor_axpy<T: NumericElement>(
            &mut self,
            alpha: T,
            x: &DeviceBuffer<T>,
            x_layout: &TensorLayout,
            y: &mut DeviceBuffer<T>,
            y_layout: &TensorLayout,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, x.device_id(), "x")?;
            validate_device_match(self.device_id, y.device_id(), "y")?;
            x_layout.validate_same_shape(y_layout)?;
            let x_desc = to_ffi_strided_desc::<T>(x_layout)?;
            let y_desc = to_ffi_strided_desc::<T>(y_layout)?;
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: handles and stack-allocated descriptors remain valid for the FFI call.
            let status = unsafe {
                curust_launch_tensor_axpy(
                    self.raw,
                    to_ffi_scalar(alpha),
                    x.raw,
                    &x_desc,
                    y.raw,
                    &y_desc,
                    ffi_cfg,
                )
            };
            check_status(self.raw, status)
        }

        /// Launches strided tensor addition (`out = a + b`) on device buffers.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_tensor_add<T: NumericElement>(
            &mut self,
            a: &DeviceBuffer<T>,
            a_layout: &TensorLayout,
            b: &DeviceBuffer<T>,
            b_layout: &TensorLayout,
            out: &mut DeviceBuffer<T>,
            out_layout: &TensorLayout,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, a.device_id(), "a")?;
            validate_device_match(self.device_id, b.device_id(), "b")?;
            validate_device_match(self.device_id, out.device_id(), "out")?;
            a_layout.validate_same_shape(b_layout)?;
            a_layout.validate_same_shape(out_layout)?;
            let a_desc = to_ffi_strided_desc::<T>(a_layout)?;
            let b_desc = to_ffi_strided_desc::<T>(b_layout)?;
            let out_desc = to_ffi_strided_desc::<T>(out_layout)?;
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: handles and stack-allocated descriptors remain valid for the FFI call.
            let status = unsafe {
                curust_launch_tensor_add(
                    self.raw, a.raw, &a_desc, b.raw, &b_desc, out.raw, &out_desc, ffi_cfg,
                )
            };
            check_status(self.raw, status)
        }
    }

    impl Drop for CudaContext {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was created by `curust_context_create` and is destroyed once.
                unsafe { curust_context_destroy(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Owns a device-side `float` buffer allocated via the C++ CUDA bridge.
    pub struct CudaDeviceBuffer {
        raw: *mut CurustDeviceBuffer,
        device_id: i32,
    }

    // SAFETY: The underlying device pointer is managed by the CUDA driver and freed via `cudaFree`.
    unsafe impl Send for CudaDeviceBuffer {}

    impl CudaDeviceBuffer {
        /// Returns the number of `f32` elements in the buffer.
        pub fn len(&self) -> usize {
            // SAFETY: `self.raw` is valid until `Drop`.
            unsafe { curust_buffer_len(self.raw) }
        }

        /// Returns `true` if the buffer has zero elements.
        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        /// Returns the CUDA device ID owning this buffer.
        pub fn device_id(&self) -> i32 {
            self.device_id
        }
    }

    impl Drop for CudaDeviceBuffer {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `curust_buffer_alloc` and is freed once.
                unsafe { curust_buffer_free(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Owns a typed device buffer containing elements of `T: DeviceCopy`.
    pub struct DeviceBuffer<T: DeviceCopy> {
        raw: *mut CurustDeviceBuffer,
        len: usize,
        device_id: i32,
        dtype: DType,
        _marker: PhantomData<T>,
    }

    // SAFETY: Ownership of the device allocation is unique (`!Copy`, `!Clone`), `T: Send`,
    // and the bridge binds `device_id` before freeing via `cudaFree`.
    unsafe impl<T: DeviceCopy> Send for DeviceBuffer<T> {}

    impl<T: DeviceCopy> DeviceBuffer<T> {
        /// Allocates a typed device buffer directly on `device_id` without a shared `CudaContext`.
        pub fn new_on_device(device_id: i32, len: usize) -> Result<Self> {
            let layout = TypeLayout::for_type::<T>();
            Self::new_on_device_with_layout(device_id, len, &layout)
        }

        /// Allocates a typed device buffer on `device_id` after verifying `layout` matches `T`.
        pub fn new_on_device_with_layout(
            device_id: i32,
            len: usize,
            layout: &TypeLayout,
        ) -> Result<Self> {
            verify_layout_matches_type::<T>(layout)?;
            let _ = checked_byte_size::<T>(len)?;
            let ffi_layout = to_ffi_layout(layout)?;
            let mut raw_buf: *mut CurustDeviceBuffer = ptr::null_mut();
            // SAFETY: `ffi_layout` and `raw_buf` are valid for the synchronous FFI call.
            let status =
                unsafe { curust_device_buffer_alloc(device_id, len, &ffi_layout, &mut raw_buf) };
            check_status(ptr::null_mut(), status)?;
            if raw_buf.is_null() {
                return Err(CuRustError::FfiError {
                    code: -1,
                    message: "curust_device_buffer_alloc returned null buffer".to_owned(),
                });
            }
            Ok(Self {
                raw: raw_buf,
                len,
                device_id,
                dtype: layout.dtype,
                _marker: PhantomData,
            })
        }

        /// Returns the number of elements in the buffer.
        pub fn len(&self) -> usize {
            self.len
        }

        /// Returns `true` if the buffer contains zero elements.
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        /// Returns the CUDA device ID owning this buffer.
        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        /// Returns the [`DType`] tag of the stored elements.
        pub fn dtype(&self) -> DType {
            self.dtype
        }

        /// Returns the size in bytes of a single element `T`.
        pub fn elem_size(&self) -> usize {
            size_of::<T>()
        }

        /// Returns the total byte capacity of the buffer.
        pub fn byte_len(&self) -> usize {
            self.len * size_of::<T>()
        }
    }

    impl<T: DeviceCopy> Drop for DeviceBuffer<T> {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `curust_buffer_alloc_typed` and is freed once.
                unsafe { curust_buffer_free(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Owns a page-locked (pinned) host buffer allocated via `cudaHostAlloc`
    /// and zero-initialized on allocation.
    pub struct PinnedBuffer<T: DeviceCopy> {
        raw: *mut CurustPinnedBuffer,
        len: usize,
        device_id: i32,
        dtype: DType,
        _marker: PhantomData<T>,
    }

    // SAFETY: The pinned host allocation has unique ownership (`!Copy`, `!Clone`), `T: Send`,
    // and is released via `cudaFreeHost` on `Drop`.
    unsafe impl<T: DeviceCopy> Send for PinnedBuffer<T> {}

    impl<T: DeviceCopy> PinnedBuffer<T> {
        /// Allocates a zero-initialized pinned buffer of `len` elements on device `0`.
        pub fn new(len: usize) -> Result<Self> {
            Self::new_on_device(0, len)
        }

        /// Allocates a zero-initialized pinned buffer of `len` elements on `device_id`.
        pub fn new_on_device(device_id: i32, len: usize) -> Result<Self> {
            let layout = TypeLayout::for_type::<T>();
            Self::new_with_layout(device_id, len, &layout)
        }

        /// Allocates a zero-initialized pinned buffer after verifying `layout` matches `T`.
        pub fn new_with_layout(device_id: i32, len: usize, layout: &TypeLayout) -> Result<Self> {
            verify_layout_matches_type::<T>(layout)?;
            let _ = checked_byte_size::<T>(len)?;
            let ffi_layout = to_ffi_layout(layout)?;
            let mut raw: *mut CurustPinnedBuffer = ptr::null_mut();
            // SAFETY: `ffi_layout` and `raw` are valid for the duration of `curust_pinned_alloc`.
            let status = unsafe { curust_pinned_alloc(device_id, len, &ffi_layout, &mut raw) };
            check_status(ptr::null_mut(), status)?;
            if raw.is_null() {
                return Err(CuRustError::FfiError {
                    code: -1,
                    message: "curust_pinned_alloc returned null buffer".to_owned(),
                });
            }
            Ok(Self {
                raw,
                len,
                device_id,
                dtype: layout.dtype,
                _marker: PhantomData,
            })
        }

        /// Returns the number of elements in the buffer.
        pub fn len(&self) -> usize {
            self.len
        }

        /// Returns `true` if the buffer contains zero elements.
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        /// Returns the CUDA device ID associated with this pinned allocation.
        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        /// Returns the [`DType`] tag of the stored elements.
        pub fn dtype(&self) -> DType {
            self.dtype
        }

        /// Borrows the pinned memory as an immutable slice.
        pub fn as_slice(&self) -> &[T] {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: `self.raw` is non-null, allocated with `cudaHostAlloc`, zero-initialized,
            // and uniquely owned by `self`.
            let ptr = unsafe { curust_pinned_data_const(self.raw) }.cast::<T>();
            debug_assert!(!ptr.is_null());
            // SAFETY: `ptr` is valid for `self.len` initialized elements of `T` (which is `Pod`).
            unsafe { slice::from_raw_parts(ptr, self.len) }
        }

        /// Borrows the pinned memory as a mutable slice.
        pub fn as_mut_slice(&mut self) -> &mut [T] {
            if self.len == 0 {
                return &mut [];
            }
            // SAFETY: `self.raw` is non-null, allocated with `cudaHostAlloc`, zero-initialized,
            // and exclusively borrowed via `&mut self`.
            let ptr = unsafe { curust_pinned_data(self.raw) }.cast::<T>();
            debug_assert!(!ptr.is_null());
            // SAFETY: `ptr` is valid for `self.len` initialized elements of `T` with exclusive access.
            unsafe { slice::from_raw_parts_mut(ptr, self.len) }
        }

        /// Allocates a pinned buffer on device `0` initialized from `src`.
        pub fn from_slice(src: &[T]) -> Result<Self> {
            Self::from_slice_on_device(0, src)
        }

        /// Allocates a pinned buffer on `device_id` initialized from `src`.
        pub fn from_slice_on_device(device_id: i32, src: &[T]) -> Result<Self> {
            let mut buf = Self::new_on_device(device_id, src.len())?;
            buf.copy_from_slice(src)?;
            Ok(buf)
        }

        /// Copies `src` into this pinned buffer (requires matching length).
        pub fn copy_from_slice(&mut self, src: &[T]) -> Result<()> {
            if src.len() != self.len {
                return Err(CuRustError::LengthMismatch {
                    expected: self.len,
                    actual: src.len(),
                });
            }
            self.as_mut_slice().copy_from_slice(src);
            Ok(())
        }

        /// Copies pinned buffer contents into a newly allocated `Vec<T>`.
        pub fn to_vec(&self) -> Vec<T> {
            self.as_slice().to_vec()
        }

        /// Returns the size in bytes of a single element `T`.
        pub fn elem_size(&self) -> usize {
            size_of::<T>()
        }

        /// Returns the total byte capacity of the pinned buffer.
        pub fn byte_len(&self) -> usize {
            self.len * size_of::<T>()
        }
    }

    impl<T: DeviceCopy> std::ops::Deref for PinnedBuffer<T> {
        type Target = [T];

        fn deref(&self) -> &Self::Target {
            self.as_slice()
        }
    }

    impl<T: DeviceCopy> std::ops::DerefMut for PinnedBuffer<T> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.as_mut_slice()
        }
    }

    impl<T: DeviceCopy> Drop for PinnedBuffer<T> {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `curust_pinned_alloc` and is freed once.
                unsafe { curust_pinned_free(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Owns a non-blocking CUDA stream created with `cudaStreamNonBlocking`.
    pub struct CudaStream {
        raw: *mut CurustStream,
        device_id: i32,
    }

    // SAFETY: Unique ownership (`!Copy`, `!Clone`); all bridge calls bind `device_id`.
    unsafe impl Send for CudaStream {}

    impl CudaStream {
        /// Creates a new non-blocking stream on `device_id`.
        pub fn new(device_id: i32) -> Result<Self> {
            let mut raw: *mut CurustStream = ptr::null_mut();
            // SAFETY: `raw` is a valid out-pointer.
            let status = unsafe { curust_stream_create(device_id, &mut raw) };
            check_status(ptr::null_mut(), status)?;
            if raw.is_null() {
                return Err(CuRustError::FfiError {
                    code: -1,
                    message: "curust_stream_create returned null stream".to_owned(),
                });
            }
            Ok(Self { raw, device_id })
        }

        /// Returns the device ID bound to this stream.
        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        /// Blocks until all work submitted to this stream completes.
        pub fn synchronize(&mut self) -> Result<()> {
            // SAFETY: `self.raw` is a valid live `CurustStream`.
            let status = unsafe { curust_stream_synchronize(self.raw) };
            check_stream_status(self.raw, status)
        }

        /// Returns `true` if all prior work on this stream has completed.
        pub fn is_ready(&mut self) -> Result<bool> {
            let mut ready: i32 = 0;
            // SAFETY: `self.raw` is live and `ready` is a valid out-pointer.
            let status = unsafe { curust_stream_query(self.raw, &mut ready) };
            check_stream_status(self.raw, status)?;
            Ok(ready != 0)
        }

        /// Orders subsequent work on this stream after `event`.
        pub fn wait_event(&mut self, event: &CudaEvent) -> Result<()> {
            validate_device_match(self.device_id, event.device_id(), "event")?;
            // SAFETY: `self.raw` and `event.raw` are live handles on the same device.
            let status = unsafe { curust_stream_wait_event(self.raw, event.raw) };
            check_stream_status(self.raw, status)
        }

        /// Clears the per-stream error string.
        pub fn clear_error(&mut self) {
            // SAFETY: `self.raw` is a live `CurustStream`.
            unsafe { curust_stream_clear_error(self.raw) };
        }

        /// Copies a typed host slice into `dst` on this stream, synchronizing only this stream.
        pub fn copy_from_host_typed<T: DeviceCopy>(
            &mut self,
            dst: &mut DeviceBuffer<T>,
            src: &[T],
        ) -> Result<()> {
            validate_device_match(self.device_id, dst.device_id(), "dst")?;
            let _ = checked_byte_size::<T>(src.len())?;
            if src.len() > dst.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: dst.len(),
                    actual: src.len(),
                });
            }
            let layout = TypeLayout::for_type::<T>();
            let ffi_layout = to_ffi_layout(&layout)?;
            let src_ptr = src.as_ptr().cast::<c_void>();
            // SAFETY: `self.raw`, `dst.raw`, `src_ptr`, and `ffi_layout` are valid; the bridge
            // synchronizes only this stream before returning.
            let status = unsafe {
                curust_stream_copy_from_host_bytes(
                    self.raw,
                    dst.raw,
                    src_ptr,
                    src.len(),
                    &ffi_layout,
                )
            };
            check_stream_status(self.raw, status)
        }

        /// Copies `src` into a typed host slice on this stream, synchronizing only this stream.
        pub fn copy_to_host_typed<T: DeviceCopy>(
            &mut self,
            src: &DeviceBuffer<T>,
            dst: &mut [T],
        ) -> Result<()> {
            validate_device_match(self.device_id, src.device_id(), "src")?;
            let _ = checked_byte_size::<T>(dst.len())?;
            if dst.len() > src.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: src.len(),
                    actual: dst.len(),
                });
            }
            let layout = TypeLayout::for_type::<T>();
            let ffi_layout = to_ffi_layout(&layout)?;
            let dst_ptr = dst.as_mut_ptr().cast::<c_void>();
            // SAFETY: `self.raw`, `src.raw`, `dst_ptr`, and `ffi_layout` are valid; the bridge
            // synchronizes only this stream before returning.
            let status = unsafe {
                curust_stream_copy_to_host_bytes(self.raw, src.raw, dst_ptr, dst.len(), &ffi_layout)
            };
            check_stream_status(self.raw, status)
        }

        /// Launches typed AXPY on this stream for `len` elements (allowing oversized pooled buffers).
        pub fn launch_axpy_typed<T: NumericElement>(
            &mut self,
            alpha: T,
            x: &DeviceBuffer<T>,
            y: &mut DeviceBuffer<T>,
            len: usize,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, x.device_id(), "x")?;
            validate_device_match(self.device_id, y.device_id(), "y")?;
            if len > x.len() || len > y.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: x.len().min(y.len()),
                    actual: len,
                });
            }
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: handles are valid on `self.device_id` with matching dtype `T`.
            let status = unsafe {
                curust_stream_launch_axpy_typed(
                    self.raw,
                    to_ffi_scalar(alpha),
                    x.raw,
                    y.raw,
                    len,
                    ffi_cfg,
                )
            };
            check_stream_status(self.raw, status)
        }

        /// Launches typed vector add on this stream for `len` elements (allowing pooled buffers).
        pub fn launch_vector_add_typed<T: NumericElement>(
            &mut self,
            a: &DeviceBuffer<T>,
            b: &DeviceBuffer<T>,
            out: &mut DeviceBuffer<T>,
            len: usize,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, a.device_id(), "a")?;
            validate_device_match(self.device_id, b.device_id(), "b")?;
            validate_device_match(self.device_id, out.device_id(), "out")?;
            if len > a.len() || len > b.len() || len > out.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: a.len().min(b.len()).min(out.len()),
                    actual: len,
                });
            }
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: handles are valid on `self.device_id` with matching dtype `T`.
            let status = unsafe {
                curust_stream_launch_vector_add_typed(self.raw, a.raw, b.raw, out.raw, len, ffi_cfg)
            };
            check_stream_status(self.raw, status)
        }

        /// Launches strided tensor AXPY on this stream.
        pub fn launch_tensor_axpy<T: NumericElement>(
            &mut self,
            alpha: T,
            x: &DeviceBuffer<T>,
            x_layout: &TensorLayout,
            y: &mut DeviceBuffer<T>,
            y_layout: &TensorLayout,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, x.device_id(), "x")?;
            validate_device_match(self.device_id, y.device_id(), "y")?;
            x_layout.validate_same_shape(y_layout)?;
            let x_desc = to_ffi_strided_desc::<T>(x_layout)?;
            let y_desc = to_ffi_strided_desc::<T>(y_layout)?;
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: handles and stack-allocated descriptors remain valid for the call.
            let status = unsafe {
                curust_stream_launch_tensor_axpy(
                    self.raw,
                    to_ffi_scalar(alpha),
                    x.raw,
                    &x_desc,
                    y.raw,
                    &y_desc,
                    ffi_cfg,
                )
            };
            check_stream_status(self.raw, status)
        }

        /// Launches strided tensor addition on this stream.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_tensor_add<T: NumericElement>(
            &mut self,
            a: &DeviceBuffer<T>,
            a_layout: &TensorLayout,
            b: &DeviceBuffer<T>,
            b_layout: &TensorLayout,
            out: &mut DeviceBuffer<T>,
            out_layout: &TensorLayout,
            config: LaunchConfig,
        ) -> Result<()> {
            validate_launch_config(config)?;
            validate_device_match(self.device_id, a.device_id(), "a")?;
            validate_device_match(self.device_id, b.device_id(), "b")?;
            validate_device_match(self.device_id, out.device_id(), "out")?;
            a_layout.validate_same_shape(b_layout)?;
            a_layout.validate_same_shape(out_layout)?;
            let a_desc = to_ffi_strided_desc::<T>(a_layout)?;
            let b_desc = to_ffi_strided_desc::<T>(b_layout)?;
            let out_desc = to_ffi_strided_desc::<T>(out_layout)?;
            let ffi_cfg = CurustLaunchConfig {
                block_size: config.block_size,
                grid_size: config.grid_size,
            };
            // SAFETY: handles and stack-allocated descriptors remain valid for the call.
            let status = unsafe {
                curust_stream_launch_tensor_add(
                    self.raw, a.raw, &a_desc, b.raw, &b_desc, out.raw, &out_desc, ffi_cfg,
                )
            };
            check_stream_status(self.raw, status)
        }

        /// Submits an async pinned host-to-device copy for the full buffer length,
        /// moving both buffers into [`PendingTransfer`].
        pub fn copy_h2d_async<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if src.len() != dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: dst.len(),
                        actual: src.len(),
                    },
                    host: src,
                    device: dst,
                });
            }
            let len = src.len();
            self.copy_h2d_async_len(src, dst, len)
        }

        /// Submits an async pinned host-to-device copy of `len` elements.
        pub fn copy_h2d_async_len<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
            len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if let Err(error) = validate_device_match(self.device_id, src.device_id(), "src")
                .and_then(|_| validate_device_match(self.device_id, dst.device_id(), "dst"))
                .and_then(|_| checked_byte_size::<T>(len).map(|_| ()))
            {
                return Err(TransferError {
                    error,
                    host: src,
                    device: dst,
                });
            }
            if len > src.len() || len > dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: src.len().min(dst.len()),
                        actual: len,
                    },
                    host: src,
                    device: dst,
                });
            }
            let done = match CudaEvent::new(self.device_id, false) {
                Ok(ev) => ev,
                Err(error) => {
                    return Err(TransferError {
                        error,
                        host: src,
                        device: dst,
                    });
                }
            };
            // SAFETY: `self.raw`, `src.raw`, `dst.raw`, and `done.raw` are live handles on
            // `self.device_id`; ownership moves into `PendingTransfer` until `done` completes.
            let status =
                unsafe { curust_stream_copy_h2d_async(self.raw, src.raw, dst.raw, len, done.raw) };
            if let Err(error) = check_stream_status(self.raw, status) {
                return Err(TransferError {
                    error,
                    host: src,
                    device: dst,
                });
            }
            Ok(PendingTransfer {
                host: Some(src),
                device: Some(dst),
                done: Some(done),
                direction: TransferDirection::HostToDevice,
                len,
                device_id: self.device_id,
            })
        }

        /// Submits an async device-to-pinned-host copy for the full buffer length,
        /// moving both buffers into [`PendingTransfer`].
        pub fn copy_d2h_async<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if src.len() != dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: src.len(),
                        actual: dst.len(),
                    },
                    host: dst,
                    device: src,
                });
            }
            let len = src.len();
            self.copy_d2h_async_len(src, dst, len)
        }

        /// Submits an async device-to-pinned-host copy of `len` elements.
        pub fn copy_d2h_async_len<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
            len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            if let Err(error) = validate_device_match(self.device_id, src.device_id(), "src")
                .and_then(|_| validate_device_match(self.device_id, dst.device_id(), "dst"))
                .and_then(|_| checked_byte_size::<T>(len).map(|_| ()))
            {
                return Err(TransferError {
                    error,
                    host: dst,
                    device: src,
                });
            }
            if len > src.len() || len > dst.len() {
                return Err(TransferError {
                    error: CuRustError::LengthMismatch {
                        expected: src.len().min(dst.len()),
                        actual: len,
                    },
                    host: dst,
                    device: src,
                });
            }
            let done = match CudaEvent::new(self.device_id, false) {
                Ok(ev) => ev,
                Err(error) => {
                    return Err(TransferError {
                        error,
                        host: dst,
                        device: src,
                    });
                }
            };
            // SAFETY: `self.raw`, `src.raw`, `dst.raw`, and `done.raw` are live handles on
            // `self.device_id`; ownership moves into `PendingTransfer` until `done` completes.
            let status =
                unsafe { curust_stream_copy_d2h_async(self.raw, src.raw, dst.raw, len, done.raw) };
            if let Err(error) = check_stream_status(self.raw, status) {
                return Err(TransferError {
                    error,
                    host: dst,
                    device: src,
                });
            }
            Ok(PendingTransfer {
                host: Some(dst),
                device: Some(src),
                done: Some(done),
                direction: TransferDirection::DeviceToHost,
                len,
                device_id: self.device_id,
            })
        }
    }

    /// Owns an in-flight asynchronous H2D or D2H transfer and both participating buffers.
    ///
    /// Neither buffer can be read, written, dropped, or reused until [`Self::wait`] returns
    /// them after synchronizing the completion event. Dropping a `PendingTransfer`
    /// synchronizes the event before releasing the buffers. `std::mem::forget` leaks both
    /// buffers instead of causing a use-after-free.
    pub struct PendingTransfer<T: DeviceCopy> {
        host: Option<PinnedBuffer<T>>,
        device: Option<DeviceBuffer<T>>,
        done: Option<CudaEvent>,
        direction: TransferDirection,
        len: usize,
        device_id: i32,
    }

    // SAFETY: All owned handles (`PinnedBuffer`, `DeviceBuffer`, `CudaEvent`) are `Send`.
    unsafe impl<T: DeviceCopy> Send for PendingTransfer<T> {}

    impl<T: DeviceCopy> PendingTransfer<T> {
        pub fn direction(&self) -> TransferDirection {
            self.direction
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn is_ready(&mut self) -> Result<bool> {
            match self.done.as_mut() {
                Some(ev) => ev.is_ready(),
                None => Ok(true),
            }
        }

        /// Enqueues a GPU-side dependency on `stream` waiting for this transfer's completion.
        pub fn record_wait_on(&self, stream: &mut CudaStream) -> Result<()> {
            match self.done.as_ref() {
                Some(ev) => stream.wait_event(ev),
                None => Ok(()),
            }
        }

        /// Blocks until the transfer completes and returns `(host_buffer, device_buffer)`.
        pub fn wait(mut self) -> Result<(PinnedBuffer<T>, DeviceBuffer<T>)> {
            if let Some(mut ev) = self.done.take() {
                ev.synchronize()?;
            }
            let host = self.host.take().ok_or_else(|| CuRustError::FfiError {
                code: -1,
                message: "PendingTransfer missing host buffer".to_owned(),
            })?;
            let device = self.device.take().ok_or_else(|| CuRustError::FfiError {
                code: -1,
                message: "PendingTransfer missing device buffer".to_owned(),
            })?;
            Ok((host, device))
        }
    }

    impl<T: DeviceCopy> Drop for PendingTransfer<T> {
        fn drop(&mut self) {
            if self.host.is_some() || self.device.is_some() {
                if let Some(mut ev) = self.done.take() {
                    let _ = ev.synchronize();
                }
            }
            // Drop buffers strictly after synchronizing completion event.
            drop(self.host.take());
            drop(self.device.take());
        }
    }

    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was created by `curust_stream_create` and is destroyed once.
                unsafe { curust_stream_destroy(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Owns a CUDA event for cross-stream ordering and optional timing.
    pub struct CudaEvent {
        raw: *mut CurustEvent,
        device_id: i32,
        timing_enabled: bool,
    }

    // SAFETY: Unique ownership (`!Copy`, `!Clone`); all bridge calls bind `device_id`.
    unsafe impl Send for CudaEvent {}

    impl CudaEvent {
        /// Creates a CUDA event on `device_id`.
        pub fn new(device_id: i32, enable_timing: bool) -> Result<Self> {
            let mut raw: *mut CurustEvent = ptr::null_mut();
            // SAFETY: `raw` is a valid out-pointer.
            let status =
                unsafe { curust_event_create(device_id, i32::from(enable_timing), &mut raw) };
            check_status(ptr::null_mut(), status)?;
            if raw.is_null() {
                return Err(CuRustError::FfiError {
                    code: -1,
                    message: "curust_event_create returned null event".to_owned(),
                });
            }
            Ok(Self {
                raw,
                device_id,
                timing_enabled: enable_timing,
            })
        }

        /// Returns the device ID bound to this event.
        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        /// Returns `true` if event timing is enabled.
        pub fn timing_enabled(&self) -> bool {
            self.timing_enabled
        }

        /// Records this event after all prior work submitted to `stream`.
        pub fn record(&mut self, stream: &mut CudaStream) -> Result<()> {
            validate_device_match(self.device_id, stream.device_id(), "stream")?;
            // SAFETY: `self.raw` and `stream.raw` are live handles on the same device.
            let status = unsafe { curust_event_record(self.raw, stream.raw) };
            check_stream_status(stream.raw, status)
        }

        /// Blocks until this event has completed.
        pub fn synchronize(&mut self) -> Result<()> {
            // SAFETY: `self.raw` is a live `CurustEvent`.
            let status = unsafe { curust_event_synchronize(self.raw) };
            check_status(ptr::null_mut(), status)
        }

        /// Returns `true` if this event has completed.
        pub fn is_ready(&mut self) -> Result<bool> {
            let mut ready: i32 = 0;
            // SAFETY: `self.raw` is live and `ready` is a valid out-pointer.
            let status = unsafe { curust_event_query(self.raw, &mut ready) };
            check_status(ptr::null_mut(), status)?;
            Ok(ready != 0)
        }

        /// Computes elapsed milliseconds between `self` (start) and `end`.
        pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
            validate_device_match(self.device_id, end.device_id(), "end")?;
            if !self.timing_enabled || !end.timing_enabled {
                return Err(CuRustError::InvalidInput(
                    "elapsed_ms requires timing_enabled=true on both events".to_owned(),
                ));
            }
            let mut ms: f32 = 0.0;
            // SAFETY: `self.raw`, `end.raw`, and `ms` are valid.
            let status = unsafe { curust_event_elapsed_ms(self.raw, end.raw, &mut ms) };
            check_status(ptr::null_mut(), status)?;
            Ok(ms)
        }
    }

    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was created by `curust_event_create` and is destroyed once.
                unsafe { curust_event_destroy(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Pairs a [`DeviceBuffer<T>`] with a completion [`CudaEvent`] recorded on a producer stream
    /// so another stream can safely wait on the event before reading or mutating the buffer.
    pub struct EventGuardedBuffer<T: DeviceCopy> {
        buffer: DeviceBuffer<T>,
        ready_event: CudaEvent,
    }

    impl<T: DeviceCopy> EventGuardedBuffer<T> {
        /// Records `ready_event` on `producer` and wraps `buffer` for cross-stream handoff.
        pub fn from_stream(producer: &mut CudaStream, buffer: DeviceBuffer<T>) -> Result<Self> {
            validate_device_match(producer.device_id(), buffer.device_id(), "buffer")?;
            let mut ready_event = CudaEvent::new(producer.device_id(), false)?;
            ready_event.record(producer)?;
            Ok(Self {
                buffer,
                ready_event,
            })
        }

        /// Orders `consumer` after the producer's event and returns ownership of the buffer.
        pub fn into_buffer_on(self, consumer: &mut CudaStream) -> Result<DeviceBuffer<T>> {
            consumer.wait_event(&self.ready_event)?;
            Ok(self.buffer)
        }

        /// Synchronizes the host on the producer event and returns ownership of the buffer.
        pub fn wait(mut self) -> Result<DeviceBuffer<T>> {
            self.ready_event.synchronize()?;
            Ok(self.buffer)
        }
    }

    /// Fixed-size pool of non-blocking CUDA streams with lease/return lifecycle.
    pub struct StreamPool {
        device_id: i32,
        inner: ResourcePool<CudaStream>,
    }

    impl StreamPool {
        /// Creates a new stream pool on `device_id`.
        pub fn new(device_id: i32, config: StreamPoolConfig) -> Result<Self> {
            config.validate()?;
            let inner = ResourcePool::new(
                config.pool_size,
                Box::new(move || CudaStream::new(device_id)),
            )?;
            Ok(Self { device_id, inner })
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn stats(&self) -> StreamPoolStats {
            self.inner.stats()
        }

        /// Acquires an exclusive stream lease, blocking only on pool bookkeeping when busy.
        pub fn acquire(&self) -> Result<StreamLease<'_>> {
            Ok(StreamLease {
                lease: self.inner.acquire()?,
            })
        }

        /// Attempts to acquire a stream lease without blocking.
        pub fn try_acquire(&self) -> Result<Option<StreamLease<'_>>> {
            Ok(self.inner.try_acquire()?.map(|lease| StreamLease { lease }))
        }
    }

    /// Exclusive RAII lease for a pooled [`CudaStream`].
    ///
    /// Automatically marks itself poisoned if a CUDA runtime error occurs; on drop,
    /// poisoned streams are destroyed and replaced outside the pool mutex.
    pub struct StreamLease<'a> {
        lease: PoolLease<'a, CudaStream>,
    }

    impl StreamLease<'_> {
        pub fn is_poisoned(&self) -> bool {
            self.lease.is_poisoned()
        }

        pub fn mark_poisoned(&mut self) {
            self.lease.mark_poisoned();
        }

        pub fn device_id(&self) -> i32 {
            self.lease.device_id()
        }

        fn ensure_healthy(&self) -> Result<()> {
            if self.lease.is_poisoned() {
                return Err(CuRustError::CudaRuntime(
                    "stream lease is poisoned after a prior CUDA error".to_owned(),
                ));
            }
            Ok(())
        }

        fn track<R>(&mut self, res: Result<R>) -> Result<R> {
            if matches!(res, Err(CuRustError::CudaRuntime(_))) {
                self.lease.mark_poisoned();
            }
            res
        }

        pub fn synchronize(&mut self) -> Result<()> {
            self.ensure_healthy()?;
            let r = self.lease.synchronize();
            self.track(r)
        }

        pub fn wait_event(&mut self, event: &CudaEvent) -> Result<()> {
            self.ensure_healthy()?;
            let r = self.lease.wait_event(event);
            self.track(r)
        }

        pub fn record_event(&mut self, enable_timing: bool) -> Result<CudaEvent> {
            self.ensure_healthy()?;
            let mut ev = CudaEvent::new(self.device_id(), enable_timing)?;
            let r = ev.record(&mut self.lease);
            self.track(r)?;
            Ok(ev)
        }

        /// Records an event on this stream guarding `buffer` for safe cross-stream handoff.
        pub fn handoff<T: DeviceCopy>(
            &mut self,
            buffer: DeviceBuffer<T>,
        ) -> Result<EventGuardedBuffer<T>> {
            self.ensure_healthy()?;
            let r = EventGuardedBuffer::from_stream(&mut self.lease, buffer);
            self.track(r)
        }

        /// Orders this stream after the producer event guarding `guarded` and takes the buffer.
        pub fn receive<T: DeviceCopy>(
            &mut self,
            guarded: EventGuardedBuffer<T>,
        ) -> Result<DeviceBuffer<T>> {
            self.ensure_healthy()?;
            let r = guarded.into_buffer_on(&mut self.lease);
            self.track(r)
        }

        pub fn copy_from_host_typed<T: DeviceCopy>(
            &mut self,
            dst: &mut DeviceBuffer<T>,
            src: &[T],
        ) -> Result<()> {
            self.ensure_healthy()?;
            let r = self.lease.copy_from_host_typed(dst, src);
            self.track(r)
        }

        pub fn copy_to_host_typed<T: DeviceCopy>(
            &mut self,
            src: &DeviceBuffer<T>,
            dst: &mut [T],
        ) -> Result<()> {
            self.ensure_healthy()?;
            let r = self.lease.copy_to_host_typed(src, dst);
            self.track(r)
        }

        pub fn launch_axpy_typed<T: NumericElement>(
            &mut self,
            alpha: T,
            x: &DeviceBuffer<T>,
            y: &mut DeviceBuffer<T>,
            len: usize,
            config: LaunchConfig,
        ) -> Result<()> {
            self.ensure_healthy()?;
            let r = self.lease.launch_axpy_typed(alpha, x, y, len, config);
            self.track(r)
        }

        pub fn launch_vector_add_typed<T: NumericElement>(
            &mut self,
            a: &DeviceBuffer<T>,
            b: &DeviceBuffer<T>,
            out: &mut DeviceBuffer<T>,
            len: usize,
            config: LaunchConfig,
        ) -> Result<()> {
            self.ensure_healthy()?;
            let r = self.lease.launch_vector_add_typed(a, b, out, len, config);
            self.track(r)
        }

        pub fn launch_tensor_axpy<T: NumericElement>(
            &mut self,
            alpha: T,
            x: &DeviceBuffer<T>,
            x_layout: &TensorLayout,
            y: &mut DeviceBuffer<T>,
            y_layout: &TensorLayout,
            config: LaunchConfig,
        ) -> Result<()> {
            self.ensure_healthy()?;
            let r = self
                .lease
                .launch_tensor_axpy(alpha, x, x_layout, y, y_layout, config);
            self.track(r)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_tensor_add_mut<T: NumericElement>(
            &mut self,
            a: &DeviceBuffer<T>,
            a_layout: &TensorLayout,
            b: &DeviceBuffer<T>,
            b_layout: &TensorLayout,
            out: &mut DeviceBuffer<T>,
            out_layout: &TensorLayout,
            config: LaunchConfig,
        ) -> Result<()> {
            self.ensure_healthy()?;
            let r = self
                .lease
                .launch_tensor_add(a, a_layout, b, b_layout, out, out_layout, config);
            self.track(r)
        }
    }

    struct RawPooledBuffer {
        raw: *mut CurustDeviceBuffer,
    }

    // SAFETY: Unique ownership of opaque buffer handle; freed with `curust_buffer_free`.
    unsafe impl Send for RawPooledBuffer {}

    impl Drop for RawPooledBuffer {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `curust_device_buffer_alloc` and freed once.
                unsafe { curust_buffer_free(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Reusable bucketed device buffer pool preventing per-operation `cudaMalloc`/`cudaFree`.
    pub struct DeviceBufferPool {
        device_id: i32,
        inner: BucketedBufferPool<RawPooledBuffer>,
    }

    impl DeviceBufferPool {
        pub fn new(device_id: i32, max_cached_buffers_per_bucket: usize) -> Self {
            Self {
                device_id,
                inner: BucketedBufferPool::new(max_cached_buffers_per_bucket),
            }
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn stats(&self) -> BufferPoolStats {
            self.inner.stats()
        }

        pub fn clear(&self) {
            self.inner.clear();
        }

        /// Acquires a reusable buffer with capacity `>= min_len` elements of `T`.
        pub fn acquire<T: DeviceCopy>(&self, min_len: usize) -> Result<PooledDeviceBuffer<'_, T>> {
            let key = BufferBucketKey::for_request(DType::Custom, size_of::<T>(), min_len);
            // Match exact dtype tag so legacy/typed checks always agree.
            let dtype = curust_core::dtype_of::<T>();
            let typed_key = BufferBucketKey { dtype, ..key };
            let buf = if let Some(cached) = self.inner.try_take(typed_key) {
                let raw_ptr = cached.raw;
                std::mem::forget(cached);
                DeviceBuffer {
                    raw: raw_ptr,
                    len: typed_key.bucket_len,
                    device_id: self.device_id,
                    dtype,
                    _marker: PhantomData,
                }
            } else {
                DeviceBuffer::<T>::new_on_device(self.device_id, typed_key.bucket_len)?
            };
            Ok(PooledDeviceBuffer {
                pool: self,
                key: typed_key,
                buffer: Some(buf),
                reusable: true,
            })
        }
    }

    /// RAII handle returning a [`DeviceBuffer<T>`] to its [`DeviceBufferPool`] on drop
    /// (zero `cudaFree` in steady state). Mark tainted to discard instead of recycling.
    pub struct PooledDeviceBuffer<'a, T: DeviceCopy> {
        pool: &'a DeviceBufferPool,
        key: BufferBucketKey,
        buffer: Option<DeviceBuffer<T>>,
        reusable: bool,
    }

    impl<T: DeviceCopy> PooledDeviceBuffer<'_, T> {
        pub fn mark_tainted(&mut self) {
            self.reusable = false;
        }
    }

    impl<T: DeviceCopy> std::ops::Deref for PooledDeviceBuffer<'_, T> {
        type Target = DeviceBuffer<T>;

        fn deref(&self) -> &Self::Target {
            self.buffer
                .as_ref()
                .expect("PooledDeviceBuffer present until Drop")
        }
    }

    impl<T: DeviceCopy> std::ops::DerefMut for PooledDeviceBuffer<'_, T> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.buffer
                .as_mut()
                .expect("PooledDeviceBuffer present until Drop")
        }
    }

    impl<T: DeviceCopy> Drop for PooledDeviceBuffer<'_, T> {
        fn drop(&mut self) {
            if let Some(mut buf) = self.buffer.take() {
                if self.reusable && !buf.raw.is_null() {
                    let raw = buf.raw;
                    buf.raw = ptr::null_mut();
                    drop(buf);
                    self.pool.inner.put_back(self.key, RawPooledBuffer { raw });
                }
                // Otherwise `buf` drops normally and frees its allocation outside the pool mutex.
            }
        }
    }

    /// High-level CUDA backend implementing `ComputeBackend` using a concurrent
    /// non-blocking stream pool and reusable device buffer pool (no global lock during execution).
    pub struct CudaBackend {
        stream_pool: StreamPool,
        buffer_pool: DeviceBufferPool,
        legacy_ctx: Mutex<CudaContext>,
        capabilities: BackendCapabilities,
        launch_config: LaunchConfig,
    }

    impl CudaBackend {
        /// Initializes the CUDA backend on the specified device with default launch and pool config.
        pub fn new(device_id: i32) -> Result<Self> {
            Self::with_pool_config(
                device_id,
                LaunchConfig::default(),
                StreamPoolConfig::default(),
            )
        }

        /// Initializes the CUDA backend with an explicit `LaunchConfig` and default pool config.
        pub fn with_launch_config(device_id: i32, launch_config: LaunchConfig) -> Result<Self> {
            Self::with_pool_config(device_id, launch_config, StreamPoolConfig::default())
        }

        /// Initializes the CUDA backend with explicit launch and stream/buffer pool configs.
        pub fn with_pool_config(
            device_id: i32,
            launch_config: LaunchConfig,
            pool_config: StreamPoolConfig,
        ) -> Result<Self> {
            validate_launch_config(launch_config)?;
            pool_config.validate()?;
            let (count, info) = raw_device_info(device_id)?;
            if info.max_threads_per_block > 0 && info.max_grid_dim_x > 0 {
                validate_launch_config_for_device(
                    launch_config,
                    DeviceLaunchLimits {
                        max_threads_per_block: info.max_threads_per_block as u32,
                        max_grid_size_x: info.max_grid_dim_x as u32,
                    },
                )?;
            } else if info.max_threads_per_block > 0 {
                validate_launch_config_for_device(
                    launch_config,
                    DeviceLaunchLimits {
                        max_threads_per_block: info.max_threads_per_block as u32,
                        max_grid_size_x: MAX_GRID_SIZE_X,
                    },
                )?;
            }
            let capabilities = BackendCapabilities {
                kind: BackendKind::Cuda,
                available: true,
                device_name: info.name_string(),
                device_count: count,
                compute_capability: Some((info.compute_major, info.compute_minor)),
                total_memory_bytes: Some(info.total_global_mem_bytes),
                max_threads_per_block: Some(info.max_threads_per_block),
            };
            let stream_pool = StreamPool::new(device_id, pool_config)?;
            let buffer_pool =
                DeviceBufferPool::new(device_id, pool_config.max_cached_buffers_per_bucket);
            let ctx = CudaContext::new(device_id)?;
            Ok(Self {
                stream_pool,
                buffer_pool,
                legacy_ctx: Mutex::new(ctx),
                capabilities,
                launch_config,
            })
        }

        /// Returns a reference to the concurrent non-blocking [`StreamPool`].
        pub fn stream_pool(&self) -> &StreamPool {
            &self.stream_pool
        }

        /// Returns a reference to the reusable [`DeviceBufferPool`].
        pub fn buffer_pool(&self) -> &DeviceBufferPool {
            &self.buffer_pool
        }

        /// Leases a stream from the backend's pool (no lock held during GPU execution).
        pub fn lease_stream(&self) -> Result<StreamLease<'_>> {
            self.stream_pool.acquire()
        }

        /// Provides exclusive access to the legacy `CudaContext` for separated
        /// allocation, transfer, kernel launch, and synchronization measurements.
        pub fn with_context<F, R>(&self, f: F) -> Result<R>
        where
            F: FnOnce(&mut CudaContext) -> Result<R>,
        {
            let mut guard = self
                .legacy_ctx
                .lock()
                .map_err(|_| CuRustError::CudaRuntime("CUDA context mutex poisoned".to_owned()))?;
            f(&mut guard)
        }

        /// Executes typed AXPY (`y = alpha * x + y`) for any [`NumericElement`] on a pooled stream.
        pub fn axpy_typed<T: NumericElement>(&self, alpha: T, x: &[T], y: &mut [T]) -> Result<()> {
            if x.len() != y.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: x.len(),
                    actual: y.len(),
                });
            }
            if x.is_empty() {
                return Ok(());
            }
            let n = x.len();
            let mut stream = self.stream_pool.acquire()?;
            let mut d_x = self.buffer_pool.acquire::<T>(n)?;
            let mut d_y = self.buffer_pool.acquire::<T>(n)?;
            let res = (|| {
                stream.copy_from_host_typed(&mut d_x, x)?;
                stream.copy_from_host_typed(&mut d_y, y)?;
                stream.launch_axpy_typed(alpha, &d_x, &mut d_y, n, self.launch_config)?;
                stream.copy_to_host_typed(&d_y, y)?;
                Ok(())
            })();
            if res.is_err() && stream.is_poisoned() {
                d_x.mark_tainted();
                d_y.mark_tainted();
            }
            res
        }

        /// Executes typed vector add (`out = a + b`) for any [`NumericElement`] on a pooled stream.
        pub fn vector_add_typed<T: NumericElement>(
            &self,
            a: &[T],
            b: &[T],
            out: &mut [T],
        ) -> Result<()> {
            if a.len() != b.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: a.len(),
                    actual: b.len(),
                });
            }
            if a.len() != out.len() {
                return Err(CuRustError::LengthMismatch {
                    expected: a.len(),
                    actual: out.len(),
                });
            }
            if a.is_empty() {
                return Ok(());
            }
            let n = a.len();
            let mut stream = self.stream_pool.acquire()?;
            let mut d_a = self.buffer_pool.acquire::<T>(n)?;
            let mut d_b = self.buffer_pool.acquire::<T>(n)?;
            let mut d_out = self.buffer_pool.acquire::<T>(n)?;
            let res = (|| {
                stream.copy_from_host_typed(&mut d_a, a)?;
                stream.copy_from_host_typed(&mut d_b, b)?;
                stream.launch_vector_add_typed(&d_a, &d_b, &mut d_out, n, self.launch_config)?;
                stream.copy_to_host_typed(&d_out, out)?;
                Ok(())
            })();
            if res.is_err() && stream.is_poisoned() {
                d_a.mark_tainted();
                d_b.mark_tainted();
                d_out.mark_tainted();
            }
            res
        }

        /// Executes strided tensor AXPY (`y = alpha * x + y`) on a pooled stream.
        pub fn tensor_axpy<T: NumericElement>(
            &self,
            alpha: T,
            x: &TensorView<'_, T>,
            y: &mut TensorViewMut<'_, T>,
        ) -> Result<()> {
            x.layout().validate_same_shape(y.layout())?;
            if x.is_empty() {
                return Ok(());
            }
            let mut stream = self.stream_pool.acquire()?;
            let mut d_x = self.buffer_pool.acquire::<T>(x.data().len())?;
            let mut d_y = self.buffer_pool.acquire::<T>(y.data().len())?;
            let res = (|| {
                stream.copy_from_host_typed(&mut d_x, x.data())?;
                stream.copy_from_host_typed(&mut d_y, y.data())?;
                stream.launch_tensor_axpy(
                    alpha,
                    &d_x,
                    x.layout(),
                    &mut d_y,
                    y.layout(),
                    self.launch_config,
                )?;
                stream.copy_to_host_typed(&d_y, y.data_mut())?;
                Ok(())
            })();
            if res.is_err() && stream.is_poisoned() {
                d_x.mark_tainted();
                d_y.mark_tainted();
            }
            res
        }

        /// Executes strided tensor addition (`out = a + b`) on a pooled stream.
        pub fn tensor_add<T: NumericElement>(
            &self,
            a: &TensorView<'_, T>,
            b: &TensorView<'_, T>,
            out: &mut TensorViewMut<'_, T>,
        ) -> Result<()> {
            a.layout().validate_same_shape(b.layout())?;
            a.layout().validate_same_shape(out.layout())?;
            if a.is_empty() {
                return Ok(());
            }
            let mut stream = self.stream_pool.acquire()?;
            let mut d_a = self.buffer_pool.acquire::<T>(a.data().len())?;
            let mut d_b = self.buffer_pool.acquire::<T>(b.data().len())?;
            let mut d_out = self.buffer_pool.acquire::<T>(out.data().len())?;
            let res = (|| {
                stream.copy_from_host_typed(&mut d_a, a.data())?;
                stream.copy_from_host_typed(&mut d_b, b.data())?;
                stream.launch_tensor_add_mut(
                    &d_a,
                    a.layout(),
                    &d_b,
                    b.layout(),
                    &mut d_out,
                    out.layout(),
                    self.launch_config,
                )?;
                stream.copy_to_host_typed(&d_out, out.data_mut())?;
                Ok(())
            })();
            if res.is_err() && stream.is_poisoned() {
                d_a.mark_tainted();
                d_b.mark_tainted();
                d_out.mark_tainted();
            }
            res
        }
    }

    impl ComputeBackend for CudaBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Cuda
        }

        fn capabilities(&self) -> BackendCapabilities {
            self.capabilities.clone()
        }

        fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()> {
            self.axpy_typed(alpha, x, y)
        }

        fn vector_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
            self.vector_add_typed(a, b, out)
        }
    }
}

#[cfg(not(curust_has_native_bridge))]
mod stub_impl {
    use super::*;
    use std::marker::PhantomData;
    use std::mem::size_of;

    fn unavailable_err() -> CuRustError {
        CuRustError::BackendUnavailable {
            backend: "CUDA",
            reason: "CuRust was built without the native CUDA bridge (CUDA toolkit/CMake unavailable or disabled).".to_owned(),
        }
    }

    /// Validates a [`TypeLayout`] using core Rust rules when the native bridge is disabled.
    pub fn validate_type_layout_ffi(layout: &TypeLayout) -> Result<()> {
        validate_type_layout(layout)
    }

    pub fn is_cuda_available() -> bool {
        false
    }

    pub fn device_count() -> Result<usize> {
        Ok(0)
    }

    pub fn device_info(_device_id: i32) -> Result<BackendCapabilities> {
        Err(unavailable_err())
    }

    pub struct CudaDeviceBuffer {
        len: usize,
        device_id: i32,
    }

    impl CudaDeviceBuffer {
        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }
    }

    pub struct DeviceBuffer<T: DeviceCopy> {
        len: usize,
        device_id: i32,
        dtype: DType,
        _marker: PhantomData<T>,
    }

    impl<T: DeviceCopy> DeviceBuffer<T> {
        pub fn new_on_device(_device_id: i32, _len: usize) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn new_on_device_with_layout(
            _device_id: i32,
            _len: usize,
            _layout: &TypeLayout,
        ) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn dtype(&self) -> DType {
            self.dtype
        }

        pub fn elem_size(&self) -> usize {
            size_of::<T>()
        }

        pub fn byte_len(&self) -> usize {
            self.len * size_of::<T>()
        }
    }

    pub struct PinnedBuffer<T: DeviceCopy> {
        len: usize,
        device_id: i32,
        dtype: DType,
        _marker: PhantomData<T>,
    }

    impl<T: DeviceCopy> PinnedBuffer<T> {
        pub fn new(_len: usize) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn new_on_device(_device_id: i32, _len: usize) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn new_with_layout(_device_id: i32, _len: usize, _layout: &TypeLayout) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn dtype(&self) -> DType {
            self.dtype
        }

        pub fn as_slice(&self) -> &[T] {
            &[]
        }

        pub fn as_mut_slice(&mut self) -> &mut [T] {
            &mut []
        }

        pub fn from_slice(_src: &[T]) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn from_slice_on_device(_device_id: i32, _src: &[T]) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn copy_from_slice(&mut self, _src: &[T]) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn to_vec(&self) -> Vec<T> {
            Vec::new()
        }

        pub fn elem_size(&self) -> usize {
            size_of::<T>()
        }

        pub fn byte_len(&self) -> usize {
            self.len * size_of::<T>()
        }
    }

    impl<T: DeviceCopy> std::ops::Deref for PinnedBuffer<T> {
        type Target = [T];

        fn deref(&self) -> &Self::Target {
            self.as_slice()
        }
    }

    impl<T: DeviceCopy> std::ops::DerefMut for PinnedBuffer<T> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.as_mut_slice()
        }
    }

    /// CPU-only stub for [`PendingTransfer`].
    pub struct PendingTransfer<T: DeviceCopy> {
        direction: TransferDirection,
        len: usize,
        device_id: i32,
        _marker: PhantomData<(PinnedBuffer<T>, DeviceBuffer<T>)>,
    }

    impl<T: DeviceCopy> PendingTransfer<T> {
        pub fn direction(&self) -> TransferDirection {
            self.direction
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn is_ready(&mut self) -> Result<bool> {
            Err(unavailable_err())
        }

        pub fn record_wait_on(&self, _stream: &mut CudaStream) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn wait(self) -> Result<(PinnedBuffer<T>, DeviceBuffer<T>)> {
            Err(unavailable_err())
        }
    }

    impl<T: DeviceCopy> Drop for PendingTransfer<T> {
        fn drop(&mut self) {}
    }

    pub struct CudaStream {
        device_id: i32,
    }

    impl CudaStream {
        pub fn new(_device_id: i32) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn synchronize(&mut self) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn is_ready(&mut self) -> Result<bool> {
            Err(unavailable_err())
        }

        pub fn wait_event(&mut self, _event: &CudaEvent) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn copy_h2d_async<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: src,
                device: dst,
            })
        }

        pub fn copy_h2d_async_len<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
            _len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: src,
                device: dst,
            })
        }

        pub fn copy_d2h_async<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: dst,
                device: src,
            })
        }

        pub fn copy_d2h_async_len<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
            _len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: dst,
                device: src,
            })
        }

        pub fn copy_from_host_typed<T: DeviceCopy>(
            &mut self,
            _dst: &mut DeviceBuffer<T>,
            _src: &[T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn copy_to_host_typed<T: DeviceCopy>(
            &mut self,
            _src: &DeviceBuffer<T>,
            _dst: &mut [T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_axpy_typed<T: NumericElement>(
            &mut self,
            _alpha: T,
            _x: &DeviceBuffer<T>,
            _y: &mut DeviceBuffer<T>,
            _len: usize,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_vector_add_typed<T: NumericElement>(
            &mut self,
            _a: &DeviceBuffer<T>,
            _b: &DeviceBuffer<T>,
            _out: &mut DeviceBuffer<T>,
            _len: usize,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_tensor_axpy<T: NumericElement>(
            &mut self,
            _alpha: T,
            _x: &DeviceBuffer<T>,
            _x_layout: &TensorLayout,
            _y: &mut DeviceBuffer<T>,
            _y_layout: &TensorLayout,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_tensor_add<T: NumericElement>(
            &mut self,
            _a: &DeviceBuffer<T>,
            _a_layout: &TensorLayout,
            _b: &DeviceBuffer<T>,
            _b_layout: &TensorLayout,
            _out: &mut DeviceBuffer<T>,
            _out_layout: &TensorLayout,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }
    }

    pub struct CudaEvent {
        device_id: i32,
        timing_enabled: bool,
    }

    impl CudaEvent {
        pub fn new(_device_id: i32, _enable_timing: bool) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn device_id(&self) -> i32 {
            self.device_id
        }

        pub fn timing_enabled(&self) -> bool {
            self.timing_enabled
        }

        pub fn record(&mut self, _stream: &mut CudaStream) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn synchronize(&mut self) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn is_ready(&mut self) -> Result<bool> {
            Err(unavailable_err())
        }

        pub fn elapsed_ms(&self, _end: &CudaEvent) -> Result<f32> {
            Err(unavailable_err())
        }
    }

    pub struct CudaContext;

    impl CudaContext {
        pub fn new(_device_id: i32) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn synchronize(&mut self) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn device_id(&self) -> i32 {
            0
        }

        pub fn alloc_buffer(&mut self, _len: usize) -> Result<CudaDeviceBuffer> {
            Err(unavailable_err())
        }

        pub fn alloc_typed<T: DeviceCopy>(&mut self, _len: usize) -> Result<DeviceBuffer<T>> {
            Err(unavailable_err())
        }

        pub fn alloc_typed_with_layout<T: DeviceCopy>(
            &mut self,
            _len: usize,
            _layout: &TypeLayout,
        ) -> Result<DeviceBuffer<T>> {
            Err(unavailable_err())
        }

        pub fn copy_from_host(&mut self, _dst: &mut CudaDeviceBuffer, _src: &[f32]) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn copy_to_host(&mut self, _src: &CudaDeviceBuffer, _dst: &mut [f32]) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn copy_from_host_typed<T: DeviceCopy>(
            &mut self,
            _dst: &mut DeviceBuffer<T>,
            _src: &[T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn copy_to_host_typed<T: DeviceCopy>(
            &mut self,
            _src: &DeviceBuffer<T>,
            _dst: &mut [T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn create_stream(&self) -> Result<CudaStream> {
            Err(unavailable_err())
        }

        pub fn create_event(&self, _enable_timing: bool) -> Result<CudaEvent> {
            Err(unavailable_err())
        }

        pub fn copy_h2d_async<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: src,
                device: dst,
            })
        }

        pub fn copy_h2d_async_len<T: DeviceCopy>(
            &mut self,
            src: PinnedBuffer<T>,
            dst: DeviceBuffer<T>,
            _len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: src,
                device: dst,
            })
        }

        pub fn copy_d2h_async<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: dst,
                device: src,
            })
        }

        pub fn copy_d2h_async_len<T: DeviceCopy>(
            &mut self,
            src: DeviceBuffer<T>,
            dst: PinnedBuffer<T>,
            _len: usize,
        ) -> std::result::Result<PendingTransfer<T>, TransferError<T>> {
            Err(TransferError {
                error: unavailable_err(),
                host: dst,
                device: src,
            })
        }

        pub fn launch_axpy(
            &mut self,
            _alpha: f32,
            _x: &CudaDeviceBuffer,
            _y: &mut CudaDeviceBuffer,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_vector_add(
            &mut self,
            _a: &CudaDeviceBuffer,
            _b: &CudaDeviceBuffer,
            _out: &mut CudaDeviceBuffer,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_axpy_typed<T: NumericElement>(
            &mut self,
            _alpha: T,
            _x: &DeviceBuffer<T>,
            _y: &mut DeviceBuffer<T>,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_vector_add_typed<T: NumericElement>(
            &mut self,
            _a: &DeviceBuffer<T>,
            _b: &DeviceBuffer<T>,
            _out: &mut DeviceBuffer<T>,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_tensor_axpy<T: NumericElement>(
            &mut self,
            _alpha: T,
            _x: &DeviceBuffer<T>,
            _x_layout: &TensorLayout,
            _y: &mut DeviceBuffer<T>,
            _y_layout: &TensorLayout,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_tensor_add<T: NumericElement>(
            &mut self,
            _a: &DeviceBuffer<T>,
            _a_layout: &TensorLayout,
            _b: &DeviceBuffer<T>,
            _b_layout: &TensorLayout,
            _out: &mut DeviceBuffer<T>,
            _out_layout: &TensorLayout,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }
    }

    pub struct EventGuardedBuffer<T: DeviceCopy> {
        _marker: PhantomData<DeviceBuffer<T>>,
    }

    impl<T: DeviceCopy> EventGuardedBuffer<T> {
        pub fn from_stream(_producer: &mut CudaStream, _buffer: DeviceBuffer<T>) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn into_buffer_on(self, _consumer: &mut CudaStream) -> Result<DeviceBuffer<T>> {
            Err(unavailable_err())
        }

        pub fn wait(self) -> Result<DeviceBuffer<T>> {
            Err(unavailable_err())
        }
    }

    pub struct StreamPool;

    impl StreamPool {
        pub fn new(_device_id: i32, _config: StreamPoolConfig) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn device_id(&self) -> i32 {
            0
        }

        pub fn stats(&self) -> StreamPoolStats {
            StreamPoolStats {
                capacity: 0,
                available: 0,
                live_count: 0,
                poisoned_replacements: 0,
                failed_replacements: 0,
            }
        }

        pub fn acquire(&self) -> Result<StreamLease<'_>> {
            Err(unavailable_err())
        }

        pub fn try_acquire(&self) -> Result<Option<StreamLease<'_>>> {
            Err(unavailable_err())
        }
    }

    pub struct StreamLease<'a> {
        _marker: PhantomData<&'a StreamPool>,
    }

    impl StreamLease<'_> {
        pub fn is_poisoned(&self) -> bool {
            false
        }

        pub fn mark_poisoned(&mut self) {}

        pub fn device_id(&self) -> i32 {
            0
        }

        pub fn synchronize(&mut self) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn wait_event(&mut self, _event: &CudaEvent) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn record_event(&mut self, _enable_timing: bool) -> Result<CudaEvent> {
            Err(unavailable_err())
        }

        pub fn handoff<T: DeviceCopy>(
            &mut self,
            _buffer: DeviceBuffer<T>,
        ) -> Result<EventGuardedBuffer<T>> {
            Err(unavailable_err())
        }

        pub fn receive<T: DeviceCopy>(
            &mut self,
            _guarded: EventGuardedBuffer<T>,
        ) -> Result<DeviceBuffer<T>> {
            Err(unavailable_err())
        }

        pub fn copy_from_host_typed<T: DeviceCopy>(
            &mut self,
            _dst: &mut DeviceBuffer<T>,
            _src: &[T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn copy_to_host_typed<T: DeviceCopy>(
            &mut self,
            _src: &DeviceBuffer<T>,
            _dst: &mut [T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_axpy_typed<T: NumericElement>(
            &mut self,
            _alpha: T,
            _x: &DeviceBuffer<T>,
            _y: &mut DeviceBuffer<T>,
            _len: usize,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_vector_add_typed<T: NumericElement>(
            &mut self,
            _a: &DeviceBuffer<T>,
            _b: &DeviceBuffer<T>,
            _out: &mut DeviceBuffer<T>,
            _len: usize,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn launch_tensor_axpy<T: NumericElement>(
            &mut self,
            _alpha: T,
            _x: &DeviceBuffer<T>,
            _x_layout: &TensorLayout,
            _y: &mut DeviceBuffer<T>,
            _y_layout: &TensorLayout,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_tensor_add_mut<T: NumericElement>(
            &mut self,
            _a: &DeviceBuffer<T>,
            _a_layout: &TensorLayout,
            _b: &DeviceBuffer<T>,
            _b_layout: &TensorLayout,
            _out: &mut DeviceBuffer<T>,
            _out_layout: &TensorLayout,
            _config: LaunchConfig,
        ) -> Result<()> {
            Err(unavailable_err())
        }
    }

    pub struct DeviceBufferPool;

    impl DeviceBufferPool {
        pub fn new(_device_id: i32, _max_cached_buffers_per_bucket: usize) -> Self {
            Self
        }

        pub fn device_id(&self) -> i32 {
            0
        }

        pub fn stats(&self) -> BufferPoolStats {
            BufferPoolStats::default()
        }

        pub fn clear(&self) {}

        pub fn acquire<T: DeviceCopy>(&self, _min_len: usize) -> Result<PooledDeviceBuffer<'_, T>> {
            Err(unavailable_err())
        }
    }

    pub struct PooledDeviceBuffer<'a, T: DeviceCopy> {
        _marker: PhantomData<&'a DeviceBuffer<T>>,
    }

    impl<T: DeviceCopy> PooledDeviceBuffer<'_, T> {
        pub fn mark_tainted(&mut self) {}
    }

    pub struct CudaBackend;

    impl CudaBackend {
        pub fn new(_device_id: i32) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn with_launch_config(_device_id: i32, _launch_config: LaunchConfig) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn with_pool_config(
            _device_id: i32,
            _launch_config: LaunchConfig,
            _pool_config: StreamPoolConfig,
        ) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn stream_pool(&self) -> &StreamPool {
            unreachable!("stub CudaBackend cannot be constructed")
        }

        pub fn buffer_pool(&self) -> &DeviceBufferPool {
            unreachable!("stub CudaBackend cannot be constructed")
        }

        pub fn lease_stream(&self) -> Result<StreamLease<'_>> {
            Err(unavailable_err())
        }

        pub fn with_context<F, R>(&self, _f: F) -> Result<R>
        where
            F: FnOnce(&mut CudaContext) -> Result<R>,
        {
            Err(unavailable_err())
        }

        pub fn axpy_typed<T: NumericElement>(
            &self,
            _alpha: T,
            _x: &[T],
            _y: &mut [T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn vector_add_typed<T: NumericElement>(
            &self,
            _a: &[T],
            _b: &[T],
            _out: &mut [T],
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn tensor_axpy<T: NumericElement>(
            &self,
            _alpha: T,
            _x: &TensorView<'_, T>,
            _y: &mut TensorViewMut<'_, T>,
        ) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn tensor_add<T: NumericElement>(
            &self,
            _a: &TensorView<'_, T>,
            _b: &TensorView<'_, T>,
            _out: &mut TensorViewMut<'_, T>,
        ) -> Result<()> {
            Err(unavailable_err())
        }
    }

    impl ComputeBackend for CudaBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Cuda
        }

        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                kind: BackendKind::Cuda,
                available: false,
                device_name: "Unavailable".to_owned(),
                device_count: 0,
                compute_capability: None,
                total_memory_bytes: None,
                max_threads_per_block: None,
            }
        }

        fn axpy(&self, _alpha: f32, _x: &[f32], _y: &mut [f32]) -> Result<()> {
            Err(unavailable_err())
        }

        fn vector_add(&self, _a: &[f32], _b: &[f32], _out: &mut [f32]) -> Result<()> {
            Err(unavailable_err())
        }
    }
}

#[cfg(curust_has_native_bridge)]
pub use native_impl::*;

#[cfg(not(curust_has_native_bridge))]
pub use stub_impl::*;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn raii_handles_are_send() {
        assert_send::<CudaContext>();
        assert_send::<CudaDeviceBuffer>();
        assert_send::<DeviceBuffer<f32>>();
        assert_send::<DeviceBuffer<i64>>();
        assert_send::<PinnedBuffer<f32>>();
        assert_send::<PendingTransfer<f32>>();
        assert_send::<TransferError<f32>>();
        assert_send::<CudaStream>();
        assert_send::<CudaEvent>();
    }

    #[test]
    fn ownership_transfer_syncs_before_drop_or_return() {
        use std::sync::{Arc, Mutex};

        struct LoggedBuf {
            name: &'static str,
            log: Arc<Mutex<Vec<&'static str>>>,
        }
        impl Drop for LoggedBuf {
            fn drop(&mut self) {
                self.log.lock().unwrap().push(self.name);
            }
        }
        struct LoggedPending {
            host: Option<LoggedBuf>,
            device: Option<LoggedBuf>,
            synced: bool,
            log: Arc<Mutex<Vec<&'static str>>>,
        }
        impl LoggedPending {
            fn wait(mut self) -> (LoggedBuf, LoggedBuf) {
                self.synced = true;
                self.log.lock().unwrap().push("sync");
                (self.host.take().unwrap(), self.device.take().unwrap())
            }
        }
        impl Drop for LoggedPending {
            fn drop(&mut self) {
                if (self.host.is_some() || self.device.is_some()) && !self.synced {
                    self.synced = true;
                    self.log.lock().unwrap().push("sync");
                }
                drop(self.host.take());
                drop(self.device.take());
            }
        }

        // Case 1: explicit wait syncs before caller receives and drops buffers.
        let log1 = Arc::new(Mutex::new(Vec::new()));
        let p1 = LoggedPending {
            host: Some(LoggedBuf {
                name: "drop_host",
                log: Arc::clone(&log1),
            }),
            device: Some(LoggedBuf {
                name: "drop_dev",
                log: Arc::clone(&log1),
            }),
            synced: false,
            log: Arc::clone(&log1),
        };
        let (h, d) = p1.wait();
        assert_eq!(*log1.lock().unwrap(), vec!["sync"]);
        drop(h);
        drop(d);
        assert_eq!(*log1.lock().unwrap(), vec!["sync", "drop_host", "drop_dev"]);

        // Case 2: early Drop syncs strictly before freeing either buffer.
        let log2 = Arc::new(Mutex::new(Vec::new()));
        let p2 = LoggedPending {
            host: Some(LoggedBuf {
                name: "drop_host",
                log: Arc::clone(&log2),
            }),
            device: Some(LoggedBuf {
                name: "drop_dev",
                log: Arc::clone(&log2),
            }),
            synced: false,
            log: Arc::clone(&log2),
        };
        drop(p2);
        assert_eq!(*log2.lock().unwrap(), vec!["sync", "drop_host", "drop_dev"]);

        // Case 3: mem::forget only leaks; never frees buffers while in flight.
        // Guarded out under Miri so global leak detection stays enabled for all other tests.
        #[cfg(not(miri))]
        {
            let log3 = Arc::new(Mutex::new(Vec::new()));
            let p3 = LoggedPending {
                host: Some(LoggedBuf {
                    name: "drop_host",
                    log: Arc::clone(&log3),
                }),
                device: Some(LoggedBuf {
                    name: "drop_dev",
                    log: Arc::clone(&log3),
                }),
                synced: false,
                log: Arc::clone(&log3),
            };
            std::mem::forget(p3);
            assert!(log3.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn stub_mode_reports_backend_unavailable() {
        if !is_cuda_available() {
            assert!(matches!(
                PinnedBuffer::<f32>::new(8),
                Err(CuRustError::BackendUnavailable { .. })
            ));
            assert!(matches!(
                CudaStream::new(0),
                Err(CuRustError::BackendUnavailable { .. })
            ));
            assert!(matches!(
                CudaEvent::new(0, true),
                Err(CuRustError::BackendUnavailable { .. })
            ));
        }
    }
}
