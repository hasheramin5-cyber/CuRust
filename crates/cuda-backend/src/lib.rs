pub mod ffi;

#[cfg(curust_has_native_bridge)]
use curust_core::{
    checked_byte_size, validate_axpy_slices, validate_device_match, validate_launch_config,
    validate_launch_config_for_device, validate_vector_add_slices, DeviceLaunchLimits,
    MAX_GRID_SIZE_X,
};
use curust_core::{
    validate_type_layout, BackendCapabilities, BackendKind, ComputeBackend, CuRustError,
    LaunchConfig, Result, TypeLayout,
};

#[cfg(curust_has_native_bridge)]
mod native_impl {
    use super::*;
    use ffi::{
        curust_abi_version, curust_buffer_alloc, curust_buffer_copy_from_host,
        curust_buffer_copy_to_host, curust_buffer_free, curust_buffer_len, curust_context_create,
        curust_context_destroy, curust_context_last_error, curust_context_synchronize,
        curust_get_device_count, curust_get_device_info, curust_launch_axpy,
        curust_launch_vector_add, map_raw_status, CurustContext, CurustDeviceBuffer,
        CurustDeviceInfo, CurustLaunchConfig, CurustRawStatus, CurustStatus, CURUST_ABI_VERSION,
    };
    use std::ffi::CStr;
    use std::ptr;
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

    fn check_status(ctx: *mut CurustContext, raw_status: CurustRawStatus) -> Result<()> {
        let detail = if raw_status == CurustStatus::Ok as CurustRawStatus {
            None
        } else {
            context_error_detail(ctx)
        };
        map_raw_status(raw_status, detail)
    }

    /// Validates a [`TypeLayout`] via the native C++ bridge.
    pub fn validate_type_layout_ffi(layout: &TypeLayout) -> Result<()> {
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
        let ffi_layout = ffi::CurustTypeLayout {
            dtype: layout.dtype.as_raw(),
            size,
            align,
            field_count,
            fields: if layout.fields.is_empty() {
                ptr::null()
            } else {
                layout.fields.as_ptr()
            },
        };
        // SAFETY: `ffi_layout` and its borrowed `fields` slice remain valid for the duration
        // of the synchronous `curust_validate_type_layout` call.
        let status = unsafe { ffi::curust_validate_type_layout(&ffi_layout) };
        check_status(ptr::null_mut(), status)
    }

    /// Returns `true` if the native CUDA bridge is compiled and at least one CUDA device exists.
    /// Validates a [`TypeLayout`] using core Rust rules when the native bridge is disabled.
    pub fn validate_type_layout_ffi(layout: &TypeLayout) -> Result<()> {
        validate_type_layout(layout)
    }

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
        let count = device_count()?;
        let mut info = CurustDeviceInfo::default();
        // SAFETY: `info` is a valid stack-allocated `CurustDeviceInfo`.
        let status = unsafe { curust_get_device_info(device_id, &mut info) };
        check_status(ptr::null_mut(), status)?;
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
            Ok(CudaDeviceBuffer {
                raw: raw_buf,
                device_id: self.device_id,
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

    /// High-level CUDA backend implementing `ComputeBackend`.
    pub struct CudaBackend {
        ctx: Mutex<CudaContext>,
        capabilities: BackendCapabilities,
        launch_config: LaunchConfig,
    }

    impl CudaBackend {
        /// Initializes the CUDA backend on the specified device with default launch configuration.
        pub fn new(device_id: i32) -> Result<Self> {
            Self::with_launch_config(device_id, LaunchConfig::default())
        }

        /// Initializes the CUDA backend with an explicit `LaunchConfig`.
        pub fn with_launch_config(device_id: i32, launch_config: LaunchConfig) -> Result<Self> {
            validate_launch_config(launch_config)?;
            let capabilities = device_info(device_id)?;
            if let Some(max_threads) = capabilities.max_threads_per_block {
                if max_threads > 0 {
                    validate_launch_config_for_device(
                        launch_config,
                        DeviceLaunchLimits {
                            max_threads_per_block: max_threads as u32,
                            max_grid_size_x: MAX_GRID_SIZE_X,
                        },
                    )?;
                }
            }
            let ctx = CudaContext::new(device_id)?;
            Ok(Self {
                ctx: Mutex::new(ctx),
                capabilities,
                launch_config,
            })
        }

        /// Provides exclusive access to the underlying `CudaContext` for separated
        /// allocation, transfer, kernel launch, and synchronization measurements.
        pub fn with_context<F, R>(&self, f: F) -> Result<R>
        where
            F: FnOnce(&mut CudaContext) -> Result<R>,
        {
            let mut guard = self
                .ctx
                .lock()
                .map_err(|_| CuRustError::CudaRuntime("CUDA context mutex poisoned".to_owned()))?;
            f(&mut guard)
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
            validate_axpy_slices(x, y)?;
            if x.is_empty() {
                return Ok(());
            }
            let cfg = self.launch_config;
            self.with_context(|ctx| {
                let mut d_x = ctx.alloc_buffer(x.len())?;
                let mut d_y = ctx.alloc_buffer(y.len())?;
                ctx.copy_from_host(&mut d_x, x)?;
                ctx.copy_from_host(&mut d_y, y)?;
                ctx.launch_axpy(alpha, &d_x, &mut d_y, cfg)?;
                ctx.copy_to_host(&d_y, y)?;
                Ok(())
            })
        }

        fn vector_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
            validate_vector_add_slices(a, b, out)?;
            if a.is_empty() {
                return Ok(());
            }
            let cfg = self.launch_config;
            self.with_context(|ctx| {
                let mut d_a = ctx.alloc_buffer(a.len())?;
                let mut d_b = ctx.alloc_buffer(b.len())?;
                let mut d_out = ctx.alloc_buffer(out.len())?;
                ctx.copy_from_host(&mut d_a, a)?;
                ctx.copy_from_host(&mut d_b, b)?;
                ctx.launch_vector_add(&d_a, &d_b, &mut d_out, cfg)?;
                ctx.copy_to_host(&d_out, out)?;
                Ok(())
            })
        }
    }
}

#[cfg(not(curust_has_native_bridge))]
mod stub_impl {
    use super::*;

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

        pub fn copy_from_host(&mut self, _dst: &mut CudaDeviceBuffer, _src: &[f32]) -> Result<()> {
            Err(unavailable_err())
        }

        pub fn copy_to_host(&mut self, _src: &CudaDeviceBuffer, _dst: &mut [f32]) -> Result<()> {
            Err(unavailable_err())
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
    }

    pub struct CudaBackend;

    impl CudaBackend {
        pub fn new(_device_id: i32) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn with_launch_config(_device_id: i32, _launch_config: LaunchConfig) -> Result<Self> {
            Err(unavailable_err())
        }

        pub fn with_context<F, R>(&self, _f: F) -> Result<R>
        where
            F: FnOnce(&mut CudaContext) -> Result<R>,
        {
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
