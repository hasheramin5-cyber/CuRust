#![allow(dead_code)]

#[cfg(curust_has_native_bridge)]
use std::ffi::c_void;
use std::ffi::CStr;
use std::os::raw::c_char;

use curust_core::{CuRustError, CurustRawDType, FieldLayout};

/// ABI version matching `CURUST_ABI_VERSION` in `crates/cuda-backend/native/bridge/include/curust_ffi.h`.
pub const CURUST_ABI_VERSION: u32 = 2;

/// Maximum tensor rank matching `CURUST_MAX_TENSOR_RANK` in `curust_ffi.h`.
pub const CURUST_MAX_TENSOR_RANK: usize = curust_core::MAX_TENSOR_RANK;

/// Tagged scalar payload matching `struct CurustScalar` (16 bytes, align 8, zero padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CurustScalar {
    pub dtype: CurustRawDType,
    pub reserved: u32,
    pub bits: u64,
}

/// Strided N-D tensor descriptor matching `struct CurustStridedTensorDesc` (144 bytes, align 8).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CurustStridedTensorDesc {
    pub dtype: CurustRawDType,
    pub rank: u32,
    pub offset: u64,
    pub shape: [u64; CURUST_MAX_TENSOR_RANK],
    pub strides: [i64; CURUST_MAX_TENSOR_RANK],
}

/// ABI-aligned layout descriptor for a custom struct field.
pub type CurustFieldLayout = FieldLayout;

/// ABI-aligned layout descriptor matching `struct CurustTypeLayout` in `curust_ffi.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CurustTypeLayout {
    pub dtype: CurustRawDType,
    pub size: u32,
    pub align: u32,
    pub field_count: u32,
    pub fields: *const CurustFieldLayout,
}

/// Raw integer status returned across the C ABI boundary so unknown values
/// cannot produce undefined behavior by directly transmuting into a Rust enum.
pub type CurustRawStatus = i32;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurustStatus {
    Ok = 0,
    InvalidArgument = 1,
    NullPointer = 2,
    OutOfMemory = 3,
    NoCudaDevice = 4,
    CudaRuntimeError = 5,
    KernelLaunchError = 6,
    NotInitialized = 7,
    InternalException = 8,
    Unsupported = 9,
}

impl TryFrom<CurustRawStatus> for CurustStatus {
    type Error = CurustRawStatus;

    fn try_from(code: CurustRawStatus) -> std::result::Result<Self, Self::Error> {
        match code {
            0 => Ok(Self::Ok),
            1 => Ok(Self::InvalidArgument),
            2 => Ok(Self::NullPointer),
            3 => Ok(Self::OutOfMemory),
            4 => Ok(Self::NoCudaDevice),
            5 => Ok(Self::CudaRuntimeError),
            6 => Ok(Self::KernelLaunchError),
            7 => Ok(Self::NotInitialized),
            8 => Ok(Self::InternalException),
            9 => Ok(Self::Unsupported),
            other => Err(other),
        }
    }
}

/// Fixed-layout device capability descriptor (288 bytes, align 8, zero padding).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CurustDeviceInfo {
    pub device_id: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub multi_processor_count: i32,
    pub max_threads_per_block: i32,
    pub max_grid_dim_x: i32,
    pub total_global_mem_bytes: u64,
    pub name: [c_char; 256],
}

impl Default for CurustDeviceInfo {
    fn default() -> Self {
        Self {
            device_id: 0,
            compute_major: 0,
            compute_minor: 0,
            multi_processor_count: 0,
            max_threads_per_block: 0,
            max_grid_dim_x: 0,
            total_global_mem_bytes: 0,
            name: [0; 256],
        }
    }
}

impl CurustDeviceInfo {
    /// Extracts the NUL-terminated device name into a Rust `String`.
    pub fn name_string(&self) -> String {
        // SAFETY: `name` is a fixed-size 256-byte buffer zero-initialized by `Default`
        // or NUL-terminated by `curust_get_device_info`.
        let cstr = unsafe { CStr::from_ptr(self.name.as_ptr()) };
        cstr.to_string_lossy().into_owned()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CurustLaunchConfig {
    pub block_size: u32,
    pub grid_size: u32,
}

#[repr(C)]
pub struct CurustContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct CurustDeviceBuffer {
    _private: [u8; 0],
}

#[repr(C)]
pub struct CurustPinnedBuffer {
    _private: [u8; 0],
}

#[repr(C)]
pub struct CurustStream {
    _private: [u8; 0],
}

#[repr(C)]
pub struct CurustEvent {
    _private: [u8; 0],
}

pub fn map_status(status: CurustStatus, detail: Option<String>) -> CuRustError {
    let msg = detail.filter(|s| !s.is_empty()).unwrap_or_else(|| {
        match status {
            CurustStatus::Ok => "Success",
            CurustStatus::InvalidArgument => "Invalid argument",
            CurustStatus::NullPointer => "Unexpected null pointer",
            CurustStatus::OutOfMemory => "Out of device or host memory",
            CurustStatus::NoCudaDevice => "No compatible CUDA device available",
            CurustStatus::CudaRuntimeError => "CUDA runtime error",
            CurustStatus::KernelLaunchError => "CUDA kernel launch error",
            CurustStatus::NotInitialized => "Context not initialized",
            CurustStatus::InternalException => "Internal C++ exception contained at FFI boundary",
            CurustStatus::Unsupported => "Operation unsupported in current build configuration",
        }
        .to_owned()
    });

    match status {
        CurustStatus::InvalidArgument | CurustStatus::NullPointer => CuRustError::InvalidInput(msg),
        CurustStatus::OutOfMemory => CuRustError::OutOfMemory(msg),
        CurustStatus::NoCudaDevice => CuRustError::BackendUnavailable {
            backend: "CUDA",
            reason: msg,
        },
        CurustStatus::CudaRuntimeError | CurustStatus::KernelLaunchError => {
            CuRustError::CudaRuntime(msg)
        }
        CurustStatus::InternalException => CuRustError::InternalException(msg),
        CurustStatus::Unsupported => CuRustError::Unsupported(msg),
        CurustStatus::Ok | CurustStatus::NotInitialized => CuRustError::FfiError {
            code: status as i32,
            message: msg,
        },
    }
}

/// Safely converts a raw integer status code from C into `Result<()>`.
pub fn map_raw_status(
    raw_code: CurustRawStatus,
    detail: Option<String>,
) -> curust_core::Result<()> {
    match CurustStatus::try_from(raw_code) {
        Ok(CurustStatus::Ok) => Ok(()),
        Ok(status) => Err(map_status(status, detail)),
        Err(unknown) => {
            let message = detail
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Unknown native status code: {unknown}"));
            Err(CuRustError::FfiError {
                code: unknown,
                message,
            })
        }
    }
}

#[cfg(curust_has_native_bridge)]
extern "C" {
    pub fn curust_abi_version() -> u32;
    pub fn curust_dtype_size(dtype: CurustRawDType) -> usize;
    pub fn curust_dtype_align(dtype: CurustRawDType) -> usize;
    pub fn curust_validate_kernel_dtype(dtype: CurustRawDType) -> CurustRawStatus;
    pub fn curust_validate_type_layout(layout: *const CurustTypeLayout) -> CurustRawStatus;
    pub fn curust_compare_type_layouts(
        expected: *const CurustTypeLayout,
        actual: *const CurustTypeLayout,
    ) -> CurustRawStatus;
    pub fn curust_get_device_count(out_count: *mut i32) -> CurustRawStatus;
    pub fn curust_get_device_info(
        device_id: i32,
        out_info: *mut CurustDeviceInfo,
    ) -> CurustRawStatus;
    pub fn curust_status_message(status: CurustRawStatus) -> *const c_char;

    pub fn curust_context_create(
        device_id: i32,
        out_ctx: *mut *mut CurustContext,
    ) -> CurustRawStatus;
    pub fn curust_context_destroy(ctx: *mut CurustContext);
    pub fn curust_context_synchronize(ctx: *mut CurustContext) -> CurustRawStatus;
    pub fn curust_context_last_error(ctx: *const CurustContext) -> *const c_char;

    pub fn curust_buffer_alloc(
        ctx: *mut CurustContext,
        len_elements: usize,
        out_buf: *mut *mut CurustDeviceBuffer,
    ) -> CurustRawStatus;
    pub fn curust_buffer_alloc_typed(
        ctx: *mut CurustContext,
        len_elements: usize,
        layout: *const CurustTypeLayout,
        out_buf: *mut *mut CurustDeviceBuffer,
    ) -> CurustRawStatus;
    pub fn curust_device_buffer_alloc(
        device_id: i32,
        len_elements: usize,
        layout: *const CurustTypeLayout,
        out_buf: *mut *mut CurustDeviceBuffer,
    ) -> CurustRawStatus;
    pub fn curust_buffer_free(buf: *mut CurustDeviceBuffer);
    pub fn curust_buffer_len(buf: *const CurustDeviceBuffer) -> usize;
    pub fn curust_buffer_elem_size(buf: *const CurustDeviceBuffer) -> usize;
    pub fn curust_buffer_dtype(buf: *const CurustDeviceBuffer) -> CurustRawDType;
    pub fn curust_buffer_device_id(buf: *const CurustDeviceBuffer) -> i32;

    pub fn curust_buffer_copy_from_host(
        ctx: *mut CurustContext,
        dst: *mut CurustDeviceBuffer,
        src_host: *const f32,
        len_elements: usize,
    ) -> CurustRawStatus;

    pub fn curust_buffer_copy_to_host(
        ctx: *mut CurustContext,
        src: *const CurustDeviceBuffer,
        dst_host: *mut f32,
        len_elements: usize,
    ) -> CurustRawStatus;

    pub fn curust_buffer_copy_from_host_bytes(
        ctx: *mut CurustContext,
        dst: *mut CurustDeviceBuffer,
        src_host: *const c_void,
        len_elements: usize,
        layout: *const CurustTypeLayout,
    ) -> CurustRawStatus;

    pub fn curust_buffer_copy_to_host_bytes(
        ctx: *mut CurustContext,
        src: *const CurustDeviceBuffer,
        dst_host: *mut c_void,
        len_elements: usize,
        layout: *const CurustTypeLayout,
    ) -> CurustRawStatus;

    pub fn curust_stream_copy_h2d_async(
        stream: *mut CurustStream,
        src: *const CurustPinnedBuffer,
        dst: *mut CurustDeviceBuffer,
        len_elements: usize,
        done_event: *mut CurustEvent,
    ) -> CurustRawStatus;

    pub fn curust_stream_copy_d2h_async(
        stream: *mut CurustStream,
        src: *const CurustDeviceBuffer,
        dst: *mut CurustPinnedBuffer,
        len_elements: usize,
        done_event: *mut CurustEvent,
    ) -> CurustRawStatus;

    pub fn curust_context_copy_h2d_async(
        ctx: *mut CurustContext,
        src: *const CurustPinnedBuffer,
        dst: *mut CurustDeviceBuffer,
        len_elements: usize,
        done_event: *mut CurustEvent,
    ) -> CurustRawStatus;

    pub fn curust_context_copy_d2h_async(
        ctx: *mut CurustContext,
        src: *const CurustDeviceBuffer,
        dst: *mut CurustPinnedBuffer,
        len_elements: usize,
        done_event: *mut CurustEvent,
    ) -> CurustRawStatus;

    pub fn curust_pinned_alloc(
        device_id: i32,
        len_elements: usize,
        layout: *const CurustTypeLayout,
        out_buf: *mut *mut CurustPinnedBuffer,
    ) -> CurustRawStatus;
    pub fn curust_pinned_free(buf: *mut CurustPinnedBuffer);
    pub fn curust_pinned_len(buf: *const CurustPinnedBuffer) -> usize;
    pub fn curust_pinned_elem_size(buf: *const CurustPinnedBuffer) -> usize;
    pub fn curust_pinned_dtype(buf: *const CurustPinnedBuffer) -> CurustRawDType;
    pub fn curust_pinned_device_id(buf: *const CurustPinnedBuffer) -> i32;
    pub fn curust_pinned_data(buf: *mut CurustPinnedBuffer) -> *mut c_void;
    pub fn curust_pinned_data_const(buf: *const CurustPinnedBuffer) -> *const c_void;

    pub fn curust_stream_create(
        device_id: i32,
        out_stream: *mut *mut CurustStream,
    ) -> CurustRawStatus;
    pub fn curust_stream_destroy(stream: *mut CurustStream);
    pub fn curust_stream_device_id(stream: *const CurustStream) -> i32;
    pub fn curust_stream_synchronize(stream: *mut CurustStream) -> CurustRawStatus;
    pub fn curust_stream_query(stream: *mut CurustStream, out_ready: *mut i32) -> CurustRawStatus;
    pub fn curust_stream_wait_event(
        stream: *mut CurustStream,
        event: *const CurustEvent,
    ) -> CurustRawStatus;
    pub fn curust_stream_last_error(stream: *const CurustStream) -> *const c_char;
    pub fn curust_stream_clear_error(stream: *mut CurustStream);

    pub fn curust_stream_copy_from_host_bytes(
        stream: *mut CurustStream,
        dst: *mut CurustDeviceBuffer,
        src_host: *const c_void,
        len_elements: usize,
        layout: *const CurustTypeLayout,
    ) -> CurustRawStatus;

    pub fn curust_stream_copy_to_host_bytes(
        stream: *mut CurustStream,
        src: *const CurustDeviceBuffer,
        dst_host: *mut c_void,
        len_elements: usize,
        layout: *const CurustTypeLayout,
    ) -> CurustRawStatus;

    pub fn curust_stream_launch_axpy_typed(
        stream: *mut CurustStream,
        alpha: CurustScalar,
        x: *const CurustDeviceBuffer,
        y: *mut CurustDeviceBuffer,
        len_elements: usize,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_stream_launch_vector_add_typed(
        stream: *mut CurustStream,
        a: *const CurustDeviceBuffer,
        b: *const CurustDeviceBuffer,
        out: *mut CurustDeviceBuffer,
        len_elements: usize,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_stream_launch_tensor_axpy(
        stream: *mut CurustStream,
        alpha: CurustScalar,
        x: *const CurustDeviceBuffer,
        x_desc: *const CurustStridedTensorDesc,
        y: *mut CurustDeviceBuffer,
        y_desc: *const CurustStridedTensorDesc,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_stream_launch_tensor_add(
        stream: *mut CurustStream,
        a: *const CurustDeviceBuffer,
        a_desc: *const CurustStridedTensorDesc,
        b: *const CurustDeviceBuffer,
        b_desc: *const CurustStridedTensorDesc,
        out: *mut CurustDeviceBuffer,
        out_desc: *const CurustStridedTensorDesc,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_event_create(
        device_id: i32,
        enable_timing: i32,
        out_event: *mut *mut CurustEvent,
    ) -> CurustRawStatus;
    pub fn curust_event_destroy(event: *mut CurustEvent);
    pub fn curust_event_device_id(event: *const CurustEvent) -> i32;
    pub fn curust_event_timing_enabled(event: *const CurustEvent) -> i32;
    pub fn curust_event_record(
        event: *mut CurustEvent,
        stream: *mut CurustStream,
    ) -> CurustRawStatus;
    pub fn curust_event_synchronize(event: *mut CurustEvent) -> CurustRawStatus;
    pub fn curust_event_query(event: *mut CurustEvent, out_ready: *mut i32) -> CurustRawStatus;
    pub fn curust_event_elapsed_ms(
        start: *const CurustEvent,
        end: *const CurustEvent,
        out_ms: *mut f32,
    ) -> CurustRawStatus;

    pub fn curust_launch_axpy(
        ctx: *mut CurustContext,
        alpha: f32,
        x: *const CurustDeviceBuffer,
        y: *mut CurustDeviceBuffer,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_launch_vector_add(
        ctx: *mut CurustContext,
        a: *const CurustDeviceBuffer,
        b: *const CurustDeviceBuffer,
        out: *mut CurustDeviceBuffer,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_launch_axpy_typed(
        ctx: *mut CurustContext,
        alpha: CurustScalar,
        x: *const CurustDeviceBuffer,
        y: *mut CurustDeviceBuffer,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_launch_vector_add_typed(
        ctx: *mut CurustContext,
        a: *const CurustDeviceBuffer,
        b: *const CurustDeviceBuffer,
        out: *mut CurustDeviceBuffer,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_launch_tensor_axpy(
        ctx: *mut CurustContext,
        alpha: CurustScalar,
        x: *const CurustDeviceBuffer,
        x_desc: *const CurustStridedTensorDesc,
        y: *mut CurustDeviceBuffer,
        y_desc: *const CurustStridedTensorDesc,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;

    pub fn curust_launch_tensor_add(
        ctx: *mut CurustContext,
        a: *const CurustDeviceBuffer,
        a_desc: *const CurustStridedTensorDesc,
        b: *const CurustDeviceBuffer,
        b_desc: *const CurustStridedTensorDesc,
        out: *mut CurustDeviceBuffer,
        out_desc: *const CurustStridedTensorDesc,
        config: CurustLaunchConfig,
    ) -> CurustRawStatus;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    /// Mirror of `CurustSampleParticle` in `crates/cuda-backend/native/bridge/include/curust_ffi.h`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    struct SampleParticle {
        x: f32,
        y: f32,
        mass: f64,
        id: i64,
    }

    curust_core::assert_device_layout!(
        SampleParticle,
        size = 24,
        align = 8,
        fields = [
            x: f32 => 0,
            y: f32 => 4,
            mass: f64 => 8,
            id: i64 => 16,
        ]
    );

    #[test]
    fn ffi_struct_layouts_are_stable() {
        assert_eq!(CURUST_ABI_VERSION, 2);
        assert_eq!(size_of::<CurustStatus>(), size_of::<CurustRawStatus>());
        assert_eq!(size_of::<CurustLaunchConfig>(), 8);
        assert_eq!(align_of::<CurustLaunchConfig>(), 4);

        assert_eq!(size_of::<CurustDeviceInfo>(), 288);
        assert_eq!(align_of::<CurustDeviceInfo>(), 8);
        assert_eq!(offset_of!(CurustDeviceInfo, device_id), 0);
        assert_eq!(offset_of!(CurustDeviceInfo, compute_major), 4);
        assert_eq!(offset_of!(CurustDeviceInfo, compute_minor), 8);
        assert_eq!(offset_of!(CurustDeviceInfo, multi_processor_count), 12);
        assert_eq!(offset_of!(CurustDeviceInfo, max_threads_per_block), 16);
        assert_eq!(offset_of!(CurustDeviceInfo, max_grid_dim_x), 20);
        assert_eq!(offset_of!(CurustDeviceInfo, total_global_mem_bytes), 24);
        assert_eq!(offset_of!(CurustDeviceInfo, name), 32);

        assert_eq!(size_of::<CurustFieldLayout>(), 16);
        assert_eq!(align_of::<CurustFieldLayout>(), 4);
        assert_eq!(offset_of!(CurustFieldLayout, dtype), 0);
        assert_eq!(offset_of!(CurustFieldLayout, offset), 4);
        assert_eq!(offset_of!(CurustFieldLayout, size), 8);
        assert_eq!(offset_of!(CurustFieldLayout, align), 12);

        assert_eq!(offset_of!(CurustTypeLayout, dtype), 0);
        assert_eq!(offset_of!(CurustTypeLayout, size), 4);
        assert_eq!(offset_of!(CurustTypeLayout, align), 8);
        assert_eq!(offset_of!(CurustTypeLayout, field_count), 12);
        assert_eq!(offset_of!(CurustTypeLayout, fields), 16);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<CurustTypeLayout>(), 24);
            assert_eq!(align_of::<CurustTypeLayout>(), 8);
        }

        assert_eq!(size_of::<SampleParticle>(), 24);
        assert_eq!(align_of::<SampleParticle>(), 8);
        assert_eq!(offset_of!(SampleParticle, x), 0);
        assert_eq!(offset_of!(SampleParticle, y), 4);
        assert_eq!(offset_of!(SampleParticle, mass), 8);
        assert_eq!(offset_of!(SampleParticle, id), 16);

        assert_eq!(size_of::<CurustScalar>(), 16);
        assert_eq!(align_of::<CurustScalar>(), 8);
        assert_eq!(offset_of!(CurustScalar, dtype), 0);
        assert_eq!(offset_of!(CurustScalar, reserved), 4);
        assert_eq!(offset_of!(CurustScalar, bits), 8);

        assert_eq!(size_of::<CurustStridedTensorDesc>(), 144);
        assert_eq!(align_of::<CurustStridedTensorDesc>(), 8);
        assert_eq!(offset_of!(CurustStridedTensorDesc, dtype), 0);
        assert_eq!(offset_of!(CurustStridedTensorDesc, rank), 4);
        assert_eq!(offset_of!(CurustStridedTensorDesc, offset), 8);
        assert_eq!(offset_of!(CurustStridedTensorDesc, shape), 16);
        assert_eq!(offset_of!(CurustStridedTensorDesc, strides), 80);
    }

    #[test]
    fn status_mapping_preserves_semantics() {
        assert!(matches!(
            map_status(CurustStatus::NoCudaDevice, None),
            CuRustError::BackendUnavailable { .. }
        ));
        assert!(matches!(
            map_status(CurustStatus::OutOfMemory, None),
            CuRustError::OutOfMemory(_)
        ));
        assert!(matches!(
            map_status(CurustStatus::InternalException, None),
            CuRustError::InternalException(_)
        ));
    }

    #[test]
    fn raw_status_conversion_handles_valid_and_unknown_codes() {
        let all_valid = [
            CurustStatus::Ok,
            CurustStatus::InvalidArgument,
            CurustStatus::NullPointer,
            CurustStatus::OutOfMemory,
            CurustStatus::NoCudaDevice,
            CurustStatus::CudaRuntimeError,
            CurustStatus::KernelLaunchError,
            CurustStatus::NotInitialized,
            CurustStatus::InternalException,
            CurustStatus::Unsupported,
        ];
        for expected in all_valid {
            assert_eq!(CurustStatus::try_from(expected as i32), Ok(expected));
        }

        assert!(map_raw_status(0, None).is_ok());
        assert!(matches!(
            map_raw_status(CurustStatus::OutOfMemory as i32, Some("oom".to_owned())),
            Err(CuRustError::OutOfMemory(msg)) if msg == "oom"
        ));

        for unknown in [-1, 10, 999, i32::MIN, i32::MAX] {
            assert_eq!(CurustStatus::try_from(unknown), Err(unknown));
            assert!(matches!(
                map_raw_status(unknown, None),
                Err(CuRustError::FfiError { code, .. }) if code == unknown
            ));
        }
    }
}
