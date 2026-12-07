#![allow(dead_code)]

use std::ffi::CStr;
use std::os::raw::c_char;

use curust_core::CuRustError;

pub const CURUST_ABI_VERSION: u32 = 1;

#[repr(C)]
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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CurustDeviceInfo {
    pub device_id: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub multi_processor_count: i32,
    pub max_threads_per_block: i32,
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

#[cfg(curust_has_native_bridge)]
extern "C" {
    pub fn curust_abi_version() -> u32;
    pub fn curust_get_device_count(out_count: *mut i32) -> CurustStatus;
    pub fn curust_get_device_info(device_id: i32, out_info: *mut CurustDeviceInfo) -> CurustStatus;
    pub fn curust_status_message(status: CurustStatus) -> *const c_char;

    pub fn curust_context_create(device_id: i32, out_ctx: *mut *mut CurustContext) -> CurustStatus;
    pub fn curust_context_destroy(ctx: *mut CurustContext);
    pub fn curust_context_synchronize(ctx: *mut CurustContext) -> CurustStatus;
    pub fn curust_context_last_error(ctx: *const CurustContext) -> *const c_char;

    pub fn curust_buffer_alloc(
        ctx: *mut CurustContext,
        len_elements: usize,
        out_buf: *mut *mut CurustDeviceBuffer,
    ) -> CurustStatus;
    pub fn curust_buffer_free(buf: *mut CurustDeviceBuffer);
    pub fn curust_buffer_len(buf: *const CurustDeviceBuffer) -> usize;

    pub fn curust_buffer_copy_from_host(
        ctx: *mut CurustContext,
        dst: *mut CurustDeviceBuffer,
        src_host: *const f32,
        len_elements: usize,
    ) -> CurustStatus;

    pub fn curust_buffer_copy_to_host(
        ctx: *mut CurustContext,
        src: *const CurustDeviceBuffer,
        dst_host: *mut f32,
        len_elements: usize,
    ) -> CurustStatus;

    pub fn curust_launch_axpy(
        ctx: *mut CurustContext,
        alpha: f32,
        x: *const CurustDeviceBuffer,
        y: *mut CurustDeviceBuffer,
        config: CurustLaunchConfig,
    ) -> CurustStatus;

    pub fn curust_launch_vector_add(
        ctx: *mut CurustContext,
        a: *const CurustDeviceBuffer,
        b: *const CurustDeviceBuffer,
        out: *mut CurustDeviceBuffer,
        config: CurustLaunchConfig,
    ) -> CurustStatus;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn ffi_struct_layouts_are_stable() {
        assert_eq!(size_of::<CurustLaunchConfig>(), 8);
        assert_eq!(align_of::<CurustLaunchConfig>(), 4);
        assert!(size_of::<CurustDeviceInfo>() >= 280);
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
}
