pub mod backend;
pub mod dtype;
pub mod error;
pub mod layout;
pub mod tensor;
pub mod validation;

pub use backend::{
    BackendCapabilities, BackendKind, BackendPreference, ComputeBackend, LaunchConfig,
};
pub use bytemuck::{Pod, Zeroable};
pub use dtype::{
    as_device_bytes, as_device_bytes_mut, dtype_of, CurustRawDType, DType, DeviceCopy,
    NumericElement,
};
pub use error::{CuRustError, Result};
pub use layout::{
    _check_contiguous_fields, validate_kernel_dtype, validate_layout_match,
    validate_raw_kernel_dtype, validate_type_layout, FieldLayout, TypeLayout, MAX_SUPPORTED_ALIGN,
};
pub use tensor::{
    HostTensor, MemoryOrder, TensorLayout, TensorView, TensorViewMut, MAX_TENSOR_RANK,
};
pub use validation::{
    check_cuda_test_requirement, checked_byte_size, is_env_flag_truthy, validate_axpy_slices,
    validate_device_match, validate_launch_config, validate_launch_config_for_device,
    validate_vector_add_slices, CudaTestRequirement, DeviceLaunchLimits, MAX_BLOCK_SIZE,
    MAX_GRID_SIZE_X,
};
