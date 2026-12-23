pub mod backend;
pub mod error;
pub mod validation;

pub use backend::{
    BackendCapabilities, BackendKind, BackendPreference, ComputeBackend, LaunchConfig,
};
pub use error::{CuRustError, Result};
pub use validation::{
    check_cuda_test_requirement, checked_byte_size, is_env_flag_truthy, validate_axpy_slices,
    validate_device_match, validate_launch_config, validate_launch_config_for_device,
    validate_vector_add_slices, CudaTestRequirement, DeviceLaunchLimits, MAX_BLOCK_SIZE,
    MAX_GRID_SIZE_X,
};
