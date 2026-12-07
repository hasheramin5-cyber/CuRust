pub mod backend;
pub mod error;
pub mod validation;

pub use backend::{
    BackendCapabilities, BackendKind, BackendPreference, ComputeBackend, LaunchConfig,
};
pub use error::{CuRustError, Result};
pub use validation::{
    validate_axpy_slices, validate_launch_config, validate_vector_add_slices, MAX_BLOCK_SIZE,
};
