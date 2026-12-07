use std::fmt;

/// Unified error type across all CuRust crates and execution backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CuRustError {
    /// Caller supplied an invalid parameter or configuration.
    InvalidInput(String),
    /// Slice or buffer lengths do not match the operation contract.
    LengthMismatch { expected: usize, actual: usize },
    /// Requested backend (e.g., CUDA) is not available on this host/build.
    BackendUnavailable {
        backend: &'static str,
        reason: String,
    },
    /// FFI boundary returned an error status code.
    FfiError { code: i32, message: String },
    /// CUDA runtime reported an error.
    CudaRuntime(String),
    /// Device or host memory allocation failed.
    OutOfMemory(String),
    /// A C++ exception was caught and contained at the FFI boundary.
    InternalException(String),
    /// Operation is unsupported by the selected backend or configuration.
    Unsupported(String),
}

impl fmt::Display for CuRustError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            Self::BackendUnavailable { backend, reason } => {
                write!(f, "backend '{backend}' unavailable: {reason}")
            }
            Self::FfiError { code, message } => {
                write!(f, "FFI error (code {code}): {message}")
            }
            Self::CudaRuntime(msg) => write!(f, "CUDA runtime error: {msg}"),
            Self::OutOfMemory(msg) => write!(f, "out of memory: {msg}"),
            Self::InternalException(msg) => {
                write!(f, "internal native exception contained at FFI: {msg}")
            }
            Self::Unsupported(msg) => write!(f, "unsupported operation: {msg}"),
        }
    }
}

impl std::error::Error for CuRustError {}

/// Convenience result alias for CuRust operations.
pub type Result<T> = std::result::Result<T, CuRustError>;
