use crate::backend::LaunchConfig;
use crate::error::{CuRustError, Result};

/// Maximum threads per CUDA block supported by standard NVIDIA architectures.
pub const MAX_BLOCK_SIZE: u32 = 1024;

/// Conservative maximum X-dimension grid size for CUDA kernel launches (`2^31 - 1`).
pub const MAX_GRID_SIZE_X: u32 = i32::MAX as u32;

/// Device-reported launch geometry limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLaunchLimits {
    pub max_threads_per_block: u32,
    pub max_grid_size_x: u32,
}

impl Default for DeviceLaunchLimits {
    fn default() -> Self {
        Self {
            max_threads_per_block: MAX_BLOCK_SIZE,
            max_grid_size_x: MAX_GRID_SIZE_X,
        }
    }
}

/// Outcome of checking whether a CUDA-dependent test should run or skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaTestRequirement {
    Run,
    Skip,
}

/// Computes `len_elements * size_of::<T>()` with checked integer arithmetic.
pub fn checked_byte_size<T>(len_elements: usize) -> Result<usize> {
    let elem_size = std::mem::size_of::<T>();
    len_elements.checked_mul(elem_size).ok_or_else(|| {
        CuRustError::InvalidInput(format!(
            "byte size overflow for {len_elements} elements of size {elem_size}"
        ))
    })
}

/// Validates that a buffer belongs to the same device as the target context.
pub fn validate_device_match(
    context_device_id: i32,
    buffer_device_id: i32,
    role: &str,
) -> Result<()> {
    if context_device_id != buffer_device_id {
        return Err(CuRustError::InvalidInput(format!(
            "device mismatch for buffer '{role}': context is on device {context_device_id}, buffer is on device {buffer_device_id}"
        )));
    }
    Ok(())
}

/// Returns `true` when an environment variable value is truthy (`1`, `on`, `true`, `yes`).
#[must_use]
pub fn is_env_flag_truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes"
    )
}

/// Evaluates whether a GPU test should run, explicitly skip, or fail when CUDA is required.
pub fn check_cuda_test_requirement(
    cuda_available: bool,
    require_cuda: bool,
    test_name: &str,
) -> Result<CudaTestRequirement> {
    match (cuda_available, require_cuda) {
        (true, _) => Ok(CudaTestRequirement::Run),
        (false, false) => Ok(CudaTestRequirement::Skip),
        (false, true) => Err(CuRustError::BackendUnavailable {
            backend: "CUDA",
            reason: format!(
                "{test_name}: CURUST_REQUIRE_CUDA is set, but no CUDA device is available"
            ),
        }),
    }
}

/// Validates slice lengths for AXPY (`y = alpha * x + y`).
pub fn validate_axpy_slices(x: &[f32], y: &[f32]) -> Result<()> {
    if x.len() != y.len() {
        return Err(CuRustError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    Ok(())
}

/// Validates slice lengths for elementwise vector addition (`out = a + b`).
pub fn validate_vector_add_slices(a: &[f32], b: &[f32], out: &[f32]) -> Result<()> {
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
    Ok(())
}

/// Validates kernel launch geometry against conservative architectural limits before FFI.
pub fn validate_launch_config(config: LaunchConfig) -> Result<()> {
    validate_launch_config_for_device(config, DeviceLaunchLimits::default())
}

/// Validates kernel launch geometry against explicit device limits.
pub fn validate_launch_config_for_device(
    config: LaunchConfig,
    limits: DeviceLaunchLimits,
) -> Result<()> {
    if limits.max_threads_per_block == 0 {
        return Err(CuRustError::InvalidInput(
            "device max_threads_per_block limit must be greater than zero".to_owned(),
        ));
    }
    if limits.max_grid_size_x == 0 {
        return Err(CuRustError::InvalidInput(
            "device max_grid_size_x limit must be greater than zero".to_owned(),
        ));
    }
    if config.block_size == 0 || config.block_size > limits.max_threads_per_block {
        return Err(CuRustError::InvalidInput(format!(
            "block_size must be in 1..={}, got {}",
            limits.max_threads_per_block, config.block_size
        )));
    }
    if config.grid_size > limits.max_grid_size_x {
        return Err(CuRustError::InvalidInput(format!(
            "grid_size must be in 0..={}, got {}",
            limits.max_grid_size_x, config.grid_size
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axpy_length_validation() {
        assert!(validate_axpy_slices(&[1.0, 2.0], &[3.0, 4.0]).is_ok());
        assert_eq!(
            validate_axpy_slices(&[1.0, 2.0], &[3.0]),
            Err(CuRustError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
    }

    #[test]
    fn vector_add_length_validation() {
        assert!(validate_vector_add_slices(&[1.0], &[2.0], &[0.0]).is_ok());
        assert!(validate_vector_add_slices(&[1.0, 2.0], &[2.0], &[0.0, 0.0]).is_err());
        assert!(validate_vector_add_slices(&[1.0, 2.0], &[2.0, 3.0], &[0.0]).is_err());
    }

    #[test]
    fn launch_config_validation() {
        assert!(validate_launch_config(LaunchConfig::default()).is_ok());
        assert!(validate_launch_config(LaunchConfig {
            block_size: 256,
            grid_size: MAX_GRID_SIZE_X,
        })
        .is_ok());
        assert!(validate_launch_config(LaunchConfig {
            block_size: 0,
            grid_size: 0,
        })
        .is_err());
        assert!(validate_launch_config(LaunchConfig {
            block_size: 2048,
            grid_size: 0,
        })
        .is_err());
        assert!(validate_launch_config(LaunchConfig {
            block_size: 256,
            grid_size: MAX_GRID_SIZE_X + 1,
        })
        .is_err());
        assert!(validate_launch_config_for_device(
            LaunchConfig {
                block_size: 512,
                grid_size: 64,
            },
            DeviceLaunchLimits {
                max_threads_per_block: 256,
                max_grid_size_x: 1024,
            }
        )
        .is_err());
        assert!(validate_launch_config_for_device(
            LaunchConfig {
                block_size: 128,
                grid_size: 1025,
            },
            DeviceLaunchLimits {
                max_threads_per_block: 256,
                max_grid_size_x: 1024,
            }
        )
        .is_err());
        assert!(validate_launch_config_for_device(
            LaunchConfig::default(),
            DeviceLaunchLimits {
                max_threads_per_block: 0,
                max_grid_size_x: 1024,
            }
        )
        .is_err());
    }

    #[test]
    fn checked_byte_size_detects_overflow() {
        assert_eq!(checked_byte_size::<f32>(0), Ok(0));
        assert_eq!(checked_byte_size::<f32>(16), Ok(64));
        let overflow_len = (usize::MAX / std::mem::size_of::<f32>()) + 1;
        assert!(matches!(
            checked_byte_size::<f32>(overflow_len),
            Err(CuRustError::InvalidInput(_))
        ));
        assert!(matches!(
            checked_byte_size::<f32>(usize::MAX),
            Err(CuRustError::InvalidInput(_))
        ));
    }

    #[test]
    fn device_match_rejects_cross_device_buffers() {
        assert!(validate_device_match(0, 0, "dst").is_ok());
        assert!(matches!(
            validate_device_match(0, 1, "dst"),
            Err(CuRustError::InvalidInput(_))
        ));
    }

    #[test]
    fn env_flag_truthy_parsing() {
        for truthy in ["1", "true", "TRUE", " yes ", "On"] {
            assert!(is_env_flag_truthy(truthy), "expected truthy for {truthy:?}");
        }
        for falsy in ["", "0", "false", "no", "off", "maybe"] {
            assert!(!is_env_flag_truthy(falsy), "expected falsy for {falsy:?}");
        }
    }

    #[test]
    fn cuda_test_requirement_gating() {
        assert_eq!(
            check_cuda_test_requirement(true, false, "t"),
            Ok(CudaTestRequirement::Run)
        );
        assert_eq!(
            check_cuda_test_requirement(true, true, "t"),
            Ok(CudaTestRequirement::Run)
        );
        assert_eq!(
            check_cuda_test_requirement(false, false, "t"),
            Ok(CudaTestRequirement::Skip)
        );
        assert!(matches!(
            check_cuda_test_requirement(false, true, "t"),
            Err(CuRustError::BackendUnavailable { .. })
        ));
    }
}
