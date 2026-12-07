use crate::backend::LaunchConfig;
use crate::error::{CuRustError, Result};

/// Maximum threads per CUDA block supported by standard NVIDIA architectures.
pub const MAX_BLOCK_SIZE: u32 = 1024;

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

/// Validates kernel launch geometry before crossing the FFI boundary.
pub fn validate_launch_config(config: LaunchConfig) -> Result<()> {
    if config.block_size == 0 || config.block_size > MAX_BLOCK_SIZE {
        return Err(CuRustError::InvalidInput(format!(
            "block_size must be in 1..={MAX_BLOCK_SIZE}, got {}",
            config.block_size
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
            block_size: 0,
            grid_size: 0
        })
        .is_err());
        assert!(validate_launch_config(LaunchConfig {
            block_size: 2048,
            grid_size: 0
        })
        .is_err());
    }
}
