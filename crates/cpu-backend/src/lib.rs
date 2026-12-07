use curust_core::{
    validate_axpy_slices, validate_vector_add_slices, BackendCapabilities, BackendKind,
    ComputeBackend, Result,
};

/// Pure-Rust CPU execution backend.
///
/// Provides a deterministic, dependency-free baseline and fallback path
/// when CUDA hardware or toolchains are unavailable.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl CpuBackend {
    /// Creates a new CPU backend instance.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl ComputeBackend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> BackendCapabilities {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        BackendCapabilities {
            kind: BackendKind::Cpu,
            available: true,
            device_name: format!("Host CPU ({threads} logical threads)"),
            device_count: 1,
            compute_capability: None,
            total_memory_bytes: None,
            max_threads_per_block: None,
        }
    }

    fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()> {
        validate_axpy_slices(x, y)?;
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = alpha.mul_add(xi, *yi);
        }
        Ok(())
    }

    fn vector_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        validate_vector_add_slices(a, b, out)?;
        for (oi, (&ai, &bi)) in out.iter_mut().zip(a.iter().zip(b.iter())) {
            *oi = ai + bi;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use curust_core::CuRustError;

    #[test]
    fn cpu_axpy_computes_expected_values() {
        let backend = CpuBackend::new();
        let x = [1.0_f32, 2.0, -3.0, 0.5];
        let mut y = [10.0_f32, 20.0, 30.0, 40.0];
        backend.axpy(2.5, &x, &mut y).unwrap();
        assert_eq!(y, [12.5, 25.0, 22.5, 41.25]);
    }

    #[test]
    fn cpu_vector_add_computes_expected_values() {
        let backend = CpuBackend::new();
        let a = [1.0_f32, -2.0, 3.5];
        let b = [4.0_f32, 2.0, 1.5];
        let mut out = [0.0_f32; 3];
        backend.vector_add(&a, &b, &mut out).unwrap();
        assert_eq!(out, [5.0, 0.0, 5.0]);
    }

    #[test]
    fn cpu_handles_empty_slices() {
        let backend = CpuBackend::new();
        let mut y: [f32; 0] = [];
        backend.axpy(2.0, &[], &mut y).unwrap();
        let mut out: [f32; 0] = [];
        backend.vector_add(&[], &[], &mut out).unwrap();
    }

    #[test]
    fn cpu_rejects_mismatched_lengths() {
        let backend = CpuBackend::new();
        let mut y = [1.0_f32];
        assert_eq!(
            backend.axpy(1.0, &[1.0, 2.0], &mut y),
            Err(CuRustError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
    }
}
