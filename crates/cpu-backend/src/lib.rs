use curust_core::{
    validate_axpy_slices, validate_vector_add_slices, BackendCapabilities, BackendKind,
    ComputeBackend, CuRustError, NumericElement, Result, TensorView, TensorViewMut,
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

    /// Computes `y[i] = alpha * x[i] + y[i]` for any supported [`NumericElement`].
    ///
    /// Uses `mul_add` for floats and wrapping arithmetic for signed integers.
    pub fn axpy_typed<T: NumericElement>(&self, alpha: T, x: &[T], y: &mut [T]) -> Result<()> {
        if x.len() != y.len() {
            return Err(CuRustError::LengthMismatch {
                expected: x.len(),
                actual: y.len(),
            });
        }
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = alpha.mul_add_op(xi, *yi);
        }
        Ok(())
    }

    /// Computes `out[i] = a[i] + b[i]` for any supported [`NumericElement`].
    ///
    /// Uses IEEE-754 addition for floats and wrapping arithmetic for signed integers.
    pub fn vector_add_typed<T: NumericElement>(
        &self,
        a: &[T],
        b: &[T],
        out: &mut [T],
    ) -> Result<()> {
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
        for (oi, (&ai, &bi)) in out.iter_mut().zip(a.iter().zip(b.iter())) {
            *oi = ai.add_op(bi);
        }
        Ok(())
    }

    /// Computes elementwise `y = alpha * x + y` over strided tensors of equal shape.
    pub fn tensor_axpy<T: NumericElement>(
        &self,
        alpha: T,
        x: &TensorView<'_, T>,
        y: &mut TensorViewMut<'_, T>,
    ) -> Result<()> {
        x.layout().validate_same_shape(y.layout())?;
        let n = x.numel();
        if n == 0 {
            return Ok(());
        }
        if x.layout().is_contiguous() && y.layout().is_contiguous() {
            let xo = x.offset();
            let yo = y.offset();
            return self.axpy_typed(alpha, &x.data()[xo..xo + n], &mut y.data_mut()[yo..yo + n]);
        }
        let x_layout = x.layout();
        let y_layout = y.layout().clone();
        let x_data = x.data();
        let y_data = y.data_mut();
        for i in 0..n {
            let xi = x_layout.linear_to_offset(i)?;
            let yi = y_layout.linear_to_offset(i)?;
            y_data[yi] = alpha.mul_add_op(x_data[xi], y_data[yi]);
        }
        Ok(())
    }

    /// Computes elementwise `out = a + b` over strided tensors of equal shape.
    pub fn tensor_add<T: NumericElement>(
        &self,
        a: &TensorView<'_, T>,
        b: &TensorView<'_, T>,
        out: &mut TensorViewMut<'_, T>,
    ) -> Result<()> {
        a.layout().validate_same_shape(b.layout())?;
        a.layout().validate_same_shape(out.layout())?;
        let n = a.numel();
        if n == 0 {
            return Ok(());
        }
        if a.layout().is_contiguous() && b.layout().is_contiguous() && out.layout().is_contiguous()
        {
            let ao = a.offset();
            let bo = b.offset();
            let oo = out.offset();
            return self.vector_add_typed(
                &a.data()[ao..ao + n],
                &b.data()[bo..bo + n],
                &mut out.data_mut()[oo..oo + n],
            );
        }
        let a_layout = a.layout();
        let b_layout = b.layout();
        let out_layout = out.layout().clone();
        let a_data = a.data();
        let b_data = b.data();
        let out_data = out.data_mut();
        for i in 0..n {
            let ai = a_layout.linear_to_offset(i)?;
            let bi = b_layout.linear_to_offset(i)?;
            let oi = out_layout.linear_to_offset(i)?;
            out_data[oi] = a_data[ai].add_op(b_data[bi]);
        }
        Ok(())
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
        self.axpy_typed(alpha, x, y)
    }

    fn vector_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        validate_vector_add_slices(a, b, out)?;
        self.vector_add_typed(a, b, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use curust_core::HostTensor;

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

    #[test]
    fn cpu_wrapping_integer_arithmetic() {
        let backend = CpuBackend::new();
        let mut out32 = [0_i32; 2];
        backend
            .vector_add_typed(&[i32::MAX, i32::MIN], &[1, -1], &mut out32)
            .unwrap();
        assert_eq!(out32, [i32::MIN, i32::MAX]);

        let mut y32 = [7_i32, 1];
        backend
            .axpy_typed(3_i32, &[i32::MAX, i32::MIN], &mut y32)
            .unwrap();
        assert_eq!(
            y32,
            [
                3_i32.wrapping_mul(i32::MAX).wrapping_add(7),
                3_i32.wrapping_mul(i32::MIN).wrapping_add(1)
            ]
        );

        let mut y64 = [5_i64];
        backend.axpy_typed(3_i64, &[i64::MAX], &mut y64).unwrap();
        assert_eq!(y64, [3_i64.wrapping_mul(i64::MAX).wrapping_add(5)]);
    }

    #[test]
    fn cpu_strided_and_scalar_tensors() {
        let backend = CpuBackend::new();
        let a = HostTensor::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b =
            HostTensor::from_vec(vec![10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0], vec![3, 2]).unwrap();
        let mut out = HostTensor::zeros(vec![3, 2]).unwrap();
        let a_t = a.view().transpose(0, 1).unwrap();
        backend
            .tensor_add(&a_t, &b.view(), &mut out.view_mut())
            .unwrap();
        assert_eq!(out.as_slice(), &[11.0, 24.0, 32.0, 45.0, 53.0, 66.0]);

        let mut sc_y = HostTensor::scalar(10_i64);
        let sc_x = HostTensor::scalar(4_i64);
        backend
            .tensor_axpy(3_i64, &sc_x.view(), &mut sc_y.view_mut())
            .unwrap();
        assert_eq!(sc_y.get(&[]), Ok(22));
    }
}
