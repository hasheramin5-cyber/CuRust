pub use curust_core::{
    as_device_bytes, as_device_bytes_mut, assert_device_layout, dtype_of, validate_kernel_dtype,
    validate_layout_match, validate_type_layout, BackendCapabilities, BackendKind,
    BackendPreference, ComputeBackend, CuRustError, CurustRawDType, DType, DeviceCopy, FieldLayout,
    HostTensor, LaunchConfig, MemoryOrder, NumericElement, Pod, Result, TensorLayout, TensorView,
    TensorViewMut, TypeLayout, Zeroable, MAX_SUPPORTED_ALIGN, MAX_TENSOR_RANK,
};
pub use curust_cpu_backend::CpuBackend;
pub use curust_cuda_backend::{
    device_count, device_info, is_cuda_available, validate_type_layout_ffi, BufferPoolStats,
    CudaBackend, CudaContext, CudaDeviceBuffer, CudaEvent, CudaStream, DeviceBuffer,
    DeviceBufferPool, EventGuardedBuffer, PendingTransfer, PinnedBuffer, PooledDeviceBuffer,
    StreamLease, StreamPool, StreamPoolConfig, StreamPoolStats, TransferDirection, TransferError,
};

/// Configuration for initializing a CuRust hybrid [`Executor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutorConfig {
    /// Backend selection policy (`Auto`, `Cpu`, or `Cuda`).
    pub preference: BackendPreference,
    /// Target CUDA device index (used when CUDA is selected or probed).
    pub device_id: i32,
    /// CUDA kernel launch geometry configuration.
    pub launch_config: LaunchConfig,
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        Self {
            preference: BackendPreference::Auto,
            device_id: 0,
            launch_config: LaunchConfig::default(),
        }
    }
}

enum ActiveBackend {
    Cpu(CpuBackend),
    Cuda(Box<CudaBackend>),
}

/// High-level CuRust execution facade supporting hybrid CPU/GPU dispatch.
pub struct Executor {
    backend: ActiveBackend,
}

impl Executor {
    /// Creates an [`Executor`] using the given backend preference and default device/launch settings.
    pub fn new(preference: BackendPreference) -> Result<Self> {
        Self::with_config(ExecutorConfig {
            preference,
            ..ExecutorConfig::default()
        })
    }

    /// Creates an [`Executor`] from an explicit [`ExecutorConfig`].
    pub fn with_config(config: ExecutorConfig) -> Result<Self> {
        match config.preference {
            BackendPreference::Cpu => Ok(Self {
                backend: ActiveBackend::Cpu(CpuBackend::new()),
            }),
            BackendPreference::Cuda => {
                let cuda = CudaBackend::with_launch_config(config.device_id, config.launch_config)?;
                Ok(Self {
                    backend: ActiveBackend::Cuda(Box::new(cuda)),
                })
            }
            BackendPreference::Auto => {
                if is_cuda_available() {
                    if let Ok(cuda) =
                        CudaBackend::with_launch_config(config.device_id, config.launch_config)
                    {
                        return Ok(Self {
                            backend: ActiveBackend::Cuda(Box::new(cuda)),
                        });
                    }
                }
                Ok(Self {
                    backend: ActiveBackend::Cpu(CpuBackend::new()),
                })
            }
        }
    }

    /// Returns the active [`BackendKind`] selected by this executor.
    #[must_use]
    pub fn active_backend(&self) -> BackendKind {
        match &self.backend {
            ActiveBackend::Cpu(b) => b.kind(),
            ActiveBackend::Cuda(b) => b.kind(),
        }
    }

    /// Returns capability metadata for the active backend.
    #[must_use]
    pub fn capabilities(&self) -> BackendCapabilities {
        match &self.backend {
            ActiveBackend::Cpu(b) => b.capabilities(),
            ActiveBackend::Cuda(b) => b.capabilities(),
        }
    }

    /// Returns a reference to the underlying [`CudaBackend`] when running on CUDA.
    #[must_use]
    pub fn as_cuda(&self) -> Option<&CudaBackend> {
        match &self.backend {
            ActiveBackend::Cuda(b) => Some(b),
            ActiveBackend::Cpu(_) => None,
        }
    }

    /// Executes `y[i] = alpha * x[i] + y[i]` on the active backend.
    pub fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()> {
        match &self.backend {
            ActiveBackend::Cpu(b) => b.axpy(alpha, x, y),
            ActiveBackend::Cuda(b) => b.axpy(alpha, x, y),
        }
    }

    /// Executes `out[i] = a[i] + b[i]` on the active backend.
    pub fn vector_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        match &self.backend {
            ActiveBackend::Cpu(backend) => backend.vector_add(a, b, out),
            ActiveBackend::Cuda(backend) => backend.vector_add(a, b, out),
        }
    }

    /// Executes `y[i] = alpha * x[i] + y[i]` for any supported [`NumericElement`].
    pub fn axpy_typed<T: NumericElement>(&self, alpha: T, x: &[T], y: &mut [T]) -> Result<()> {
        match &self.backend {
            ActiveBackend::Cpu(b) => b.axpy_typed(alpha, x, y),
            ActiveBackend::Cuda(b) => b.axpy_typed(alpha, x, y),
        }
    }

    /// Executes `out[i] = a[i] + b[i]` for any supported [`NumericElement`].
    pub fn vector_add_typed<T: NumericElement>(
        &self,
        a: &[T],
        b: &[T],
        out: &mut [T],
    ) -> Result<()> {
        match &self.backend {
            ActiveBackend::Cpu(b_cpu) => b_cpu.vector_add_typed(a, b, out),
            ActiveBackend::Cuda(b_gpu) => b_gpu.vector_add_typed(a, b, out),
        }
    }

    /// Executes elementwise `y = alpha * x + y` on strided tensors of equal shape.
    pub fn tensor_axpy<T: NumericElement>(
        &self,
        alpha: T,
        x: &TensorView<'_, T>,
        y: &mut TensorViewMut<'_, T>,
    ) -> Result<()> {
        match &self.backend {
            ActiveBackend::Cpu(b) => b.tensor_axpy(alpha, x, y),
            ActiveBackend::Cuda(b) => b.tensor_axpy(alpha, x, y),
        }
    }

    /// Executes elementwise `out = a + b` on strided tensors of equal shape.
    pub fn tensor_add<T: NumericElement>(
        &self,
        a: &TensorView<'_, T>,
        b: &TensorView<'_, T>,
        out: &mut TensorViewMut<'_, T>,
    ) -> Result<()> {
        match &self.backend {
            ActiveBackend::Cpu(b_cpu) => b_cpu.tensor_add(a, b, out),
            ActiveBackend::Cuda(b_gpu) => b_gpu.tensor_add(a, b, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_executor_runs_successfully() {
        let exec = Executor::new(BackendPreference::Cpu).unwrap();
        assert_eq!(exec.active_backend(), BackendKind::Cpu);
        assert!(exec.capabilities().available);

        let x = [1.0_f32, 2.0, 3.0];
        let mut y = [4.0_f32, 5.0, 6.0];
        exec.axpy(2.0, &x, &mut y).unwrap();
        assert_eq!(y, [6.0, 9.0, 12.0]);
    }

    #[test]
    fn auto_executor_never_fails_when_cpu_is_available() {
        let exec = Executor::new(BackendPreference::Auto).unwrap();
        let a = [1.0_f32, 2.0, 3.0, 4.0];
        let b = [10.0_f32, 20.0, 30.0, 40.0];
        let mut out = [0.0_f32; 4];
        exec.vector_add(&a, &b, &mut out).unwrap();
        assert_eq!(out, [11.0, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn explicit_cuda_request_reports_clean_error_when_unavailable() {
        if !is_cuda_available() {
            let res = Executor::new(BackendPreference::Cuda);
            assert!(matches!(res, Err(CuRustError::BackendUnavailable { .. })));
        }
    }
}
