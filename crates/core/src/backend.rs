use crate::error::Result;

/// Execution backend identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cpu,
    Cuda,
}

/// User-facing backend selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendPreference {
    /// Prefer CUDA if available at runtime, otherwise fall back to CPU.
    #[default]
    Auto,
    /// Force CPU execution.
    Cpu,
    /// Require CUDA execution; fail if no compatible CUDA device is available.
    Cuda,
}

/// Configurable CUDA kernel launch geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    /// Threads per block (default: 256).
    pub block_size: u32,
    /// Blocks per grid (`0` lets the native bridge derive grid size from element count).
    pub grid_size: u32,
}

impl Default for LaunchConfig {
    fn default() -> Self {
        Self {
            block_size: 256,
            grid_size: 0,
        }
    }
}

/// Runtime capability metadata reported by a backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub available: bool,
    pub device_name: String,
    pub device_count: usize,
    pub compute_capability: Option<(i32, i32)>,
    pub total_memory_bytes: Option<u64>,
    pub max_threads_per_block: Option<i32>,
}

/// Backend-independent computational contract.
pub trait ComputeBackend: Send + Sync {
    /// Returns the concrete backend kind.
    fn kind(&self) -> BackendKind;

    /// Returns capability metadata for this backend instance.
    fn capabilities(&self) -> BackendCapabilities;

    /// Computes `y[i] = alpha * x[i] + y[i]` for all elements.
    fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) -> Result<()>;

    /// Computes `out[i] = a[i] + b[i]` for all elements.
    fn vector_add(&self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()>;
}
