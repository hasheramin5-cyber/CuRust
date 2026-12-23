mod buffer;
mod error;
mod pinned;
mod tensor;

use curust_core::{
    BackendKind, BackendPreference, DType, LaunchConfig, NumericElement, TensorView, TensorViewMut,
};
use curust_sdk::{Executor, ExecutorConfig};
use pyo3::prelude::*;

use crate::buffer::{reject_overlap, AcquiredBuffer};
use crate::error::{map_err, register_exceptions, InvalidInputError, UnsupportedError};
use crate::pinned::{PyCudaStream, PyDeviceBuffer, PyPendingTransfer, PyPinnedBuffer};
use crate::tensor::{PyDType, PyTensor};

/// Wrapper allowing raw pointers derived from live, runtime-pinned, non-overlapping `AcquiredBuffer`s
/// to be moved into `py.detach` while the owning `AcquiredBuffer` stays on the caller stack.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);

// SAFETY: Only constructed inside `dispatch_axpy` / `dispatch_vector_add` where the underlying
// `AcquiredBuffer`s outlive `py.detach`, writable buffers are verified disjoint from all
// inputs and free of internal overlap, and the calling thread waits for completion before dropping
// the `AcquiredBuffer`s.
unsafe impl<T: Send> Send for SendPtr<T> {}

fn extract_scalar<'a, 'py, T>(alpha: &'a Bound<'py, PyAny>) -> PyResult<T>
where
    T: NumericElement + FromPyObject<'a, 'py>,
    T::Error: Into<PyErr>,
{
    alpha.extract::<T>().map_err(Into::into)
}

fn dispatch_axpy<T>(
    py: Python<'_>,
    exec: &Executor,
    alpha: T,
    x_buf: &AcquiredBuffer,
    y_buf: &mut AcquiredBuffer,
) -> PyResult<()>
where
    T: NumericElement,
{
    x_buf
        .layout
        .validate_same_shape(&y_buf.layout)
        .map_err(map_err)?;
    let n = x_buf.layout.numel();
    if n == 0 {
        return Ok(());
    }
    let x_ptr = SendPtr(x_buf.base_ptr.cast::<T>());
    let x_len = x_buf.storage_len;
    let x_layout = &x_buf.layout;
    let y_ptr = SendPtr(y_buf.base_ptr.cast::<T>());
    let y_len = y_buf.storage_len;
    let y_layout = &y_buf.layout;

    if x_layout.is_contiguous() && y_layout.is_contiguous() {
        let xo = x_layout.offset();
        let yo = y_layout.offset();
        py.detach(move || {
            let x_raw = x_ptr;
            let y_raw = y_ptr;
            // SAFETY: `x_buf` and `y_buf` stay alive on the caller stack, do not overlap,
            // match dtype `T`, and `x_raw`/`y_raw` are aligned to `size_of::<T>()`.
            let x_slice = unsafe { std::slice::from_raw_parts(x_raw.0.cast_const(), x_len) };
            // SAFETY: `y_buf` was acquired writable with no overlap.
            let y_slice = unsafe { std::slice::from_raw_parts_mut(y_raw.0, y_len) };
            exec.axpy_typed(alpha, &x_slice[xo..xo + n], &mut y_slice[yo..yo + n])
        })
        .map_err(map_err)
    } else {
        py.detach(move || {
            let x_raw = x_ptr;
            let y_raw = y_ptr;
            // SAFETY: `x_buf` and `y_buf` stay alive and disjoint; layouts were validated.
            let x_slice = unsafe { std::slice::from_raw_parts(x_raw.0.cast_const(), x_len) };
            // SAFETY: `y_buf` is writable, disjoint from `x_buf`, and free of internal overlap.
            let y_slice = unsafe { std::slice::from_raw_parts_mut(y_raw.0, y_len) };
            let x_view = TensorView::new(
                x_slice,
                x_layout.shape().to_vec(),
                x_layout.strides().to_vec(),
                x_layout.offset(),
            )?;
            let mut y_view = TensorViewMut::new(
                y_slice,
                y_layout.shape().to_vec(),
                y_layout.strides().to_vec(),
                y_layout.offset(),
            )?;
            exec.tensor_axpy(alpha, &x_view, &mut y_view)
        })
        .map_err(map_err)
    }
}

fn dispatch_vector_add<T: NumericElement>(
    py: Python<'_>,
    exec: &Executor,
    a_buf: &AcquiredBuffer,
    b_buf: &AcquiredBuffer,
    out_buf: &mut AcquiredBuffer,
) -> PyResult<()> {
    a_buf
        .layout
        .validate_same_shape(&b_buf.layout)
        .map_err(map_err)?;
    a_buf
        .layout
        .validate_same_shape(&out_buf.layout)
        .map_err(map_err)?;
    let n = a_buf.layout.numel();
    if n == 0 {
        return Ok(());
    }
    let a_ptr = SendPtr(a_buf.base_ptr.cast::<T>());
    let a_len = a_buf.storage_len;
    let a_layout = &a_buf.layout;
    let b_ptr = SendPtr(b_buf.base_ptr.cast::<T>());
    let b_len = b_buf.storage_len;
    let b_layout = &b_buf.layout;
    let out_ptr = SendPtr(out_buf.base_ptr.cast::<T>());
    let out_len = out_buf.storage_len;
    let out_layout = &out_buf.layout;

    if a_layout.is_contiguous() && b_layout.is_contiguous() && out_layout.is_contiguous() {
        let ao = a_layout.offset();
        let bo = b_layout.offset();
        let oo = out_layout.offset();
        py.detach(move || {
            let a_raw = a_ptr;
            let b_raw = b_ptr;
            let out_raw = out_ptr;
            // SAFETY: all buffers remain live on the caller stack and match dtype `T`.
            let a_slice = unsafe { std::slice::from_raw_parts(a_raw.0.cast_const(), a_len) };
            // SAFETY: see above.
            let b_slice = unsafe { std::slice::from_raw_parts(b_raw.0.cast_const(), b_len) };
            // SAFETY: `out_buf` was acquired writable and verified disjoint from `a_buf` and `b_buf`.
            let out_slice = unsafe { std::slice::from_raw_parts_mut(out_raw.0, out_len) };
            exec.vector_add_typed(
                &a_slice[ao..ao + n],
                &b_slice[bo..bo + n],
                &mut out_slice[oo..oo + n],
            )
        })
        .map_err(map_err)
    } else {
        py.detach(move || {
            let a_raw = a_ptr;
            let b_raw = b_ptr;
            let out_raw = out_ptr;
            // SAFETY: all buffers remain live on the caller stack and match dtype `T`.
            let a_slice = unsafe { std::slice::from_raw_parts(a_raw.0.cast_const(), a_len) };
            // SAFETY: see above.
            let b_slice = unsafe { std::slice::from_raw_parts(b_raw.0.cast_const(), b_len) };
            // SAFETY: `out_buf` is writable, disjoint from `a_buf` and `b_buf`, and non-aliasing.
            let out_slice = unsafe { std::slice::from_raw_parts_mut(out_raw.0, out_len) };
            let a_view = TensorView::new(
                a_slice,
                a_layout.shape().to_vec(),
                a_layout.strides().to_vec(),
                a_layout.offset(),
            )?;
            let b_view = TensorView::new(
                b_slice,
                b_layout.shape().to_vec(),
                b_layout.strides().to_vec(),
                b_layout.offset(),
            )?;
            let mut out_view = TensorViewMut::new(
                out_slice,
                out_layout.shape().to_vec(),
                out_layout.strides().to_vec(),
                out_layout.offset(),
            )?;
            exec.tensor_add(&a_view, &b_view, &mut out_view)
        })
        .map_err(map_err)
    }
}

/// Hybrid CPU/CUDA executor wrapping `curust_sdk::Executor`.
#[pyclass(name = "Executor")]
pub struct PyExecutor {
    inner: Executor,
}

#[pymethods]
impl PyExecutor {
    #[new]
    #[pyo3(signature = (preference="auto", device_id=0, block_size=256, grid_size=0))]
    pub fn new(
        preference: &str,
        device_id: i32,
        block_size: u32,
        grid_size: u32,
    ) -> PyResult<Self> {
        let pref = match preference.to_ascii_lowercase().as_str() {
            "auto" => BackendPreference::Auto,
            "cpu" => BackendPreference::Cpu,
            "cuda" | "gpu" => BackendPreference::Cuda,
            _ => {
                return Err(InvalidInputError::new_err(format!(
                    "invalid backend preference '{preference}'; expected 'auto', 'cpu', or 'cuda'"
                )));
            }
        };
        let cfg = ExecutorConfig {
            preference: pref,
            device_id,
            launch_config: LaunchConfig {
                block_size,
                grid_size,
            },
        };
        let inner = Executor::with_config(cfg).map_err(map_err)?;
        Ok(Self { inner })
    }

    #[getter]
    pub fn active_backend(&self) -> &'static str {
        match self.inner.active_backend() {
            BackendKind::Cpu => "cpu",
            BackendKind::Cuda => "cuda",
        }
    }

    #[getter]
    pub fn device_name(&self) -> String {
        self.inner.capabilities().device_name
    }

    #[getter]
    pub fn device_count(&self) -> usize {
        self.inner.capabilities().device_count
    }

    #[getter]
    pub fn max_threads_per_block(&self) -> Option<i32> {
        self.inner.capabilities().max_threads_per_block
    }

    /// Computes in-place `y = alpha * x + y` over contiguous or strided PEP 3118 buffers.
    pub fn axpy(
        &self,
        py: Python<'_>,
        alpha: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let x_buf = AcquiredBuffer::acquire(x, false)?;
        let mut y_buf = AcquiredBuffer::acquire(y, true)?;
        if x_buf.dtype != y_buf.dtype {
            return Err(InvalidInputError::new_err(format!(
                "dtype mismatch: x is {}, y is {}",
                x_buf.dtype.name(),
                y_buf.dtype.name()
            )));
        }
        reject_overlap(&y_buf, &[("x", &x_buf)])?;

        match x_buf.dtype {
            DType::F32 => {
                let a = extract_scalar::<f32>(alpha)?;
                dispatch_axpy(py, &self.inner, a, &x_buf, &mut y_buf)
            }
            DType::F64 => {
                let a = extract_scalar::<f64>(alpha)?;
                dispatch_axpy(py, &self.inner, a, &x_buf, &mut y_buf)
            }
            DType::I32 => {
                let a = extract_scalar::<i32>(alpha)?;
                dispatch_axpy(py, &self.inner, a, &x_buf, &mut y_buf)
            }
            DType::I64 => {
                let a = extract_scalar::<i64>(alpha)?;
                dispatch_axpy(py, &self.inner, a, &x_buf, &mut y_buf)
            }
            DType::Custom => Err(UnsupportedError::new_err("unsupported dtype")),
        }
    }

    /// Computes `out = a + b` over contiguous or strided PEP 3118 buffers.
    ///
    /// When `out` is provided, writes into `out` in place and returns `None`.
    /// When `out` is `None`, allocates and returns a new contiguous `Tensor`.
    #[pyo3(signature = (a, b, out=None))]
    pub fn vector_add(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        out: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<Py<PyTensor>>> {
        let a_buf = AcquiredBuffer::acquire(a, false)?;
        let b_buf = AcquiredBuffer::acquire(b, false)?;
        if a_buf.dtype != b_buf.dtype {
            return Err(InvalidInputError::new_err(format!(
                "dtype mismatch: a is {}, b is {}",
                a_buf.dtype.name(),
                b_buf.dtype.name()
            )));
        }
        a_buf
            .layout
            .validate_same_shape(&b_buf.layout)
            .map_err(map_err)?;

        if let Some(out_obj) = out {
            let mut out_buf = AcquiredBuffer::acquire(out_obj, true)?;
            if out_buf.dtype != a_buf.dtype {
                return Err(InvalidInputError::new_err(format!(
                    "dtype mismatch: inputs are {}, out is {}",
                    a_buf.dtype.name(),
                    out_buf.dtype.name()
                )));
            }
            reject_overlap(&out_buf, &[("a", &a_buf), ("b", &b_buf)])?;
            match a_buf.dtype {
                DType::F32 => {
                    dispatch_vector_add::<f32>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
                }
                DType::F64 => {
                    dispatch_vector_add::<f64>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
                }
                DType::I32 => {
                    dispatch_vector_add::<i32>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
                }
                DType::I64 => {
                    dispatch_vector_add::<i64>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
                }
                DType::Custom => return Err(UnsupportedError::new_err("unsupported dtype")),
            }
            return Ok(None);
        }

        let out_tensor = PyTensor::zeros_with_dtype(a_buf.layout.shape().to_vec(), a_buf.dtype)?;
        let out_py = Py::new(py, out_tensor)?;
        let out_any = out_py.bind(py).as_any();
        let mut out_buf = AcquiredBuffer::acquire(out_any, true)?;
        match a_buf.dtype {
            DType::F32 => {
                dispatch_vector_add::<f32>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
            }
            DType::F64 => {
                dispatch_vector_add::<f64>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
            }
            DType::I32 => {
                dispatch_vector_add::<i32>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
            }
            DType::I64 => {
                dispatch_vector_add::<i64>(py, &self.inner, &a_buf, &b_buf, &mut out_buf)?
            }
            DType::Custom => return Err(UnsupportedError::new_err("unsupported dtype")),
        }
        drop(out_buf);
        Ok(Some(out_py))
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Executor(backend='{}', device='{}')",
            self.active_backend(),
            self.device_name()
        )
    }
}

/// Returns `True` if the native CUDA bridge is compiled and at least one CUDA device is visible.
#[pyfunction]
fn is_cuda_available() -> bool {
    curust_sdk::is_cuda_available()
}

/// Returns the number of CUDA devices visible to this build (0 when CPU-only or unavailable).
#[pyfunction]
fn device_count() -> PyResult<usize> {
    curust_sdk::device_count().map_err(map_err)
}

#[pymodule]
fn _curust(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    register_exceptions(py, m)?;
    m.add_class::<PyDType>()?;
    m.add_class::<PyTensor>()?;
    m.add_class::<PyPinnedBuffer>()?;
    m.add_class::<PyDeviceBuffer>()?;
    m.add_class::<PyPendingTransfer>()?;
    m.add_class::<PyCudaStream>()?;
    m.add_class::<PyExecutor>()?;
    m.add_function(wrap_pyfunction!(is_cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(device_count, m)?)?;
    Ok(())
}
