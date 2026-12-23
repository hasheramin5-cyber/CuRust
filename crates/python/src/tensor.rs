use std::ffi::c_int;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use curust_core::{DType, HostTensor, MemoryOrder, TensorLayout};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::buffer::{copy_to_contiguous_vec, dtype_to_pep3118, AcquiredBuffer};
use crate::error::{map_err, InvalidInputError, UnsupportedError};

/// Numeric element type supported by CuRust kernels and tensors.
#[pyclass(name = "DType", frozen, eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyDType {
    pub inner: DType,
}

#[pymethods]
impl PyDType {
    #[classattr]
    #[allow(non_snake_case)]
    pub const F32: Self = Self { inner: DType::F32 };

    #[classattr]
    #[allow(non_snake_case)]
    pub const F64: Self = Self { inner: DType::F64 };

    #[classattr]
    #[allow(non_snake_case)]
    pub const I32: Self = Self { inner: DType::I32 };

    #[classattr]
    #[allow(non_snake_case)]
    pub const I64: Self = Self { inner: DType::I64 };

    #[staticmethod]
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(name: &str) -> PyResult<Self> {
        let lower = name.to_ascii_lowercase();
        let inner = match lower.as_str() {
            "f32" | "float32" | "float" | "f" => DType::F32,
            "f64" | "float64" | "double" | "d" => DType::F64,
            "i32" | "int32" | "i" => DType::I32,
            "i64" | "int64" | "q" => DType::I64,
            _ => {
                return Err(UnsupportedError::new_err(format!(
                    "unsupported dtype '{name}'; expected one of f32, f64, i32, i64"
                )));
            }
        };
        Ok(Self { inner })
    }

    #[getter]
    pub fn name(&self) -> &'static str {
        self.inner.name()
    }

    #[getter]
    pub fn itemsize(&self) -> usize {
        self.inner.fixed_size().unwrap_or(0)
    }

    #[getter]
    pub fn format(&self) -> &'static str {
        dtype_to_pep3118(self.inner).to_str().unwrap_or("B")
    }

    pub fn __repr__(&self) -> String {
        format!("DType.{}", self.inner.name().to_ascii_uppercase())
    }
}

pub enum TensorStorage {
    F32(HostTensor<f32>),
    F64(HostTensor<f64>),
    I32(HostTensor<i32>),
    I64(HostTensor<i64>),
}

impl TensorStorage {
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
        }
    }

    pub fn layout(&self) -> &TensorLayout {
        match self {
            Self::F32(t) => t.layout(),
            Self::F64(t) => t.layout(),
            Self::I32(t) => t.layout(),
            Self::I64(t) => t.layout(),
        }
    }

    pub fn raw_buf_ptr(&self) -> *mut u8 {
        match self {
            Self::F32(t) => t.as_slice().as_ptr().cast_mut().cast::<u8>(),
            Self::F64(t) => t.as_slice().as_ptr().cast_mut().cast::<u8>(),
            Self::I32(t) => t.as_slice().as_ptr().cast_mut().cast::<u8>(),
            Self::I64(t) => t.as_slice().as_ptr().cast_mut().cast::<u8>(),
        }
    }

    pub fn byte_len(&self) -> usize {
        let itemsize = self.dtype().fixed_size().unwrap_or(0);
        self.layout().numel() * itemsize
    }
}

/// Owned contiguous N-dimensional host tensor supporting the CPython buffer protocol
/// (zero-copy mutable views via `np.asarray(tensor)` and `memoryview(tensor)`).
#[pyclass(name = "Tensor")]
pub struct PyTensor {
    storage: TensorStorage,
    shape_buf: Box<[ffi::Py_ssize_t]>,
    strides_buf: Box<[ffi::Py_ssize_t]>,
    export_count: AtomicUsize,
}

impl PyTensor {
    pub fn from_storage(storage: TensorStorage) -> PyResult<Self> {
        let itemsize = storage.dtype().fixed_size().unwrap_or(0) as ffi::Py_ssize_t;
        let shape_buf: Box<[ffi::Py_ssize_t]> = storage
            .layout()
            .shape()
            .iter()
            .map(|&d| d as ffi::Py_ssize_t)
            .collect();
        let strides_buf: Box<[ffi::Py_ssize_t]> = storage
            .layout()
            .strides()
            .iter()
            .map(|&s| (s as ffi::Py_ssize_t) * itemsize)
            .collect();
        Ok(Self {
            storage,
            shape_buf,
            strides_buf,
            export_count: AtomicUsize::new(0),
        })
    }

    pub fn zeros_with_dtype(shape: Vec<usize>, dtype: DType) -> PyResult<Self> {
        let storage = match dtype {
            DType::F32 => TensorStorage::F32(HostTensor::<f32>::zeros(shape).map_err(map_err)?),
            DType::F64 => TensorStorage::F64(HostTensor::<f64>::zeros(shape).map_err(map_err)?),
            DType::I32 => TensorStorage::I32(HostTensor::<i32>::zeros(shape).map_err(map_err)?),
            DType::I64 => TensorStorage::I64(HostTensor::<i64>::zeros(shape).map_err(map_err)?),
            DType::Custom => {
                return Err(UnsupportedError::new_err(
                    "custom dtypes are not supported for Tensor",
                ));
            }
        };
        Self::from_storage(storage)
    }

    pub fn storage_ref(&self) -> &TensorStorage {
        &self.storage
    }

    pub fn has_active_exports(&self) -> bool {
        self.export_count.load(Ordering::Acquire) > 0
    }
}

#[pymethods]
impl PyTensor {
    #[staticmethod]
    #[pyo3(signature = (shape, dtype=None))]
    pub fn zeros(shape: Vec<usize>, dtype: Option<PyDType>) -> PyResult<Self> {
        let dt = dtype.map_or(DType::F32, |d| d.inner);
        Self::zeros_with_dtype(shape, dt)
    }

    /// Creates an owned contiguous `Tensor` by copying data from any PEP 3118 buffer object
    /// (including strided or negative-stride NumPy arrays).
    #[staticmethod]
    pub fn from_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let buf = AcquiredBuffer::acquire(obj, false)?;
        let shape = buf.layout.shape().to_vec();
        let storage = match buf.dtype {
            DType::F32 => {
                let data = copy_to_contiguous_vec::<f32>(&buf)?;
                TensorStorage::F32(HostTensor::from_vec(data, shape).map_err(map_err)?)
            }
            DType::F64 => {
                let data = copy_to_contiguous_vec::<f64>(&buf)?;
                TensorStorage::F64(HostTensor::from_vec(data, shape).map_err(map_err)?)
            }
            DType::I32 => {
                let data = copy_to_contiguous_vec::<i32>(&buf)?;
                TensorStorage::I32(HostTensor::from_vec(data, shape).map_err(map_err)?)
            }
            DType::I64 => {
                let data = copy_to_contiguous_vec::<i64>(&buf)?;
                TensorStorage::I64(HostTensor::from_vec(data, shape).map_err(map_err)?)
            }
            DType::Custom => {
                return Err(UnsupportedError::new_err("unsupported custom dtype"));
            }
        };
        Self::from_storage(storage)
    }

    /// Alias for [`Self::from_buffer`] that explicitly copies a NumPy array into a `Tensor`.
    #[staticmethod]
    pub fn from_numpy(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_buffer(obj)
    }

    #[getter]
    pub fn shape(&self) -> Vec<usize> {
        self.storage.layout().shape().to_vec()
    }

    /// Element strides (in number of elements, not bytes).
    #[getter]
    pub fn strides(&self) -> Vec<isize> {
        self.storage.layout().strides().to_vec()
    }

    #[getter]
    pub fn byte_strides(&self) -> Vec<isize> {
        self.strides_buf.to_vec()
    }

    #[getter]
    pub fn ndim(&self) -> usize {
        self.storage.layout().rank()
    }

    #[getter]
    pub fn numel(&self) -> usize {
        self.storage.layout().numel()
    }

    #[getter]
    pub fn dtype(&self) -> PyDType {
        PyDType {
            inner: self.storage.dtype(),
        }
    }

    #[getter]
    pub fn itemsize(&self) -> usize {
        self.storage.dtype().fixed_size().unwrap_or(0)
    }

    #[getter]
    pub fn is_contiguous(&self) -> bool {
        self.storage
            .layout()
            .is_contiguous_in(MemoryOrder::RowMajor)
    }

    #[getter]
    pub fn export_count(&self) -> usize {
        self.export_count.load(Ordering::Acquire)
    }

    /// Returns a flat Python list copy of the tensor elements in row-major order.
    pub fn to_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        match &self.storage {
            TensorStorage::F32(t) => PyList::new(py, t.as_slice()),
            TensorStorage::F64(t) => PyList::new(py, t.as_slice()),
            TensorStorage::I32(t) => PyList::new(py, t.as_slice()),
            TensorStorage::I64(t) => PyList::new(py, t.as_slice()),
        }
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Tensor(shape={:?}, dtype={})",
            self.storage.layout().shape(),
            self.storage.dtype().name()
        )
    }

    /// Exports a zero-copy mutable PEP 3118 buffer view over the tensor storage.
    ///
    /// # Safety
    /// CPython invokes this with a valid non-null `view` pointer while holding the GIL.
    /// `shape_buf` and `strides_buf` are heap-allocated slices with stable addresses for the
    /// lifetime of `slf`, and `Py_INCREF(slf)` pins `slf` until `__releasebuffer__`.
    pub unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(InvalidInputError::new_err(
                "null Py_buffer pointer in __getbuffer__",
            ));
        }
        let this = slf.borrow();
        let dtype = this.storage.dtype();
        let itemsize = dtype.fixed_size().unwrap_or(0) as ffi::Py_ssize_t;
        let ndim = this.shape_buf.len() as c_int;
        let buf_ptr = this.storage.raw_buf_ptr();
        let byte_len = this.storage.byte_len() as ffi::Py_ssize_t;

        // SAFETY: `view` is non-null per caller contract; `shape_buf`/`strides_buf` remain live
        // and unmoved because `Py_INCREF(slf)` keeps `slf` alive until `__releasebuffer__`.
        unsafe {
            (*view).buf = buf_ptr.cast();
            (*view).len = byte_len;
            (*view).readonly = 0;
            (*view).itemsize = itemsize;
            (*view).format = if (flags & ffi::PyBUF_FORMAT) != 0 {
                dtype_to_pep3118(dtype).as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).ndim = ndim;
            (*view).shape = if ndim > 0 {
                this.shape_buf.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).strides = if ndim > 0 {
                this.strides_buf.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = ptr::null_mut();
            (*view).obj = slf.as_ptr();
            ffi::Py_INCREF(slf.as_ptr());
        }
        this.export_count.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Decrements the active buffer export count when CPython releases a view.
    ///
    /// # Safety
    /// Called by CPython when releasing a `Py_buffer` previously populated by `__getbuffer__`.
    pub unsafe fn __releasebuffer__(slf: Bound<'_, Self>, _view: *mut ffi::Py_buffer) {
        let this = slf.borrow();
        let prev = this.export_count.load(Ordering::Acquire);
        if prev > 0 {
            this.export_count.fetch_sub(1, Ordering::AcqRel);
        }
    }
}
