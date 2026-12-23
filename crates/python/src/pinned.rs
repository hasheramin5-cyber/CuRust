use std::ffi::c_int;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use curust_core::DType;
use curust_cuda_backend::{
    CudaStream, DeviceBuffer, PendingTransfer, PinnedBuffer, TransferDirection,
};
use pyo3::ffi;
use pyo3::prelude::*;

use crate::buffer::{copy_to_contiguous_vec, dtype_to_pep3118, AcquiredBuffer};
use crate::error::{map_err, InvalidInputError, UnsupportedError};
use crate::tensor::PyDType;

pub enum PinnedStorage {
    F32(PinnedBuffer<f32>),
    F64(PinnedBuffer<f64>),
    I32(PinnedBuffer<i32>),
    I64(PinnedBuffer<i64>),
}

impl PinnedStorage {
    fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(b) => b.len(),
            Self::F64(b) => b.len(),
            Self::I32(b) => b.len(),
            Self::I64(b) => b.len(),
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::F32(b) => b.byte_len(),
            Self::F64(b) => b.byte_len(),
            Self::I32(b) => b.byte_len(),
            Self::I64(b) => b.byte_len(),
        }
    }

    fn device_id(&self) -> i32 {
        match self {
            Self::F32(b) => b.device_id(),
            Self::F64(b) => b.device_id(),
            Self::I32(b) => b.device_id(),
            Self::I64(b) => b.device_id(),
        }
    }

    fn raw_buf_ptr(&self) -> *mut u8 {
        match self {
            Self::F32(b) => b.as_slice().as_ptr().cast_mut().cast::<u8>(),
            Self::F64(b) => b.as_slice().as_ptr().cast_mut().cast::<u8>(),
            Self::I32(b) => b.as_slice().as_ptr().cast_mut().cast::<u8>(),
            Self::I64(b) => b.as_slice().as_ptr().cast_mut().cast::<u8>(),
        }
    }
}

pub enum DeviceStorage {
    F32(DeviceBuffer<f32>),
    F64(DeviceBuffer<f64>),
    I32(DeviceBuffer<i32>),
    I64(DeviceBuffer<i64>),
}

impl DeviceStorage {
    fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(b) => b.len(),
            Self::F64(b) => b.len(),
            Self::I32(b) => b.len(),
            Self::I64(b) => b.len(),
        }
    }

    fn device_id(&self) -> i32 {
        match self {
            Self::F32(b) => b.device_id(),
            Self::F64(b) => b.device_id(),
            Self::I32(b) => b.device_id(),
            Self::I64(b) => b.device_id(),
        }
    }
}

enum PendingStorage {
    F32(PendingTransfer<f32>),
    F64(PendingTransfer<f64>),
    I32(PendingTransfer<i32>),
    I64(PendingTransfer<i64>),
}

impl PendingStorage {
    fn direction(&self) -> TransferDirection {
        match self {
            Self::F32(p) => p.direction(),
            Self::F64(p) => p.direction(),
            Self::I32(p) => p.direction(),
            Self::I64(p) => p.direction(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(p) => p.len(),
            Self::F64(p) => p.len(),
            Self::I32(p) => p.len(),
            Self::I64(p) => p.len(),
        }
    }

    fn device_id(&self) -> i32 {
        match self {
            Self::F32(p) => p.device_id(),
            Self::F64(p) => p.device_id(),
            Self::I32(p) => p.device_id(),
            Self::I64(p) => p.device_id(),
        }
    }

    fn is_ready(&mut self) -> curust_core::Result<bool> {
        match self {
            Self::F32(p) => p.is_ready(),
            Self::F64(p) => p.is_ready(),
            Self::I32(p) => p.is_ready(),
            Self::I64(p) => p.is_ready(),
        }
    }

    fn wait(self) -> curust_core::Result<(PinnedStorage, DeviceStorage)> {
        match self {
            Self::F32(p) => p
                .wait()
                .map(|(h, d)| (PinnedStorage::F32(h), DeviceStorage::F32(d))),
            Self::F64(p) => p
                .wait()
                .map(|(h, d)| (PinnedStorage::F64(h), DeviceStorage::F64(d))),
            Self::I32(p) => p
                .wait()
                .map(|(h, d)| (PinnedStorage::I32(h), DeviceStorage::I32(d))),
            Self::I64(p) => p
                .wait()
                .map(|(h, d)| (PinnedStorage::I64(h), DeviceStorage::I64(d))),
        }
    }
}

/// Safe page-locked host buffer supporting zero-copy PEP 3118 views while NOT in flight.
///
/// Async transfers reject buffers that have active `memoryview`/NumPy views, and move the
/// underlying handle out into [`PyPendingTransfer`] until `wait()` completes.
#[pyclass(name = "PinnedBuffer")]
pub struct PyPinnedBuffer {
    pub(crate) inner: Mutex<Option<PinnedStorage>>,
    shape_buf: Box<[ffi::Py_ssize_t]>,
    strides_buf: Box<[ffi::Py_ssize_t]>,
    export_count: AtomicUsize,
}

impl PyPinnedBuffer {
    fn from_storage(storage: PinnedStorage) -> Self {
        let len = storage.len() as ffi::Py_ssize_t;
        let itemsize = storage.dtype().fixed_size().unwrap_or(0) as ffi::Py_ssize_t;
        Self {
            inner: Mutex::new(Some(storage)),
            shape_buf: Box::new([len]),
            strides_buf: Box::new([itemsize]),
            export_count: AtomicUsize::new(0),
        }
    }
}

#[pymethods]
impl PyPinnedBuffer {
    #[staticmethod]
    #[pyo3(signature = (length, dtype=None, device_id=0))]
    pub fn zeros(length: usize, dtype: Option<PyDType>, device_id: i32) -> PyResult<Self> {
        let dt = dtype.map_or(DType::F32, |d| d.inner);
        let storage = match dt {
            DType::F32 => PinnedStorage::F32(
                PinnedBuffer::<f32>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::F64 => PinnedStorage::F64(
                PinnedBuffer::<f64>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::I32 => PinnedStorage::I32(
                PinnedBuffer::<i32>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::I64 => PinnedStorage::I64(
                PinnedBuffer::<i64>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::Custom => {
                return Err(UnsupportedError::new_err(
                    "custom dtypes are not supported for PinnedBuffer",
                ));
            }
        };
        Ok(Self::from_storage(storage))
    }

    /// Allocates pinned host memory and copies data from any PEP 3118 buffer object.
    #[staticmethod]
    #[pyo3(signature = (obj, device_id=0))]
    pub fn from_buffer(obj: &Bound<'_, PyAny>, device_id: i32) -> PyResult<Self> {
        let buf = AcquiredBuffer::acquire(obj, false)?;
        let storage = match buf.dtype {
            DType::F32 => {
                let data = copy_to_contiguous_vec::<f32>(&buf)?;
                PinnedStorage::F32(
                    PinnedBuffer::from_slice_on_device(device_id, &data).map_err(map_err)?,
                )
            }
            DType::F64 => {
                let data = copy_to_contiguous_vec::<f64>(&buf)?;
                PinnedStorage::F64(
                    PinnedBuffer::from_slice_on_device(device_id, &data).map_err(map_err)?,
                )
            }
            DType::I32 => {
                let data = copy_to_contiguous_vec::<i32>(&buf)?;
                PinnedStorage::I32(
                    PinnedBuffer::from_slice_on_device(device_id, &data).map_err(map_err)?,
                )
            }
            DType::I64 => {
                let data = copy_to_contiguous_vec::<i64>(&buf)?;
                PinnedStorage::I64(
                    PinnedBuffer::from_slice_on_device(device_id, &data).map_err(map_err)?,
                )
            }
            DType::Custom => {
                return Err(UnsupportedError::new_err("unsupported custom dtype"));
            }
        };
        Ok(Self::from_storage(storage))
    }

    #[getter]
    pub fn in_flight(&self) -> bool {
        self.inner.lock().map(|g| g.is_none()).unwrap_or(true)
    }

    #[getter]
    pub fn export_count(&self) -> usize {
        self.export_count.load(Ordering::Acquire)
    }

    #[getter]
    pub fn len(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("PinnedBuffer mutex poisoned"))?;
        guard
            .as_ref()
            .map(PinnedStorage::len)
            .ok_or_else(|| InvalidInputError::new_err("PinnedBuffer is in flight or released"))
    }

    pub fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    #[getter]
    pub fn dtype(&self) -> PyResult<PyDType> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("PinnedBuffer mutex poisoned"))?;
        guard
            .as_ref()
            .map(|s| PyDType { inner: s.dtype() })
            .ok_or_else(|| InvalidInputError::new_err("PinnedBuffer is in flight or released"))
    }

    #[getter]
    pub fn device_id(&self) -> PyResult<i32> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("PinnedBuffer mutex poisoned"))?;
        guard
            .as_ref()
            .map(PinnedStorage::device_id)
            .ok_or_else(|| InvalidInputError::new_err("PinnedBuffer is in flight or released"))
    }

    /// Exports a zero-copy mutable PEP 3118 buffer view when not in flight.
    ///
    /// # Safety
    /// CPython invokes this with a valid non-null `view` pointer while holding the GIL.
    /// While `export_count > 0`, async transfers refuse to take ownership of `inner`, and
    /// `Py_INCREF(slf)` pins `slf` and its `shape_buf`/`strides_buf` until `__releasebuffer__`.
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
        let (dtype, itemsize, byte_len, buf_ptr) = {
            let guard = this
                .inner
                .lock()
                .map_err(|_| InvalidInputError::new_err("PinnedBuffer mutex poisoned"))?;
            let storage = guard.as_ref().ok_or_else(|| {
                InvalidInputError::new_err(
                    "PinnedBuffer is currently in flight for an async CUDA transfer",
                )
            })?;
            let dtype = storage.dtype();
            (
                dtype,
                dtype.fixed_size().unwrap_or(0) as ffi::Py_ssize_t,
                storage.byte_len() as ffi::Py_ssize_t,
                storage.raw_buf_ptr(),
            )
        };

        // SAFETY: `view` is non-null per caller contract; `shape_buf`/`strides_buf` and the
        // pinned allocation remain valid until `__releasebuffer__` decrements `export_count`.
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
            (*view).ndim = 1;
            (*view).shape = this.shape_buf.as_ptr().cast_mut();
            (*view).strides = this.strides_buf.as_ptr().cast_mut();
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

/// Typed CUDA device buffer owned by Python.
#[pyclass(name = "DeviceBuffer")]
pub struct PyDeviceBuffer {
    pub(crate) inner: Mutex<Option<DeviceStorage>>,
}

#[pymethods]
impl PyDeviceBuffer {
    #[staticmethod]
    #[pyo3(signature = (length, dtype=None, device_id=0))]
    pub fn alloc(length: usize, dtype: Option<PyDType>, device_id: i32) -> PyResult<Self> {
        let dt = dtype.map_or(DType::F32, |d| d.inner);
        let storage = match dt {
            DType::F32 => DeviceStorage::F32(
                DeviceBuffer::<f32>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::F64 => DeviceStorage::F64(
                DeviceBuffer::<f64>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::I32 => DeviceStorage::I32(
                DeviceBuffer::<i32>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::I64 => DeviceStorage::I64(
                DeviceBuffer::<i64>::new_on_device(device_id, length).map_err(map_err)?,
            ),
            DType::Custom => {
                return Err(UnsupportedError::new_err(
                    "custom dtypes are not supported for DeviceBuffer",
                ));
            }
        };
        Ok(Self {
            inner: Mutex::new(Some(storage)),
        })
    }

    #[getter]
    pub fn in_flight(&self) -> bool {
        self.inner.lock().map(|g| g.is_none()).unwrap_or(true)
    }

    #[getter]
    pub fn len(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("DeviceBuffer mutex poisoned"))?;
        guard
            .as_ref()
            .map(DeviceStorage::len)
            .ok_or_else(|| InvalidInputError::new_err("DeviceBuffer is in flight or released"))
    }

    pub fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    #[getter]
    pub fn dtype(&self) -> PyResult<PyDType> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("DeviceBuffer mutex poisoned"))?;
        guard
            .as_ref()
            .map(|s| PyDType { inner: s.dtype() })
            .ok_or_else(|| InvalidInputError::new_err("DeviceBuffer is in flight or released"))
    }

    #[getter]
    pub fn device_id(&self) -> PyResult<i32> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("DeviceBuffer mutex poisoned"))?;
        guard
            .as_ref()
            .map(DeviceStorage::device_id)
            .ok_or_else(|| InvalidInputError::new_err("DeviceBuffer is in flight or released"))
    }
}

/// Handle representing an in-flight async H2D or D2H CUDA transfer.
///
/// While pending, both the `PinnedBuffer` and `DeviceBuffer` are inaccessible from Python.
/// Call `wait()` to synchronize (releasing the GIL) and return both buffers.
/// Dropping an unwaited `PendingTransfer` synchronizes the CUDA event before freeing both buffers.
#[pyclass(name = "PendingTransfer")]
pub struct PyPendingTransfer {
    pending: Mutex<Option<PendingStorage>>,
    pinned_py: Py<PyPinnedBuffer>,
    device_py: Py<PyDeviceBuffer>,
}

#[pymethods]
impl PyPendingTransfer {
    #[getter]
    pub fn direction(&self) -> PyResult<&'static str> {
        let guard = self
            .pending
            .lock()
            .map_err(|_| InvalidInputError::new_err("PendingTransfer mutex poisoned"))?;
        let p = guard
            .as_ref()
            .ok_or_else(|| InvalidInputError::new_err("PendingTransfer has already completed"))?;
        Ok(match p.direction() {
            TransferDirection::HostToDevice => "h2d",
            TransferDirection::DeviceToHost => "d2h",
        })
    }

    #[getter]
    pub fn len(&self) -> PyResult<usize> {
        let guard = self
            .pending
            .lock()
            .map_err(|_| InvalidInputError::new_err("PendingTransfer mutex poisoned"))?;
        guard
            .as_ref()
            .map(PendingStorage::len)
            .ok_or_else(|| InvalidInputError::new_err("PendingTransfer has already completed"))
    }

    #[getter]
    pub fn device_id(&self) -> PyResult<i32> {
        let guard = self
            .pending
            .lock()
            .map_err(|_| InvalidInputError::new_err("PendingTransfer mutex poisoned"))?;
        guard
            .as_ref()
            .map(PendingStorage::device_id)
            .ok_or_else(|| InvalidInputError::new_err("PendingTransfer has already completed"))
    }

    pub fn is_ready(&self) -> PyResult<bool> {
        let mut guard = self
            .pending
            .lock()
            .map_err(|_| InvalidInputError::new_err("PendingTransfer mutex poisoned"))?;
        let p = guard
            .as_mut()
            .ok_or_else(|| InvalidInputError::new_err("PendingTransfer has already completed"))?;
        p.is_ready().map_err(map_err)
    }

    /// Blocks (with the GIL released) until the transfer completes, restores ownership to the
    /// original Python buffer wrappers, and returns `(pinned, device)`.
    pub fn wait(&self, py: Python<'_>) -> PyResult<(Py<PyPinnedBuffer>, Py<PyDeviceBuffer>)> {
        let pending = {
            let mut guard = self
                .pending
                .lock()
                .map_err(|_| InvalidInputError::new_err("PendingTransfer mutex poisoned"))?;
            guard.take().ok_or_else(|| {
                InvalidInputError::new_err("PendingTransfer has already completed")
            })?
        };
        let (host_storage, dev_storage) = py.allow_threads(|| pending.wait()).map_err(map_err)?;
        *self
            .pinned_py
            .borrow(py)
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("PinnedBuffer mutex poisoned"))? =
            Some(host_storage);
        *self
            .device_py
            .borrow(py)
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("DeviceBuffer mutex poisoned"))? =
            Some(dev_storage);
        Ok((self.pinned_py.clone_ref(py), self.device_py.clone_ref(py)))
    }
}

/// Non-blocking CUDA stream exposing GIL-released sync and ownership-transfer async copies.
#[pyclass(name = "CudaStream")]
pub struct PyCudaStream {
    inner: Mutex<CudaStream>,
}

#[pymethods]
impl PyCudaStream {
    #[new]
    #[pyo3(signature = (device_id=0))]
    pub fn new(device_id: i32) -> PyResult<Self> {
        let inner = CudaStream::new(device_id).map_err(map_err)?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    #[getter]
    pub fn device_id(&self) -> PyResult<i32> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("CudaStream mutex poisoned"))?;
        Ok(guard.device_id())
    }

    pub fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| InvalidInputError::new_err("CudaStream mutex poisoned"))?;
            guard.synchronize().map_err(map_err)
        })
    }

    pub fn is_ready(&self) -> PyResult<bool> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("CudaStream mutex poisoned"))?;
        guard.is_ready().map_err(map_err)
    }

    /// Submits an async pinned H2D transfer, taking ownership of both buffers until `wait()`.
    pub fn copy_h2d_async(
        &self,
        py: Python<'_>,
        src: Py<PyPinnedBuffer>,
        dst: Py<PyDeviceBuffer>,
    ) -> PyResult<PyPendingTransfer> {
        self.submit_transfer(py, src, dst, TransferDirection::HostToDevice)
    }

    /// Submits an async D2H transfer into pinned host memory, taking ownership until `wait()`.
    pub fn copy_d2h_async(
        &self,
        py: Python<'_>,
        src: Py<PyDeviceBuffer>,
        dst: Py<PyPinnedBuffer>,
    ) -> PyResult<PyPendingTransfer> {
        self.submit_transfer(py, dst, src, TransferDirection::DeviceToHost)
    }
}

impl PyCudaStream {
    fn submit_transfer(
        &self,
        py: Python<'_>,
        pinned_py: Py<PyPinnedBuffer>,
        device_py: Py<PyDeviceBuffer>,
        direction: TransferDirection,
    ) -> PyResult<PyPendingTransfer> {
        let (host_storage, dev_storage) = {
            let pin_ref = pinned_py.borrow(py);
            if pin_ref.export_count.load(Ordering::Acquire) > 0 {
                return Err(InvalidInputError::new_err(
                    "PinnedBuffer has active buffer views; release all memoryview/NumPy views before async transfer",
                ));
            }
            let mut pin_guard = pin_ref
                .inner
                .lock()
                .map_err(|_| InvalidInputError::new_err("PinnedBuffer mutex poisoned"))?;
            let dev_ref = device_py.borrow(py);
            let mut dev_guard = dev_ref
                .inner
                .lock()
                .map_err(|_| InvalidInputError::new_err("DeviceBuffer mutex poisoned"))?;
            let h_dt = pin_guard
                .as_ref()
                .ok_or_else(|| InvalidInputError::new_err("PinnedBuffer is in flight or released"))?
                .dtype();
            let d_dt = dev_guard
                .as_ref()
                .ok_or_else(|| InvalidInputError::new_err("DeviceBuffer is in flight or released"))?
                .dtype();
            if h_dt != d_dt {
                return Err(InvalidInputError::new_err(format!(
                    "dtype mismatch between PinnedBuffer ({}) and DeviceBuffer ({})",
                    h_dt.name(),
                    d_dt.name()
                )));
            }
            (
                pin_guard.take().expect("checked Some above"),
                dev_guard.take().expect("checked Some above"),
            )
        };

        let mut stream_guard = self
            .inner
            .lock()
            .map_err(|_| InvalidInputError::new_err("CudaStream mutex poisoned"))?;

        let result: Result<
            PendingStorage,
            (curust_core::CuRustError, PinnedStorage, DeviceStorage),
        > = match (direction, host_storage, dev_storage) {
            (TransferDirection::HostToDevice, PinnedStorage::F32(h), DeviceStorage::F32(d)) => {
                stream_guard
                    .copy_h2d_async(h, d)
                    .map(PendingStorage::F32)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::F32(h), DeviceStorage::F32(d))
                    })
            }
            (TransferDirection::DeviceToHost, PinnedStorage::F32(h), DeviceStorage::F32(d)) => {
                stream_guard
                    .copy_d2h_async(d, h)
                    .map(PendingStorage::F32)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::F32(h), DeviceStorage::F32(d))
                    })
            }
            (TransferDirection::HostToDevice, PinnedStorage::F64(h), DeviceStorage::F64(d)) => {
                stream_guard
                    .copy_h2d_async(h, d)
                    .map(PendingStorage::F64)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::F64(h), DeviceStorage::F64(d))
                    })
            }
            (TransferDirection::DeviceToHost, PinnedStorage::F64(h), DeviceStorage::F64(d)) => {
                stream_guard
                    .copy_d2h_async(d, h)
                    .map(PendingStorage::F64)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::F64(h), DeviceStorage::F64(d))
                    })
            }
            (TransferDirection::HostToDevice, PinnedStorage::I32(h), DeviceStorage::I32(d)) => {
                stream_guard
                    .copy_h2d_async(h, d)
                    .map(PendingStorage::I32)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::I32(h), DeviceStorage::I32(d))
                    })
            }
            (TransferDirection::DeviceToHost, PinnedStorage::I32(h), DeviceStorage::I32(d)) => {
                stream_guard
                    .copy_d2h_async(d, h)
                    .map(PendingStorage::I32)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::I32(h), DeviceStorage::I32(d))
                    })
            }
            (TransferDirection::HostToDevice, PinnedStorage::I64(h), DeviceStorage::I64(d)) => {
                stream_guard
                    .copy_h2d_async(h, d)
                    .map(PendingStorage::I64)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::I64(h), DeviceStorage::I64(d))
                    })
            }
            (TransferDirection::DeviceToHost, PinnedStorage::I64(h), DeviceStorage::I64(d)) => {
                stream_guard
                    .copy_d2h_async(d, h)
                    .map(PendingStorage::I64)
                    .map_err(|e| {
                        let (err, h, d) = e.into_parts();
                        (err, PinnedStorage::I64(h), DeviceStorage::I64(d))
                    })
            }
            _ => unreachable!("dtype equality already verified"),
        };

        match result {
            Ok(pending) => Ok(PyPendingTransfer {
                pending: Mutex::new(Some(pending)),
                pinned_py,
                device_py,
            }),
            Err((err, h, d)) => {
                // Restore both buffers cleanly on submission failure.
                if let Ok(mut g) = pinned_py.borrow(py).inner.lock() {
                    *g = Some(h);
                }
                if let Ok(mut g) = device_py.borrow(py).inner.lock() {
                    *g = Some(d);
                }
                Err(map_err(err))
            }
        }
    }
}
