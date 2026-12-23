use curust_core::CuRustError as CoreError;
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;

create_exception!(curust, CuRustError, PyException);
create_exception!(curust, InvalidInputError, CuRustError);
create_exception!(curust, LengthMismatchError, CuRustError);
create_exception!(curust, BackendUnavailableError, CuRustError);
create_exception!(curust, CudaRuntimeError, CuRustError);
create_exception!(curust, OutOfMemoryError, CuRustError);
create_exception!(curust, FfiError, CuRustError);
create_exception!(curust, UnsupportedError, CuRustError);

pub fn register_exceptions(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CuRustError", py.get_type::<CuRustError>())?;
    m.add("InvalidInputError", py.get_type::<InvalidInputError>())?;
    m.add("LengthMismatchError", py.get_type::<LengthMismatchError>())?;
    m.add(
        "BackendUnavailableError",
        py.get_type::<BackendUnavailableError>(),
    )?;
    m.add("CudaRuntimeError", py.get_type::<CudaRuntimeError>())?;
    m.add("OutOfMemoryError", py.get_type::<OutOfMemoryError>())?;
    m.add("FfiError", py.get_type::<FfiError>())?;
    m.add("UnsupportedError", py.get_type::<UnsupportedError>())?;
    Ok(())
}

pub fn map_err(err: CoreError) -> PyErr {
    let msg = err.to_string();
    match err {
        CoreError::InvalidInput(_) => InvalidInputError::new_err(msg),
        CoreError::LengthMismatch { .. } => LengthMismatchError::new_err(msg),
        CoreError::BackendUnavailable { .. } => BackendUnavailableError::new_err(msg),
        CoreError::CudaRuntime(_) => CudaRuntimeError::new_err(msg),
        CoreError::OutOfMemory(_) => OutOfMemoryError::new_err(msg),
        CoreError::FfiError { .. } | CoreError::InternalException(_) => FfiError::new_err(msg),
        CoreError::Unsupported(_) => UnsupportedError::new_err(msg),
    }
}
