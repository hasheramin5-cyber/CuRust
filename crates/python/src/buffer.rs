use std::ffi::{c_int, CStr};
use std::ptr;

use curust_core::{DType, TensorLayout, MAX_TENSOR_RANK};
use pyo3::ffi;
use pyo3::prelude::*;

use crate::error::{map_err, InvalidInputError, UnsupportedError};

/// Parses a PEP 3118 format string and itemsize into one of the four numeric CuRust [`DType`]s.
///
/// Rejects non-native endian prefixes (`<`, `>`, `!` when they do not match host endianness),
/// structured formats, booleans, unsigned integers, half floats, and complex numbers.
pub fn parse_pep3118_dtype(fmt: &str, itemsize: usize) -> Result<DType, String> {
    let stripped = if let Some(rest) = fmt.strip_prefix('@') {
        rest
    } else if let Some(rest) = fmt.strip_prefix('=') {
        rest
    } else if let Some(rest) = fmt.strip_prefix('<') {
        if !cfg!(target_endian = "little") {
            return Err(format!("non-native endianness in buffer format '{fmt}'"));
        }
        rest
    } else if let Some(rest) = fmt.strip_prefix('>') {
        if !cfg!(target_endian = "big") {
            return Err(format!("non-native endianness in buffer format '{fmt}'"));
        }
        rest
    } else if let Some(rest) = fmt.strip_prefix('!') {
        if !cfg!(target_endian = "big") {
            return Err(format!("non-native endianness in buffer format '{fmt}'"));
        }
        rest
    } else {
        fmt
    };

    let dtype = match (stripped, itemsize) {
        ("f", 4) => DType::F32,
        ("d", 8) => DType::F64,
        ("i", 4) | ("l", 4) => DType::I32,
        ("q", 8) | ("l", 8) => DType::I64,
        _ => {
            return Err(format!(
                "unsupported buffer dtype/format '{fmt}' (itemsize={itemsize}); \
                 supported types are float32 ('f'), float64 ('d'), int32 ('i'), and int64 ('q')"
            ));
        }
    };
    Ok(dtype)
}

/// Returns the canonical native PEP 3118 format string for a numeric [`DType`].
pub fn dtype_to_pep3118(dtype: DType) -> &'static CStr {
    match dtype {
        DType::F32 => c"f",
        DType::F64 => c"d",
        DType::I32 => c"i",
        DType::I64 => c"q",
        DType::Custom => c"B",
    }
}

/// Returns `true` if two half-open byte ranges `[a_start, a_end)` and `[b_start, b_end)` overlap.
/// Empty ranges (`start == end`) never overlap.
pub fn ranges_overlap(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> bool {
    match (a, b) {
        (Some((a_start, a_end)), Some((b_start, b_end))) => a_start < b_end && b_start < a_end,
        _ => false,
    }
}

/// Computes the inclusive-start, exclusive-end byte span covered by a validated layout.
pub fn layout_byte_span(
    base_ptr: usize,
    layout: &TensorLayout,
    elem_size: usize,
) -> Option<(usize, usize)> {
    let (min_idx, max_idx) = layout.element_bounds()?;
    let start = base_ptr.checked_add(min_idx.checked_mul(elem_size)?)?;
    let end = base_ptr
        .checked_add(max_idx.checked_mul(elem_size)?)?
        .checked_add(elem_size)?;
    Some((start, end))
}

/// Returns the byte buffer span covering `[min_idx, max_idx]` normalized so `base_ptr` sits at
/// the element offset `0` of the returned [`TensorLayout`].
pub struct AcquiredBuffer {
    raw: Box<ffi::Py_buffer>,
    active: bool,
    pub dtype: DType,
    pub elem_size: usize,
    pub layout: TensorLayout,
    /// Pointer to logical element offset `0` (already shifted if strides produce negative offsets).
    pub base_ptr: *mut u8,
    /// Number of elements covered by `[0, storage_len)` relative to `base_ptr`.
    pub storage_len: usize,
    /// Byte range `[start, end)` touched by any coordinate in `layout`.
    pub byte_span: Option<(usize, usize)>,
}

impl AcquiredBuffer {
    /// Acquires a CPython PEP 3118 buffer view from `obj`.
    ///
    /// When `writable` is `true`, rejects read-only buffers and overlapping (aliasing) strides
    /// (for example `np.broadcast_to` views with stride 0).
    pub fn acquire(obj: &Bound<'_, PyAny>, writable: bool) -> PyResult<Self> {
        let mut raw = Box::new(ffi::Py_buffer {
            buf: ptr::null_mut(),
            obj: ptr::null_mut(),
            len: 0,
            readonly: 0,
            itemsize: 0,
            format: ptr::null_mut(),
            ndim: 0,
            shape: ptr::null_mut(),
            strides: ptr::null_mut(),
            suboffsets: ptr::null_mut(),
            internal: ptr::null_mut(),
        });

        let mut flags: c_int = ffi::PyBUF_STRIDED | ffi::PyBUF_FORMAT;
        if writable {
            flags |= ffi::PyBUF_WRITABLE;
        }

        // SAFETY: `obj.as_ptr()` is a valid Python object borrowed under the GIL,
        // and `raw` points to a valid zeroed `Py_buffer` struct on the heap.
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), &mut *raw, flags) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }

        // Guard ensures `PyBuffer_Release` runs even if validation returns an error below.
        let mut acquired = Self {
            raw,
            active: true,
            dtype: DType::F32,
            elem_size: 4,
            layout: TensorLayout::row_major(vec![0]).expect("empty layout valid"),
            base_ptr: ptr::null_mut(),
            storage_len: 0,
            byte_span: None,
        };

        if !acquired.raw.suboffsets.is_null() {
            return Err(UnsupportedError::new_err(
                "indirect (suboffset) buffers are not supported",
            ));
        }
        if writable && acquired.raw.readonly != 0 {
            return Err(InvalidInputError::new_err("output buffer must be writable"));
        }

        let itemsize = usize::try_from(acquired.raw.itemsize).map_err(|_| {
            InvalidInputError::new_err(format!(
                "invalid negative itemsize {}",
                acquired.raw.itemsize
            ))
        })?;
        if acquired.raw.format.is_null() {
            return Err(UnsupportedError::new_err(
                "buffer does not expose a PEP 3118 format string",
            ));
        }
        // SAFETY: CPython guarantees `format` is a valid NUL-terminated C string when non-null
        // and `PyBUF_FORMAT` was requested.
        let fmt_str = unsafe { CStr::from_ptr(acquired.raw.format) }
            .to_str()
            .map_err(|_| UnsupportedError::new_err("buffer format string is not valid UTF-8"))?;
        let dtype = parse_pep3118_dtype(fmt_str, itemsize).map_err(UnsupportedError::new_err)?;

        let ndim = usize::try_from(acquired.raw.ndim).map_err(|_| {
            InvalidInputError::new_err(format!("invalid negative ndim {}", acquired.raw.ndim))
        })?;
        if ndim > MAX_TENSOR_RANK {
            return Err(InvalidInputError::new_err(format!(
                "buffer rank {ndim} exceeds MAX_TENSOR_RANK ({MAX_TENSOR_RANK})"
            )));
        }

        let mut shape = Vec::with_capacity(ndim);
        let mut strides_elem = Vec::with_capacity(ndim);
        let mut numel: usize = 1;

        if ndim > 0 {
            if acquired.raw.shape.is_null() || acquired.raw.strides.is_null() {
                return Err(InvalidInputError::new_err(
                    "buffer missing shape or strides pointers",
                ));
            }
            // SAFETY: `shape` and `strides` point to arrays of length `ndim` per PEP 3118.
            let raw_shape = unsafe { std::slice::from_raw_parts(acquired.raw.shape, ndim) };
            // SAFETY: `strides` has length `ndim` per PEP 3118 when `PyBUF_STRIDED` is set.
            let raw_strides = unsafe { std::slice::from_raw_parts(acquired.raw.strides, ndim) };

            for d in 0..ndim {
                let dim = usize::try_from(raw_shape[d]).map_err(|_| {
                    InvalidInputError::new_err(format!(
                        "negative dimension {} at axis {d}",
                        raw_shape[d]
                    ))
                })?;
                numel = numel
                    .checked_mul(dim)
                    .ok_or_else(|| InvalidInputError::new_err("buffer shape product overflow"))?;

                let byte_stride = raw_strides[d];
                if byte_stride % (itemsize as isize) != 0 {
                    return Err(InvalidInputError::new_err(format!(
                        "byte stride {byte_stride} at axis {d} is not divisible by itemsize {itemsize}"
                    )));
                }
                shape.push(dim);
                strides_elem.push(byte_stride / (itemsize as isize));
            }
        }

        // Handle empty buffers cleanly without dereferencing potentially null pointers.
        if numel == 0 {
            let layout = TensorLayout::row_major(shape).map_err(map_err)?;
            acquired.dtype = dtype;
            acquired.elem_size = itemsize;
            acquired.layout = layout;
            acquired.base_ptr = ptr::null_mut();
            acquired.storage_len = 0;
            acquired.byte_span = None;
            return Ok(acquired);
        }

        if acquired.raw.buf.is_null() {
            return Err(InvalidInputError::new_err(
                "non-empty buffer has null data pointer",
            ));
        }
        let buf_addr = acquired.raw.buf as usize;
        if !buf_addr.is_multiple_of(itemsize) {
            return Err(InvalidInputError::new_err(format!(
                "buffer pointer 0x{buf_addr:x} is not aligned to {itemsize} bytes"
            )));
        }

        // Compute relative element bounds so negative strides map to a non-negative offset
        // relative to `base_ptr`.
        let mut min_rel: i128 = 0;
        let mut max_rel: i128 = 0;
        for (&dim, &stride) in shape.iter().zip(strides_elem.iter()) {
            if dim <= 1 {
                continue;
            }
            let span = ((dim - 1) as i128)
                .checked_mul(stride as i128)
                .ok_or_else(|| InvalidInputError::new_err("buffer stride span overflow"))?;
            if span < 0 {
                min_rel = min_rel
                    .checked_add(span)
                    .ok_or_else(|| InvalidInputError::new_err("buffer min offset overflow"))?;
            } else {
                max_rel = max_rel
                    .checked_add(span)
                    .ok_or_else(|| InvalidInputError::new_err("buffer max offset overflow"))?;
            }
        }

        let offset_elem = usize::try_from(-min_rel)
            .map_err(|_| InvalidInputError::new_err("buffer offset does not fit in usize"))?;
        let storage_len = usize::try_from(max_rel - min_rel + 1)
            .map_err(|_| InvalidInputError::new_err("buffer span does not fit in usize"))?;
        let offset_bytes = offset_elem
            .checked_mul(itemsize)
            .ok_or_else(|| InvalidInputError::new_err("buffer offset byte overflow"))?;
        let storage_bytes = storage_len
            .checked_mul(itemsize)
            .ok_or_else(|| InvalidInputError::new_err("buffer byte span overflow"))?;
        let raw_len = usize::try_from(acquired.raw.len).map_err(|_| {
            InvalidInputError::new_err(format!(
                "invalid negative buffer length {}",
                acquired.raw.len
            ))
        })?;
        let min_bytes = numel
            .checked_mul(itemsize)
            .ok_or_else(|| InvalidInputError::new_err("buffer logical byte length overflow"))?;
        if raw_len < min_bytes {
            return Err(InvalidInputError::new_err(format!(
                "buffer len ({raw_len} bytes) is smaller than logical size ({min_bytes} bytes)"
            )));
        }
        isize::try_from(storage_bytes)
            .map_err(|_| InvalidInputError::new_err("buffer byte span exceeds isize::MAX"))?;
        isize::try_from(offset_bytes)
            .map_err(|_| InvalidInputError::new_err("buffer offset exceeds isize::MAX"))?;

        // `raw.buf` points to logical coordinate (0, ..., 0). Shift `base_ptr` backwards by
        // `offset_bytes` while preserving pointer provenance so `offset_elem` addresses `raw.buf`
        // and every valid index lies in `0..storage_len`.
        let base_addr = buf_addr.checked_sub(offset_bytes).ok_or_else(|| {
            InvalidInputError::new_err("buffer negative stride underflows address")
        })?;
        // SAFETY: `offset_bytes <= buf_addr` and `offset_bytes <= isize::MAX`.
        // `base_ptr` stays within the same backing Python buffer allocation because all negative
        // offsets correspond to elements at lower addresses inside the exported buffer.
        let base_ptr = unsafe { acquired.raw.buf.cast::<u8>().byte_sub(offset_bytes) };

        let layout = if writable {
            TensorLayout::with_strides_mut(shape, strides_elem, offset_elem, storage_len)
        } else {
            TensorLayout::with_strides(shape, strides_elem, offset_elem, storage_len)
        }
        .map_err(map_err)?;

        let byte_span = layout_byte_span(base_addr, &layout, itemsize);

        acquired.dtype = dtype;
        acquired.elem_size = itemsize;
        acquired.layout = layout;
        acquired.base_ptr = base_ptr;
        acquired.storage_len = storage_len;
        acquired.byte_span = byte_span;
        Ok(acquired)
    }

    /// Returns a slice `&[T]` covering `0..storage_len` relative to `base_ptr`.
    ///
    /// # Safety
    /// - Caller must verify `T::DTYPE == self.dtype`.
    /// - No mutable reference may alias the addressed elements for `'a`.
    pub unsafe fn as_slice<T: curust_core::NumericElement>(&self) -> &[T] {
        if self.storage_len == 0 {
            return &[];
        }
        // SAFETY: `base_ptr` is aligned to `itemsize` (`size_of::<T>()`) and points to a valid
        // Python-exported buffer spanning at least `storage_len` elements of `T` (checked during
        // `acquire`).
        unsafe { std::slice::from_raw_parts(self.base_ptr.cast::<T>(), self.storage_len) }
    }
}

impl Drop for AcquiredBuffer {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            Python::attach(|_py| {
                // SAFETY: `self.raw` was initialized by a successful `PyObject_GetBuffer` call
                // and is released exactly once while attached to the Python runtime.
                unsafe { ffi::PyBuffer_Release(&mut *self.raw) };
            });
        }
    }
}

/// Checks whether a writable buffer contains an internal overlap across `byte_span` pairs.
pub fn reject_overlap(out: &AcquiredBuffer, inputs: &[(&str, &AcquiredBuffer)]) -> PyResult<()> {
    for (name, inp) in inputs {
        if ranges_overlap(out.byte_span, inp.byte_span) {
            return Err(InvalidInputError::new_err(format!(
                "output buffer must not overlap with input buffer '{name}' (aliasing is rejected)"
            )));
        }
    }
    Ok(())
}

/// Helper to build a safe read-only `PyTensor` copy from any acquired buffer (works for strided
/// and negative-stride inputs).
pub fn copy_to_contiguous_vec<T: curust_core::NumericElement>(
    buf: &AcquiredBuffer,
) -> PyResult<Vec<T>> {
    let n = buf.layout.numel();
    if n == 0 {
        return Ok(Vec::new());
    }
    if buf.layout.is_contiguous() {
        let off = buf.layout.offset();
        // SAFETY: caller validated `T::DTYPE == buf.dtype`.
        let slice = unsafe { buf.as_slice::<T>() };
        return Ok(slice[off..off + n].to_vec());
    }
    // SAFETY: caller validated `T::DTYPE == buf.dtype`.
    let slice = unsafe { buf.as_slice::<T>() };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let idx = buf.layout.linear_to_offset(i).map_err(map_err)?;
        out.push(slice[idx]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pep3118_format_parsing() {
        assert_eq!(parse_pep3118_dtype("f", 4), Ok(DType::F32));
        assert_eq!(parse_pep3118_dtype("@f", 4), Ok(DType::F32));
        assert_eq!(parse_pep3118_dtype("=d", 8), Ok(DType::F64));
        assert_eq!(parse_pep3118_dtype("i", 4), Ok(DType::I32));
        assert_eq!(parse_pep3118_dtype("l", 4), Ok(DType::I32));
        assert_eq!(parse_pep3118_dtype("l", 8), Ok(DType::I64));
        assert_eq!(parse_pep3118_dtype("q", 8), Ok(DType::I64));
        assert!(parse_pep3118_dtype("f", 8).is_err());
        assert!(parse_pep3118_dtype("e", 2).is_err());
        assert!(parse_pep3118_dtype("B", 1).is_err());
        assert!(parse_pep3118_dtype("?", 1).is_err());
        assert!(parse_pep3118_dtype("Zf", 8).is_err());
    }

    #[test]
    fn byte_span_overlap_detection() {
        assert!(!ranges_overlap(None, Some((0, 16))));
        assert!(!ranges_overlap(Some((0, 16)), Some((16, 32))));
        assert!(ranges_overlap(Some((0, 16)), Some((15, 32))));
        assert!(ranges_overlap(Some((8, 12)), Some((0, 32))));
    }
}
