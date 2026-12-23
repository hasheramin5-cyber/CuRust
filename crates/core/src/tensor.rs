use crate::dtype::DeviceCopy;
use crate::error::{CuRustError, Result};

/// Maximum supported tensor rank across Rust, C++, and CUDA.
pub const MAX_TENSOR_RANK: usize = 8;

/// Contiguous memory ordering for tensor construction and layout checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryOrder {
    /// C-order: last dimension varies fastest.
    RowMajor,
    /// Fortran-order: first dimension varies fastest.
    ColMajor,
}

fn checked_shape_numel(shape: &[usize]) -> Result<usize> {
    if shape.len() > MAX_TENSOR_RANK {
        return Err(CuRustError::InvalidInput(format!(
            "tensor rank {} exceeds MAX_TENSOR_RANK ({MAX_TENSOR_RANK})",
            shape.len()
        )));
    }
    let mut numel: usize = 1;
    for &dim in shape {
        numel = numel.checked_mul(dim).ok_or_else(|| {
            CuRustError::InvalidInput(format!("tensor shape {shape:?} product overflows usize"))
        })?;
    }
    Ok(numel)
}

fn compute_element_bounds(
    shape: &[usize],
    strides: &[isize],
    offset: usize,
    numel: usize,
) -> Result<Option<(usize, usize)>> {
    if numel == 0 {
        return Ok(None);
    }
    let mut min_off = offset as i128;
    let mut max_off = offset as i128;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        if dim <= 1 {
            continue;
        }
        let span = ((dim - 1) as i128)
            .checked_mul(stride as i128)
            .ok_or_else(|| CuRustError::InvalidInput("tensor stride span overflow".to_owned()))?;
        if span < 0 {
            min_off = min_off.checked_add(span).ok_or_else(|| {
                CuRustError::InvalidInput("tensor minimum offset overflow".to_owned())
            })?;
        } else {
            max_off = max_off.checked_add(span).ok_or_else(|| {
                CuRustError::InvalidInput("tensor maximum offset overflow".to_owned())
            })?;
        }
    }
    if min_off < 0 {
        return Err(CuRustError::InvalidInput(format!(
            "tensor view addresses negative element index {min_off}"
        )));
    }
    let min_idx = usize::try_from(min_off).map_err(|_| {
        CuRustError::InvalidInput("tensor minimum index does not fit in usize".to_owned())
    })?;
    let max_idx = usize::try_from(max_off).map_err(|_| {
        CuRustError::InvalidInput("tensor maximum index does not fit in usize".to_owned())
    })?;
    Ok(Some((min_idx, max_idx)))
}

fn check_internal_overlap(shape: &[usize], strides: &[isize], numel: usize) -> bool {
    if numel <= 1 {
        return false;
    }
    let mut active: Vec<(u128, usize)> = Vec::with_capacity(shape.len());
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        if dim <= 1 {
            continue;
        }
        if stride == 0 {
            return true;
        }
        active.push((stride.unsigned_abs() as u128, dim));
    }
    active.sort_unstable_by_key(|&(abs_stride, _)| abs_stride);

    let mut max_span: u128 = 0;
    for (abs_stride, dim) in active {
        if abs_stride <= max_span {
            return true;
        }
        let Some(delta) = ((dim - 1) as u128).checked_mul(abs_stride) else {
            return true;
        };
        let Some(next) = max_span.checked_add(delta) else {
            return true;
        };
        max_span = next;
    }
    false
}

/// Validated N-dimensional tensor shape, element strides, and element offset.
///
/// - Rank-0 tensors (`shape = []`, `strides = []`) represent scalars with `numel == 1`.
/// - Zero-sized tensors (any `shape[d] == 0`) have `numel == 0` and require `offset <= buffer_len`.
/// - All elementwise operations require identical shapes (no broadcasting).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorLayout {
    shape: Vec<usize>,
    strides: Vec<isize>,
    offset: usize,
    numel: usize,
}

impl TensorLayout {
    /// Constructs a contiguous layout for `shape` in the requested [`MemoryOrder`].
    pub fn contiguous(shape: Vec<usize>, order: MemoryOrder) -> Result<Self> {
        let numel = checked_shape_numel(&shape)?;
        let rank = shape.len();
        let mut strides = vec![0isize; rank];

        if rank > 0 {
            let mut running: usize = 1;
            match order {
                MemoryOrder::RowMajor => {
                    for d in (0..rank).rev() {
                        strides[d] = isize::try_from(running).map_err(|_| {
                            CuRustError::InvalidInput(format!(
                                "row-major stride overflows isize for shape {shape:?}"
                            ))
                        })?;
                        if shape[d] > 0 {
                            running = running.saturating_mul(shape[d]);
                        }
                    }
                }
                MemoryOrder::ColMajor => {
                    for d in 0..rank {
                        strides[d] = isize::try_from(running).map_err(|_| {
                            CuRustError::InvalidInput(format!(
                                "col-major stride overflows isize for shape {shape:?}"
                            ))
                        })?;
                        if shape[d] > 0 {
                            running = running.saturating_mul(shape[d]);
                        }
                    }
                }
            }
        }

        Ok(Self {
            shape,
            strides,
            offset: 0,
            numel,
        })
    }

    /// Constructs a contiguous row-major (C-order) layout.
    pub fn row_major(shape: Vec<usize>) -> Result<Self> {
        Self::contiguous(shape, MemoryOrder::RowMajor)
    }

    /// Constructs a contiguous column-major (Fortran-order) layout.
    pub fn col_major(shape: Vec<usize>) -> Result<Self> {
        Self::contiguous(shape, MemoryOrder::ColMajor)
    }

    /// Constructs a validated layout with explicit element strides and offset,
    /// ensuring every addressable element lies within `0..buffer_len`.
    pub fn with_strides(
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: usize,
        buffer_len: usize,
    ) -> Result<Self> {
        if shape.len() != strides.len() {
            return Err(CuRustError::InvalidInput(format!(
                "shape rank ({}) does not match strides rank ({})",
                shape.len(),
                strides.len()
            )));
        }
        let numel = checked_shape_numel(&shape)?;
        if numel == 0 {
            if offset > buffer_len {
                return Err(CuRustError::InvalidInput(format!(
                    "empty tensor offset {offset} exceeds buffer length {buffer_len}"
                )));
            }
        } else {
            let bounds = compute_element_bounds(&shape, &strides, offset, numel)?;
            if let Some((_, max_idx)) = bounds {
                if max_idx >= buffer_len {
                    return Err(CuRustError::InvalidInput(format!(
                        "tensor view accesses element {max_idx}, out of bounds for buffer length {buffer_len}"
                    )));
                }
            }
        }

        Ok(Self {
            shape,
            strides,
            offset,
            numel,
        })
    }

    /// Constructs a validated layout suitable for mutable access, additionally
    /// rejecting any internal aliasing (overlapping coordinates).
    pub fn with_strides_mut(
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: usize,
        buffer_len: usize,
    ) -> Result<Self> {
        let layout = Self::with_strides(shape, strides, offset, buffer_len)?;
        if layout.has_internal_overlap() {
            return Err(CuRustError::InvalidInput(
                "mutable tensor view cannot have overlapping (aliasing) strides".to_owned(),
            ));
        }
        Ok(layout)
    }

    /// Returns the tensor rank (number of dimensions; `0` for scalars).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Returns the tensor dimensions.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the element strides per dimension (may be zero or negative for read views).
    #[must_use]
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// Returns the base element offset into the backing storage.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the total number of logical elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Returns `true` if the tensor has zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// Returns `true` if this is a rank-0 scalar tensor.
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.shape.is_empty() && self.numel == 1
    }

    /// Returns `true` if the layout is contiguous in row-major order.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.is_contiguous_in(MemoryOrder::RowMajor)
    }

    /// Returns `true` if the layout is contiguous in the given [`MemoryOrder`].
    #[must_use]
    pub fn is_contiguous_in(&self, order: MemoryOrder) -> bool {
        if self.numel <= 1 {
            return true;
        }
        let mut expected: isize = 1;
        match order {
            MemoryOrder::RowMajor => {
                for (&dim, &stride) in self.shape.iter().rev().zip(self.strides.iter().rev()) {
                    if dim == 1 {
                        continue;
                    }
                    if stride != expected {
                        return false;
                    }
                    expected = match expected.checked_mul(dim as isize) {
                        Some(v) => v,
                        None => return false,
                    };
                }
            }
            MemoryOrder::ColMajor => {
                for (&dim, &stride) in self.shape.iter().zip(self.strides.iter()) {
                    if dim == 1 {
                        continue;
                    }
                    if stride != expected {
                        return false;
                    }
                    expected = match expected.checked_mul(dim as isize) {
                        Some(v) => v,
                        None => return false,
                    };
                }
            }
        }
        true
    }

    /// Returns `true` if distinct logical coordinates map to the same backing element.
    #[must_use]
    pub fn has_internal_overlap(&self) -> bool {
        check_internal_overlap(&self.shape, &self.strides, self.numel)
    }

    /// Returns inclusive `(min_index, max_index)` element bounds, or `None` when empty.
    #[must_use]
    pub fn element_bounds(&self) -> Option<(usize, usize)> {
        compute_element_bounds(&self.shape, &self.strides, self.offset, self.numel)
            .ok()
            .flatten()
    }

    /// Computes the flat backing element offset for multi-dimensional coordinates.
    pub fn index_offset(&self, coords: &[usize]) -> Result<usize> {
        if coords.len() != self.shape.len() {
            return Err(CuRustError::InvalidInput(format!(
                "coordinate rank ({}) does not match tensor rank ({})",
                coords.len(),
                self.shape.len()
            )));
        }
        let mut idx = self.offset as i128;
        for (d, (&c, (&dim, &stride))) in coords
            .iter()
            .zip(self.shape.iter().zip(self.strides.iter()))
            .enumerate()
        {
            if c >= dim {
                return Err(CuRustError::InvalidInput(format!(
                    "coordinate {c} out of bounds for dimension {d} of size {dim}"
                )));
            }
            let term = (c as i128)
                .checked_mul(stride as i128)
                .ok_or_else(|| CuRustError::InvalidInput("index offset overflow".to_owned()))?;
            idx = idx
                .checked_add(term)
                .ok_or_else(|| CuRustError::InvalidInput("index offset overflow".to_owned()))?;
        }
        usize::try_from(idx).map_err(|_| {
            CuRustError::InvalidInput(format!("computed negative/invalid index offset {idx}"))
        })
    }

    /// Maps a logical row-major linear index `0..numel` to its flat backing offset.
    pub fn linear_to_offset(&self, mut linear_idx: usize) -> Result<usize> {
        if linear_idx >= self.numel {
            return Err(CuRustError::InvalidInput(format!(
                "linear index {linear_idx} out of bounds for numel {}",
                self.numel
            )));
        }
        let mut idx = self.offset as i128;
        for d in (0..self.shape.len()).rev() {
            let dim = self.shape[d];
            let coord = linear_idx % dim;
            linear_idx /= dim;
            let term = (coord as i128)
                .checked_mul(self.strides[d] as i128)
                .ok_or_else(|| CuRustError::InvalidInput("linear index overflow".to_owned()))?;
            idx = idx
                .checked_add(term)
                .ok_or_else(|| CuRustError::InvalidInput("linear index overflow".to_owned()))?;
        }
        usize::try_from(idx).map_err(|_| {
            CuRustError::InvalidInput(format!("computed negative/invalid linear offset {idx}"))
        })
    }

    /// Validates that two tensor layouts have identical shapes (no broadcasting).
    pub fn validate_same_shape(&self, other: &Self) -> Result<()> {
        if self.shape != other.shape {
            return Err(CuRustError::InvalidInput(format!(
                "tensor shape mismatch (broadcasting is not supported): {:?} vs {:?}",
                self.shape, other.shape
            )));
        }
        Ok(())
    }

    /// Returns a new layout with dimensions `dim0` and `dim1` swapped (zero-copy).
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let rank = self.shape.len();
        if dim0 >= rank || dim1 >= rank {
            return Err(CuRustError::InvalidInput(format!(
                "transpose dims ({dim0}, {dim1}) out of bounds for rank {rank}"
            )));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Ok(Self {
            shape,
            strides,
            offset: self.offset,
            numel: self.numel,
        })
    }

    /// Slices along `dim` over logical range `start..end` with non-zero `step`.
    /// Negative `step` traverses backward starting at `end - 1`.
    pub fn slice_dim(&self, dim: usize, start: usize, end: usize, step: isize) -> Result<Self> {
        if dim >= self.shape.len() {
            return Err(CuRustError::InvalidInput(format!(
                "slice dim {dim} out of bounds for rank {}",
                self.shape.len()
            )));
        }
        if step == 0 {
            return Err(CuRustError::InvalidInput(
                "slice step cannot be zero".to_owned(),
            ));
        }
        let dim_len = self.shape[dim];
        if start > end || end > dim_len {
            return Err(CuRustError::InvalidInput(format!(
                "slice range {start}..{end} out of bounds for dimension {dim} of size {dim_len}"
            )));
        }

        let range_len = end - start;
        let abs_step = step.unsigned_abs();
        let new_dim = if range_len == 0 {
            0
        } else {
            (range_len - 1) / abs_step + 1
        };
        let new_stride = self.strides[dim]
            .checked_mul(step)
            .ok_or_else(|| CuRustError::InvalidInput("slice stride overflow".to_owned()))?;
        let anchor = if new_dim == 0 {
            0
        } else if step > 0 {
            start
        } else {
            end - 1
        };
        let new_offset_i128 = (self.offset as i128)
            .checked_add((anchor as i128) * (self.strides[dim] as i128))
            .ok_or_else(|| CuRustError::InvalidInput("slice offset overflow".to_owned()))?;
        let new_offset = usize::try_from(new_offset_i128).map_err(|_| {
            CuRustError::InvalidInput(format!("slice offset {new_offset_i128} is invalid"))
        })?;

        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape[dim] = new_dim;
        strides[dim] = new_stride;
        let numel = checked_shape_numel(&shape)?;

        Ok(Self {
            shape,
            strides,
            offset: new_offset,
            numel,
        })
    }
}

/// Owned host-side N-dimensional tensor backed by `Vec<T>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTensor<T: DeviceCopy> {
    data: Vec<T>,
    layout: TensorLayout,
}

impl<T: DeviceCopy> HostTensor<T> {
    /// Creates a zero-initialized contiguous tensor in row-major order.
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let layout = TensorLayout::row_major(shape)?;
        let data = vec![T::zeroed(); layout.numel()];
        Ok(Self { data, layout })
    }

    /// Creates a tensor from an owned backing vector and explicit shape in row-major order.
    pub fn from_vec(data: Vec<T>, shape: Vec<usize>) -> Result<Self> {
        let layout = TensorLayout::row_major(shape)?;
        if data.len() != layout.numel() {
            return Err(CuRustError::LengthMismatch {
                expected: layout.numel(),
                actual: data.len(),
            });
        }
        Ok(Self { data, layout })
    }

    /// Creates a rank-0 scalar tensor containing `value`.
    #[must_use]
    pub fn scalar(value: T) -> Self {
        Self {
            data: vec![value],
            layout: TensorLayout {
                shape: Vec::new(),
                strides: Vec::new(),
                offset: 0,
                numel: 1,
            },
        }
    }

    #[must_use]
    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    #[must_use]
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    #[must_use]
    pub fn offset(&self) -> usize {
        self.layout.offset()
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    #[must_use]
    pub fn view(&self) -> TensorView<'_, T> {
        TensorView {
            data: &self.data,
            layout: self.layout.clone(),
        }
    }

    #[must_use]
    pub fn view_mut(&mut self) -> TensorViewMut<'_, T> {
        TensorViewMut {
            data: &mut self.data,
            layout: self.layout.clone(),
        }
    }

    pub fn get(&self, coords: &[usize]) -> Result<T> {
        let idx = self.layout.index_offset(coords)?;
        Ok(self.data[idx])
    }

    pub fn get_mut(&mut self, coords: &[usize]) -> Result<&mut T> {
        let idx = self.layout.index_offset(coords)?;
        Ok(&mut self.data[idx])
    }
}

/// Immutable strided view over a host slice.
#[derive(Debug, Clone)]
pub struct TensorView<'a, T: DeviceCopy> {
    data: &'a [T],
    layout: TensorLayout,
}

impl<'a, T: DeviceCopy> TensorView<'a, T> {
    /// Creates a validated immutable strided view over `data`.
    pub fn new(
        data: &'a [T],
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: usize,
    ) -> Result<Self> {
        let layout = TensorLayout::with_strides(shape, strides, offset, data.len())?;
        Ok(Self { data, layout })
    }

    /// Creates a contiguous row-major immutable view over `data`.
    pub fn from_slice(data: &'a [T], shape: Vec<usize>) -> Result<Self> {
        let layout = TensorLayout::row_major(shape)?;
        if data.len() != layout.numel() {
            return Err(CuRustError::LengthMismatch {
                expected: layout.numel(),
                actual: data.len(),
            });
        }
        Ok(Self { data, layout })
    }

    /// Creates a rank-0 scalar view referencing `value`.
    #[must_use]
    pub fn scalar(value: &'a T) -> Self {
        Self {
            data: std::slice::from_ref(value),
            layout: TensorLayout {
                shape: Vec::new(),
                strides: Vec::new(),
                offset: 0,
                numel: 1,
            },
        }
    }

    #[must_use]
    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    #[must_use]
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    #[must_use]
    pub fn offset(&self) -> usize {
        self.layout.offset()
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.layout.is_scalar()
    }

    #[must_use]
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    pub fn get(&self, coords: &[usize]) -> Result<T> {
        let idx = self.layout.index_offset(coords)?;
        Ok(self.data[idx])
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<TensorView<'a, T>> {
        Ok(Self {
            data: self.data,
            layout: self.layout.transpose(dim0, dim1)?,
        })
    }

    /// Materializes the view into a contiguous row-major `Vec<T>`.
    #[must_use]
    pub fn to_contiguous_vec(&self) -> Vec<T> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let off = self
                .layout
                .linear_to_offset(i)
                .expect("validated TensorView offset must stay in bounds");
            out.push(self.data[off]);
        }
        out
    }
}

/// Mutable, non-overlapping strided view over a host slice.
#[derive(Debug)]
pub struct TensorViewMut<'a, T: DeviceCopy> {
    data: &'a mut [T],
    layout: TensorLayout,
}

impl<'a, T: DeviceCopy> TensorViewMut<'a, T> {
    /// Creates a validated mutable view over `data`, rejecting any overlapping strides.
    pub fn new(
        data: &'a mut [T],
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: usize,
    ) -> Result<Self> {
        let layout = TensorLayout::with_strides_mut(shape, strides, offset, data.len())?;
        Ok(Self { data, layout })
    }

    /// Creates a contiguous row-major mutable view over `data`.
    pub fn from_slice(data: &'a mut [T], shape: Vec<usize>) -> Result<Self> {
        let layout = TensorLayout::row_major(shape)?;
        if data.len() != layout.numel() {
            return Err(CuRustError::LengthMismatch {
                expected: layout.numel(),
                actual: data.len(),
            });
        }
        Ok(Self { data, layout })
    }

    /// Creates a rank-0 scalar mutable view referencing `value`.
    #[must_use]
    pub fn scalar(value: &'a mut T) -> Self {
        Self {
            data: std::slice::from_mut(value),
            layout: TensorLayout {
                shape: Vec::new(),
                strides: Vec::new(),
                offset: 0,
                numel: 1,
            },
        }
    }

    #[must_use]
    pub fn as_view(&self) -> TensorView<'_, T> {
        TensorView {
            data: self.data,
            layout: self.layout.clone(),
        }
    }

    #[must_use]
    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    #[must_use]
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    #[must_use]
    pub fn offset(&self) -> usize {
        self.layout.offset()
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.layout.is_scalar()
    }

    #[must_use]
    pub fn data(&self) -> &[T] {
        self.data
    }

    #[must_use]
    pub fn data_mut(&mut self) -> &mut [T] {
        self.data
    }

    pub fn get(&self, coords: &[usize]) -> Result<T> {
        let idx = self.layout.index_offset(coords)?;
        Ok(self.data[idx])
    }

    pub fn get_mut(&mut self, coords: &[usize]) -> Result<&mut T> {
        let idx = self.layout.index_offset(coords)?;
        Ok(&mut self.data[idx])
    }

    pub fn transpose(self, dim0: usize, dim1: usize) -> Result<TensorViewMut<'a, T>> {
        Ok(Self {
            data: self.data,
            layout: self.layout.transpose(dim0, dim1)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_major_and_col_major_contiguous_checks() {
        let rm = TensorLayout::row_major(vec![2, 3, 4]).unwrap();
        assert_eq!(rm.strides(), &[12, 4, 1]);
        assert!(rm.is_contiguous());
        assert!(!rm.is_contiguous_in(MemoryOrder::ColMajor));
        assert!(!rm.has_internal_overlap());

        let cm = TensorLayout::col_major(vec![2, 3, 4]).unwrap();
        assert_eq!(cm.strides(), &[1, 2, 6]);
        assert!(cm.is_contiguous_in(MemoryOrder::ColMajor));
        assert!(!cm.is_contiguous());
        assert!(!cm.has_internal_overlap());
    }

    #[test]
    fn scalar_and_empty_tensor_behavior() {
        let mut scalar = HostTensor::scalar(42_i32);
        assert!(scalar.layout().is_scalar());
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.get(&[]), Ok(42));
        *scalar.get_mut(&[]).unwrap() = 7;
        assert_eq!(scalar.get(&[]), Ok(7));

        let empty = HostTensor::<f32>::zeros(vec![3, 0, 2]).unwrap();
        assert!(empty.layout().is_empty());
        assert_eq!(empty.numel(), 0);
        assert_eq!(empty.layout().element_bounds(), None);
        assert!(TensorLayout::with_strides(vec![0], vec![1], 0, 0).is_ok());
        assert!(TensorLayout::with_strides(vec![0], vec![1], 1, 0).is_err());
    }

    #[test]
    fn rejects_invalid_rank_overflow_bounds_and_overlap() {
        assert!(TensorLayout::row_major(vec![1; MAX_TENSOR_RANK + 1]).is_err());
        assert!(TensorLayout::row_major(vec![usize::MAX / 2, 4]).is_err());
        assert!(TensorLayout::with_strides(vec![2, 3], vec![1], 0, 6).is_err());
        assert!(TensorLayout::with_strides(vec![4], vec![2], 0, 6).is_err());
        assert!(TensorLayout::with_strides(vec![3], vec![-1], 1, 4).is_err());

        // Read-only view allows zero stride and overlapping strides.
        assert!(TensorLayout::with_strides(vec![4], vec![0], 0, 1).is_ok());
        assert!(TensorLayout::with_strides(vec![2, 2], vec![1, 1], 0, 3).is_ok());

        // Mutable view rejects zero stride and overlapping strides.
        assert!(TensorLayout::with_strides_mut(vec![4], vec![0], 0, 1).is_err());
        assert!(TensorLayout::with_strides_mut(vec![2, 2], vec![1, 1], 0, 3).is_err());
        assert!(TensorLayout::with_strides_mut(vec![2, 3], vec![2, 1], 0, 6).is_err());

        // Mutable view accepts non-overlapping negative stride.
        assert!(TensorLayout::with_strides_mut(vec![4], vec![-1], 3, 4).is_ok());
    }

    #[test]
    fn transpose_and_slice_with_negative_step() {
        let data: Vec<i32> = (0..12).collect();
        let t = HostTensor::from_vec(data, vec![3, 4]).unwrap();
        let vt = t.view().transpose(0, 1).unwrap();
        assert_eq!(vt.shape(), &[4, 3]);
        assert_eq!(vt.get(&[2, 1]), Ok(6));

        let rev = t.layout().slice_dim(1, 0, 4, -2).unwrap();
        assert_eq!(rev.shape(), &[3, 2]);
        assert_eq!(rev.strides(), &[4, -2]);
        assert_eq!(rev.offset(), 3);
        let rv = TensorView::new(
            t.as_slice(),
            rev.shape().to_vec(),
            rev.strides().to_vec(),
            rev.offset(),
        )
        .unwrap();
        assert_eq!(rv.to_contiguous_vec(), vec![3, 1, 7, 5, 11, 9]);
    }
}
