use std::any::TypeId;
use std::fmt;
use std::mem::{align_of, size_of};

const _: () = assert!(
    cfg!(target_endian = "little"),
    "CuRust requires a little-endian host"
);

/// Raw integer representation of [`DType`] across the C ABI boundary.
pub type CurustRawDType = u32;

/// Stable data type identifier shared with the C/C++/CUDA bridge.
///
/// Value `0` is deliberately reserved as invalid so zero-initialized C structs
/// are never misinterpreted as a valid dtype.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE-754 floating point (`float`).
    F32 = 1,
    /// 64-bit IEEE-754 floating point (`double`).
    F64 = 2,
    /// 32-bit two's-complement signed integer (`int32_t`).
    I32 = 3,
    /// 64-bit two's-complement signed integer (`int64_t`).
    I64 = 4,
    /// Custom `bytemuck::Pod + Zeroable` struct (allocation and transfer only).
    Custom = 100,
}

const _: () = {
    assert!(size_of::<DType>() == size_of::<CurustRawDType>());
    assert!(align_of::<DType>() == align_of::<CurustRawDType>());
    assert!(size_of::<f32>() == 4 && align_of::<f32>() == 4);
    assert!(size_of::<f64>() == 8 && align_of::<f64>() == 8);
    assert!(size_of::<i32>() == 4 && align_of::<i32>() == 4);
    assert!(size_of::<i64>() == 8 && align_of::<i64>() == 8);
};

impl TryFrom<CurustRawDType> for DType {
    type Error = CurustRawDType;

    fn try_from(code: CurustRawDType) -> std::result::Result<Self, Self::Error> {
        match code {
            1 => Ok(Self::F32),
            2 => Ok(Self::F64),
            3 => Ok(Self::I32),
            4 => Ok(Self::I64),
            100 => Ok(Self::Custom),
            other => Err(other),
        }
    }
}

impl DType {
    /// Returns the ABI-stable integer tag.
    #[must_use]
    pub const fn as_raw(self) -> CurustRawDType {
        self as CurustRawDType
    }

    /// Returns `true` if this dtype is one of the four supported compute kernel scalars.
    #[must_use]
    pub const fn is_numeric(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::I32 | Self::I64)
    }

    /// Returns the fixed byte size for built-in numeric scalar types, or `None` for `Custom`.
    #[must_use]
    pub const fn fixed_size(self) -> Option<usize> {
        match self {
            Self::F32 | Self::I32 => Some(4),
            Self::F64 | Self::I64 => Some(8),
            Self::Custom => None,
        }
    }

    /// Returns the fixed alignment in bytes for built-in numeric scalar types, or `None` for `Custom`.
    #[must_use]
    pub const fn fixed_align(self) -> Option<usize> {
        match self {
            Self::F32 | Self::I32 => Some(4),
            Self::F64 | Self::I64 => Some(8),
            Self::Custom => None,
        }
    }

    /// Returns a human-readable dtype name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::Custom => "custom",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Sealed trait marking the four numeric scalar types supported by compute kernels:
/// `f32`, `f64`, `i32`, and `i64`.
///
/// External types cannot implement `NumericElement`:
///
/// ```compile_fail
/// use curust_core::{DType, NumericElement, Pod, Zeroable};
///
/// #[repr(C)]
/// #[derive(Copy, Clone, Pod, Zeroable)]
/// struct MyScalar(u32);
///
/// impl NumericElement for MyScalar {
///     const DTYPE: DType = DType::Custom;
/// }
/// ```
pub trait NumericElement:
    sealed::Sealed + bytemuck::Pod + bytemuck::Zeroable + Send + Sync + 'static
{
    /// ABI-stable dtype tag for this scalar type.
    const DTYPE: DType;

    /// Elementwise addition (`+` for floats, wrapping add for signed integers).
    fn add_op(self, rhs: Self) -> Self;

    /// Fused multiply-add (`mul_add` for floats, wrapping `self * x + y` for signed integers).
    fn mul_add_op(self, x: Self, y: Self) -> Self;

    /// Encodes the scalar value into raw 64-bit ABI payload bits.
    fn to_raw_bits(self) -> u64;

    /// Decodes a scalar value from raw 64-bit ABI payload bits.
    fn from_raw_bits(bits: u64) -> Self;
}

impl sealed::Sealed for f32 {}
impl NumericElement for f32 {
    const DTYPE: DType = DType::F32;

    #[inline]
    fn add_op(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline]
    fn mul_add_op(self, x: Self, y: Self) -> Self {
        self.mul_add(x, y)
    }

    #[inline]
    fn to_raw_bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    #[inline]
    fn from_raw_bits(bits: u64) -> Self {
        Self::from_bits(bits as u32)
    }
}

impl sealed::Sealed for f64 {}
impl NumericElement for f64 {
    const DTYPE: DType = DType::F64;

    #[inline]
    fn add_op(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline]
    fn mul_add_op(self, x: Self, y: Self) -> Self {
        self.mul_add(x, y)
    }

    #[inline]
    fn to_raw_bits(self) -> u64 {
        self.to_bits()
    }

    #[inline]
    fn from_raw_bits(bits: u64) -> Self {
        Self::from_bits(bits)
    }
}

impl sealed::Sealed for i32 {}
impl NumericElement for i32 {
    const DTYPE: DType = DType::I32;

    #[inline]
    fn add_op(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }

    #[inline]
    fn mul_add_op(self, x: Self, y: Self) -> Self {
        self.wrapping_mul(x).wrapping_add(y)
    }

    #[inline]
    fn to_raw_bits(self) -> u64 {
        u64::from(self as u32)
    }

    #[inline]
    fn from_raw_bits(bits: u64) -> Self {
        (bits as u32) as Self
    }
}

impl sealed::Sealed for i64 {}
impl NumericElement for i64 {
    const DTYPE: DType = DType::I64;

    #[inline]
    fn add_op(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }

    #[inline]
    fn mul_add_op(self, x: Self, y: Self) -> Self {
        self.wrapping_mul(x).wrapping_add(y)
    }

    #[inline]
    fn to_raw_bits(self) -> u64 {
        self as u64
    }

    #[inline]
    fn from_raw_bits(bits: u64) -> Self {
        bits as Self
    }
}

/// Marker trait for types safe to allocate and copy verbatim across host and device memory.
///
/// `#[repr(C)]` alone is **not** sufficient because a struct may contain uninitialized
/// padding bytes, invalid bit patterns (e.g., `bool`, references, enums), or host pointers.
/// Types must implement `bytemuck::Pod + bytemuck::Zeroable`.
///
/// A plain `#[repr(C)]` struct without `Pod + Zeroable` is rejected:
///
/// ```compile_fail
/// use curust_core::DeviceCopy;
///
/// #[repr(C)]
/// #[derive(Copy, Clone)]
/// struct NotPod {
///     x: f32,
///     y: f32,
/// }
///
/// fn assert_copy<T: DeviceCopy>() {}
/// assert_copy::<NotPod>();
/// ```
///
/// A `#[repr(C)]` struct with implicit padding fails `#[derive(Pod)]`:
///
/// ```compile_fail
/// use curust_core::{DeviceCopy, Pod, Zeroable};
///
/// #[repr(C)]
/// #[derive(Copy, Clone, Pod, Zeroable)]
/// struct Padded {
///     a: u8,
///     b: u32,
/// }
///
/// fn assert_copy<T: DeviceCopy>() {}
/// assert_copy::<Padded>();
/// ```
pub trait DeviceCopy: bytemuck::Pod + bytemuck::Zeroable + Send + Sync + 'static {}

impl<T: bytemuck::Pod + bytemuck::Zeroable + Send + Sync + 'static> DeviceCopy for T {}

/// Returns the [`DType`] tag corresponding to `T`.
///
/// Built-in numeric scalars return their dedicated tag; all other [`DeviceCopy`]
/// types return [`DType::Custom`].
#[must_use]
pub fn dtype_of<T: DeviceCopy>() -> DType {
    let tid = TypeId::of::<T>();
    if tid == TypeId::of::<f32>() {
        DType::F32
    } else if tid == TypeId::of::<f64>() {
        DType::F64
    } else if tid == TypeId::of::<i32>() {
        DType::I32
    } else if tid == TypeId::of::<i64>() {
        DType::I64
    } else {
        DType::Custom
    }
}

/// Views a slice of [`DeviceCopy`] values as immutable raw bytes for transfer.
#[must_use]
pub fn as_device_bytes<T: DeviceCopy>(slice: &[T]) -> &[u8] {
    bytemuck::cast_slice(slice)
}

/// Views a slice of [`DeviceCopy`] values as mutable raw bytes for transfer.
#[must_use]
pub fn as_device_bytes_mut<T: DeviceCopy>(slice: &mut [T]) -> &mut [u8] {
    bytemuck::cast_slice_mut(slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct PackedPair {
        a: u32,
        b: u32,
    }

    #[test]
    fn dtype_raw_round_trip() {
        let all = [
            (DType::F32, 1, Some(4), Some(4), true, "f32"),
            (DType::F64, 2, Some(8), Some(8), true, "f64"),
            (DType::I32, 3, Some(4), Some(4), true, "i32"),
            (DType::I64, 4, Some(8), Some(8), true, "i64"),
            (DType::Custom, 100, None, None, false, "custom"),
        ];
        for (dt, raw, sz, al, is_num, name) in all {
            assert_eq!(dt.as_raw(), raw);
            assert_eq!(DType::try_from(raw), Ok(dt));
            assert_eq!(dt.fixed_size(), sz);
            assert_eq!(dt.fixed_align(), al);
            assert_eq!(dt.is_numeric(), is_num);
            assert_eq!(dt.name(), name);
            assert_eq!(dt.to_string(), name);
        }

        for unknown in [0, 5, 99, 101, u32::MAX] {
            assert_eq!(DType::try_from(unknown), Err(unknown));
        }
    }

    #[test]
    fn dtype_of_distinguishes_numeric_and_custom() {
        assert_eq!(dtype_of::<f32>(), DType::F32);
        assert_eq!(dtype_of::<f64>(), DType::F64);
        assert_eq!(dtype_of::<i32>(), DType::I32);
        assert_eq!(dtype_of::<i64>(), DType::I64);
        assert_eq!(dtype_of::<PackedPair>(), DType::Custom);
    }

    #[test]
    fn device_byte_casting_preserves_bytes() {
        let src = [PackedPair { a: 1, b: 2 }, PackedPair { a: 3, b: 4 }];
        let bytes = as_device_bytes(&src);
        assert_eq!(bytes.len(), 16);

        let mut dst = [PackedPair { a: 0, b: 0 }; 2];
        as_device_bytes_mut(&mut dst).copy_from_slice(bytes);
        assert_eq!(dst, src);
    }
}
