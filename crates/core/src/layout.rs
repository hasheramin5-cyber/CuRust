use std::mem::{align_of, offset_of, size_of};

use crate::dtype::{dtype_of, CurustRawDType, DType, DeviceCopy, NumericElement};
use crate::error::{CuRustError, Result};

/// Maximum alignment guaranteed by CUDA device allocations (`cudaMalloc`).
pub const MAX_SUPPORTED_ALIGN: usize = 256;

/// ABI-aligned layout descriptor for a single field inside a custom struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldLayout {
    pub dtype: CurustRawDType,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
}

const _: () = {
    assert!(size_of::<FieldLayout>() == 16);
    assert!(align_of::<FieldLayout>() == 4);
    assert!(offset_of!(FieldLayout, dtype) == 0);
    assert!(offset_of!(FieldLayout, offset) == 4);
    assert!(offset_of!(FieldLayout, size) == 8);
    assert!(offset_of!(FieldLayout, align) == 12);
};

/// Runtime layout metadata describing a scalar or custom struct type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeLayout {
    pub dtype: DType,
    pub size: usize,
    pub align: usize,
    pub fields: Vec<FieldLayout>,
}

impl TypeLayout {
    /// Builds the layout descriptor for a built-in [`NumericElement`].
    #[must_use]
    pub fn for_numeric<T: NumericElement>() -> Self {
        Self {
            dtype: T::DTYPE,
            size: size_of::<T>(),
            align: align_of::<T>(),
            fields: Vec::new(),
        }
    }

    /// Builds the layout descriptor for any [`DeviceCopy`] type without field metadata.
    #[must_use]
    pub fn for_type<T: DeviceCopy>() -> Self {
        Self {
            dtype: dtype_of::<T>(),
            size: size_of::<T>(),
            align: align_of::<T>(),
            fields: Vec::new(),
        }
    }

    /// Builds and validates a custom struct layout descriptor including explicit field metadata.
    pub fn for_custom_with_fields<T: DeviceCopy>(fields: Vec<FieldLayout>) -> Result<Self> {
        let layout = Self {
            dtype: dtype_of::<T>(),
            size: size_of::<T>(),
            align: align_of::<T>(),
            fields,
        };
        validate_type_layout(&layout)?;
        Ok(layout)
    }
}

/// Validates that `dtype` is supported by compute kernels (`f32`, `f64`, `i32`, `i64`).
pub fn validate_kernel_dtype(dtype: DType) -> Result<()> {
    if dtype.is_numeric() {
        Ok(())
    } else {
        Err(CuRustError::Unsupported(format!(
            "dtype '{dtype}' is supported for allocation and transfer only, not compute kernels"
        )))
    }
}

/// Validates a raw integer dtype tag for compute kernel execution.
pub fn validate_raw_kernel_dtype(raw_dtype: CurustRawDType) -> Result<DType> {
    let dtype = DType::try_from(raw_dtype)
        .map_err(|code| CuRustError::InvalidInput(format!("unknown dtype tag: {code}")))?;
    validate_kernel_dtype(dtype)?;
    Ok(dtype)
}

/// Validates a [`TypeLayout`] against CuRust's host/device layout invariants.
///
/// Enforces:
/// - non-zero size (rejects ZSTs)
/// - power-of-two alignment in `1..=MAX_SUPPORTED_ALIGN`
/// - `size % align == 0` and `size <= u32::MAX`
/// - exact size, alignment, and empty fields for built-in numeric types
/// - for custom structs with field metadata: valid field dtype tags, power-of-two alignment
///   `<= struct align`, aligned offsets, no overflow, and strictly contiguous layout with zero
///   interior or trailing padding.
pub fn validate_type_layout(layout: &TypeLayout) -> Result<()> {
    if layout.size == 0 {
        return Err(CuRustError::InvalidInput(
            "zero-sized types are not supported for device transfer".to_owned(),
        ));
    }
    if layout.align == 0 || !layout.align.is_power_of_two() {
        return Err(CuRustError::InvalidInput(format!(
            "type alignment must be a non-zero power of two, got {}",
            layout.align
        )));
    }
    if layout.align > MAX_SUPPORTED_ALIGN {
        return Err(CuRustError::InvalidInput(format!(
            "type alignment {} exceeds maximum supported alignment {MAX_SUPPORTED_ALIGN}",
            layout.align
        )));
    }
    if !layout.size.is_multiple_of(layout.align) {
        return Err(CuRustError::InvalidInput(format!(
            "type size {} is not a multiple of alignment {}",
            layout.size, layout.align
        )));
    }
    if layout.size > u32::MAX as usize {
        return Err(CuRustError::InvalidInput(format!(
            "type size {} exceeds u32::MAX ABI limit",
            layout.size
        )));
    }

    if layout.dtype.is_numeric() {
        let expected_size = layout.dtype.fixed_size().unwrap_or(0);
        let expected_align = layout.dtype.fixed_align().unwrap_or(0);
        if layout.size != expected_size || layout.align != expected_align {
            return Err(CuRustError::InvalidInput(format!(
                "numeric dtype '{}' layout mismatch: expected size={expected_size}, align={expected_align}; got size={}, align={}",
                layout.dtype, layout.size, layout.align
            )));
        }
        if !layout.fields.is_empty() {
            return Err(CuRustError::InvalidInput(format!(
                "numeric dtype '{}' must not specify struct field metadata",
                layout.dtype
            )));
        }
        return Ok(());
    }

    if !layout.fields.is_empty() {
        let mut cursor: usize = 0;
        for (idx, field) in layout.fields.iter().enumerate() {
            let fdtype = DType::try_from(field.dtype).map_err(|code| {
                CuRustError::InvalidInput(format!("field {idx} has unknown dtype tag {code}"))
            })?;
            let fsize = field.size as usize;
            let falign = field.align as usize;
            let foffset = field.offset as usize;

            if fsize == 0 {
                return Err(CuRustError::InvalidInput(format!(
                    "field {idx} must have non-zero size"
                )));
            }
            if falign == 0 || !falign.is_power_of_two() {
                return Err(CuRustError::InvalidInput(format!(
                    "field {idx} alignment must be a non-zero power of two, got {falign}"
                )));
            }
            if falign > layout.align {
                return Err(CuRustError::InvalidInput(format!(
                    "field {idx} alignment {falign} exceeds struct alignment {}",
                    layout.align
                )));
            }
            if !foffset.is_multiple_of(falign) {
                return Err(CuRustError::InvalidInput(format!(
                    "field {idx} offset {foffset} is not aligned to {falign}"
                )));
            }
            if fdtype.is_numeric()
                && (Some(fsize) != fdtype.fixed_size() || Some(falign) != fdtype.fixed_align())
            {
                return Err(CuRustError::InvalidInput(format!(
                    "field {idx} dtype '{fdtype}' does not match size={fsize}, align={falign}"
                )));
            }
            if foffset != cursor {
                return Err(CuRustError::InvalidInput(format!(
                    "field {idx} breaks contiguous zero-padding layout: expected offset {cursor}, got {foffset}"
                )));
            }
            let end = foffset.checked_add(fsize).ok_or_else(|| {
                CuRustError::InvalidInput(format!("field {idx} offset+size overflows usize"))
            })?;
            if end > layout.size {
                return Err(CuRustError::InvalidInput(format!(
                    "field {idx} ends at byte {end}, exceeding struct size {}",
                    layout.size
                )));
            }
            cursor = end;
        }
        if cursor != layout.size {
            return Err(CuRustError::InvalidInput(format!(
                "trailing padding detected: fields end at byte {cursor}, struct size is {}",
                layout.size
            )));
        }
    }

    Ok(())
}

/// Validates both layouts and verifies they describe the exact same binary layout.
pub fn validate_layout_match(expected: &TypeLayout, actual: &TypeLayout) -> Result<()> {
    validate_type_layout(expected)?;
    validate_type_layout(actual)?;

    if expected.dtype != actual.dtype
        || expected.size != actual.size
        || expected.align != actual.align
        || expected.fields != actual.fields
    {
        return Err(CuRustError::InvalidInput(format!(
            "type layout mismatch: expected (dtype={}, size={}, align={}, fields={}), got (dtype={}, size={}, align={}, fields={})",
            expected.dtype,
            expected.size,
            expected.align,
            expected.fields.len(),
            actual.dtype,
            actual.size,
            actual.align,
            actual.fields.len()
        )));
    }
    Ok(())
}

/// Compile-time helper used by [`assert_device_layout!`] to verify contiguous,
/// aligned, padding-free field layout.
#[doc(hidden)]
pub const fn _check_contiguous_fields(
    struct_size: usize,
    struct_align: usize,
    fields: &[(usize, usize, usize)],
) {
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < fields.len() {
        let (offset, fsize, falign) = fields[i];
        assert!(fsize > 0, "zero-sized fields are not supported");
        assert!(
            falign > 0 && falign.is_power_of_two(),
            "field alignment must be a power of two"
        );
        assert!(
            falign <= struct_align,
            "field alignment exceeds struct alignment"
        );
        assert!(offset % falign == 0, "field offset is misaligned");
        assert!(
            offset == cursor,
            "fields must be contiguous without padding"
        );
        cursor += fsize;
        i += 1;
    }
    assert!(cursor == struct_size, "trailing padding bytes detected");
}

/// Asserts at compile time that a type implements [`DeviceCopy`] and matches the
/// expected size, alignment, and (optionally) contiguous padding-free field offsets.
#[macro_export]
macro_rules! assert_device_layout {
    (
        $ty:ty,
        size = $expected_size:expr,
        align = $expected_align:expr
        $(, fields = [ $( $field:ident : $fty:ty => $offset:expr ),* $(,)? ] )?
    ) => {
        const _: () = {
            const fn _assert_device_copy<T: $crate::DeviceCopy>() {}
            _assert_device_copy::<$ty>();
            let _size = ::core::mem::size_of::<$ty>();
            let _align = ::core::mem::align_of::<$ty>();
            assert!(_size > 0, "zero-sized types are not supported for device transfer");
            assert!(_size == $expected_size, "type size mismatch");
            assert!(_align == $expected_align, "type alignment mismatch");
            assert!(
                _align <= $crate::MAX_SUPPORTED_ALIGN,
                "type alignment exceeds CUDA max supported alignment (256 bytes)"
            );
            assert!(_size % _align == 0, "type size must be a multiple of alignment");
            $(
                $(
                    assert!(
                        ::core::mem::offset_of!($ty, $field) == $offset,
                        "field offset mismatch"
                    );
                )*
                $crate::_check_contiguous_fields(
                    _size,
                    _align,
                    &[ $( (::core::mem::offset_of!($ty, $field), ::core::mem::size_of::<$fty>(), ::core::mem::align_of::<$fty>()) ),* ],
                );
            )?
        };
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    struct TestParticle {
        x: f32,
        y: f32,
        mass: f64,
        id: i64,
    }

    assert_device_layout!(
        TestParticle,
        size = 24,
        align = 8,
        fields = [
            x: f32 => 0,
            y: f32 => 4,
            mass: f64 => 8,
            id: i64 => 16,
        ]
    );

    fn sample_particle_layout() -> TypeLayout {
        TypeLayout::for_custom_with_fields::<TestParticle>(vec![
            FieldLayout {
                dtype: DType::F32.as_raw(),
                offset: 0,
                size: 4,
                align: 4,
            },
            FieldLayout {
                dtype: DType::F32.as_raw(),
                offset: 4,
                size: 4,
                align: 4,
            },
            FieldLayout {
                dtype: DType::F64.as_raw(),
                offset: 8,
                size: 8,
                align: 8,
            },
            FieldLayout {
                dtype: DType::I64.as_raw(),
                offset: 16,
                size: 8,
                align: 8,
            },
        ])
        .unwrap()
    }

    #[test]
    fn numeric_layouts_and_kernel_dtype_validation() {
        for layout in [
            TypeLayout::for_numeric::<f32>(),
            TypeLayout::for_numeric::<f64>(),
            TypeLayout::for_numeric::<i32>(),
            TypeLayout::for_numeric::<i64>(),
        ] {
            assert!(validate_type_layout(&layout).is_ok());
            assert!(validate_kernel_dtype(layout.dtype).is_ok());
            assert_eq!(
                validate_raw_kernel_dtype(layout.dtype.as_raw()),
                Ok(layout.dtype)
            );
        }

        assert!(matches!(
            validate_kernel_dtype(DType::Custom),
            Err(CuRustError::Unsupported(_))
        ));
        assert!(matches!(
            validate_raw_kernel_dtype(DType::Custom.as_raw()),
            Err(CuRustError::Unsupported(_))
        ));
        assert!(matches!(
            validate_raw_kernel_dtype(0),
            Err(CuRustError::InvalidInput(_))
        ));
    }

    #[test]
    fn custom_layout_accepts_valid_and_matches() {
        let a = sample_particle_layout();
        let b = sample_particle_layout();
        assert!(validate_layout_match(&a, &b).is_ok());

        let mut modified = b;
        modified.fields[1].offset = 8;
        assert!(validate_layout_match(&a, &modified).is_err());
    }

    #[test]
    fn layout_validation_rejects_invalid_descriptors() {
        // ZST
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::Custom,
            size: 0,
            align: 1,
            fields: vec![],
        })
        .is_err());

        // align == 0, non-power-of-two, > MAX_SUPPORTED_ALIGN
        for bad_align in [0, 3, 512] {
            assert!(validate_type_layout(&TypeLayout {
                dtype: DType::Custom,
                size: 512,
                align: bad_align,
                fields: vec![],
            })
            .is_err());
        }

        // size not multiple of align
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::Custom,
            size: 10,
            align: 4,
            fields: vec![],
        })
        .is_err());

        // Numeric scalar size mismatch
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::F32,
            size: 8,
            align: 4,
            fields: vec![],
        })
        .is_err());

        // Numeric scalar with fields
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::F32,
            size: 4,
            align: 4,
            fields: vec![FieldLayout {
                dtype: DType::F32.as_raw(),
                offset: 0,
                size: 4,
                align: 4,
            }],
        })
        .is_err());

        // Interior padding gap
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::Custom,
            size: 16,
            align: 8,
            fields: vec![
                FieldLayout {
                    dtype: DType::F32.as_raw(),
                    offset: 0,
                    size: 4,
                    align: 4,
                },
                FieldLayout {
                    dtype: DType::F64.as_raw(),
                    offset: 8,
                    size: 8,
                    align: 8,
                },
            ],
        })
        .is_err());

        // Trailing padding
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::Custom,
            size: 16,
            align: 8,
            fields: vec![FieldLayout {
                dtype: DType::F64.as_raw(),
                offset: 0,
                size: 8,
                align: 8,
            }],
        })
        .is_err());

        // Overlapping fields
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::Custom,
            size: 8,
            align: 4,
            fields: vec![
                FieldLayout {
                    dtype: DType::F32.as_raw(),
                    offset: 0,
                    size: 4,
                    align: 4,
                },
                FieldLayout {
                    dtype: DType::F32.as_raw(),
                    offset: 2,
                    size: 4,
                    align: 4,
                },
            ],
        })
        .is_err());

        // Misaligned field offset
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::Custom,
            size: 12,
            align: 4,
            fields: vec![
                FieldLayout {
                    dtype: DType::Custom.as_raw(),
                    offset: 0,
                    size: 2,
                    align: 1,
                },
                FieldLayout {
                    dtype: DType::F32.as_raw(),
                    offset: 2,
                    size: 4,
                    align: 4,
                },
            ],
        })
        .is_err());

        // Unknown field dtype tag
        assert!(validate_type_layout(&TypeLayout {
            dtype: DType::Custom,
            size: 4,
            align: 4,
            fields: vec![FieldLayout {
                dtype: 0,
                offset: 0,
                size: 4,
                align: 4,
            }],
        })
        .is_err());
    }
}
