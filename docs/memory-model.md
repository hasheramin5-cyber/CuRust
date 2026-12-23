# CuRust Memory Model and Layout Rules

This document specifies how CuRust represents numeric scalars and custom structs across Rust, C++, and NVIDIA CUDA.

## Supported Data Types (`DType` / `CurustDType`)

| Rust Type | C / CUDA Type | Tag (`u32`) | Size (bytes) | Align (bytes) | Kernels | Allocation & Transfer |
|---|---|---:|---:|---:|---|---|
| `f32` | `float` | `1` | 4 | 4 | Yes | Yes |
| `f64` | `double` | `2` | 8 | 8 | Yes | Yes |
| `i32` | `int32_t` | `3` | 4 | 4 | Yes | Yes |
| `i64` | `int64_t` | `4` | 8 | 8 | Yes | Yes |
| Custom `DeviceCopy` struct | Matching `#[repr(C)]` / C struct | `100` | Struct size | Struct align | No (`Unsupported`) | Yes |

Value `0` is deliberately reserved as invalid so zero-initialized C descriptors cannot silently alias `f32`.

## Sealed `NumericElement` vs. `DeviceCopy`

- **`NumericElement`** is a sealed trait implemented **only** for `f32`, `f64`, `i32`, and `i64`. External crates cannot implement it. Compute kernels accept only `NumericElement` types.
- **`DeviceCopy`** is a marker trait automatically implemented for any `bytemuck::Pod + bytemuck::Zeroable + Send + Sync + 'static` type. Custom structs implementing `DeviceCopy` are supported for device allocation and raw host-device byte transfer (`as_device_bytes` / `as_device_bytes_mut`).

### Why `#[repr(C)]` Alone Is Not Sufficient

`#[repr(C)]` fixes field ordering and ABI layout, but it does **not** guarantee that a type is safe to copy as raw bytes:

1. **Implicit padding**: A struct such as `{ a: u8, b: u32 }` contains 3 uninitialized padding bytes. Reading or copying those bytes across FFI or to a GPU is undefined behavior in Rust.
2. **Invalid bit patterns**: Types such as `bool`, `char`, references, `NonNull`, `NonZero*`, and enums with niches cannot represent arbitrary bit patterns returned from device memory.
3. **Host pointers and interior mutability**: Raw pointers, references, `UnsafeCell`, and heap handles (`Vec`, `String`) are meaningless or unsafe on the GPU.

Requiring `bytemuck::Pod + bytemuck::Zeroable` enforces at compile time that all bit patterns are valid and that there are no implicit padding bytes. Types needing alignment must insert explicit padding fields (for example `_pad: [u8; 3]`) initialized to zero.

## Padding, Alignment, and Layout Validation

All device-transferable types must satisfy:

- **Non-zero size**: Zero-sized types (ZSTs) are rejected.
- **Alignment bounds**: Alignment must be a power of two in `1..=256` bytes (`MAX_SUPPORTED_ALIGN` / `CURUST_MAX_SUPPORTED_ALIGN`), matching CUDA `cudaMalloc`'s 256-byte base alignment guarantee.
- **Size multiple of alignment**: `size % align == 0`.
- **ABI range**: `size <= u32::MAX`.
- **Contiguous, padding-free field descriptors**: When field metadata (`FieldLayout` / `CurustFieldLayout`) is supplied for a custom struct, fields must have non-zero size, valid dtype tags, power-of-two alignment `<=` struct alignment, aligned offsets, exact scalar sizes/alignments for numeric fields, no overlap, no interior gaps, and no trailing padding.

### Compile-Time Verification

- **Rust**: `assert_device_layout!` verifies `DeviceCopy`, `size_of`, `align_of`, `<= 256` alignment, `size % align == 0`, `offset_of!`, and contiguous padding-free fields at compile time.
- **C++**: `curust_bridge.cpp` uses `static_assert` on `sizeof`, `alignof`, and `offsetof` for `CurustDType`, built-in scalars, `CurustFieldLayout`, `CurustTypeLayout`, and the reference `CurustSampleParticle` struct.

### Runtime Verification Across FFI

- `curust_core::validate_type_layout` and `curust_core::validate_layout_match` validate descriptors in Rust.
- `curust_validate_type_layout` and `curust_compare_type_layouts` enforce the exact same rules in the C++ bridge.
- `curust_cuda_backend::validate_type_layout_ffi` validates a `TypeLayout` through the native bridge when compiled with CUDA/native support, and via `curust_core::validate_type_layout` in CPU-only stub mode.

## Host-Device Byte Interpretation Rules

- **Endianness**: CuRust requires a little-endian host (enforced by a compile-time assertion in `crates/core/src/dtype.rs`), matching NVIDIA GPUs.
- **Floating-point**: IEEE-754 binary32 (`f32` / `float`) and binary64 (`f64` / `double`). `axpy` uses `mul_add` on CPU and `fmaf`/`fma` on CUDA (expected parity tolerances: `<= 1e-5` for `f32` `vector_add`, `<= 1e-4` for `f32` `axpy`, `<= 1e-12` for `f64`).
- **Signed integers**: Two's-complement 32-bit (`i32` / `int32_t`) and 64-bit (`i64` / `int64_t`). On CPU, operations use `wrapping_add` / `wrapping_mul`. On CUDA, signed integer kernels compute in `uint32_t` / `uint64_t` and cast back to signed types to avoid C++ signed-overflow undefined behavior and match Rust bit-for-bit.
- **Custom structs**: Copied verbatim via `bytemuck::cast_slice`; fields must contain only plain data valid on both host and device (never host pointers or references).

## N-Dimensional Tensors and Views

- **Maximum rank**: `MAX_TENSOR_RANK = 8` (`CURUST_MAX_TENSOR_RANK = 8`).
- **Strides**: Measured in **elements** (not bytes). `TensorView` accepts positive, zero, and negative strides; `TensorViewMut` rejects any overlapping (aliasing) strides.
- **Bounds checking**: Rank, shape product, and `offset + sum_d (dim_d - 1) * stride_d` are checked with overflow-safe arithmetic (`i128` in Rust, portable checked `uint64_t` in C++).
- **Rank-0 scalars & zero-sized tensors**: Rank-0 (`shape = []`, `numel = 1`) addresses `buffer[offset]`. Any zero dimension produces `numel = 0`, requires `offset <= buffer_len`, and executes as a no-op after shape validation.
- **No broadcasting**: Elementwise tensor `axpy` and `add` require identical shapes across all operands.
