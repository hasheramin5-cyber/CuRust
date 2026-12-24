#include "curust_ffi.h"
#include "curust_bridge_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>

#if CURUST_HAS_CUDA
#include <cuda_runtime.h>
#include "curust_kernels.cuh"
#endif

static_assert(
    sizeof(CurustStatus) == sizeof(int32_t),
    "CurustStatus must match int32_t across FFI"
);
static_assert(
    sizeof(CurustDType) == sizeof(uint32_t),
    "CurustDType must match uint32_t across FFI"
);
static_assert(sizeof(float) == 4 && alignof(float) == 4, "float must be 4-byte aligned 32-bit");
static_assert(sizeof(double) == 8 && alignof(double) == 8, "double must be 8-byte aligned 64-bit");
static_assert(sizeof(int32_t) == 4 && alignof(int32_t) == 4, "int32_t must be 4-byte aligned 32-bit");
static_assert(sizeof(int64_t) == 8 && alignof(int64_t) == 8, "int64_t must be 8-byte aligned 64-bit");
static_assert(sizeof(CurustFieldLayout) == 16 && alignof(CurustFieldLayout) == 4,
              "CurustFieldLayout layout mismatch");
static_assert(offsetof(CurustFieldLayout, dtype) == 0, "CurustFieldLayout.dtype offset");
static_assert(offsetof(CurustFieldLayout, offset) == 4, "CurustFieldLayout.offset offset");
static_assert(offsetof(CurustFieldLayout, size) == 8, "CurustFieldLayout.size offset");
static_assert(offsetof(CurustFieldLayout, align) == 12, "CurustFieldLayout.align offset");
static_assert(offsetof(CurustTypeLayout, dtype) == 0, "CurustTypeLayout.dtype offset");
static_assert(offsetof(CurustTypeLayout, size) == 4, "CurustTypeLayout.size offset");
static_assert(offsetof(CurustTypeLayout, align) == 8, "CurustTypeLayout.align offset");
static_assert(offsetof(CurustTypeLayout, field_count) == 12, "CurustTypeLayout.field_count offset");
static_assert(offsetof(CurustTypeLayout, fields) == 16, "CurustTypeLayout.fields offset");
#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(CurustTypeLayout) == 24 && alignof(CurustTypeLayout) == 8,
              "CurustTypeLayout 64-bit layout mismatch");
#endif
static_assert(sizeof(CurustDeviceInfo) == 288 && alignof(CurustDeviceInfo) == 8,
              "CurustDeviceInfo size/align mismatch");
static_assert(offsetof(CurustDeviceInfo, device_id) == 0, "CurustDeviceInfo.device_id offset");
static_assert(offsetof(CurustDeviceInfo, compute_major) == 4, "CurustDeviceInfo.compute_major offset");
static_assert(offsetof(CurustDeviceInfo, compute_minor) == 8, "CurustDeviceInfo.compute_minor offset");
static_assert(offsetof(CurustDeviceInfo, multi_processor_count) == 12,
              "CurustDeviceInfo.multi_processor_count offset");
static_assert(offsetof(CurustDeviceInfo, max_threads_per_block) == 16,
              "CurustDeviceInfo.max_threads_per_block offset");
static_assert(offsetof(CurustDeviceInfo, max_grid_dim_x) == 20,
              "CurustDeviceInfo.max_grid_dim_x offset");
static_assert(offsetof(CurustDeviceInfo, total_global_mem_bytes) == 24,
              "CurustDeviceInfo.total_global_mem_bytes offset");
static_assert(offsetof(CurustDeviceInfo, name) == 32, "CurustDeviceInfo.name offset");
static_assert(sizeof(CurustSampleParticle) == 24 && alignof(CurustSampleParticle) == 8,
              "CurustSampleParticle size/align mismatch");
static_assert(offsetof(CurustSampleParticle, x) == 0, "CurustSampleParticle.x offset");
static_assert(offsetof(CurustSampleParticle, y) == 4, "CurustSampleParticle.y offset");
static_assert(offsetof(CurustSampleParticle, mass) == 8, "CurustSampleParticle.mass offset");
static_assert(offsetof(CurustSampleParticle, id) == 16, "CurustSampleParticle.id offset");
static_assert(sizeof(CurustScalar) == 16 && alignof(CurustScalar) == 8,
              "CurustScalar size/align mismatch");
static_assert(offsetof(CurustScalar, dtype) == 0, "CurustScalar.dtype offset");
static_assert(offsetof(CurustScalar, reserved) == 4, "CurustScalar.reserved offset");
static_assert(offsetof(CurustScalar, bits) == 8, "CurustScalar.bits offset");
static_assert(sizeof(CurustStridedTensorDesc) == 144 && alignof(CurustStridedTensorDesc) == 8,
              "CurustStridedTensorDesc size/align mismatch");
static_assert(offsetof(CurustStridedTensorDesc, dtype) == 0,
              "CurustStridedTensorDesc.dtype offset");
static_assert(offsetof(CurustStridedTensorDesc, rank) == 4,
              "CurustStridedTensorDesc.rank offset");
static_assert(offsetof(CurustStridedTensorDesc, offset) == 8,
              "CurustStridedTensorDesc.offset offset");
static_assert(offsetof(CurustStridedTensorDesc, shape) == 16,
              "CurustStridedTensorDesc.shape offset");
static_assert(offsetof(CurustStridedTensorDesc, strides) == 80,
              "CurustStridedTensorDesc.strides offset");

namespace {

bool is_power_of_two_u32(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

bool is_known_dtype(uint32_t dtype) noexcept {
    return dtype == CURUST_DTYPE_F32 ||
           dtype == CURUST_DTYPE_F64 ||
           dtype == CURUST_DTYPE_I32 ||
           dtype == CURUST_DTYPE_I64 ||
           dtype == CURUST_DTYPE_CUSTOM;
}

bool is_numeric_dtype(uint32_t dtype) noexcept {
    return dtype == CURUST_DTYPE_F32 ||
           dtype == CURUST_DTYPE_F64 ||
           dtype == CURUST_DTYPE_I32 ||
           dtype == CURUST_DTYPE_I64;
}

void set_context_error(CurustContext* ctx, const char* msg) noexcept {
    if (!ctx) {
        return;
    }
    try {
        ctx->last_error = (msg != nullptr) ? msg : "";
    } catch (...) {
        // Never allow allocation errors in diagnostics to unwind across FFI.
    }
}

void set_stream_error(CurustStream* stream, const char* msg) noexcept {
    if (!stream) {
        return;
    }
    try {
        stream->last_error = (msg != nullptr) ? msg : "";
    } catch (...) {
        // Never allow allocation errors in diagnostics to unwind across FFI.
    }
}

bool check_buffer_device(
    CurustContext* ctx,
    const CurustDeviceBuffer* buf,
    const char* err_msg
) noexcept {
    if (buf->device_id != ctx->device_id) {
        set_context_error(ctx, err_msg);
        return false;
    }
    return true;
}

bool check_buffer_f32(
    CurustContext* ctx,
    const CurustDeviceBuffer* buf,
    const char* err_msg
) noexcept {
    if (buf->dtype != CURUST_DTYPE_F32 || buf->elem_size != sizeof(float)) {
        set_context_error(ctx, err_msg);
        return false;
    }
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    *out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

uint64_t abs_i64_to_u64(int64_t v) noexcept {
    return (v < 0) ? (uint64_t{0} - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
}

bool tensor_descs_same_shape(
    const CurustStridedTensorDesc& a,
    const CurustStridedTensorDesc& b
) noexcept {
    if (a.rank != b.rank) {
        return false;
    }
    for (uint32_t d = 0u; d < a.rank; ++d) {
        if (a.shape[d] != b.shape[d]) {
            return false;
        }
    }
    return true;
}

bool tensor_descs_identical_layout(
    const CurustStridedTensorDesc& a,
    const CurustStridedTensorDesc& b
) noexcept {
    if (a.rank != b.rank || a.offset != b.offset) {
        return false;
    }
    for (uint32_t d = 0u; d < a.rank; ++d) {
        if (a.shape[d] != b.shape[d] || a.strides[d] != b.strides[d]) {
            return false;
        }
    }
    return true;
}

bool desc_has_internal_overlap(
    const CurustStridedTensorDesc& desc,
    uint64_t numel
) noexcept {
    if (numel <= 1u) {
        return false;
    }
    std::pair<uint64_t, uint64_t> active[CURUST_MAX_TENSOR_RANK];
    uint32_t count = 0u;
    for (uint32_t d = 0u; d < desc.rank; ++d) {
        if (desc.shape[d] <= 1u) {
            continue;
        }
        if (desc.strides[d] == 0) {
            return true;
        }
        active[count++] = {abs_i64_to_u64(desc.strides[d]), desc.shape[d]};
    }
    std::sort(active, active + count, [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });
    uint64_t max_span = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint64_t abs_stride = active[i].first;
        const uint64_t dim = active[i].second;
        if (abs_stride <= max_span) {
            return true;
        }
        uint64_t delta = 0u;
        if (!checked_mul_u64(dim - 1u, abs_stride, &delta)) {
            return true;
        }
        uint64_t next = 0u;
        if (!checked_add_u64(max_span, delta, &next)) {
            return true;
        }
        max_span = next;
    }
    return false;
}

CurustStatus validate_strided_desc(
    CurustContext* ctx,
    const CurustDeviceBuffer* buf,
    const CurustStridedTensorDesc* desc,
    bool require_non_overlapping,
    uint64_t* out_numel,
    uint64_t* out_min_idx,
    uint64_t* out_max_idx
) noexcept {
    if (!desc) {
        return CURUST_STATUS_NULL_POINTER;
    }
    const CurustStatus dt_status = curust_validate_kernel_dtype(desc->dtype);
    if (dt_status != CURUST_STATUS_OK) {
        set_context_error(ctx, "Unsupported or invalid tensor dtype");
        return dt_status;
    }
    if (desc->dtype != buf->dtype || buf->elem_size != curust_dtype_size(desc->dtype)) {
        set_context_error(ctx, "Tensor descriptor dtype/size does not match device buffer");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (desc->rank > CURUST_MAX_TENSOR_RANK) {
        set_context_error(ctx, "Tensor rank exceeds CURUST_MAX_TENSOR_RANK");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }

    uint64_t numel = 1u;
    for (uint32_t d = 0u; d < desc->rank; ++d) {
        uint64_t next = 0u;
        if (!checked_mul_u64(numel, desc->shape[d], &next)) {
            set_context_error(ctx, "Tensor shape product overflows uint64_t");
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        numel = next;
    }
    if (numel > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        set_context_error(ctx, "Tensor element count exceeds size_t");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }

    const uint64_t buf_len = static_cast<uint64_t>(buf->len);
    uint64_t min_idx = desc->offset;
    uint64_t max_idx = desc->offset;

    if (numel == 0u) {
        if (desc->offset > buf_len) {
            set_context_error(ctx, "Empty tensor offset exceeds buffer length");
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
    } else {
        uint64_t neg_span = 0u;
        uint64_t pos_span = 0u;
        for (uint32_t d = 0u; d < desc->rank; ++d) {
            if (desc->shape[d] <= 1u) {
                continue;
            }
            const uint64_t steps = desc->shape[d] - 1u;
            const uint64_t abs_stride = abs_i64_to_u64(desc->strides[d]);
            uint64_t span = 0u;
            if (!checked_mul_u64(steps, abs_stride, &span)) {
                set_context_error(ctx, "Tensor stride span overflows uint64_t");
                return CURUST_STATUS_INVALID_ARGUMENT;
            }
            if (desc->strides[d] < 0) {
                if (!checked_add_u64(neg_span, span, &neg_span)) {
                    set_context_error(ctx, "Tensor negative stride span overflows uint64_t");
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
            } else {
                if (!checked_add_u64(pos_span, span, &pos_span)) {
                    set_context_error(ctx, "Tensor positive stride span overflows uint64_t");
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
            }
        }
        if (neg_span > desc->offset) {
            set_context_error(ctx, "Tensor view addresses negative element index");
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        min_idx = desc->offset - neg_span;
        if (!checked_add_u64(desc->offset, pos_span, &max_idx) || max_idx >= buf_len) {
            set_context_error(ctx, "Tensor view exceeds device buffer bounds");
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        if (require_non_overlapping && desc_has_internal_overlap(*desc, numel)) {
            set_context_error(ctx, "Mutable tensor view cannot have overlapping strides");
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
    }

    if (out_numel) *out_numel = numel;
    if (out_min_idx) *out_min_idx = min_idx;
    if (out_max_idx) *out_max_idx = max_idx;
    return CURUST_STATUS_OK;
}

bool ranges_overlap(uint64_t min_a, uint64_t max_a, uint64_t min_b, uint64_t max_b) noexcept {
    return !(max_a < min_b || max_b < min_a);
}

template <typename T>
T decode_scalar(uint64_t bits) noexcept {
    T val{};
    std::memcpy(&val, &bits, sizeof(T));
    return val;
}

#if CURUST_HAS_CUDA
CurustCudaStridedMeta to_cuda_meta(const CurustStridedTensorDesc& desc) noexcept {
    CurustCudaStridedMeta meta{};
    meta.rank = desc.rank;
    meta.offset = desc.offset;
    for (uint32_t d = 0u; d < CURUST_CUDA_MAX_TENSOR_RANK; ++d) {
        meta.shape[d] = (d < desc.rank) ? desc.shape[d] : 0u;
        meta.strides[d] = (d < desc.rank) ? desc.strides[d] : 0;
    }
    return meta;
}
#endif

#if CURUST_HAS_CUDA
CurustStatus map_cuda_error(CurustContext* ctx, cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return CURUST_STATUS_OK;
    }
    set_context_error(ctx, cudaGetErrorString(err));
    if (err == cudaErrorMemoryAllocation) {
        return CURUST_STATUS_OUT_OF_MEMORY;
    }
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return CURUST_STATUS_NO_CUDA_DEVICE;
    }
    if (err == cudaErrorInvalidValue || err == cudaErrorInvalidDevice) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    return CURUST_STATUS_CUDA_RUNTIME_ERROR;
}

CurustStatus map_cuda_stream_error(CurustStream* stream, cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return CURUST_STATUS_OK;
    }
    set_stream_error(stream, cudaGetErrorString(err));
    if (err == cudaErrorMemoryAllocation) {
        return CURUST_STATUS_OUT_OF_MEMORY;
    }
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return CURUST_STATUS_NO_CUDA_DEVICE;
    }
    if (err == cudaErrorInvalidValue || err == cudaErrorInvalidDevice) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    return CURUST_STATUS_CUDA_RUNTIME_ERROR;
}

CurustStatus validate_cuda_device(int32_t device_id) noexcept {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        return CURUST_STATUS_NO_CUDA_DEVICE;
    }
    if (device_id < 0 || device_id >= count) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    return CURUST_STATUS_OK;
}
#endif

} // namespace

extern "C" {

uint32_t curust_abi_version(void) {
    return CURUST_ABI_VERSION;
}

size_t curust_dtype_size(uint32_t dtype) {
    switch (dtype) {
        case CURUST_DTYPE_F32:
        case CURUST_DTYPE_I32:
            return 4u;
        case CURUST_DTYPE_F64:
        case CURUST_DTYPE_I64:
            return 8u;
        default:
            return 0u;
    }
}

size_t curust_dtype_align(uint32_t dtype) {
    switch (dtype) {
        case CURUST_DTYPE_F32:
        case CURUST_DTYPE_I32:
            return 4u;
        case CURUST_DTYPE_F64:
        case CURUST_DTYPE_I64:
            return 8u;
        default:
            return 0u;
    }
}

CurustStatus curust_validate_kernel_dtype(uint32_t dtype) {
    if (is_numeric_dtype(dtype)) {
        return CURUST_STATUS_OK;
    }
    if (dtype == CURUST_DTYPE_CUSTOM) {
        return CURUST_STATUS_UNSUPPORTED;
    }
    return CURUST_STATUS_INVALID_ARGUMENT;
}

CurustStatus curust_validate_type_layout(const CurustTypeLayout* layout) {
    if (!layout) {
        return CURUST_STATUS_NULL_POINTER;
    }
    try {
        if (!is_known_dtype(layout->dtype)) {
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        if (layout->size == 0u) {
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        if (!is_power_of_two_u32(layout->align) || layout->align > CURUST_MAX_SUPPORTED_ALIGN) {
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        if (layout->size % layout->align != 0u) {
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        if (layout->field_count > 0u && layout->fields == nullptr) {
            return CURUST_STATUS_NULL_POINTER;
        }

        if (is_numeric_dtype(layout->dtype)) {
            if (layout->size != curust_dtype_size(layout->dtype) ||
                layout->align != curust_dtype_align(layout->dtype) ||
                layout->field_count != 0u) {
                return CURUST_STATUS_INVALID_ARGUMENT;
            }
            return CURUST_STATUS_OK;
        }

        if (layout->field_count > 0u) {
            uint64_t cursor = 0u;
            for (uint32_t i = 0u; i < layout->field_count; ++i) {
                const CurustFieldLayout& field = layout->fields[i];
                if (!is_known_dtype(field.dtype)) {
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
                if (field.size == 0u) {
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
                if (!is_power_of_two_u32(field.align) || field.align > layout->align) {
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
                if (field.offset % field.align != 0u) {
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
                if (is_numeric_dtype(field.dtype)) {
                    if (field.size != curust_dtype_size(field.dtype) ||
                        field.align != curust_dtype_align(field.dtype)) {
                        return CURUST_STATUS_INVALID_ARGUMENT;
                    }
                }
                if (static_cast<uint64_t>(field.offset) != cursor) {
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
                const uint64_t end = static_cast<uint64_t>(field.offset) +
                                     static_cast<uint64_t>(field.size);
                if (end > static_cast<uint64_t>(layout->size)) {
                    return CURUST_STATUS_INVALID_ARGUMENT;
                }
                cursor = end;
            }
            if (cursor != static_cast<uint64_t>(layout->size)) {
                return CURUST_STATUS_INVALID_ARGUMENT;
            }
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
}

CurustStatus curust_compare_type_layouts(
    const CurustTypeLayout* expected,
    const CurustTypeLayout* actual
) {
    if (!expected || !actual) {
        return CURUST_STATUS_NULL_POINTER;
    }
    try {
        CurustStatus st = curust_validate_type_layout(expected);
        if (st != CURUST_STATUS_OK) {
            return st;
        }
        st = curust_validate_type_layout(actual);
        if (st != CURUST_STATUS_OK) {
            return st;
        }
        if (expected->dtype != actual->dtype ||
            expected->size != actual->size ||
            expected->align != actual->align ||
            expected->field_count != actual->field_count) {
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        for (uint32_t i = 0u; i < expected->field_count; ++i) {
            const CurustFieldLayout& a = expected->fields[i];
            const CurustFieldLayout& b = actual->fields[i];
            if (a.dtype != b.dtype || a.offset != b.offset || a.size != b.size || a.align != b.align) {
                return CURUST_STATUS_INVALID_ARGUMENT;
            }
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
}

const char* curust_status_message(CurustStatus status) {
    switch (status) {
        case CURUST_STATUS_OK:
            return "Success";
        case CURUST_STATUS_INVALID_ARGUMENT:
            return "Invalid argument";
        case CURUST_STATUS_NULL_POINTER:
            return "Unexpected null pointer";
        case CURUST_STATUS_OUT_OF_MEMORY:
            return "Out of device or host memory";
        case CURUST_STATUS_NO_CUDA_DEVICE:
            return "No compatible CUDA device available";
        case CURUST_STATUS_CUDA_RUNTIME_ERROR:
            return "CUDA runtime error";
        case CURUST_STATUS_KERNEL_LAUNCH_ERROR:
            return "CUDA kernel launch error";
        case CURUST_STATUS_NOT_INITIALIZED:
            return "Context not initialized";
        case CURUST_STATUS_INTERNAL_EXCEPTION:
            return "Internal C++ exception contained at FFI boundary";
        case CURUST_STATUS_UNSUPPORTED:
            return "Operation unsupported in current build configuration";
        default:
            return "Unknown status code";
    }
}

CurustStatus curust_get_device_count(int32_t* out_count) {
    if (!out_count) {
        return CURUST_STATUS_NULL_POINTER;
    }
#if CURUST_HAS_CUDA
    try {
        int count = 0;
        const cudaError_t err = cudaGetDeviceCount(&count);
        if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
            *out_count = 0;
            return CURUST_STATUS_OK;
        }
        if (err != cudaSuccess) {
            *out_count = 0;
            return map_cuda_error(nullptr, err);
        }
        *out_count = static_cast<int32_t>(count);
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    *out_count = 0;
    return CURUST_STATUS_OK;
#endif
}

CurustStatus curust_get_device_info(int32_t device_id, CurustDeviceInfo* out_info) {
    if (!out_info) {
        return CURUST_STATUS_NULL_POINTER;
    }
    std::memset(out_info, 0, sizeof(CurustDeviceInfo));

#if CURUST_HAS_CUDA
    try {
        const CurustStatus dev_status = validate_cuda_device(device_id);
        if (dev_status != CURUST_STATUS_OK) {
            return dev_status;
        }
        cudaDeviceProp prop{};
        const cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        out_info->device_id = device_id;
        out_info->compute_major = prop.major;
        out_info->compute_minor = prop.minor;
        out_info->multi_processor_count = prop.multiProcessorCount;
        out_info->max_threads_per_block = prop.maxThreadsPerBlock;
        out_info->max_grid_dim_x = prop.maxGridSize[0];
        out_info->total_global_mem_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        std::strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
        out_info->name[sizeof(out_info->name) - 1] = '\0';
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)device_id;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_context_create(int32_t device_id, CurustContext** out_ctx) {
    if (!out_ctx) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_ctx = nullptr;

#if CURUST_HAS_CUDA
    try {
        const CurustStatus dev_status = validate_cuda_device(device_id);
        if (dev_status != CURUST_STATUS_OK) {
            return dev_status;
        }
        cudaError_t err = cudaSetDevice(device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }

        cudaDeviceProp prop{};
        err = cudaGetDeviceProperties(&prop, device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }

        std::unique_ptr<CurustContext, decltype(&curust_context_destroy)> ctx(
            new (std::nothrow) CurustContext(),
            &curust_context_destroy
        );
        if (!ctx) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        ctx->device_id = device_id;
        ctx->max_threads_per_block = prop.maxThreadsPerBlock;
        ctx->max_grid_dim_x = prop.maxGridSize[0];
        err = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            ctx->stream = nullptr;
            return map_cuda_error(nullptr, err);
        }
        *out_ctx = ctx.release();
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)device_id;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

void curust_context_destroy(CurustContext* ctx) {
    if (!ctx) {
        return;
    }
#if CURUST_HAS_CUDA
    try {
        if (ctx->stream != nullptr) {
            cudaSetDevice(ctx->device_id);
            cudaStreamSynchronize(ctx->stream);
            cudaStreamDestroy(ctx->stream);
            ctx->stream = nullptr;
        }
    } catch (...) {
        // Suppress all exceptions during teardown.
    }
#endif
    delete ctx;
}

CurustStatus curust_context_synchronize(CurustContext* ctx) {
    if (!ctx) {
        return CURUST_STATUS_NULL_POINTER;
    }
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        err = cudaStreamSynchronize(ctx->stream);
        return map_cuda_error(ctx, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

const char* curust_context_last_error(const CurustContext* ctx) {
    if (!ctx || ctx->last_error.empty()) {
        return "";
    }
    return ctx->last_error.c_str();
}

CurustStatus curust_buffer_alloc_typed(
    CurustContext* ctx,
    size_t len_elements,
    const CurustTypeLayout* layout,
    CurustDeviceBuffer** out_buf
) {
    if (!ctx || !layout || !out_buf) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_buf = nullptr;

    const CurustStatus layout_status = curust_validate_type_layout(layout);
    if (layout_status != CURUST_STATUS_OK) {
        set_context_error(ctx, "Invalid type layout for device buffer allocation");
        return layout_status;
    }

    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, layout->size, &bytes)) {
        set_context_error(ctx, "Device buffer byte size overflow");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }

#if CURUST_HAS_CUDA
    try {
        std::unique_ptr<CurustDeviceBuffer, decltype(&curust_buffer_free)> buf(
            new (std::nothrow) CurustDeviceBuffer(),
            &curust_buffer_free
        );
        if (!buf) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        buf->len = len_elements;
        buf->elem_size = layout->size;
        buf->dtype = layout->dtype;
        buf->device_id = ctx->device_id;

        if (bytes > 0) {
            cudaError_t err = cudaSetDevice(ctx->device_id);
            if (err != cudaSuccess) {
                return map_cuda_error(ctx, err);
            }
            err = cudaMalloc(&buf->ptr, bytes);
            if (err != cudaSuccess) {
                buf->ptr = nullptr;
                return map_cuda_error(ctx, err);
            }
        }
        *out_buf = buf.release();
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_buffer_alloc(
    CurustContext* ctx,
    size_t len_elements,
    CurustDeviceBuffer** out_buf
) {
    const CurustTypeLayout f32_layout{
        CURUST_DTYPE_F32,
        static_cast<uint32_t>(sizeof(float)),
        static_cast<uint32_t>(alignof(float)),
        0u,
        nullptr
    };
    return curust_buffer_alloc_typed(ctx, len_elements, &f32_layout, out_buf);
}

CurustStatus curust_device_buffer_alloc(
    int32_t device_id,
    size_t len_elements,
    const CurustTypeLayout* layout,
    CurustDeviceBuffer** out_buf
) {
    if (!layout || !out_buf) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_buf = nullptr;

    const CurustStatus layout_status = curust_validate_type_layout(layout);
    if (layout_status != CURUST_STATUS_OK) {
        return layout_status;
    }

    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, layout->size, &bytes)) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }

#if CURUST_HAS_CUDA
    try {
        const CurustStatus dev_status = validate_cuda_device(device_id);
        if (dev_status != CURUST_STATUS_OK) {
            return dev_status;
        }
        std::unique_ptr<CurustDeviceBuffer, decltype(&curust_buffer_free)> buf(
            new (std::nothrow) CurustDeviceBuffer(),
            &curust_buffer_free
        );
        if (!buf) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        buf->len = len_elements;
        buf->elem_size = layout->size;
        buf->dtype = layout->dtype;
        buf->device_id = device_id;

        if (bytes > 0) {
            cudaError_t err = cudaSetDevice(device_id);
            if (err != cudaSuccess) {
                return map_cuda_error(nullptr, err);
            }
            err = cudaMalloc(&buf->ptr, bytes);
            if (err != cudaSuccess) {
                buf->ptr = nullptr;
                return map_cuda_error(nullptr, err);
            }
        }
        *out_buf = buf.release();
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)device_id;
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

void curust_buffer_free(CurustDeviceBuffer* buf) {
    if (!buf) {
        return;
    }
#if CURUST_HAS_CUDA
    try {
        if (buf->ptr != nullptr) {
            cudaSetDevice(buf->device_id);
            cudaFree(buf->ptr);
            buf->ptr = nullptr;
        }
    } catch (...) {
        // Suppress all exceptions during teardown.
    }
#endif
    delete buf;
}

size_t curust_buffer_len(const CurustDeviceBuffer* buf) {
    if (!buf) {
        return 0;
    }
    return buf->len;
}

size_t curust_buffer_elem_size(const CurustDeviceBuffer* buf) {
    if (!buf) {
        return 0;
    }
    return buf->elem_size;
}

uint32_t curust_buffer_dtype(const CurustDeviceBuffer* buf) {
    if (!buf) {
        return 0u;
    }
    return buf->dtype;
}

int32_t curust_buffer_device_id(const CurustDeviceBuffer* buf) {
    if (!buf) {
        return -1;
    }
    return buf->device_id;
}

CurustStatus curust_buffer_copy_from_host_bytes(
    CurustContext* ctx,
    CurustDeviceBuffer* dst,
    const void* src_host,
    size_t len_elements,
    const CurustTypeLayout* layout
) {
    if (!ctx || !dst || !layout) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, dst, "Destination buffer belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus layout_status = curust_validate_type_layout(layout);
    if (layout_status != CURUST_STATUS_OK) {
        set_context_error(ctx, "Invalid type layout for host-to-device copy");
        return layout_status;
    }
    if (dst->dtype != layout->dtype || dst->elem_size != layout->size) {
        set_context_error(ctx, "Device buffer dtype/size mismatch on host-to-device copy");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, layout->size, &bytes)) {
        set_context_error(ctx, "Host-to-device copy byte size overflow");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements > dst->len) {
        set_context_error(ctx, "Host copy length exceeds device buffer capacity");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements == 0) {
        return CURUST_STATUS_OK;
    }
    if (!src_host) {
        return CURUST_STATUS_NULL_POINTER;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        err = cudaMemcpyAsync(dst->ptr, src_host, bytes, cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        // Complete before returning so borrowed host memory cannot be freed or mutated in flight.
        err = cudaStreamSynchronize(ctx->stream);
        return map_cuda_error(ctx, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_buffer_copy_to_host_bytes(
    CurustContext* ctx,
    const CurustDeviceBuffer* src,
    void* dst_host,
    size_t len_elements,
    const CurustTypeLayout* layout
) {
    if (!ctx || !src || !layout) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, src, "Source buffer belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus layout_status = curust_validate_type_layout(layout);
    if (layout_status != CURUST_STATUS_OK) {
        set_context_error(ctx, "Invalid type layout for device-to-host copy");
        return layout_status;
    }
    if (src->dtype != layout->dtype || src->elem_size != layout->size) {
        set_context_error(ctx, "Device buffer dtype/size mismatch on device-to-host copy");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, layout->size, &bytes)) {
        set_context_error(ctx, "Device-to-host copy byte size overflow");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements > src->len) {
        set_context_error(ctx, "Device copy length exceeds host buffer capacity");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements == 0) {
        return CURUST_STATUS_OK;
    }
    if (!dst_host) {
        return CURUST_STATUS_NULL_POINTER;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        err = cudaMemcpyAsync(dst_host, src->ptr, bytes, cudaMemcpyDeviceToHost, ctx->stream);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        err = cudaStreamSynchronize(ctx->stream);
        return map_cuda_error(ctx, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_buffer_copy_from_host(
    CurustContext* ctx,
    CurustDeviceBuffer* dst,
    const float* src_host,
    size_t len_elements
) {
    const CurustTypeLayout f32_layout{
        CURUST_DTYPE_F32,
        static_cast<uint32_t>(sizeof(float)),
        static_cast<uint32_t>(alignof(float)),
        0u,
        nullptr
    };
    return curust_buffer_copy_from_host_bytes(ctx, dst, src_host, len_elements, &f32_layout);
}

CurustStatus curust_buffer_copy_to_host(
    CurustContext* ctx,
    const CurustDeviceBuffer* src,
    float* dst_host,
    size_t len_elements
) {
    const CurustTypeLayout f32_layout{
        CURUST_DTYPE_F32,
        static_cast<uint32_t>(sizeof(float)),
        static_cast<uint32_t>(alignof(float)),
        0u,
        nullptr
    };
    return curust_buffer_copy_to_host_bytes(ctx, src, dst_host, len_elements, &f32_layout);
}

static CurustStatus validate_async_pinned_transfer(
    int32_t exec_device_id,
    const CurustPinnedBuffer* pinned,
    const CurustDeviceBuffer* device,
    size_t len_elements,
    const CurustEvent* done_event,
    size_t* out_bytes,
    const char** out_err
) noexcept {
    if (pinned->device_id != exec_device_id || device->device_id != exec_device_id ||
        done_event->device_id != exec_device_id) {
        if (out_err) *out_err = "Device mismatch across stream/context, pinned buffer, device buffer, or event";
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (pinned->dtype != device->dtype || pinned->elem_size != device->elem_size ||
        pinned->elem_size == 0u) {
        if (out_err) *out_err = "Dtype or element size mismatch between pinned and device buffers";
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (!curust_internal_checked_mul_size(len_elements, pinned->elem_size, out_bytes)) {
        if (out_err) *out_err = "Async pinned transfer byte size overflow";
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements > pinned->len || len_elements > device->len) {
        if (out_err) *out_err = "Async pinned transfer length exceeds buffer capacity";
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    return CURUST_STATUS_OK;
}

CurustStatus curust_stream_copy_h2d_async(
    CurustStream* stream,
    const CurustPinnedBuffer* src,
    CurustDeviceBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
) {
    if (!stream || !src || !dst || !done_event) {
        return CURUST_STATUS_NULL_POINTER;
    }
    size_t bytes = 0u;
    const char* err_msg = nullptr;
    const CurustStatus v_status = validate_async_pinned_transfer(
        stream->device_id, src, dst, len_elements, done_event, &bytes, &err_msg
    );
    if (v_status != CURUST_STATUS_OK) {
        set_stream_error(stream, err_msg);
        return v_status;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        if (bytes > 0u) {
            err = cudaMemcpyAsync(dst->ptr, src->ptr, bytes, cudaMemcpyHostToDevice, stream->stream);
            if (err != cudaSuccess) {
                return map_cuda_stream_error(stream, err);
            }
        }
        err = cudaEventRecord(done_event->event, stream->stream);
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_stream_copy_d2h_async(
    CurustStream* stream,
    const CurustDeviceBuffer* src,
    CurustPinnedBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
) {
    if (!stream || !src || !dst || !done_event) {
        return CURUST_STATUS_NULL_POINTER;
    }
    size_t bytes = 0u;
    const char* err_msg = nullptr;
    const CurustStatus v_status = validate_async_pinned_transfer(
        stream->device_id, dst, src, len_elements, done_event, &bytes, &err_msg
    );
    if (v_status != CURUST_STATUS_OK) {
        set_stream_error(stream, err_msg);
        return v_status;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        if (bytes > 0u) {
            err = cudaMemcpyAsync(dst->ptr, src->ptr, bytes, cudaMemcpyDeviceToHost, stream->stream);
            if (err != cudaSuccess) {
                return map_cuda_stream_error(stream, err);
            }
        }
        err = cudaEventRecord(done_event->event, stream->stream);
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_context_copy_h2d_async(
    CurustContext* ctx,
    const CurustPinnedBuffer* src,
    CurustDeviceBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
) {
    if (!ctx || !src || !dst || !done_event) {
        return CURUST_STATUS_NULL_POINTER;
    }
    size_t bytes = 0u;
    const char* err_msg = nullptr;
    const CurustStatus v_status = validate_async_pinned_transfer(
        ctx->device_id, src, dst, len_elements, done_event, &bytes, &err_msg
    );
    if (v_status != CURUST_STATUS_OK) {
        set_context_error(ctx, err_msg);
        return v_status;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        if (bytes > 0u) {
            err = cudaMemcpyAsync(dst->ptr, src->ptr, bytes, cudaMemcpyHostToDevice, ctx->stream);
            if (err != cudaSuccess) {
                return map_cuda_error(ctx, err);
            }
        }
        err = cudaEventRecord(done_event->event, ctx->stream);
        return map_cuda_error(ctx, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_context_copy_d2h_async(
    CurustContext* ctx,
    const CurustDeviceBuffer* src,
    CurustPinnedBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
) {
    if (!ctx || !src || !dst || !done_event) {
        return CURUST_STATUS_NULL_POINTER;
    }
    size_t bytes = 0u;
    const char* err_msg = nullptr;
    const CurustStatus v_status = validate_async_pinned_transfer(
        ctx->device_id, dst, src, len_elements, done_event, &bytes, &err_msg
    );
    if (v_status != CURUST_STATUS_OK) {
        set_context_error(ctx, err_msg);
        return v_status;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        if (bytes > 0u) {
            err = cudaMemcpyAsync(dst->ptr, src->ptr, bytes, cudaMemcpyDeviceToHost, ctx->stream);
            if (err != cudaSuccess) {
                return map_cuda_error(ctx, err);
            }
        }
        err = cudaEventRecord(done_event->event, ctx->stream);
        return map_cuda_error(ctx, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_pinned_alloc(
    int32_t device_id,
    size_t len_elements,
    const CurustTypeLayout* layout,
    CurustPinnedBuffer** out_buf
) {
    if (!layout || !out_buf) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_buf = nullptr;

    const CurustStatus layout_status = curust_validate_type_layout(layout);
    if (layout_status != CURUST_STATUS_OK) {
        return layout_status;
    }
    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, layout->size, &bytes)) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }

#if CURUST_HAS_CUDA
    try {
        const CurustStatus dev_status = validate_cuda_device(device_id);
        if (dev_status != CURUST_STATUS_OK) {
            return dev_status;
        }
        std::unique_ptr<CurustPinnedBuffer, decltype(&curust_pinned_free)> buf(
            new (std::nothrow) CurustPinnedBuffer(),
            &curust_pinned_free
        );
        if (!buf) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        buf->len = len_elements;
        buf->elem_size = layout->size;
        buf->dtype = layout->dtype;
        buf->device_id = device_id;

        if (bytes > 0) {
            cudaError_t err = cudaSetDevice(device_id);
            if (err != cudaSuccess) {
                return map_cuda_error(nullptr, err);
            }
            err = cudaHostAlloc(&buf->ptr, bytes, cudaHostAllocDefault);
            if (err != cudaSuccess) {
                buf->ptr = nullptr;
                return map_cuda_error(nullptr, err);
            }
            // Zero-initialize so Rust safe slices never observe uninitialized memory.
            std::memset(buf->ptr, 0, bytes);
        }
        *out_buf = buf.release();
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)device_id;
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

void curust_pinned_free(CurustPinnedBuffer* buf) {
    if (!buf) {
        return;
    }
#if CURUST_HAS_CUDA
    try {
        if (buf->ptr != nullptr) {
            cudaSetDevice(buf->device_id);
            cudaFreeHost(buf->ptr);
            buf->ptr = nullptr;
        }
    } catch (...) {
        // Suppress all exceptions during teardown.
    }
#endif
    delete buf;
}

size_t curust_pinned_len(const CurustPinnedBuffer* buf) {
    return buf ? buf->len : 0u;
}

size_t curust_pinned_elem_size(const CurustPinnedBuffer* buf) {
    return buf ? buf->elem_size : 0u;
}

uint32_t curust_pinned_dtype(const CurustPinnedBuffer* buf) {
    return buf ? buf->dtype : 0u;
}

int32_t curust_pinned_device_id(const CurustPinnedBuffer* buf) {
    return buf ? buf->device_id : -1;
}

void* curust_pinned_data(CurustPinnedBuffer* buf) {
    return buf ? buf->ptr : nullptr;
}

const void* curust_pinned_data_const(const CurustPinnedBuffer* buf) {
    return buf ? buf->ptr : nullptr;
}

CurustStatus curust_stream_create(int32_t device_id, CurustStream** out_stream) {
    if (!out_stream) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_stream = nullptr;

#if CURUST_HAS_CUDA
    try {
        const CurustStatus dev_status = validate_cuda_device(device_id);
        if (dev_status != CURUST_STATUS_OK) {
            return dev_status;
        }
        cudaError_t err = cudaSetDevice(device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        cudaDeviceProp prop{};
        err = cudaGetDeviceProperties(&prop, device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        std::unique_ptr<CurustStream, decltype(&curust_stream_destroy)> stream(
            new (std::nothrow) CurustStream(),
            &curust_stream_destroy
        );
        if (!stream) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        stream->device_id = device_id;
        stream->max_threads_per_block = prop.maxThreadsPerBlock;
        stream->max_grid_dim_x = prop.maxGridSize[0];
        err = cudaStreamCreateWithFlags(&stream->stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            stream->stream = nullptr;
            return map_cuda_error(nullptr, err);
        }
        *out_stream = stream.release();
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)device_id;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

void curust_stream_destroy(CurustStream* stream) {
    if (!stream) {
        return;
    }
#if CURUST_HAS_CUDA
    try {
        if (stream->stream != nullptr) {
            cudaSetDevice(stream->device_id);
            cudaStreamSynchronize(stream->stream);
            cudaStreamDestroy(stream->stream);
            stream->stream = nullptr;
        }
    } catch (...) {
        // Suppress all exceptions during teardown.
    }
#endif
    delete stream;
}

int32_t curust_stream_device_id(const CurustStream* stream) {
    return stream ? stream->device_id : -1;
}

CurustStatus curust_stream_synchronize(CurustStream* stream) {
    if (!stream) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        err = cudaStreamSynchronize(stream->stream);
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_stream_query(CurustStream* stream, int32_t* out_ready) {
    if (!stream || !out_ready) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    *out_ready = 0;
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        err = cudaStreamQuery(stream->stream);
        if (err == cudaSuccess) {
            *out_ready = 1;
            return CURUST_STATUS_OK;
        }
        if (err == cudaErrorNotReady) {
            *out_ready = 0;
            return CURUST_STATUS_OK;
        }
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_stream_wait_event(CurustStream* stream, const CurustEvent* event) {
    if (!stream || !event) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    if (stream->device_id != event->device_id) {
        set_stream_error(stream, "Event belongs to a different CUDA device than stream");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        err = cudaStreamWaitEvent(stream->stream, event->event, 0u);
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

const char* curust_stream_last_error(const CurustStream* stream) {
    if (!stream || stream->last_error.empty()) {
        return "";
    }
    return stream->last_error.c_str();
}

void curust_stream_clear_error(CurustStream* stream) {
    set_stream_error(stream, "");
}

CurustStatus curust_stream_copy_from_host_bytes(
    CurustStream* stream,
    CurustDeviceBuffer* dst,
    const void* src_host,
    size_t len_elements,
    const CurustTypeLayout* layout
) {
    if (!stream || !dst || !layout) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    if (dst->device_id != stream->device_id) {
        set_stream_error(stream, "Destination buffer belongs to a different CUDA device than stream");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus layout_status = curust_validate_type_layout(layout);
    if (layout_status != CURUST_STATUS_OK) {
        set_stream_error(stream, "Invalid type layout for stream host-to-device copy");
        return layout_status;
    }
    if (dst->dtype != layout->dtype || dst->elem_size != layout->size) {
        set_stream_error(stream, "Device buffer dtype/size mismatch on stream host-to-device copy");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, layout->size, &bytes)) {
        set_stream_error(stream, "Stream host-to-device copy byte size overflow");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements > dst->len) {
        set_stream_error(stream, "Stream host copy length exceeds device buffer capacity");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements == 0) {
        return CURUST_STATUS_OK;
    }
    if (!src_host) {
        return CURUST_STATUS_NULL_POINTER;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        err = cudaMemcpyAsync(dst->ptr, src_host, bytes, cudaMemcpyHostToDevice, stream->stream);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        // Synchronize only this stream so borrowed host memory is safe on return.
        err = cudaStreamSynchronize(stream->stream);
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_stream_copy_to_host_bytes(
    CurustStream* stream,
    const CurustDeviceBuffer* src,
    void* dst_host,
    size_t len_elements,
    const CurustTypeLayout* layout
) {
    if (!stream || !src || !layout) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    if (src->device_id != stream->device_id) {
        set_stream_error(stream, "Source buffer belongs to a different CUDA device than stream");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus layout_status = curust_validate_type_layout(layout);
    if (layout_status != CURUST_STATUS_OK) {
        set_stream_error(stream, "Invalid type layout for stream device-to-host copy");
        return layout_status;
    }
    if (src->dtype != layout->dtype || src->elem_size != layout->size) {
        set_stream_error(stream, "Device buffer dtype/size mismatch on stream device-to-host copy");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, layout->size, &bytes)) {
        set_stream_error(stream, "Stream device-to-host copy byte size overflow");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements > src->len) {
        set_stream_error(stream, "Stream device copy length exceeds buffer capacity");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements == 0) {
        return CURUST_STATUS_OK;
    }
    if (!dst_host) {
        return CURUST_STATUS_NULL_POINTER;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        err = cudaMemcpyAsync(dst_host, src->ptr, bytes, cudaMemcpyDeviceToHost, stream->stream);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        err = cudaStreamSynchronize(stream->stream);
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)bytes;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_stream_launch_axpy_typed(
    CurustStream* stream,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    CurustDeviceBuffer* y,
    size_t len_elements,
    CurustLaunchConfig config
) {
    if (!stream || !x || !y) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    if (x->device_id != stream->device_id || y->device_id != stream->device_id) {
        set_stream_error(stream, "Stream AXPY buffer belongs to a different CUDA device");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus dt_status = curust_validate_kernel_dtype(alpha.dtype);
    if (dt_status != CURUST_STATUS_OK) {
        set_stream_error(stream, "Unsupported or invalid scalar dtype for stream AXPY");
        return dt_status;
    }
    if (x->dtype != alpha.dtype || y->dtype != alpha.dtype ||
        x->elem_size != curust_dtype_size(alpha.dtype) ||
        y->elem_size != curust_dtype_size(alpha.dtype)) {
        set_stream_error(stream, "Stream AXPY dtype mismatch across scalar and buffers");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements > x->len || len_elements > y->len) {
        set_stream_error(stream, "Stream AXPY element count exceeds buffer capacity");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            stream->max_threads_per_block,
            stream->max_grid_dim_x,
            &geom_err
        )) {
        set_stream_error(stream, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements == 0) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        switch (alpha.dtype) {
            case CURUST_DTYPE_F32:
                err = curust_cuda_launch_axpy_t<float>(
                    decode_scalar<float>(alpha.bits),
                    static_cast<const float*>(x->ptr),
                    static_cast<float*>(y->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            case CURUST_DTYPE_F64:
                err = curust_cuda_launch_axpy_t<double>(
                    decode_scalar<double>(alpha.bits),
                    static_cast<const double*>(x->ptr),
                    static_cast<double*>(y->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            case CURUST_DTYPE_I32:
                err = curust_cuda_launch_axpy_t<int32_t>(
                    decode_scalar<int32_t>(alpha.bits),
                    static_cast<const int32_t*>(x->ptr),
                    static_cast<int32_t*>(y->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            case CURUST_DTYPE_I64:
                err = curust_cuda_launch_axpy_t<int64_t>(
                    decode_scalar<int64_t>(alpha.bits),
                    static_cast<const int64_t*>(x->ptr),
                    static_cast<int64_t*>(y->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            default:
                return CURUST_STATUS_UNSUPPORTED;
        }
        if (err != cudaSuccess) {
            set_stream_error(stream, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_stream_launch_vector_add_typed(
    CurustStream* stream,
    const CurustDeviceBuffer* a,
    const CurustDeviceBuffer* b,
    CurustDeviceBuffer* out,
    size_t len_elements,
    CurustLaunchConfig config
) {
    if (!stream || !a || !b || !out) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    if (a->device_id != stream->device_id || b->device_id != stream->device_id ||
        out->device_id != stream->device_id) {
        set_stream_error(stream, "Stream vector_add buffer belongs to a different CUDA device");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus dt_status = curust_validate_kernel_dtype(a->dtype);
    if (dt_status != CURUST_STATUS_OK) {
        set_stream_error(stream, "Unsupported or invalid dtype for stream vector_add");
        return dt_status;
    }
    if (b->dtype != a->dtype || out->dtype != a->dtype ||
        a->elem_size != curust_dtype_size(a->dtype) ||
        b->elem_size != curust_dtype_size(a->dtype) ||
        out->elem_size != curust_dtype_size(a->dtype)) {
        set_stream_error(stream, "Stream vector_add dtype mismatch across buffers");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements > a->len || len_elements > b->len || len_elements > out->len) {
        set_stream_error(stream, "Stream vector_add element count exceeds buffer capacity");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            stream->max_threads_per_block,
            stream->max_grid_dim_x,
            &geom_err
        )) {
        set_stream_error(stream, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (len_elements == 0) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        switch (a->dtype) {
            case CURUST_DTYPE_F32:
                err = curust_cuda_launch_vector_add_t<float>(
                    static_cast<const float*>(a->ptr),
                    static_cast<const float*>(b->ptr),
                    static_cast<float*>(out->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            case CURUST_DTYPE_F64:
                err = curust_cuda_launch_vector_add_t<double>(
                    static_cast<const double*>(a->ptr),
                    static_cast<const double*>(b->ptr),
                    static_cast<double*>(out->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            case CURUST_DTYPE_I32:
                err = curust_cuda_launch_vector_add_t<int32_t>(
                    static_cast<const int32_t*>(a->ptr),
                    static_cast<const int32_t*>(b->ptr),
                    static_cast<int32_t*>(out->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            case CURUST_DTYPE_I64:
                err = curust_cuda_launch_vector_add_t<int64_t>(
                    static_cast<const int64_t*>(a->ptr),
                    static_cast<const int64_t*>(b->ptr),
                    static_cast<int64_t*>(out->ptr),
                    len_elements, config.block_size, config.grid_size, stream->stream);
                break;
            default:
                return CURUST_STATUS_UNSUPPORTED;
        }
        if (err != cudaSuccess) {
            set_stream_error(stream, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_stream_launch_tensor_axpy(
    CurustStream* stream,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    const CurustStridedTensorDesc* x_desc,
    CurustDeviceBuffer* y,
    const CurustStridedTensorDesc* y_desc,
    CurustLaunchConfig config
) {
    if (!stream || !x || !x_desc || !y || !y_desc) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    if (x->device_id != stream->device_id || y->device_id != stream->device_id) {
        set_stream_error(stream, "Stream tensor AXPY buffer belongs to a different CUDA device");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    CurustContext tmp_ctx{};
    tmp_ctx.device_id = stream->device_id;
    tmp_ctx.max_threads_per_block = stream->max_threads_per_block;
    tmp_ctx.max_grid_dim_x = stream->max_grid_dim_x;
#if CURUST_HAS_CUDA
    tmp_ctx.stream = stream->stream;
#endif
    const CurustStatus st = curust_launch_tensor_axpy(&tmp_ctx, alpha, x, x_desc, y, y_desc, config);
    if (st != CURUST_STATUS_OK && !tmp_ctx.last_error.empty()) {
        set_stream_error(stream, tmp_ctx.last_error.c_str());
    }
    // Clear tmp_ctx.stream so destructor never touches caller-owned stream.
#if CURUST_HAS_CUDA
    tmp_ctx.stream = nullptr;
#endif
    return st;
}

CurustStatus curust_stream_launch_tensor_add(
    CurustStream* stream,
    const CurustDeviceBuffer* a,
    const CurustStridedTensorDesc* a_desc,
    const CurustDeviceBuffer* b,
    const CurustStridedTensorDesc* b_desc,
    CurustDeviceBuffer* out,
    const CurustStridedTensorDesc* out_desc,
    CurustLaunchConfig config
) {
    if (!stream || !a || !a_desc || !b || !b_desc || !out || !out_desc) {
        return CURUST_STATUS_NULL_POINTER;
    }
    set_stream_error(stream, "");
    if (a->device_id != stream->device_id || b->device_id != stream->device_id ||
        out->device_id != stream->device_id) {
        set_stream_error(stream, "Stream tensor add buffer belongs to a different CUDA device");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    CurustContext tmp_ctx{};
    tmp_ctx.device_id = stream->device_id;
    tmp_ctx.max_threads_per_block = stream->max_threads_per_block;
    tmp_ctx.max_grid_dim_x = stream->max_grid_dim_x;
#if CURUST_HAS_CUDA
    tmp_ctx.stream = stream->stream;
#endif
    const CurustStatus st =
        curust_launch_tensor_add(&tmp_ctx, a, a_desc, b, b_desc, out, out_desc, config);
    if (st != CURUST_STATUS_OK && !tmp_ctx.last_error.empty()) {
        set_stream_error(stream, tmp_ctx.last_error.c_str());
    }
#if CURUST_HAS_CUDA
    tmp_ctx.stream = nullptr;
#endif
    return st;
}

CurustStatus curust_event_create(
    int32_t device_id,
    int32_t enable_timing,
    CurustEvent** out_event
) {
    if (!out_event) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_event = nullptr;

#if CURUST_HAS_CUDA
    try {
        const CurustStatus dev_status = validate_cuda_device(device_id);
        if (dev_status != CURUST_STATUS_OK) {
            return dev_status;
        }
        cudaError_t err = cudaSetDevice(device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        std::unique_ptr<CurustEvent, decltype(&curust_event_destroy)> ev(
            new (std::nothrow) CurustEvent(),
            &curust_event_destroy
        );
        if (!ev) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        ev->device_id = device_id;
        ev->timing_enabled = (enable_timing != 0);
        const unsigned int flags = ev->timing_enabled ? cudaEventDefault : cudaEventDisableTiming;
        err = cudaEventCreateWithFlags(&ev->event, flags);
        if (err != cudaSuccess) {
            ev->event = nullptr;
            return map_cuda_error(nullptr, err);
        }
        *out_event = ev.release();
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)device_id;
    (void)enable_timing;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

void curust_event_destroy(CurustEvent* event) {
    if (!event) {
        return;
    }
#if CURUST_HAS_CUDA
    try {
        if (event->event != nullptr) {
            cudaSetDevice(event->device_id);
            cudaEventDestroy(event->event);
            event->event = nullptr;
        }
    } catch (...) {
        // Suppress all exceptions during teardown.
    }
#endif
    delete event;
}

int32_t curust_event_device_id(const CurustEvent* event) {
    return event ? event->device_id : -1;
}

int32_t curust_event_timing_enabled(const CurustEvent* event) {
    return (event && event->timing_enabled) ? 1 : 0;
}

CurustStatus curust_event_record(CurustEvent* event, CurustStream* stream) {
    if (!event || !stream) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (event->device_id != stream->device_id) {
        set_stream_error(stream, "Event belongs to a different CUDA device than stream");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(stream->device_id);
        if (err != cudaSuccess) {
            return map_cuda_stream_error(stream, err);
        }
        err = cudaEventRecord(event->event, stream->stream);
        return map_cuda_stream_error(stream, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_event_synchronize(CurustEvent* event) {
    if (!event) {
        return CURUST_STATUS_NULL_POINTER;
    }
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(event->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        err = cudaEventSynchronize(event->event);
        return map_cuda_error(nullptr, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_event_query(CurustEvent* event, int32_t* out_ready) {
    if (!event || !out_ready) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_ready = 0;
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(event->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        err = cudaEventQuery(event->event);
        if (err == cudaSuccess) {
            *out_ready = 1;
            return CURUST_STATUS_OK;
        }
        if (err == cudaErrorNotReady) {
            *out_ready = 0;
            return CURUST_STATUS_OK;
        }
        return map_cuda_error(nullptr, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_event_elapsed_ms(
    const CurustEvent* start,
    const CurustEvent* end,
    float* out_ms
) {
    if (!start || !end || !out_ms) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_ms = 0.0f;
    if (start->device_id != end->device_id) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (!start->timing_enabled || !end->timing_enabled) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(start->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        err = cudaEventElapsedTime(out_ms, start->event, end->event);
        return map_cuda_error(nullptr, err);
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_launch_axpy(
    CurustContext* ctx,
    float alpha,
    const CurustDeviceBuffer* x,
    CurustDeviceBuffer* y,
    CurustLaunchConfig config
) {
    if (!ctx || !x || !y) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, x, "AXPY input buffer x belongs to a different CUDA device") ||
        !check_buffer_device(ctx, y, "AXPY buffer y belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (!check_buffer_f32(ctx, x, "Legacy AXPY requires f32 buffer x") ||
        !check_buffer_f32(ctx, y, "Legacy AXPY requires f32 buffer y")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (x->len != y->len) {
        set_context_error(ctx, "AXPY buffer length mismatch");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            ctx->max_threads_per_block,
            ctx->max_grid_dim_x,
            &geom_err
        )) {
        set_context_error(ctx, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (x->len == 0) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        err = curust_cuda_launch_axpy(
            alpha,
            static_cast<const float*>(x->ptr),
            static_cast<float*>(y->ptr),
            x->len,
            config.block_size,
            config.grid_size,
            ctx->stream
        );
        if (err != cudaSuccess) {
            set_context_error(ctx, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    (void)alpha;
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_launch_vector_add(
    CurustContext* ctx,
    const CurustDeviceBuffer* a,
    const CurustDeviceBuffer* b,
    CurustDeviceBuffer* out,
    CurustLaunchConfig config
) {
    if (!ctx || !a || !b || !out) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, a, "Vector add buffer a belongs to a different CUDA device") ||
        !check_buffer_device(ctx, b, "Vector add buffer b belongs to a different CUDA device") ||
        !check_buffer_device(ctx, out, "Vector add buffer out belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (!check_buffer_f32(ctx, a, "Legacy vector_add requires f32 buffer a") ||
        !check_buffer_f32(ctx, b, "Legacy vector_add requires f32 buffer b") ||
        !check_buffer_f32(ctx, out, "Legacy vector_add requires f32 buffer out")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (a->len != b->len || a->len != out->len) {
        set_context_error(ctx, "Vector add buffer length mismatch");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            ctx->max_threads_per_block,
            ctx->max_grid_dim_x,
            &geom_err
        )) {
        set_context_error(ctx, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (a->len == 0) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        err = curust_cuda_launch_vector_add(
            static_cast<const float*>(a->ptr),
            static_cast<const float*>(b->ptr),
            static_cast<float*>(out->ptr),
            a->len,
            config.block_size,
            config.grid_size,
            ctx->stream
        );
        if (err != cudaSuccess) {
            set_context_error(ctx, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_launch_axpy_typed(
    CurustContext* ctx,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    CurustDeviceBuffer* y,
    CurustLaunchConfig config
) {
    if (!ctx || !x || !y) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, x, "AXPY input buffer x belongs to a different CUDA device") ||
        !check_buffer_device(ctx, y, "AXPY buffer y belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus dt_status = curust_validate_kernel_dtype(alpha.dtype);
    if (dt_status != CURUST_STATUS_OK) {
        set_context_error(ctx, "Unsupported or invalid scalar dtype for AXPY");
        return dt_status;
    }
    if (x->dtype != alpha.dtype || y->dtype != alpha.dtype ||
        x->elem_size != curust_dtype_size(alpha.dtype) ||
        y->elem_size != curust_dtype_size(alpha.dtype)) {
        set_context_error(ctx, "AXPY dtype mismatch across scalar and buffers");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (x->len != y->len) {
        set_context_error(ctx, "AXPY buffer length mismatch");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            ctx->max_threads_per_block,
            ctx->max_grid_dim_x,
            &geom_err
        )) {
        set_context_error(ctx, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (x->len == 0) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        switch (alpha.dtype) {
            case CURUST_DTYPE_F32:
                err = curust_cuda_launch_axpy_t<float>(
                    decode_scalar<float>(alpha.bits),
                    static_cast<const float*>(x->ptr),
                    static_cast<float*>(y->ptr),
                    x->len, config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_F64:
                err = curust_cuda_launch_axpy_t<double>(
                    decode_scalar<double>(alpha.bits),
                    static_cast<const double*>(x->ptr),
                    static_cast<double*>(y->ptr),
                    x->len, config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I32:
                err = curust_cuda_launch_axpy_t<int32_t>(
                    decode_scalar<int32_t>(alpha.bits),
                    static_cast<const int32_t*>(x->ptr),
                    static_cast<int32_t*>(y->ptr),
                    x->len, config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I64:
                err = curust_cuda_launch_axpy_t<int64_t>(
                    decode_scalar<int64_t>(alpha.bits),
                    static_cast<const int64_t*>(x->ptr),
                    static_cast<int64_t*>(y->ptr),
                    x->len, config.block_size, config.grid_size, ctx->stream);
                break;
            default:
                return CURUST_STATUS_UNSUPPORTED;
        }
        if (err != cudaSuccess) {
            set_context_error(ctx, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_launch_vector_add_typed(
    CurustContext* ctx,
    const CurustDeviceBuffer* a,
    const CurustDeviceBuffer* b,
    CurustDeviceBuffer* out,
    CurustLaunchConfig config
) {
    if (!ctx || !a || !b || !out) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, a, "Vector add buffer a belongs to a different CUDA device") ||
        !check_buffer_device(ctx, b, "Vector add buffer b belongs to a different CUDA device") ||
        !check_buffer_device(ctx, out, "Vector add buffer out belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus dt_status = curust_validate_kernel_dtype(a->dtype);
    if (dt_status != CURUST_STATUS_OK) {
        set_context_error(ctx, "Unsupported or invalid dtype for vector_add");
        return dt_status;
    }
    if (b->dtype != a->dtype || out->dtype != a->dtype ||
        a->elem_size != curust_dtype_size(a->dtype) ||
        b->elem_size != curust_dtype_size(a->dtype) ||
        out->elem_size != curust_dtype_size(a->dtype)) {
        set_context_error(ctx, "Vector add dtype mismatch across buffers");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (a->len != b->len || a->len != out->len) {
        set_context_error(ctx, "Vector add buffer length mismatch");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            ctx->max_threads_per_block,
            ctx->max_grid_dim_x,
            &geom_err
        )) {
        set_context_error(ctx, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (a->len == 0) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        switch (a->dtype) {
            case CURUST_DTYPE_F32:
                err = curust_cuda_launch_vector_add_t<float>(
                    static_cast<const float*>(a->ptr),
                    static_cast<const float*>(b->ptr),
                    static_cast<float*>(out->ptr),
                    a->len, config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_F64:
                err = curust_cuda_launch_vector_add_t<double>(
                    static_cast<const double*>(a->ptr),
                    static_cast<const double*>(b->ptr),
                    static_cast<double*>(out->ptr),
                    a->len, config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I32:
                err = curust_cuda_launch_vector_add_t<int32_t>(
                    static_cast<const int32_t*>(a->ptr),
                    static_cast<const int32_t*>(b->ptr),
                    static_cast<int32_t*>(out->ptr),
                    a->len, config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I64:
                err = curust_cuda_launch_vector_add_t<int64_t>(
                    static_cast<const int64_t*>(a->ptr),
                    static_cast<const int64_t*>(b->ptr),
                    static_cast<int64_t*>(out->ptr),
                    a->len, config.block_size, config.grid_size, ctx->stream);
                break;
            default:
                return CURUST_STATUS_UNSUPPORTED;
        }
        if (err != cudaSuccess) {
            set_context_error(ctx, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_launch_tensor_axpy(
    CurustContext* ctx,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    const CurustStridedTensorDesc* x_desc,
    CurustDeviceBuffer* y,
    const CurustStridedTensorDesc* y_desc,
    CurustLaunchConfig config
) {
    if (!ctx || !x || !x_desc || !y || !y_desc) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, x, "Tensor AXPY buffer x belongs to a different CUDA device") ||
        !check_buffer_device(ctx, y, "Tensor AXPY buffer y belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const CurustStatus dt_status = curust_validate_kernel_dtype(alpha.dtype);
    if (dt_status != CURUST_STATUS_OK) {
        set_context_error(ctx, "Unsupported or invalid scalar dtype for tensor AXPY");
        return dt_status;
    }
    uint64_t x_numel = 0u, x_min = 0u, x_max = 0u;
    uint64_t y_numel = 0u, y_min = 0u, y_max = 0u;
    CurustStatus st = validate_strided_desc(ctx, x, x_desc, false, &x_numel, &x_min, &x_max);
    if (st != CURUST_STATUS_OK) {
        return st;
    }
    st = validate_strided_desc(ctx, y, y_desc, true, &y_numel, &y_min, &y_max);
    if (st != CURUST_STATUS_OK) {
        return st;
    }
    if (x_desc->dtype != alpha.dtype || y_desc->dtype != alpha.dtype) {
        set_context_error(ctx, "Tensor AXPY dtype mismatch across scalar and tensors");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (!tensor_descs_same_shape(*x_desc, *y_desc)) {
        set_context_error(ctx, "Tensor AXPY shape mismatch (broadcasting not supported)");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (x == y && x_numel > 0u && ranges_overlap(x_min, x_max, y_min, y_max) &&
        !tensor_descs_identical_layout(*x_desc, *y_desc)) {
        set_context_error(ctx, "Tensor AXPY input and output alias with different layouts");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            ctx->max_threads_per_block,
            ctx->max_grid_dim_x,
            &geom_err
        )) {
        set_context_error(ctx, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (x_numel == 0u) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        const CurustCudaStridedMeta x_meta = to_cuda_meta(*x_desc);
        const CurustCudaStridedMeta y_meta = to_cuda_meta(*y_desc);
        switch (alpha.dtype) {
            case CURUST_DTYPE_F32:
                err = curust_cuda_launch_strided_axpy_t<float>(
                    decode_scalar<float>(alpha.bits),
                    static_cast<const float*>(x->ptr), x_meta,
                    static_cast<float*>(y->ptr), y_meta,
                    static_cast<size_t>(x_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_F64:
                err = curust_cuda_launch_strided_axpy_t<double>(
                    decode_scalar<double>(alpha.bits),
                    static_cast<const double*>(x->ptr), x_meta,
                    static_cast<double*>(y->ptr), y_meta,
                    static_cast<size_t>(x_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I32:
                err = curust_cuda_launch_strided_axpy_t<int32_t>(
                    decode_scalar<int32_t>(alpha.bits),
                    static_cast<const int32_t*>(x->ptr), x_meta,
                    static_cast<int32_t*>(y->ptr), y_meta,
                    static_cast<size_t>(x_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I64:
                err = curust_cuda_launch_strided_axpy_t<int64_t>(
                    decode_scalar<int64_t>(alpha.bits),
                    static_cast<const int64_t*>(x->ptr), x_meta,
                    static_cast<int64_t*>(y->ptr), y_meta,
                    static_cast<size_t>(x_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            default:
                return CURUST_STATUS_UNSUPPORTED;
        }
        if (err != cudaSuccess) {
            set_context_error(ctx, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

CurustStatus curust_launch_tensor_add(
    CurustContext* ctx,
    const CurustDeviceBuffer* a,
    const CurustStridedTensorDesc* a_desc,
    const CurustDeviceBuffer* b,
    const CurustStridedTensorDesc* b_desc,
    CurustDeviceBuffer* out,
    const CurustStridedTensorDesc* out_desc,
    CurustLaunchConfig config
) {
    if (!ctx || !a || !a_desc || !b || !b_desc || !out || !out_desc) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, a, "Tensor add buffer a belongs to a different CUDA device") ||
        !check_buffer_device(ctx, b, "Tensor add buffer b belongs to a different CUDA device") ||
        !check_buffer_device(ctx, out, "Tensor add buffer out belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    uint64_t a_numel = 0u, a_min = 0u, a_max = 0u;
    uint64_t b_numel = 0u, b_min = 0u, b_max = 0u;
    uint64_t o_numel = 0u, o_min = 0u, o_max = 0u;
    CurustStatus st = validate_strided_desc(ctx, a, a_desc, false, &a_numel, &a_min, &a_max);
    if (st != CURUST_STATUS_OK) {
        return st;
    }
    st = validate_strided_desc(ctx, b, b_desc, false, &b_numel, &b_min, &b_max);
    if (st != CURUST_STATUS_OK) {
        return st;
    }
    st = validate_strided_desc(ctx, out, out_desc, true, &o_numel, &o_min, &o_max);
    if (st != CURUST_STATUS_OK) {
        return st;
    }
    if (a_desc->dtype != b_desc->dtype || a_desc->dtype != out_desc->dtype) {
        set_context_error(ctx, "Tensor add dtype mismatch across operands");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (!tensor_descs_same_shape(*a_desc, *b_desc) ||
        !tensor_descs_same_shape(*a_desc, *out_desc)) {
        set_context_error(ctx, "Tensor add shape mismatch (broadcasting not supported)");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (a_numel > 0u) {
        if ((a == out && ranges_overlap(a_min, a_max, o_min, o_max)) ||
            (b == out && ranges_overlap(b_min, b_max, o_min, o_max))) {
            set_context_error(ctx, "Tensor add output overlaps input buffer");
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
    }
    const char* geom_err = nullptr;
    if (!curust_internal_validate_launch_geometry(
            config,
            ctx->max_threads_per_block,
            ctx->max_grid_dim_x,
            &geom_err
        )) {
        set_context_error(ctx, geom_err);
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    if (a_numel == 0u) {
        return CURUST_STATUS_OK;
    }

#if CURUST_HAS_CUDA
    try {
        cudaError_t err = cudaSetDevice(ctx->device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(ctx, err);
        }
        const CurustCudaStridedMeta a_meta = to_cuda_meta(*a_desc);
        const CurustCudaStridedMeta b_meta = to_cuda_meta(*b_desc);
        const CurustCudaStridedMeta o_meta = to_cuda_meta(*out_desc);
        switch (a_desc->dtype) {
            case CURUST_DTYPE_F32:
                err = curust_cuda_launch_strided_vector_add_t<float>(
                    static_cast<const float*>(a->ptr), a_meta,
                    static_cast<const float*>(b->ptr), b_meta,
                    static_cast<float*>(out->ptr), o_meta,
                    static_cast<size_t>(a_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_F64:
                err = curust_cuda_launch_strided_vector_add_t<double>(
                    static_cast<const double*>(a->ptr), a_meta,
                    static_cast<const double*>(b->ptr), b_meta,
                    static_cast<double*>(out->ptr), o_meta,
                    static_cast<size_t>(a_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I32:
                err = curust_cuda_launch_strided_vector_add_t<int32_t>(
                    static_cast<const int32_t*>(a->ptr), a_meta,
                    static_cast<const int32_t*>(b->ptr), b_meta,
                    static_cast<int32_t*>(out->ptr), o_meta,
                    static_cast<size_t>(a_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            case CURUST_DTYPE_I64:
                err = curust_cuda_launch_strided_vector_add_t<int64_t>(
                    static_cast<const int64_t*>(a->ptr), a_meta,
                    static_cast<const int64_t*>(b->ptr), b_meta,
                    static_cast<int64_t*>(out->ptr), o_meta,
                    static_cast<size_t>(a_numel), config.block_size, config.grid_size, ctx->stream);
                break;
            default:
                return CURUST_STATUS_UNSUPPORTED;
        }
        if (err != cudaSuccess) {
            set_context_error(ctx, cudaGetErrorString(err));
            return CURUST_STATUS_KERNEL_LAUNCH_ERROR;
        }
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
    return CURUST_STATUS_NO_CUDA_DEVICE;
#endif
}

} // extern "C"
