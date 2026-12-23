#include "curust_ffi.h"
#include "curust_bridge_internal.h"

#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>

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
        std::unique_ptr<CurustStream, decltype(&curust_stream_destroy)> stream(
            new (std::nothrow) CurustStream(),
            &curust_stream_destroy
        );
        if (!stream) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        stream->device_id = device_id;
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

} // extern "C"
