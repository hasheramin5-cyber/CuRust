#include "curust_ffi.h"
#include "curust_bridge_internal.h"

#include <cstring>
#include <exception>
#include <limits>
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

namespace {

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
#endif

} // namespace

extern "C" {

uint32_t curust_abi_version(void) {
    return CURUST_ABI_VERSION;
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
        int count = 0;
        cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess || count <= 0) {
            return CURUST_STATUS_NO_CUDA_DEVICE;
        }
        if (device_id < 0 || device_id >= count) {
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        cudaDeviceProp prop{};
        err = cudaGetDeviceProperties(&prop, device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }
        out_info->device_id = device_id;
        out_info->compute_major = prop.major;
        out_info->compute_minor = prop.minor;
        out_info->multi_processor_count = prop.multiProcessorCount;
        out_info->max_threads_per_block = prop.maxThreadsPerBlock;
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
        int count = 0;
        cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess || count <= 0) {
            return CURUST_STATUS_NO_CUDA_DEVICE;
        }
        if (device_id < 0 || device_id >= count) {
            return CURUST_STATUS_INVALID_ARGUMENT;
        }
        err = cudaSetDevice(device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }

        cudaDeviceProp prop{};
        err = cudaGetDeviceProperties(&prop, device_id);
        if (err != cudaSuccess) {
            return map_cuda_error(nullptr, err);
        }

        CurustContext* ctx = new (std::nothrow) CurustContext();
        if (!ctx) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        ctx->device_id = device_id;
        ctx->max_threads_per_block = prop.maxThreadsPerBlock;
        ctx->max_grid_dim_x = prop.maxGridSize[0];
        err = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            delete ctx;
            return map_cuda_error(nullptr, err);
        }
        *out_ctx = ctx;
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

CurustStatus curust_buffer_alloc(
    CurustContext* ctx,
    size_t len_elements,
    CurustDeviceBuffer** out_buf
) {
    if (!ctx || !out_buf) {
        return CURUST_STATUS_NULL_POINTER;
    }
    *out_buf = nullptr;

    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, sizeof(float), &bytes)) {
        set_context_error(ctx, "Device buffer byte size overflow");
        return CURUST_STATUS_INVALID_ARGUMENT;
    }

#if CURUST_HAS_CUDA
    try {
        CurustDeviceBuffer* buf = new (std::nothrow) CurustDeviceBuffer();
        if (!buf) {
            return CURUST_STATUS_OUT_OF_MEMORY;
        }
        buf->len = len_elements;
        buf->device_id = ctx->device_id;

        if (len_elements > 0) {
            cudaError_t err = cudaSetDevice(ctx->device_id);
            if (err != cudaSuccess) {
                delete buf;
                return map_cuda_error(ctx, err);
            }
            err = cudaMalloc(reinterpret_cast<void**>(&buf->ptr), bytes);
            if (err != cudaSuccess) {
                delete buf;
                return map_cuda_error(ctx, err);
            }
        }
        *out_buf = buf;
        return CURUST_STATUS_OK;
    } catch (...) {
        return CURUST_STATUS_INTERNAL_EXCEPTION;
    }
#else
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

int32_t curust_buffer_device_id(const CurustDeviceBuffer* buf) {
    if (!buf) {
        return -1;
    }
    return buf->device_id;
}

CurustStatus curust_buffer_copy_from_host(
    CurustContext* ctx,
    CurustDeviceBuffer* dst,
    const float* src_host,
    size_t len_elements
) {
    if (!ctx || !dst) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, dst, "Destination buffer belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, sizeof(float), &bytes)) {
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

CurustStatus curust_buffer_copy_to_host(
    CurustContext* ctx,
    const CurustDeviceBuffer* src,
    float* dst_host,
    size_t len_elements
) {
    if (!ctx || !src) {
        return CURUST_STATUS_NULL_POINTER;
    }
    if (!check_buffer_device(ctx, src, "Source buffer belongs to a different CUDA device")) {
        return CURUST_STATUS_INVALID_ARGUMENT;
    }
    size_t bytes = 0;
    if (!curust_internal_checked_mul_size(len_elements, sizeof(float), &bytes)) {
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
            x->ptr,
            y->ptr,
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
            a->ptr,
            b->ptr,
            out->ptr,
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
