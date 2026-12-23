#ifndef CURUST_FFI_H
#define CURUST_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Stable C ABI version for CuRust native bridge.
 */
#define CURUST_ABI_VERSION 1u

/**
 * Status codes returned across the C ABI boundary.
 * No C++ exceptions or Rust panics may cross this boundary.
 */
typedef enum CurustStatus {
    CURUST_STATUS_OK = 0,
    CURUST_STATUS_INVALID_ARGUMENT = 1,
    CURUST_STATUS_NULL_POINTER = 2,
    CURUST_STATUS_OUT_OF_MEMORY = 3,
    CURUST_STATUS_NO_CUDA_DEVICE = 4,
    CURUST_STATUS_CUDA_RUNTIME_ERROR = 5,
    CURUST_STATUS_KERNEL_LAUNCH_ERROR = 6,
    CURUST_STATUS_NOT_INITIALIZED = 7,
    CURUST_STATUS_INTERNAL_EXCEPTION = 8,
    CURUST_STATUS_UNSUPPORTED = 9
} CurustStatus;

/**
 * Fixed-layout device capability descriptor.
 */
typedef struct CurustDeviceInfo {
    int32_t device_id;
    int32_t compute_major;
    int32_t compute_minor;
    int32_t multi_processor_count;
    int32_t max_threads_per_block;
    uint64_t total_global_mem_bytes;
    char name[256];
} CurustDeviceInfo;

/**
 * Kernel launch geometry configuration.
 * A grid_size of 0 instructs the bridge to derive the grid dimension
 * from the element count and block_size.
 */
typedef struct CurustLaunchConfig {
    uint32_t block_size;
    uint32_t grid_size;
} CurustLaunchConfig;

/**
 * Opaque handles owned by the C++ bridge.
 */
typedef struct CurustContext CurustContext;
typedef struct CurustDeviceBuffer CurustDeviceBuffer;

/* Diagnostics and device discovery */
uint32_t curust_abi_version(void);
CurustStatus curust_get_device_count(int32_t* out_count);
CurustStatus curust_get_device_info(int32_t device_id, CurustDeviceInfo* out_info);
const char* curust_status_message(CurustStatus status);

/* Context lifecycle */
CurustStatus curust_context_create(int32_t device_id, CurustContext** out_ctx);
void curust_context_destroy(CurustContext* ctx);
CurustStatus curust_context_synchronize(CurustContext* ctx);
const char* curust_context_last_error(const CurustContext* ctx);

/* Device buffer lifecycle and explicit host/device transfers */
CurustStatus curust_buffer_alloc(
    CurustContext* ctx,
    size_t len_elements,
    CurustDeviceBuffer** out_buf
);
void curust_buffer_free(CurustDeviceBuffer* buf);
size_t curust_buffer_len(const CurustDeviceBuffer* buf);
int32_t curust_buffer_device_id(const CurustDeviceBuffer* buf);

/**
 * Copies len_elements from host memory into dst.
 * Synchronizes the context stream before returning so borrowed host memory
 * is safe to mutate or free immediately upon return.
 */
CurustStatus curust_buffer_copy_from_host(
    CurustContext* ctx,
    CurustDeviceBuffer* dst,
    const float* src_host,
    size_t len_elements
);

CurustStatus curust_buffer_copy_to_host(
    CurustContext* ctx,
    const CurustDeviceBuffer* src,
    float* dst_host,
    size_t len_elements
);

/* Representative configurable computational kernels */
CurustStatus curust_launch_axpy(
    CurustContext* ctx,
    float alpha,
    const CurustDeviceBuffer* x,
    CurustDeviceBuffer* y,
    CurustLaunchConfig config
);

CurustStatus curust_launch_vector_add(
    CurustContext* ctx,
    const CurustDeviceBuffer* a,
    const CurustDeviceBuffer* b,
    CurustDeviceBuffer* out,
    CurustLaunchConfig config
);

#ifdef __cplusplus
}
#endif

#endif /* CURUST_FFI_H */
