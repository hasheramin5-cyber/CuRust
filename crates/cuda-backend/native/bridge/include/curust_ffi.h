#ifndef CURUST_FFI_H
#define CURUST_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Stable C ABI version for CuRust native bridge.
 * Bumped to 2 for typed device buffers, pinned host buffers, streams, events,
 * and max_grid_dim_x in CurustDeviceInfo.
 */
#define CURUST_ABI_VERSION 2u

/**
 * Maximum alignment guaranteed by CUDA device allocations (cudaMalloc).
 */
#define CURUST_MAX_SUPPORTED_ALIGN 256u

/**
 * Maximum supported tensor rank across Rust, C++, and CUDA.
 */
#define CURUST_MAX_TENSOR_RANK 8u

/**
 * Tagged scalar payload (16 bytes, align 8, zero padding).
 * Float/double/int32/int64 bit patterns are stored in `bits` (low 32 bits for 32-bit types).
 */
typedef struct CurustScalar {
    uint32_t dtype;
    uint32_t reserved;
    uint64_t bits;
} CurustScalar;

/**
 * Strided N-D tensor view descriptor (144 bytes, align 8, zero padding).
 * Strides are measured in elements.
 */
typedef struct CurustStridedTensorDesc {
    uint32_t dtype;
    uint32_t rank;
    uint64_t offset;
    uint64_t shape[CURUST_MAX_TENSOR_RANK];
    int64_t strides[CURUST_MAX_TENSOR_RANK];
} CurustStridedTensorDesc;

/**
 * Stable element data type tags shared across Rust, C++, and CUDA.
 * Value 0 is reserved as invalid.
 */
typedef enum CurustDType {
    CURUST_DTYPE_F32 = 1,
    CURUST_DTYPE_F64 = 2,
    CURUST_DTYPE_I32 = 3,
    CURUST_DTYPE_I64 = 4,
    CURUST_DTYPE_CUSTOM = 100
} CurustDType;

/**
 * ABI-aligned layout descriptor for a single field in a custom struct.
 */
typedef struct CurustFieldLayout {
    uint32_t dtype;
    uint32_t offset;
    uint32_t size;
    uint32_t align;
} CurustFieldLayout;

/**
 * Runtime layout descriptor for a numeric scalar or custom Pod struct.
 */
typedef struct CurustTypeLayout {
    uint32_t dtype;
    uint32_t size;
    uint32_t align;
    uint32_t field_count;
    const CurustFieldLayout* fields;
} CurustTypeLayout;

/**
 * Reference cross-language layout verification struct (24 bytes, align 8, zero padding).
 */
typedef struct CurustSampleParticle {
    float x;
    float y;
    double mass;
    int64_t id;
} CurustSampleParticle;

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
 * Fixed-layout device capability descriptor (288 bytes, align 8, zero padding).
 */
typedef struct CurustDeviceInfo {
    int32_t device_id;
    int32_t compute_major;
    int32_t compute_minor;
    int32_t multi_processor_count;
    int32_t max_threads_per_block;
    int32_t max_grid_dim_x;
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
typedef struct CurustPinnedBuffer CurustPinnedBuffer;
typedef struct CurustStream CurustStream;
typedef struct CurustEvent CurustEvent;

/* Diagnostics and device discovery */
uint32_t curust_abi_version(void);
CurustStatus curust_get_device_count(int32_t* out_count);
CurustStatus curust_get_device_info(int32_t device_id, CurustDeviceInfo* out_info);
const char* curust_status_message(CurustStatus status);

/* Data type and layout validation */
size_t curust_dtype_size(uint32_t dtype);
size_t curust_dtype_align(uint32_t dtype);
CurustStatus curust_validate_kernel_dtype(uint32_t dtype);
CurustStatus curust_validate_type_layout(const CurustTypeLayout* layout);
CurustStatus curust_compare_type_layouts(
    const CurustTypeLayout* expected,
    const CurustTypeLayout* actual
);

/* Context lifecycle */
CurustStatus curust_context_create(int32_t device_id, CurustContext** out_ctx);
void curust_context_destroy(CurustContext* ctx);
CurustStatus curust_context_synchronize(CurustContext* ctx);
const char* curust_context_last_error(const CurustContext* ctx);

/* Device buffer lifecycle (f32 legacy + generic typed ABI v2) */
CurustStatus curust_buffer_alloc(
    CurustContext* ctx,
    size_t len_elements,
    CurustDeviceBuffer** out_buf
);
CurustStatus curust_buffer_alloc_typed(
    CurustContext* ctx,
    size_t len_elements,
    const CurustTypeLayout* layout,
    CurustDeviceBuffer** out_buf
);
CurustStatus curust_device_buffer_alloc(
    int32_t device_id,
    size_t len_elements,
    const CurustTypeLayout* layout,
    CurustDeviceBuffer** out_buf
);
void curust_buffer_free(CurustDeviceBuffer* buf);
size_t curust_buffer_len(const CurustDeviceBuffer* buf);
size_t curust_buffer_elem_size(const CurustDeviceBuffer* buf);
uint32_t curust_buffer_dtype(const CurustDeviceBuffer* buf);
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

CurustStatus curust_buffer_copy_from_host_bytes(
    CurustContext* ctx,
    CurustDeviceBuffer* dst,
    const void* src_host,
    size_t len_elements,
    const CurustTypeLayout* layout
);

CurustStatus curust_buffer_copy_to_host_bytes(
    CurustContext* ctx,
    const CurustDeviceBuffer* src,
    void* dst_host,
    size_t len_elements,
    const CurustTypeLayout* layout
);

/* Async pinned transfers (do NOT synchronize host; record completion on done_event) */
CurustStatus curust_stream_copy_h2d_async(
    CurustStream* stream,
    const CurustPinnedBuffer* src,
    CurustDeviceBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
);

CurustStatus curust_stream_copy_d2h_async(
    CurustStream* stream,
    const CurustDeviceBuffer* src,
    CurustPinnedBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
);

CurustStatus curust_context_copy_h2d_async(
    CurustContext* ctx,
    const CurustPinnedBuffer* src,
    CurustDeviceBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
);

CurustStatus curust_context_copy_d2h_async(
    CurustContext* ctx,
    const CurustDeviceBuffer* src,
    CurustPinnedBuffer* dst,
    size_t len_elements,
    CurustEvent* done_event
);

/* Pinned host buffer lifecycle (zero-initialized on allocation) */
CurustStatus curust_pinned_alloc(
    int32_t device_id,
    size_t len_elements,
    const CurustTypeLayout* layout,
    CurustPinnedBuffer** out_buf
);
void curust_pinned_free(CurustPinnedBuffer* buf);
size_t curust_pinned_len(const CurustPinnedBuffer* buf);
size_t curust_pinned_elem_size(const CurustPinnedBuffer* buf);
uint32_t curust_pinned_dtype(const CurustPinnedBuffer* buf);
int32_t curust_pinned_device_id(const CurustPinnedBuffer* buf);
void* curust_pinned_data(CurustPinnedBuffer* buf);
const void* curust_pinned_data_const(const CurustPinnedBuffer* buf);

/* Non-blocking CUDA stream lifecycle */
CurustStatus curust_stream_create(int32_t device_id, CurustStream** out_stream);
void curust_stream_destroy(CurustStream* stream);
int32_t curust_stream_device_id(const CurustStream* stream);
CurustStatus curust_stream_synchronize(CurustStream* stream);
CurustStatus curust_stream_query(CurustStream* stream, int32_t* out_ready);
CurustStatus curust_stream_wait_event(CurustStream* stream, const CurustEvent* event);
const char* curust_stream_last_error(const CurustStream* stream);
void curust_stream_clear_error(CurustStream* stream);

/* Stream-scoped copies and kernel launches (per-stream error reporting, no device-wide sync) */
CurustStatus curust_stream_copy_from_host_bytes(
    CurustStream* stream,
    CurustDeviceBuffer* dst,
    const void* src_host,
    size_t len_elements,
    const CurustTypeLayout* layout
);

CurustStatus curust_stream_copy_to_host_bytes(
    CurustStream* stream,
    const CurustDeviceBuffer* src,
    void* dst_host,
    size_t len_elements,
    const CurustTypeLayout* layout
);

CurustStatus curust_stream_launch_axpy_typed(
    CurustStream* stream,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    CurustDeviceBuffer* y,
    size_t len_elements,
    CurustLaunchConfig config
);

CurustStatus curust_stream_launch_vector_add_typed(
    CurustStream* stream,
    const CurustDeviceBuffer* a,
    const CurustDeviceBuffer* b,
    CurustDeviceBuffer* out,
    size_t len_elements,
    CurustLaunchConfig config
);

CurustStatus curust_stream_launch_tensor_axpy(
    CurustStream* stream,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    const CurustStridedTensorDesc* x_desc,
    CurustDeviceBuffer* y,
    const CurustStridedTensorDesc* y_desc,
    CurustLaunchConfig config
);

CurustStatus curust_stream_launch_tensor_add(
    CurustStream* stream,
    const CurustDeviceBuffer* a,
    const CurustStridedTensorDesc* a_desc,
    const CurustDeviceBuffer* b,
    const CurustStridedTensorDesc* b_desc,
    CurustDeviceBuffer* out,
    const CurustStridedTensorDesc* out_desc,
    CurustLaunchConfig config
);

/* CUDA event lifecycle */
CurustStatus curust_event_create(
    int32_t device_id,
    int32_t enable_timing,
    CurustEvent** out_event
);
void curust_event_destroy(CurustEvent* event);
int32_t curust_event_device_id(const CurustEvent* event);
int32_t curust_event_timing_enabled(const CurustEvent* event);
CurustStatus curust_event_record(CurustEvent* event, CurustStream* stream);
CurustStatus curust_event_synchronize(CurustEvent* event);
CurustStatus curust_event_query(CurustEvent* event, int32_t* out_ready);
CurustStatus curust_event_elapsed_ms(
    const CurustEvent* start,
    const CurustEvent* end,
    float* out_ms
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

/* Multi-dtype and strided tensor kernels */
CurustStatus curust_launch_axpy_typed(
    CurustContext* ctx,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    CurustDeviceBuffer* y,
    CurustLaunchConfig config
);

CurustStatus curust_launch_vector_add_typed(
    CurustContext* ctx,
    const CurustDeviceBuffer* a,
    const CurustDeviceBuffer* b,
    CurustDeviceBuffer* out,
    CurustLaunchConfig config
);

CurustStatus curust_launch_tensor_axpy(
    CurustContext* ctx,
    CurustScalar alpha,
    const CurustDeviceBuffer* x,
    const CurustStridedTensorDesc* x_desc,
    CurustDeviceBuffer* y,
    const CurustStridedTensorDesc* y_desc,
    CurustLaunchConfig config
);

CurustStatus curust_launch_tensor_add(
    CurustContext* ctx,
    const CurustDeviceBuffer* a,
    const CurustStridedTensorDesc* a_desc,
    const CurustDeviceBuffer* b,
    const CurustStridedTensorDesc* b_desc,
    CurustDeviceBuffer* out,
    const CurustStridedTensorDesc* out_desc,
    CurustLaunchConfig config
);

#ifdef __cplusplus
}
#endif

#endif /* CURUST_FFI_H */
