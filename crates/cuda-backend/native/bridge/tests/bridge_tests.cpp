#include "curust_ffi.h"
#include "curust_bridge_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_true((expr), #expr, __LINE__)

void test_checked_byte_size_overflow() {
    CurustContext ctx{};
    ctx.device_id = 0;

    CurustDeviceBuffer* out_buf = nullptr;
    const size_t overflow_len = (std::numeric_limits<size_t>::max() / sizeof(float)) + 1;
    const size_t max_len = std::numeric_limits<size_t>::max();

    CHECK(curust_buffer_alloc(&ctx, overflow_len, &out_buf) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(out_buf == nullptr);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    CHECK(curust_buffer_alloc(&ctx, max_len, &out_buf) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(out_buf == nullptr);

    CurustDeviceBuffer dst{};
    dst.device_id = 0;
    dst.len = max_len;
    float dummy = 0.0f;

    CHECK(curust_buffer_copy_from_host(&ctx, &dst, &dummy, overflow_len) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_to_host(&ctx, &dst, &dummy, overflow_len) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_from_host(&ctx, &dst, &dummy, max_len) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_to_host(&ctx, &dst, &dummy, max_len) ==
          CURUST_STATUS_INVALID_ARGUMENT);
}

void test_device_mismatch_rejected() {
    CurustContext ctx{};
    ctx.device_id = 0;

    CurustDeviceBuffer same_dev{};
    same_dev.device_id = 0;
    same_dev.len = 0;

    CurustDeviceBuffer other_dev{};
    other_dev.device_id = 1;
    other_dev.len = 0;

    float dummy = 0.0f;
    CurustLaunchConfig cfg{256, 0};

    ctx.last_error.clear();
    CHECK(curust_buffer_copy_from_host(&ctx, &other_dev, &dummy, 0) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    ctx.last_error.clear();
    CHECK(curust_buffer_copy_to_host(&ctx, &other_dev, &dummy, 0) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    ctx.last_error.clear();
    CHECK(curust_launch_axpy(&ctx, 1.0f, &other_dev, &same_dev, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    ctx.last_error.clear();
    CHECK(curust_launch_axpy(&ctx, 1.0f, &same_dev, &other_dev, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    ctx.last_error.clear();
    CHECK(curust_launch_vector_add(&ctx, &other_dev, &same_dev, &same_dev, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    ctx.last_error.clear();
    CHECK(curust_launch_vector_add(&ctx, &same_dev, &other_dev, &same_dev, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    ctx.last_error.clear();
    CHECK(curust_launch_vector_add(&ctx, &same_dev, &same_dev, &other_dev, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_context_last_error(&ctx)) > 0);

    CHECK(curust_buffer_device_id(nullptr) == -1);
    CHECK(curust_buffer_device_id(&same_dev) == 0);
    CHECK(curust_buffer_device_id(&other_dev) == 1);
}

void test_status_messages_and_abi() {
    CHECK(curust_abi_version() == CURUST_ABI_VERSION);
    CHECK(CURUST_ABI_VERSION == 2u);
    CHECK(std::strcmp(curust_status_message(CURUST_STATUS_OK), "Success") == 0);
    CHECK(std::strcmp(curust_status_message(static_cast<CurustStatus>(-1)),
                      "Unknown status code") == 0);
    CHECK(std::strcmp(curust_status_message(static_cast<CurustStatus>(999)),
                      "Unknown status code") == 0);
}

void test_launch_geometry_validation() {
    CurustContext ctx{};
    ctx.device_id = 0;
    ctx.max_threads_per_block = 512;
    ctx.max_grid_dim_x = 1024;

    CurustDeviceBuffer empty{};
    empty.device_id = 0;
    empty.len = 0;

    CHECK(curust_launch_axpy(&ctx, 1.0f, &empty, &empty, CurustLaunchConfig{0, 0}) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_axpy(&ctx, 1.0f, &empty, &empty, CurustLaunchConfig{513, 0}) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_axpy(&ctx, 1.0f, &empty, &empty, CurustLaunchConfig{256, 1025}) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_axpy(&ctx, 1.0f, &empty, &empty, CurustLaunchConfig{256, 0}) ==
          CURUST_STATUS_OK);
    CHECK(curust_launch_axpy(&ctx, 1.0f, &empty, &empty, CurustLaunchConfig{512, 1024}) ==
          CURUST_STATUS_OK);

    CHECK(curust_launch_vector_add(&ctx, &empty, &empty, &empty, CurustLaunchConfig{0, 1}) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_vector_add(&ctx, &empty, &empty, &empty, CurustLaunchConfig{513, 1}) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_vector_add(&ctx, &empty, &empty, &empty, CurustLaunchConfig{256, 1025}) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_vector_add(&ctx, &empty, &empty, &empty, CurustLaunchConfig{256, 0}) ==
          CURUST_STATUS_OK);
    CHECK(curust_launch_vector_add(&ctx, &empty, &empty, &empty, CurustLaunchConfig{512, 1024}) ==
          CURUST_STATUS_OK);
}

void test_null_pointer_guards() {
    CHECK(curust_get_device_count(nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_get_device_info(0, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_context_create(0, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_context_synchronize(nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(std::strcmp(curust_context_last_error(nullptr), "") == 0);
    CHECK(curust_buffer_alloc(nullptr, 4, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_buffer_len(nullptr) == 0);
    CHECK(curust_buffer_copy_from_host(nullptr, nullptr, nullptr, 1) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_buffer_copy_to_host(nullptr, nullptr, nullptr, 1) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_launch_axpy(nullptr, 1.0f, nullptr, nullptr, CurustLaunchConfig{256, 0}) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_launch_vector_add(nullptr, nullptr, nullptr, nullptr,
                                   CurustLaunchConfig{256, 0}) == CURUST_STATUS_NULL_POINTER);
}

void test_dtype_and_layout_validation() {
    CHECK(curust_dtype_size(CURUST_DTYPE_F32) == 4u);
    CHECK(curust_dtype_align(CURUST_DTYPE_F32) == 4u);
    CHECK(curust_dtype_size(CURUST_DTYPE_F64) == 8u);
    CHECK(curust_dtype_align(CURUST_DTYPE_F64) == 8u);
    CHECK(curust_dtype_size(CURUST_DTYPE_I32) == 4u);
    CHECK(curust_dtype_align(CURUST_DTYPE_I32) == 4u);
    CHECK(curust_dtype_size(CURUST_DTYPE_I64) == 8u);
    CHECK(curust_dtype_align(CURUST_DTYPE_I64) == 8u);
    CHECK(curust_dtype_size(CURUST_DTYPE_CUSTOM) == 0u);
    CHECK(curust_dtype_size(0u) == 0u);

    CHECK(curust_validate_kernel_dtype(CURUST_DTYPE_F32) == CURUST_STATUS_OK);
    CHECK(curust_validate_kernel_dtype(CURUST_DTYPE_F64) == CURUST_STATUS_OK);
    CHECK(curust_validate_kernel_dtype(CURUST_DTYPE_I32) == CURUST_STATUS_OK);
    CHECK(curust_validate_kernel_dtype(CURUST_DTYPE_I64) == CURUST_STATUS_OK);
    CHECK(curust_validate_kernel_dtype(CURUST_DTYPE_CUSTOM) == CURUST_STATUS_UNSUPPORTED);
    CHECK(curust_validate_kernel_dtype(0u) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_validate_kernel_dtype(999u) == CURUST_STATUS_INVALID_ARGUMENT);

    CHECK(curust_validate_type_layout(nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_compare_type_layouts(nullptr, nullptr) == CURUST_STATUS_NULL_POINTER);

    // Valid scalar layout.
    CurustTypeLayout f32_layout{CURUST_DTYPE_F32, 4u, 4u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&f32_layout) == CURUST_STATUS_OK);

    // Invalid scalar size.
    CurustTypeLayout bad_f32{CURUST_DTYPE_F32, 8u, 4u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&bad_f32) == CURUST_STATUS_INVALID_ARGUMENT);

    // ZST, zero align, non-power-of-two align, >256 align, unaligned size.
    CurustTypeLayout zst{CURUST_DTYPE_CUSTOM, 0u, 1u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&zst) == CURUST_STATUS_INVALID_ARGUMENT);
    CurustTypeLayout align0{CURUST_DTYPE_CUSTOM, 4u, 0u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&align0) == CURUST_STATUS_INVALID_ARGUMENT);
    CurustTypeLayout align3{CURUST_DTYPE_CUSTOM, 6u, 3u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&align3) == CURUST_STATUS_INVALID_ARGUMENT);
    CurustTypeLayout align512{CURUST_DTYPE_CUSTOM, 512u, 512u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&align512) == CURUST_STATUS_INVALID_ARGUMENT);
    CurustTypeLayout unaligned_size{CURUST_DTYPE_CUSTOM, 10u, 4u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&unaligned_size) == CURUST_STATUS_INVALID_ARGUMENT);

    // Unknown dtype (including reserved 0).
    CurustTypeLayout zero_dtype{0u, 4u, 4u, 0u, nullptr};
    CHECK(curust_validate_type_layout(&zero_dtype) == CURUST_STATUS_INVALID_ARGUMENT);

    // Null fields pointer with non-zero field_count.
    CurustTypeLayout missing_fields{CURUST_DTYPE_CUSTOM, 8u, 4u, 1u, nullptr};
    CHECK(curust_validate_type_layout(&missing_fields) == CURUST_STATUS_NULL_POINTER);

    // Valid CurustSampleParticle field layout.
    CurustFieldLayout particle_fields[4] = {
        {CURUST_DTYPE_F32, 0u, 4u, 4u},
        {CURUST_DTYPE_F32, 4u, 4u, 4u},
        {CURUST_DTYPE_F64, 8u, 8u, 8u},
        {CURUST_DTYPE_I64, 16u, 8u, 8u},
    };
    CurustTypeLayout particle_layout{CURUST_DTYPE_CUSTOM, 24u, 8u, 4u, particle_fields};
    CHECK(curust_validate_type_layout(&particle_layout) == CURUST_STATUS_OK);
    CHECK(curust_compare_type_layouts(&particle_layout, &particle_layout) == CURUST_STATUS_OK);

    // Interior padding gap.
    CurustFieldLayout gap_fields[2] = {
        {CURUST_DTYPE_F32, 0u, 4u, 4u},
        {CURUST_DTYPE_F64, 8u, 8u, 8u},
    };
    CurustTypeLayout gap_layout{CURUST_DTYPE_CUSTOM, 16u, 8u, 2u, gap_fields};
    CHECK(curust_validate_type_layout(&gap_layout) == CURUST_STATUS_INVALID_ARGUMENT);

    // Trailing padding.
    CurustFieldLayout trailing_fields[1] = {
        {CURUST_DTYPE_F64, 0u, 8u, 8u},
    };
    CurustTypeLayout trailing_layout{CURUST_DTYPE_CUSTOM, 16u, 8u, 1u, trailing_fields};
    CHECK(curust_validate_type_layout(&trailing_layout) == CURUST_STATUS_INVALID_ARGUMENT);

    // Overlapping fields.
    CurustFieldLayout overlap_fields[2] = {
        {CURUST_DTYPE_F32, 0u, 4u, 4u},
        {CURUST_DTYPE_F32, 2u, 4u, 4u},
    };
    CurustTypeLayout overlap_layout{CURUST_DTYPE_CUSTOM, 8u, 4u, 2u, overlap_fields};
    CHECK(curust_validate_type_layout(&overlap_layout) == CURUST_STATUS_INVALID_ARGUMENT);

    // Compare mismatch on field dtype/offset.
    CurustFieldLayout different_fields[4] = {
        {CURUST_DTYPE_F32, 0u, 4u, 4u},
        {CURUST_DTYPE_I32, 4u, 4u, 4u},
        {CURUST_DTYPE_F64, 8u, 8u, 8u},
        {CURUST_DTYPE_I64, 16u, 8u, 8u},
    };
    CurustTypeLayout different_layout{CURUST_DTYPE_CUSTOM, 24u, 8u, 4u, different_fields};
    CHECK(curust_compare_type_layouts(&particle_layout, &different_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
}

void test_typed_buffers_pinned_streams_and_events() {
    CurustContext ctx{};
    ctx.device_id = 0;

    CurustTypeLayout f64_layout{CURUST_DTYPE_F64, 8u, 8u, 0u, nullptr};
    CurustTypeLayout bad_layout{CURUST_DTYPE_F32, 8u, 4u, 0u, nullptr};
    const size_t overflow_f64 = (std::numeric_limits<size_t>::max() / sizeof(double)) + 1;

    // Typed buffer allocation guards.
    CurustDeviceBuffer* out_dev = nullptr;
    CHECK(curust_buffer_alloc_typed(nullptr, 4u, &f64_layout, &out_dev) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_buffer_alloc_typed(&ctx, 4u, nullptr, &out_dev) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_buffer_alloc_typed(&ctx, 4u, &f64_layout, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_buffer_alloc_typed(&ctx, 4u, &bad_layout, &out_dev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(out_dev == nullptr);
    CHECK(curust_buffer_alloc_typed(&ctx, overflow_f64, &f64_layout, &out_dev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(out_dev == nullptr);

    // Typed copy guards and legacy f32 rejection on non-f32 buffers.
    CurustDeviceBuffer f64_buf{};
    f64_buf.device_id = 0;
    f64_buf.len = 4u;
    f64_buf.elem_size = sizeof(double);
    f64_buf.dtype = CURUST_DTYPE_F64;

    CurustTypeLayout f32_layout{CURUST_DTYPE_F32, 4u, 4u, 0u, nullptr};
    double host_d[4] = {1.0, 2.0, 3.0, 4.0};
    CHECK(curust_buffer_elem_size(&f64_buf) == 8u);
    CHECK(curust_buffer_dtype(&f64_buf) == CURUST_DTYPE_F64);
    CHECK(curust_buffer_elem_size(nullptr) == 0u);
    CHECK(curust_buffer_dtype(nullptr) == 0u);

    CHECK(curust_buffer_copy_from_host_bytes(&ctx, &f64_buf, host_d, 4u, &f32_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_to_host_bytes(&ctx, &f64_buf, host_d, 4u, &f32_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_from_host_bytes(&ctx, &f64_buf, host_d, 5u, &f64_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_to_host_bytes(&ctx, &f64_buf, host_d, 5u, &f64_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_from_host_bytes(&ctx, &f64_buf, host_d, overflow_f64, &f64_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_from_host(&ctx, &f64_buf, nullptr, 0u) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_buffer_copy_to_host(&ctx, &f64_buf, nullptr, 0u) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_axpy(&ctx, 1.0f, &f64_buf, &f64_buf, CurustLaunchConfig{256, 0}) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_vector_add(&ctx, &f64_buf, &f64_buf, &f64_buf,
                                   CurustLaunchConfig{256, 0}) == CURUST_STATUS_INVALID_ARGUMENT);

    // Pinned buffer guards and safe free(nullptr).
    CurustPinnedBuffer* out_pin = nullptr;
    CHECK(curust_pinned_alloc(0, 4u, nullptr, &out_pin) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_pinned_alloc(0, 4u, &f64_layout, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_pinned_alloc(0, 4u, &bad_layout, &out_pin) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_pinned_alloc(0, overflow_f64, &f64_layout, &out_pin) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_pinned_len(nullptr) == 0u);
    CHECK(curust_pinned_elem_size(nullptr) == 0u);
    CHECK(curust_pinned_dtype(nullptr) == 0u);
    CHECK(curust_pinned_device_id(nullptr) == -1);
    CHECK(curust_pinned_data(nullptr) == nullptr);
    CHECK(curust_pinned_data_const(nullptr) == nullptr);
    curust_pinned_free(nullptr);

    // Stream and event guards, device mismatches, and timing flag enforcement.
    CHECK(curust_stream_create(0, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_stream_device_id(nullptr) == -1);
    CHECK(curust_stream_synchronize(nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(std::strcmp(curust_stream_last_error(nullptr), "") == 0);
    int32_t ready = -1;
    CHECK(curust_stream_query(nullptr, &ready) == CURUST_STATUS_NULL_POINTER);
    curust_stream_destroy(nullptr);

    CHECK(curust_event_create(0, 1, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_event_device_id(nullptr) == -1);
    CHECK(curust_event_timing_enabled(nullptr) == 0);
    CHECK(curust_event_synchronize(nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_event_query(nullptr, &ready) == CURUST_STATUS_NULL_POINTER);
    curust_event_destroy(nullptr);

    CurustStream s0{};
    s0.device_id = 0;
    CurustEvent e1{};
    e1.device_id = 1;
    e1.timing_enabled = true;
    CurustEvent e0_timed{};
    e0_timed.device_id = 0;
    e0_timed.timing_enabled = true;
    CurustEvent e0_notiming{};
    e0_notiming.device_id = 0;
    e0_notiming.timing_enabled = false;

    CHECK(curust_stream_wait_event(&s0, &e1) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_stream_last_error(&s0)) > 0);
    s0.last_error.clear();
    CHECK(curust_event_record(&e1, &s0) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_stream_last_error(&s0)) > 0);
    CHECK(curust_stream_query(&s0, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_event_query(&e0_timed, nullptr) == CURUST_STATUS_NULL_POINTER);

    float ms = -1.0f;
    CHECK(curust_event_elapsed_ms(&e0_timed, &e1, &ms) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_event_elapsed_ms(&e0_notiming, &e0_timed, &ms) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_event_elapsed_ms(&e0_timed, &e0_notiming, &ms) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_event_elapsed_ms(&e0_timed, &e0_timed, nullptr) == CURUST_STATUS_NULL_POINTER);
}

void test_typed_and_strided_tensor_launches() {
    CurustContext ctx{};
    ctx.device_id = 0;
    ctx.max_threads_per_block = 1024;
    ctx.max_grid_dim_x = 65535;
    CurustLaunchConfig cfg{256, 0};

    CurustDeviceBuffer f32_buf{};
    f32_buf.device_id = 0;
    f32_buf.len = 16;
    f32_buf.elem_size = sizeof(float);
    f32_buf.dtype = CURUST_DTYPE_F32;

    CurustDeviceBuffer f64_buf{};
    f64_buf.device_id = 0;
    f64_buf.len = 16;
    f64_buf.elem_size = sizeof(double);
    f64_buf.dtype = CURUST_DTYPE_F64;

    CurustDeviceBuffer custom_buf{};
    custom_buf.device_id = 0;
    custom_buf.len = 4;
    custom_buf.elem_size = 16;
    custom_buf.dtype = CURUST_DTYPE_CUSTOM;

    CurustDeviceBuffer other_dev{};
    other_dev.device_id = 1;
    other_dev.len = 16;
    other_dev.elem_size = sizeof(float);
    other_dev.dtype = CURUST_DTYPE_F32;

    CurustScalar alpha_f32{CURUST_DTYPE_F32, 0u, 0u};
    CurustScalar alpha_f64{CURUST_DTYPE_F64, 0u, 0u};
    CurustScalar alpha_custom{CURUST_DTYPE_CUSTOM, 0u, 0u};
    CurustScalar alpha_bad{0u, 0u, 0u};

    // Custom / unknown / mismatched dtypes and cross-device checks.
    CHECK(curust_launch_axpy_typed(&ctx, alpha_custom, &custom_buf, &custom_buf, cfg) ==
          CURUST_STATUS_UNSUPPORTED);
    CHECK(curust_launch_axpy_typed(&ctx, alpha_bad, &f32_buf, &f32_buf, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_axpy_typed(&ctx, alpha_f64, &f32_buf, &f32_buf, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_axpy_typed(&ctx, alpha_f32, &other_dev, &f32_buf, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    CHECK(curust_launch_vector_add_typed(&ctx, &custom_buf, &custom_buf, &custom_buf, cfg) ==
          CURUST_STATUS_UNSUPPORTED);
    CHECK(curust_launch_vector_add_typed(&ctx, &f32_buf, &f64_buf, &f32_buf, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    // Strided tensor descriptor validation.
    CurustStridedTensorDesc empty_desc{};
    empty_desc.dtype = CURUST_DTYPE_F32;
    empty_desc.rank = 2u;
    empty_desc.shape[0] = 3u;
    empty_desc.shape[1] = 0u;
    empty_desc.strides[0] = 0;
    empty_desc.strides[1] = 1;
    CHECK(curust_launch_tensor_axpy(&ctx, alpha_f32, &f32_buf, &empty_desc, &f32_buf, &empty_desc,
                                    cfg) == CURUST_STATUS_OK);
    CHECK(curust_launch_tensor_add(&ctx, &f32_buf, &empty_desc, &f32_buf, &empty_desc, &f32_buf,
                                   &empty_desc, cfg) == CURUST_STATUS_OK);

    // Rank > MAX_TENSOR_RANK.
    CurustStridedTensorDesc bad_rank{};
    bad_rank.dtype = CURUST_DTYPE_F32;
    bad_rank.rank = CURUST_MAX_TENSOR_RANK + 1u;
    CHECK(curust_launch_tensor_axpy(&ctx, alpha_f32, &f32_buf, &bad_rank, &f32_buf, &bad_rank,
                                    cfg) == CURUST_STATUS_INVALID_ARGUMENT);

    // Shape product overflow.
    CurustStridedTensorDesc overflow_shape{};
    overflow_shape.dtype = CURUST_DTYPE_F32;
    overflow_shape.rank = 2u;
    overflow_shape.shape[0] = std::numeric_limits<uint64_t>::max();
    overflow_shape.shape[1] = 2u;
    overflow_shape.strides[0] = 1;
    overflow_shape.strides[1] = 1;
    CHECK(curust_launch_tensor_axpy(&ctx, alpha_f32, &f32_buf, &overflow_shape, &f32_buf,
                                    &overflow_shape, cfg) == CURUST_STATUS_INVALID_ARGUMENT);

    // Out-of-bounds offset/strides and unequal shapes (no broadcasting).
    CurustStridedTensorDesc oob{};
    oob.dtype = CURUST_DTYPE_F32;
    oob.rank = 1u;
    oob.offset = 10u;
    oob.shape[0] = 8u;
    oob.strides[0] = 1;
    CHECK(curust_launch_tensor_axpy(&ctx, alpha_f32, &f32_buf, &oob, &f32_buf, &oob, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    CurustStridedTensorDesc shape_a{};
    shape_a.dtype = CURUST_DTYPE_F32;
    shape_a.rank = 2u;
    shape_a.shape[0] = 2u;
    shape_a.shape[1] = 3u;
    shape_a.strides[0] = 3;
    shape_a.strides[1] = 1;

    CurustStridedTensorDesc shape_b = shape_a;
    shape_b.shape[0] = 1u;
    CHECK(curust_launch_tensor_axpy(&ctx, alpha_f32, &f32_buf, &shape_b, &f32_buf, &shape_a, cfg) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    // Overlapping mutable strides (zero stride).
    CurustStridedTensorDesc overlap_mut = shape_a;
    overlap_mut.strides[0] = 0;
    CurustDeviceBuffer out_buf = f32_buf;
    CHECK(curust_launch_tensor_axpy(&ctx, alpha_f32, &f32_buf, &shape_a, &out_buf, &overlap_mut,
                                    cfg) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_launch_tensor_add(&ctx, &f32_buf, &shape_a, &f32_buf, &shape_a, &out_buf,
                                   &overlap_mut, cfg) == CURUST_STATUS_INVALID_ARGUMENT);

    // Cross-buffer overlap on vector_add (same buffer pointer).
    CHECK(curust_launch_tensor_add(&ctx, &f32_buf, &shape_a, &out_buf, &shape_a, &f32_buf,
                                   &shape_a, cfg) == CURUST_STATUS_INVALID_ARGUMENT);
}

void test_async_pinned_transfers() {
    CurustContext ctx{};
    ctx.device_id = 0;

    CurustStream stream{};
    stream.device_id = 0;

    CurustEvent ev{};
    ev.device_id = 0;
    ev.timing_enabled = false;

    CurustEvent ev_other{};
    ev_other.device_id = 1;

    CurustPinnedBuffer pin_f32{};
    pin_f32.device_id = 0;
    pin_f32.len = 16;
    pin_f32.elem_size = sizeof(float);
    pin_f32.dtype = CURUST_DTYPE_F32;

    CurustDeviceBuffer dev_f32{};
    dev_f32.device_id = 0;
    dev_f32.len = 16;
    dev_f32.elem_size = sizeof(float);
    dev_f32.dtype = CURUST_DTYPE_F32;

    CurustDeviceBuffer dev_f64{};
    dev_f64.device_id = 0;
    dev_f64.len = 16;
    dev_f64.elem_size = sizeof(double);
    dev_f64.dtype = CURUST_DTYPE_F64;

    CurustPinnedBuffer pin_other{};
    pin_other.device_id = 1;
    pin_other.len = 16;
    pin_other.elem_size = sizeof(float);
    pin_other.dtype = CURUST_DTYPE_F32;

    const size_t overflow_f32 = (std::numeric_limits<size_t>::max() / sizeof(float)) + 1;

    // Null pointer guards.
    CHECK(curust_stream_copy_h2d_async(nullptr, &pin_f32, &dev_f32, 4u, &ev) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_stream_copy_h2d_async(&stream, nullptr, &dev_f32, 4u, &ev) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_stream_copy_h2d_async(&stream, &pin_f32, nullptr, 4u, &ev) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_stream_copy_h2d_async(&stream, &pin_f32, &dev_f32, 4u, nullptr) ==
          CURUST_STATUS_NULL_POINTER);

    CHECK(curust_stream_copy_d2h_async(nullptr, &dev_f32, &pin_f32, 4u, &ev) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_context_copy_h2d_async(nullptr, &pin_f32, &dev_f32, 4u, &ev) ==
          CURUST_STATUS_NULL_POINTER);
    CHECK(curust_context_copy_d2h_async(nullptr, &dev_f32, &pin_f32, 4u, &ev) ==
          CURUST_STATUS_NULL_POINTER);

    // Device mismatch across stream/context, pinned buffer, device buffer, and event.
    CHECK(curust_stream_copy_h2d_async(&stream, &pin_other, &dev_f32, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_copy_h2d_async(&stream, &pin_f32, &dev_f32, 4u, &ev_other) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_copy_d2h_async(&stream, &dev_f32, &pin_other, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_context_copy_h2d_async(&ctx, &pin_other, &dev_f32, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_context_copy_d2h_async(&ctx, &dev_f32, &pin_other, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    // Dtype / element size mismatch.
    CHECK(curust_stream_copy_h2d_async(&stream, &pin_f32, &dev_f64, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_copy_d2h_async(&stream, &dev_f64, &pin_f32, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_context_copy_h2d_async(&ctx, &pin_f32, &dev_f64, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_context_copy_d2h_async(&ctx, &dev_f64, &pin_f32, 4u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    // Capacity overflow and byte-size multiplication overflow.
    CHECK(curust_stream_copy_h2d_async(&stream, &pin_f32, &dev_f32, 17u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_copy_d2h_async(&stream, &dev_f32, &pin_f32, 17u, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_copy_h2d_async(&stream, &pin_f32, &dev_f32, overflow_f32, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_context_copy_h2d_async(&ctx, &pin_f32, &dev_f32, overflow_f32, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_context_copy_d2h_async(&ctx, &dev_f32, &pin_f32, overflow_f32, &ev) ==
          CURUST_STATUS_INVALID_ARGUMENT);
}

void test_stream_scoped_ops_and_standalone_alloc() {
    CurustTypeLayout f32_layout{CURUST_DTYPE_F32, 4u, 4u, 0u, nullptr};
    CurustTypeLayout bad_layout{CURUST_DTYPE_F32, 8u, 4u, 0u, nullptr};
    const size_t overflow_f32 = (std::numeric_limits<size_t>::max() / sizeof(float)) + 1;

    CurustDeviceBuffer* out_buf = nullptr;
    CHECK(curust_device_buffer_alloc(0, 4u, nullptr, &out_buf) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_device_buffer_alloc(0, 4u, &f32_layout, nullptr) == CURUST_STATUS_NULL_POINTER);
    CHECK(curust_device_buffer_alloc(0, 4u, &bad_layout, &out_buf) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_device_buffer_alloc(0, overflow_f32, &f32_layout, &out_buf) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    CurustStream s0{};
    s0.device_id = 0;
    s0.max_threads_per_block = 512;
    s0.max_grid_dim_x = 1024;
    s0.last_error = "stale error";

    curust_stream_clear_error(&s0);
    CHECK(std::strcmp(curust_stream_last_error(&s0), "") == 0);
    curust_stream_clear_error(nullptr);

    CurustDeviceBuffer f32_pool_buf{};
    f32_pool_buf.device_id = 0;
    f32_pool_buf.len = 64u;
    f32_pool_buf.elem_size = sizeof(float);
    f32_pool_buf.dtype = CURUST_DTYPE_F32;

    CurustDeviceBuffer custom_buf{};
    custom_buf.device_id = 0;
    custom_buf.len = 64u;
    custom_buf.elem_size = 16u;
    custom_buf.dtype = CURUST_DTYPE_CUSTOM;

    CurustDeviceBuffer dev1_buf{};
    dev1_buf.device_id = 1;
    dev1_buf.len = 64u;
    dev1_buf.elem_size = sizeof(float);
    dev1_buf.dtype = CURUST_DTYPE_F32;

    float host[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    CurustScalar alpha_f32{CURUST_DTYPE_F32, 0u, 0u};
    CurustScalar alpha_custom{CURUST_DTYPE_CUSTOM, 0u, 0u};
    CurustLaunchConfig ok_cfg{256, 0};
    CurustLaunchConfig bad_cfg{1024, 0};

    // Per-stream copy guards and stale error clearing.
    s0.last_error = "stale";
    CHECK(curust_stream_copy_from_host_bytes(&s0, &f32_pool_buf, host, 0u, &f32_layout) ==
          CURUST_STATUS_OK);
    CHECK(std::strcmp(curust_stream_last_error(&s0), "") == 0);

    CHECK(curust_stream_copy_from_host_bytes(&s0, &dev1_buf, host, 4u, &f32_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(std::strlen(curust_stream_last_error(&s0)) > 0);
    CHECK(curust_stream_copy_to_host_bytes(&s0, &dev1_buf, host, 4u, &f32_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_copy_from_host_bytes(&s0, &f32_pool_buf, host, 65u, &f32_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_copy_to_host_bytes(&s0, &f32_pool_buf, host, overflow_f32, &f32_layout) ==
          CURUST_STATUS_INVALID_ARGUMENT);

    // Oversized pooled buffer with smaller len_elements == 0 succeeds; > capacity fails.
    CHECK(curust_stream_launch_axpy_typed(&s0, alpha_f32, &f32_pool_buf, &f32_pool_buf, 0u,
                                          ok_cfg) == CURUST_STATUS_OK);
    CHECK(curust_stream_launch_axpy_typed(&s0, alpha_f32, &f32_pool_buf, &f32_pool_buf, 65u,
                                          ok_cfg) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_launch_axpy_typed(&s0, alpha_custom, &custom_buf, &custom_buf, 4u,
                                          ok_cfg) == CURUST_STATUS_UNSUPPORTED);
    CHECK(curust_stream_launch_axpy_typed(&s0, alpha_f32, &f32_pool_buf, &f32_pool_buf, 4u,
                                          bad_cfg) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_launch_axpy_typed(&s0, alpha_f32, &dev1_buf, &f32_pool_buf, 4u,
                                          ok_cfg) == CURUST_STATUS_INVALID_ARGUMENT);

    CHECK(curust_stream_launch_vector_add_typed(&s0, &f32_pool_buf, &f32_pool_buf, &f32_pool_buf,
                                                0u, ok_cfg) == CURUST_STATUS_OK);
    CHECK(curust_stream_launch_vector_add_typed(&s0, &f32_pool_buf, &f32_pool_buf, &f32_pool_buf,
                                                65u, ok_cfg) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_launch_vector_add_typed(&s0, &custom_buf, &custom_buf, &custom_buf, 4u,
                                                ok_cfg) == CURUST_STATUS_UNSUPPORTED);

    // Stream-scoped strided tensor guards.
    CurustStridedTensorDesc empty_desc{};
    empty_desc.dtype = CURUST_DTYPE_F32;
    empty_desc.rank = 1u;
    empty_desc.shape[0] = 0u;
    empty_desc.strides[0] = 1;
    CHECK(curust_stream_launch_tensor_axpy(&s0, alpha_f32, &f32_pool_buf, &empty_desc,
                                           &f32_pool_buf, &empty_desc, ok_cfg) == CURUST_STATUS_OK);
    CHECK(curust_stream_launch_tensor_add(&s0, &f32_pool_buf, &empty_desc, &f32_pool_buf,
                                          &empty_desc, &f32_pool_buf, &empty_desc,
                                          ok_cfg) == CURUST_STATUS_OK);
    CHECK(curust_stream_launch_tensor_axpy(&s0, alpha_f32, &dev1_buf, &empty_desc, &f32_pool_buf,
                                           &empty_desc, ok_cfg) == CURUST_STATUS_INVALID_ARGUMENT);
    CHECK(curust_stream_launch_tensor_add(&s0, &dev1_buf, &empty_desc, &f32_pool_buf, &empty_desc,
                                          &f32_pool_buf, &empty_desc,
                                          ok_cfg) == CURUST_STATUS_INVALID_ARGUMENT);
}

void test_error_injection_and_empty_call_stress() {
    CurustContext ctx{};
    ctx.device_id = 0;
    ctx.max_threads_per_block = 512;
    ctx.max_grid_dim_x = 1024;

    CurustStream s0{};
    s0.device_id = 0;
    s0.max_threads_per_block = 512;
    s0.max_grid_dim_x = 1024;

    CurustDeviceBuffer empty{};
    empty.device_id = 0;
    empty.len = 0u;
    empty.elem_size = sizeof(float);
    empty.dtype = CURUST_DTYPE_F32;

    CurustDeviceBuffer wrong_dev{};
    wrong_dev.device_id = 3;
    wrong_dev.len = 0u;
    wrong_dev.elem_size = sizeof(float);
    wrong_dev.dtype = CURUST_DTYPE_F32;

    CurustTypeLayout f32_layout{CURUST_DTYPE_F32, 4u, 4u, 0u, nullptr};
    CurustScalar alpha_f32{CURUST_DTYPE_F32, 0u, 0u};
    CurustScalar alpha_bad{CURUST_DTYPE_CUSTOM, 0u, 0u};
    CurustLaunchConfig ok_cfg{256, 0};
    CurustLaunchConfig bad_cfg{1024, 0};
    float dummy = 0.0f;

    for (int i = 0; i < 500; ++i) {
        CHECK(curust_stream_launch_axpy_typed(&s0, alpha_f32, &empty, &empty, 0u, ok_cfg) ==
              CURUST_STATUS_OK);
        CHECK(curust_stream_launch_axpy_typed(&s0, alpha_bad, &empty, &empty, 0u, ok_cfg) ==
              CURUST_STATUS_UNSUPPORTED);
        CHECK(curust_stream_launch_axpy_typed(&s0, alpha_f32, &wrong_dev, &empty, 0u, ok_cfg) ==
              CURUST_STATUS_INVALID_ARGUMENT);
        CHECK(curust_stream_launch_axpy_typed(&s0, alpha_f32, &empty, &empty, 0u, bad_cfg) ==
              CURUST_STATUS_INVALID_ARGUMENT);
        CHECK(curust_stream_copy_from_host_bytes(&s0, &empty, &dummy, 0u, &f32_layout) ==
              CURUST_STATUS_OK);
        CHECK(curust_context_copy_h2d_async(&ctx, nullptr, &empty, 0u, nullptr) ==
              CURUST_STATUS_NULL_POINTER);
        curust_stream_clear_error(&s0);
        CHECK(std::strcmp(curust_stream_last_error(&s0), "") == 0);
    }
}

} // namespace

int main() {
    test_checked_byte_size_overflow();
    test_device_mismatch_rejected();
    test_status_messages_and_abi();
    test_launch_geometry_validation();
    test_null_pointer_guards();
    test_dtype_and_layout_validation();
    test_typed_buffers_pinned_streams_and_events();
    test_typed_and_strided_tensor_launches();
    test_async_pinned_transfers();
    test_stream_scoped_ops_and_standalone_alloc();
    test_error_injection_and_empty_call_stress();

    if (g_failures != 0) {
        std::fprintf(stderr, "curust_bridge_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("curust_bridge_tests: all checks passed\n");
    return 0;
}
