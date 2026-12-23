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

} // namespace

int main() {
    test_checked_byte_size_overflow();
    test_device_mismatch_rejected();
    test_status_messages_and_abi();
    test_launch_geometry_validation();
    test_null_pointer_guards();
    test_dtype_and_layout_validation();

    if (g_failures != 0) {
        std::fprintf(stderr, "curust_bridge_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("curust_bridge_tests: all checks passed\n");
    return 0;
}
