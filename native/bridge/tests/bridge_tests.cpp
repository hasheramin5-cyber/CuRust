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

} // namespace

int main() {
    test_checked_byte_size_overflow();
    test_device_mismatch_rejected();
    test_status_messages_and_abi();
    test_launch_geometry_validation();
    test_null_pointer_guards();

    if (g_failures != 0) {
        std::fprintf(stderr, "curust_bridge_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("curust_bridge_tests: all checks passed\n");
    return 0;
}
