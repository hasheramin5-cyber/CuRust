#ifndef CURUST_BRIDGE_INTERNAL_H
#define CURUST_BRIDGE_INTERNAL_H

#include "curust_ffi.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#if CURUST_HAS_CUDA
#include <cuda_runtime.h>
#endif

struct CurustContext {
    int32_t device_id = 0;
    int32_t max_threads_per_block = 1024;
    int32_t max_grid_dim_x = 2147483647;
#if CURUST_HAS_CUDA
    cudaStream_t stream = nullptr;
#endif
    std::string last_error;
};

struct CurustDeviceBuffer {
    void* ptr = nullptr;
    size_t len = 0;
    size_t elem_size = sizeof(float);
    uint32_t dtype = CURUST_DTYPE_F32;
    int32_t device_id = 0;
};

struct CurustPinnedBuffer {
    void* ptr = nullptr;
    size_t len = 0;
    size_t elem_size = 0;
    uint32_t dtype = 0;
    int32_t device_id = 0;
};

struct CurustStream {
    int32_t device_id = 0;
    int32_t max_threads_per_block = 1024;
    int32_t max_grid_dim_x = 2147483647;
#if CURUST_HAS_CUDA
    cudaStream_t stream = nullptr;
#endif
    std::string last_error;
};

struct CurustEvent {
    int32_t device_id = 0;
    bool timing_enabled = false;
#if CURUST_HAS_CUDA
    cudaEvent_t event = nullptr;
#endif
};

inline bool curust_internal_checked_mul_size(size_t a, size_t b, size_t* out) noexcept {
    if (!out) {
        return false;
    }
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        *out = 0;
        return false;
    }
    *out = a * b;
    return true;
}

inline bool curust_internal_validate_launch_geometry(
    CurustLaunchConfig config,
    int32_t max_threads_per_block,
    int32_t max_grid_dim_x,
    const char** err_msg
) noexcept {
    if (max_threads_per_block <= 0) {
        if (err_msg) {
            *err_msg = "Invalid device max_threads_per_block limit";
        }
        return false;
    }
    if (max_grid_dim_x <= 0) {
        if (err_msg) {
            *err_msg = "Invalid device max_grid_dim_x limit";
        }
        return false;
    }
    if (config.block_size == 0 ||
        static_cast<uint64_t>(config.block_size) > static_cast<uint64_t>(max_threads_per_block)) {
        if (err_msg) {
            *err_msg = "block_size must be between 1 and device max_threads_per_block";
        }
        return false;
    }
    if (config.grid_size > 0 &&
        static_cast<uint64_t>(config.grid_size) > static_cast<uint64_t>(max_grid_dim_x)) {
        if (err_msg) {
            *err_msg = "grid_size exceeds device max_grid_dim_x";
        }
        return false;
    }
    return true;
}

#endif /* CURUST_BRIDGE_INTERNAL_H */
