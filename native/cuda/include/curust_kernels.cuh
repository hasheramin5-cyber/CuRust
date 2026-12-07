#ifndef CURUST_KERNELS_CUH
#define CURUST_KERNELS_CUH

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

cudaError_t curust_cuda_launch_axpy(
    float alpha,
    const float* d_x,
    float* d_y,
    size_t n,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
);

cudaError_t curust_cuda_launch_vector_add(
    const float* d_a,
    const float* d_b,
    float* d_out,
    size_t n,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
);

#endif /* CURUST_KERNELS_CUH */
