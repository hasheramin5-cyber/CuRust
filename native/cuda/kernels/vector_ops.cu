#include "curust_kernels.cuh"

#include <algorithm>
#include <math.h>

namespace {

constexpr uint32_t kDefaultBlockSize = 256;
constexpr uint32_t kMaxAutoGridBlocks = 65535;

uint32_t resolve_block_size(uint32_t requested) {
    if (requested == 0) {
        return kDefaultBlockSize;
    }
    return std::min<uint32_t>(requested, 1024u);
}

uint32_t resolve_grid_size(size_t n, uint32_t block_size, uint32_t requested) {
    if (requested > 0) {
        return requested;
    }
    const size_t blocks = (n + static_cast<size_t>(block_size) - 1) / static_cast<size_t>(block_size);
    return static_cast<uint32_t>(std::min<size_t>(blocks, kMaxAutoGridBlocks));
}

__global__ void axpy_kernel(
    float alpha,
    const float* __restrict__ x,
    float* __restrict__ y,
    size_t n
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = tid; i < n; i += stride) {
        y[i] = fmaf(alpha, x[i], y[i]);
    }
}

__global__ void vector_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    size_t n
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = tid; i < n; i += stride) {
        out[i] = a[i] + b[i];
    }
}

} // namespace

cudaError_t curust_cuda_launch_axpy(
    float alpha,
    const float* d_x,
    float* d_y,
    size_t n,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
) {
    if (n == 0) {
        return cudaSuccess;
    }
    const uint32_t bs = resolve_block_size(block_size);
    const uint32_t gs = resolve_grid_size(n, bs, grid_size);
    axpy_kernel<<<gs, bs, 0, stream>>>(alpha, d_x, d_y, n);
    return cudaGetLastError();
}

cudaError_t curust_cuda_launch_vector_add(
    const float* d_a,
    const float* d_b,
    float* d_out,
    size_t n,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
) {
    if (n == 0) {
        return cudaSuccess;
    }
    const uint32_t bs = resolve_block_size(block_size);
    const uint32_t gs = resolve_grid_size(n, bs, grid_size);
    vector_add_kernel<<<gs, bs, 0, stream>>>(d_a, d_b, d_out, n);
    return cudaGetLastError();
}
