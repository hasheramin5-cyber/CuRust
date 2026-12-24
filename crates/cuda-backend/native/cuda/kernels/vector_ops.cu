#include "curust_kernels.cuh"

#include <algorithm>
#include <math.h>
#include <stdint.h>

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
    const size_t blocks = (n - 1) / static_cast<size_t>(block_size) + 1;
    return static_cast<uint32_t>(std::min<size_t>(blocks, kMaxAutoGridBlocks));
}

template <typename T>
struct NumericOps;

template <>
struct NumericOps<float> {
    __device__ static float add(float a, float b) { return a + b; }
    __device__ static float mul_add(float alpha, float x, float y) { return fmaf(alpha, x, y); }
};

template <>
struct NumericOps<double> {
    __device__ static double add(double a, double b) { return a + b; }
    __device__ static double mul_add(double alpha, double x, double y) { return fma(alpha, x, y); }
};

// Signed integer arithmetic executes in unsigned types to guarantee two's-complement
// wrapping semantics matching Rust's wrapping_add / wrapping_mul without C++ UB.
template <>
struct NumericOps<int32_t> {
    __device__ static int32_t add(int32_t a, int32_t b) {
        return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b));
    }
    __device__ static int32_t mul_add(int32_t alpha, int32_t x, int32_t y) {
        const uint32_t prod = static_cast<uint32_t>(alpha) * static_cast<uint32_t>(x);
        return static_cast<int32_t>(prod + static_cast<uint32_t>(y));
    }
};

template <>
struct NumericOps<int64_t> {
    __device__ static int64_t add(int64_t a, int64_t b) {
        return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
    }
    __device__ static int64_t mul_add(int64_t alpha, int64_t x, int64_t y) {
        const uint64_t prod = static_cast<uint64_t>(alpha) * static_cast<uint64_t>(x);
        return static_cast<int64_t>(prod + static_cast<uint64_t>(y));
    }
};

__device__ __forceinline__ size_t linear_to_strided_offset(
    size_t linear_idx,
    const CurustCudaStridedMeta& meta
) {
    int64_t off = static_cast<int64_t>(meta.offset);
    size_t rem = linear_idx;
    for (int d = static_cast<int>(meta.rank) - 1; d >= 0; --d) {
        const uint64_t dim = meta.shape[d];
        const uint64_t coord = static_cast<uint64_t>(rem) % dim;
        rem /= static_cast<size_t>(dim);
        off += static_cast<int64_t>(coord) * meta.strides[d];
    }
    return static_cast<size_t>(off);
}

template <typename T>
__global__ void axpy_kernel_t(
    T alpha,
    const T* __restrict__ x,
    T* __restrict__ y,
    size_t n
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = tid; i < n; i += stride) {
        y[i] = NumericOps<T>::mul_add(alpha, x[i], y[i]);
    }
}

template <typename T>
__global__ void vector_add_kernel_t(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    size_t n
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = tid; i < n; i += stride) {
        out[i] = NumericOps<T>::add(a[i], b[i]);
    }
}

template <typename T>
__global__ void strided_axpy_kernel_t(
    T alpha,
    const T* x,
    CurustCudaStridedMeta x_meta,
    T* y,
    CurustCudaStridedMeta y_meta,
    size_t numel
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = tid; i < numel; i += stride) {
        const size_t xi = linear_to_strided_offset(i, x_meta);
        const size_t yi = linear_to_strided_offset(i, y_meta);
        y[yi] = NumericOps<T>::mul_add(alpha, x[xi], y[yi]);
    }
}

template <typename T>
__global__ void strided_vector_add_kernel_t(
    const T* a,
    CurustCudaStridedMeta a_meta,
    const T* b,
    CurustCudaStridedMeta b_meta,
    T* out,
    CurustCudaStridedMeta out_meta,
    size_t numel
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = tid; i < numel; i += stride) {
        const size_t ai = linear_to_strided_offset(i, a_meta);
        const size_t bi = linear_to_strided_offset(i, b_meta);
        const size_t oi = linear_to_strided_offset(i, out_meta);
        out[oi] = NumericOps<T>::add(a[ai], b[bi]);
    }
}

} // namespace

template <typename T>
cudaError_t curust_cuda_launch_axpy_t(
    T alpha,
    const T* d_x,
    T* d_y,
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
    axpy_kernel_t<T><<<gs, bs, 0, stream>>>(alpha, d_x, d_y, n);
    return cudaGetLastError();
}

template <typename T>
cudaError_t curust_cuda_launch_vector_add_t(
    const T* d_a,
    const T* d_b,
    T* d_out,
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
    vector_add_kernel_t<T><<<gs, bs, 0, stream>>>(d_a, d_b, d_out, n);
    return cudaGetLastError();
}

template <typename T>
cudaError_t curust_cuda_launch_strided_axpy_t(
    T alpha,
    const T* d_x,
    CurustCudaStridedMeta x_meta,
    T* d_y,
    CurustCudaStridedMeta y_meta,
    size_t numel,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
) {
    if (numel == 0) {
        return cudaSuccess;
    }
    const uint32_t bs = resolve_block_size(block_size);
    const uint32_t gs = resolve_grid_size(numel, bs, grid_size);
    strided_axpy_kernel_t<T><<<gs, bs, 0, stream>>>(alpha, d_x, x_meta, d_y, y_meta, numel);
    return cudaGetLastError();
}

template <typename T>
cudaError_t curust_cuda_launch_strided_vector_add_t(
    const T* d_a,
    CurustCudaStridedMeta a_meta,
    const T* d_b,
    CurustCudaStridedMeta b_meta,
    T* d_out,
    CurustCudaStridedMeta out_meta,
    size_t numel,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
) {
    if (numel == 0) {
        return cudaSuccess;
    }
    const uint32_t bs = resolve_block_size(block_size);
    const uint32_t gs = resolve_grid_size(numel, bs, grid_size);
    strided_vector_add_kernel_t<T><<<gs, bs, 0, stream>>>(
        d_a, a_meta, d_b, b_meta, d_out, out_meta, numel
    );
    return cudaGetLastError();
}

/* Explicit template instantiations for all supported numeric dtypes */
template cudaError_t curust_cuda_launch_axpy_t<float>(float, const float*, float*, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_axpy_t<double>(double, const double*, double*, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_axpy_t<int32_t>(int32_t, const int32_t*, int32_t*, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_axpy_t<int64_t>(int64_t, const int64_t*, int64_t*, size_t, uint32_t, uint32_t, cudaStream_t);

template cudaError_t curust_cuda_launch_vector_add_t<float>(const float*, const float*, float*, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_vector_add_t<double>(const double*, const double*, double*, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_vector_add_t<int32_t>(const int32_t*, const int32_t*, int32_t*, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_vector_add_t<int64_t>(const int64_t*, const int64_t*, int64_t*, size_t, uint32_t, uint32_t, cudaStream_t);

template cudaError_t curust_cuda_launch_strided_axpy_t<float>(float, const float*, CurustCudaStridedMeta, float*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_strided_axpy_t<double>(double, const double*, CurustCudaStridedMeta, double*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_strided_axpy_t<int32_t>(int32_t, const int32_t*, CurustCudaStridedMeta, int32_t*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_strided_axpy_t<int64_t>(int64_t, const int64_t*, CurustCudaStridedMeta, int64_t*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);

template cudaError_t curust_cuda_launch_strided_vector_add_t<float>(const float*, CurustCudaStridedMeta, const float*, CurustCudaStridedMeta, float*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_strided_vector_add_t<double>(const double*, CurustCudaStridedMeta, const double*, CurustCudaStridedMeta, double*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_strided_vector_add_t<int32_t>(const int32_t*, CurustCudaStridedMeta, const int32_t*, CurustCudaStridedMeta, int32_t*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);
template cudaError_t curust_cuda_launch_strided_vector_add_t<int64_t>(const int64_t*, CurustCudaStridedMeta, const int64_t*, CurustCudaStridedMeta, int64_t*, CurustCudaStridedMeta, size_t, uint32_t, uint32_t, cudaStream_t);

cudaError_t curust_cuda_launch_axpy(
    float alpha,
    const float* d_x,
    float* d_y,
    size_t n,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
) {
    return curust_cuda_launch_axpy_t<float>(alpha, d_x, d_y, n, block_size, grid_size, stream);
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
    return curust_cuda_launch_vector_add_t<float>(d_a, d_b, d_out, n, block_size, grid_size, stream);
}
