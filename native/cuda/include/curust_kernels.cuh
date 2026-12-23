#ifndef CURUST_KERNELS_CUH
#define CURUST_KERNELS_CUH

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

constexpr uint32_t CURUST_CUDA_MAX_TENSOR_RANK = 8u;

struct CurustCudaStridedMeta {
    uint32_t rank;
    uint64_t offset;
    uint64_t shape[CURUST_CUDA_MAX_TENSOR_RANK];
    int64_t strides[CURUST_CUDA_MAX_TENSOR_RANK];
};

/* Legacy f32 wrappers (delegate to explicit float instantiations) */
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

/* Templated multi-dtype launchers (explicitly instantiated for float, double, int32_t, int64_t) */
template <typename T>
cudaError_t curust_cuda_launch_axpy_t(
    T alpha,
    const T* d_x,
    T* d_y,
    size_t n,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
);

template <typename T>
cudaError_t curust_cuda_launch_vector_add_t(
    const T* d_a,
    const T* d_b,
    T* d_out,
    size_t n,
    uint32_t block_size,
    uint32_t grid_size,
    cudaStream_t stream
);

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
);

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
);

#endif /* CURUST_KERNELS_CUH */
