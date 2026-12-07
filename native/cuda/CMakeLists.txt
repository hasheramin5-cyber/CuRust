add_library(curust_cuda_kernels STATIC
    kernels/vector_ops.cu
)

set_target_properties(curust_cuda_kernels PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
)

target_include_directories(curust_cuda_kernels
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
