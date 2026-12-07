add_library(curust_bridge STATIC
    src/curust_bridge.cpp
)

target_include_directories(curust_bridge
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CURUST_CUDA_AVAILABLE)
    target_compile_definitions(curust_bridge PRIVATE CURUST_HAS_CUDA=1)
    target_link_libraries(curust_bridge
        PUBLIC
            curust_cuda_kernels
            CUDA::cudart
    )
else()
    target_compile_definitions(curust_bridge PRIVATE CURUST_HAS_CUDA=0)
endif()
