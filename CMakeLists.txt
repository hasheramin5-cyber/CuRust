cmake_minimum_required(VERSION 3.20)
project(CuRust LANGUAGES CXX)

option(CURUST_ENABLE_CUDA "Enable NVIDIA CUDA kernel compilation" ON)
option(CURUST_REQUIRE_CUDA "Fail configuration if CUDA compiler (nvcc) is not found" OFF)
option(CURUST_BUILD_TESTS "Build native C++ bridge unit tests" ON)

if(CURUST_BUILD_TESTS)
    include(CTest)
endif()

add_subdirectory(crates/cuda-backend/native)
