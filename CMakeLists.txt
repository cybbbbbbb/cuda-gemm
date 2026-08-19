cmake_minimum_required(VERSION 3.18)

project(cuda_sgemm_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(sgemm_bench sgemm/sgemm.cu)

set_target_properties(sgemm_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_link_libraries(sgemm_bench PRIVATE cublas)
