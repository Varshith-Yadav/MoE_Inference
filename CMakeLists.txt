cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
endif()

project(moe_inference_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(moe_cuda STATIC
    cuda/src/topk.cu
    cuda/src/expert_count.cu
    cuda/src/prefix_sum.cu
    cuda/src/token_permutation.cu
    cuda/src/token_gather.cu
    cuda/src/expert_gemm1.cu
    cuda/src/bias_gelu.cu
    cuda/src/expert_gemm2.cu
    cuda/src/output_combine.cu
    cuda/src/moe_forward.cu
)

target_include_directories(moe_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/include
)

set_target_properties(moe_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

enable_testing()

add_executable(topk_test cuda/tests/topk_test.cu)
target_link_libraries(topk_test PRIVATE moe_cuda)
add_test(NAME topk_test COMMAND topk_test)

add_executable(moe_forward_test cuda/tests/moe_forward_test.cu)
target_link_libraries(moe_forward_test PRIVATE moe_cuda)
add_test(NAME moe_forward_test COMMAND moe_forward_test)

add_executable(moe_benchmark cuda/tests/moe_benchmark.cu)
target_link_libraries(moe_benchmark PRIVATE moe_cuda)
