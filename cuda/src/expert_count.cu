#include <cuda_runtime.h>
#include <math.h>


__global__ void expert_count_kernel(const int* expert_indices, int* expert_counts, int num_assignments, int num_experts){
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if(idx >= num_assignments) return;
    int expert_id = expert_indices[idx];
    if(expert_id >= 0 && expert_id < num_experts){
        atomicAdd(&expert_counts[expert_id], 1);
    }
}


cudaError_t launch_expert_count(const int* expert_indices, int* expert_counts, int num_assignments, int num_experts, cudaStream_t stream){
    if(num_assignments < 0 || num_experts <= 0){
        return cudaErrorInvalidValue;
    }

    cudaError_t err = cudaMemsetAsync(expert_counts, 0, num_experts * sizeof(int), stream);
    if(err != cudaSuccess) return err;

    if(num_assignments == 0){
        return cudaSuccess;
    }

    int threads = 256;
    int blocks = (num_assignments + threads - 1) / threads;

    expert_count_kernel<<<blocks, threads, 0, stream>>>(expert_indices, expert_counts, num_assignments, num_experts);
    return cudaGetLastError();
}