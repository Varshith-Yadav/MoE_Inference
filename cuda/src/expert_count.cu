#include <cuda_runtime.h>
#include <math.h>


__global__ void expert_count_kernel(const int* expert_indices, int* expert_counts, int num_assignments){
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if(idx >= num_assignments) return;
    int expert_id = expert_indices[idx];
    atomicAdd(&expert_counts[expert_id], 1);

}


cudaError_t launch_expert_count(const int* expert_indices, int* expert_counts, int num_assignments, int num_experts, cudaStream_t stream){
    cudaError_t err = cudaMemsetAsync(expert_counts, 0, num_experts * sizeof(int), stream);
    if(err != cudaSuccess) return err;

    int threads = 256;
    int blocks = (num_assignments + threads - 1) / threads;

    expert_count_kernel<<<blocks, threads, 0, stream>>>(expert_indices, expert_counts, num_assignments);
    return cudaGetLastError();
}