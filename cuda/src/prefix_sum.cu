#include <cuda_runtime.h>

// Parallel inclusive scan using shared memory.
__global__ void expert_prefix_sum_kernel(
    const int* expert_counts,
    int* expert_offsets,
    int num_experts
) {
    extern __shared__ int shared_memory[];

    int tid = threadIdx.x;

    int* buffer_a = shared_memory;
    int* buffer_b = shared_memory + blockDim.x;

    // Load expert counts into shared memory.
    if (tid < num_experts) {
        buffer_a[tid] = expert_counts[tid];
    } else {
        buffer_a[tid] = 0;
    }

    __syncthreads();

    int* src = buffer_a;
    int* dst = buffer_b;

    // Hillis-Steele inclusive scan.
    for (int offset = 1; offset < blockDim.x; offset *= 2) {

        int value = src[tid];

        if (tid >= offset) {
            value += src[tid - offset];
        }

        dst[tid] = value;

        __syncthreads();

        // Swap buffers.
        int* temp = src;
        src = dst;
        dst = temp;
    }

    // Convert inclusive scan to exclusive scan.
    if (tid < num_experts) {
        if (tid == 0) {
            expert_offsets[tid] = 0;
        } else {
            expert_offsets[tid] = src[tid - 1];
        }
    }

    // Final element contains the total number of assignments.
    if (tid == 0) {
        expert_offsets[num_experts] = src[num_experts - 1];
    }
}


// Host wrapper.
cudaError_t launch_expert_prefix_sum(
    const int* expert_counts,
    int* expert_offsets,
    int num_experts,
    cudaStream_t stream
) {
    if (num_experts <= 0 || num_experts > 1024) {
        return cudaErrorInvalidValue;
    }

    // Find the next power of two.
    int threads = 1;

    while (threads < num_experts) {
        threads *= 2;
    }

    int shared_memory_size =
        2 * threads * sizeof(int);

    expert_prefix_sum_kernel<<<1,threads,shared_memory_size,stream>>>(
        expert_counts,
        expert_offsets,
        num_experts
    );

    return cudaGetLastError();
}