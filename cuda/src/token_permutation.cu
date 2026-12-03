#include <cuda_runtime.h>

// Each thread processes one token-expert assignment.
__global__ void token_permutation_kernel(
    const int* topk_indices,
    const int* expert_offsets,
    int* write_cursors,
    int* sorted_assignment_indices,
    int num_assignments,
    int num_experts
) {
    int assignment_id =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (assignment_id >= num_assignments) {
        return;
    }

    // Identify the expert assigned to this assignment.
    int expert_id = topk_indices[assignment_id];
    if (expert_id < 0 || expert_id >= num_experts) {
        return;
    }

    // Reserve a unique position inside this expert's region.
    int local_position = atomicAdd(
        &write_cursors[expert_id],
        1
    );

    // Calculate the final destination.
    int destination =
        expert_offsets[expert_id] + local_position;

    // Store the original assignment index.
    sorted_assignment_indices[destination] = assignment_id;
}


// Host wrapper.
cudaError_t launch_token_permutation(
    const int* topk_indices,
    const int* expert_offsets,
    int* write_cursors,
    int* sorted_assignment_indices,
    int num_assignments,
    int num_experts,
    cudaStream_t stream
) {
    if (num_assignments < 0 || num_experts <= 0) {
        return cudaErrorInvalidValue;
    }

    if (num_assignments == 0) {
        return cudaSuccess;
    }

    // Reset all expert write cursors.
    cudaError_t err = cudaMemsetAsync(
        write_cursors,
        0,
        num_experts * sizeof(int),
        stream
    );

    if (err != cudaSuccess) {
        return err;
    }

    int threads = 256;

    int blocks =
        (num_assignments + threads - 1) / threads;

    token_permutation_kernel<<<blocks, threads, 0, stream>>>(
        topk_indices,
        expert_offsets,
        write_cursors,
        sorted_assignment_indices,
        num_assignments,
        num_experts
    );

    return cudaGetLastError();
}