#include <cuda_runtime.h>

// Weighted expert output combination.
//
// grouped_outputs:       [N*K, D]
// sorted_assignment_ids: [N*K]
// topk_indices:           [N*K]
// topk_weights:           [N*K]
// expert_bias_2:          [E, D]
// final_output:           [N, D]

__global__ void output_combine_kernel(
    const float* grouped_outputs,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* topk_weights,
    const float* expert_bias_2,
    float* final_output,
    int num_assignments,
    int num_tokens,
    int output_dim,
    int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total_elements = num_assignments * output_dim;

    if (idx >= total_elements) {
        return;
    }

    // Identify grouped assignment and feature.
    int row = idx / output_dim;
    int col = idx % output_dim;

    // Recover original assignment.
    int assignment_id = sorted_assignment_ids[row];

    // Recover original token.
    int token_id = assignment_id / k;

    // Identify expert.
    int expert_id = topk_indices[assignment_id];

    // Routing weight.
    float routing_weight = topk_weights[assignment_id];

    // Expert-specific second-layer bias.
    float bias = expert_bias_2[
        expert_id * output_dim + col
    ];

    // Expert output.
    float expert_value =
        grouped_outputs[row * output_dim + col];

    // Add bias and apply routing weight.
    float contribution =
        routing_weight * (expert_value + bias);

    // Accumulate into original token output.
    atomicAdd(
        &final_output[token_id * output_dim + col],
        contribution
    );
}


// Host wrapper.
cudaError_t launch_output_combine(
    const float* grouped_outputs,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* topk_weights,
    const float* expert_bias_2,
    float* final_output,
    int num_assignments,
    int num_tokens,
    int output_dim,
    int k,
    cudaStream_t stream
) {
    if (num_assignments < 0 ||
        num_tokens <= 0 ||
        output_dim <= 0 ||
        k <= 0) {
        return cudaErrorInvalidValue;
    }

    if (num_assignments != num_tokens * k) {
        return cudaErrorInvalidValue;
    }

    if (num_assignments == 0) {
        return cudaSuccess;
    }

    // Initialize final output to zero.
    cudaError_t err = cudaMemsetAsync(
        final_output,
        0,
        num_tokens * output_dim * sizeof(float),
        stream
    );

    if (err != cudaSuccess) {
        return err;
    }

    int total_elements = num_assignments * output_dim;

    int threads = 256;

    int blocks =
        (total_elements + threads - 1) / threads;

    output_combine_kernel<<<blocks, threads, 0, stream>>>(
        grouped_outputs,
        sorted_assignment_ids,
        topk_indices,
        topk_weights,
        expert_bias_2,
        final_output,
        num_assignments,
        num_tokens,
        output_dim,
        k
    );

    return cudaGetLastError();
}