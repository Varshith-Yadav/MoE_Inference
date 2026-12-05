#include <cuda_runtime.h>
#include "moe/grouped_gemm.cuh"
#include "moe/topk.h"

// Naive expert-specific second GEMM.
//
// grouped_hidden:          [M, H]
// sorted_assignment_ids:   [M]
// topk_indices:            [N * K]
// expert_weights_2:        [E, H, D]
// grouped_outputs:          [M, D]

__global__ void expert_gemm2_kernel(
    const float* grouped_hidden,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* expert_weights_2,
    float* grouped_outputs,
    int num_assignments,
    int hidden_dim,
    int output_dim,
    int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total_elements = num_assignments * output_dim;

    if (idx >= total_elements) {
        return;
    }

    // Output coordinates.
    int row = idx / output_dim;
    int col = idx % output_dim;

    // Recover original assignment.
    int assignment_id = sorted_assignment_ids[row];

    // Identify responsible expert.
    int expert_id = topk_indices[assignment_id];

    // Input hidden vector.
    const float* input =
        grouped_hidden + row * hidden_dim;

    // Expert-specific second-layer weights.
    const float* weights =
        expert_weights_2
        + expert_id * hidden_dim * output_dim;

    float sum = 0.0f;

    // Dot product.
    for (int h = 0; h < hidden_dim; h++) {

        float x = input[h];

        float w = weights[h * output_dim + col];

        sum += x * w;
    }

    // Store expert output.
    grouped_outputs[row * output_dim + col] = sum;
}


// Host wrapper.
cudaError_t launch_expert_gemm2(
    const float* grouped_hidden,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* expert_weights_2,
    float* grouped_outputs,
    int num_assignments,
    int hidden_dim,
    int output_dim,
    int k,
    cudaStream_t stream
) {
    if (num_assignments < 0 ||
        hidden_dim <= 0 ||
        output_dim <= 0 ||
        k <= 0) {
        return cudaErrorInvalidValue;
    }

    if (num_assignments == 0) {
        return cudaSuccess;
    }

    int total_elements = num_assignments * output_dim;

    int threads = 256;

    int blocks =
        (total_elements + threads - 1) / threads;

    expert_gemm2_kernel<<<blocks, threads, 0, stream>>>(
        grouped_hidden,
        sorted_assignment_ids,
        topk_indices,
        expert_weights_2,
        grouped_outputs,
        num_assignments,
        hidden_dim,
        output_dim,
        k
    );

    return cudaGetLastError();
}

cudaError_t launch_grouped_gemm2(
    const float* grouped_hidden,
    const int* expert_offsets,
    const float* expert_weights_2,
    float* grouped_outputs,
    int num_assignments,
    int num_experts,
    int hidden_dim,
    int output_dim,
    cudaStream_t stream
) {
    return moe_detail::launch_grouped_gemm_impl<false>(
        grouped_hidden,
        expert_offsets,
        expert_weights_2,
        nullptr,
        grouped_outputs,
        num_assignments,
        num_experts,
        hidden_dim,
        output_dim,
        stream
    );
}