#include <cuda_runtime.h>

// Naive expert-specific GEMM.
//
// grouped_tokens:           [M, D]
// sorted_assignment_ids:    [M]
// topk_indices:             [N * K]
// expert_weights:           [E, D, H]
// grouped_hidden:           [M, H]

__global__ void expert_gemm1_kernel(
    const float* grouped_tokens,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* expert_weights,
    float* grouped_hidden,
    int num_assignments,
    int num_tokens,
    int input_dim,
    int hidden_dim,
    int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total_elements = num_assignments * hidden_dim;

    if (idx >= total_elements) {
        return;
    }

    // Identify output coordinates.
    int row = idx / hidden_dim;
    int col = idx % hidden_dim;

    // Recover original assignment.
    int assignment_id = sorted_assignment_ids[row];

    // Identify the expert responsible for this row.
    int expert_id = topk_indices[assignment_id];

    // Input token row.
    const float* input =
        grouped_tokens + row * input_dim;

    // Expert-specific weight matrix.
    const float* weights =
        expert_weights
        + expert_id * input_dim * hidden_dim;

    float sum = 0.0f;

    // Dot product.
    for (int d = 0; d < input_dim; d++) {

        float x = input[d];

        float w = weights[d * hidden_dim + col];

        sum += x * w;
    }

    // Store output.
    grouped_hidden[row * hidden_dim + col] = sum;
}


// Host wrapper.
cudaError_t launch_expert_gemm1(
    const float* grouped_tokens,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* expert_weights,
    float* grouped_hidden,
    int num_assignments,
    int num_tokens,
    int input_dim,
    int hidden_dim,
    int k,
    cudaStream_t stream
) {

    if (num_assignments < 0 ||
        num_tokens <= 0 ||
        input_dim <= 0 ||
        hidden_dim <= 0 ||
        k <= 0) {
        return cudaErrorInvalidValue;
    }

    if (num_assignments == 0) {
        return cudaSuccess;
    }

    int total_elements = num_assignments * hidden_dim;

    int threads = 256;

    int blocks =
        (total_elements + threads - 1) / threads;

    expert_gemm1_kernel<<<blocks, threads, 0, stream>>>(
        grouped_tokens,
        sorted_assignment_ids,
        topk_indices,
        expert_weights,
        grouped_hidden,
        num_assignments,
        num_tokens,
        input_dim,
        hidden_dim,
        k
    );

    return cudaGetLastError();
}