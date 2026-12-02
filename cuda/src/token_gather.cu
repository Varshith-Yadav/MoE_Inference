#include <cuda_runtime.h>

// Each thread copies one embedding element.
__global__ void token_gather_kernel(
    const float* input_tokens,
    const int* sorted_assignment_indices,
    const float* topk_weights,
    float* grouped_tokens,
    float* grouped_weights,
    int num_assignments,
    int input_dim,
    int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total_elements = num_assignments * input_dim;

    if (idx >= total_elements) {
        return;
    }

    // Identify the destination assignment.
    int sorted_position = idx / input_dim;

    // Identify the embedding dimension.
    int feature_id = idx % input_dim;

    // Recover the original assignment.
    int assignment_id =
        sorted_assignment_indices[sorted_position];

    // Recover the original token.
    int token_id = assignment_id / k;

    // Read the original token embedding.
    float value = input_tokens[
        token_id * input_dim + feature_id
    ];

    // Write into the grouped token buffer.
    grouped_tokens[
        sorted_position * input_dim + feature_id
    ] = value;

    // Copy the corresponding routing weight.
    if (feature_id == 0) {
        grouped_weights[sorted_position] =
            topk_weights[assignment_id];
    }
}


// Host wrapper.
cudaError_t launch_token_gather(
    const float* input_tokens,
    const int* sorted_assignment_indices,
    const float* topk_weights,
    float* grouped_tokens,
    float* grouped_weights,
    int num_assignments,
    int input_dim,
    int k,
    cudaStream_t stream
) {
    if (num_assignments < 0 ||
        input_dim <= 0 ||
        k <= 0) {
        return cudaErrorInvalidValue;
    }

    if (num_assignments == 0) {
        return cudaSuccess;
    }

    int total_elements = num_assignments * input_dim;

    int threads = 256;

    int blocks =
        (total_elements + threads - 1) / threads;

    token_gather_kernel<<<blocks, threads, 0, stream>>>(
        input_tokens,
        sorted_assignment_indices,
        topk_weights,
        grouped_tokens,
        grouped_weights,
        num_assignments,
        input_dim,
        k
    );

    return cudaGetLastError();
}