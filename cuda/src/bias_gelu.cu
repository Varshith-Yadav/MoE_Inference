#include <cuda_runtime.h>
#include <math.h>

// Exact GELU activation.
__device__ __forceinline__
float gelu(float x) {

    constexpr float INV_SQRT_2 = 0.7071067811865475f;

    return 0.5f * x * (
        1.0f + erff(x * INV_SQRT_2)
    );
}


// Each thread processes one hidden element.
__global__ void bias_gelu_kernel(
    float* grouped_hidden,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* expert_bias,
    int num_assignments,
    int hidden_dim,
    int k
) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total_elements = num_assignments * hidden_dim;

    if (idx >= total_elements) {
        return;
    }

    // Identify grouped token and hidden dimension.
    int row = idx / hidden_dim;
    int col = idx % hidden_dim;

    // Recover original assignment.
    int assignment_id = sorted_assignment_ids[row];

    // Identify the responsible expert.
    int expert_id = topk_indices[assignment_id];

    // Locate expert-specific bias.
    float bias = expert_bias[
        expert_id * hidden_dim + col
    ];

    // Read first GEMM output.
    int output_index = row * hidden_dim + col;

    float value = grouped_hidden[output_index];

    // Add bias and apply GELU.
    value += bias;

    grouped_hidden[output_index] = gelu(value);
}


// Host wrapper.
cudaError_t launch_bias_gelu(
    float* grouped_hidden,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* expert_bias,
    int num_assignments,
    int hidden_dim,
    int k,
    cudaStream_t stream
) {

    if (num_assignments < 0 ||
        hidden_dim <= 0 ||
        k <= 0) {
        return cudaErrorInvalidValue;
    }

    if (num_assignments == 0) {
        return cudaSuccess;
    }

    int total_elements = num_assignments * hidden_dim;

    int threads = 256;

    int blocks = (
        total_elements + threads - 1
    ) / threads;

    bias_gelu_kernel<<<blocks, threads, 0, stream>>>(
        grouped_hidden,
        sorted_assignment_ids,
        topk_indices,
        expert_bias,
        num_assignments,
        hidden_dim,
        k
    );

    return cudaGetLastError();
}