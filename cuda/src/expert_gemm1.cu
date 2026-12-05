#include <cuda_runtime.h>
#include "moe/grouped_gemm.cuh"
#include "moe/topk.h"
#include <cstddef>

#define TILE_M 16
#define TILE_N 16
#define TILE_K 16

// Tiled expert-specific GEMM.
//
// grouped_tokens: [M, D]
// expert_offsets: [E + 1]
// expert_weights: [E, D, H]
// grouped_hidden: [M, H]
//
// Each block processes rows belonging to exactly one expert.

__global__ void expert_gemm1_tiled_kernel(
    const float* __restrict__ grouped_tokens,
    const int* __restrict__ expert_offsets,
    const float* __restrict__ expert_weights,
    float* __restrict__ grouped_hidden,
    int num_assignments,
    int num_experts,
    int input_dim,
    int hidden_dim
) {

    __shared__ float shared_A[TILE_M][TILE_K];
    __shared__ float shared_B[TILE_K][TILE_N];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Number of row tiles allocated per expert.
    const int tiles_per_expert =
        (num_assignments + TILE_M - 1) / TILE_M;

    // Identify expert and tile within that expert.
    const int expert_id =
        blockIdx.y / tiles_per_expert;

    const int tile_id =
        blockIdx.y % tiles_per_expert;

    if (expert_id >= num_experts) {
        return;
    }

    const int expert_start = expert_offsets[expert_id];
    const int expert_end = expert_offsets[expert_id + 1];

    const int row =
        expert_start + tile_id * TILE_M + ty;

    const int col =
        blockIdx.x * TILE_N + tx;

    const float* weights =
        expert_weights +
        static_cast<size_t>(expert_id) *
        input_dim * hidden_dim;

    float accumulator = 0.0f;

    // Iterate over input dimension in TILE_K chunks.
    for (int tile = 0; tile < input_dim; tile += TILE_K) {

        const int input_col = tile + tx;
        const int weight_row = tile + ty;

        // Load input tile.
        if (row < expert_end &&
            row < num_assignments &&
            input_col < input_dim) {

            shared_A[ty][tx] =
                grouped_tokens[
                    static_cast<size_t>(row) * input_dim +
                    input_col
                ];

        } else {

            shared_A[ty][tx] = 0.0f;
        }

        // Load expert weight tile.
        if (weight_row < input_dim &&
            col < hidden_dim) {

            shared_B[ty][tx] =
                weights[
                    static_cast<size_t>(weight_row) * hidden_dim +
                    col
                ];

        } else {

            shared_B[ty][tx] = 0.0f;
        }

        __syncthreads();

        // Compute partial matrix multiplication.
        #pragma unroll
        for (int k = 0; k < TILE_K; k++) {

            accumulator +=
                shared_A[ty][k] *
                shared_B[k][tx];
        }

        __syncthreads();
    }

    // Store result.
    if (row < expert_end &&
        row < num_assignments &&
        col < hidden_dim) {

        grouped_hidden[
            static_cast<size_t>(row) * hidden_dim + col
        ] = accumulator;
    }
}


// Host wrapper.
cudaError_t launch_expert_gemm1(
    const float* grouped_tokens,
    const int* expert_offsets,
    const float* expert_weights,
    float* grouped_hidden,
    int num_assignments,
    int num_experts,
    int input_dim,
    int hidden_dim,
    cudaStream_t stream
) {

    if (num_assignments < 0 ||
        num_experts <= 0 ||
        input_dim <= 0 ||
        hidden_dim <= 0) {

        return cudaErrorInvalidValue;
    }

    if (num_assignments == 0) {
        return cudaSuccess;
    }

    const int tiles_per_expert =
        (num_assignments + TILE_M - 1) / TILE_M;

    dim3 block(TILE_N, TILE_M);

    dim3 grid(
        (hidden_dim + TILE_N - 1) / TILE_N,
        num_experts * tiles_per_expert
    );

    expert_gemm1_tiled_kernel<<<grid, block, 0, stream>>>(
        grouped_tokens,
        expert_offsets,
        expert_weights,
        grouped_hidden,
        num_assignments,
        num_experts,
        input_dim,
        hidden_dim
    );

    return cudaGetLastError();
}

cudaError_t launch_grouped_gemm1_bias_gelu(
    const float* grouped_tokens,
    const int* expert_offsets,
    const float* expert_weights,
    const float* expert_bias,
    float* grouped_hidden,
    int num_assignments,
    int num_experts,
    int input_dim,
    int hidden_dim,
    cudaStream_t stream
) {
    return moe_detail::launch_grouped_gemm_impl<true>(
        grouped_tokens,
        expert_offsets,
        expert_weights,
        expert_bias,
        grouped_hidden,
        num_assignments,
        num_experts,
        input_dim,
        hidden_dim,
        stream
    );
}