#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <algorithm>

namespace moe_detail {

constexpr int kGemmTileM = 32;
constexpr int kGemmTileN = 64;
constexpr int kGemmTileK = 16;

__device__ __forceinline__ float exact_gelu(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

template <bool FuseBiasGelu>
__global__ void grouped_gemm_tiled_kernel(
    const float* __restrict__ A,
    const int* __restrict__ expert_offsets,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int num_experts,
    int K_dim,
    int N_dim
) {
    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int tid = ty * 32 + tx;

    const int tile_id = blockIdx.x;
    const int col_start = blockIdx.y * kGemmTileN;

    __shared__ int s_expert_id;
    __shared__ int s_row_start;
    __shared__ int s_row_end;

    if (tid == 0) {
        s_expert_id = -1;
    }
    __syncthreads();

    if (num_experts <= 32) {
        if (tid < 32) {
            int m_e = (tid < num_experts)
                ? (expert_offsets[tid + 1] - expert_offsets[tid])
                : 0;
            int t_e = (m_e + kGemmTileM - 1) / kGemmTileM;

            int cum_end = t_e;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                int n = __shfl_up_sync(0xffffffff, cum_end, offset);
                if (tid >= offset) {
                    cum_end += n;
                }
            }
            int cum_start = cum_end - t_e;

            if (tid < num_experts && tile_id >= cum_start && tile_id < cum_end) {
                int exp_start = expert_offsets[tid];
                int exp_end = expert_offsets[tid + 1];
                int row_start = exp_start + (tile_id - cum_start) * kGemmTileM;
                s_expert_id = tid;
                s_row_start = row_start;
                s_row_end = min(row_start + kGemmTileM, exp_end);
            }
        }
    } else if (tid == 0) {
        int cum_tiles = 0;
        for (int e = 0; e < num_experts; ++e) {
            int exp_start = expert_offsets[e];
            int exp_end = expert_offsets[e + 1];
            int t_e = (exp_end - exp_start + kGemmTileM - 1) / kGemmTileM;
            if (tile_id >= cum_tiles && tile_id < cum_tiles + t_e) {
                int row_start = exp_start + (tile_id - cum_tiles) * kGemmTileM;
                s_expert_id = e;
                s_row_start = row_start;
                s_row_end = min(row_start + kGemmTileM, exp_end);
                break;
            }
            cum_tiles += t_e;
        }
    }
    __syncthreads();

    const int expert_id = s_expert_id;
    if (expert_id < 0) {
        return;
    }

    const int row_start = s_row_start;
    const int row_end = s_row_end;

    const float* __restrict__ B_expert =
        B + static_cast<size_t>(expert_id) * static_cast<size_t>(K_dim) * static_cast<size_t>(N_dim);

    __shared__ float As[kGemmTileK][kGemmTileM + 1];
    __shared__ float Bs[kGemmTileK][kGemmTileN];

    float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    for (int k_base = 0; k_base < K_dim; k_base += kGemmTileK) {
        // Load A tile [kGemmTileM, kGemmTileK] -> transposed into As[k][m]
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int linear = tid + step * 256;
            int a_row = linear >> 4;   // 0..31
            int a_k = linear & 15;     // 0..15
            int g_row = row_start + a_row;
            int g_k = k_base + a_k;
            As[a_k][a_row] = (g_row < row_end && g_k < K_dim)
                ? A[static_cast<size_t>(g_row) * K_dim + g_k]
                : 0.0f;
        }

        // Load B tile [kGemmTileK, kGemmTileN] -> Bs[k][n]
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int linear = tid + step * 256;
            int b_k = linear >> 6;     // 0..15
            int b_col = linear & 63;   // 0..63
            int g_k = k_base + b_k;
            int g_col = col_start + b_col;
            Bs[b_k][b_col] = (g_k < K_dim && g_col < N_dim)
                ? B_expert[static_cast<size_t>(g_k) * N_dim + g_col]
                : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kGemmTileK; ++kk) {
            float a_reg[4];
            a_reg[0] = As[kk][ty];
            a_reg[1] = As[kk][ty + 8];
            a_reg[2] = As[kk][ty + 16];
            a_reg[3] = As[kk][ty + 24];

            float b_reg[2];
            b_reg[0] = Bs[kk][tx];
            b_reg[1] = Bs[kk][tx + 32];

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r][0] = fmaf(a_reg[r], b_reg[0], acc[r][0]);
                acc[r][1] = fmaf(a_reg[r], b_reg[1], acc[r][1]);
            }
        }

        __syncthreads();
    }

    const float* __restrict__ bias_expert = (FuseBiasGelu && bias != nullptr)
        ? (bias + static_cast<size_t>(expert_id) * N_dim)
        : nullptr;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int g_row = row_start + ty + r * 8;
        if (g_row < row_end) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int g_col = col_start + tx + c * 32;
                if (g_col < N_dim) {
                    float val = acc[r][c];
                    if (FuseBiasGelu && bias_expert != nullptr) {
                        val = exact_gelu(val + bias_expert[g_col]);
                    }
                    C[static_cast<size_t>(g_row) * N_dim + g_col] = val;
                }
            }
        }
    }
}

template <bool FuseBiasGelu>
inline cudaError_t launch_grouped_gemm_impl(
    const float* A,
    const int* expert_offsets,
    const float* B,
    const float* bias,
    float* C,
    int num_assignments,
    int num_experts,
    int K_dim,
    int N_dim,
    cudaStream_t stream
) {
    if (num_assignments < 0 || num_experts <= 0 || num_experts > 1024 ||
        K_dim <= 0 || N_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    if (num_assignments == 0) {
        return cudaSuccess;
    }

    const int max_m_tiles =
        (num_assignments + kGemmTileM - 1) / kGemmTileM +
        std::min(num_experts, num_assignments);
    const int n_tiles = (N_dim + kGemmTileN - 1) / kGemmTileN;

    dim3 block(32, 8);
    dim3 grid(max_m_tiles, n_tiles);

    grouped_gemm_tiled_kernel<FuseBiasGelu><<<grid, block, 0, stream>>>(
        A, expert_offsets, B, bias, C, num_experts, K_dim, N_dim
    );
    return cudaGetLastError();
}

}  // namespace moe_detail
