#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

#include "moe/topk.h"

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = call;                                              \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return 1;                                                        \
        }                                                                    \
    } while (0)

namespace {

float cpu_gelu(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

void cpu_moe_reference(
    const std::vector<float>& input_tokens,
    const std::vector<float>& router_logits,
    const std::vector<float>& expert_w1,
    const std::vector<float>& expert_b1,
    const std::vector<float>& expert_w2,
    const std::vector<float>& expert_b2,
    std::vector<float>& output,
    int num_tokens,
    int num_experts,
    int input_dim,
    int hidden_dim,
    int top_k
) {
    std::fill(output.begin(), output.end(), 0.0f);
    std::vector<float> hidden(hidden_dim);

    for (int t = 0; t < num_tokens; ++t) {
        std::vector<std::pair<float, int>> candidates(num_experts);
        for (int e = 0; e < num_experts; ++e) {
            candidates[e] = {router_logits[t * num_experts + e], e};
        }

        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            }
        );

        float max_logit = candidates[0].first;
        std::vector<float> weights(top_k);
        float denom = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            weights[j] = std::exp(candidates[j].first - max_logit);
            denom += weights[j];
        }
        for (int j = 0; j < top_k; ++j) {
            weights[j] /= denom;
        }

        for (int j = 0; j < top_k; ++j) {
            int expert_id = candidates[j].second;
            float w = weights[j];

            const float* w1 = &expert_w1[expert_id * input_dim * hidden_dim];
            const float* b1 = &expert_b1[expert_id * hidden_dim];
            const float* w2 = &expert_w2[expert_id * hidden_dim * input_dim];
            const float* b2 = &expert_b2[expert_id * input_dim];

            for (int h = 0; h < hidden_dim; ++h) {
                float acc = b1[h];
                for (int d = 0; d < input_dim; ++d) {
                    acc += input_tokens[t * input_dim + d] * w1[d * hidden_dim + h];
                }
                hidden[h] = cpu_gelu(acc);
            }

            for (int d = 0; d < input_dim; ++d) {
                float acc = b2[d];
                for (int h = 0; h < hidden_dim; ++h) {
                    acc += hidden[h] * w2[h * input_dim + d];
                }
                output[t * input_dim + d] += w * acc;
            }
        }
    }
}

void fill_deterministic(std::vector<float>& buf, unsigned int seed) {
    unsigned int state = seed;
    for (float& v : buf) {
        state = state * 1664525u + 1013904223u;
        float unit = static_cast<float>(state & 0xFFFFu) / 65535.0f;
        v = (unit * 2.0f - 1.0f) * 0.5f;
    }
}

bool run_test_case(
    const char* name,
    int num_tokens,
    int num_experts,
    int input_dim,
    int hidden_dim,
    int top_k,
    bool collapse_some_experts,
    MoEWorkspace* shared_ws
) {
    std::vector<float> h_input(num_tokens * input_dim);
    std::vector<float> h_logits(num_tokens * num_experts);
    std::vector<float> h_w1(num_experts * input_dim * hidden_dim);
    std::vector<float> h_b1(num_experts * hidden_dim);
    std::vector<float> h_w2(num_experts * hidden_dim * input_dim);
    std::vector<float> h_b2(num_experts * input_dim);
    std::vector<float> h_ref(num_tokens * input_dim);
    std::vector<float> h_gpu(num_tokens * input_dim);

    fill_deterministic(h_input, 1u);
    fill_deterministic(h_logits, 2u);
    if (collapse_some_experts) {
        // Force experts 2 and 6 to receive zero tokens, and expert 0 > 32 tokens.
        for (int t = 0; t < num_tokens; ++t) {
            h_logits[t * num_experts + 0] += 3.0f;
            if (num_experts > 6) {
                h_logits[t * num_experts + 2] = -10.0f;
                h_logits[t * num_experts + 6] = -10.0f;
            }
        }
    }
    fill_deterministic(h_w1, 3u);
    fill_deterministic(h_b1, 4u);
    fill_deterministic(h_w2, 5u);
    fill_deterministic(h_b2, 6u);

    cpu_moe_reference(
        h_input, h_logits, h_w1, h_b1, h_w2, h_b2, h_ref,
        num_tokens, num_experts, input_dim, hidden_dim, top_k
    );

    float *d_input = nullptr, *d_logits = nullptr;
    float *d_w1 = nullptr, *d_b1 = nullptr, *d_w2 = nullptr, *d_b2 = nullptr;
    float* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(&d_input, h_input.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w1, h_w1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b1, h_b1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w2, h_w2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b2, h_b2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, h_gpu.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b1.data(), h_b1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2, h_w2.data(), h_w2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b2.data(), h_b2.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (shared_ws != nullptr) {
        CUDA_CHECK(launch_moe_forward_with_workspace(
            d_input, d_logits, d_w1, d_b1, d_w2, d_b2, d_output,
            num_tokens, num_experts, input_dim, hidden_dim, top_k, shared_ws
        ));
        CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        CUDA_CHECK(launch_moe_forward(
            d_input, d_logits, d_w1, d_b1, d_w2, d_b2, d_output,
            num_tokens, num_experts, input_dim, hidden_dim, top_k
        ));
    }

    CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_output, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        float diff = std::fabs(h_ref[i] - h_gpu[i]);
        if (diff > max_abs_diff) {
            max_abs_diff = diff;
        }
    }

    cudaFree(d_input);
    cudaFree(d_logits);
    cudaFree(d_w1);
    cudaFree(d_b1);
    cudaFree(d_w2);
    cudaFree(d_b2);
    cudaFree(d_output);

    bool passed = std::isfinite(max_abs_diff) && max_abs_diff < 1e-4f;
    std::cout << "[" << name << "] Max abs diff: " << max_abs_diff
              << " -> " << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed;
}

}  // namespace

int main() {
    bool all_passed = true;

    all_passed &= run_test_case("aligned_basic", 16, 8, 32, 64, 2, false, nullptr);

    MoEWorkspace ws;
    CUDA_CHECK(init_moe_workspace(&ws, 128, 8, 73, 135, 2));
    all_passed &= run_test_case("unaligned_skewed_ws", 128, 8, 73, 135, 2, true, &ws);
    all_passed &= run_test_case("reused_smaller_ws", 19, 8, 73, 135, 2, true, &ws);
    free_moe_workspace(&ws);

    std::cout << "RESULT: " << (all_passed ? "PASSED" : "FAILED") << std::endl;
    return all_passed ? 0 : 1;
}
