#pragma once

#include <cuda_runtime.h>

cudaError_t launch_topk_kernel(const float* logits, int* topk_indices, float* topk_weights, int num_tokens, int num_experts, int k, cudaStream_t stream);

cudaError_t launch_expert_count(const int* expert_indices, int* expert_counts, int num_assignments, int num_experts, cudaStream_t stream == nullptr);


