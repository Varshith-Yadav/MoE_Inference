#pragma once

#include <cuda_runtime.h>

cudaError_t launch_topk_routing(
    const float* logits,
    int* topk_indices,
    float* topk_weights,
    int num_tokens,
    int num_experts,
    int k,
    cudaStream_t stream = nullptr
);

cudaError_t launch_expert_count(
    const int* expert_indices,
    int* expert_counts,
    int num_assignments,
    int num_experts,
    cudaStream_t stream = nullptr
);


cudaError_t launch_expert_prefix_sum(
    const int* expert_counts,
    int* expert_offsets,
    int num_experts,
    cudaStream_t stream = nullptr
);


cudaError_t launch_token_permutation(
    const int* topk_indices,
    const int* expert_offsets,
    int* write_cursors,
    int* sorted_assignment_indices,
    int num_assignments,
    int num_experts,
    cudaStream_t stream = nullptr
);


cudaError_t launch_token_gather(
    const float* input_tokens,
    const int* sorted_assignment_indices,
    const float* topk_weights,
    float* grouped_tokens,
    float* grouped_weights,
    int num_assignments,
    int input_dim,
    int k,
    cudaStream_t stream = nullptr
);

cudaError_t launch_expert_gemm1(
    const float* grouped_tokens,
    const int* expert_offsets,
    const float* expert_weights,
    float* grouped_hidden,
    int num_assignments,
    int num_experts,
    int input_dim,
    int hidden_dim,
    cudaStream_t stream = nullptr
);


cudaError_t launch_bias_gelu(
    float* grouped_hidden,
    const int* sorted_assignment_ids,
    const int* topk_indices,
    const float* expert_bias,
    int num_assignments,
    int hidden_dim,
    int k,
    cudaStream_t stream = nullptr
);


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
    cudaStream_t stream = nullptr
);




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
    cudaStream_t stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

cudaError_t launch_grouped_gemm2(
    const float* grouped_hidden,
    const int* expert_offsets,
    const float* expert_weights_2,
    float* grouped_outputs,
    int num_assignments,
    int num_experts,
    int hidden_dim,
    int output_dim,
    cudaStream_t stream = nullptr
);

struct MoEWorkspace {
    int max_tokens = 0;
    int max_experts = 0;
    int input_dim = 0;
    int hidden_dim = 0;
    int top_k = 0;

    int* topk_indices = nullptr;
    float* topk_weights = nullptr;
    int* expert_counts = nullptr;
    int* expert_offsets = nullptr;
    int* write_cursors = nullptr;
    int* sorted_assignment_ids = nullptr;
    float* grouped_tokens = nullptr;
    float* grouped_weights = nullptr;
    float* grouped_hidden = nullptr;
    float* grouped_outputs = nullptr;
};

cudaError_t init_moe_workspace(
    MoEWorkspace* ws,
    int max_tokens,
    int max_experts,
    int input_dim,
    int hidden_dim,
    int top_k
);

void free_moe_workspace(MoEWorkspace* ws);

cudaError_t launch_moe_forward_with_workspace(
    const float* input_tokens,
    const float* router_logits,
    const float* expert_w1,
    const float* expert_b1,
    const float* expert_w2,
    const float* expert_b2,
    float* output,
    int num_tokens,
    int num_experts,
    int input_dim,
    int hidden_dim,
    int top_k,
    MoEWorkspace* ws,
    cudaStream_t stream = nullptr
);

cudaError_t launch_moe_forward(
    const float* input_tokens,
    const float* router_logits,
    const float* expert_w1,
    const float* expert_b1,
    const float* expert_w2,
    const float* expert_b2,
    float* output,
    int num_tokens,
    int num_experts,
    int input_dim,
    int hidden_dim,
    int top_k,
    cudaStream_t stream = nullptr
);

