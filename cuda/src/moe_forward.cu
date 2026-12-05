#include "moe/topk.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

template <typename T>
cudaError_t alloc_device(T** ptr, size_t count) {
    return cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T));
}

template <typename T>
void free_device(T*& ptr) {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

}  // namespace

cudaError_t init_moe_workspace(
    MoEWorkspace* ws,
    int max_tokens,
    int max_experts,
    int input_dim,
    int hidden_dim,
    int top_k
) {
    if (!ws || max_tokens <= 0 || max_experts <= 0 || max_experts > 1024 ||
        input_dim <= 0 || hidden_dim <= 0 || top_k <= 0 || top_k > max_experts) {
        return cudaErrorInvalidValue;
    }

    free_moe_workspace(ws);

    const size_t max_assignments =
        static_cast<size_t>(max_tokens) * static_cast<size_t>(top_k);

    cudaError_t err = cudaSuccess;
    if ((err = alloc_device(&ws->topk_indices, max_assignments)) != cudaSuccess ||
        (err = alloc_device(&ws->topk_weights, max_assignments)) != cudaSuccess ||
        (err = alloc_device(&ws->expert_counts, static_cast<size_t>(max_experts))) != cudaSuccess ||
        (err = alloc_device(&ws->expert_offsets, static_cast<size_t>(max_experts + 1))) != cudaSuccess ||
        (err = alloc_device(&ws->write_cursors, static_cast<size_t>(max_experts))) != cudaSuccess ||
        (err = alloc_device(&ws->sorted_assignment_ids, max_assignments)) != cudaSuccess ||
        (err = alloc_device(&ws->grouped_tokens, max_assignments * static_cast<size_t>(input_dim))) != cudaSuccess ||
        (err = alloc_device(&ws->grouped_weights, max_assignments)) != cudaSuccess ||
        (err = alloc_device(&ws->grouped_hidden, max_assignments * static_cast<size_t>(hidden_dim))) != cudaSuccess ||
        (err = alloc_device(&ws->grouped_outputs, max_assignments * static_cast<size_t>(input_dim))) != cudaSuccess) {
        free_moe_workspace(ws);
        return err;
    }

    ws->max_tokens = max_tokens;
    ws->max_experts = max_experts;
    ws->input_dim = input_dim;
    ws->hidden_dim = hidden_dim;
    ws->top_k = top_k;
    return cudaSuccess;
}

void free_moe_workspace(MoEWorkspace* ws) {
    if (!ws) return;
    free_device(ws->topk_indices);
    free_device(ws->topk_weights);
    free_device(ws->expert_counts);
    free_device(ws->expert_offsets);
    free_device(ws->write_cursors);
    free_device(ws->sorted_assignment_ids);
    free_device(ws->grouped_tokens);
    free_device(ws->grouped_weights);
    free_device(ws->grouped_hidden);
    free_device(ws->grouped_outputs);
    ws->max_tokens = 0;
    ws->max_experts = 0;
    ws->input_dim = 0;
    ws->hidden_dim = 0;
    ws->top_k = 0;
}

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
    cudaStream_t stream
) {
    if (!ws || num_tokens < 0 || num_experts <= 0 || num_experts > 1024 ||
        input_dim <= 0 || hidden_dim <= 0 || top_k <= 0 || top_k > num_experts) {
        return cudaErrorInvalidValue;
    }

    if (num_tokens == 0) {
        return cudaSuccess;
    }

    if (num_tokens > ws->max_tokens || num_experts > ws->max_experts ||
        input_dim != ws->input_dim || hidden_dim != ws->hidden_dim || top_k > ws->top_k) {
        return cudaErrorInvalidValue;
    }

    if (!input_tokens || !router_logits || !expert_w1 || !expert_b1 ||
        !expert_w2 || !expert_b2 || !output) {
        return cudaErrorInvalidValue;
    }

    const int num_assignments = num_tokens * top_k;
    cudaError_t err = cudaSuccess;

    err = launch_topk_routing(
        router_logits,
        ws->topk_indices,
        ws->topk_weights,
        num_tokens,
        num_experts,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_expert_count(
        ws->topk_indices,
        ws->expert_counts,
        num_assignments,
        num_experts,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_expert_prefix_sum(
        ws->expert_counts,
        ws->expert_offsets,
        num_experts,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_token_permutation(
        ws->topk_indices,
        ws->expert_offsets,
        ws->write_cursors,
        ws->sorted_assignment_ids,
        num_assignments,
        num_experts,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_token_gather(
        input_tokens,
        ws->sorted_assignment_ids,
        ws->topk_weights,
        ws->grouped_tokens,
        ws->grouped_weights,
        num_assignments,
        input_dim,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_grouped_gemm1_bias_gelu(
        ws->grouped_tokens,
        ws->expert_offsets,
        expert_w1,
        expert_b1,
        ws->grouped_hidden,
        num_assignments,
        num_experts,
        input_dim,
        hidden_dim,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_grouped_gemm2(
        ws->grouped_hidden,
        ws->expert_offsets,
        expert_w2,
        ws->grouped_outputs,
        num_assignments,
        num_experts,
        hidden_dim,
        input_dim,
        stream
    );
    if (err != cudaSuccess) return err;

    return launch_output_combine(
        ws->grouped_outputs,
        ws->sorted_assignment_ids,
        ws->topk_indices,
        ws->topk_weights,
        expert_b2,
        output,
        num_assignments,
        num_tokens,
        input_dim,
        top_k,
        stream
    );
}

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
    cudaStream_t stream
) {
    if (num_tokens == 0) {
        return cudaSuccess;
    }

    MoEWorkspace ws;
    cudaError_t err = init_moe_workspace(
        &ws, num_tokens, num_experts, input_dim, hidden_dim, top_k
    );
    if (err != cudaSuccess) {
        return err;
    }

    err = launch_moe_forward_with_workspace(
        input_tokens,
        router_logits,
        expert_w1,
        expert_b1,
        expert_w2,
        expert_b2,
        output,
        num_tokens,
        num_experts,
        input_dim,
        hidden_dim,
        top_k,
        &ws,
        stream
    );

    cudaError_t sync_err = cudaStreamSynchronize(stream);
    free_moe_workspace(&ws);

    return (err != cudaSuccess) ? err : sync_err;
}
