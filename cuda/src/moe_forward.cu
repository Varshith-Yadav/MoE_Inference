#include "moe/topk.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

struct MoEWorkspace {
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

    ~MoEWorkspace() {
        if (topk_indices) cudaFree(topk_indices);
        if (topk_weights) cudaFree(topk_weights);
        if (expert_counts) cudaFree(expert_counts);
        if (expert_offsets) cudaFree(expert_offsets);
        if (write_cursors) cudaFree(write_cursors);
        if (sorted_assignment_ids) cudaFree(sorted_assignment_ids);
        if (grouped_tokens) cudaFree(grouped_tokens);
        if (grouped_weights) cudaFree(grouped_weights);
        if (grouped_hidden) cudaFree(grouped_hidden);
        if (grouped_outputs) cudaFree(grouped_outputs);
    }
};

}  // namespace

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
    if (num_tokens < 0 || num_experts <= 0 || num_experts > 1024 ||
        input_dim <= 0 || hidden_dim <= 0 || top_k <= 0 || top_k > num_experts) {
        return cudaErrorInvalidValue;
    }

    if (num_tokens == 0) {
        return cudaSuccess;
    }

    if (!input_tokens || !router_logits || !expert_w1 || !expert_b1 ||
        !expert_w2 || !expert_b2 || !output) {
        return cudaErrorInvalidValue;
    }

    const size_t num_assignments =
        static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k);

    MoEWorkspace ws;
    cudaError_t err = cudaSuccess;

    auto alloc = [&](auto** ptr, size_t count) -> cudaError_t {
        return cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(**ptr));
    };

    if ((err = alloc(&ws.topk_indices, num_assignments)) != cudaSuccess) return err;
    if ((err = alloc(&ws.topk_weights, num_assignments)) != cudaSuccess) return err;
    if ((err = alloc(&ws.expert_counts, static_cast<size_t>(num_experts))) != cudaSuccess) return err;
    if ((err = alloc(&ws.expert_offsets, static_cast<size_t>(num_experts + 1))) != cudaSuccess) return err;
    if ((err = alloc(&ws.write_cursors, static_cast<size_t>(num_experts))) != cudaSuccess) return err;
    if ((err = alloc(&ws.sorted_assignment_ids, num_assignments)) != cudaSuccess) return err;
    if ((err = alloc(&ws.grouped_tokens, num_assignments * static_cast<size_t>(input_dim))) != cudaSuccess) return err;
    if ((err = alloc(&ws.grouped_weights, num_assignments)) != cudaSuccess) return err;
    if ((err = alloc(&ws.grouped_hidden, num_assignments * static_cast<size_t>(hidden_dim))) != cudaSuccess) return err;
    if ((err = alloc(&ws.grouped_outputs, num_assignments * static_cast<size_t>(input_dim))) != cudaSuccess) return err;

    const int assignments_int = static_cast<int>(num_assignments);

    err = launch_topk_routing(
        router_logits,
        ws.topk_indices,
        ws.topk_weights,
        num_tokens,
        num_experts,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_expert_count(
        ws.topk_indices,
        ws.expert_counts,
        assignments_int,
        num_experts,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_expert_prefix_sum(
        ws.expert_counts,
        ws.expert_offsets,
        num_experts,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_token_permutation(
        ws.topk_indices,
        ws.expert_offsets,
        ws.write_cursors,
        ws.sorted_assignment_ids,
        assignments_int,
        num_experts,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_token_gather(
        input_tokens,
        ws.sorted_assignment_ids,
        ws.topk_weights,
        ws.grouped_tokens,
        ws.grouped_weights,
        assignments_int,
        input_dim,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_expert_gemm1(
        ws.grouped_tokens,
        ws.sorted_assignment_ids,
        ws.topk_indices,
        expert_w1,
        ws.grouped_hidden,
        assignments_int,
        num_tokens,
        input_dim,
        hidden_dim,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_bias_gelu(
        ws.grouped_hidden,
        ws.sorted_assignment_ids,
        ws.topk_indices,
        expert_b1,
        assignments_int,
        hidden_dim,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_expert_gemm2(
        ws.grouped_hidden,
        ws.sorted_assignment_ids,
        ws.topk_indices,
        expert_w2,
        ws.grouped_outputs,
        assignments_int,
        hidden_dim,
        input_dim,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    err = launch_output_combine(
        ws.grouped_outputs,
        ws.sorted_assignment_ids,
        ws.topk_indices,
        ws.topk_weights,
        expert_b2,
        output,
        assignments_int,
        num_tokens,
        input_dim,
        top_k,
        stream
    );
    if (err != cudaSuccess) return err;

    // Wait for stream completion before releasing temporary workspace buffers.
    return cudaStreamSynchronize(stream);
}
