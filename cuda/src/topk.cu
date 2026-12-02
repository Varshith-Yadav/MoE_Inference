#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

#define MAX_TOPK 8

__global__ void topk_routing_kernel(const float* logits, int* topk_indices, float* topk_weights, int num_tokens, int num_experts, int k){
    int tokenid = blockDim.x * blockIdx.x + threadIdx.x;

    if(tokenid >= num_tokens){
        return;
    }

    if(k <= 0 || k>MAX_TOPK || k>num_experts){
        return;
    }

    const float* token_logits = logits + tokenid * num_experts;

    float best_values[MAX_TOPK];
    int best_indices[MAX_TOPK];

    // initialize top-k condidates
    for(int i =0; i<k ; i++){
        best_values[i] = -FLT_MAX;
        best_indices[i] = -1;
    }

    // find topk logits 

    for(int expert = 0; expert<num_experts; expert++){

        float value = token_logits[expert];
        for(int j = 0; j < k; j++){
            bool better = value > best_values[j] || (value == best_values[j] && expert < best_indices[j]);
            if(better){
                // shift existing candidates

                for(int shift = k -1; shift>j ; shift--){
                    best_values[shift] = best_values[shift - 1];
                    best_indices[shift] = best_indices[shift - 1];
                }

                best_values[j] = value;
                best_indices[j] = expert;

                break;
            }
        }

    }
    // find maximum selected logit
    float max_value = best_values[0];

    // compute exponential values
    float exp_values[MAX_TOPK];
    float denominator = 0.0f;

    for(int i =0; i<k ; i++){
        exp_values[i] = expf(best_values[i] - max_value);
        denominator += exp_values[i];
    }
    // store results
    for(int i = 0; i < k; i++){
        int output_idx = tokenid * k + i;
        topk_indices[output_idx] = best_indices[i];
        topk_weights[output_idx] = exp_values[i] / denominator;
    }
}


cudaError_t launch_topk_routing(const float* logits, int* topk_indices, float* topk_weights, int num_tokens, int num_experts, int k, cudaStream_t stream){
    if (num_tokens < 0 || num_experts <= 0 || k <= 0 || k > MAX_TOPK || k > num_experts){
        return cudaErrorInvalidValue;
    }
    if (num_tokens == 0){
        return cudaSuccess;
    }
    int threads = 256;
    int blocks = (num_tokens + threads - 1) / threads;
    topk_routing_kernel<<<blocks, threads, 0, stream>>>(logits, topk_indices, topk_weights, num_tokens, num_experts, k);
    return cudaGetLastError();
}