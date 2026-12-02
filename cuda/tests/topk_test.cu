#include <iostream>
#include <vector>
#include <cmath>

#include <cuda_runtime.h>

#include "moe/topk.h"


#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA Error: "                       \
                      << cudaGetErrorString(err) << std::endl;\
            return 1;                                         \
        }                                                     \
    } while (0)


int main() {

    const int N = 4;
    const int E = 8;
    const int K = 2;

    const int assignments = N * K;


    // Input router logits
    std::vector<float> h_logits = {

        0.2, 0.8, 2.1, 0.4, 0.1, 1.5, 0.3, 0.6,

        1.2, 2.4, 0.5, 1.8, 0.2, 0.4, 0.7, 0.1,

        0.3, 0.6, 1.9, 0.2, 0.1, 0.4, 2.5, 0.8,

        2.3, 0.4, 0.1, 0.5, 0.2, 1.8, 0.3, 0.7

    };


    // Expected expert counts
    std::vector<int> expected_counts = {
        1, 1, 2, 1, 0, 2, 1, 0
    };


    // GPU pointers
    float* d_logits = nullptr;

    int* d_topk_indices = nullptr;

    float* d_topk_weights = nullptr;

    int* d_expert_counts = nullptr;


    // Allocate GPU memory
    CUDA_CHECK(cudaMalloc(
        &d_logits,
        N * E * sizeof(float)
    ));

    CUDA_CHECK(cudaMalloc(
        &d_topk_indices,
        assignments * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        &d_topk_weights,
        assignments * sizeof(float)
    ));

    CUDA_CHECK(cudaMalloc(
        &d_expert_counts,
        E * sizeof(int)
    ));


    // Copy logits to GPU
    CUDA_CHECK(cudaMemcpy(
        d_logits,
        h_logits.data(),
        N * E * sizeof(float),
        cudaMemcpyHostToDevice
    ));


    // Kernel 1: Top-K routing
    CUDA_CHECK(launch_topk_routing(
        d_logits,
        d_topk_indices,
        d_topk_weights,
        N,
        E,
        K
    ));


    // Kernel 2: Expert counting
    CUDA_CHECK(launch_expert_count(
        d_topk_indices,
        d_expert_counts,
        assignments,
        E
    ));


    // Wait for GPU execution
    CUDA_CHECK(cudaDeviceSynchronize());


    // Copy results back
    std::vector<int> h_indices(assignments);

    std::vector<float> h_weights(assignments);

    std::vector<int> h_counts(E);


    CUDA_CHECK(cudaMemcpy(
        h_indices.data(),
        d_topk_indices,
        assignments * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        h_weights.data(),
        d_topk_weights,
        assignments * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        h_counts.data(),
        d_expert_counts,
        E * sizeof(int),
        cudaMemcpyDeviceToHost
    ));


    // Display routing results
    std::cout << "\nTOP-K ROUTING RESULTS\n";

    for (int token = 0; token < N; token++) {

        std::cout << "Token " << token << ": ";

        for (int j = 0; j < K; j++) {

            int idx = token * K + j;

            std::cout << "Expert "
                      << h_indices[idx]
                      << " (weight: "
                      << h_weights[idx]
                      << ") ";
        }

        std::cout << std::endl;
    }


    // Display expert counts
    std::cout << "\nEXPERT COUNTS\n";

    bool passed = true;

    for (int expert = 0; expert < E; expert++) {

        std::cout << "Expert "
                  << expert
                  << ": "
                  << h_counts[expert]
                  << std::endl;

        if (h_counts[expert] != expected_counts[expert]) {
            passed = false;
        }
    }


    std::cout << "\nRESULT: "
              << (passed ? "PASSED" : "FAILED")
              << std::endl;


    // Release GPU memory
    cudaFree(d_logits);

    cudaFree(d_topk_indices);

    cudaFree(d_topk_weights);

    cudaFree(d_expert_counts);


    return passed ? 0 : 1;
}