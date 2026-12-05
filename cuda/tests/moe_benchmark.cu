#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "moe/topk.h"

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

namespace {

constexpr int kNumStages = 8;
const char* kStageNames[kNumStages] = {
    "1. Top-K routing",
    "2. Expert counting",
    "3. Prefix sum",
    "4. Token permutation",
    "5. Token gathering",
    "6. Tiled GEMM1+GELU",
    "7. Tiled GEMM2",
    "8. Output combine",
};

enum class RoutingDist {
    Uniform,
    Zipf,
    Collapsed,
};

const char* dist_name(RoutingDist dist) {
    switch (dist) {
        case RoutingDist::Uniform: return "uniform";
        case RoutingDist::Zipf: return "zipf";
        case RoutingDist::Collapsed: return "collapsed";
    }
    return "unknown";
}

struct Stats {
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double p95_ms = 0.0;
};

Stats summarize(std::vector<float> samples) {
    Stats s;
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean_ms = sum / static_cast<double>(samples.size());
    s.min_ms = samples.front();
    size_t p95_idx = static_cast<size_t>(
        std::ceil(0.95 * static_cast<double>(samples.size()))
    );
    if (p95_idx > 0) --p95_idx;
    if (p95_idx >= samples.size()) p95_idx = samples.size() - 1;
    s.p95_ms = samples[p95_idx];
    return s;
}

template <typename T>
struct DeviceArray {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceArray(size_t n) : count(n) {
        if (n > 0) {
            CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        }
    }

    ~DeviceArray() {
        if (ptr) cudaFree(ptr);
    }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    void upload(const std::vector<T>& host) {
        if (count > 0) {
            CUDA_CHECK(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
};

void fill_deterministic(std::vector<float>& buf, unsigned int seed) {
    unsigned int state = seed;
    for (float& v : buf) {
        state = state * 1664525u + 1013904223u;
        float unit = static_cast<float>(state & 0xFFFFu) / 65535.0f;
        v = (unit * 2.0f - 1.0f) * 0.5f;
    }
}

void fill_router_logits(
    std::vector<float>& logits,
    int num_tokens,
    int num_experts,
    int top_k,
    RoutingDist dist
) {
    for (int t = 0; t < num_tokens; ++t) {
        for (int e = 0; e < num_experts; ++e) {
            float val = 0.0f;
            if (dist == RoutingDist::Uniform) {
                // Rotate top-k experts evenly across tokens.
                int shifted = (e - (t % num_experts) + num_experts) % num_experts;
                val = (shifted < top_k) ? (5.0f - 0.1f * shifted) : (-1.0f - 0.05f * shifted);
            } else if (dist == RoutingDist::Zipf) {
                // Strongly favor lower-index experts (80/20 style skew).
                val = 6.0f / static_cast<float>(e + 1);
                // Small per-token perturbation among top experts.
                if (e < 3) {
                    val += 0.25f * static_cast<float>((t + e) % 3);
                }
            } else {
                // Collapsed: every token routes to experts 0..top_k-1.
                val = (e < top_k) ? (10.0f - 0.1f * e) : -5.0f;
            }
            logits[t * num_experts + e] = val;
        }
    }
}

struct BenchConfig {
    int num_tokens = 256;
    int num_experts = 8;
    int input_dim = 512;
    int hidden_dim = 1024;
    int top_k = 2;
    int warmup = 15;
    int iters = 50;
    RoutingDist dist = RoutingDist::Uniform;
};

void run_benchmark(const BenchConfig& cfg, bool print_stage_table) {
    const int N = cfg.num_tokens;
    const int E = cfg.num_experts;
    const int D = cfg.input_dim;
    const int H = cfg.hidden_dim;
    const int K = cfg.top_k;
    const int M = N * K;

    std::vector<float> h_input(static_cast<size_t>(N) * D);
    std::vector<float> h_logits(static_cast<size_t>(N) * E);
    std::vector<float> h_w1(static_cast<size_t>(E) * D * H);
    std::vector<float> h_b1(static_cast<size_t>(E) * H);
    std::vector<float> h_w2(static_cast<size_t>(E) * H * D);
    std::vector<float> h_b2(static_cast<size_t>(E) * D);

    fill_deterministic(h_input, 101u);
    fill_router_logits(h_logits, N, E, K, cfg.dist);
    fill_deterministic(h_w1, 202u);
    fill_deterministic(h_b1, 303u);
    fill_deterministic(h_w2, 404u);
    fill_deterministic(h_b2, 505u);

    DeviceArray<float> d_input(h_input.size());
    DeviceArray<float> d_logits(h_logits.size());
    DeviceArray<float> d_w1(h_w1.size());
    DeviceArray<float> d_b1(h_b1.size());
    DeviceArray<float> d_w2(h_w2.size());
    DeviceArray<float> d_b2(h_b2.size());
    DeviceArray<float> d_output(static_cast<size_t>(N) * D);

    d_input.upload(h_input);
    d_logits.upload(h_logits);
    d_w1.upload(h_w1);
    d_b1.upload(h_b1);
    d_w2.upload(h_w2);
    d_b2.upload(h_b2);

    // Reusable workspace for steady-state GPU timing.
    MoEWorkspace ws;
    CUDA_CHECK(init_moe_workspace(&ws, N, E, D, H, K));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    cudaEvent_t events[kNumStages + 1];
    for (int i = 0; i <= kNumStages; ++i) {
        CUDA_CHECK(cudaEventCreate(&events[i]));
    }

    auto run_pipeline = [&](bool record_events) {
        if (record_events) CUDA_CHECK(cudaEventRecord(events[0], stream));
        CUDA_CHECK(launch_topk_routing(d_logits.ptr, ws.topk_indices, ws.topk_weights, N, E, K, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[1], stream));
        CUDA_CHECK(launch_expert_count(ws.topk_indices, ws.expert_counts, M, E, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[2], stream));
        CUDA_CHECK(launch_expert_prefix_sum(ws.expert_counts, ws.expert_offsets, E, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[3], stream));
        CUDA_CHECK(launch_token_permutation(ws.topk_indices, ws.expert_offsets, ws.write_cursors, ws.sorted_assignment_ids, M, E, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[4], stream));
        CUDA_CHECK(launch_token_gather(d_input.ptr, ws.sorted_assignment_ids, ws.topk_weights, ws.grouped_tokens, ws.grouped_weights, M, D, K, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[5], stream));
        CUDA_CHECK(launch_grouped_gemm1_bias_gelu(ws.grouped_tokens, ws.expert_offsets, d_w1.ptr, d_b1.ptr, ws.grouped_hidden, M, E, D, H, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[6], stream));
        CUDA_CHECK(launch_grouped_gemm2(ws.grouped_hidden, ws.expert_offsets, d_w2.ptr, ws.grouped_outputs, M, E, H, D, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[7], stream));
        CUDA_CHECK(launch_output_combine(ws.grouped_outputs, ws.sorted_assignment_ids, ws.topk_indices, ws.topk_weights, d_b2.ptr, d_output.ptr, M, N, D, K, stream));
        if (record_events) CUDA_CHECK(cudaEventRecord(events[8], stream));
    };

    // Warmup
    for (int w = 0; w < cfg.warmup; ++w) {
        run_pipeline(false);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::vector<float>> stage_samples(kNumStages, std::vector<float>(cfg.iters));
    std::vector<float> total_samples(cfg.iters);

    auto wall_start = std::chrono::steady_clock::now();
    for (int it = 0; it < cfg.iters; ++it) {
        run_pipeline(true);
        CUDA_CHECK(cudaEventSynchronize(events[kNumStages]));

        CUDA_CHECK(cudaEventElapsedTime(&total_samples[it], events[0], events[kNumStages]));
        for (int s = 0; s < kNumStages; ++s) {
            CUDA_CHECK(cudaEventElapsedTime(&stage_samples[s][it], events[s], events[s + 1]));
        }
    }
    auto wall_end = std::chrono::steady_clock::now();
    double wall_mean_ms =
        std::chrono::duration<double, std::milli>(wall_end - wall_start).count() /
        static_cast<double>(cfg.iters);

    // Measure launch_moe_forward_with_workspace directly.
    std::vector<float> ws_samples(cfg.iters);
    for (int it = 0; it < cfg.iters; ++it) {
        CUDA_CHECK(cudaEventRecord(events[0], stream));
        CUDA_CHECK(launch_moe_forward_with_workspace(
            d_input.ptr, d_logits.ptr, d_w1.ptr, d_b1.ptr, d_w2.ptr, d_b2.ptr, d_output.ptr,
            N, E, D, H, K, &ws, stream
        ));
        CUDA_CHECK(cudaEventRecord(events[1], stream));
        CUDA_CHECK(cudaEventSynchronize(events[1]));
        CUDA_CHECK(cudaEventElapsedTime(&ws_samples[it], events[0], events[1]));
    }

    // Also measure launch_moe_forward (includes per-call cudaMalloc/cudaFree).
    const int alloc_iters = std::min(cfg.iters, 15);
    std::vector<float> e2e_alloc_samples(alloc_iters);
    for (int it = 0; it < alloc_iters; ++it) {
        CUDA_CHECK(cudaEventRecord(events[0], stream));
        CUDA_CHECK(launch_moe_forward(
            d_input.ptr, d_logits.ptr, d_w1.ptr, d_b1.ptr, d_w2.ptr, d_b2.ptr, d_output.ptr,
            N, E, D, H, K, stream
        ));
        CUDA_CHECK(cudaEventRecord(events[1], stream));
        CUDA_CHECK(cudaEventSynchronize(events[1]));
        CUDA_CHECK(cudaEventElapsedTime(&e2e_alloc_samples[it], events[0], events[1]));
    }

    Stats total_stats = summarize(total_samples);
    Stats ws_stats = summarize(ws_samples);
    Stats alloc_stats = summarize(e2e_alloc_samples);

    double tokens_per_sec = static_cast<double>(N) / (ws_stats.mean_ms / 1000.0);
    double us_per_token = (ws_stats.mean_ms * 1000.0) / static_cast<double>(N);
    double alloc_tokens_per_sec = static_cast<double>(N) / (alloc_stats.mean_ms / 1000.0);
    double alloc_overhead_ms = std::max(0.0, alloc_stats.mean_ms - ws_stats.mean_ms);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n====================================================================\n";
    std::cout << "Config: tokens=" << N << " experts=" << E << " top_k=" << K
              << " input_dim=" << D << " hidden_dim=" << H
              << " dist=" << dist_name(cfg.dist)
              << " (iters=" << cfg.iters << ")\n";
    std::cout << "--------------------------------------------------------------------\n";
    std::cout << "launch_moe_forward_with_workspace: mean=" << ws_stats.mean_ms
              << " ms | min=" << ws_stats.min_ms
              << " ms | p95=" << ws_stats.p95_ms << " ms\n";
    std::cout << "Stage-instrumented GPU sum:        mean=" << total_stats.mean_ms << " ms\n";
    std::cout << "Host wall-clock per iter:          mean=" << wall_mean_ms << " ms\n";
    std::cout << "Throughput (with workspace):       " << std::setprecision(1) << tokens_per_sec
              << " tokens/sec (" << std::setprecision(2) << us_per_token << " us/token)\n";
    std::cout << std::setprecision(4);
    std::cout << "launch_moe_forward (with alloc):   mean=" << alloc_stats.mean_ms
              << " ms | alloc overhead=" << alloc_overhead_ms << " ms | "
              << std::setprecision(1) << alloc_tokens_per_sec << " tokens/sec\n";

    if (print_stage_table) {
        std::cout << "--------------------------------------------------------------------\n";
        std::cout << std::left << std::setw(24) << "Stage"
                  << std::right << std::setw(12) << "Mean (ms)"
                  << std::setw(12) << "Min (ms)"
                  << std::setw(12) << "P95 (ms)"
                  << std::setw(10) << "Share (%)" << "\n";
        std::cout << "--------------------------------------------------------------------\n";
        for (int s = 0; s < kNumStages; ++s) {
            Stats st = summarize(stage_samples[s]);
            double share = (total_stats.mean_ms > 0.0)
                ? (100.0 * st.mean_ms / total_stats.mean_ms)
                : 0.0;
            std::cout << std::left << std::setw(24) << kStageNames[s]
                      << std::right << std::fixed << std::setprecision(4)
                      << std::setw(12) << st.mean_ms
                      << std::setw(12) << st.min_ms
                      << std::setw(12) << st.p95_ms
                      << std::setprecision(2) << std::setw(9) << share << "%\n";
        }
    }

    for (int i = 0; i <= kNumStages; ++i) {
        CUDA_CHECK(cudaEventDestroy(events[i]));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    free_moe_workspace(&ws);
}

RoutingDist parse_dist(const char* s) {
    if (std::strcmp(s, "uniform") == 0) return RoutingDist::Uniform;
    if (std::strcmp(s, "zipf") == 0) return RoutingDist::Zipf;
    if (std::strcmp(s, "collapsed") == 0) return RoutingDist::Collapsed;
    std::cerr << "Unknown dist: " << s << " (expected uniform|zipf|collapsed)\n";
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));

    std::cout << "GPU: " << props.name
              << " | SMs: " << props.multiProcessorCount
              << " | Global Mem: " << (props.totalGlobalMem / (1024 * 1024)) << " MB"
              << " | CC: " << props.major << "." << props.minor << "\n";

    if (argc > 1) {
        BenchConfig cfg;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) cfg.num_tokens = std::atoi(argv[++i]);
            else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) cfg.num_experts = std::atoi(argv[++i]);
            else if (std::strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.input_dim = std::atoi(argv[++i]);
            else if (std::strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) cfg.hidden_dim = std::atoi(argv[++i]);
            else if (std::strcmp(argv[i], "--topk") == 0 && i + 1 < argc) cfg.top_k = std::atoi(argv[++i]);
            else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.iters = std::atoi(argv[++i]);
            else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) cfg.warmup = std::atoi(argv[++i]);
            else if (std::strcmp(argv[i], "--dist") == 0 && i + 1 < argc) cfg.dist = parse_dist(argv[++i]);
            else {
                std::cerr << "Usage: " << argv[0]
                          << " [--tokens N --experts E --dim D --hidden H --topk K --iters M --warmup W --dist uniform|zipf|collapsed]\n";
                return 1;
            }
        }
        run_benchmark(cfg, true);
        return 0;
    }

    // Default baseline suite:
    // 1. Batch-size sweep (uniform routing, reference dimensions D=512, H=1024, E=8, K=2)
    std::cout << "\n>>> SUITE 1: BATCH SIZE SWEEP (Uniform Routing, D=512, H=1024, E=8, K=2)\n";
    const int batch_sizes[] = {1, 16, 64, 256, 1024, 4096};
    for (int n : batch_sizes) {
        BenchConfig cfg;
        cfg.num_tokens = n;
        cfg.dist = RoutingDist::Uniform;
        cfg.iters = (n <= 256) ? 50 : 25;
        bool show_table = (n == 1 || n == 256 || n == 4096);
        run_benchmark(cfg, show_table);
    }

    // 2. Routing distribution sweep (N=1024)
    std::cout << "\n>>> SUITE 2: ROUTING DISTRIBUTION SWEEP (N=1024, D=512, H=1024, E=8, K=2)\n";
    const RoutingDist dists[] = {RoutingDist::Uniform, RoutingDist::Zipf, RoutingDist::Collapsed};
    for (RoutingDist d : dists) {
        BenchConfig cfg;
        cfg.num_tokens = 1024;
        cfg.dist = d;
        cfg.iters = 25;
        run_benchmark(cfg, true);
    }

    return 0;
}
