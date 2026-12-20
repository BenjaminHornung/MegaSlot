#include "nemochonk_decensor.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_moe_pool.cuh"
#include "nemochonk_mxfp4_cpu.hpp"
#include "nemochonk_q4_trunk.cuh"
#include "nemochonk_quant.cuh"
#include "pure_lru.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace {

void chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA/HIP ERR] %s: %d (%s)\n",
                     what, static_cast<int>(err), cudaGetErrorString(err));
        std::exit(1);
    }
}

uint8_t pack_e2m1_pair(uint8_t lo, uint8_t hi) {
    return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

void fill_mxfp4_expert(
    std::vector<uint8_t>& w1_q,
    std::vector<uint8_t>& w1_s,
    std::vector<uint8_t>& w2_q,
    std::vector<uint8_t>& w2_s,
    int L,
    int FF,
    int seed,
    bool force_85pct_zero_relu2)
{
    const int ng_l = L / 32;
    const int ng_ff = FF / 32;
    w1_q.resize(static_cast<size_t>(FF) * (L / 2));
    w1_s.resize(static_cast<size_t>(FF) * ng_l);
    w2_q.resize(static_cast<size_t>(L) * (FF / 2));
    w2_s.resize(static_cast<size_t>(L) * ng_ff);

    // 85% of W1 rows strictly negative when paired with positive x -> 0.0f after ClampedReLU2
    const int active_rows = force_85pct_zero_relu2 ? (FF * 15) / 100 : FF;
    for (int j = 0; j < FF; ++j) {
        for (int g = 0; g < ng_l; ++g) {
            w1_s[static_cast<size_t>(j) * ng_l + g] = static_cast<uint8_t>(126 + ((seed + j + g) & 1));
        }
        const bool neg = force_85pct_zero_relu2 && (j >= active_rows);
        for (int i = 0; i < L / 2; ++i) {
            const uint8_t lo = neg ? static_cast<uint8_t>(9 + ((seed + j + i) % 6))
                                   : static_cast<uint8_t>(1 + ((seed + j + i) % 6));
            const uint8_t hi = neg ? static_cast<uint8_t>(9 + ((seed + j + i * 3) % 6))
                                   : static_cast<uint8_t>(1 + ((seed + j + i * 3) % 6));
            w1_q[static_cast<size_t>(j) * (L / 2) + i] = pack_e2m1_pair(lo, hi);
        }
    }

    for (int d = 0; d < L; ++d) {
        for (int g = 0; g < ng_ff; ++g) {
            w2_s[static_cast<size_t>(d) * ng_ff + g] = static_cast<uint8_t>(125 + ((seed + d + g) & 3));
        }
        for (int i = 0; i < FF / 2; ++i) {
            const uint8_t lo = static_cast<uint8_t>((seed * 3 + d * 5 + i) & 15);
            const uint8_t hi = static_cast<uint8_t>((seed * 7 + d * 11 + i * 3) & 15);
            w2_q[static_cast<size_t>(d) * (FF / 2) + i] = pack_e2m1_pair(lo, hi);
        }
    }
}

template <typename Fn>
double bench_gpu_ms(int warmup, int iters, cudaStream_t stream, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn(i);
    }
    chk(cudaStreamSynchronize(stream), "warmup sync");

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    chk(cudaEventCreate(&ev_start), "event create start");
    chk(cudaEventCreate(&ev_stop), "event create stop");
    chk(cudaEventRecord(ev_start, stream), "event record start");
    for (int i = 0; i < iters; ++i) {
        fn(i);
    }
    chk(cudaEventRecord(ev_stop, stream), "event record stop");
    chk(cudaEventSynchronize(ev_stop), "event synchronize stop");

    float ms = 0.0f;
    chk(cudaEventElapsedTime(&ms, ev_start, ev_stop), "event elapsed time");
    chk(cudaEventDestroy(ev_start), "event destroy start");
    chk(cudaEventDestroy(ev_stop), "event destroy stop");
    return static_cast<double>(ms) / static_cast<double>(iters);
}

template <typename Fn>
double bench_cpu_ms(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn(i);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn(i);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return (us / 1000.0) / static_cast<double>(iters);
}

// Persistent 12-thread CPU MoE pool matching NemoChonkMoePool's 2-phase row-tiled dispatch
struct CpuMoeBenchPool {
    static constexpr int kNumThreads = 12;

    struct Job {
        int mode = 0; // 1 = W1 tile, 2 = W2 rows, 3 = M=4 batch
        int num_experts = 0;
        int L = 0;
        int FF = 0;
        int M = 4;
        float clamp_scale = 16.0f;
        const float* x = nullptr;
        float* inter = nullptr;
        float* y = nullptr;
        const uint8_t* const* w1_q = nullptr;
        const uint8_t* const* w1_s = nullptr;
        const uint8_t* const* w2_q = nullptr;
        const uint8_t* const* w2_s = nullptr;
        const float* weights = nullptr;
        const float* batch_weights = nullptr;
    };

    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    Job job{};

    CpuMoeBenchPool() {
        workers.reserve(kNumThreads - 1);
        for (int w = 1; w < kNumThreads; ++w) {
            workers.emplace_back([this, w]() {
                uint64_t seen = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        int spins = 0;
                        while ((g = gen.load(std::memory_order_acquire)) == seen &&
                               !stop.load(std::memory_order_relaxed) && spins < 2000) {
                            ++spins;
                        }
                        if (g == seen) {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk, [&]() {
                                return gen.load(std::memory_order_acquire) != seen ||
                                       stop.load(std::memory_order_relaxed);
                            });
                            g = gen.load(std::memory_order_acquire);
                        }
                    }
                    if (stop.load(std::memory_order_relaxed)) break;
                    seen = g;
                    run_slice(w);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~CpuMoeBenchPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void run_slice(int w) const {
        const auto& jb = job;
        if (jb.mode == 1) {
            const int tot = jb.num_experts * jb.FF;
            const int r0 = (w * tot) / kNumThreads;
            const int r1 = ((w + 1) * tot) / kNumThreads;
            for (int idx = r0; idx < r1;) {
                const int e = idx / jb.FF;
                const int j0 = idx - e * jb.FF;
                const int j1 = std::min(jb.FF, j0 + (r1 - idx));
                hf::nemochonk::mxfp4_moe_w1_clamped_relu2_tile_cpu(
                    jb.w1_q[e], jb.w1_s[e], jb.x, jb.L, j0, j1,
                    jb.clamp_scale, jb.inter + static_cast<size_t>(e) * jb.FF);
                idx += (j1 - j0);
            }
        } else if (jb.mode == 2) {
            const int d0 = (w * jb.L) / kNumThreads;
            const int d1 = ((w + 1) * jb.L) / kNumThreads;
            hf::nemochonk::mxfp4_moe_w2_accum_rows_cpu(
                jb.w2_q, jb.w2_s, jb.weights, jb.inter,
                jb.num_experts, jb.y, d0, d1, jb.L, jb.FF);
        } else if (jb.mode == 3) {
            const int e0 = (w * jb.num_experts) / kNumThreads;
            const int e1 = ((w + 1) * jb.num_experts) / kNumThreads;
            for (int e = e0; e < e1; ++e) {
                hf::nemochonk::mxfp4_moe_expert_batch_cpu(
                    jb.w1_q[e], jb.w1_s[e], jb.w2_q[e], jb.w2_s[e],
                    jb.x, jb.batch_weights, jb.M, jb.L, jb.FF, jb.clamp_scale,
                    jb.y + static_cast<size_t>(w) * jb.M * jb.L);
            }
        }
    }

    void dispatch(int mode) {
        job.mode = mode;
        done.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        run_slice(0);
        while (done.load(std::memory_order_acquire) < kNumThreads - 1) {
        }
    }
};

struct BenchSummary {
    double lm_bf16_ms = 0.0;
    double lm_mxfp8_ms = 0.0;
    double lm_screen_ms = 0.0;
    double lm_nanospec_ms = 0.0;

    double moe_gpu_hit4_dense_ms = 0.0;
    double moe_gpu_hit4_sparse_ms = 0.0;
    double moe_gpu_hit10_dense_ms = 0.0;
    double moe_gpu_hit10_sparse_ms = 0.0;

    double moe_cpu_miss6_dense_ms = 0.0;
    double moe_cpu_miss6_sparse_ms = 0.0;
    double moe_cpu_miss3_dense_ms = 0.0;
    double moe_cpu_miss3_sparse_ms = 0.0;
    double moe_cpu_m4_per_tok_ms = 0.0;

    double gdp_layer_ms = 0.0;
    double gdp_32_ms = 0.0;
    double dsa_layer_ms = 0.0;
    double dsa_8_ms = 0.0;
    double pure_lru_us = 0.0;
    double statetier_quant_ms = 0.0;
    double statetier_dequant_ms = 0.0;
};

void bench_lm_head(BenchSummary& sum) {
    using namespace hf::nemochonk;
    constexpr int V = 262144;
    constexpr int H = 3072;
    constexpr int kNanoCap = 3072;
    constexpr int kTopK = 256;

    std::printf("\n=== [1] LM-Head (V=%d, H=%d, M=1) ===\n", V, H);

    // Deterministic synthetic BF16 weights on host (~1.50 GiB)
    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(V) * H);
    for (size_t i = 0; i < h_w_bf16.size(); ++i) {
        const uint32_t x = static_cast<uint32_t>(i) * 1664525u + 1013904223u;
        const float val = (static_cast<float>(x & 0xFFFu) / 2048.0f - 1.0f) * 0.5f;
        h_w_bf16[i] = nemochonk_f32_to_bf16_bits(val);
    }

    std::vector<float> h_x(H);
    for (int k = 0; k < H; ++k) {
        h_x[k] = std::sin(0.11f * k) * 0.8f;
    }

    uint16_t* d_w_bf16 = nullptr;
    uint8_t *d_w_fp8 = nullptr, *d_w_e8 = nullptr;
    float *d_x = nullptr, *d_scratch = nullptr;
    int32_t* d_out_tok = nullptr;

    const size_t bf16_bytes = static_cast<size_t>(V) * H * sizeof(uint16_t);
    const size_t fp8_bytes = static_cast<size_t>(V) * H;
    const size_t e8_bytes = static_cast<size_t>(V) * (H / 32);
    const size_t argmax_scratch_bytes = static_cast<size_t>(((V + 3) / 4) * 2) * sizeof(float);
    const size_t screen_scratch_bytes = nemochonk_lm_head_screen_scratch_bytes(V, H);
    const size_t scratch_bytes = std::max<size_t>({argmax_scratch_bytes, screen_scratch_bytes, 65536});

    chk(cudaMalloc(&d_w_bf16, bf16_bytes), "malloc lm bf16");
    chk(cudaMalloc(&d_w_fp8, fp8_bytes), "malloc lm fp8");
    chk(cudaMalloc(&d_w_e8, e8_bytes), "malloc lm e8");
    chk(cudaMalloc(&d_x, H * sizeof(float)), "malloc lm x");
    chk(cudaMalloc(&d_scratch, scratch_bytes), "malloc lm scratch");
    chk(cudaMalloc(&d_out_tok, sizeof(int32_t)), "malloc lm out");

    chk(cudaMemcpy(d_w_bf16, h_w_bf16.data(), bf16_bytes, cudaMemcpyHostToDevice), "h2d lm bf16");
    chk(cudaMemcpy(d_x, h_x.data(), H * sizeof(float), cudaMemcpyHostToDevice), "h2d lm x");
    launch_quantize_bf16_online_to_mxfp8(d_w_bf16, d_w_fp8, d_w_e8, V, H, nullptr);
    chk(cudaDeviceSynchronize(), "sync quant lm");

    NemoChonkLmHeadScreen screen{};
    if (!build_nemochonk_lm_head_screen(h_w_bf16.data(), V, H, screen, nullptr)) {
        std::fprintf(stderr, "build_nemochonk_lm_head_screen failed\n");
        std::exit(1);
    }

    NemoChonkMtpNanoSpec nanospec{};
    if (!build_nemochonk_mtp_nanospec(h_w_bf16.data(), V, H, nanospec, nullptr, kNanoCap, true)) {
        std::fprintf(stderr, "build_nemochonk_mtp_nanospec failed\n");
        std::exit(1);
    }
    std::vector<int64_t> seed_dyn(128);
    std::iota(seed_dyn.begin(), seed_dyn.end(), 10000);
    nanospec.ingest_tokens(seed_dyn.data(), static_cast<int>(seed_dyn.size()), nullptr);
    chk(cudaDeviceSynchronize(), "sync nanospec ingest");

    // Release 1.5 GiB host buffer once GPU/shadow structures are built
    std::vector<uint16_t>().swap(h_w_bf16);

    MatrixWeight exact_bf16{};
    exact_bf16.ptr = d_w_bf16;
    exact_bf16.ue8m0_scales = nullptr;
    exact_bf16.rows = V;
    exact_bf16.cols = H;
    exact_bf16.is_fp8 = false;

    sum.lm_bf16_ms = bench_gpu_ms(5, 20, nullptr, [&](int) {
        launch_bf16_gemv_argmax_f32(d_w_bf16, d_x, d_scratch, d_out_tok, V, H, nullptr);
    });
    sum.lm_mxfp8_ms = bench_gpu_ms(5, 20, nullptr, [&](int) {
        launch_mxfp8_gemv_argmax_f32(d_w_fp8, d_w_e8, d_x, d_scratch, d_out_tok, V, H, nullptr);
    });
    sum.lm_screen_ms = bench_gpu_ms(5, 20, nullptr, [&](int) {
        launch_nemochonk_lm_head_screen_argmax(
            screen, exact_bf16, d_x, d_scratch, d_out_tok, nullptr, kTopK);
    });
    sum.lm_nanospec_ms = bench_gpu_ms(5, 30, nullptr, [&](int) {
        launch_nemochonk_mtp_nanospec_argmax(d_x, nanospec, d_scratch, d_out_tok, nullptr);
    });

    const double bf16_mib = static_cast<double>(bf16_bytes) / (1024.0 * 1024.0);
    const double fp8_mib = static_cast<double>(fp8_bytes + e8_bytes) / (1024.0 * 1024.0);
    const double scr_mib = static_cast<double>(screen.gpu_vram_bytes()) / (1024.0 * 1024.0);
    const double nano_mib = static_cast<double>(nanospec.gpu_vram_bytes()) / (1024.0 * 1024.0);

    std::printf("  BF16 GEMV+Argmax            : %7.3f ms  (VRAM: %7.2f MiB, %6.1f GB/s)\n",
                sum.lm_bf16_ms, bf16_mib, (static_cast<double>(bf16_bytes) / 1e9) / (sum.lm_bf16_ms / 1e3));
    std::printf("  MXFP8 GEMV+Argmax           : %7.3f ms  (VRAM: %7.2f MiB, %6.1f GB/s)\n",
                sum.lm_mxfp8_ms, fp8_mib, (static_cast<double>(fp8_bytes + e8_bytes) / 1e9) / (sum.lm_mxfp8_ms / 1e3));
    std::printf("  OPT-GEMM-04 Screen Top-%-3d  : %7.3f ms  (Screen VRAM: %6.2f MiB, %.2fx vs BF16)\n",
                kTopK, sum.lm_screen_ms, scr_mib, sum.lm_bf16_ms / sum.lm_screen_ms);
    std::printf("  NanoSpec INT8 (cap=%d)    : %7.3f ms  (VRAM: %7.2f MiB, %.2fx vs BF16)\n",
                kNanoCap, sum.lm_nanospec_ms, nano_mib, sum.lm_bf16_ms / sum.lm_nanospec_ms);

    nanospec.release();
    screen.release();
    chk(cudaFree(d_w_bf16), "free");
    chk(cudaFree(d_w_fp8), "free");
    chk(cudaFree(d_w_e8), "free");
    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_scratch), "free");
    chk(cudaFree(d_out_tok), "free");
}

void bench_moe_tier0_gpu(BenchSummary& sum) {
    using namespace hf::nemochonk;
    constexpr int L = 768;
    constexpr int FF = 4096;
    constexpr int kPoolExperts = 128; // ~427 MiB to defeat 96 MiB Infinity Cache reuse
    constexpr int kNumSets = 12;
    constexpr int kMaxK = 10;
    constexpr float kClampScale = 16.0f;

    std::printf("\n=== [2] MoE Tier-0 GPU Hits (L=%d, FF=%d, pool=%d experts) ===\n",
                L, FF, kPoolExperts);

    // Build dense (0% sparse) and 85%-sparse expert pools on GPU
    auto run_sparsity_mode = [&](bool sparse_85, double& out_k4_ms, double& out_k10_ms) {
        std::vector<uint8_t*> dw1q(kPoolExperts), dw1s(kPoolExperts), dw2q(kPoolExperts), dw2s(kPoolExperts);
        std::vector<uint8_t> hw1q, hw1s, hw2q, hw2s;
        for (int e = 0; e < kPoolExperts; ++e) {
            fill_mxfp4_expert(hw1q, hw1s, hw2q, hw2s, L, FF, (sparse_85 ? 1000 : 200) + e, sparse_85);
            chk(cudaMalloc(&dw1q[e], hw1q.size()), "malloc w1q");
            chk(cudaMalloc(&dw1s[e], hw1s.size()), "malloc w1s");
            chk(cudaMalloc(&dw2q[e], hw2q.size()), "malloc w2q");
            chk(cudaMalloc(&dw2s[e], hw2s.size()), "malloc w2s");
            chk(cudaMemcpy(dw1q[e], hw1q.data(), hw1q.size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw1s[e], hw1s.data(), hw1s.size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2q[e], hw2q.data(), hw2q.size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2s[e], hw2s.data(), hw2s.size(), cudaMemcpyHostToDevice), "h2d");
        }

        std::vector<Mxfp4MoeM1Desc> h_descs(kNumSets);
        for (int s = 0; s < kNumSets; ++s) {
            for (int k = 0; k < kMaxK; ++k) {
                const int eid = (s * kMaxK + k) % kPoolExperts;
                h_descs[s].w1_q[k] = dw1q[eid];
                h_descs[s].w1_s[k] = dw1s[eid];
                h_descs[s].w2_q[k] = dw2q[eid];
                h_descs[s].w2_s[k] = dw2s[eid];
                h_descs[s].w[k] = 0.316f;
            }
        }

        Mxfp4MoeM1Desc* d_descs = nullptr;
        int32_t *d_k4 = nullptr, *d_k10 = nullptr;
        int8_t *d_xq = nullptr, *d_iq = nullptr;
        float *d_xs = nullptr, *d_inter = nullptr, *d_is = nullptr, *d_y = nullptr;

        chk(cudaMalloc(&d_descs, kNumSets * sizeof(Mxfp4MoeM1Desc)), "malloc descs");
        chk(cudaMalloc(&d_k4, sizeof(int32_t)), "malloc k4");
        chk(cudaMalloc(&d_k10, sizeof(int32_t)), "malloc k10");
        chk(cudaMalloc(&d_xq, L), "malloc xq");
        chk(cudaMalloc(&d_xs, (L / 32) * sizeof(float)), "malloc xs");
        chk(cudaMalloc(&d_inter, kMaxK * FF * sizeof(float)), "malloc inter");
        chk(cudaMalloc(&d_iq, kMaxK * FF), "malloc iq");
        chk(cudaMalloc(&d_is, kMaxK * (FF / 32) * sizeof(float)), "malloc is");
        chk(cudaMalloc(&d_y, L * sizeof(float)), "malloc y");

        chk(cudaMemcpy(d_descs, h_descs.data(), kNumSets * sizeof(Mxfp4MoeM1Desc), cudaMemcpyHostToDevice), "h2d descs");
        const int32_t v4 = 4, v10 = 10;
        chk(cudaMemcpy(d_k4, &v4, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d k4");
        chk(cudaMemcpy(d_k10, &v10, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d k10");

        std::vector<float> h_x(L, 0.5f);
        float* d_xf = nullptr;
        chk(cudaMalloc(&d_xf, L * sizeof(float)), "malloc xf");
        chk(cudaMemcpy(d_xf, h_x.data(), L * sizeof(float), cudaMemcpyHostToDevice), "h2d xf");
        launch_mxfp4_quant_act_int8(d_xf, d_xq, d_xs, 1, L, nullptr);
        chk(cudaFree(d_xf), "free xf");

        const float thresh = sparse_85 ? 1e-6f : 0.0f;
        out_k4_ms = bench_gpu_ms(5, 30, nullptr, [&](int it) {
            const Mxfp4MoeM1Desc* dp = d_descs + (it % kNumSets);
            launch_mxfp4_moe_w1_clamped_relu2_m1(dp, d_k4, d_xq, d_xs, d_inter, 4, L, FF, kClampScale, nullptr);
            launch_mxfp4_quant_act_int8_active(d_inter, d_iq, d_is, d_k4, 4, FF, nullptr);
            launch_mxfp4_moe_w2_accum_m1(dp, d_k4, d_iq, d_is, d_y, 4, L, FF, nullptr, false, thresh);
        });
        out_k10_ms = bench_gpu_ms(5, 30, nullptr, [&](int it) {
            const Mxfp4MoeM1Desc* dp = d_descs + (it % kNumSets);
            launch_mxfp4_moe_w1_clamped_relu2_m1(dp, d_k10, d_xq, d_xs, d_inter, 10, L, FF, kClampScale, nullptr);
            launch_mxfp4_quant_act_int8_active(d_inter, d_iq, d_is, d_k10, 10, FF, nullptr);
            launch_mxfp4_moe_w2_accum_m1(dp, d_k10, d_iq, d_is, d_y, 10, L, FF, nullptr, false, thresh);
        });

        for (int e = 0; e < kPoolExperts; ++e) {
            chk(cudaFree(dw1q[e]), "free");
            chk(cudaFree(dw1s[e]), "free");
            chk(cudaFree(dw2q[e]), "free");
            chk(cudaFree(dw2s[e]), "free");
        }
        chk(cudaFree(d_descs), "free");
        chk(cudaFree(d_k4), "free");
        chk(cudaFree(d_k10), "free");
        chk(cudaFree(d_xq), "free");
        chk(cudaFree(d_xs), "free");
        chk(cudaFree(d_inter), "free");
        chk(cudaFree(d_iq), "free");
        chk(cudaFree(d_is), "free");
        chk(cudaFree(d_y), "free");
    };

    run_sparsity_mode(false, sum.moe_gpu_hit4_dense_ms, sum.moe_gpu_hit10_dense_ms);
    run_sparsity_mode(true, sum.moe_gpu_hit4_sparse_ms, sum.moe_gpu_hit10_sparse_ms);

    std::printf("  hit_k=4  0%% sparsity        : %7.3f ms/layer\n", sum.moe_gpu_hit4_dense_ms);
    std::printf("  hit_k=4  85%% Zero-Skip      : %7.3f ms/layer  (%.2fx)\n",
                sum.moe_gpu_hit4_sparse_ms, sum.moe_gpu_hit4_dense_ms / sum.moe_gpu_hit4_sparse_ms);
    std::printf("  hit_k=10 0%% sparsity        : %7.3f ms/layer\n", sum.moe_gpu_hit10_dense_ms);
    std::printf("  hit_k=10 85%% Zero-Skip      : %7.3f ms/layer  (%.2fx)\n",
                sum.moe_gpu_hit10_sparse_ms, sum.moe_gpu_hit10_dense_ms / sum.moe_gpu_hit10_sparse_ms);
}

void bench_moe_tier1_cpu(BenchSummary& sum) {
    using namespace hf::nemochonk;
    constexpr int L = 768;
    constexpr int FF = 4096;
    constexpr int kPoolExperts = 32;
    constexpr int kM = 4;
    constexpr float kClampScale = 16.0f;

    std::printf("\n=== [3] MoE Tier-1 CPU AVX-512 Misses (L=%d, FF=%d, %d threads, avx512=%d) ===\n",
                L, FF, CpuMoeBenchPool::kNumThreads, has_avx512_mxfp4() ? 1 : 0);

    std::vector<std::vector<uint8_t>> w1q_dense(kPoolExperts), w1s_dense(kPoolExperts);
    std::vector<std::vector<uint8_t>> w2q_dense(kPoolExperts), w2s_dense(kPoolExperts);
    std::vector<std::vector<uint8_t>> w1q_sp(kPoolExperts), w1s_sp(kPoolExperts);
    std::vector<std::vector<uint8_t>> w2q_sp(kPoolExperts), w2s_sp(kPoolExperts);

    for (int e = 0; e < kPoolExperts; ++e) {
        fill_mxfp4_expert(w1q_dense[e], w1s_dense[e], w2q_dense[e], w2s_dense[e], L, FF, 2000 + e, false);
        fill_mxfp4_expert(w1q_sp[e], w1s_sp[e], w2q_sp[e], w2s_sp[e], L, FF, 3000 + e, true);
    }

    std::vector<float> h_x(kM * L, 0.5f);
    std::vector<float> h_inter(12 * FF, 0.0f);
    std::vector<float> h_y(CpuMoeBenchPool::kNumThreads * kM * L, 0.0f);
    std::vector<float> h_weights(12, 0.316f);
    std::vector<float> h_batch_w(kM, 0.316f);

    const uint8_t* ptr_w1q[12];
    const uint8_t* ptr_w1s[12];
    const uint8_t* ptr_w2q[12];
    const uint8_t* ptr_w2s[12];

    CpuMoeBenchPool pool;
    pool.job.L = L;
    pool.job.FF = FF;
    pool.job.M = kM;
    pool.job.clamp_scale = kClampScale;
    pool.job.x = h_x.data();
    pool.job.inter = h_inter.data();
    pool.job.y = h_y.data();
    pool.job.w1_q = ptr_w1q;
    pool.job.w1_s = ptr_w1s;
    pool.job.w2_q = ptr_w2q;
    pool.job.w2_s = ptr_w2s;
    pool.job.weights = h_weights.data();
    pool.job.batch_weights = h_batch_w.data();

    auto run_m1 = [&](int miss_k, bool sparse_85) {
        pool.job.num_experts = miss_k;
        return bench_cpu_ms(3, 15, [&](int it) {
            for (int i = 0; i < miss_k; ++i) {
                const int eid = (it * miss_k + i) % kPoolExperts;
                ptr_w1q[i] = sparse_85 ? w1q_sp[eid].data() : w1q_dense[eid].data();
                ptr_w1s[i] = sparse_85 ? w1s_sp[eid].data() : w1s_dense[eid].data();
                ptr_w2q[i] = sparse_85 ? w2q_sp[eid].data() : w2q_dense[eid].data();
                ptr_w2s[i] = sparse_85 ? w2s_sp[eid].data() : w2s_dense[eid].data();
            }
            pool.dispatch(1);
            pool.dispatch(2);
        });
    };

    sum.moe_cpu_miss6_dense_ms = run_m1(6, false);
    sum.moe_cpu_miss6_sparse_ms = run_m1(6, true);
    sum.moe_cpu_miss3_dense_ms = run_m1(3, false);
    sum.moe_cpu_miss3_sparse_ms = run_m1(3, true);

    // Batched M=4 MTP verify reuse across 12 experts (1 per thread) -> scaled per token & per miss_k=3/6
    pool.job.num_experts = 12;
    const double batch12_ms = bench_cpu_ms(2, 10, [&](int it) {
        for (int i = 0; i < 12; ++i) {
            const int eid = (it * 12 + i) % kPoolExperts;
            ptr_w1q[i] = w1q_sp[eid].data();
            ptr_w1s[i] = w1s_sp[eid].data();
            ptr_w2q[i] = w2q_sp[eid].data();
            ptr_w2s[i] = w2s_sp[eid].data();
        }
        pool.dispatch(3);
    });
    const double per_exp_m4_ms = batch12_ms / 12.0;
    sum.moe_cpu_m4_per_tok_ms = (per_exp_m4_ms * 3.0) / 4.0;

    std::printf("  miss_k=6 0%% sparsity        : %7.3f ms/layer\n", sum.moe_cpu_miss6_dense_ms);
    std::printf("  miss_k=6 85%% Zero-Skip      : %7.3f ms/layer  (%.2fx)\n",
                sum.moe_cpu_miss6_sparse_ms, sum.moe_cpu_miss6_dense_ms / sum.moe_cpu_miss6_sparse_ms);
    std::printf("  miss_k=3 (S2) 0%% sparsity   : %7.3f ms/layer\n", sum.moe_cpu_miss3_dense_ms);
    std::printf("  miss_k=3 (S2) 85%% Zero-Skip : %7.3f ms/layer  (%.2fx vs k=6 dense)\n",
                sum.moe_cpu_miss3_sparse_ms, sum.moe_cpu_miss6_dense_ms / sum.moe_cpu_miss3_sparse_ms);
    std::printf("  M=4 MTP verify (12 exp, 85%%): %7.3f ms total (%.3f ms/tok eq. at k=3)\n",
                batch12_ms, sum.moe_cpu_m4_per_tok_ms);
}

void bench_gdp_dsa_lru_statetier(BenchSummary& sum) {
    using namespace hf::nemochonk;
    std::printf("\n=== [4] GDP H3 + DSA Sparse MQA + PureLRU + STATETIER ===\n");

    // 4a. GDP H3 (32 layers x 24 x 128 x 64, M=1) + STATETIER (24 MiB -> 6.19 MiB)
    {
        constexpr int kLayers = 32;
        constexpr int M = 1, H_QK = 24, H_V = 24, DK = 128, DV = 64, R = 3, conv_k = 4;
        constexpr int C = H_QK * DK + H_QK * R * DK + H_V * R * DV;
        constexpr size_t kLayerStateElems = static_cast<size_t>(H_V) * DV * DK;
        constexpr size_t kTotalStateElems = static_cast<size_t>(kLayers) * kLayerStateElems;
        constexpr size_t kTotalScales = static_cast<size_t>(kLayers) * H_V * DK;

        float *d_qkv = nullptr, *d_cw = nullptr, *d_cst = nullptr;
        float *d_dec = nullptr, *d_braw = nullptr, *d_alog = nullptr, *d_dt = nullptr;
        float *d_g = nullptr, *d_beta = nullptr, *d_states = nullptr, *d_out = nullptr;
        float *d_z = nullptr, *d_onw = nullptr;
        int8_t* d_state_q = nullptr;
        float* d_state_sc = nullptr;

        chk(cudaMalloc(&d_qkv, C * sizeof(float)), "malloc gdp qkv");
        chk(cudaMalloc(&d_cw, C * conv_k * sizeof(float)), "malloc gdp cw");
        chk(cudaMalloc(&d_cst, static_cast<size_t>(kLayers) * C * (conv_k - 1) * sizeof(float)), "malloc gdp cst");
        chk(cudaMalloc(&d_dec, H_V * sizeof(float)), "malloc gdp dec");
        chk(cudaMalloc(&d_braw, H_V * R * sizeof(float)), "malloc gdp braw");
        chk(cudaMalloc(&d_alog, H_V * sizeof(float)), "malloc gdp alog");
        chk(cudaMalloc(&d_dt, H_V * sizeof(float)), "malloc gdp dt");
        chk(cudaMalloc(&d_g, H_V * sizeof(float)), "malloc gdp g");
        chk(cudaMalloc(&d_beta, H_V * R * sizeof(float)), "malloc gdp beta");
        chk(cudaMalloc(&d_states, kTotalStateElems * sizeof(float)), "malloc gdp 24MiB states");
        chk(cudaMalloc(&d_out, H_V * DV * sizeof(float)), "malloc gdp out");
        chk(cudaMalloc(&d_z, H_V * DV * sizeof(float)), "malloc gdp z");
        chk(cudaMalloc(&d_onw, H_V * DV * sizeof(float)), "malloc gdp onw");
        chk(cudaMalloc(&d_state_q, kTotalStateElems * sizeof(int8_t)), "malloc statetier q");
        chk(cudaMalloc(&d_state_sc, kTotalScales * sizeof(float)), "malloc statetier sc");

        chk(cudaMemset(d_qkv, 0, C * sizeof(float)), "memset");
        chk(cudaMemset(d_cw, 0, C * conv_k * sizeof(float)), "memset");
        chk(cudaMemset(d_cst, 0, static_cast<size_t>(kLayers) * C * (conv_k - 1) * sizeof(float)), "memset");
        chk(cudaMemset(d_dec, 0, H_V * sizeof(float)), "memset");
        chk(cudaMemset(d_braw, 0, H_V * R * sizeof(float)), "memset");
        chk(cudaMemset(d_alog, 0, H_V * sizeof(float)), "memset");
        chk(cudaMemset(d_dt, 0, H_V * sizeof(float)), "memset");
        chk(cudaMemset(d_states, 0, kTotalStateElems * sizeof(float)), "memset");
        chk(cudaMemset(d_z, 0, H_V * DV * sizeof(float)), "memset");
        chk(cudaMemset(d_onw, 0, H_V * DV * sizeof(float)), "memset");

        sum.gdp_32_ms = bench_gpu_ms(3, 20, nullptr, [&](int) {
            for (int l = 0; l < kLayers; ++l) {
                float* l_cst = d_cst + static_cast<size_t>(l) * C * (conv_k - 1);
                float* l_st = d_states + static_cast<size_t>(l) * kLayerStateElems;
                launch_gdp_conv1d_silu(d_qkv, d_cw, l_cst, M, C, conv_k, nullptr);
                launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g, d_beta, M, H_V, R, nullptr);
                launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, l_st, d_out, M, H_QK, H_V, DK, DV, R, nullptr);
                launch_gdp_mamba2_gate_and_norm(d_out, d_z, d_onw, M, H_V, DV, 1e-5f, nullptr);
            }
        });
        sum.gdp_layer_ms = sum.gdp_32_ms / kLayers;

        sum.statetier_quant_ms = bench_gpu_ms(5, 30, nullptr, [&](int) {
            launch_gdp_state_quant_vaxis_i8(d_states, d_state_q, d_state_sc, kLayers * H_V, DK, DV, nullptr);
        });
        sum.statetier_dequant_ms = bench_gpu_ms(5, 30, nullptr, [&](int) {
            launch_gdp_state_dequant_vaxis_i8(d_state_q, d_state_sc, d_states, kLayers * H_V, DK, DV, nullptr);
        });

        const double fp32_mib = static_cast<double>(kTotalStateElems * sizeof(float)) / (1024.0 * 1024.0);
        const double i8_mib = static_cast<double>(kTotalStateElems + kTotalScales * sizeof(float)) / (1024.0 * 1024.0);
        std::printf("  GDP H3 (32 x 24x128x64, M=1): %7.3f ms total (%6.3f ms/layer)\n",
                    sum.gdp_32_ms, sum.gdp_layer_ms);
        std::printf("  STATETIER Quant   (%.2f->%.2f MiB): %7.3f ms  (%.2fx footprint)\n",
                    fp32_mib, i8_mib, sum.statetier_quant_ms, fp32_mib / i8_mib);
        std::printf("  STATETIER Dequant (%.2f->%.2f MiB): %7.3f ms\n",
                    i8_mib, fp32_mib, sum.statetier_dequant_ms);

        chk(cudaFree(d_qkv), "free");
        chk(cudaFree(d_cw), "free");
        chk(cudaFree(d_cst), "free");
        chk(cudaFree(d_dec), "free");
        chk(cudaFree(d_braw), "free");
        chk(cudaFree(d_alog), "free");
        chk(cudaFree(d_dt), "free");
        chk(cudaFree(d_g), "free");
        chk(cudaFree(d_beta), "free");
        chk(cudaFree(d_states), "free");
        chk(cudaFree(d_out), "free");
        chk(cudaFree(d_z), "free");
        chk(cudaFree(d_onw), "free");
        chk(cudaFree(d_state_q), "free");
        chk(cudaFree(d_state_sc), "free");
    }

    // 4b. DSA Sparse MQA (16 Q, 1 KV, D=256, idx_d=128, seq=4096, topk=2048)
    {
        constexpr int past_len = 4095, M = 1, max_seq = 4096;
        constexpr int n_heads = 16, D = 256, idx_h = 4, idx_d = 128, topk = 2048;
        const size_t kv_bytes = static_cast<size_t>(max_seq) * dsa_kv_row_bytes(D);
        const size_t idx_bytes = static_cast<size_t>(max_seq) * dsa_idx_k_row_bytes(idx_d);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float> h_k(max_seq * D, 0.1f), h_v(max_seq * D, -0.1f), h_ik(max_seq * idx_d, 0.2f);
        std::vector<float> h_kw(idx_d, 1.0f), h_kb(idx_d, 0.0f);
        std::vector<float> h_q(n_heads * D, 0.3f), h_iq(idx_h * idx_d, 0.2f), h_iw(idx_h, 1.0f);

        float *d_k = nullptr, *d_v = nullptr, *d_ik = nullptr, *d_kw = nullptr, *d_kb = nullptr;
        float *d_q = nullptr, *d_iq = nullptr, *d_iw = nullptr, *d_iq_out = nullptr, *d_iws = nullptr;
        float *d_scores = nullptr, *d_out = nullptr;
        uint8_t *d_kv_cache = nullptr, *d_idx_cache = nullptr;
        int32_t *d_idx = nullptr, *d_cnt = nullptr;

        chk(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "malloc k");
        chk(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "malloc v");
        chk(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)), "malloc ik");
        chk(cudaMalloc(&d_kw, h_kw.size() * sizeof(float)), "malloc kw");
        chk(cudaMalloc(&d_kb, h_kb.size() * sizeof(float)), "malloc kb");
        chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q");
        chk(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)), "malloc iq");
        chk(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)), "malloc iw");
        chk(cudaMalloc(&d_iq_out, h_iq.size() * sizeof(float)), "malloc iq_out");
        chk(cudaMalloc(&d_iws, h_iw.size() * sizeof(float)), "malloc iws");
        chk(cudaMalloc(&d_scores, max_seq * sizeof(float)), "malloc scores");
        chk(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "malloc out");
        chk(cudaMalloc(&d_kv_cache, kv_bytes), "malloc kv_cache");
        chk(cudaMalloc(&d_idx_cache, idx_bytes), "malloc idx_cache");
        chk(cudaMalloc(&d_idx, topk * sizeof(int32_t)), "malloc idx");
        chk(cudaMalloc(&d_cnt, sizeof(int32_t)), "malloc cnt");

        chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        launch_dsa_kv_quant_store_fp8(d_k, d_v, d_kv_cache, 0, max_seq, max_seq, D, nullptr);
        launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache, 0, max_seq, max_seq, idx_d, nullptr);

        sum.dsa_layer_ms = bench_gpu_ms(5, 30, nullptr, [&](int) {
            launch_dsa_kv_quant_store_fp8(d_k, d_v, d_kv_cache, past_len, M, max_seq, D, nullptr);
            launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache, past_len, M, max_seq, idx_d, nullptr);
            launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq_out, d_iws, M, idx_h, idx_d, nullptr);
            launch_dsa_idx_score_topk(d_iq_out, d_iws, d_idx_cache, d_scores, d_idx, d_cnt, past_len, M, idx_h, idx_d, topk, nullptr);
            launch_dsa_sparse_mqa_fp8(d_q, d_kv_cache, d_idx, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, nullptr);
        });
        sum.dsa_8_ms = sum.dsa_layer_ms * 8.0;

        std::printf("  DSA Sparse MQA (16Q/1KV, seq=4096, topk=2048): %7.3f ms/layer (%6.3f ms x8)\n",
                    sum.dsa_layer_ms, sum.dsa_8_ms);

        chk(cudaFree(d_k), "free");
        chk(cudaFree(d_v), "free");
        chk(cudaFree(d_ik), "free");
        chk(cudaFree(d_kw), "free");
        chk(cudaFree(d_kb), "free");
        chk(cudaFree(d_q), "free");
        chk(cudaFree(d_iq), "free");
        chk(cudaFree(d_iw), "free");
        chk(cudaFree(d_iq_out), "free");
        chk(cudaFree(d_iws), "free");
        chk(cudaFree(d_scores), "free");
        chk(cudaFree(d_out), "free");
        chk(cudaFree(d_kv_cache), "free");
        chk(cudaFree(d_idx_cache), "free");
        chk(cudaFree(d_idx), "free");
        chk(cudaFree(d_cnt), "free");
    }

    // 4c. PureLRU (512 keys, 195 slots, K=10)
    {
        using namespace nefon::pure_lru;
        constexpr int num_keys = 512, num_slots = 195, K = 10;
        PureLRU* lru = nullptr;
        chk(create_lru(&lru, num_keys, num_slots), "create_lru bench");
        std::vector<int> seed_keys(num_slots);
        std::iota(seed_keys.begin(), seed_keys.end(), 0);
        chk(seed_lru(lru, seed_keys.data(), num_slots), "seed_lru bench");

        int *d_keys = nullptr, *d_count = nullptr, *d_slots = nullptr, *d_evicted = nullptr;
        bool* d_misses = nullptr;
        chk(cudaMalloc(&d_keys, K * sizeof(int)), "malloc keys");
        chk(cudaMalloc(&d_count, sizeof(int)), "malloc count");
        chk(cudaMalloc(&d_slots, K * sizeof(int)), "malloc slots");
        chk(cudaMalloc(&d_misses, K * sizeof(bool)), "malloc misses");
        chk(cudaMalloc(&d_evicted, K * sizeof(int)), "malloc evicted");

        // 4 hits + 6 misses pattern matching 95B Tier-0/Tier-1 split
        std::vector<int> h_keys = {0, 1, 2, 3, 200, 201, 202, 203, 204, 205};
        chk(cudaMemcpy(d_keys, h_keys.data(), K * sizeof(int), cudaMemcpyHostToDevice), "h2d keys");
        chk(cudaMemcpy(d_count, &K, sizeof(int), cudaMemcpyHostToDevice), "h2d count");

        const double lru_ms = bench_gpu_ms(10, 50, nullptr, [&](int) {
            chk(access_lru(lru, d_keys, d_count, K, d_slots, d_misses, d_evicted, nullptr), "access_lru bench");
        });
        sum.pure_lru_us = lru_ms * 1000.0;
        std::printf("  PureLRU (512 keys, 195 slots, K=10): %7.2f us/call (%6.3f ms x28)\n",
                    sum.pure_lru_us, lru_ms * 28.0);

        chk(destroy_lru(lru), "destroy_lru bench");
        chk(cudaFree(d_keys), "free");
        chk(cudaFree(d_count), "free");
        chk(cudaFree(d_slots), "free");
        chk(cudaFree(d_misses), "free");
        chk(cudaFree(d_evicted), "free");
    }
}

void print_projected_summary(const BenchSummary& sum) {
    const double base_attn_ms = sum.gdp_32_ms + sum.dsa_8_ms;
    const double base_moe_layer_ms =
        sum.moe_gpu_hit4_dense_ms + sum.moe_cpu_miss6_dense_ms + (sum.pure_lru_us / 1000.0);
    const double base_moe_28_ms = 28.0 * base_moe_layer_ms;
    const double base_total_ms = base_attn_ms + base_moe_28_ms + sum.lm_bf16_ms;
    const double base_tok_s = 1000.0 / base_total_ms;

    const double turbo_moe_layer_ms =
        std::max(sum.moe_gpu_hit4_sparse_ms, sum.moe_cpu_miss3_sparse_ms) + (sum.pure_lru_us / 1000.0);
    const double turbo_moe_28_ms = 28.0 * turbo_moe_layer_ms;
    const double turbo_total_ms = base_attn_ms + turbo_moe_28_ms + sum.lm_screen_ms;
    const double turbo_tok_s = 1000.0 / turbo_total_ms;

    std::printf("\n=== [5] Projected 95B M=1 End-to-End Summary (RX 7900 XTX + 12-core AVX-512) ===\n");
    std::printf("  Component                   |   Baseline (ms) |     Turbo (ms)\n");
    std::printf("  ----------------------------+-----------------+----------------\n");
    std::printf("  32x GDP H3 + 8x DSA MQA     | %15.3f | %14.3f\n", base_attn_ms, base_attn_ms);
    std::printf("  28x MoE (GPU+CPU+PureLRU)   | %15.3f | %14.3f\n", base_moe_28_ms, turbo_moe_28_ms);
    std::printf("  LM-Head (BF16 vs Screen256) | %15.3f | %14.3f\n", sum.lm_bf16_ms, sum.lm_screen_ms);
    std::printf("  ----------------------------+-----------------+----------------\n");
    std::printf("  Projected M=1 Latency       | %12.3f ms | %11.3f ms\n", base_total_ms, turbo_total_ms);
    std::printf("  Projected M=1 Throughput    | %10.2f tok/s | %9.2f tok/s  (%.2fx speedup)\n",
                base_tok_s, turbo_tok_s, turbo_tok_s / base_tok_s);
    std::printf("  Notes: Turbo combines Shortcut-Overlap max(hit4_gpu=%.3f, miss3_cpu=%.3f) + 85%% Zero-Skip +\n"
                "         OPT-GEMM-04 Screen + S2-MoE (miss_k=3). NanoSpec draft LM-Head = %.3f ms.\n",
                sum.moe_gpu_hit4_sparse_ms, sum.moe_cpu_miss3_sparse_ms, sum.lm_nanospec_ms);
}

void bench_exl3_weg2_95b() {
    using namespace hf::nemochonk;
    constexpr int E = 448;
    constexpr int L = 768;
    constexpr int FF = 4096;
    constexpr int K = 10;
    constexpr int kLayers28 = 28;
    constexpr int kNumSets = 28; // 28 distinct routing sets x 10 experts = 280 experts (~440-550 MiB > 96 MiB L3)

    std::printf("\n=== [6] Weg-2 95B-Scale EXL3-v5 MoE (Aligned-REAM-448: E=%d, L=%d, FF=%d, K=%d) ===\n",
                E, L, FF, K);

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "exl3 bench stream");

    auto run_cfg = [&](const char* label, const std::vector<int>& w1b, const std::vector<int>& w2b) {
        NemoChonkConfig cfg{};
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = FF;
        cfg.moe_top_k = K;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;

        // 1.15 GiB VRAM buffer easily holds 448 experts (706-883 MiB) + workspace
        const size_t pool_bytes = 1200ULL << 20;
        void* d_pool = nullptr;
        chk(cudaMalloc(&d_pool, pool_bytes), "malloc exl3 pool");

        NemoChonkMoePool pool;
        pool.init_exl3_synthetic(cfg, d_pool, pool_bytes, w1b, w2b, 1);

        constexpr int kMaxM = 4;
        float *d_x = nullptr, *d_y = nullptr;
        chk(cudaMalloc(&d_x, size_t(kMaxM) * L * sizeof(float)), "malloc exl3 x");
        chk(cudaMalloc(&d_y, size_t(kMaxM) * L * sizeof(float)), "malloc exl3 y");
        std::vector<float> h_x(size_t(kMaxM) * L);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.25f * std::sin(0.03f * float(i + 1));
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d exl3 x");

        // Prepare kNumSets=28 distinct cold-cache routing sets for M=1, M=3, M=4 (both 0% and 50% overlap)
        auto make_sets = [&](int M, bool overlap50, int32_t*& d_ids, float*& d_w) {
            std::vector<int32_t> h_ids(size_t(kNumSets) * M * K);
            std::vector<float> h_w(size_t(kNumSets) * M * K, 0.316f);
            for (int s = 0; s < kNumSets; ++s) {
                const int base = (s * 16) % E;
                for (int m = 0; m < M; ++m) {
                    for (int k = 0; k < K; ++k) {
                        int eid;
                        if (overlap50 && m > 0 && k < (K / 2)) {
                            // 50% overlap with token 0 (shared hot experts across MTP draft tokens)
                            eid = (base + k) % E;
                        } else {
                            eid = (base + m * K + k) % E;
                        }
                        h_ids[(size_t(s) * M + m) * K + k] = eid;
                    }
                }
            }
            chk(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "malloc ids");
            chk(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc w");
            chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
            chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d w");
        };

        int32_t *d_ids_m1 = nullptr, *d_ids_m3_ov = nullptr, *d_ids_m3_no = nullptr;
        int32_t *d_ids_m4_ov = nullptr, *d_ids_m4_no = nullptr;
        float *d_w_m1 = nullptr, *d_w_m3_ov = nullptr, *d_w_m3_no = nullptr;
        float *d_w_m4_ov = nullptr, *d_w_m4_no = nullptr;
        make_sets(1, false, d_ids_m1, d_w_m1);
        make_sets(3, true,  d_ids_m3_ov, d_w_m3_ov);
        make_sets(3, false, d_ids_m3_no, d_w_m3_no);
        make_sets(4, true,  d_ids_m4_ov, d_w_m4_ov);
        make_sets(4, false, d_ids_m4_no, d_w_m4_no);

        // 1) M=1 Eager (28 cold-cache layers per iter)
        const double m1_eager_28 = bench_gpu_ms(3, 15, stream, [&](int) {
            for (int s = 0; s < kLayers28; ++s) {
                pool.resolve_m1_slots_gpu(0, d_ids_m1 + s * K, d_w_m1 + s * K, stream);
                pool.launch_m1_hits_gpu(0, d_x, d_y, stream);
            }
        });

        // 2) M=1 HIP/CUDA Graph-captured (28 distinct cold-cache layers inside graph)
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture exl3 28");
        for (int s = 0; s < kLayers28; ++s) {
            pool.resolve_m1_slots_gpu(0, d_ids_m1 + s * K, d_w_m1 + s * K, stream);
            pool.launch_m1_hits_gpu(0, d_x, d_y, stream);
        }
        chk(cudaStreamEndCapture(stream, &g), "end capture exl3 28");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate exl3 28");
        chk(cudaGraphDestroy(g), "destroy graph exl3 28");
        const double m1_graph_28 = bench_gpu_ms(5, 25, stream, [&](int) {
            chk(cudaGraphLaunch(ge, stream), "launch graph exl3 28");
        });
        chk(cudaGraphExecDestroy(ge), "destroy ge exl3 28");

        // 3) M=3 Verify (50% overlap & 0% overlap)
        const double m3_ov_28 = bench_gpu_ms(3, 15, stream, [&](int) {
            for (int s = 0; s < kLayers28; ++s) {
                pool.begin_route_async(0, d_ids_m3_ov + s * 3 * K, d_w_m3_ov + s * 3 * K, 3, stream, d_x, true);
                pool.finish_layer(0, d_x, d_y, 3, false, nullptr, nullptr, nullptr, stream, true);
            }
        });
        const double m3_no_28 = bench_gpu_ms(3, 15, stream, [&](int) {
            for (int s = 0; s < kLayers28; ++s) {
                pool.begin_route_async(0, d_ids_m3_no + s * 3 * K, d_w_m3_no + s * 3 * K, 3, stream, d_x, true);
                pool.finish_layer(0, d_x, d_y, 3, false, nullptr, nullptr, nullptr, stream, true);
            }
        });

        // 4) M=4 Verify (50% overlap & 0% overlap)
        const double m4_ov_28 = bench_gpu_ms(3, 15, stream, [&](int) {
            for (int s = 0; s < kLayers28; ++s) {
                pool.begin_route_async(0, d_ids_m4_ov + s * 4 * K, d_w_m4_ov + s * 4 * K, 4, stream, d_x, true);
                pool.finish_layer(0, d_x, d_y, 4, false, nullptr, nullptr, nullptr, stream, true);
            }
        });
        const double m4_no_28 = bench_gpu_ms(3, 15, stream, [&](int) {
            for (int s = 0; s < kLayers28; ++s) {
                pool.begin_route_async(0, d_ids_m4_no + s * 4 * K, d_w_m4_no + s * 4 * K, 4, stream, d_x, true);
                pool.finish_layer(0, d_x, d_y, 4, false, nullptr, nullptr, nullptr, stream, true);
            }
        });

        // Compute theoretical weight bytes read across 28 layers for M=1
        double avg_w_bytes_per_exp = 0.0;
        for (int e = 0; e < E; ++e) {
            avg_w_bytes_per_exp += double(L) * double(FF) * double(w1b[e] + w2b[e]) / 8.0;
        }
        avg_w_bytes_per_exp /= double(E);
        const double m1_bytes_28 = avg_w_bytes_per_exp * double(K) * double(kLayers28);

        std::printf("  [%s] (28-layer M=1 weight traffic = %.1f MB)\n", label, m1_bytes_28 / 1e6);
        std::printf("    M=1 Eager  : %6.3f ms / 28L (%6.3f ms/L, %5.1f GB/s)\n",
                    m1_eager_28, m1_eager_28 / 28.0, (m1_bytes_28 / 1e9) / (m1_eager_28 / 1e3));
        std::printf("    M=1 Graph  : %6.3f ms / 28L (%6.3f ms/L, %5.1f GB/s)\n",
                    m1_graph_28, m1_graph_28 / 28.0, (m1_bytes_28 / 1e9) / (m1_graph_28 / 1e3));
        std::printf("    M=3 50%% ov : %6.3f ms / 28L (%6.3f ms/L, %6.3f ms/tok-eq)\n",
                    m3_ov_28, m3_ov_28 / 28.0, m3_ov_28 / 3.0);
        std::printf("    M=3  0%% ov : %6.3f ms / 28L (%6.3f ms/L, %6.3f ms/tok-eq)\n",
                    m3_no_28, m3_no_28 / 28.0, m3_no_28 / 3.0);
        std::printf("    M=4 50%% ov : %6.3f ms / 28L (%6.3f ms/L, %6.3f ms/tok-eq)\n",
                    m4_ov_28, m4_ov_28 / 28.0, m4_ov_28 / 4.0);
        std::printf("    M=4  0%% ov : %6.3f ms / 28L (%6.3f ms/L, %6.3f ms/tok-eq)\n",
                    m4_no_28, m4_no_28 / 28.0, m4_no_28 / 4.0);

        pool.release();
        chk(cudaFree(d_ids_m1), "free"); chk(cudaFree(d_w_m1), "free");
        chk(cudaFree(d_ids_m3_ov), "free"); chk(cudaFree(d_w_m3_ov), "free");
        chk(cudaFree(d_ids_m3_no), "free"); chk(cudaFree(d_w_m3_no), "free");
        chk(cudaFree(d_ids_m4_ov), "free"); chk(cudaFree(d_w_m4_ov), "free");
        chk(cudaFree(d_ids_m4_no), "free"); chk(cudaFree(d_w_m4_no), "free");
        chk(cudaFree(d_x), "free"); chk(cudaFree(d_y), "free");
        chk(cudaFree(d_pool), "free");
    };

    run_cfg("2b/2b uniform (2.00 bpw)", std::vector<int>(E, 2), std::vector<int>(E, 2));
    run_cfg("2b/3b uniform (2.50 bpw)", std::vector<int>(E, 2), std::vector<int>(E, 3));
    {
        std::vector<int> w1(E, 2), w2(E, 2);
        for (int e = 0; e < 116; ++e) w2[e] = 3; // 26% of W2 @ 3b -> ~2.13 bpw avg
        run_cfg("Aligned-REAM-448 (~2.13 bpw)", w1, w2);
    }

    // EXL3-6b LM-Head (V=262144, H=3072)
    {
        constexpr int V = 262144, H = 3072, BITS = 6;
        const size_t t_bytes = (size_t(H) / 16ULL) * (size_t(V) / 16ULL) * size_t(BITS) * 16ULL * sizeof(uint16_t);
        uint16_t* d_t = nullptr;
        half *d_su = nullptr, *d_sv = nullptr;
        float *d_x = nullptr, *d_logits = nullptr;
        void* d_ws = nullptr;
        int32_t* d_arg = nullptr;
        chk(cudaMalloc(&d_t, t_bytes), "malloc lm exl3 t");
        chk(cudaMalloc(&d_su, size_t(H) * sizeof(half)), "malloc lm exl3 su");
        chk(cudaMalloc(&d_sv, size_t(V) * sizeof(half)), "malloc lm exl3 sv");
        chk(cudaMalloc(&d_x, size_t(4) * H * sizeof(float)), "malloc lm exl3 x");
        chk(cudaMalloc(&d_logits, size_t(4) * V * sizeof(float)), "malloc lm exl3 logits");
        chk(cudaMalloc(&d_ws, 68ULL << 20), "malloc lm exl3 ws");
        chk(cudaMalloc(&d_arg, 4 * sizeof(int32_t)), "malloc lm exl3 arg");
        chk(cudaMemset(d_t, 0x55, t_bytes), "memset t");
        chk(cudaMemset(d_su, 0x3C, size_t(H) * sizeof(half)), "memset su");
        chk(cudaMemset(d_sv, 0x3C, size_t(V) * sizeof(half)), "memset sv");
        chk(cudaMemset(d_x, 0, size_t(4) * H * sizeof(float)), "memset x");

        hf::Exl3Linear w{d_t, d_su, d_sv, H, V, BITS};
        const double lm_m1 = bench_gpu_ms(5, 20, stream, [&](int) {
            launch_exl3_matrix_linear(w, d_x, d_logits, 1, false, d_ws, stream);
        });
        const double lm_m4 = bench_gpu_ms(5, 20, stream, [&](int) {
            launch_exl3_matrix_linear(w, d_x, d_logits, 4, false, d_ws, stream);
        });
        std::printf("  [EXL3-6b LM-Head V=%d, H=%d] (weight=%.1f MB)\n", V, H, double(t_bytes) / 1e6);
        std::printf("    M=1 launch_exl3_matrix_linear: %6.3f ms (%5.1f GB/s)\n",
                    lm_m1, (double(t_bytes) / 1e9) / (lm_m1 / 1e3));
        std::printf("    M=4 launch_exl3_matrix_linear: %6.3f ms (%6.3f ms/tok)\n",
                    lm_m4, lm_m4 / 4.0);

        chk(cudaFree(d_t), "free"); chk(cudaFree(d_su), "free"); chk(cudaFree(d_sv), "free");
        chk(cudaFree(d_x), "free"); chk(cudaFree(d_logits), "free");
        chk(cudaFree(d_ws), "free"); chk(cudaFree(d_arg), "free");
    }

    chk(cudaStreamDestroy(stream), "destroy exl3 stream");
}

void bench_q4_trunk_95b() {
    using namespace hf::nemochonk;
    std::printf("\n=== [7] Weg-1 95B Q4Sym32 Trunk + LM-Head Micro-Benchmark ===\n");
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "q4 bench stream");

    struct Shape { const char* name; int rows; int cols; int count; };
    const Shape shapes[] = {
        {"gdp_wqkv",  16896,  3072, 32},
        {"shexp_w1",   8192,  3072, 28},
        {"dense_w1",  12288,  3072,  4},
        {"shexp_w2",   3072,  8192, 28},
        {"dense_w2",   3072, 12288,  4},
        {"wo_3072",    3072,  3072, 40},
        {"routed_up",  3072,   768, 28},
        {"routed_dn",   768,  3072, 28},
        {"router_g",    512,  3072, 28},
    };

    double tot_m1 = 0.0, tot_m3 = 0.0, tot_m4 = 0.0;
    // Warm up GPU clocks (ROCm/WSL2 starts at low DPM clock on cold launch)
    {
        uint8_t* dw = nullptr; uint16_t* ds = nullptr; float *dx = nullptr, *dy = nullptr;
        chk(cudaMalloc(&dw, size_t(16896) * 1536), "w"); chk(cudaMalloc(&ds, size_t(16896) * 96 * 2), "s");
        chk(cudaMalloc(&dx, 3072 * 4), "x"); chk(cudaMalloc(&dy, 16896 * 4), "y");
        Q4TrunkWeight ww{dw, ds, 16896, 3072};
        for (int i = 0; i < 40; ++i) launch_q4_trunk_linear(ww, dx, dy, 1, stream, false);
        chk(cudaStreamSynchronize(stream), "warmup");
        chk(cudaFree(dw), "f"); chk(cudaFree(ds), "f"); chk(cudaFree(dx), "f"); chk(cudaFree(dy), "f");
    }
    for (const auto& sh : shapes) {
        // Use multiple copies (>=128 MB) to defeat 96 MiB Infinity Cache
        const size_t q4_bytes = size_t(sh.rows) * size_t(sh.cols / 2);
        const size_t sc_bytes = size_t(sh.rows) * size_t(sh.cols / 32) * sizeof(uint16_t);
        const size_t mat_bytes = q4_bytes + sc_bytes;
        const int copies = std::max(1, static_cast<int>((160ULL << 20) / std::max<size_t>(1, mat_bytes)));

        std::vector<uint8_t*> dq(copies);
        std::vector<uint16_t*> ds(copies);
        for (int c = 0; c < copies; ++c) {
            chk(cudaMalloc(&dq[c], q4_bytes), "malloc q4");
            chk(cudaMalloc(&ds[c], sc_bytes), "malloc sc");
            chk(cudaMemset(dq[c], 0x79, q4_bytes), "memset q4");
            chk(cudaMemset(ds[c], 0x3C, sc_bytes), "memset sc");
        }
        float *d_x = nullptr, *d_y = nullptr;
        chk(cudaMalloc(&d_x, size_t(4) * sh.cols * sizeof(float)), "malloc x");
        chk(cudaMalloc(&d_y, size_t(4) * sh.rows * sizeof(float)), "malloc y");
        chk(cudaMemset(d_x, 0, size_t(4) * sh.cols * sizeof(float)), "memset x");

        auto run_m = [&](int M) {
            return bench_gpu_ms(5, std::max(20, copies * 2), stream, [&](int it) {
                const int c = it % copies;
                Q4TrunkWeight w{dq[c], ds[c], sh.rows, sh.cols};
                launch_q4_trunk_linear(w, d_x, d_y, M, stream, false);
            });
        };
        const double ms1 = run_m(1);
        const double ms3 = run_m(3);
        const double ms4 = run_m(4);
        tot_m1 += ms1 * sh.count;
        tot_m3 += ms3 * sh.count;
        tot_m4 += ms4 * sh.count;

        const double bw1 = (double(mat_bytes) / 1e9) / (ms1 / 1e3);
        const double bw4 = (double(mat_bytes) / 1e9) / (ms4 / 1e3);
        std::printf("  %-10s %6dx%-5d (x%2d): M=1 %6.3f ms (%5.1f GB/s) | M=3 %6.3f ms | M=4 %6.3f ms (%5.1f GB/s)\n",
                    sh.name, sh.rows, sh.cols, sh.count, ms1, bw1, ms3, ms4, bw4);

        for (int c = 0; c < copies; ++c) { chk(cudaFree(dq[c]), "free"); chk(cudaFree(ds[c]), "free"); }
        chk(cudaFree(d_x), "free"); chk(cudaFree(d_y), "free");
    }

    // Q4 LM-Head (262144 x 3072)
    {
        constexpr int V = 262144, H = 3072;
        const size_t q4_bytes = size_t(V) * size_t(H / 2);
        const size_t sc_bytes = size_t(V) * size_t(H / 32) * sizeof(uint16_t);
        const size_t mat_bytes = q4_bytes + sc_bytes;
        uint8_t* dq = nullptr;
        uint16_t* ds = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_sv = nullptr;
        int32_t *d_si = nullptr, *d_out = nullptr;
        chk(cudaMalloc(&dq, q4_bytes), "malloc lm q4");
        chk(cudaMalloc(&ds, sc_bytes), "malloc lm sc");
        chk(cudaMalloc(&d_x, size_t(4) * H * sizeof(float)), "malloc lm x");
        chk(cudaMalloc(&d_y, size_t(4) * V * sizeof(float)), "malloc lm y");
        chk(cudaMalloc(&d_sv, size_t(q4_trunk_argmax_scratch_elems(V)) * sizeof(float)), "malloc lm sv");
        chk(cudaMalloc(&d_si, size_t(q4_trunk_argmax_scratch_elems(V)) * sizeof(int32_t)), "malloc lm si");
        chk(cudaMalloc(&d_out, sizeof(int32_t)), "malloc lm out");
        chk(cudaMemset(dq, 0x79, q4_bytes), "memset");
        chk(cudaMemset(ds, 0x3C, sc_bytes), "memset");
        chk(cudaMemset(d_x, 0, size_t(4) * H * sizeof(float)), "memset");

        Q4TrunkWeight w{dq, ds, V, H};
        const double lm_arg1 = bench_gpu_ms(5, 25, stream, [&](int) {
            launch_q4_trunk_gemv_argmax_f32(w, d_x, d_out, nullptr, d_sv, d_si, stream);
        });
        const double lm_lin4 = bench_gpu_ms(5, 20, stream, [&](int) {
            launch_q4_trunk_linear(w, d_x, d_y, 4, stream, false);
        });
        tot_m1 += lm_arg1;
        tot_m4 += lm_lin4;
        std::printf("  %-10s %6dx%-5d (x 1): M=1 argmax %6.3f ms (%5.1f GB/s) | M=4 lin %6.3f ms (%5.1f GB/s)\n",
                    "lm_head", V, H, lm_arg1, (double(mat_bytes) / 1e9) / (lm_arg1 / 1e3),
                    lm_lin4, (double(mat_bytes) / 1e9) / (lm_lin4 / 1e3));

        chk(cudaFree(dq), "free"); chk(cudaFree(ds), "free");
        chk(cudaFree(d_x), "free"); chk(cudaFree(d_y), "free");
        chk(cudaFree(d_sv), "free"); chk(cudaFree(d_si), "free"); chk(cudaFree(d_out), "free");
    }

    std::printf("  ==> TOTAL Q4 Trunk (+LM-Head): M=1 = %.3f ms | M=3 (no LM) = %.3f ms | M=4 (+LM) = %.3f ms\n",
                tot_m1, tot_m3, tot_m4);
    chk(cudaStreamDestroy(stream), "destroy q4 stream");
}

void bench_dsa_4k_32k() {
    using namespace hf::nemochonk;
    std::printf("\n=== [8] 8x DSA Detailed Breakdown (4K & 32K, M=1 & M=4, 16Q/1KV D=256, idx 4H/D=128, topk=2048) ===\n");
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "dsa bench stream");

    constexpr int n_heads = 16, D = 256, idx_h = 4, idx_d = 128, topk = 2048, kLayers = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    // GPU clock warmup
    {
        float* dw = nullptr;
        chk(cudaMalloc(&dw, 32ULL << 20), "dsa warm");
        for (int i = 0; i < 16; ++i) chk(cudaMemsetAsync(dw, i, 32ULL << 20, stream), "warm memset");
        chk(cudaStreamSynchronize(stream), "warm sync");
        chk(cudaFree(dw), "free warm");
    }

    auto run_ctx = [&](int ctx_len) {
        const int max_seq = ctx_len + 8;
        const int past_len_m1 = ctx_len - 1;
        const int past_len_m4 = ctx_len - 4;
        const size_t fp8_layer_bytes  = size_t(max_seq) * dsa_kv_row_bytes(D);
        const size_t k4v2_layer_bytes = size_t(max_seq) * dsa_kv_row_bytes_k4v2(D);
        const size_t idx_layer_bytes  = size_t(max_seq) * dsa_idx_k_row_bytes(idx_d);

        // Realistic non-constant inputs so radix top-k & softmax exercise genuine distributions
        std::vector<float> h_k(size_t(max_seq) * D);
        std::vector<float> h_v(size_t(max_seq) * D);
        std::vector<float> h_ik(size_t(max_seq) * idx_d);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = 0.35f * std::sin(0.017f * float(i)) + 0.15f * std::cos(0.007f * float(i));
            h_v[i] = 0.25f * std::cos(0.013f * float(i)) - 0.10f * std::sin(0.011f * float(i));
        }
        for (size_t i = 0; i < h_ik.size(); ++i) {
            h_ik[i] = 0.40f * std::sin(0.023f * float(i)) + 0.20f * std::cos(0.009f * float(i));
        }
        std::vector<float> h_q(size_t(4) * n_heads * D);
        std::vector<float> h_iq(size_t(4) * idx_h * idx_d);
        std::vector<float> h_iw(size_t(4) * idx_h);
        for (size_t i = 0; i < h_q.size(); ++i)  h_q[i]  = 0.30f * std::cos(0.031f * float(i + 1));
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = 0.35f * std::sin(0.029f * float(i + 1));
        for (size_t i = 0; i < h_iw.size(); ++i) h_iw[i] = 0.8f + 0.2f * float(i % 4);
        std::vector<float> h_kw(idx_d, 1.0f), h_kb(idx_d, 0.0f);

        float *d_k = nullptr, *d_v = nullptr, *d_ik = nullptr, *d_kw = nullptr, *d_kb = nullptr;
        float *d_q = nullptr, *d_iq = nullptr, *d_iw = nullptr, *d_iq_out = nullptr, *d_iws = nullptr;
        float *d_scores = nullptr, *d_out = nullptr;
        uint8_t *d_kv_fp8 = nullptr, *d_kv_k4v2 = nullptr, *d_idx_cache = nullptr;
        int32_t *d_idx = nullptr, *d_cnt = nullptr;

        chk(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "malloc k");
        chk(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "malloc v");
        chk(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)), "malloc ik");
        chk(cudaMalloc(&d_kw, h_kw.size() * sizeof(float)), "malloc kw");
        chk(cudaMalloc(&d_kb, h_kb.size() * sizeof(float)), "malloc kb");
        chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q");
        chk(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)), "malloc iq");
        chk(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)), "malloc iw");
        chk(cudaMalloc(&d_iq_out, h_iq.size() * sizeof(float)), "malloc iq_out");
        chk(cudaMalloc(&d_iws, h_iw.size() * sizeof(float)), "malloc iws");
        chk(cudaMalloc(&d_scores, size_t(4) * size_t(max_seq) * sizeof(float)), "malloc scores");
        chk(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "malloc out");
        chk(cudaMalloc(&d_kv_fp8, size_t(kLayers) * fp8_layer_bytes), "malloc kv_fp8");
        chk(cudaMalloc(&d_kv_k4v2, size_t(kLayers) * k4v2_layer_bytes), "malloc kv_k4v2");
        chk(cudaMalloc(&d_idx_cache, size_t(kLayers) * idx_layer_bytes), "malloc idx_cache");
        chk(cudaMalloc(&d_idx, size_t(4) * size_t(topk) * sizeof(int32_t)), "malloc idx");
        chk(cudaMalloc(&d_cnt, 4 * sizeof(int32_t)), "malloc cnt");

        chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d k");
        chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d v");
        chk(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d ik");
        chk(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d kw");
        chk(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d kb");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
        chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d iq");
        chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d iw");

        // Populate all 8 distinct layers
        for (int l = 0; l < kLayers; ++l) {
            launch_dsa_kv_quant_store_fp8(d_k, d_v, d_kv_fp8 + size_t(l) * fp8_layer_bytes, 0, max_seq, max_seq, D, stream);
            launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv_k4v2 + size_t(l) * k4v2_layer_bytes, 0, max_seq, max_seq, D, stream);
            launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache + size_t(l) * idx_layer_bytes, 0, max_seq, max_seq, idx_d, stream);
        }
        launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq_out, d_iws, 4, idx_h, idx_d, stream);
        chk(cudaStreamSynchronize(stream), "init dsa caches");

        auto run_m = [&](int M, int past_len) {
            // Prime topk indices once for isolated MQA bench
            launch_dsa_idx_score_topk(d_iq_out, d_iws, d_idx_cache, d_scores, d_idx, d_cnt, past_len, M, idx_h, idx_d, topk, stream);
            chk(cudaStreamSynchronize(stream), "prime topk");

            const double idx_8 = bench_gpu_ms(5, 25, stream, [&](int) {
                for (int l = 0; l < kLayers; ++l) {
                    launch_dsa_idx_score_topk(
                        d_iq_out, d_iws, d_idx_cache + size_t(l) * idx_layer_bytes,
                        d_scores, d_idx, d_cnt, past_len, M, idx_h, idx_d, topk, stream);
                }
            });
            const double fp8_8 = bench_gpu_ms(5, 25, stream, [&](int) {
                for (int l = 0; l < kLayers; ++l) {
                    launch_dsa_sparse_mqa_fp8(
                        d_q, d_kv_fp8 + size_t(l) * fp8_layer_bytes,
                        d_idx, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, stream);
                }
            });
            const double k4v2_8 = bench_gpu_ms(5, 25, stream, [&](int) {
                for (int l = 0; l < kLayers; ++l) {
                    launch_dsa_sparse_mqa_k4v2(
                        d_q, d_kv_k4v2 + size_t(l) * k4v2_layer_bytes,
                        d_idx, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, stream);
                }
            });
            const double full_fp8_8 = bench_gpu_ms(5, 25, stream, [&](int) {
                for (int l = 0; l < kLayers; ++l) {
                    uint8_t* kvp = d_kv_fp8 + size_t(l) * fp8_layer_bytes;
                    uint8_t* ixp = d_idx_cache + size_t(l) * idx_layer_bytes;
                    launch_dsa_kv_quant_store_fp8(d_k, d_v, kvp, past_len, M, max_seq, D, stream);
                    launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, ixp, past_len, M, max_seq, idx_d, stream);
                    launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq_out, d_iws, M, idx_h, idx_d, stream);
                    launch_dsa_idx_score_topk(d_iq_out, d_iws, ixp, d_scores, d_idx, d_cnt, past_len, M, idx_h, idx_d, topk, stream);
                    launch_dsa_sparse_mqa_fp8(d_q, kvp, d_idx, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, stream);
                }
            });
            const double full_k4v2_8 = bench_gpu_ms(5, 25, stream, [&](int) {
                for (int l = 0; l < kLayers; ++l) {
                    uint8_t* kvp = d_kv_k4v2 + size_t(l) * k4v2_layer_bytes;
                    uint8_t* ixp = d_idx_cache + size_t(l) * idx_layer_bytes;
                    launch_dsa_kv_quant_store_k4v2(d_k, d_v, kvp, past_len, M, max_seq, D, stream);
                    launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, ixp, past_len, M, max_seq, idx_d, stream);
                    launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq_out, d_iws, M, idx_h, idx_d, stream);
                    launch_dsa_idx_score_topk(d_iq_out, d_iws, ixp, d_scores, d_idx, d_cnt, past_len, M, idx_h, idx_d, topk, stream);
                    launch_dsa_sparse_mqa_k4v2(d_q, kvp, d_idx, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, stream);
                }
            });

            std::printf("  [ctx=%5d, M=%d] 8x idx(score+topk)=%6.3f ms | 8x MQA_FP8=%6.3f ms | 8x MQA_K4V2=%6.3f ms | Full8_FP8=%6.3f ms | Full8_K4V2=%6.3f ms\n",
                        ctx_len, M, idx_8, fp8_8, k4v2_8, full_fp8_8, full_k4v2_8);
        };

        run_m(1, past_len_m1);
        run_m(4, past_len_m4);

        chk(cudaFree(d_k), "f"); chk(cudaFree(d_v), "f"); chk(cudaFree(d_ik), "f");
        chk(cudaFree(d_kw), "f"); chk(cudaFree(d_kb), "f"); chk(cudaFree(d_q), "f");
        chk(cudaFree(d_iq), "f"); chk(cudaFree(d_iw), "f"); chk(cudaFree(d_iq_out), "f");
        chk(cudaFree(d_iws), "f"); chk(cudaFree(d_scores), "f"); chk(cudaFree(d_out), "f");
        chk(cudaFree(d_kv_fp8), "f"); chk(cudaFree(d_kv_k4v2), "f"); chk(cudaFree(d_idx_cache), "f");
        chk(cudaFree(d_idx), "f"); chk(cudaFree(d_cnt), "f");
    };

    run_ctx(4096);
    run_ctx(32768);
    chk(cudaStreamDestroy(stream), "destroy dsa stream");
}

void bench_exl3_backbone_95b() {
    using namespace hf::nemochonk;
    std::printf("\n=== [9] Weg-2 95B EXL3-4b/5b/6b Backbone Benchmark (40 Blocks: gdp=4b, dsa=5b, shexp=5b, dense=5b, bridge=6b, lm=6b) ===\n");
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "exl3 bb stream");

    struct BbShape { const char* name; int rows; int cols; int bits; int count; };
    const BbShape shapes[] = {
        {"gdp_wq",       3072,  3072, 4, 32},
        {"gdp_wk",       9216,  3072, 4, 32},
        {"gdp_wv",       4608,  3072, 4, 32},
        {"gdp_wo_gate",  1536,  3072, 4, 32},
        {"gdp_wo",       3072,  1536, 4, 32},
        {"dsa_wq",       4096,  3072, 5,  8},
        {"dsa_wk",        256,  3072, 5,  8},
        {"dsa_wv",        256,  3072, 5,  8},
        {"dsa_wo",       3072,  4096, 5,  8},
        {"idx_wq_b",      512,  3072, 5,  8},
        {"idx_wk",        128,  3072, 5,  8},
        {"shexp_w1",     4096,  3072, 5, 28},
        {"shexp_w2",     3072,  4096, 5, 28},
        {"dense_w1",    12288,  3072, 5,  4},
        {"dense_w2",     3072, 12288, 5,  4},
        {"routed_dn",     768,  3072, 6, 28},
        {"routed_up",    3072,   768, 6, 28},
    };

    void* d_ws = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    chk(cudaMalloc(&d_ws, 68ULL << 20), "bb ws");
    chk(cudaMalloc(&d_x, size_t(4) * 12288 * sizeof(float)), "bb x");
    chk(cudaMalloc(&d_y, size_t(4) * 262144 * sizeof(float)), "bb y");
    chk(cudaMemset(d_x, 0, size_t(4) * 12288 * sizeof(float)), "bb x zero");

    // Warm up GPU clocks
    {
        uint16_t* dt = nullptr; half *dsu = nullptr, *dsv = nullptr;
        const size_t tb = (size_t(3072) / 16) * (size_t(9216) / 16) * 16 * 4 * sizeof(uint16_t);
        chk(cudaMalloc(&dt, tb), "w"); chk(cudaMalloc(&dsu, 3072 * 2), "w"); chk(cudaMalloc(&dsv, 9216 * 2), "w");
        hf::Exl3Linear ww{dt, dsu, dsv, 3072, 9216, 4};
        for (int i = 0; i < 30; ++i) launch_exl3_matrix_linear(ww, d_x, d_y, 1, false, d_ws, stream);
        chk(cudaStreamSynchronize(stream), "warm");
        chk(cudaFree(dt), "f"); chk(cudaFree(dsu), "f"); chk(cudaFree(dsv), "f");
    }

    double tot_m1_eager = 0.0, tot_m1_graph = 0.0, tot_m4 = 0.0;
    double tot_weight_mb = 0.0;
    double unf_gdp_m1 = 0.0, unf_gdp_m4 = 0.0;
    double unf_dsa_m1 = 0.0, unf_dsa_m4 = 0.0;
    double unf_shexp_m1 = 0.0, unf_shexp_m4 = 0.0;
    double unf_dense_m1 = 0.0, unf_dense_m4 = 0.0;

    for (int si = 0; si < int(sizeof(shapes) / sizeof(shapes[0])); ++si) {
        const auto& sh = shapes[si];
        const size_t t_bytes = (size_t(sh.cols) / 16ULL) * (size_t(sh.rows) / 16ULL) * size_t(sh.bits) * 16ULL * sizeof(uint16_t);
        const size_t su_bytes = size_t(sh.cols) * sizeof(half);
        const size_t sv_bytes = size_t(sh.rows) * sizeof(half);
        const size_t mat_bytes = t_bytes + su_bytes + sv_bytes;
        const int copies = std::max(1, std::min(sh.count, static_cast<int>((160ULL << 20) / std::max<size_t>(1, mat_bytes)) + 1));

        std::vector<uint16_t*> dt(static_cast<size_t>(copies));
        std::vector<half*> dsu(static_cast<size_t>(copies));
        std::vector<half*> dsv(static_cast<size_t>(copies));
        for (int c = 0; c < copies; ++c) {
            chk(cudaMalloc(&dt[size_t(c)], t_bytes), "malloc bb t");
            chk(cudaMalloc(&dsu[size_t(c)], su_bytes), "malloc bb su");
            chk(cudaMalloc(&dsv[size_t(c)], sv_bytes), "malloc bb sv");
            chk(cudaMemset(dt[size_t(c)], 0x55, t_bytes), "memset t");
            chk(cudaMemset(dsu[size_t(c)], 0x3C, su_bytes), "memset su");
            chk(cudaMemset(dsv[size_t(c)], 0x3C, sv_bytes), "memset sv");
        }

        const double ms1_eager = bench_gpu_ms(3, 15, stream, [&](int) {
            for (int i = 0; i < sh.count; ++i) {
                const int c = i % copies;
                hf::Exl3Linear w{dt[size_t(c)], dsu[size_t(c)], dsv[size_t(c)], sh.cols, sh.rows, sh.bits};
                launch_exl3_matrix_linear(w, d_x, d_y, 1, false, d_ws, stream);
            }
        });

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "bb cap begin");
        for (int i = 0; i < sh.count; ++i) {
            const int c = i % copies;
            hf::Exl3Linear w{dt[size_t(c)], dsu[size_t(c)], dsv[size_t(c)], sh.cols, sh.rows, sh.bits};
            launch_exl3_matrix_linear(w, d_x, d_y, 1, false, d_ws, stream);
        }
        chk(cudaStreamEndCapture(stream, &g), "bb cap end");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "bb inst");
        chk(cudaGraphDestroy(g), "bb destroy g");
        const double ms1_graph = bench_gpu_ms(5, 20, stream, [&](int) {
            chk(cudaGraphLaunch(ge, stream), "bb graph launch");
        });
        chk(cudaGraphExecDestroy(ge), "bb destroy ge");

        const double ms4 = bench_gpu_ms(3, 15, stream, [&](int) {
            for (int i = 0; i < sh.count; ++i) {
                const int c = i % copies;
                hf::Exl3Linear w{dt[size_t(c)], dsu[size_t(c)], dsv[size_t(c)], sh.cols, sh.rows, sh.bits};
                launch_exl3_matrix_linear(w, d_x, d_y, 4, false, d_ws, stream);
            }
        });

        const double group_mb = double(mat_bytes) * double(sh.count) / 1e6;
        tot_weight_mb += group_mb;
        tot_m1_eager += ms1_eager;
        tot_m1_graph += ms1_graph;
        tot_m4 += ms4;
        if (si <= 3) { unf_gdp_m1 += ms1_graph; unf_gdp_m4 += ms4; }
        if (si == 5 || si == 6 || si == 7 || si == 10) { unf_dsa_m1 += ms1_graph; unf_dsa_m4 += ms4; }
        if (si == 11 || si == 12) { unf_shexp_m1 += ms1_graph; unf_shexp_m4 += ms4; }
        if (si == 13 || si == 14) { unf_dense_m1 += ms1_graph; unf_dense_m4 += ms4; }

        std::printf("  %-12s %5dx%-5d %db (x%2d, %6.1f MB): M=1 Eager %6.3f ms | Graph %6.3f ms (%5.1f GB/s) | M=4 %6.3f ms (%5.1f GB/s)\n",
                    sh.name, sh.rows, sh.cols, sh.bits, sh.count, group_mb,
                    ms1_eager, ms1_graph, (group_mb / 1e3) / (ms1_graph / 1e3),
                    ms4, (group_mb / 1e3) / (ms4 / 1e3));

        for (int c = 0; c < copies; ++c) {
            chk(cudaFree(dt[size_t(c)]), "f"); chk(cudaFree(dsu[size_t(c)]), "f"); chk(cudaFree(dsv[size_t(c)]), "f");
        }
    }

    // EXL3-6b LM Head (262144 x 3072): linear vs zero-materialization fused argmax
    double lm_m1_graph = 0.0, lm_argmax_graph = 0.0, lm_m4 = 0.0;
    {
        constexpr int V = 262144, H = 3072, BITS = 6;
        const size_t t_bytes = (size_t(H) / 16ULL) * (size_t(V) / 16ULL) * size_t(BITS) * 16ULL * sizeof(uint16_t);
        uint16_t* dt = nullptr; half *dsu = nullptr, *dsv = nullptr;
        float* d_am_sc = nullptr; int32_t* d_am_out = nullptr;
        chk(cudaMalloc(&dt, t_bytes), "lm t");
        chk(cudaMalloc(&dsu, size_t(H) * sizeof(half)), "lm su");
        chk(cudaMalloc(&dsv, size_t(V) * sizeof(half)), "lm sv");
        chk(cudaMalloc(&d_am_sc, size_t(V / 64) * sizeof(float)), "lm am sc");
        chk(cudaMalloc(&d_am_out, sizeof(int32_t)), "lm am out");
        chk(cudaMemset(dt, 0x55, t_bytes), "lm t set");
        chk(cudaMemset(dsu, 0x3C, size_t(H) * sizeof(half)), "lm su set");
        chk(cudaMemset(dsv, 0x3C, size_t(V) * sizeof(half)), "lm sv set");
        hf::Exl3Linear w{dt, dsu, dsv, H, V, BITS};

        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "lm cap");
        launch_exl3_matrix_linear(w, d_x, d_y, 1, false, d_ws, stream);
        chk(cudaStreamEndCapture(stream, &g), "lm end");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "lm inst");
        chk(cudaGraphDestroy(g), "lm dg");
        lm_m1_graph = bench_gpu_ms(5, 20, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "lm launch"); });
        chk(cudaGraphExecDestroy(ge), "lm dge");

        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "lm am cap");
        launch_exl3_matrix_argmax(w, d_x, d_am_sc, d_am_out, d_ws, stream);
        chk(cudaStreamEndCapture(stream, &g), "lm am end");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "lm am inst");
        chk(cudaGraphDestroy(g), "lm am dg");
        lm_argmax_graph = bench_gpu_ms(5, 20, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "lm am launch"); });
        chk(cudaGraphExecDestroy(ge), "lm am dge");

        lm_m4 = bench_gpu_ms(5, 20, stream, [&](int) {
            launch_exl3_matrix_linear(w, d_x, d_y, 4, false, d_ws, stream);
        });

        // 32K Adaptive WHT-128 Block Shortlist (256 blocks = 2,048 16-row tiles = 75.5 MB, 0 extra VRAM!)
        constexpr int kSlBlocks = 256;
        std::vector<int32_t> h_sl_blks(kSlBlocks);
        for (int b = 0; b < kSlBlocks; ++b) h_sl_blks[size_t(b)] = b * 7; // spread across vocab
        int32_t* d_sl_blks = nullptr;
        float *d_am_sc3 = nullptr, *d_prob_out = nullptr;
        chk(cudaMalloc(&d_sl_blks, size_t(kSlBlocks) * sizeof(int32_t)), "sl blks");
        chk(cudaMalloc(&d_am_sc3, size_t(V / 128) * 3 * sizeof(float)), "am sc3");
        chk(cudaMalloc(&d_prob_out, sizeof(float)), "prob out");
        chk(cudaMemcpy(d_sl_blks, h_sl_blks.data(), size_t(kSlBlocks) * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d sl blks");

        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "lm sl cap");
        launch_exl3_matrix_argmax_prob(w, d_x, d_am_sc3, d_am_out, d_prob_out, d_ws, stream, d_sl_blks, kSlBlocks);
        chk(cudaStreamEndCapture(stream, &g), "lm sl end");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "lm sl inst");
        chk(cudaGraphDestroy(g), "lm sl dg");
        const double lm_sl32k_graph = bench_gpu_ms(5, 30, stream, [&](int) {
            chk(cudaGraphLaunch(ge, stream), "lm sl launch");
        });
        chk(cudaGraphExecDestroy(ge), "lm sl dge");

        const double lm_mb = double(t_bytes) / 1e6;
        const double sl_mb = lm_mb * double(kSlBlocks) / double(V / 128);
        std::printf("  %-12s %6dx%-4d 6b (x 1, %6.1f MB): M=1 Logits %6.3f ms (%5.1f GB/s) | Argmax %6.3f ms (%5.1f GB/s) | M=4 %6.3f ms (%5.1f GB/s)\n",
                    "lm_head", V, H, lm_mb,
                    lm_m1_graph, (lm_mb / 1e3) / (lm_m1_graph / 1e3),
                    lm_argmax_graph, (lm_mb / 1e3) / (lm_argmax_graph / 1e3),
                    lm_m4, (lm_mb / 1e3) / (lm_m4 / 1e3));
        std::printf("  %-12s  32768x%-4d 6b (256 blk, %4.1f MB): Draft Argmax+Prob %6.3f ms (%5.1f GB/s, %.2fx faster vs 262K!)\n",
                    "lm_sl32k", H, sl_mb,
                    lm_sl32k_graph, (sl_mb / 1e3) / (lm_sl32k_graph / 1e3),
                    lm_argmax_graph / lm_sl32k_graph);
        chk(cudaFree(d_sl_blks), "f"); chk(cudaFree(d_am_sc3), "f"); chk(cudaFree(d_prob_out), "f");
        chk(cudaFree(dt), "f"); chk(cudaFree(dsu), "f"); chk(cudaFree(dsv), "f");
        chk(cudaFree(d_am_sc), "f"); chk(cudaFree(d_am_out), "f");
    }

    // Fused Multi-Output Backbone Projections (exact NemoChonkEngine::run_mixer path!)
    //   1) 32x GDP Fused 4-out (wq 3072 + wk 9216 + wv 4608 + wo_gate 1536, 4b, 908.0 MB)
    //   2)  8x DSA Fused 4-out (wq 4096 + wk 256 + wv 256 + idx_wk 128, 5b, 73.0 MB)
    double fused_gdp_m1 = 0.0, fused_gdp_m4 = 0.0;
    double fused_dsa_m1 = 0.0, fused_dsa_m4 = 0.0;
    {
        auto bench_multi = [&](const char* label, const int rows[4], int K, int bits, int count_layers,
                               double& out_m1_graph, double& out_m4) {
            size_t tot_layer_bytes = 0;
            size_t tb[4], sb_su = size_t(K) * sizeof(half), sb_sv[4];
            for (int p = 0; p < 4; ++p) {
                tb[p] = (size_t(K) / 16ULL) * (size_t(rows[p]) / 16ULL) * size_t(bits) * 16ULL * sizeof(uint16_t);
                sb_sv[p] = size_t(rows[p]) * sizeof(half);
                tot_layer_bytes += tb[p] + sb_su + sb_sv[p];
            }
            const int copies = std::max(1, std::min(count_layers, static_cast<int>((160ULL << 20) / std::max<size_t>(1, tot_layer_bytes)) + 1));
            std::vector<std::array<uint16_t*, 4>> dt(static_cast<size_t>(copies));
            std::vector<std::array<half*, 4>> dsu(static_cast<size_t>(copies)), dsv(static_cast<size_t>(copies));
            for (int c = 0; c < copies; ++c) {
                for (int p = 0; p < 4; ++p) {
                    chk(cudaMalloc(&dt[size_t(c)][p], tb[p]), "fm t");
                    chk(cudaMalloc(&dsu[size_t(c)][p], sb_su), "fm su");
                    chk(cudaMalloc(&dsv[size_t(c)][p], sb_sv[p]), "fm sv");
                    chk(cudaMemset(dt[size_t(c)][p], 0x55, tb[p]), "fm mt");
                    chk(cudaMemset(dsu[size_t(c)][p], 0x3C, sb_su), "fm msu");
                    chk(cudaMemset(dsv[size_t(c)][p], 0x3C, sb_sv[p]), "fm msv");
                }
            }
            float* ys[4] = {
                d_y,
                d_y + size_t(4) * size_t(rows[0]),
                d_y + size_t(4) * size_t(rows[0] + rows[1]),
                d_y + size_t(4) * size_t(rows[0] + rows[1] + rows[2]),
            };

            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "fm cap");
            for (int i = 0; i < count_layers; ++i) {
                const int c = i % copies;
                hf::Exl3Linear w0{dt[size_t(c)][0], dsu[size_t(c)][0], dsv[size_t(c)][0], K, rows[0], bits};
                hf::Exl3Linear w1{dt[size_t(c)][1], dsu[size_t(c)][1], dsv[size_t(c)][1], K, rows[1], bits};
                hf::Exl3Linear w2{dt[size_t(c)][2], dsu[size_t(c)][2], dsv[size_t(c)][2], K, rows[2], bits};
                hf::Exl3Linear w3{dt[size_t(c)][3], dsu[size_t(c)][3], dsv[size_t(c)][3], K, rows[3], bits};
                const hf::Exl3Linear* ws[4] = {&w0, &w1, &w2, &w3};
                launch_exl3_matrix_linear_multi(ws, ys, 4, d_x, 1, d_ws, stream);
            }
            chk(cudaStreamEndCapture(stream, &g), "fm end");
            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "fm inst");
            chk(cudaGraphDestroy(g), "fm dg");
            out_m1_graph = bench_gpu_ms(5, 20, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "fm launch"); });
            chk(cudaGraphExecDestroy(ge), "fm dge");

            out_m4 = bench_gpu_ms(3, 15, stream, [&](int) {
                for (int i = 0; i < count_layers; ++i) {
                    const int c = i % copies;
                    hf::Exl3Linear w0{dt[size_t(c)][0], dsu[size_t(c)][0], dsv[size_t(c)][0], K, rows[0], bits};
                    hf::Exl3Linear w1{dt[size_t(c)][1], dsu[size_t(c)][1], dsv[size_t(c)][1], K, rows[1], bits};
                    hf::Exl3Linear w2{dt[size_t(c)][2], dsu[size_t(c)][2], dsv[size_t(c)][2], K, rows[2], bits};
                    hf::Exl3Linear w3{dt[size_t(c)][3], dsu[size_t(c)][3], dsv[size_t(c)][3], K, rows[3], bits};
                    const hf::Exl3Linear* ws[4] = {&w0, &w1, &w2, &w3};
                    launch_exl3_matrix_linear_multi(ws, ys, 4, d_x, 4, d_ws, stream);
                }
            });

            const double grp_mb = double(tot_layer_bytes) * double(count_layers) / 1e6;
            std::printf("  %-26s (x%2d, %6.1f MB): M=1 Graph %6.3f ms (%5.1f GB/s) | M=4 %6.3f ms (%5.1f GB/s)\n",
                        label, count_layers, grp_mb,
                        out_m1_graph, (grp_mb / 1e3) / (out_m1_graph / 1e3),
                        out_m4, (grp_mb / 1e3) / (out_m4 / 1e3));

            for (int c = 0; c < copies; ++c) {
                for (int p = 0; p < 4; ++p) {
                    chk(cudaFree(dt[size_t(c)][p]), "f");
                    chk(cudaFree(dsu[size_t(c)][p]), "f");
                    chk(cudaFree(dsv[size_t(c)][p]), "f");
                }
            }
        };
        const int gdp_rows[4] = {3072, 9216, 4608, 1536};
        const int dsa_rows[4] = {4096, 256, 256, 128};
        std::printf("  --- Fused Multi-Output Backbone Projections (live NemoChonkEngine path) ---\n");
        bench_multi("GDP_4out(wq+wk+wv+wog) 4b", gdp_rows, 3072, 4, 32, fused_gdp_m1, fused_gdp_m4);
        bench_multi("DSA_4out(wq+wk+wv+ik)  5b", dsa_rows, 3072, 5,  8, fused_dsa_m1, fused_dsa_m4);
    }

    // Fused FFN (w1 + ClampedReLU2 + w2.suh + WHT-128 + prerotated w2): 28x SharedExp + 4x Dense
    double fused_shexp_m1 = 0.0, fused_shexp_m4 = 0.0;
    double fused_dense_m1 = 0.0, fused_dense_m4 = 0.0;
    {
        auto bench_ffn = [&](const char* label, int H, int FF, int bits, int count_layers,
                             double& out_m1_graph, double& out_m4) {
            const size_t t1_b = (size_t(H) / 16ULL) * (size_t(FF) / 16ULL) * size_t(bits) * 16ULL * sizeof(uint16_t);
            const size_t t2_b = (size_t(FF) / 16ULL) * (size_t(H) / 16ULL) * size_t(bits) * 16ULL * sizeof(uint16_t);
            const size_t su1_b = size_t(H) * sizeof(half), sv1_b = size_t(FF) * sizeof(half);
            const size_t su2_b = size_t(FF) * sizeof(half), sv2_b = size_t(H) * sizeof(half);
            const size_t layer_b = t1_b + t2_b + su1_b + sv1_b + su2_b + sv2_b;
            const int copies = std::max(1, std::min(count_layers, static_cast<int>((160ULL << 20) / std::max<size_t>(1, layer_b)) + 1));
            std::vector<uint16_t*> dt1(copies), dt2(copies);
            std::vector<half*> dsu1(copies), dsv1(copies), dsu2(copies), dsv2(copies);
            for (int c = 0; c < copies; ++c) {
                chk(cudaMalloc(&dt1[size_t(c)], t1_b), "ffn t1");
                chk(cudaMalloc(&dt2[size_t(c)], t2_b), "ffn t2");
                chk(cudaMalloc(&dsu1[size_t(c)], su1_b), "ffn su1");
                chk(cudaMalloc(&dsv1[size_t(c)], sv1_b), "ffn sv1");
                chk(cudaMalloc(&dsu2[size_t(c)], su2_b), "ffn su2");
                chk(cudaMalloc(&dsv2[size_t(c)], sv2_b), "ffn sv2");
                chk(cudaMemset(dt1[size_t(c)], 0x55, t1_b), "m");
                chk(cudaMemset(dt2[size_t(c)], 0x55, t2_b), "m");
                chk(cudaMemset(dsu1[size_t(c)], 0x3C, su1_b), "m");
                chk(cudaMemset(dsv1[size_t(c)], 0x3C, sv1_b), "m");
                chk(cudaMemset(dsu2[size_t(c)], 0x3C, su2_b), "m");
                chk(cudaMemset(dsv2[size_t(c)], 0x3C, sv2_b), "m");
            }
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "ffn cap");
            for (int i = 0; i < count_layers; ++i) {
                const int c = i % copies;
                hf::Exl3Linear w1{dt1[size_t(c)], dsu1[size_t(c)], dsv1[size_t(c)], H, FF, bits};
                hf::Exl3Linear w2{dt2[size_t(c)], dsu2[size_t(c)], dsv2[size_t(c)], FF, H, bits};
                launch_exl3_ffn_clamped_relu2(w1, w2, d_x, d_y, 1, 8.0f, d_ws, stream);
            }
            chk(cudaStreamEndCapture(stream, &g), "ffn end");
            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "ffn inst");
            chk(cudaGraphDestroy(g), "ffn dg");
            out_m1_graph = bench_gpu_ms(5, 20, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "ffn launch"); });
            chk(cudaGraphExecDestroy(ge), "ffn dge");

            out_m4 = bench_gpu_ms(3, 15, stream, [&](int) {
                for (int i = 0; i < count_layers; ++i) {
                    const int c = i % copies;
                    hf::Exl3Linear w1{dt1[size_t(c)], dsu1[size_t(c)], dsv1[size_t(c)], H, FF, bits};
                    hf::Exl3Linear w2{dt2[size_t(c)], dsu2[size_t(c)], dsv2[size_t(c)], FF, H, bits};
                    launch_exl3_ffn_clamped_relu2(w1, w2, d_x, d_y, 4, 8.0f, d_ws, stream);
                }
            });
            const double grp_mb = double(layer_b) * double(count_layers) / 1e6;
            std::printf("  %-26s (x%2d, %6.1f MB): M=1 Graph %6.3f ms (%5.1f GB/s) | M=4 %6.3f ms (%5.1f GB/s)\n",
                        label, count_layers, grp_mb,
                        out_m1_graph, (grp_mb / 1e3) / (out_m1_graph / 1e3),
                        out_m4, (grp_mb / 1e3) / (out_m4 / 1e3));
            for (int c = 0; c < copies; ++c) {
                chk(cudaFree(dt1[size_t(c)]), "f"); chk(cudaFree(dt2[size_t(c)]), "f");
                chk(cudaFree(dsu1[size_t(c)]), "f"); chk(cudaFree(dsv1[size_t(c)]), "f");
                chk(cudaFree(dsu2[size_t(c)]), "f"); chk(cudaFree(dsv2[size_t(c)]), "f");
            }
        };
        bench_ffn("SharedExp_FFN(w1+relu2+w2)", 3072,  4096, 5, 28, fused_shexp_m1, fused_shexp_m4);
        bench_ffn("Dense_FFN(w1+relu2+w2)",     3072, 12288, 5,  4, fused_dense_m1, fused_dense_m4);
    }

    // Recompute effective live-engine total replacing separate GDP 4-out, DSA 4-out, SharedExp FFN & Dense FFN
    const double live_bb_m1 = tot_m1_graph - unf_gdp_m1 - unf_dsa_m1 - unf_shexp_m1 - unf_dense_m1
                            + fused_gdp_m1 + fused_dsa_m1 + fused_shexp_m1 + fused_dense_m1;
    const double live_bb_m4 = tot_m4       - unf_gdp_m4 - unf_dsa_m4 - unf_shexp_m4 - unf_dense_m4
                            + fused_gdp_m4 + fused_dsa_m4 + fused_shexp_m4 + fused_dense_m4;
    std::printf("  ==> TOTAL EXL3 Backbone (Unfused, %.1f MB):  M=1 Eager = %.3f ms | M=1 Graph = %.3f ms (%5.1f GB/s) | M=4 = %.3f ms\n",
                tot_weight_mb, tot_m1_eager, tot_m1_graph, (tot_weight_mb / 1e3) / (tot_m1_graph / 1e3), tot_m4);
    std::printf("  ==> TOTAL EXL3 Backbone (Live Fused, %.1f MB): M=1 Graph = %.3f ms (%5.1f GB/s) | M=4 = %.3f ms (%5.1f GB/s)\n",
                tot_weight_mb, live_bb_m1, (tot_weight_mb / 1e3) / (live_bb_m1 / 1e3),
                live_bb_m4, (tot_weight_mb / 1e3) / (live_bb_m4 / 1e3));
    std::printf("  ==> TOTAL EXL3 Backbone + LM-Head-6b (Live): M=1 Logits = %.3f ms | M=1 Argmax = %.3f ms | M=4 = %.3f ms (vs Q4Sym32 4.43 / 10.45 ms)\n",
                live_bb_m1 + lm_m1_graph, live_bb_m1 + lm_argmax_graph, live_bb_m4 + lm_m4);

    chk(cudaFree(d_ws), "f"); chk(cudaFree(d_x), "f"); chk(cudaFree(d_y), "f");
    chk(cudaStreamDestroy(stream), "destroy bb stream");
}

void bench_sparse_w2_and_q4_shortlist() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "sw2 stream");

    // A. 86%-Sparse Column-Major MXFP4 W2 vs Row-Major MXFP4 W2 (L=768, FF=4096, pool=128 experts -> 427 MiB)
    {
        constexpr int L = 768, FF = 4096, kPool = 128, kSets = 12, kMaxK = 10;
        const size_t q_bytes = size_t(L) * (FF / 2);
        const size_t s_bytes = size_t(L) * (FF / 32);
        std::printf("\n=== [10A] 86%%-Sparse MXFP4 W2 Benchmark (L=%d, FF=%d, pool=%d experts, random 86%% exact zeros) ===\n",
                    L, FF, kPool);

        std::vector<uint8_t*> dq_row(kPool), ds_row(kPool), dq_col(kPool), ds_col(kPool);
        std::vector<uint8_t> hq(q_bytes, 0x55), hs(s_bytes, 126);
        for (int e = 0; e < kPool; ++e) {
            chk(cudaMalloc(&dq_row[size_t(e)], q_bytes), "qr");
            chk(cudaMalloc(&ds_row[size_t(e)], s_bytes), "sr");
            chk(cudaMalloc(&dq_col[size_t(e)], q_bytes), "qc");
            chk(cudaMalloc(&ds_col[size_t(e)], s_bytes), "sc");
            chk(cudaMemcpy(dq_row[size_t(e)], hq.data(), q_bytes, cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(ds_row[size_t(e)], hs.data(), s_bytes, cudaMemcpyHostToDevice), "h2d");
            launch_mxfp4_w2_transpose_gpu(dq_row[size_t(e)], ds_row[size_t(e)], dq_col[size_t(e)], ds_col[size_t(e)], L, FF, stream);
        }

        std::vector<Mxfp4MoeM1Desc> h_row_d(kSets), h_col_d(kSets);
        for (int s = 0; s < kSets; ++s) {
            for (int k = 0; k < kMaxK; ++k) {
                const int eid = (s * kMaxK + k) % kPool;
                h_row_d[size_t(s)].w2_q[k] = dq_row[size_t(eid)];
                h_row_d[size_t(s)].w2_s[k] = ds_row[size_t(eid)];
                h_row_d[size_t(s)].w[k] = 0.25f;
                h_col_d[size_t(s)].w2_q[k] = dq_col[size_t(eid)];
                h_col_d[size_t(s)].w2_s[k] = ds_col[size_t(eid)];
                h_col_d[size_t(s)].w[k] = 0.25f;
            }
        }
        Mxfp4MoeM1Desc *d_row_d = nullptr, *d_col_d = nullptr;
        int32_t *d_k4 = nullptr, *d_k10 = nullptr;
        float *d_inter = nullptr, *d_is = nullptr, *d_part = nullptr, *d_y = nullptr;
        int8_t* d_iq = nullptr;
        chk(cudaMalloc(&d_row_d, kSets * sizeof(Mxfp4MoeM1Desc)), "rd");
        chk(cudaMalloc(&d_col_d, kSets * sizeof(Mxfp4MoeM1Desc)), "cd");
        chk(cudaMalloc(&d_k4, sizeof(int32_t)), "k4"); chk(cudaMalloc(&d_k10, sizeof(int32_t)), "k10");
        chk(cudaMalloc(&d_inter, kMaxK * FF * sizeof(float)), "inter");
        chk(cudaMalloc(&d_iq, kMaxK * FF), "iq");
        chk(cudaMalloc(&d_is, kMaxK * (FF / 32) * sizeof(float)), "is");
        chk(cudaMalloc(&d_part, mxfp4_moe_w2_sparse_part_elems(kMaxK, L, FF) * sizeof(float)), "part");
        chk(cudaMalloc(&d_y, L * sizeof(float)), "y");
        chk(cudaMemcpy(d_row_d, h_row_d.data(), kSets * sizeof(Mxfp4MoeM1Desc), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_col_d, h_col_d.data(), kSets * sizeof(Mxfp4MoeM1Desc), cudaMemcpyHostToDevice), "h2d");
        const int32_t v4 = 4, v10 = 10;
        chk(cudaMemcpy(d_k4, &v4, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_k10, &v10, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");

        // Independent random 86% exact zeros (realistic ClampedReLU2 distribution!)
        std::vector<float> h_inter(kMaxK * FF, 0.0f);
        uint32_t rng = 1337u;
        for (size_t i = 0; i < h_inter.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            if ((rng % 100u) < 14u) h_inter[i] = 0.5f;
        }
        chk(cudaMemcpy(d_inter, h_inter.data(), h_inter.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d inter");

        auto bench_k = [&](int K_act, const int32_t* d_kptr) {
            const double row_ms = bench_gpu_ms(5, 40, stream, [&](int it) {
                const Mxfp4MoeM1Desc* dp = d_row_d + (it % kSets);
                launch_mxfp4_quant_act_int8_active(d_inter, d_iq, d_is, d_kptr, K_act, FF, stream);
                launch_mxfp4_moe_w2_accum_m1(dp, d_kptr, d_iq, d_is, d_y, K_act, L, FF, stream, false, 0.0f);
            });
            const double col_ms = bench_gpu_ms(5, 40, stream, [&](int it) {
                const Mxfp4MoeM1Desc* dp = d_col_d + (it % kSets);
                launch_mxfp4_moe_w2_sparse_m1(dp, d_kptr, d_inter, d_part, d_y, K_act, L, FF, stream, false);
            });
            std::printf("  K=%2d W2 only: Row-Major+Quant = %.4f ms | Sparse Col-Major (86%% zero) = %.4f ms (%.2fx faster, %.3f ms saved x 28L = %.2f ms/tok)\n",
                        K_act, row_ms, col_ms, row_ms / col_ms, row_ms - col_ms, (row_ms - col_ms) * 28.0);
        };
        bench_k(4, d_k4);
        bench_k(10, d_k10);

        const double tr_ms = bench_gpu_ms(5, 50, stream, [&](int it) {
            const int e = it % kPool;
            launch_mxfp4_w2_transpose_gpu(dq_row[size_t(e)], ds_row[size_t(e)], dq_col[size_t(e)], ds_col[size_t(e)], L, FF, stream);
        });
        std::printf("  GPU W2 Transpose (1 expert, 1.67 MB): %.4f ms (%.1f us)\n", tr_ms, tr_ms * 1000.0);

        for (int e = 0; e < kPool; ++e) {
            chk(cudaFree(dq_row[size_t(e)]), "f"); chk(cudaFree(ds_row[size_t(e)]), "f");
            chk(cudaFree(dq_col[size_t(e)]), "f"); chk(cudaFree(ds_col[size_t(e)]), "f");
        }
        chk(cudaFree(d_row_d), "f"); chk(cudaFree(d_col_d), "f");
        chk(cudaFree(d_k4), "f"); chk(cudaFree(d_k10), "f");
        chk(cudaFree(d_inter), "f"); chk(cudaFree(d_iq), "f"); chk(cudaFree(d_is), "f");
        chk(cudaFree(d_part), "f"); chk(cudaFree(d_y), "f");
    }

    // B. Q4Sym32 32K Shortlist (Gathered 54 MiB vs Indirect 0 MiB vs Full 262K 432 MiB)
    {
        constexpr int V = 262144, H = 3072, S = 32768;
        std::printf("\n=== [10B] Q4Sym32 32K Draft Shortlist Benchmark (V=%d -> S=%d, H=%d) ===\n", V, S, H);
        uint8_t *dq = nullptr, *dsl_q = nullptr;
        uint16_t *ds = nullptr, *dsl_s = nullptr;
        float *dx = nullptr, *dsv = nullptr, *dse = nullptr, *dprob = nullptr;
        int32_t *dsi = nullptr, *dout = nullptr, *dsl_ids = nullptr;
        const int nb = q4_trunk_argmax_scratch_elems(V);
        chk(cudaMalloc(&dq, q4_trunk_q4_bytes(V, H)), "q");
        chk(cudaMalloc(&ds, q4_trunk_scale_bytes(V, H)), "s");
        chk(cudaMalloc(&dsl_q, q4_trunk_q4_bytes(S, H)), "sq");
        chk(cudaMalloc(&dsl_s, q4_trunk_scale_bytes(S, H)), "ss");
        chk(cudaMalloc(&dx, H * sizeof(float)), "x");
        chk(cudaMalloc(&dsv, nb * sizeof(float)), "sv");
        chk(cudaMalloc(&dsi, nb * sizeof(int32_t)), "si");
        chk(cudaMalloc(&dse, nb * sizeof(float)), "se");
        chk(cudaMalloc(&dout, sizeof(int32_t)), "out");
        chk(cudaMalloc(&dprob, sizeof(float)), "prob");
        chk(cudaMalloc(&dsl_ids, S * sizeof(int32_t)), "ids");
        chk(cudaMemset(dq, 0x79, q4_trunk_q4_bytes(V, H)), "m");
        chk(cudaMemset(ds, 0x3C, q4_trunk_scale_bytes(V, H)), "m");
        chk(cudaMemset(dx, 0, H * sizeof(float)), "m");

        std::vector<int32_t> h_ids(S);
        for (int i = 0; i < S; ++i) h_ids[size_t(i)] = i * 7;
        chk(cudaMemcpy(dsl_ids, h_ids.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");

        Q4TrunkWeight w_full{dq, ds, V, H};
        Q4TrunkWeight w_sl{dsl_q, dsl_s, S, H};
        const double gather_ms = bench_gpu_ms(5, 30, stream, [&](int) {
            launch_q4_trunk_gather_rows(w_full, dsl_ids, S, w_sl, stream);
        });
        const double full_ms = bench_gpu_ms(5, 25, stream, [&](int) {
            launch_q4_trunk_gemv_argmax_prob_f32(w_full, dx, dout, dprob, dsv, dsi, dse, stream);
        });
        const double sl_gather_ms = bench_gpu_ms(5, 40, stream, [&](int) {
            launch_q4_trunk_gemv_argmax_prob_f32(w_sl, dx, dout, dprob, dsv, dsi, dse, stream, dsl_ids, S, false);
        });
        const double sl_indir_ms = bench_gpu_ms(5, 40, stream, [&](int) {
            launch_q4_trunk_gemv_argmax_prob_f32(w_full, dx, dout, dprob, dsv, dsi, dse, stream, dsl_ids, S, true);
        });
        std::printf("  Full 262K Q4 Argmax+Prob     : %6.3f ms (452.9 MB)\n", full_ms);
        std::printf("  32K Q4 Gathered Argmax+Prob  : %6.3f ms ( 56.6 MB, %.2fx faster | gather=%.3f ms)\n",
                    sl_gather_ms, full_ms / sl_gather_ms, gather_ms);
        std::printf("  32K Q4 Indirect Argmax+Prob  : %6.3f ms (  0.1 MB extra VRAM, %.2fx faster)\n",
                    sl_indir_ms, full_ms / sl_indir_ms);

        chk(cudaFree(dq), "f"); chk(cudaFree(ds), "f");
        chk(cudaFree(dsl_q), "f"); chk(cudaFree(dsl_s), "f");
        chk(cudaFree(dx), "f"); chk(cudaFree(dsv), "f"); chk(cudaFree(dsi), "f");
        chk(cudaFree(dse), "f"); chk(cudaFree(dout), "f"); chk(cudaFree(dprob), "f");
        chk(cudaFree(dsl_ids), "f");
    }

    chk(cudaStreamDestroy(stream), "destroy sw2 stream");
}

void bench_gdp_and_wr_95b() {
    using namespace hf::nemochonk;
    std::printf("\n=== [11] 32x GDP Householder-3 + Fused w_decay/w_beta + 80x Wide-Residual Benchmark ===\n");
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "gdp bench stream");

    // GPU clock warmup
    {
        float* dw = nullptr;
        chk(cudaMalloc(&dw, 32ULL << 20), "gdp warm");
        for (int i = 0; i < 16; ++i) chk(cudaMemsetAsync(dw, i, 32ULL << 20, stream), "warm memset");
        chk(cudaStreamSynchronize(stream), "warm sync");
        chk(cudaFree(dw), "free warm");
    }

    // 1) 32x GDP Householder-3 recurrence (24 V-heads x 128 DK x 64 DV, R=3)
    {
        constexpr int kLayers = 32, H_QK = 24, H_V = 24, DK = 128, DV = 64, R = 3;
        const size_t qkv_dim = size_t(H_QK) * DK + size_t(H_QK) * R * DK + size_t(H_V) * R * DV;
        const size_t state_elems = size_t(H_V) * DV * DK; // 196608 floats = 786 KB/layer, 32L = 25.2 MB
        float *d_qkv = nullptr, *d_g = nullptr, *d_beta = nullptr, *d_state = nullptr, *d_out = nullptr, *d_hist = nullptr;
        chk(cudaMalloc(&d_qkv, size_t(4) * qkv_dim * sizeof(float)), "qkv");
        chk(cudaMalloc(&d_g, size_t(4) * H_V * sizeof(float)), "g");
        chk(cudaMalloc(&d_beta, size_t(4) * H_V * R * sizeof(float)), "beta");
        chk(cudaMalloc(&d_state, size_t(kLayers) * state_elems * sizeof(float)), "state");
        chk(cudaMalloc(&d_out, size_t(4) * H_V * DV * sizeof(float)), "out");
        chk(cudaMalloc(&d_hist, size_t(3) * state_elems * sizeof(float)), "hist");
        chk(cudaMemset(d_qkv, 0x3D, size_t(4) * qkv_dim * sizeof(float)), "m");
        chk(cudaMemset(d_g, 0, size_t(4) * H_V * sizeof(float)), "m");
        chk(cudaMemset(d_beta, 0, size_t(4) * H_V * R * sizeof(float)), "m");
        chk(cudaMemset(d_state, 0, size_t(kLayers) * state_elems * sizeof(float)), "m");

        const double m1_eager = bench_gpu_ms(5, 30, stream, [&](int) {
            for (int l = 0; l < kLayers; ++l) {
                launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, d_state + size_t(l) * state_elems, d_out,
                                         1, H_QK, H_V, DK, DV, R, stream);
            }
        });
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "gdp cap");
        for (int l = 0; l < kLayers; ++l) {
            launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, d_state + size_t(l) * state_elems, d_out,
                                     1, H_QK, H_V, DK, DV, R, stream);
        }
        chk(cudaStreamEndCapture(stream, &g), "gdp end");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "gdp inst");
        chk(cudaGraphDestroy(g), "gdp dg");
        const double m1_graph = bench_gpu_ms(5, 40, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "gdp gl"); });
        chk(cudaGraphExecDestroy(ge), "gdp dge");

        const double m4_eager = bench_gpu_ms(5, 30, stream, [&](int) {
            for (int l = 0; l < kLayers; ++l) {
                launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, d_state + size_t(l) * state_elems, d_out,
                                         4, H_QK, H_V, DK, DV, R, stream, d_hist, state_elems);
            }
        });
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "gdp4 cap");
        for (int l = 0; l < kLayers; ++l) {
            launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, d_state + size_t(l) * state_elems, d_out,
                                     4, H_QK, H_V, DK, DV, R, stream, d_hist, state_elems);
        }
        chk(cudaStreamEndCapture(stream, &g), "gdp4 end");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "gdp4 inst");
        chk(cudaGraphDestroy(g), "gdp4 dg");
        const double m4_graph = bench_gpu_ms(5, 40, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "gdp4 gl"); });
        chk(cudaGraphExecDestroy(ge), "gdp4 dge");

        std::printf("  32x GDP H3 (24x128x64, R=3): M=1 Eager %6.3f ms | M=1 Graph %6.3f ms (%.1f us/L) | M=4 Eager %6.3f ms | M=4 Graph %6.3f ms\n",
                    m1_eager, m1_graph, m1_graph * 1000.0 / kLayers, m4_eager, m4_graph);
        chk(cudaFree(d_qkv), "f"); chk(cudaFree(d_g), "f"); chk(cudaFree(d_beta), "f");
        chk(cudaFree(d_state), "f"); chk(cudaFree(d_out), "f"); chk(cudaFree(d_hist), "f");
    }

    // 1b) 32x GDP H3 M=512 prefill (chunk-pipelined vs serial)
    {
        constexpr int kLayers = 32, H_QK = 24, H_V = 24, DK = 128, DV = 64, R = 3, M = 512;
        const size_t qkv_dim = size_t(H_QK) * DK + size_t(H_QK) * R * DK + size_t(H_V) * R * DV;
        const size_t state_elems = size_t(H_V) * DV * DK;
        float *d_qkv = nullptr, *d_g = nullptr, *d_beta = nullptr, *d_state = nullptr, *d_out = nullptr;
        chk(cudaMalloc(&d_qkv, size_t(M) * qkv_dim * sizeof(float)), "qkv512");
        chk(cudaMalloc(&d_g, size_t(M) * H_V * sizeof(float)), "g512");
        chk(cudaMalloc(&d_beta, size_t(M) * H_V * R * sizeof(float)), "b512");
        chk(cudaMalloc(&d_state, size_t(kLayers) * state_elems * sizeof(float)), "st512");
        chk(cudaMalloc(&d_out, size_t(M) * H_V * DV * sizeof(float)), "out512");
        chk(cudaMemset(d_qkv, 0x3D, size_t(M) * qkv_dim * sizeof(float)), "m");
        chk(cudaMemset(d_g, 0, size_t(M) * H_V * sizeof(float)), "m");
        chk(cudaMemset(d_beta, 0, size_t(M) * H_V * R * sizeof(float)), "m");
        chk(cudaMemset(d_state, 0, size_t(kLayers) * state_elems * sizeof(float)), "m");
        const double m512_ms = bench_gpu_ms(3, 12, stream, [&](int) {
            for (int l = 0; l < kLayers; ++l) {
                launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, d_state + size_t(l) * state_elems, d_out,
                                         M, H_QK, H_V, DK, DV, R, stream);
            }
        });
        std::printf("  32x GDP H3 M=512 Prefill   : %6.3f ms (%.3f ms/L)\n", m512_ms, m512_ms / kLayers);
        chk(cudaFree(d_qkv), "f"); chk(cudaFree(d_g), "f"); chk(cudaFree(d_beta), "f");
        chk(cudaFree(d_state), "f"); chk(cudaFree(d_out), "f");
    }

    // 2) 32x w_decay (24x3072 BF16) + w_beta (72x3072 BF16): Unfused vs Fused Pair
    {
        constexpr int kLayers = 32, H = 3072, R1 = 24, R2 = 72;
        uint16_t *dw1 = nullptr, *dw2 = nullptr;
        float *dx = nullptr, *dy1 = nullptr, *dy2 = nullptr;
        const size_t w1_e = size_t(R1) * H, w2_e = size_t(R2) * H;
        chk(cudaMalloc(&dw1, size_t(kLayers) * w1_e * sizeof(uint16_t)), "w1");
        chk(cudaMalloc(&dw2, size_t(kLayers) * w2_e * sizeof(uint16_t)), "w2");
        chk(cudaMalloc(&dx, size_t(4) * H * sizeof(float)), "x");
        chk(cudaMalloc(&dy1, size_t(4) * R1 * sizeof(float)), "y1");
        chk(cudaMalloc(&dy2, size_t(4) * R2 * sizeof(float)), "y2");
        chk(cudaMemset(dw1, 0x3C, size_t(kLayers) * w1_e * sizeof(uint16_t)), "m");
        chk(cudaMemset(dw2, 0x3C, size_t(kLayers) * w2_e * sizeof(uint16_t)), "m");
        chk(cudaMemset(dx, 0, size_t(4) * H * sizeof(float)), "m");

        auto bench_pair = [&](int M, bool fused) {
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "p cap");
            for (int l = 0; l < kLayers; ++l) {
                const uint16_t* p1 = dw1 + size_t(l) * w1_e;
                const uint16_t* p2 = dw2 + size_t(l) * w2_e;
                if (fused) {
                    launch_bf16_linear_pair(p1, R1, dy1, p2, R2, dy2, dx, M, H, nullptr, nullptr, stream);
                } else {
                    launch_bf16_linear(p1, dx, dy1, M, R1, H, false, nullptr, nullptr, stream);
                    launch_bf16_linear(p2, dx, dy2, M, R2, H, false, nullptr, nullptr, stream);
                }
            }
            chk(cudaStreamEndCapture(stream, &g), "p end");
            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "p inst");
            chk(cudaGraphDestroy(g), "p dg");
            const double ms = bench_gpu_ms(5, 40, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "p gl"); });
            chk(cudaGraphExecDestroy(ge), "p dge");
            return ms;
        };
        const double unf1 = bench_pair(1, false), fus1 = bench_pair(1, true);
        const double unf4 = bench_pair(4, false), fus4 = bench_pair(4, true);
        std::printf("  32x w_decay+w_beta (24+72 x 3072 BF16): M=1 Graph Unfused %6.3f ms -> Fused Pair %6.3f ms (%.2fx) | M=4 Unfused %6.3f ms -> Fused %6.3f ms (%.2fx)\n",
                    unf1, fus1, unf1 / fus1, unf4, fus4, unf4 / fus4);
        chk(cudaFree(dw1), "f"); chk(cudaFree(dw2), "f");
        chk(cudaFree(dx), "f"); chk(cudaFree(dy1), "f"); chk(cudaFree(dy2), "f");
    }

    // 3) 80x Wide-Residual Read+RMSNorm (L=4, H=3072)
    {
        constexpr int kCalls = 80, L = 4, H = 3072;
        float *d_s = nullptr, *d_w = nullptr, *d_rw = nullptr, *d_mix = nullptr, *d_out = nullptr;
        chk(cudaMalloc(&d_s, size_t(4) * L * H * sizeof(float)), "s");
        chk(cudaMalloc(&d_w, size_t(L) * sizeof(float)), "w");
        chk(cudaMalloc(&d_rw, size_t(H) * sizeof(float)), "rw");
        chk(cudaMalloc(&d_mix, size_t(4) * H * sizeof(float)), "mix");
        chk(cudaMalloc(&d_out, size_t(4) * H * sizeof(float)), "out");
        chk(cudaMemset(d_s, 0x3D, size_t(4) * L * H * sizeof(float)), "m");
        chk(cudaMemset(d_w, 0x3E, size_t(L) * sizeof(float)), "m");
        chk(cudaMemset(d_rw, 0x3F, size_t(H) * sizeof(float)), "m");

        auto bench_wr = [&](int M) {
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "wr cap");
            for (int i = 0; i < kCalls; ++i) {
                launch_wide_res_read_rmsnorm(d_s, d_w, d_rw, d_out, M, H, L, 1e-6f, stream);
            }
            chk(cudaStreamEndCapture(stream, &g), "wr end");
            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "wr inst");
            chk(cudaGraphDestroy(g), "wr dg");
            const double ms = bench_gpu_ms(5, 40, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "wr gl"); });
            chk(cudaGraphExecDestroy(ge), "wr dge");
            return ms;
        };
        auto bench_wr_dual = [&](int M) {
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "wrd cap");
            for (int i = 0; i < kCalls; ++i) {
                launch_wide_res_write_and_dual_read_rmsnorm(
                    d_s, d_mix, nullptr, d_w, d_w, 0.2f, d_w, d_rw, d_out, d_w, d_rw, d_mix,
                    M, H, L, 1e-6f, stream);
            }
            chk(cudaStreamEndCapture(stream, &g), "wrd end");
            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "wrd inst");
            chk(cudaGraphDestroy(g), "wrd dg");
            const double ms = bench_gpu_ms(5, 40, stream, [&](int) { chk(cudaGraphLaunch(ge, stream), "wrd gl"); });
            chk(cudaGraphExecDestroy(ge), "wrd dge");
            return ms;
        };
        const double wr1 = bench_wr(1), wr4 = bench_wr(4);
        const double wrd1 = bench_wr_dual(1), wrd4 = bench_wr_dual(4);
        std::printf("  80x WideRes Read+RMSNorm (L=4, H=3072): M=1 Graph %6.3f ms (%.1f us/call) | M=4 Graph %6.3f ms\n",
                    wr1, wr1 * 1000.0 / kCalls, wr4);
        std::printf("  80x WideRes Write+DualRead+RMSNorm    : M=1 Graph %6.3f ms (%.1f us/call) | M=4 Graph %6.3f ms\n",
                    wrd1, wrd1 * 1000.0 / kCalls, wrd4);
        chk(cudaFree(d_s), "f"); chk(cudaFree(d_w), "f"); chk(cudaFree(d_rw), "f");
        chk(cudaFree(d_mix), "f"); chk(cudaFree(d_out), "f");
    }

    chk(cudaStreamDestroy(stream), "destroy gdp stream");
}

// ============================================================================
// [12] Phase-2 Roofline Sprint A/B Benchmarks:
//   [12A] MTP-3 Draft Latency (MTP_GRAPHS=0 vs MTP_GRAPHS=1) on 95B EXL3-v5 @ 4K & 32K
//   [12B] 28-Layer EXL3-v5 MoE Prefill (M=32,64,128,256,512; PREFILL_GROUPED=0 vs 1)
// ============================================================================
void bench_phase2_mtp_graphs_and_exl3_prefill() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p2 stream");

    // Warm up GPU clocks
    {
        float* dw = nullptr;
        chk(cudaMalloc(&dw, 32ULL << 20), "p2 warm");
        for (int i = 0; i < 16; ++i) chk(cudaMemsetAsync(dw, i, 32ULL << 20, stream), "p2 warm set");
        chk(cudaStreamSynchronize(stream), "p2 warm sync");
        chk(cudaFree(dw), "p2 warm free");
    }

    // ------------------------------------------------------------------------
    // [12A] 95B-Scale Weg-2 EXL3-v5 MTP-3 Draft Latency: Eager vs CUDA/HIP Graph
    // ------------------------------------------------------------------------
    {
        constexpr int H = 3072, D = 256, n_heads = 16, idx_h = 4, idx_d = 128, topk = 2048;
        constexpr int E = 448, L = 768, FF = 4096, sh_ff = 4096, K = 10, V = 262144;
        constexpr int kSlBlocks = 256; // 32K EXL3-6b WHT-128 block shortlist
        const float dsa_scale = 1.0f / std::sqrt(float(D));

        std::printf("\n=== [12A] Phase-2 Weg-2 95B MTP-3 Draft A/B Benchmark (MTP_GRAPHS=0 vs 1, EXL3-v5 + 32K Shortlist) ===\n");

        // Helper to allocate a synthetic EXL3 linear weight
        struct OwnExl3 {
            uint16_t* t = nullptr;
            half* su = nullptr;
            half* sv = nullptr;
            hf::Exl3Linear w{};
            void alloc(int in_f, int out_f, int bits) {
                const size_t tb = (size_t(in_f) / 16ULL) * (size_t(out_f) / 16ULL) * size_t(bits) * 16ULL * sizeof(uint16_t);
                chk(cudaMalloc(&t, tb), "mtp exl3 t");
                chk(cudaMalloc(&su, size_t(in_f) * sizeof(half)), "mtp exl3 su");
                chk(cudaMalloc(&sv, size_t(out_f) * sizeof(half)), "mtp exl3 sv");
                chk(cudaMemset(t, 0x55, tb), "m");
                chk(cudaMemset(su, 0x3C, size_t(in_f) * sizeof(half)), "m");
                chk(cudaMemset(sv, 0x3C, size_t(out_f) * sizeof(half)), "m");
                w = hf::Exl3Linear{t, su, sv, in_f, out_f, bits};
            }
            void free_all() {
                if (t) chk(cudaFree(t), "f");
                if (su) chk(cudaFree(su), "f");
                if (sv) chk(cudaFree(sv), "f");
            }
        };

        OwnExl3 w_mtp_lin, w_wq, w_wk, w_wv, w_wo, w_idx_wq, w_idx_wk, w_shexp1, w_shexp2, w_rdn, w_rup, w_lm;
        w_mtp_lin.alloc(2 * H, H, 5);
        w_wq.alloc(H, n_heads * D, 5);
        w_wk.alloc(H, D, 5);
        w_wv.alloc(H, D, 5);
        w_wo.alloc(n_heads * D, H, 5);
        w_idx_wq.alloc(H, idx_h * idx_d, 5);
        w_idx_wk.alloc(H, idx_d, 5);
        w_shexp1.alloc(H, sh_ff, 5);
        w_shexp2.alloc(sh_ff, H, 5);
        w_rdn.alloc(H, L, 6);
        w_rup.alloc(L, H, 6);
        w_lm.alloc(H, V, 6);

        // BF16 small projections: gate [E, H] and idx_weights_proj [idx_h, H]
        uint16_t *d_gate = nullptr, *d_idx_wproj = nullptr;
        chk(cudaMalloc(&d_gate, size_t(E) * H * sizeof(uint16_t)), "gate");
        chk(cudaMalloc(&d_idx_wproj, size_t(idx_h) * H * sizeof(uint16_t)), "iwp");
        chk(cudaMemset(d_gate, 0x3C, size_t(E) * H * sizeof(uint16_t)), "m");
        chk(cudaMemset(d_idx_wproj, 0x3C, size_t(idx_h) * H * sizeof(uint16_t)), "m");

        // Full-VRAM Aligned-REAM-448 MTP MoE pool (1 layer, 448 experts)
        NemoChonkConfig cfg{};
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = FF;
        cfg.moe_top_k = K;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;
        std::vector<int> w1b(E, 2), w2b(E, 2);
        for (int e = 0; e < 116; ++e) w2b[e] = 3;
        const size_t pool_bytes = 1200ULL << 20;
        void* d_pool = nullptr;
        chk(cudaMalloc(&d_pool, pool_bytes), "mtp pool");
        NemoChonkMoePool pool;
        pool.init_exl3_synthetic(cfg, d_pool, pool_bytes, w1b, w2b, 1);

        // Activations, norms, scratch, pinned H2D/D2H buffers
        float *d_norm_h = nullptr, *d_norm_l = nullptr, *d_norm_id = nullptr, *d_bias_id = nullptr, *d_rbias = nullptr;
        float *d_mixed = nullptr, *d_last_h = nullptr, *d_mtp_h = nullptr, *d_cat = nullptr;
        float *d_res = nullptr, *d_normed = nullptr, *d_sc_in = nullptr, *d_moe_in = nullptr, *d_moe_out = nullptr;
        float *d_routed_out = nullptr, *d_shexp_out = nullptr, *d_sublayer_y = nullptr, *d_rlogits = nullptr;
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn_out = nullptr;
        float *d_iq_in = nullptr, *d_iq = nullptr, *d_ik = nullptr, *d_iw = nullptr, *d_iws = nullptr;
        float *d_topk_w = nullptr, *d_am_sc = nullptr;
        int32_t *d_topk_ids = nullptr, *d_idx_topk = nullptr, *d_idx_cnt = nullptr, *d_mtp_pos = nullptr, *d_sl_blks = nullptr;
        uint32_t* d_draft_pair = nullptr;
        __nv_bfloat16* d_ws = nullptr;

        chk(cudaMalloc(&d_norm_h, H * 4), "m"); chk(cudaMalloc(&d_norm_l, L * 4), "m");
        chk(cudaMalloc(&d_norm_id, idx_d * 4), "m"); chk(cudaMalloc(&d_bias_id, idx_d * 4), "m");
        chk(cudaMalloc(&d_rbias, E * 4), "m");
        chk(cudaMalloc(&d_mixed, (H + 1) * 4), "m"); chk(cudaMalloc(&d_last_h, H * 4), "m");
        chk(cudaMalloc(&d_mtp_h, H * 4), "m"); chk(cudaMalloc(&d_cat, 2 * H * 4), "m");
        chk(cudaMalloc(&d_res, H * 4), "m"); chk(cudaMalloc(&d_normed, H * 4), "m");
        chk(cudaMalloc(&d_sc_in, H * 4), "m"); chk(cudaMalloc(&d_moe_in, L * 4), "m");
        chk(cudaMalloc(&d_moe_out, L * 4), "m"); chk(cudaMalloc(&d_routed_out, H * 4), "m");
        chk(cudaMalloc(&d_shexp_out, H * 4), "m"); chk(cudaMalloc(&d_sublayer_y, H * 4), "m");
        chk(cudaMalloc(&d_rlogits, E * 4), "m");
        chk(cudaMalloc(&d_q, n_heads * D * 4), "m"); chk(cudaMalloc(&d_k, D * 4), "m");
        chk(cudaMalloc(&d_v, D * 4), "m"); chk(cudaMalloc(&d_attn_out, n_heads * D * 4), "m");
        chk(cudaMalloc(&d_iq_in, H * 4), "m"); chk(cudaMalloc(&d_iq, idx_h * idx_d * 4), "m");
        chk(cudaMalloc(&d_ik, idx_d * 4), "m"); chk(cudaMalloc(&d_iw, idx_h * 4), "m");
        chk(cudaMalloc(&d_iws, idx_h * 4), "m");
        chk(cudaMalloc(&d_topk_w, K * 4), "m"); chk(cudaMalloc(&d_topk_ids, K * 4), "m");
        chk(cudaMalloc(&d_idx_topk, topk * 4), "m"); chk(cudaMalloc(&d_idx_cnt, 4), "m");
        d_mtp_pos = reinterpret_cast<int32_t*>(d_mixed + H);
        chk(cudaMalloc(&d_draft_pair, 8), "m");
        chk(cudaMalloc(&d_am_sc, size_t(V / 128) * 3 * sizeof(float)), "m");
        chk(cudaMalloc(&d_sl_blks, kSlBlocks * sizeof(int32_t)), "m");
        chk(cudaMalloc(&d_ws, 68ULL << 20), "m");

        std::vector<float> h_ones_h(H, 1.0f), h_ones_l(L, 1.0f), h_ones_id(idx_d, 1.0f), h_zeros_e(E, 0.0f);
        std::vector<int32_t> h_sl(kSlBlocks);
        for (int b = 0; b < kSlBlocks; ++b) h_sl[size_t(b)] = b * 7;
        chk(cudaMemcpy(d_norm_h, h_ones_h.data(), H * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_norm_l, h_ones_l.data(), L * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_norm_id, h_ones_id.data(), idx_d * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemset(d_bias_id, 0, idx_d * 4), "c");
        chk(cudaMemcpy(d_rbias, h_zeros_e.data(), E * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_sl_blks, h_sl.data(), kSlBlocks * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemset(d_last_h, 0x3D, H * 4), "c");
        chk(cudaMemset(d_mtp_h, 0x3D, H * 4), "c");

        float* h_emb = nullptr;
        int32_t* h_pos = nullptr;
        uint32_t* h_pair = nullptr;
        chk(cudaHostAlloc(&h_emb, (H + 1) * sizeof(float), cudaHostAllocDefault), "h_emb");
        chk(cudaHostAlloc(&h_pos, sizeof(int32_t), cudaHostAllocDefault), "h_pos");
        chk(cudaHostAlloc(&h_pair, 2 * sizeof(uint32_t), cudaHostAllocDefault), "h_pair");
        for (int i = 0; i < H; ++i) h_emb[i] = 0.25f * std::sin(0.01f * float(i + 1));

        warmup_dsa_fast_scratch(stream);

        auto bench_ctx = [&](int ctx_len, bool use_sl) {
            const int max_seq = ctx_len + 16;
            uint8_t *d_kv = nullptr, *d_ix = nullptr;
            float* d_scores = nullptr;
            const size_t ix_bytes = size_t(max_seq) * dsa_idx_k_row_bytes(idx_d);
            chk(cudaMalloc(&d_kv, size_t(max_seq) * dsa_kv_row_bytes_k4v2(D)), "kv");
            chk(cudaMalloc(&d_ix, ix_bytes), "ix");
            chk(cudaMalloc(&d_scores, size_t(max_seq) * sizeof(float)), "sc");
            chk(cudaMemset(d_kv, 0x55, size_t(max_seq) * dsa_kv_row_bytes_k4v2(D)), "mkv");
            // Populate realistic non-tied FP8 indexer keys so hist11 exercises normal distributions!
            {
                std::vector<uint8_t> h_ix(ix_bytes);
                const size_t rb = dsa_idx_k_row_bytes(idx_d);
                uint32_t r = 987654321u;
                const float one_sc = 1.0f;
                for (int p = 0; p < max_seq; ++p) {
                    uint8_t* row = h_ix.data() + size_t(p) * rb;
                    for (int j = 0; j < idx_d; ++j) {
                        r = r * 1664525u + 1013904223u;
                        row[j] = static_cast<uint8_t>(0x20u + ((r >> 24) & 0x3Fu));
                    }
                    std::memcpy(row + idx_d, &one_sc, sizeof(float));
                }
                chk(cudaMemcpy(d_ix, h_ix.data(), ix_bytes, cudaMemcpyHostToDevice), "h2d ix");
            }

            int32_t* d_tok_out = reinterpret_cast<int32_t*>(d_draft_pair);
            float*   d_prob_out = reinterpret_cast<float*>(d_draft_pair + 1);

            auto emit_step = [&](int g_idx, int kv_pos_eager, bool graph_mode) {
                const float* h_prev = (g_idx == 0) ? d_last_h : d_mtp_h;
                launch_rmsnorm_f32(d_mixed, d_norm_h, d_cat, 1, H, 1e-5f, stream);
                launch_rmsnorm_f32(h_prev, d_norm_h, d_cat + H, 1, H, 1e-5f, stream);
                launch_exl3_matrix_linear(w_mtp_lin.w, d_cat, d_res, 1, false, d_ws, stream);

                launch_rmsnorm_f32(d_res, d_norm_h, d_normed, 1, H, 1e-5f, stream);
                launch_rmsnorm_f32(d_res, d_norm_h, d_sc_in, 1, H, 1e-5f, stream);
                launch_exl3_matrix_linear(w_rdn.w, d_sc_in, d_moe_in, 1, false, d_ws, stream);
                launch_bf16_linear(d_gate, d_sc_in, d_rlogits, 1, E, H, false, d_ws, nullptr, stream);
                launch_nemochonk_router_topk(d_rlogits, d_rbias, false, 3.16f, d_topk_ids, d_topk_w, 1, E, K, stream);
                if (!graph_mode) {
                    pool.resolve_m1_slots_gpu(0, d_topk_ids, d_topk_w, stream);
                    pool.begin_route_m1_async(0, d_moe_in, stream);
                }

                const hf::Exl3Linear* ws4[4] = {&w_wq.w, &w_wk.w, &w_wv.w, &w_idx_wk.w};
                float* ys4[4] = {d_q, d_k, d_v, d_ik};
                launch_exl3_matrix_linear_multi(ws4, ys4, 4, d_normed, 1, d_ws, stream);

                if (graph_mode) {
                    launch_dsa_kv_quant_store_k4v2_dpos(d_k, d_v, d_kv, d_mtp_pos, max_seq, D, stream);
                } else {
                    launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv, kv_pos_eager, 1, max_seq, D, stream);
                }

                launch_layernorm_f32(d_normed, d_norm_h, d_norm_h, d_iq_in, 1, H, 1e-5f, stream);
                launch_exl3_matrix_linear(w_idx_wq.w, d_iq_in, d_iq, 1, false, d_ws, stream);
                launch_bf16_linear(d_idx_wproj, d_normed, d_iw, 1, idx_h, H, false, d_ws, nullptr, stream);
                launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq, d_iws, 1, idx_h, idx_d, stream);
                if (graph_mode) {
                    launch_dsa_idx_k_quant_store_fp8_dpos(d_ik, d_norm_id, d_bias_id, 1e-5f, d_ix, d_mtp_pos, max_seq, idx_d, stream);
                    launch_dsa_idx_score_topk_dpos(d_iq, d_iws, d_ix, d_scores, d_idx_topk, d_idx_cnt, d_mtp_pos, true, true, max_seq, idx_h, idx_d, topk, stream);
                    launch_dsa_sparse_mqa_k4v2_dpos(d_q, d_kv, d_idx_topk, d_idx_cnt, d_attn_out, d_mtp_pos, 64, n_heads, D, topk, dsa_scale, stream);
                } else {
                    launch_dsa_idx_k_quant_store_fp8(d_ik, d_norm_id, d_bias_id, 1e-5f, d_ix, kv_pos_eager, 1, max_seq, idx_d, stream);
                    launch_dsa_idx_score_topk(d_iq, d_iws, d_ix, d_scores, d_idx_topk, d_idx_cnt, kv_pos_eager, 1, idx_h, idx_d, topk, stream);
                    launch_dsa_sparse_mqa_k4v2(d_q, d_kv, d_idx_topk, d_idx_cnt, d_attn_out, kv_pos_eager, 1, n_heads, D, topk, dsa_scale, stream);
                }
                launch_exl3_matrix_linear(w_wo.w, d_attn_out, d_sublayer_y, 1, false, d_ws, stream);
                launch_vec_add_f32(d_res, d_sublayer_y, d_res, size_t(H), stream);

                launch_rmsnorm_f32(d_res, d_norm_h, d_normed, 1, H, 1e-5f, stream);
                launch_exl3_ffn_clamped_relu2(w_shexp1.w, w_shexp2.w, d_normed, d_shexp_out, 1, 16.0f, d_ws, stream);
                if (graph_mode) {
                    pool.launch_m1_exl3_full_vram_direct(0, d_topk_ids, d_topk_w, d_moe_in, d_moe_out, stream);
                } else {
                    pool.launch_m1_hits_gpu(0, d_moe_in, d_moe_out, stream);
                    pool.finish_m1_layer(0, d_moe_in, d_moe_out, stream);
                }
                launch_rmsnorm_f32(d_moe_out, d_norm_l, d_moe_out, 1, L, 1e-5f, stream);
                launch_exl3_matrix_linear(w_rup.w, d_moe_out, d_routed_out, 1, false, d_ws, stream);
                launch_vec_add_f32(d_shexp_out, d_routed_out, d_sublayer_y, size_t(H), stream);
                launch_vec_add_f32(d_res, d_sublayer_y, d_res, size_t(H), stream);
                launch_rmsnorm_f32(d_res, d_norm_h, d_mtp_h, 1, H, 1e-5f, stream);

                launch_exl3_matrix_argmax_prob(
                    w_lm.w, d_mtp_h, d_am_sc, d_tok_out, d_prob_out, d_ws, stream,
                    use_sl ? d_sl_blks : nullptr, use_sl ? kSlBlocks : 0);
            };

            // Capture 2 static graphs: g[0] (d==0) and g[1] (d>0)
            cudaGraphExec_t ge[2] = {nullptr, nullptr};
            for (int gi = 0; gi < 2; ++gi) {
                cudaGraph_t g = nullptr;
                chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "mtp cap");
                emit_step(gi, ctx_len, true);
                chk(cudaStreamEndCapture(stream, &g), "mtp end");
                chk(cudaGraphInstantiate(&ge[gi], g, nullptr, nullptr, 0), "mtp inst");
                chk(cudaGraphDestroy(g), "mtp dg");
            }

            // Wall-clock measurement of realistic 3-step draft_mtp() cycle (includes packed H2D emb+pos, 8B D2H, per-step sync!)
            auto bench_cycle = [&](bool graph_mode) -> double {
                auto run_one = [&]() {
                    for (int d = 0; d < 3; ++d) {
                        if (graph_mode) {
                            const int32_t pos_val = ctx_len + d;
                            std::memcpy(h_emb + H, &pos_val, sizeof(int32_t));
                            chk(cudaMemcpyAsync(d_mixed, h_emb, size_t(H + 1) * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d emb+pos");
                            chk(cudaGraphLaunch(ge[(d == 0) ? 0 : 1], stream), "mtp gl");
                        } else {
                            chk(cudaMemcpyAsync(d_mixed, h_emb, size_t(H) * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d emb");
                            emit_step((d == 0) ? 0 : 1, ctx_len + d, false);
                        }
                        chk(cudaMemcpyAsync(h_pair, d_draft_pair, 8, cudaMemcpyDeviceToHost, stream), "d2h pair");
                        chk(cudaStreamSynchronize(stream), "mtp step sync");
                    }
                };
                for (int w = 0; w < 5; ++w) run_one();
                const int iters = 30;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) run_one();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };

            const double eager_ms = bench_cycle(false);
            const double graph_ms = bench_cycle(true);
            std::printf("  [ctx=%5d, %s] MTP_GRAPHS=0: %6.3f ms/cycle (%.3f ms/step) | MTP_GRAPHS=1: %6.3f ms/cycle (%.3f ms/step) | Saved: %+.3f ms (%.2fx)\n",
                        ctx_len, use_sl ? "32K SL" : "262K  ",
                        eager_ms, eager_ms / 3.0, graph_ms, graph_ms / 3.0,
                        eager_ms - graph_ms, eager_ms / graph_ms);

            chk(cudaGraphExecDestroy(ge[0]), "dge0");
            chk(cudaGraphExecDestroy(ge[1]), "dge1");
            chk(cudaFree(d_kv), "f"); chk(cudaFree(d_ix), "f"); chk(cudaFree(d_scores), "f");
        };

        bench_ctx(4096, true);
        bench_ctx(32768, true);
        bench_ctx(4096, false);

        pool.release();
        w_mtp_lin.free_all(); w_wq.free_all(); w_wk.free_all(); w_wv.free_all(); w_wo.free_all();
        w_idx_wq.free_all(); w_idx_wk.free_all(); w_shexp1.free_all(); w_shexp2.free_all();
        w_rdn.free_all(); w_rup.free_all(); w_lm.free_all();
        chk(cudaFree(d_gate), "f"); chk(cudaFree(d_idx_wproj), "f"); chk(cudaFree(d_pool), "f");
        chk(cudaFree(d_norm_h), "f"); chk(cudaFree(d_norm_l), "f"); chk(cudaFree(d_norm_id), "f");
        chk(cudaFree(d_bias_id), "f"); chk(cudaFree(d_rbias), "f");
        chk(cudaFree(d_mixed), "f"); chk(cudaFree(d_last_h), "f"); chk(cudaFree(d_mtp_h), "f");
        chk(cudaFree(d_cat), "f"); chk(cudaFree(d_res), "f"); chk(cudaFree(d_normed), "f");
        chk(cudaFree(d_sc_in), "f"); chk(cudaFree(d_moe_in), "f"); chk(cudaFree(d_moe_out), "f");
        chk(cudaFree(d_routed_out), "f"); chk(cudaFree(d_shexp_out), "f"); chk(cudaFree(d_sublayer_y), "f");
        chk(cudaFree(d_rlogits), "f"); chk(cudaFree(d_q), "f"); chk(cudaFree(d_k), "f");
        chk(cudaFree(d_v), "f"); chk(cudaFree(d_attn_out), "f"); chk(cudaFree(d_iq_in), "f");
        chk(cudaFree(d_iq), "f"); chk(cudaFree(d_ik), "f"); chk(cudaFree(d_iw), "f");
        chk(cudaFree(d_iws), "f"); chk(cudaFree(d_topk_w), "f"); chk(cudaFree(d_topk_ids), "f");
        chk(cudaFree(d_idx_topk), "f"); chk(cudaFree(d_idx_cnt), "f");
        chk(cudaFree(d_draft_pair), "f"); chk(cudaFree(d_am_sc), "f"); chk(cudaFree(d_sl_blks), "f");
        chk(cudaFree(d_ws), "f");
        chk(cudaFreeHost(h_emb), "f"); chk(cudaFreeHost(h_pos), "f"); chk(cudaFreeHost(h_pair), "f");
    }

    // ------------------------------------------------------------------------
    // [12B] 28-Layer EXL3-v5 MoE Prefill A/B Benchmark (M = 32, 64, 128, 256, 512)
    // ------------------------------------------------------------------------
    {
        constexpr int E = 448, L = 768, FF = 4096, K = 10, kLayers28 = 28, kMaxM = 512;
        std::printf("\n=== [12B] Phase-2 28-Layer EXL3-v5 MoE Prefill A/B (Aligned-REAM-448, E=%d, L=%d, FF=%d, K=%d) ===\n",
                    E, L, FF, K);

        NemoChonkConfig cfg{};
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = FF;
        cfg.moe_top_k = K;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;

        std::vector<int> w1b(E, 2), w2b(E, 2);
        for (int e = 0; e < 116; ++e) w2b[e] = 3; // ~2.13 bpw Aligned-REAM-448

        const size_t pool_bytes = 1200ULL << 20;
        void* d_pool = nullptr;
        chk(cudaMalloc(&d_pool, pool_bytes), "pf pool");
        NemoChonkMoePool pool;
        pool.init_exl3_synthetic(cfg, d_pool, pool_bytes, w1b, w2b, 1);

        float *d_x = nullptr, *d_y = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        chk(cudaMalloc(&d_x, size_t(kMaxM) * L * sizeof(float)), "pf x");
        chk(cudaMalloc(&d_y, size_t(kMaxM) * L * sizeof(float)), "pf y");
        chk(cudaMalloc(&d_ids, size_t(kMaxM) * K * sizeof(int32_t)), "pf ids");
        chk(cudaMalloc(&d_w, size_t(kMaxM) * K * sizeof(float)), "pf w");

        std::vector<float> h_x(size_t(kMaxM) * L);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.25f * std::sin(0.03f * float(i + 1));
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        // Realistic Zipf/mixed routing across 448 experts (30% hot top-32, 70% spread across 448)
        std::vector<int32_t> h_ids(size_t(kMaxM) * K);
        std::vector<float> h_w(size_t(kMaxM) * K, 0.316f);
        uint32_t rng = 42u;
        for (int m = 0; m < kMaxM; ++m) {
            std::vector<uint8_t> used(E, 0);
            for (int k = 0; k < K; ++k) {
                rng = rng * 1664525u + 1013904223u;
                int e = (k < 3) ? static_cast<int>((rng >> 16) % 32u)
                                : static_cast<int>((rng >> 16) % uint32_t(E));
                while (used[size_t(e)]) e = (e + 1) % E;
                used[size_t(e)] = 1;
                h_ids[size_t(m) * K + k] = e;
            }
        }
        chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
        chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d w");

        const int test_ms[] = {32, 64, 128, 256, 512};
        for (int M : test_ms) {
            auto run_28 = [&](bool grouped) -> double {
                pool.set_exl3_prefill_grouped(grouped);
                // Use wall-clock around 28 layers + sync so baseline host D2H/CPU-hist/H2D overhead is included!
                auto do_one = [&]() {
                    for (int l = 0; l < kLayers28; ++l) {
                        pool.begin_route_async(0, d_ids, d_w, M, stream, d_x, false);
                        pool.finish_layer(0, d_x, d_y, M, false, nullptr, nullptr, nullptr, stream, false);
                    }
                    chk(cudaStreamSynchronize(stream), "pf 28 sync");
                };
                do_one(); // warmup
                const int iters = (M <= 128) ? 5 : 3;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) do_one();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };

            const double base_ms = run_28(false);
            const double grp_ms  = run_28(true);
            const double base_tps = double(M) / (base_ms / 1e3);
            const double grp_tps  = double(M) / (grp_ms / 1e3);
            std::printf("  M=%3d (28L): PREFILL_GROUPED=0: %7.2f ms (%6.0f tok/s) | PREFILL_GROUPED=1: %6.2f ms (%6.0f tok/s) | Speedup: %5.2fx\n",
                        M, base_ms, base_tps, grp_ms, grp_tps, base_ms / grp_ms);
        }

        pool.release();
        chk(cudaFree(d_x), "f"); chk(cudaFree(d_y), "f");
        chk(cudaFree(d_ids), "f"); chk(cudaFree(d_w), "f"); chk(cudaFree(d_pool), "f");
    }

    chk(cudaStreamDestroy(stream), "destroy p2 stream");
}

void bench_phase3a2_all() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p3a2 bench stream");

    // Warm up GPU clocks
    {
        float* dw = nullptr;
        chk(cudaMalloc(&dw, 64ULL << 20), "p3a2 warm");
        for (int i = 0; i < 20; ++i) chk(cudaMemsetAsync(dw, i, 64ULL << 20, stream), "warm");
        chk(cudaStreamSynchronize(stream), "warm sync");
        chk(cudaFree(dw), "warm free");
    }

    // ------------------------------------------------------------------------
    // [13A] 40-Hotspot Fused Decensor A/B (H=3072, R=3, K=8, M=1 & M=4)
    // ------------------------------------------------------------------------
    {
        constexpr int H = 3072, R = 3, K = 8, HOTSPOTS = 40;
        std::printf("\n=== [13A] Phase-3A2 Fused Decensor A/B (40 Hotspots, H=%d, R=%d, K=%d) ===\n", H, R, K);

        DecensorMap dmap;
        dmap.dim = H; dmap.num_blocks = HOTSPOTS; dmap.num_hotspots = HOTSPOTS; dmap.rank = K;
        dmap.default_think_strength = 1.0f; dmap.default_answer_strength = 1.2f; dmap.default_threshold_scale = 1.0f;
        dmap.layer_indices.resize(HOTSPOTS);
        dmap.block_to_slot.resize(HOTSPOTS);
        for (int b = 0; b < HOTSPOTS; ++b) { dmap.layer_indices[b] = b; dmap.block_to_slot[b] = b; }
        dmap.layer_weights.assign(HOTSPOTS, 1.0f);
        dmap.thresholds.assign(size_t(HOTSPOTS) * K, -5.0f); // active
        dmap.directions.assign(size_t(HOTSPOTS) * K * H, 1.0f / std::sqrt(float(H)));
        DecensorConfig dcfg; dcfg.map_path = "synth"; dcfg.strength_scale = 1.0f;
        DecensorGpuState dgpu;
        chk(dgpu.upload(dmap, stream) ? cudaSuccess : cudaErrorMemoryAllocation, "dgpu");
        dgpu.set_think_mode(false, dcfg, stream);

        float *d_s = nullptr, *d_u = nullptr, *d_eu = nullptr, *d_wl = nullptr, *d_rl = nullptr;
        float *d_r1 = nullptr, *d_r2 = nullptr, *d_nw1 = nullptr, *d_nw2 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
        chk(cudaMalloc(&d_s, size_t(4) * R * H * 4), "m");
        chk(cudaMalloc(&d_u, size_t(4) * H * 4), "m"); chk(cudaMalloc(&d_eu, size_t(4) * H * 4), "m");
        chk(cudaMalloc(&d_wl, R * 4), "m"); chk(cudaMalloc(&d_rl, R * 4), "m");
        chk(cudaMalloc(&d_r1, R * 4), "m"); chk(cudaMalloc(&d_r2, R * 4), "m");
        chk(cudaMalloc(&d_nw1, H * 4), "m"); chk(cudaMalloc(&d_nw2, H * 4), "m");
        chk(cudaMalloc(&d_o1, size_t(4) * H * 4), "m"); chk(cudaMalloc(&d_o2, size_t(4) * H * 4), "m");
        chk(cudaMemset(d_s, 0x3D, size_t(4) * R * H * 4), "z");
        chk(cudaMemset(d_u, 0x3D, size_t(4) * H * 4), "z");
        chk(cudaMemset(d_eu, 0x3D, size_t(4) * H * 4), "z");
        chk(cudaMemset(d_wl, 0, R * 4), "z"); chk(cudaMemset(d_rl, 0, R * 4), "z");
        chk(cudaMemset(d_r1, 0, R * 4), "z"); chk(cudaMemset(d_r2, 0, R * 4), "z");
        chk(cudaMemset(d_nw1, 0x3F, H * 4), "z"); chk(cudaMemset(d_nw2, 0x3F, H * 4), "z");

        for (int M : {1, 4}) {
            const double base_no_dec = bench_gpu_ms(5, 30, stream, [&](int) {
                for (int b = 0; b < HOTSPOTS; ++b) {
                    launch_wide_res_write_and_dual_read_rmsnorm(
                        d_s, d_u, d_eu, d_wl, d_rl, 0.1f,
                        d_r1, d_nw1, d_o1, d_r2, d_nw2, d_o2, M, H, R, 1e-5f, stream);
                }
            });
            const double sep_dec = bench_gpu_ms(5, 30, stream, [&](int) {
                for (int b = 0; b < HOTSPOTS; ++b) {
                    launch_wide_res_write(d_s, d_u, d_eu, d_wl, d_rl, 0.1f, M, H, R, stream);
                    dgpu.launch_apply_wide_res_f32(d_s, M, R, b, dcfg, stream);
                    launch_wide_res_read_rmsnorm(d_s, d_r1, d_nw1, d_o1, M, H, R, 1e-5f, stream);
                    launch_wide_res_read_rmsnorm(d_s, d_r2, d_nw2, d_o2, M, H, R, 1e-5f, stream);
                }
            });
            const double fus_dec = bench_gpu_ms(5, 30, stream, [&](int) {
                for (int b = 0; b < HOTSPOTS; ++b) {
                    const auto dv = dgpu.block_device_view(b, dcfg);
                    launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                        d_s, d_u, d_eu, d_wl, d_rl, 0.1f,
                        dv.directions, dv.thresholds, dv.layer_weight, dv.mode_strength, dv.rank, dv.threshold_scale,
                        d_r1, d_nw1, d_o1, d_r2, d_nw2, d_o2, M, H, R, 1e-5f, stream);
                }
            });
            std::printf("  M=%d (40 hotspots): No-Dec=%.3f ms | Separate(160 launches)=%.3f ms | Fused(40 launches)=%.3f ms | Overhead vs No-Dec=%+.3f ms (%.2fx vs Separate)\n",
                        M, base_no_dec, sep_dec, fus_dec, fus_dec - base_no_dec, sep_dec / fus_dec);
        }
        dgpu.free();
        chk(cudaFree(d_s), "f"); chk(cudaFree(d_u), "f"); chk(cudaFree(d_eu), "f");
        chk(cudaFree(d_wl), "f"); chk(cudaFree(d_rl), "f"); chk(cudaFree(d_r1), "f"); chk(cudaFree(d_r2), "f");
        chk(cudaFree(d_nw1), "f"); chk(cudaFree(d_nw2), "f"); chk(cudaFree(d_o1), "f"); chk(cudaFree(d_o2), "f");
    }

    // ------------------------------------------------------------------------
    // [13B] GPU Sampler + Lossless Speculative Verification A/B (V=262144, T=0.7, top_p=0.95)
    // ------------------------------------------------------------------------
    double gpu_samp_m1_ms = 0.0, gpu_samp_m4_ms = 0.0;
    {
        constexpr int V = 262144;
        std::printf("\n=== [13B] Phase-3A2 GPU Sampler & Lossless Speculative Verify A/B (V=%d, T=0.7, top_p=0.95) ===\n", V);
        std::vector<float> h_logits(size_t(4) * V);
        for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = -3.0f + 5.0f * std::sin(0.017f * float(i + 1));
        float* d_logits = nullptr;
        int32_t* d_drafts = nullptr;
        GpuSampleRowOut* d_out = nullptr;
        GpuSampleRowOut* h_out = nullptr;
        chk(cudaMalloc(&d_logits, h_logits.size() * 4), "m");
        chk(cudaMalloc(&d_drafts, 3 * sizeof(int32_t)), "m");
        chk(cudaMalloc(&d_out, 4 * sizeof(GpuSampleRowOut)), "m");
        chk(cudaHostAlloc(&h_out, 4 * sizeof(GpuSampleRowOut), cudaHostAllocDefault), "h");
        chk(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "c");
        const int32_t h_dr[3] = {10, 20, 30};
        chk(cudaMemcpy(d_drafts, h_dr, sizeof(h_dr), cudaMemcpyHostToDevice), "c");

        // CPU baseline: pageable D2H + nth_element(256)
        std::vector<float> h_pageable(V);
        auto run_cpu_m1 = [&]() {
            chk(cudaMemcpyAsync(h_pageable.data(), d_logits, size_t(V) * 4, cudaMemcpyDeviceToHost, stream), "c");
            chk(cudaStreamSynchronize(stream), "s");
            std::vector<std::pair<float, int32_t>> top;
            top.reserve(V);
            for (int i = 0; i < V; ++i) top.emplace_back(h_pageable[size_t(i)], i);
            std::nth_element(top.begin(), top.begin() + 256, top.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            top.resize(256);
            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        };
        run_cpu_m1();
        const auto tc0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 15; ++it) run_cpu_m1();
        const double cpu_m1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() / 15.0;

        auto bench_gpu_samp = [&](int M, int top_k, float top_p) -> double {
            auto step = [&](int it) {
                launch_nemochonk_gpu_sample_verify(
                    d_logits, M, V, 0.7f, top_k, top_p, 0.0f, 12345ULL + uint64_t(it),
                    (M > 1) ? d_drafts : nullptr, (M > 1) ? (M - 1) : 0, d_out, stream);
                chk(cudaMemcpyAsync(h_out, d_out, size_t(M) * sizeof(GpuSampleRowOut), cudaMemcpyDeviceToHost, stream), "c");
                chk(cudaStreamSynchronize(stream), "s");
            };
            for (int w = 0; w < 5; ++w) step(w);
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 40; ++it) step(it);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 40.0;
        };
        gpu_samp_m1_ms = bench_gpu_samp(1, 0, 0.95f);
        gpu_samp_m4_ms = bench_gpu_samp(4, 0, 0.95f);
        const double gpu_samp_m4_pure = bench_gpu_samp(4, 0, 1.0f);
        std::printf("  M=1 (V=262K): Old CPU D2H+partial_sort = %6.3f ms | GPU Sampler (top_p=0.95) = %6.3f ms (%.1fx faster!)\n",
                    cpu_m1_ms, gpu_samp_m1_ms, cpu_m1_ms / gpu_samp_m1_ms);
        std::printf("  M=4 SpecVerify (V=262K): GPU Lossless Sampler (top_p=0.95) = %6.3f ms | (T=0.7 pure) = %6.3f ms\n",
                    gpu_samp_m4_ms, gpu_samp_m4_pure);

        chk(cudaFree(d_logits), "f"); chk(cudaFree(d_drafts), "f");
        chk(cudaFree(d_out), "f"); chk(cudaFreeHost(h_out), "f");
    }

    // ------------------------------------------------------------------------
    // [13C] 95B-Scale Weg-2 M=1 (DSA Graphed!) & M=4 Verify (VERIFY_GRAPHS=0 vs 1) + GDP Ring Rollback
    // ------------------------------------------------------------------------
    double dsa8_m1_eager_ms = 0.0, dsa8_m1_graph_ms = 0.0;
    double ver_m4_eager_ms = 0.0, ver_m4_graph_ms = 0.0;
    double rollback_d2d_ms = 0.0;
    {
        constexpr int n_heads = 16, D = 256, idx_h = 4, idx_d = 128, topk = 2048, ctx_len = 4096;
        constexpr int max_seq = ctx_len + 16;
        const float dsa_scale = 1.0f / std::sqrt(float(D));
        std::printf("\n=== [13C] Phase-3A2 8x DSA M=1 Graph + 95B M=4 Verify Graph A/B (ctx=%d) + GDP Ring Rollback ===\n", ctx_len);

        // 1) Zero-Copy GDP State Ring rollback savings (30.19 MiB D2D copy vs 4-byte slot advance)
        {
            constexpr size_t kGdpStateBytes = 32ULL * 24ULL * 64ULL * 128ULL * sizeof(float); // 24.0 MiB SSM + 6.19 MiB conv = 30.19 MiB
            constexpr size_t kTotalRollbackBytes = 31653888ULL; // exact 30.19 MiB (SSM + conv)
            uint8_t *d_a = nullptr, *d_b = nullptr;
            int32_t *d_slot = nullptr, *h_slot = nullptr;
            chk(cudaMalloc(&d_a, kTotalRollbackBytes), "rb a");
            chk(cudaMalloc(&d_b, kTotalRollbackBytes), "rb b");
            chk(cudaMalloc(&d_slot, 4), "rb s");
            chk(cudaHostAlloc(&h_slot, 4, cudaHostAllocDefault), "rb hs");
            rollback_d2d_ms = bench_gpu_ms(5, 40, stream, [&](int) {
                chk(cudaMemcpyAsync(d_a, d_b, kTotalRollbackBytes, cudaMemcpyDeviceToDevice, stream), "d2d");
            });
            const double ring_adv_ms = bench_gpu_ms(5, 40, stream, [&](int it) {
                *h_slot = it & 3;
                chk(cudaMemcpyAsync(d_slot, h_slot, 4, cudaMemcpyHostToDevice, stream), "h2d 4b");
            });
            std::printf("  GDP Verify Rollback (30.19 MiB): Old D2D copy = %.3f ms | Zero-Copy Ring (4B slot) = %.4f ms (Saved %.3f ms/verify!)\n",
                        rollback_d2d_ms, ring_adv_ms, rollback_d2d_ms - ring_adv_ms);
            (void)kGdpStateBytes;
            chk(cudaFree(d_a), "f"); chk(cudaFree(d_b), "f"); chk(cudaFree(d_slot), "f"); chk(cudaFreeHost(h_slot), "f");
        }

        // 2) 8x DSA M=1 & M=4 Eager vs Graph-Captured (using M-aware _dpos launchers!)
        {
            const size_t kv_bytes = size_t(max_seq) * dsa_kv_row_bytes_k4v2(D);
            const size_t ix_bytes = size_t(max_seq) * dsa_idx_k_row_bytes(idx_d);
            uint8_t *d_kv = nullptr, *d_ix = nullptr;
            float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
            float *d_iq = nullptr, *d_ik = nullptr, *d_iws = nullptr, *d_kw = nullptr, *d_kb = nullptr, *d_scores = nullptr;
            int32_t *d_topk = nullptr, *d_cnt = nullptr, *d_pos = nullptr, *h_pos = nullptr;
            chk(cudaMalloc(&d_kv, kv_bytes), "m"); chk(cudaMalloc(&d_ix, ix_bytes), "m");
            chk(cudaMalloc(&d_q, size_t(4) * n_heads * D * 4), "m");
            chk(cudaMalloc(&d_k, size_t(4) * D * 4), "m"); chk(cudaMalloc(&d_v, size_t(4) * D * 4), "m");
            chk(cudaMalloc(&d_out, size_t(4) * n_heads * D * 4), "m");
            chk(cudaMalloc(&d_iq, size_t(4) * idx_h * idx_d * 4), "m");
            chk(cudaMalloc(&d_ik, size_t(4) * idx_d * 4), "m");
            chk(cudaMalloc(&d_iws, size_t(4) * idx_h * 4), "m");
            chk(cudaMalloc(&d_kw, idx_d * 4), "m"); chk(cudaMalloc(&d_kb, idx_d * 4), "m");
            chk(cudaMalloc(&d_scores, size_t(4) * max_seq * 4), "m");
            chk(cudaMalloc(&d_topk, size_t(4) * topk * 4), "m");
            chk(cudaMalloc(&d_cnt, size_t(4) * 4), "m");
            chk(cudaMalloc(&d_pos, 4), "m");
            chk(cudaHostAlloc(&h_pos, 4, cudaHostAllocDefault), "m");

            chk(cudaMemset(d_kv, 0x55, kv_bytes), "z");
            std::vector<uint8_t> h_ix(ix_bytes);
            const size_t rb = dsa_idx_k_row_bytes(idx_d);
            uint32_t r = 12345u;
            const float one_sc = 1.0f;
            for (int p = 0; p < max_seq; ++p) {
                uint8_t* row = h_ix.data() + size_t(p) * rb;
                for (int j = 0; j < idx_d; ++j) { r = r * 1664525u + 1013904223u; row[j] = static_cast<uint8_t>(0x20u + ((r >> 24) & 0x3Fu)); }
                std::memcpy(row + idx_d, &one_sc, sizeof(float));
            }
            chk(cudaMemcpy(d_ix, h_ix.data(), ix_bytes, cudaMemcpyHostToDevice), "c");
            chk(cudaMemset(d_q, 0x3D, size_t(4) * n_heads * D * 4), "z");
            chk(cudaMemset(d_k, 0x3D, size_t(4) * D * 4), "z");
            chk(cudaMemset(d_v, 0x3D, size_t(4) * D * 4), "z");
            chk(cudaMemset(d_iq, 0x3D, size_t(4) * idx_h * idx_d * 4), "z");
            chk(cudaMemset(d_ik, 0x3D, size_t(4) * idx_d * 4), "z");
            chk(cudaMemset(d_iws, 0x3F, size_t(4) * idx_h * 4), "z");
            chk(cudaMemset(d_kw, 0x3F, idx_d * 4), "z"); chk(cudaMemset(d_kb, 0, idx_d * 4), "z");

            warmup_dsa_fast_scratch(stream);
            *h_pos = ctx_len;
            chk(cudaMemcpy(d_pos, h_pos, 4, cudaMemcpyHostToDevice), "c");

            auto run_8dsa = [&](int M, bool dpos_mode) {
                const int splits = std::min(64 / M, topk / 32);
                for (int l = 0; l < 8; ++l) {
                    if (dpos_mode) {
                        launch_dsa_kv_quant_store_k4v2_dpos(d_k, d_v, d_kv, d_pos, max_seq, D, stream, M);
                        launch_dsa_idx_k_quant_store_fp8_dpos(d_ik, d_kw, d_kb, 1e-5f, d_ix, d_pos, max_seq, idx_d, stream, M);
                        launch_dsa_idx_score_topk_dpos(d_iq, d_iws, d_ix, d_scores, d_topk, d_cnt,
                                                       d_pos, true, true, max_seq, idx_h, idx_d, topk, stream, M);
                        launch_dsa_sparse_mqa_k4v2_dpos(d_q, d_kv, d_topk, d_cnt, d_out,
                                                        d_pos, splits, n_heads, D, topk, dsa_scale, stream, M);
                    } else {
                        launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv, ctx_len, M, max_seq, D, stream);
                        launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-5f, d_ix, ctx_len, M, max_seq, idx_d, stream);
                        launch_dsa_idx_score_topk(d_iq, d_iws, d_ix, d_scores, d_topk, d_cnt,
                                                  ctx_len, M, idx_h, idx_d, topk, stream);
                        launch_dsa_sparse_mqa_k4v2(d_q, d_kv, d_topk, d_cnt, d_out,
                                                   ctx_len, M, n_heads, D, topk, dsa_scale, stream);
                    }
                }
            };

            auto measure_wall = [&](auto&& fn, int iters) -> double {
                for (int w = 0; w < 5; ++w) { fn(); chk(cudaStreamSynchronize(stream), "w"); }
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) { fn(); chk(cudaStreamSynchronize(stream), "s"); }
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / double(iters);
            };

            cudaGraph_t g1 = nullptr, g4 = nullptr;
            cudaGraphExec_t ge1 = nullptr, ge4 = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "c1");
            run_8dsa(1, true);
            chk(cudaStreamEndCapture(stream, &g1), "e1");
            chk(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0), "i1");
            chk(cudaGraphDestroy(g1), "d1");

            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "c4");
            run_8dsa(4, true);
            chk(cudaStreamEndCapture(stream, &g4), "e4");
            chk(cudaGraphInstantiate(&ge4, g4, nullptr, nullptr, 0), "i4");
            chk(cudaGraphDestroy(g4), "d4");

            dsa8_m1_eager_ms = measure_wall([&]() { run_8dsa(1, false); }, 30);
            dsa8_m1_graph_ms = measure_wall([&]() {
                *h_pos = ctx_len;
                chk(cudaMemcpyAsync(d_pos, h_pos, 4, cudaMemcpyHostToDevice, stream), "h2d");
                chk(cudaGraphLaunch(ge1, stream), "gl1");
            }, 30);
            const double dsa8_m4_eager_ms = measure_wall([&]() { run_8dsa(4, false); }, 30);
            const double dsa8_m4_graph_ms = measure_wall([&]() {
                *h_pos = ctx_len;
                chk(cudaMemcpyAsync(d_pos, h_pos, 4, cudaMemcpyHostToDevice, stream), "h2d");
                chk(cudaGraphLaunch(ge4, stream), "gl4");
            }, 30);

            std::printf("  8x DSA (ctx=%d K4V2) M=1: Eager = %.3f ms | Graph(_dpos) = %.3f ms (Saved %.3f ms, %.2fx)\n",
                        ctx_len, dsa8_m1_eager_ms, dsa8_m1_graph_ms,
                        dsa8_m1_eager_ms - dsa8_m1_graph_ms, dsa8_m1_eager_ms / dsa8_m1_graph_ms);
            std::printf("  8x DSA (ctx=%d K4V2) M=4: Eager = %.3f ms | Graph(_dpos) = %.3f ms (Saved %.3f ms, %.2fx)\n",
                        ctx_len, dsa8_m4_eager_ms, dsa8_m4_graph_ms,
                        dsa8_m4_eager_ms - dsa8_m4_graph_ms, dsa8_m4_eager_ms / dsa8_m4_graph_ms);

            chk(cudaGraphExecDestroy(ge1), "dge1"); chk(cudaGraphExecDestroy(ge4), "dge4");
            chk(cudaFree(d_kv), "f"); chk(cudaFree(d_ix), "f"); chk(cudaFree(d_q), "f");
            chk(cudaFree(d_k), "f"); chk(cudaFree(d_v), "f"); chk(cudaFree(d_out), "f");
            chk(cudaFree(d_iq), "f"); chk(cudaFree(d_ik), "f"); chk(cudaFree(d_iws), "f");
            chk(cudaFree(d_kw), "f"); chk(cudaFree(d_kb), "f"); chk(cudaFree(d_scores), "f");
            chk(cudaFree(d_topk), "f"); chk(cudaFree(d_cnt), "f"); chk(cudaFree(d_pos), "f"); chk(cudaFreeHost(h_pos), "f");
        }

        // 3) Synthetic 40-Block Full Verify Graph A/B (VERIFY_GRAPHS=0 vs 1, M=4, 32x GDP + 8x DSA + 28x MoE)
        {
            constexpr int H = 3072, R = 3, L = 768, FF = 4096, K_MOE = 10, E = 448;
            constexpr int QK_H = 24, V_H = 24, DK = 128, DV = 64, R_HH = 3, CK = 4;
            constexpr int C = QK_H * DK + QK_H * R_HH * DK + V_H * R_HH * DV;
            constexpr int M_VER = 4;

            NemoChonkConfig cfg{};
            cfg.moe_num_experts = E; cfg.moe_latent_dim = L; cfg.moe_expert_hidden_dim = FF;
            cfg.moe_top_k = K_MOE; cfg.squared_relu_tanh_clamp_scale = 16.0f;
            std::vector<int> w1b(E, 2), w2b(E, 2);
            for (int e = 0; e < 116; ++e) w2b[e] = 3;
            const size_t pool_bytes = 1200ULL << 20;
            void* d_pool = nullptr;
            chk(cudaMalloc(&d_pool, pool_bytes), "v pool");
            NemoChonkMoePool pool;
            pool.init_exl3_synthetic(cfg, d_pool, pool_bytes, w1b, w2b, 1);

            // Allocate representative M=4 verify pass activations + GDP state ring (4 slots)
            float *d_s = nullptr, *d_u = nullptr, *d_wl = nullptr, *d_rl = nullptr, *d_r1 = nullptr, *d_nw = nullptr, *d_out = nullptr;
            float *d_x = nullptr, *d_y = nullptr, *d_w = nullptr;
            int32_t *d_ids = nullptr, *d_slot = nullptr;
            float *d_qkv = nullptr, *d_cw = nullptr, *d_cs = nullptr, *d_g = nullptr, *d_beta = nullptr, *d_ssm = nullptr, *d_gout = nullptr;
            const size_t ssm_e = size_t(V_H) * DV * DK;
            const size_t conv_e = size_t(C) * (CK - 1);
            chk(cudaMalloc(&d_s, size_t(M_VER) * R * H * 4), "m");
            chk(cudaMalloc(&d_u, size_t(M_VER) * H * 4), "m");
            chk(cudaMalloc(&d_wl, R * 4), "m"); chk(cudaMalloc(&d_rl, R * 4), "m");
            chk(cudaMalloc(&d_r1, R * 4), "m"); chk(cudaMalloc(&d_nw, H * 4), "m");
            chk(cudaMalloc(&d_out, size_t(M_VER) * H * 4), "m");
            chk(cudaMalloc(&d_x, size_t(M_VER) * L * 4), "m"); chk(cudaMalloc(&d_y, size_t(M_VER) * L * 4), "m");
            chk(cudaMalloc(&d_ids, size_t(M_VER) * K_MOE * 4), "m"); chk(cudaMalloc(&d_w, size_t(M_VER) * K_MOE * 4), "m");
            chk(cudaMalloc(&d_slot, 4), "m");
            chk(cudaMalloc(&d_qkv, size_t(M_VER) * C * 4), "m");
            chk(cudaMalloc(&d_cw, size_t(C) * CK * 4), "m");
            chk(cudaMalloc(&d_cs, size_t(4) * conv_e * 4), "m");
            chk(cudaMalloc(&d_g, size_t(M_VER) * V_H * 4), "m");
            chk(cudaMalloc(&d_beta, size_t(M_VER) * V_H * R_HH * 4), "m");
            chk(cudaMalloc(&d_ssm, size_t(4) * ssm_e * 4), "m");
            chk(cudaMalloc(&d_gout, size_t(M_VER) * V_H * DV * 4), "m");
            chk(cudaMemset(d_s, 0x3D, size_t(M_VER) * R * H * 4), "z");
            chk(cudaMemset(d_u, 0x3D, size_t(M_VER) * H * 4), "z");
            chk(cudaMemset(d_wl, 0, R * 4), "z"); chk(cudaMemset(d_rl, 0, R * 4), "z");
            chk(cudaMemset(d_r1, 0, R * 4), "z"); chk(cudaMemset(d_nw, 0x3F, H * 4), "z");
            chk(cudaMemset(d_x, 0x3D, size_t(M_VER) * L * 4), "z");
            chk(cudaMemset(d_slot, 0, 4), "z");
            chk(cudaMemset(d_qkv, 0x3D, size_t(M_VER) * C * 4), "z");
            chk(cudaMemset(d_cw, 0x3D, size_t(C) * CK * 4), "z");
            chk(cudaMemset(d_cs, 0, size_t(4) * conv_e * 4), "z");
            chk(cudaMemset(d_g, 0xBD, size_t(M_VER) * V_H * 4), "z");
            chk(cudaMemset(d_beta, 0x3E, size_t(M_VER) * V_H * R_HH * 4), "z");
            chk(cudaMemset(d_ssm, 0, size_t(4) * ssm_e * 4), "z");

            std::vector<int32_t> h_ids(size_t(M_VER) * K_MOE);
            std::vector<float> h_w(size_t(M_VER) * K_MOE, 0.316f);
            for (int m = 0; m < M_VER; ++m) {
                for (int k = 0; k < K_MOE; ++k) h_ids[size_t(m) * K_MOE + k] = (m > 0 && k < 5) ? k : (m * K_MOE + k);
            }
            chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "c");

            auto run_verify_40 = [&]() {
                for (int b = 0; b < 40; ++b) {
                    if (b < 32) {
                        launch_gdp_conv1d_silu(d_qkv, d_cw, d_cs, M_VER, C, CK, stream, d_cs, conv_e, d_slot, 4);
                        launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, d_ssm, d_gout, M_VER, QK_H, V_H, DK, DV, R_HH, stream,
                                                 d_ssm, ssm_e, d_slot, 4);
                        launch_gdp_mamba2_gate_and_norm(d_gout, d_gout, d_nw, M_VER, V_H, DV, 1e-5f, stream);
                    }
                    if (b < 28) {
                        pool.begin_route_async(0, d_ids, d_w, M_VER, stream, d_x, true);
                        pool.finish_layer(0, d_x, d_y, M_VER, false, nullptr, nullptr, nullptr, stream, true);
                    }
                    launch_wide_res_write_and_dual_read_rmsnorm(
                        d_s, d_u, nullptr, d_wl, d_rl, 0.1f, d_r1, d_nw, d_out, nullptr, nullptr, nullptr,
                        M_VER, H, R, 1e-5f, stream);
                }
            };

            cudaGraph_t vg = nullptr;
            cudaGraphExec_t vge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "vcap");
            run_verify_40();
            chk(cudaStreamEndCapture(stream, &vg), "vend");
            chk(cudaGraphInstantiate(&vge, vg, nullptr, nullptr, 0), "vinst");
            chk(cudaGraphDestroy(vg), "vdg");

            auto wall_v = [&](auto&& fn) -> double {
                for (int w = 0; w < 3; ++w) { fn(); chk(cudaStreamSynchronize(stream), "w"); }
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 20; ++it) { fn(); chk(cudaStreamSynchronize(stream), "s"); }
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
            };
            ver_m4_eager_ms = wall_v([&]() { run_verify_40(); });
            ver_m4_graph_ms = wall_v([&]() { chk(cudaGraphLaunch(vge, stream), "vgl"); });
            std::printf("  40-Block Verify M=4 (32xGDP-Ring + 28xEXL3-MoE + 40xWR): VERIFY_GRAPHS=0: %.3f ms | VERIFY_GRAPHS=1: %.3f ms | Saved: %+.3f ms (%.2fx)\n",
                        ver_m4_eager_ms, ver_m4_graph_ms, ver_m4_eager_ms - ver_m4_graph_ms, ver_m4_eager_ms / ver_m4_graph_ms);

            chk(cudaGraphExecDestroy(vge), "dvge");
            pool.release();
            chk(cudaFree(d_pool), "f"); chk(cudaFree(d_s), "f"); chk(cudaFree(d_u), "f");
            chk(cudaFree(d_wl), "f"); chk(cudaFree(d_rl), "f"); chk(cudaFree(d_r1), "f");
            chk(cudaFree(d_nw), "f"); chk(cudaFree(d_out), "f"); chk(cudaFree(d_x), "f");
            chk(cudaFree(d_y), "f"); chk(cudaFree(d_ids), "f"); chk(cudaFree(d_w), "f");
            chk(cudaFree(d_slot), "f"); chk(cudaFree(d_qkv), "f"); chk(cudaFree(d_cw), "f");
            chk(cudaFree(d_cs), "f"); chk(cudaFree(d_g), "f"); chk(cudaFree(d_beta), "f");
            chk(cudaFree(d_ssm), "f"); chk(cudaFree(d_gout), "f");
        }
    }

    // ------------------------------------------------------------------------
    // [13D] 128K Long-Context Tiled 16x16 Indexer Prefill A/B (32K / 64K / 128K, M=512, 8 DSA layers)
    // ------------------------------------------------------------------------
    {
        constexpr int M_PF = 512, idx_h = 4, idx_d = 128, topk = 2048;
        std::printf("\n=== [13D] Phase-3A2 Tiled 16x16 Indexer Prefill A/B (M=%d, 8 DSA layers, 32K / 64K / 128K) ===\n", M_PF);

        for (int ctx : {32768, 65536, 131072}) {
            const int past_len = ctx - M_PF;
            const int max_seq = ctx;
            const size_t rb = dsa_idx_k_row_bytes(idx_d);
            const size_t rb_i4 = dsa_idx_k_row_bytes_i4(idx_d);
            const int score_chunk = std::min(M_PF, std::max(1, int((16ULL << 20) / (size_t(max_seq) * sizeof(float)))));

            uint8_t* d_ik = nullptr;
            uint8_t* d_ik_i4 = nullptr;
            float *d_iq = nullptr, *d_iws = nullptr, *d_scores = nullptr;
            int32_t *d_topk = nullptr, *d_cnt = nullptr;
            chk(cudaMalloc(&d_ik, size_t(max_seq) * rb), "m");
            chk(cudaMalloc(&d_ik_i4, size_t(max_seq) * rb_i4), "m");
            chk(cudaMalloc(&d_iq, size_t(M_PF) * idx_h * idx_d * 4), "m");
            chk(cudaMalloc(&d_iws, size_t(M_PF) * idx_h * 4), "m");
            chk(cudaMalloc(&d_scores, size_t(score_chunk) * size_t(max_seq) * 4), "m");
            chk(cudaMalloc(&d_topk, size_t(M_PF) * topk * 4), "m");
            chk(cudaMalloc(&d_cnt, size_t(M_PF) * 4), "m");
            chk(cudaMemset(d_ik, 0x3C, size_t(max_seq) * rb), "z");
            chk(cudaMemset(d_ik_i4, 0x3C, size_t(max_seq) * rb_i4), "z");
            chk(cudaMemset(d_iq, 0x3D, size_t(M_PF) * idx_h * idx_d * 4), "z");
            chk(cudaMemset(d_iws, 0x3F, size_t(M_PF) * idx_h * 4), "z");

            const double tiled_1l_ms = bench_gpu_ms(2, 6, stream, [&](int) {
                for (int off = 0; off < M_PF; off += score_chunk) {
                    const int sm = std::min(score_chunk, M_PF - off);
                    launch_dsa_idx_score_topk(
                        d_iq + size_t(off) * idx_h * idx_d,
                        d_iws + size_t(off) * idx_h,
                        d_ik, d_scores,
                        d_topk + size_t(off) * topk,
                        d_cnt + off,
                        past_len + off, sm, idx_h, idx_d, topk, stream, false);
                }
            });
            const double i4_1l_ms = bench_gpu_ms(2, 6, stream, [&](int) {
                for (int off = 0; off < M_PF; off += score_chunk) {
                    const int sm = std::min(score_chunk, M_PF - off);
                    launch_dsa_idx_score_topk(
                        d_iq + size_t(off) * idx_h * idx_d,
                        d_iws + size_t(off) * idx_h,
                        d_ik_i4, d_scores,
                        d_topk + size_t(off) * topk,
                        d_cnt + off,
                        past_len + off, sm, idx_h, idx_d, topk, stream, true);
                }
            });
            std::printf("  ctx=%6d (M=%d, chunk=%3d): 8x FP8 = %7.2f ms | 8x INT4 = %7.2f ms\n",
                        ctx, M_PF, score_chunk, tiled_1l_ms * 8.0, i4_1l_ms * 8.0);

            chk(cudaFree(d_ik), "f"); chk(cudaFree(d_ik_i4), "f"); chk(cudaFree(d_iq), "f"); chk(cudaFree(d_iws), "f");
            chk(cudaFree(d_scores), "f"); chk(cudaFree(d_topk), "f"); chk(cudaFree(d_cnt), "f");
        }
    }

    // ------------------------------------------------------------------------
    // [13E] Exact 95B Non-Weight VRAM Footprint Accounting (Before vs After Phase-3A2)
    // ------------------------------------------------------------------------
    {
        constexpr double kMiB = 1024.0 * 1024.0;
        const double old_ytmp_mib     = (512.0 * 32768.0 * 4.0) / kMiB; // 64.0 MiB
        const double new_ytmp_mib     = (512.0 * 16896.0 * 2.0) / kMiB; // 16.5 MiB
        const double old_qkv_tmp_mib  = (512.0 * 16896.0 * 4.0) / kMiB; // 33.0 MiB
        const double new_qkv_tmp_mib  = 0.0;                            // aliased to d_ffn_inter_
        const double gdp_slot_mib     = (32.0 * 24.0 * 64.0 * 128.0 * 4.0 + 32.0 * 16896.0 * 3.0 * 4.0) / kMiB; // 30.19 MiB
        const double old_gdp_ring_mib = 7.0 * gdp_slot_mib;             // 211.31 MiB (1 + 6 hist)
        const double new_gdp_k3_mib   = 4.0 * gdp_slot_mib;             // 120.75 MiB (4-slot ring)
        const double new_gdp_k0_mib   = 1.0 * gdp_slot_mib;             // 30.19 MiB (MTP=0)
        const double old_idx_sc_mib   = 64.0;
        const double new_idx_sc_mib   = 16.0;
        const double reclaimed_k3     = (old_ytmp_mib - new_ytmp_mib) + (old_qkv_tmp_mib - new_qkv_tmp_mib) +
                                        (old_gdp_ring_mib - new_gdp_k3_mib) + (old_idx_sc_mib - new_idx_sc_mib);
        const double reclaimed_k0     = (old_ytmp_mib - new_ytmp_mib) + (old_qkv_tmp_mib - new_qkv_tmp_mib) +
                                        (old_gdp_ring_mib - new_gdp_k0_mib) + (old_idx_sc_mib - new_idx_sc_mib);

        std::printf("\n=== [13E] Phase-3A2 Exact 95B Non-Weight VRAM Reclaim (M=512, 32K/64K Context) ===\n");
        std::printf("  d_scratch_bf16_ EXL3 y_tmp   : %6.2f -> %6.2f MiB (Saved %6.2f MiB)\n", old_ytmp_mib, new_ytmp_mib, old_ytmp_mib - new_ytmp_mib);
        std::printf("  d_gdp_qkv_tmp_ (aliased)     : %6.2f -> %6.2f MiB (Saved %6.2f MiB)\n", old_qkv_tmp_mib, new_qkv_tmp_mib, old_qkv_tmp_mib);
        std::printf("  GDP State Ring (k=3 / k=0)   : %6.2f -> %6.2f / %5.2f MiB (Saved %6.2f / %6.2f MiB)\n",
                    old_gdp_ring_mib, new_gdp_k3_mib, new_gdp_k0_mib,
                    old_gdp_ring_mib - new_gdp_k3_mib, old_gdp_ring_mib - new_gdp_k0_mib);
        std::printf("  d_idx_scores_ cap            : %6.2f -> %6.2f MiB (Saved %6.2f MiB)\n", old_idx_sc_mib, new_idx_sc_mib, old_idx_sc_mib - new_idx_sc_mib);
        std::printf("  TOTAL Buffer Reclaim (k=3)   : %6.2f MiB  (k=0 / spec=0: %6.2f MiB)\n", reclaimed_k3, reclaimed_k0);
        std::printf("  HIP EXL3 Smart Arena Reserve : 1536.0 -> 512.0 MiB (+1024.0 MiB usable arena -> ~23.45 GiB on 24 GiB XTX!)\n");
        std::printf("  Prefix State Snapshot (INT8) :  30.19 -> 12.56 MiB/snapshot (default NEFON_STATETIER_INT8=1)\n");
    }

    chk(cudaStreamDestroy(stream), "destroy p3a2 stream");
}

} // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    int dev = 0;
    chk(cudaGetDevice(&dev), "get device");
    chk(cudaGetDeviceProperties(&prop, dev), "get device props");
    std::printf("NemoChonk-Nano 95B Benchmark on GPU %d: %s\n", dev, prop.name);

    bool only_exl3 = false;
    bool only_q4 = false;
    bool only_dsa = false;
    bool only_exl3_bb = false;
    bool only_speedups = false;
    bool only_gdp = false;
    bool only_phase2 = false;
    bool only_phase3a2 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--exl3-bench") == 0) only_exl3 = true;
        else if (std::strcmp(argv[i], "--q4-bench") == 0) only_q4 = true;
        else if (std::strcmp(argv[i], "--dsa-bench") == 0) only_dsa = true;
        else if (std::strcmp(argv[i], "--exl3-backbone-bench") == 0) only_exl3_bb = true;
        else if (std::strcmp(argv[i], "--speedups-bench") == 0) only_speedups = true;
        else if (std::strcmp(argv[i], "--gdp-bench") == 0) only_gdp = true;
        else if (std::strcmp(argv[i], "--phase2-bench") == 0) only_phase2 = true;
        else if (std::strcmp(argv[i], "--phase3a2-bench") == 0) only_phase3a2 = true;
    }

    if (only_exl3) {
        bench_exl3_weg2_95b();
        return 0;
    }
    if (only_q4) {
        bench_q4_trunk_95b();
        return 0;
    }
    if (only_dsa) {
        bench_dsa_4k_32k();
        return 0;
    }
    if (only_exl3_bb) {
        bench_exl3_backbone_95b();
        return 0;
    }
    if (only_speedups) {
        bench_sparse_w2_and_q4_shortlist();
        return 0;
    }
    if (only_gdp) {
        bench_gdp_and_wr_95b();
        return 0;
    }
    if (only_phase2) {
        bench_phase2_mtp_graphs_and_exl3_prefill();
        return 0;
    }
    if (only_phase3a2) {
        bench_phase3a2_all();
        return 0;
    }

    BenchSummary sum;
    bench_lm_head(sum);
    bench_moe_tier0_gpu(sum);
    bench_moe_tier1_cpu(sum);
    bench_gdp_dsa_lru_statetier(sum);
    print_projected_summary(sum);
    bench_exl3_weg2_95b();
    bench_q4_trunk_95b();
    return 0;
}
