#include "nemochonk_kernels.cuh"
#include "nemochonk_mxfp4_cpu.hpp"
#include "nemochonk_quant.cuh"
#include "pure_lru.cuh"

#include <algorithm>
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
        uint16_t* d_state_sc = nullptr;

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
        chk(cudaMalloc(&d_state_sc, kTotalScales * sizeof(uint16_t)), "malloc statetier sc");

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
        const double i8_mib = static_cast<double>(kTotalStateElems + kTotalScales * sizeof(uint16_t)) / (1024.0 * 1024.0);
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

} // namespace

int main() {
    cudaDeviceProp prop{};
    int dev = 0;
    chk(cudaGetDevice(&dev), "get device");
    chk(cudaGetDeviceProperties(&prop, dev), "get device props");
    std::printf("NemoChonk-Nano 95B Benchmark on GPU %d: %s\n", dev, prop.name);

    BenchSummary sum;
    bench_lm_head(sum);
    bench_moe_tier0_gpu(sum);
    bench_moe_tier1_cpu(sum);
    bench_gdp_dsa_lru_statetier(sum);
    print_projected_summary(sum);
    return 0;
}
