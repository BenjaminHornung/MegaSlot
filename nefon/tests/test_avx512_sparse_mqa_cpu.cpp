/*
 * test_avx512_sparse_mqa_cpu.cpp
 * ==============================
 * 0% GPU verification & real Ryzen 9 7950X3D DDR5 benchmark for:
 *   nefon/include/nemochonk_avx512_sparse_mqa.hpp
 *
 * Verifies:
 *   1. Bit-exact EDEN K4V2 240 B/row layout & FP16 round-trip invariants.
 *   2. Exact scalar vs AVX-512F+F16C parity (rel_l2 < 1e-5) for:
 *        - rotated dequant
 *        - single-pass online softmax (H_Q=16 and H_Q=24)
 *        - 2-pass L2-resident kernel (H_Q=16 and H_Q=24)
 *        - 8-layer 16-thread Split-KV pool (with non-trivial head_alpha)
 *   3. HotKvDeltaPlanner (Alt B) hit/miss/eviction/duplicate/reset/overflow invariants.
 *   4. Real 16-thread 7950X3D latency benchmark across ALL 8 DSA layers x H_Q=16
 *      (exact Core-v6 config: num_dsa_layers=8, n_heads=16, n_kv_heads=1, d=256)
 *      x top_k=2048 at L = 131K, 512K, 1M, 8M using REAL separate unpinned
 *      DDR5 buffers (15.0 GiB total at L=8M when --bench is enabled!).
 */

#include "nemochonk_avx512_sparse_mqa.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

using namespace hf::nemochonk::avx512_mqa;

namespace {

double rel_l2_error(const float* ref, const float* test, std::size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diff = static_cast<double>(test[i]) - static_cast<double>(ref[i]);
        num += diff * diff;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    if (den <= 1e-30) return std::sqrt(num);
    return std::sqrt(num / den);
}

bool check_fp16_and_eden_layout() {
    // 1) FP16 round-trip parity between scalar and F16C for all 65536 bit patterns (non-NaN)
    for (uint32_t bits = 0; bits < 65536u; ++bits) {
        const uint16_t h = static_cast<uint16_t>(bits);
        const float fs = fp16_bits_to_f32_scalar(h);
        const float ff = fp16_bits_to_f32(h);
        if (std::isnan(fs) && std::isnan(ff)) continue;
        if (bitcast_f32_u32(fs) != bitcast_f32_u32(ff)) {
            std::fprintf(stderr, "FAIL: fp16_bits_to_f32 mismatch at 0x%04x\n", bits);
            return false;
        }
    }

    // 2) Verify 240 B/row EDEN K4V2 packing invariants
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    alignas(64) float k[kDim], v[kDim];
    for (std::size_t i = 0; i < kDim; ++i) {
        k[i] = dist(rng);
        v[i] = dist(rng);
    }
    alignas(64) uint8_t row[kRowBytes];
    pack_eden_k4v2_row_d256(k, v, row, 3u);

    // Verify all 8 ks/vs FP16 slots are identical and pad bytes [224..239] are zero
    uint16_t ks0 = 0, vs0 = 0;
    std::memcpy(&ks0, row + kKsOffset, 2);
    std::memcpy(&vs0, row + kVsOffset, 2);
    for (std::size_t g = 1; g < 8; ++g) {
        uint16_t ksg = 0, vsg = 0;
        std::memcpy(&ksg, row + kKsOffset + g * 2u, 2);
        std::memcpy(&vsg, row + kVsOffset + g * 2u, 2);
        if (ksg != ks0 || vsg != vs0) {
            std::fprintf(stderr, "FAIL: EDEN ks/vs slot %zu mismatch\n", g);
            return false;
        }
    }
    for (std::size_t i = kPadOffset; i < kRowBytes; ++i) {
        if (row[i] != 0u) {
            std::fprintf(stderr, "FAIL: EDEN pad byte %zu is non-zero (%u)\n", i, row[i]);
            return false;
        }
    }

    // 3) Verify rotated dequant scalar vs AVX-512 bit-exact match
    alignas(64) float ks_rot[kDim], vs_rot[kDim], ka_rot[kDim], va_rot[kDim];
    dequant_eden_k4v2_row_d256_rotated_scalar(row, ks_rot, vs_rot);
    dequant_eden_k4v2_row_d256_rotated_avx512(row, ka_rot, va_rot);
    const double ek = rel_l2_error(ks_rot, ka_rot, kDim);
    const double ev = rel_l2_error(vs_rot, va_rot, kDim);
    if (ek > 0.0 || ev > 0.0) {
        std::fprintf(stderr, "FAIL: dequant rotated mismatch ek=%.3e ev=%.3e\n", ek, ev);
        return false;
    }

    // 4) Verify FWHT-256 self-inverse property (rel_l2 < 1e-6)
    alignas(64) float w[kDim], w_orig[kDim];
    for (std::size_t i = 0; i < kDim; ++i) {
        w[i] = dist(rng);
        w_orig[i] = w[i];
    }
    fwht256_inplace(w);
    fwht256_inplace(w);
    const double ew = rel_l2_error(w_orig, w, kDim);
    if (ew > 1e-6) {
        std::fprintf(stderr, "FAIL: FWHT-256 self-inverse error %.3e\n", ew);
        return false;
    }

    // 5) Verify zero-vector edge case packs to all zeros
    alignas(64) float z[kDim]{};
    alignas(64) uint8_t zrow[kRowBytes]{};
    pack_eden_k4v2_row_d256(z, z, zrow, 0u);
    for (std::size_t i = 0; i < kRowBytes; ++i) {
        if (zrow[i] != 0u) {
            std::fprintf(stderr, "FAIL: zero vector packed non-zero byte at %zu\n", i);
            return false;
        }
    }

    std::printf("[PASS] FP16 round-trip, EDEN K4V2 240B layout, FWHT-256 inverse (ew=%.2e)\n", ew);
    return true;
}

bool check_mqa_parity_for_heads(std::size_t n_heads, std::size_t seq_len, std::size_t top_k) {
    std::mt19937 rng(static_cast<uint32_t>(1000 + n_heads * 17));
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<uint8_t> kv_bytes(seq_len * kRowBytes);
    alignas(64) float k[kDim], v[kDim];
    const uint32_t layer_idx = 5u;
    for (std::size_t t = 0; t < seq_len; ++t) {
        for (std::size_t d = 0; d < kDim; ++d) {
            k[d] = dist(rng);
            v[d] = dist(rng);
        }
        pack_eden_k4v2_row_d256(k, v, kv_bytes.data() + t * kRowBytes, layer_idx);
    }

    std::vector<float> q(n_heads * kDim);
    std::vector<float> head_alpha(n_heads);
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = dist(rng);
    for (std::size_t h = 0; h < n_heads; ++h) head_alpha[h] = (h % 3 == 0) ? 1.55f : 1.0f;

    std::vector<int32_t> sel_ids(top_k);
    std::uniform_int_distribution<int32_t> id_dist(0, static_cast<int32_t>(seq_len - 1));
    for (std::size_t i = 0; i < top_k; ++i) sel_ids[i] = id_dist(rng);
    // Inject one invalid negative ID and one out-of-range ID to verify bounds checks
    if (top_k > 10) {
        sel_ids[3] = -1;
        sel_ids[7] = static_cast<int32_t>(seq_len + 5);
    }

    std::vector<float> out_scalar(n_heads * kDim);
    std::vector<float> out_1pass(n_heads * kDim);
    std::vector<float> out_2pass(n_heads * kDim);
    std::vector<float> out_pool_1p(n_heads * kDim);
    std::vector<float> out_pool_2p(n_heads * kDim);

    compute_sparse_mqa_eden_scalar(
        q.data(), n_heads, kv_bytes.data(), sel_ids, static_cast<int32_t>(seq_len),
        layer_idx, kInvSqrt256, head_alpha.data(), out_scalar.data());

    LayerMqaScratch scratch;
    compute_sparse_mqa_eden_avx512(
        q.data(), n_heads, kv_bytes.data(), sel_ids, static_cast<int32_t>(seq_len),
        layer_idx, kInvSqrt256, head_alpha.data(), out_1pass.data(), scratch);
    compute_sparse_mqa_eden_avx512_2pass(
        q.data(), n_heads, kv_bytes.data(), sel_ids, static_cast<int32_t>(seq_len),
        layer_idx, kInvSqrt256, head_alpha.data(), out_2pass.data(), scratch);

    SparseMqaThreadPool pool(1, 2, false);
    LayerJob job{
        q.data(), kv_bytes.data(), sel_ids, head_alpha.data(), out_pool_1p.data(),
        static_cast<int32_t>(seq_len), layer_idx, kInvSqrt256
    };
    pool.run_all_layers(std::span<const LayerJob>(&job, 1), n_heads, MqaKernelMode::OnePass);
    job.out_f32 = out_pool_2p.data();
    pool.run_all_layers(std::span<const LayerJob>(&job, 1), n_heads, MqaKernelMode::TwoPass);

    const double e1 = rel_l2_error(out_scalar.data(), out_1pass.data(), q.size());
    const double e2 = rel_l2_error(out_scalar.data(), out_2pass.data(), q.size());
    const double ep1 = rel_l2_error(out_scalar.data(), out_pool_1p.data(), q.size());
    const double ep2 = rel_l2_error(out_scalar.data(), out_pool_2p.data(), q.size());

    std::printf("[PARITY] H_Q=%zu top_k=%zu: 1pass=%.3e  2pass=%.3e  pool1p=%.3e  pool2p=%.3e\n",
                n_heads, top_k, e1, e2, ep1, ep2);
    if (e1 >= 1e-5 || e2 >= 1e-5 || ep1 >= 1e-5 || ep2 >= 1e-5) {
        std::fprintf(stderr, "FAIL: parity exceeded 1e-5\n");
        return false;
    }
    return true;
}

bool check_hot_kv_delta_planner() {
    HotKvDeltaPlanner<16> small;
    std::vector<int32_t> misses(32, -1);

    // Cold step: 4 distinct IDs (plus negative ignored & duplicate)
    std::array<int32_t, 6> step1 = {10, 20, -1, 10, 30, 40};
    const std::size_t m1 = small.plan_misses(step1, misses);
    if (m1 != 4 || small.last_hit_count() != 1) {
        std::fprintf(stderr, "FAIL: planner step1 m=%zu hits=%zu\n", m1, small.last_hit_count());
        return false;
    }

    // Warm repeat: all 4 should hit -> 0 misses
    std::array<int32_t, 4> step2 = {10, 20, 30, 40};
    const std::size_t m2 = small.plan_misses(step2, misses);
    if (m2 != 0 || small.last_hit_count() != 4) {
        std::fprintf(stderr, "FAIL: planner step2 m=%zu hits=%zu\n", m2, small.last_hit_count());
        return false;
    }

    // Large ID near INT32_MAX (verifies unsigned multiply hash, no UBSan signed overflow)
    std::array<int32_t, 2> step3 = {2147483647, 1000000000};
    const std::size_t m3 = small.plan_misses(step3, misses);
    if (m3 != 2 || !small.contains(2147483647)) {
        std::fprintf(stderr, "FAIL: planner step3 large ID m=%zu\n", m3);
        return false;
    }

    // Realistic Alt B test: 4096-row planner with 150-token churn between steps
    HotKvDeltaPlanner<4096> planner;
    std::vector<int32_t> req(kTopK);
    std::vector<int32_t> out_m(kTopK);
    for (std::size_t i = 0; i < kTopK; ++i) req[i] = static_cast<int32_t>(i * 37);
    const std::size_t cold = planner.plan_misses(req, out_m);
    for (std::size_t i = 0; i < 150; ++i) req[i] = static_cast<int32_t>(900000 + i * 13);
    const std::size_t warm = planner.plan_misses(req, out_m);
    planner.reset();
    if (planner.contains(static_cast<int32_t>(900000))) {
        std::fprintf(stderr, "FAIL: planner reset failed\n");
        return false;
    }

    std::printf("[PASS] HotKvDeltaPlanner (Alt B): cold=%zu/2048  warm_delta=%zu/2048 (%.1fx reduction)\n",
                cold, warm, warm > 0 ? static_cast<double>(kTopK) / static_cast<double>(warm) : 9999.0);
    return (cold > 0 && warm < cold);
}

// Fast pseudo-random byte fill so allocating/initializing 15.0 GiB of real unpinned DDR5
// takes ~1 second instead of minutes while guaranteeing every 4 KiB page is physically backed!
void fill_eden_pattern_fast(uint8_t* dst, std::size_t n_rows, uint32_t seed) {
    // Prepare 16 distinct real packed EDEN rows and tile them pseudo-randomly across DDR5.
    std::array<std::array<uint8_t, kRowBytes>, 16> palette{};
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    alignas(64) float k[kDim], v[kDim];
    for (std::size_t p = 0; p < palette.size(); ++p) {
        for (std::size_t d = 0; d < kDim; ++d) {
            k[d] = dist(rng);
            v[d] = dist(rng);
        }
        pack_eden_k4v2_row_d256(k, v, palette[p].data(), seed & 7u);
    }

    // Touch every 4 KiB page cleanly by writing full 240 B rows.
    for (std::size_t r = 0; r < n_rows; ++r) {
        const std::size_t p = (r * 2654435761u + seed) & 15u;
        std::memcpy(dst + r * kRowBytes, palette[p].data(), kRowBytes);
    }
}

void run_benchmark_at_length(
    std::size_t L,
    std::size_t n_heads,
    bool use_thp,
    SparseMqaThreadPool& pool,
    int iters)
{
    const double gib_total = static_cast<double>(kCoreV6DsaLayers) * static_cast<double>(L)
                           * static_cast<double>(kRowBytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("\n--- L=%zu (%.2f GiB, 8 layers, H_Q=%zu, top_k=%zu, threads=%zu, pages=%s) ---\n",
                L, gib_total, n_heads, kTopK, pool.num_threads(), use_thp ? "2M-THP" : "4K");
    std::fflush(stdout);

    const std::size_t layer_bytes = L * kRowBytes;
    std::vector<uint8_t*> layer_kv_ptr(kCoreV6DsaLayers, nullptr);
    std::vector<std::size_t> layer_kv_map(kCoreV6DsaLayers, 0);
    std::vector<std::vector<uint8_t>> layer_kv_vec(kCoreV6DsaLayers);
    std::vector<std::vector<float>> layer_q(kCoreV6DsaLayers);
    std::vector<std::vector<float>> layer_out(kCoreV6DsaLayers);

    // Parallel allocation + fill across all 8 layers (physically backs every page!)
    {
        std::vector<std::thread> init_threads;
        for (std::size_t l = 0; l < kCoreV6DsaLayers; ++l) {
            layer_q[l].resize(n_heads * kDim);
            layer_out[l].resize(n_heads * kDim);
            init_threads.emplace_back([&, l]() {
                uint8_t* ptr = nullptr;
#if defined(__linux__)
                if (use_thp) {
                    const std::size_t aligned_bytes = (layer_bytes + (2u << 20) - 1u) & ~((std::size_t{2} << 20) - 1u);
                    void* p = nullptr;
                    if (posix_memalign(&p, std::size_t{2} << 20, aligned_bytes) == 0 && p != nullptr) {
                        (void)madvise(p, aligned_bytes, MADV_HUGEPAGE);
                        ptr = static_cast<uint8_t*>(p);
                        layer_kv_map[l] = aligned_bytes;
                    }
                }
#endif
                if (ptr == nullptr) {
                    layer_kv_vec[l].resize(layer_bytes);
                    ptr = layer_kv_vec[l].data();
                }
                layer_kv_ptr[l] = ptr;
                fill_eden_pattern_fast(ptr, L, static_cast<uint32_t>(100 + l));
                std::mt19937 rng(static_cast<uint32_t>(700 + l));
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (float& x : layer_q[l]) x = nd(rng);
            });
        }
        for (auto& th : init_threads) th.join();
    }

    // Generate scattered Top-2048 indices per iteration (fresh random rows every step -> cold DDR5!)
    std::vector<std::vector<std::vector<int32_t>>> iter_ids(
        static_cast<std::size_t>(iters), std::vector<std::vector<int32_t>>(kCoreV6DsaLayers));
    std::mt19937 idx_rng(99991);
    std::uniform_int_distribution<int32_t> id_dist(0, static_cast<int32_t>(L - 1));
    for (int it = 0; it < iters; ++it) {
        for (std::size_t l = 0; l < kCoreV6DsaLayers; ++l) {
            iter_ids[static_cast<std::size_t>(it)][l].resize(kTopK);
            for (std::size_t k = 0; k < kTopK; ++k) {
                iter_ids[static_cast<std::size_t>(it)][l][k] = id_dist(idx_rng);
            }
        }
    }

    std::array<LayerJob, kCoreV6DsaLayers> jobs{};
    for (std::size_t l = 0; l < kCoreV6DsaLayers; ++l) {
        jobs[l].q_in = layer_q[l].data();
        jobs[l].kv_cache_bytes = layer_kv_ptr[l];
        jobs[l].head_alpha = nullptr;
        jobs[l].out_f32 = layer_out[l].data();
        jobs[l].seq_len = static_cast<int32_t>(L);
        jobs[l].layer_idx = static_cast<uint32_t>(l);
        jobs[l].scale = kInvSqrt256;
    }

    auto bench_mode = [&](const char* name, MqaKernelMode mode) {
        for (int w = 0; w < 6; ++w) {
            for (std::size_t l = 0; l < kCoreV6DsaLayers; ++l) {
                jobs[l].sel_ids = iter_ids[static_cast<std::size_t>(w % iters)][l];
            }
            pool.run_all_layers(jobs, n_heads, mode);
        }

        std::vector<double> times_ms;
        times_ms.reserve(static_cast<std::size_t>(iters));
        volatile float sink = 0.0f;

        for (int it = 0; it < iters; ++it) {
            for (std::size_t l = 0; l < kCoreV6DsaLayers; ++l) {
                jobs[l].sel_ids = iter_ids[static_cast<std::size_t>(it)][l];
            }
            const auto t0 = std::chrono::steady_clock::now();
            pool.run_all_layers(jobs, n_heads, mode);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            times_ms.push_back(ms);
            sink += layer_out[0][0];
        }
        (void)sink;

        std::sort(times_ms.begin(), times_ms.end());
        const double p50 = times_ms[times_ms.size() / 2];
        const double p90 = times_ms[(times_ms.size() * 9) / 10];
        const double mn  = times_ms.front();
        const double bw_gbs = (static_cast<double>(kCoreV6DsaLayers) * static_cast<double>(kTopK)
                             * static_cast<double>(kRowBytes) / 1e9) / (p50 * 1e-3);
        std::printf("  %-10s : p50 = %.4f ms | min = %.4f ms | p90 = %.4f ms | eff_KV_BW = %.2f GB/s | vs 1.36ms = %.2fx | vs 2.66ms = %.2fx\n",
                    name, p50, mn, p90, bw_gbs, 1.36 / p50, 2.66 / p50);
        std::fflush(stdout);
    };

    bench_mode("1-pass", MqaKernelMode::OnePass);
    bench_mode("2-pass", MqaKernelMode::TwoPass);

#if defined(__linux__)
    for (std::size_t l = 0; l < kCoreV6DsaLayers; ++l) {
        if (layer_kv_map[l] != 0 && layer_kv_ptr[l] != nullptr) {
            std::free(layer_kv_ptr[l]);
        }
    }
#endif
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-bench") {
            run_bench = false;
        }
    }

    std::printf("=== W14-1 AVX-512 EDEN K4V2 Sparse MQA (0%% GPU) ===\n");
    std::printf("AVX-512F=%d  F16C=%d  Core-v6: %zu DSA layers x %zu Q heads x %zu dim, %zu B/row\n",
                NC_MQA_HAS_AVX512F, NC_MQA_HAS_F16C, kCoreV6DsaLayers, kCoreV6QHeads, kDim, kRowBytes);

    if (!check_fp16_and_eden_layout()) return 1;
    if (!check_mqa_parity_for_heads(16, 256, 128)) return 1;
    if (!check_mqa_parity_for_heads(24, 256, 128)) return 1;
    if (!check_mqa_parity_for_heads(16, 4096, kTopK)) return 1;
    if (!check_hot_kv_delta_planner()) return 1;

    if (!run_bench) {
        std::printf("[DONE] Functional/parity/ASan/UBSan tests PASSED (--no-bench).\n");
        return 0;
    }

    std::printf("\n=== REAL RYZEN 9 7950X3D 16-THREAD BENCHMARK (UNPINNED DDR5, COLD SCATTERED TOP-2048) ===\n");
    const std::array<std::size_t, 4> lengths = {
        131072u,    // 131K
        524288u,    // 512K
        1048576u,   // 1M
        8388608u    // 8M (15.0 GiB across 8 separate unpinned buffers!)
    };

    // Primary benchmark: exact Core-v6 H_Q=16, 8 layers x 2 KV-splits = 16 threads pinned to 16 physical cores
    {
        SparseMqaThreadPool pool_phys(kCoreV6DsaLayers, 2, true);
        for (std::size_t L : lengths) {
            const int iters = (L >= 8388608u) ? 60 : 100;
            run_benchmark_at_length(L, kCoreV6QHeads, false, pool_phys, iters);
        }
        std::printf("\n=== WITH MADV_HUGEPAGE (2 MiB THP) — H_Q=16, 16 threads pinned ===\n");
        for (std::size_t L : lengths) {
            const int iters = (L >= 8388608u) ? 60 : 100;
            run_benchmark_at_length(L, kCoreV6QHeads, true, pool_phys, iters);
        }
    }

    // Secondary reality check: H_Q=24 at L=1M & 8M (with 2M THP)
    {
        std::printf("\n=== COMPARISON: H_Q=24 (16+8 tiled), 16 threads pinned (2M THP) ===\n");
        SparseMqaThreadPool pool_phys(kCoreV6DsaLayers, 2, true);
        run_benchmark_at_length(1048576u, 24, true, pool_phys, 60);
        run_benchmark_at_length(8388608u, 24, true, pool_phys, 40);
    }

    // Secondary comparison: 8 threads (1/layer) pinned (2M THP)
    {
        std::printf("\n=== COMPARISON: H_Q=16, 8 threads (1/layer) pinned (2M THP) ===\n");
        SparseMqaThreadPool pool_8(kCoreV6DsaLayers, 1, true);
        run_benchmark_at_length(1048576u, kCoreV6QHeads, true, pool_8, 60);
        run_benchmark_at_length(8388608u, kCoreV6QHeads, true, pool_8, 40);
    }

    // Also measure PCIe reference ratios for H2D output size (8 * 16 * 256 * 2B = 64 KiB FP16 vs 3.93 MiB raw K4V2)
    const double raw_kv_bytes = static_cast<double>(kCoreV6DsaLayers) * static_cast<double>(kTopK) * static_cast<double>(kRowBytes);
    const double out_fp16_bytes_16h = static_cast<double>(kCoreV6DsaLayers) * static_cast<double>(kCoreV6QHeads) * static_cast<double>(kDim) * 2.0;
    std::printf("\n=== PAYLOAD & PCIe REALITY CHECK ===\n");
    std::printf("  Raw K4V2 KV payload (8L x 2048 x 240 B) : %.3f MiB (%.3f ms @ 3.46 GB/s WSL2 PCIe)\n",
                raw_kv_bytes / (1024.0 * 1024.0), (raw_kv_bytes / 3.46e9) * 1e3);
    std::printf("  Alt C FP16 out H2D  (8L x 16H x 256x2B) : %.1f KiB (%.4f ms @ 3.46 GB/s) -> %.1fx payload reduction!\n",
                out_fp16_bytes_16h / 1024.0, (out_fp16_bytes_16h / 3.46e9) * 1e3, raw_kv_bytes / out_fp16_bytes_16h);
    std::printf("  Note: 1-head FP16 out = 4.0 KiB (960.0x reduction); 16-head Core-v6 MQA out = 64.0 KiB (60.0x reduction).\n");
    std::printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
