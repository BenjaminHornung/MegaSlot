// Wave-75 Standalone Adversarial CPU Proof & Benchmark for Mathematically-Airtight
// 0-FN WMMA / BF16 / Opus-K2 / ExactF32 SID Slab Pruner (0% GPU, pure LF).
//
// Compile & run (delete /tmp binary afterward!):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Inefon/include
//       nefon/tests/test_w75_sid_wmma_0fn_cpu.cpp -o /tmp/test_w75_sid_wmma_0fn_cpu
//       && /tmp/test_w75_sid_wmma_0fn_cpu
//
// Proves & verifies:
//   1. Astra P0 Counterexample (WMMA FP16 input rounding + cancellation, R=4096, topk=2048, M=128)
//   2. Astra P1 Counterexample (AVX FMA seed overestimation 1.118e-7 vs 0, 2^-25 winner kept)
//   3. Astra P1 Plan API Mask-Size Bug (4096-row vs 8192-row granularity mismatch, short/long/empty)
//   4. Wave-75 New Hardening Proofs:
//        - HIP v_rcp_f32 / CUDA rcp.approx.f32 +-4 ULP midpoint rounding flip on 1.0f / q_sc
//        - Worst-case RTZ + FTZ tensor-core dot128 accumulation + subnormal * huge weight
//        - FP32/BF16 overflow fail-closed in both SubsetNorm15 & PerHead modes
//        - OpusK2Q12 & OpusK2Q8 exact int32 group-32 WMMA scoring parity
//   5. 120,000+ randomized adversarial near-cancellation / extreme-scale / subnormal /
//      negative-weight / v_rcp-perturbed fuzz cases -> MUST achieve 0 bound violations & 0 FNs!
//   6. End-to-end multi-slab near-tied top-K fuzzing across ExactF32/WmmaFp16/Bf16Fused/OpusK2Q12 -> 0 FN!
//   7. Realistic 512K & 1M clustered + heavy-tailed power-law DSA pruning rate & CPU latency benchmark!

#include "nemochonk_gsk_slab_plan.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace idx = hf::nemochonk::avx512_idx;
namespace gsk = hf::nemochonk::gsk;

namespace {

uint64_t g_checks = 0;

void fail_at(const char* expr, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    std::abort();
}

#define CHECK(cond)                       \
    do {                                  \
        if (!(cond)) fail_at(#cond, __LINE__); \
        ++g_checks;                       \
    } while (0)

// Exact IEEE-754 float -> BF16 round-to-nearest-even (mirrors nemochonk_f32_to_bf16_bits).
float f32_round_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return f; // NaN
    if ((u & 0x7FFFFFFFu) == 0x7F800000u) return f; // +-Inf
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Software round-toward-zero + FTZ FP32 addition (simulates worst-case tensor-core RTZ+FTZ!).
float f32_add_rtz_ftz(float a, float b) noexcept {
    auto ftz = [](float x) noexcept -> float {
        return (std::fabs(x) < 1.17549435e-38f) ? 0.0f : x;
    };
    const double sum = static_cast<double>(ftz(a)) + static_cast<double>(ftz(b));
    if (!std::isfinite(sum)) return static_cast<float>(sum);
    float f = static_cast<float>(sum);
    if (sum > 0.0 && static_cast<double>(f) > sum) {
        f = std::nextafter(f, 0.0f);
    } else if (sum < 0.0 && static_cast<double>(f) < sum) {
        f = std::nextafter(f, 0.0f);
    }
    return ftz(f);
}

enum class AccumOrder : uint8_t {
    FwdFma   = 0,
    RevFma   = 1,
    Tree4    = 2,
    Wmma16   = 3, // 8 chained 16-term WMMA dot16 tiles (exact fp16*fp16 products, RTNE)
    RtzFtz16 = 4, // 8 chained 16-term tiles with RTZ + FTZ (worst-case tensor-core rounding!)
};

// Exact GPU simulator matching nemochonk_kernels.cu:
//   - WmmaFp16 / Bf16Fused: dsa_idx_q_prepare_wht128_kernel + dsa_idx_score_h4_d128_wmma_i4_tm_kernel
//     including optional rcp_ulp_shift on 1.0f / q_sc (models AMD v_rcp_f32 / CUDA rcp.approx.f32!)
//   - OpusK2Q12 / OpusK2Q8: opus_k2_prep_q_i4_kernel + k2_wmma_score_tile_loaded
//   - ExactF32: dsa_idx_score_d128_i4_kernel
float simulate_gpu_score_row(const float* q_raw,
                             const float* iw_scaled,
                             const uint8_t row[idx::kRowBytesI4],
                             gsk::QueryEvalFormat fmt,
                             AccumOrder order = AccumOrder::Wmma16,
                             int rcp_ulp_shift = 0) noexcept {
    float g_sc[idx::kNumGroups];
    for (int g = 0; g < idx::kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + idx::kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = idx::fp16_bits_to_f32(h_sc);
    }

    if (fmt == gsk::QueryEvalFormat::OpusK2Q12 || fmt == gsk::QueryEvalFormat::OpusK2Q8) {
        const int32_t qmax = (fmt == gsk::QueryEvalFormat::OpusK2Q12) ? 2047 : 127;
        const float inv_qmax = 1.0f / static_cast<float>(qmax);
        const float qmax_f = static_cast<float>(qmax);
        float sum = 0.0f;
        for (int h = 0; h < idx::kNumHeads; ++h) {
            const float* qh = q_raw + static_cast<size_t>(h) * idx::kHeadDim;
            float acc_h = 0.0f;
            for (int g = 0; g < idx::kNumGroups; ++g) {
                const int base = g * idx::kGroupSize;
                float amax = 0.0f;
                for (int i = 0; i < idx::kGroupSize; ++i) {
                    const float v = std::isfinite(qh[base + i]) ? qh[base + i] : 0.0f;
                    amax = std::max(amax, std::fabs(v));
                }
                const float q_sc = (amax > 0.0f) ? (amax * inv_qmax) : 0.0f;
                float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                if (rcp_ulp_shift != 0 && inv_sc > 0.0f && std::isfinite(inv_sc)) {
                    inv_sc = gsk::sid_prune_detail::step_f32_ulps(inv_sc, rcp_ulp_shift);
                }
                const float qhs = 0.5f * q_sc;
                int32_t c = 0;
                int32_t qsum = 0;
                for (int i = 0; i < idx::kGroupSize; i += 2) {
                    const uint8_t b = row[(base + i) >> 1];
                    const int32_t u0 = static_cast<int32_t>(b & 0x0Fu);
                    const int32_t u1 = static_cast<int32_t>((b >> 4) & 0x0Fu);
                    auto q1 = [&](float v) noexcept -> int32_t {
                        if (!(inv_sc > 0.0f) || !std::isfinite(v)) return 0;
                        const float r = std::nearbyint(v * inv_sc);
                        if (r >= qmax_f) return qmax;
                        if (r <= -qmax_f) return -qmax;
                        return static_cast<int32_t>(r);
                    };
                    const int32_t qi0 = q1(qh[base + i + 0]);
                    const int32_t qi1 = q1(qh[base + i + 1]);
                    c += qi0 * u0 + qi1 * u1;
                    qsum += qi0 + qi1;
                }
                const int32_t cv = 2 * c - 15 * qsum;
                const float c_scaled = static_cast<float>(cv) * qhs;
                acc_h = std::fmaf(c_scaled, g_sc[g], acc_h);
            }
            sum = std::fmaf(iw_scaled[h], (acc_h > 0.0f ? acc_h : 0.0f), sum);
        }
        return sum;
    }

    const bool is_wmma = (fmt == gsk::QueryEvalFormat::WmmaFp16 || fmt == gsk::QueryEvalFormat::Bf16Fused);
    const bool is_bf16 = (fmt == gsk::QueryEvalFormat::Bf16Fused);

    float k_eff[idx::kHeadDim];
    for (int g = 0; g < idx::kNumGroups; ++g) {
        const float sc = g_sc[g];
        const float hs = is_wmma ? idx::fp16_bits_to_f32(idx::f32_to_fp16_bits(sc * 0.5f)) : 0.0f;
        const int base = g * idx::kGroupSize;
        for (int i = 0; i < idx::kGroupSize; i += 2) {
            const uint8_t b = row[(base + i) >> 1];
            const int u0 = static_cast<int>(b & 0x0Fu);
            const int u1 = static_cast<int>((b >> 4) & 0x0Fu);
            if (is_wmma) {
                k_eff[base + i + 0] = idx::fp16_bits_to_f32(
                    idx::f32_to_fp16_bits(std::fmaf(static_cast<float>(u0 - 8), sc, hs)));
                k_eff[base + i + 1] = idx::fp16_bits_to_f32(
                    idx::f32_to_fp16_bits(std::fmaf(static_cast<float>(u1 - 8), sc, hs)));
            } else {
                k_eff[base + i + 0] = (static_cast<float>(u0) - 7.5f) * sc;
                k_eff[base + i + 1] = (static_cast<float>(u1) - 7.5f) * sc;
            }
        }
    }

    float dots[idx::kNumHeads]{};
    float w_eff[idx::kNumHeads]{};
    for (int h = 0; h < idx::kNumHeads; ++h) {
        const float* qh = q_raw + static_cast<size_t>(h) * idx::kHeadDim;
        float q_eff[idx::kHeadDim];
        if (is_wmma) {
            float am = 0.0f;
            for (int d = 0; d < idx::kHeadDim; ++d) am = std::max(am, std::fabs(qh[d]));
            const bool scaled = am > 1e-6f;
            const float q_sc = scaled ? (am * (1.0f / 16.0f)) : 1.0f;
            float inv_q = 1.0f / q_sc;
            if (scaled && rcp_ulp_shift != 0) {
                inv_q = gsk::sid_prune_detail::step_f32_ulps(inv_q, rcp_ulp_shift);
            }
            w_eff[h] = iw_scaled[h] * q_sc;
            for (int d = 0; d < idx::kHeadDim; ++d) {
                q_eff[d] = idx::fp16_bits_to_f32(idx::f32_to_fp16_bits(qh[d] * inv_q));
            }
        } else {
            w_eff[h] = iw_scaled[h];
            for (int d = 0; d < idx::kHeadDim; ++d) q_eff[d] = qh[d];
        }

        float acc = 0.0f;
        if (order == AccumOrder::FwdFma) {
            for (int d = 0; d < idx::kHeadDim; ++d) acc = std::fmaf(q_eff[d], k_eff[d], acc);
        } else if (order == AccumOrder::RevFma) {
            for (int d = idx::kHeadDim - 1; d >= 0; --d) acc = std::fmaf(q_eff[d], k_eff[d], acc);
        } else if (order == AccumOrder::Tree4) {
            float p[32];
            for (int lane = 0; lane < 32; ++lane) {
                const int d0 = lane * 4;
                p[lane] = std::fmaf(q_eff[d0], k_eff[d0],
                          std::fmaf(q_eff[d0 + 1], k_eff[d0 + 1],
                          std::fmaf(q_eff[d0 + 2], k_eff[d0 + 2],
                                    q_eff[d0 + 3] * k_eff[d0 + 3])));
            }
            for (int stride = 16; stride > 0; stride >>= 1) {
                for (int i = 0; i < stride; ++i) p[i] += p[i + stride];
            }
            acc = p[0];
        } else if (order == AccumOrder::Wmma16) {
            // 8 chained 16-term WMMA dot16 tiles (RDNA3 v_wmma_f32_16x16x16_f16).
            for (int ks = 0; ks < 8; ++ks) {
                const int off = ks * 16;
                float t[16];
                for (int i = 0; i < 16; ++i) t[i] = q_eff[off + i] * k_eff[off + i];
                for (int s = 8; s > 0; s >>= 1) {
                    for (int i = 0; i < s; ++i) t[i] += t[i + s];
                }
                acc += t[0];
            }
        } else {
            // Worst-case RTZ + FTZ across 8 chained 16-term tiles.
            for (int ks = 0; ks < 8; ++ks) {
                const int off = ks * 16;
                for (int i = 0; i < 16; ++i) {
                    const float prod = q_eff[off + i] * k_eff[off + i];
                    acc = f32_add_rtz_ftz(acc, prod);
                }
            }
        }
        dots[h] = acc;
    }

    // Exact GPU epilogue order (nemochonk_kernels.cu:7986-7990):
    //   fmaf(w0, relu(a0), fmaf(w1, relu(a1), fmaf(w2, relu(a2), w3 * relu(a3))))
    const float total =
        std::fmaf(w_eff[0], (dots[0] > 0.0f ? dots[0] : 0.0f),
        std::fmaf(w_eff[1], (dots[1] > 0.0f ? dots[1] : 0.0f),
        std::fmaf(w_eff[2], (dots[2] > 0.0f ? dots[2] : 0.0f),
                  w_eff[3] * (dots[3] > 0.0f ? dots[3] : 0.0f))));
    return is_bf16 ? f32_round_bf16(total) : total;
}

void fill_unit_vec(std::mt19937_64& rng, float* dst, size_t n, float norm = 1.0f) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = nd(rng);
        sq += static_cast<double>(dst[i]) * static_cast<double>(dst[i]);
    }
    const float inv = (sq > 0.0) ? static_cast<float>(norm / std::sqrt(sq)) : 0.0f;
    for (size_t i = 0; i < n; ++i) dst[i] *= inv;
}

// ============================================================================
// 1. Exact Astra P0 Counterexample (WMMA FP16 rounding + cancellation)
// ============================================================================
void test_astra_p0_exact() {
    constexpr int32_t R = 4096;
    constexpr int32_t top_k = 2048;
    constexpr int32_t past_len = 4 * R; // Slab 0 = A (true winners!), Slabs 1..3 = B
    constexpr int32_t M = 128;
    constexpr int32_t total = past_len + M;
    const float s = std::ldexp(1.0f, -11);

    // Remaining groups 1..3 strictly zero, matching Astra P0 specification.
    float vec_a[idx::kHeadDim]{};
    float vec_b[idx::kHeadDim]{};
    for (int i = 0; i < idx::kGroupSize; ++i) {
        vec_a[i] = 0.5f * s;
        vec_b[i] = 0.5f;
    }
    vec_a[0] = 7.5f * s; vec_a[1] = 6.5f * s;
    vec_b[0] = 7.5f;     vec_b[1] = 7.5f;

    uint8_t row_a[idx::kRowBytesI4]{};
    uint8_t row_b[idx::kRowBytesI4]{};
    idx::pack_i4_row(vec_a, row_a);
    idx::pack_i4_row(vec_b, row_b);

    std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
    for (int32_t j = 0; j < total; ++j) {
        std::memcpy(keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4,
                    (j < R) ? row_a : row_b, idx::kRowBytesI4);
    }

    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim, 0.0f);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads, 0.0f);
    const float q1 = -1.0f + 7.0f / 32768.0f;
    for (int32_t m = 0; m < M; ++m) {
        float* q0 = q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim;
        q0[0] = 1.0f;
        q0[1] = q1;
        w[static_cast<size_t>(m) * idx::kNumHeads + 0] = 1.0f;
    }

    const float f32_a = simulate_gpu_score_row(q.data(), w.data(), row_a, gsk::QueryEvalFormat::ExactF32);
    const float f32_b = simulate_gpu_score_row(q.data(), w.data(), row_b, gsk::QueryEvalFormat::ExactF32);
    const float wmma_a = simulate_gpu_score_row(q.data(), w.data(), row_a, gsk::QueryEvalFormat::WmmaFp16);
    const float wmma_b = simulate_gpu_score_row(q.data(), w.data(), row_b, gsk::QueryEvalFormat::WmmaFp16);
    CHECK(f32_b > f32_a);
    CHECK(wmma_a == 0.00048828125f);
    CHECK(wmma_b == 0.0f);

    const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

    for (auto fmt : {gsk::QueryEvalFormat::WmmaFp16,
                     gsk::QueryEvalFormat::Bf16Fused,
                     gsk::QueryEvalFormat::OpusK2Q12,
                     gsk::QueryEvalFormat::OpusK2Q8}) {
        for (auto bm : {idx::BoundMode::SubsetNorm15, idx::BoundMode::PerHead}) {
            for (uint32_t seeds : {0u, 16u}) {
                gsk::GskSidPruneConfig cfg;
                cfg.slab_rows = R;
                cfg.subchunk_queries = 128;
                cfg.seed_blocks_per_query = seeds;
                cfg.bound_mode = bm;
                cfg.eval_format = fmt;
                const auto pr = gsk::select_active_slabs_0fn(
                    q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
                CHECK(pr.ok && !pr.fail_closed && pr.slab_rows == R);
                // Verify 0-FN against exact simulated GPU score for this format!
                const float sa = simulate_gpu_score_row(q.data(), w.data(), row_a, fmt);
                const float sb = simulate_gpu_score_row(q.data(), w.data(), row_b, fmt);
                if (sa >= sb) {
                    CHECK(pr.active_mask[0] == 1u);
                }
            }
        }
    }
    std::printf("[PASS] 1. Astra P0 counterexample (WmmaFp16 A=0.00048828125 kept, B=0; all formats 0-FN)\n");
}

// ============================================================================
// 2. Exact Astra P1 Counterexample (AVX seed overestimation 1.117587e-7 vs 0)
// ============================================================================
void test_astra_p1_avx_seed_overestimate() {
    constexpr int32_t R = 4096;
    constexpr int32_t top_k = 2048;
    constexpr int32_t past_len = 5 * R;
    constexpr int32_t M = 128;
    constexpr int32_t total = past_len + M;

    float q_vec[idx::kNumHeads * idx::kHeadDim]{};
    q_vec[0] = 1.0f;
    q_vec[1] = std::ldexp(1.0f, -26);
    q_vec[2] = -1.0f;
    q_vec[32] = std::ldexp(1.0f, -25);
    q_vec[33] = std::ldexp(1.0f, -25);

    float k_win[idx::kHeadDim]{};
    float k_trap[idx::kHeadDim]{};
    for (int i = 0; i < idx::kGroupSize; ++i) {
        k_win[i] = 0.5f;      k_trap[i] = 0.5f;
        k_win[32 + i] = 0.5f; k_trap[32 + i] = 0.5f;
    }
    k_win[0] = 7.5f;   k_win[1] = 7.5f;   k_win[2] = 7.5f;
    k_trap[0] = 7.5f;  k_trap[1] = 7.5f;  k_trap[2] = 7.5f;
    k_win[32] = 0.5f;  k_win[33] = 0.5f;  k_win[34] = 7.5f;
    k_trap[32] = 0.5f; k_trap[33] = -0.5f; k_trap[34] = 7.5f;

    uint8_t row_win[idx::kRowBytesI4]{};
    uint8_t row_trap[idx::kRowBytesI4]{};
    idx::pack_i4_row(k_win, row_win);
    idx::pack_i4_row(k_trap, row_trap);

    const float w_vec[idx::kNumHeads] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float sc_trap_fwd = simulate_gpu_score_row(q_vec, w_vec, row_trap, gsk::QueryEvalFormat::ExactF32, AccumOrder::FwdFma);
    const float sc_win_fwd  = simulate_gpu_score_row(q_vec, w_vec, row_win,  gsk::QueryEvalFormat::ExactF32, AccumOrder::FwdFma);
    CHECK(sc_trap_fwd == 0.0f);
    CHECK(sc_win_fwd == std::ldexp(1.0f, -25));

    // Confirm certified error crushes AVX's 7.5 * 2^-26 = 1.117587e-7 down to 0.0.
    idx::PreparedQuery pq;
    gsk::sid_prune_detail::PreparedEvalMeta meta;
    const auto spec = gsk::sid_prune_detail::make_eval_error_spec(gsk::QueryEvalFormat::ExactF32);
    gsk::sid_prune_detail::prepare_eval_query(q_vec, w_vec, spec, pq, meta);
    double max_sc[idx::kNumGroups]{};
    CHECK(gsk::sid_prune_detail::compute_block_max_group_scales(row_trap, 1, spec, max_sc));
    const double err = gsk::sid_prune_detail::compute_row_score_err_bound(pq, meta, spec, max_sc);
    CHECK(std::max(0.0, 7.5 * std::ldexp(1.0, -26) - err) == 0.0);

    std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
    for (int32_t j = 0; j < total; ++j) {
        std::memcpy(keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4,
                    (j < R) ? row_win : row_trap, idx::kRowBytesI4);
    }
    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim, 0.0f);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
        std::memcpy(q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim, q_vec, sizeof(q_vec));
        w[static_cast<size_t>(m) * idx::kNumHeads + 0] = 1.0f;
    }

    const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

    for (auto fmt : {gsk::QueryEvalFormat::ExactF32,
                     gsk::QueryEvalFormat::WmmaFp16,
                     gsk::QueryEvalFormat::Bf16Fused,
                     gsk::QueryEvalFormat::OpusK2Q12,
                     gsk::QueryEvalFormat::OpusK2Q8}) {
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = R;
        cfg.subchunk_queries = 128;
        cfg.seed_blocks_per_query = 16;
        cfg.eval_format = fmt;
        const auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
        CHECK(pr.ok && !pr.fail_closed);
        CHECK(pr.active_mask[0] == 1u);
    }
    std::printf("[PASS] 2. Astra P1 AVX seed overestimation (err=%.3e >= 1.118e-7, 2^-25 winner kept)\n", err);
}

// ============================================================================
// 3. Astra P1 Plan API Mask-Size & Granularity Mismatch Tests (4096 vs 8192)
// ============================================================================
void test_plan_api_exact_mask_size() {
    const gsk::GskGeometry geom{16ULL * gsk::kMiB, gsk::kIdxRowBytesI4, 8u};
    const auto lay4k = gsk::GskSlabLayout::make(geom, gsk::GskConfig{gsk::kSlabRowsSmall, 0u});
    const auto lay8k = gsk::GskSlabLayout::make(geom, gsk::GskConfig{gsk::kSlabRowsLarge, 0u});
    CHECK(lay4k.ok() && lay8k.ok());

    const uint32_t total = 65536u; // 16 slabs @ 4096, 8 slabs @ 8192
    CHECK(lay4k.slab_count(total) == 16u && lay8k.slab_count(total) == 8u);

    gsk::GskSlabPlanner p8k(lay8k);
    std::vector<gsk::GskOp> ops;

    // 4096-row mask (16 entries) passed to 8192-row planner (expects 8 entries) MUST fail closed!
    std::vector<uint8_t> mask_4k(16u, 0u);
    mask_4k[0] = 1u;
    mask_4k[15] = 1u; // represents [61440, 65536) in 4K, would be silently dropped if truncated to 8!
    const auto r_oversize = p8k.plan_chunk_filtered(gsk::ChunkRequest{0u, 0u, total, false, {}}, mask_4k, ops);
    CHECK(r_oversize.ok && ops.size() == 8u); // failed closed to full 8-slab sweep!
    CHECK(gsk::verify_schedule(lay8k, ops, total));
    CHECK(!gsk::verify_filtered_schedule(lay8k, ops, total, mask_4k)); // verifier rejects size mismatch!

    // Undersized mask (7 entries) fails closed.
    std::vector<uint8_t> mask_short(7u, 1u);
    const auto r_short = p8k.plan_chunk_filtered(gsk::ChunkRequest{0u, 0u, total, true, {}}, mask_short, ops);
    CHECK(r_short.ok && ops.size() == 8u && gsk::verify_schedule(lay8k, ops, total));
    CHECK(!gsk::verify_filtered_schedule(lay8k, ops, total, mask_short));

    // All-zero mask of exact size 8 fails closed to full sweep (never drops every slab for end > 0!).
    std::vector<uint8_t> mask_zero(8u, 0u);
    const auto r_zero = p8k.plan_chunk_filtered(gsk::ChunkRequest{0u, 0u, total, true, {}}, mask_zero, ops);
    CHECK(r_zero.ok && ops.size() == 8u && gsk::verify_schedule(lay8k, ops, total));

    // Exact-size valid 8192 mask succeeds and passes verify_filtered_schedule.
    std::vector<uint8_t> mask_8k(8u, 0u);
    mask_8k[1] = 1u;
    mask_8k[7] = 1u;
    const auto r_ok = p8k.plan_chunk_filtered(gsk::ChunkRequest{0u, 0u, total, true, {}}, mask_8k, ops);
    CHECK(r_ok.ok && ops.size() == 2u && gsk::verify_filtered_schedule(lay8k, ops, total, mask_8k));

    // Typed GskSidPruneResult overload catches mismatched slab_rows even when S == 1 (total = 4096)!
    gsk::GskSidPruneResult pr_4k;
    pr_4k.ok = true;
    pr_4k.fail_closed = false;
    pr_4k.slab_rows = 4096u;
    pr_4k.slabs_total = 1u;
    pr_4k.active_mask = {0u};
    const auto r_typed_bad = p8k.plan_chunk_filtered(gsk::ChunkRequest{0u, 0u, 4096u, true, {}}, pr_4k, ops);
    CHECK(r_typed_bad.ok && ops.size() == 1u && gsk::verify_schedule(lay8k, ops, 4096u));

    std::printf("[PASS] 3. Plan API exact-size slab mask & 4096/8192 granularity guard\n");
}

// ============================================================================
// 4. Wave-75 Hardening Counterexamples (v_rcp_f32 midpoint, RTZ+FTZ, Overflow)
// ============================================================================
void test_w75_hardening_counterexamples() {
    // 4a. v_rcp_f32 +-3 ULP midpoint flip on q * (1.0f / q_sc):
    // Choose q[0] = 1.0f (so am = 1.0f, q_sc = 1/16, exact inv_q = 16.0f).
    // Choose q[1] = -(16.0f - 1.0f/2048.0f) / 16.0f = -1.0f + 1.0f/32768.0f:
    //   exact q[1] * 16.0f = -15.99951171875? Wait: FP16 spacing in [8, 16) is 2^-7 = 1/128,
    //   so midpoint between -16.0 and -15.9921875 (= -16 + 1/128) is -15.99609375 = -16 + 1/256!
    //   Divide by 16 -> q[1] = -1.0f + 1.0f/4096.0f!
    //   With exact inv_q = 16.0f: x_mid = -15.99609375 -> RTNE rounds to even -16.0h!
    //   With GPU v_rcp_f32 shifted by -2 ULP: x_gpu = -15.99609375 * (1 - 2*2^-23) -> rounds to -15.9921875h!
    //   On Slab B = (7.5, 7.5, 0.5x30), exact inv_q gives score(B) = 0, while -2 ULP inv_q gives
    //   score(B) = (1/16) * (16*7.5 - 15.9921875*7.5) = 0.003662109375 > score(A)!!
    {
        constexpr int32_t R = 4096;
        constexpr int32_t top_k = 2048;
        constexpr int32_t past_len = 4 * R;
        constexpr int32_t M = 64;
        constexpr int32_t total = past_len + M;

        float vec_a[idx::kHeadDim]{};
        float vec_b[idx::kHeadDim]{};
        const float s = std::ldexp(1.0f, -11);
        for (int i = 0; i < idx::kGroupSize; ++i) {
            vec_a[i] = 0.5f * s;
            vec_b[i] = 0.5f;
        }
        vec_a[0] = 7.5f * s; vec_a[1] = 6.5f * s;
        vec_b[0] = 7.5f;     vec_b[1] = 7.5f;

        uint8_t row_a[idx::kRowBytesI4]{};
        uint8_t row_b[idx::kRowBytesI4]{};
        idx::pack_i4_row(vec_a, row_a);
        idx::pack_i4_row(vec_b, row_b);

        float q_one[idx::kNumHeads * idx::kHeadDim]{};
        float w_one[idx::kNumHeads] = {1.0f, 0.0f, 0.0f, 0.0f};
        // am = 1.0f -> q_sc = 1/16, inv_q = 16.0f. Midpoint between -16.0 and -15.9921875 is -15.99609375.
        q_one[0] = 1.0f;
        q_one[1] = -15.99609375f / 16.0f;

        const float b_exact = simulate_gpu_score_row(q_one, w_one, row_b, gsk::QueryEvalFormat::WmmaFp16, AccumOrder::Wmma16, 0);
        const float b_rcp   = simulate_gpu_score_row(q_one, w_one, row_b, gsk::QueryEvalFormat::WmmaFp16, AccumOrder::Wmma16, -2);
        const float a_rcp   = simulate_gpu_score_row(q_one, w_one, row_a, gsk::QueryEvalFormat::WmmaFp16, AccumOrder::Wmma16, -2);
        CHECK(b_exact == 0.0f);
        CHECK(b_rcp > a_rcp && b_rcp > 0.003f); // v_rcp_f32 flipped B from 0 to WINNER!

        // Check bounds on B directly.
        idx::Avx512BlockSummary blk_b{};
        std::vector<uint8_t> blk_rows(static_cast<size_t>(idx::kBlockSize) * idx::kRowBytesI4);
        for (int i = 0; i < idx::kBlockSize; ++i) {
            std::memcpy(blk_rows.data() + static_cast<size_t>(i) * idx::kRowBytesI4, row_b, idx::kRowBytesI4);
        }
        idx::build_block_summary_i4(blk_rows.data(), idx::kBlockSize, 0, idx::kBlockSize, blk_b);

        idx::PreparedQuery pq;
        gsk::sid_prune_detail::PreparedEvalMeta meta;
        const auto spec = gsk::sid_prune_detail::make_eval_error_spec(gsk::QueryEvalFormat::WmmaFp16);
        gsk::sid_prune_detail::prepare_eval_query(q_one, w_one, spec, pq, meta);
        CHECK(meta.q_uncert_l2[0] > 0.0); // midpoint detected!
        double lb_b = 0.0, ub_b = 0.0;
        gsk::sid_prune_detail::compute_eval_bounds_0fn(pq, meta, spec, blk_b, false, idx::BoundMode::SubsetNorm15, lb_b, ub_b);
        CHECK(lb_b <= static_cast<double>(b_rcp) && static_cast<double>(b_rcp) <= ub_b);

        // Full pruner: Slabs 0..2 = A, Slab 3 = B (rcp winner!) -> Slab 3 MUST NOT be pruned!
        std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
        for (int32_t j = 0; j < total; ++j) {
            std::memcpy(keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4,
                        (j >= 3 * R && j < 4 * R) ? row_b : row_a, idx::kRowBytesI4);
        }
        std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim, 0.0f);
        std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads, 0.0f);
        for (int32_t m = 0; m < M; ++m) {
            std::memcpy(q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim, q_one, sizeof(q_one));
            w[static_cast<size_t>(m) * idx::kNumHeads + 0] = 1.0f;
        }
        const int32_t nb = (total + idx::kBlockSize - 1) / idx::kBlockSize;
        std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(nb));
        idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = R;
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 16;
        cfg.eval_format = gsk::QueryEvalFormat::WmmaFp16;
        const auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), nb, keys.data(), cfg);
        CHECK(pr.ok && !pr.fail_closed && pr.active_mask[3] == 1u);
    }

    // 4b. Huge weight * subnormal FTZ & FP32 overflow fail-closed in PerHead & SubsetNorm15.
    {
        float k_tiny[idx::kHeadDim]{};
        k_tiny[0] = std::ldexp(1.0f, -24); // FP16 min subnormal
        uint8_t row_tiny[idx::kRowBytesI4]{};
        idx::pack_i4_row(k_tiny, row_tiny);
        std::vector<uint8_t> blk_rows(static_cast<size_t>(idx::kBlockSize) * idx::kRowBytesI4);
        for (int i = 0; i < idx::kBlockSize; ++i) {
            std::memcpy(blk_rows.data() + static_cast<size_t>(i) * idx::kRowBytesI4, row_tiny, idx::kRowBytesI4);
        }
        idx::Avx512BlockSummary blk{};
        idx::build_block_summary_i4(blk_rows.data(), idx::kBlockSize, 0, idx::kBlockSize, blk);

        // Subnormal dot * huge weight (1e25): FTZ inside dot can change score by 1e25 * 2^-126 ~ 1.18e-13!
        float q_sub[idx::kNumHeads * idx::kHeadDim]{};
        q_sub[0] = std::ldexp(1.0f, -104); // q * k = 2^-128 (subnormal, flushed to 0 by FTZ!)
        float w_big[idx::kNumHeads] = {1.0e25f, 0.0f, 0.0f, 0.0f};
        for (auto fmt : {gsk::QueryEvalFormat::ExactF32, gsk::QueryEvalFormat::WmmaFp16, gsk::QueryEvalFormat::Bf16Fused}) {
            idx::PreparedQuery pq;
            gsk::sid_prune_detail::PreparedEvalMeta meta;
            const auto spec = gsk::sid_prune_detail::make_eval_error_spec(fmt);
            gsk::sid_prune_detail::prepare_eval_query(q_sub, w_big, spec, pq, meta);
            double lb = 0.0, ub = 0.0;
            gsk::sid_prune_detail::compute_eval_bounds_0fn(pq, meta, spec, blk, false, idx::BoundMode::SubsetNorm15, lb, ub);
            const float sc_ftz = simulate_gpu_score_row(q_sub, w_big, row_tiny, fmt, AccumOrder::RtzFtz16);
            const float sc_rtne = simulate_gpu_score_row(q_sub, w_big, row_tiny, fmt, AccumOrder::Wmma16);
            CHECK(lb <= static_cast<double>(sc_ftz) && static_cast<double>(sc_ftz) <= ub);
            CHECK(lb <= static_cast<double>(sc_rtne) && static_cast<double>(sc_rtne) <= ub);
            double max_sc[idx::kNumGroups]{};
            if (gsk::sid_prune_detail::compute_block_max_group_scales(blk_rows.data(), idx::kBlockSize, spec, max_sc)) {
                const double rerr = gsk::sid_prune_detail::compute_row_score_err_bound(pq, meta, spec, max_sc);
                float cpu_sc = 0.0f;
                idx::score_block_exact_avx512(pq, row_tiny, 1, &cpu_sc);
                double sc_lb = static_cast<double>(cpu_sc) - rerr;
                if (!pq.has_neg_weight && sc_lb < 0.0) sc_lb = 0.0;
                if (spec.out_rel_err > 0.0 || spec.out_abs_err > 0.0) {
                    sc_lb -= std::fabs(sc_lb) * spec.out_rel_err + spec.out_abs_err;
                    if (!pq.has_neg_weight && sc_lb < 0.0) sc_lb = 0.0;
                }
                CHECK(sc_lb <= static_cast<double>(sc_ftz) && sc_lb <= static_cast<double>(sc_rtne));
            }
        }

        // FP32 overflow guard in PerHead mode (w = 1e35, k = 1000): MUST fail closed to [-inf, +inf].
        float k_huge[idx::kHeadDim]{};
        for (int d = 0; d < idx::kHeadDim; ++d) k_huge[d] = 1000.0f;
        uint8_t row_huge[idx::kRowBytesI4]{};
        idx::pack_i4_row(k_huge, row_huge);
        for (int i = 0; i < idx::kBlockSize; ++i) {
            std::memcpy(blk_rows.data() + static_cast<size_t>(i) * idx::kRowBytesI4, row_huge, idx::kRowBytesI4);
        }
        idx::build_block_summary_i4(blk_rows.data(), idx::kBlockSize, 0, idx::kBlockSize, blk);
        float q_one[idx::kNumHeads * idx::kHeadDim]{};
        q_one[0] = 1.0f;
        float w_ovf[idx::kNumHeads] = {1.0e35f, -1.0e35f, 0.0f, 0.0f};
        for (auto bm : {idx::BoundMode::SubsetNorm15, idx::BoundMode::PerHead}) {
            idx::PreparedQuery pq;
            gsk::sid_prune_detail::PreparedEvalMeta meta;
            const auto spec = gsk::sid_prune_detail::make_eval_error_spec(gsk::QueryEvalFormat::WmmaFp16);
            gsk::sid_prune_detail::prepare_eval_query(q_one, w_ovf, spec, pq, meta);
            double lb = 0.0, ub = 0.0;
            gsk::sid_prune_detail::compute_eval_bounds_0fn(pq, meta, spec, blk, false, bm, lb, ub);
            CHECK(std::isinf(lb) && lb < 0.0 && std::isinf(ub) && ub > 0.0);
        }
    }

    std::printf("[PASS] 4. Wave-75 hardening (v_rcp_f32 midpoint flip, RTZ+FTZ subnormal*1e25, PerHead overflow)\n");
}

// ============================================================================
// 5. 120,000+ Randomized Adversarial Near-Cancellation & Extreme-Scale Fuzzing
// ============================================================================
void test_randomized_adversarial_fuzz_120k() {
    std::mt19937_64 rng(0x75F022120000ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> id_mode(0, 5);
    std::uniform_int_distribution<int> id_rcp(-4, 4);

    // Prebuild a diverse pool of 64 adversarial 256-token blocks (4 slabs of 4096 rows):
    //   - extreme scales from 2^-24 subnormals to 4000.0
    //   - near-cancellation paired keys
    //   - sparse 1-group / 4-group keys
    //   - sharp outliers mixed with tiny keys
    constexpr int32_t kNumBlocks = 64;
    constexpr int32_t kTotalKeys = kNumBlocks * idx::kBlockSize;
    std::vector<uint8_t> keys(static_cast<size_t>(kTotalKeys) * idx::kRowBytesI4, 0u);

    const float scale_pool[] = {
        std::ldexp(1.0f, -24), std::ldexp(1.0f, -20), std::ldexp(1.0f, -14),
        std::ldexp(1.0f, -11), std::ldexp(1.0f, -5),  1.0f,
        16.0f, 256.0f, 2048.0f, 4096.0f
    };

    for (int32_t b = 0; b < kNumBlocks; ++b) {
        const float base_sc = scale_pool[b % (sizeof(scale_pool) / sizeof(scale_pool[0]))];
        float ctr[idx::kHeadDim]{};
        fill_unit_vec(rng, ctr, idx::kHeadDim, base_sc * 4.0f);
        for (int32_t t = 0; t < idx::kBlockSize; ++t) {
            float kv[idx::kHeadDim]{};
            const int kind = b % 4;
            if (kind == 0) {
                // Cancellation pairs across dimensions (7.5, -7.5, 7.5, -7.5, ...)
                for (int d = 0; d < idx::kHeadDim; ++d) {
                    kv[d] = ((d & 1) ? -1.0f : 1.0f) * base_sc * (d < 4 ? 7.5f : 0.5f) + nd(rng) * base_sc * 0.05f;
                }
            } else if (kind == 1) {
                // Clustered Gaussian around ctr with wide group-scale disparity
                for (int g = 0; g < idx::kNumGroups; ++g) {
                    const float gmul = (g == (t & 3)) ? 1.0f : ((g & 1) ? 0.0f : std::ldexp(1.0f, -8));
                    for (int i = 0; i < idx::kGroupSize; ++i) {
                        kv[g * 32 + i] = (ctr[g * 32 + i] + nd(rng) * base_sc * 0.3f) * gmul;
                    }
                }
            } else if (kind == 2) {
                // Identical cancellation trap + tiny perturbation
                for (int i = 0; i < idx::kGroupSize; ++i) kv[i] = 0.5f * base_sc;
                kv[0] = 7.5f * base_sc;
                kv[1] = (t == 13 ? 6.5f : 7.5f) * base_sc;
                kv[2] = 7.5f * base_sc;
            } else {
                // Heavy-tailed outlier dims
                for (int d = 0; d < idx::kHeadDim; ++d) kv[d] = nd(rng) * base_sc * 0.1f;
                kv[(t * 7) & 127] = ((t & 1) ? 7.5f : -7.5f) * base_sc;
            }
            idx::pack_i4_row(kv, keys.data() + static_cast<size_t>(b * idx::kBlockSize + t) * idx::kRowBytesI4);
        }
    }

    std::vector<idx::Avx512BlockSummary> sums(kNumBlocks);
    idx::build_all_block_summaries_i4(keys.data(), kTotalKeys, idx::kBlockSize, sums.data());

    // Build 4 slab summaries (4096 rows each) + 2 slab summaries (8192 rows each)
    std::vector<idx::Avx512BlockSummary> slab4k(4), slab8k(2);
    for (int s = 0; s < 4; ++s) {
        CHECK(gsk::sid_prune_detail::build_slab_summary(sums.data(), s * 16, (s + 1) * 16, kNumBlocks, 4096, slab4k[s]));
    }
    for (int s = 0; s < 2; ++s) {
        CHECK(gsk::sid_prune_detail::build_slab_summary(sums.data(), s * 32, (s + 1) * 32, kNumBlocks, 8192, slab8k[s]));
    }

    // Precompute max group scales per block per format.
    const gsk::QueryEvalFormat formats[] = {
        gsk::QueryEvalFormat::ExactF32,
        gsk::QueryEvalFormat::WmmaFp16,
        gsk::QueryEvalFormat::Bf16Fused,
        gsk::QueryEvalFormat::OpusK2Q12,
        gsk::QueryEvalFormat::OpusK2Q8
    };
    const AccumOrder orders[] = {
        AccumOrder::Wmma16, AccumOrder::FwdFma, AccumOrder::RevFma, AccumOrder::Tree4, AccumOrder::RtzFtz16
    };

    // 125,000 adversarial (query, block, row, format, order, rcp_shift) trials!
    constexpr int kNumQueries = 2500;
    constexpr int kChecksPerQuery = 50; // 2500 * 50 = 125,000 exact bound + seed checks!
    uint64_t total_trials = 0;
    uint64_t seed_trials = 0;
    uint64_t violations = 0;

    for (int qi = 0; qi < kNumQueries; ++qi) {
        const gsk::QueryEvalFormat fmt = formats[qi % 5];
        const auto spec = gsk::sid_prune_detail::make_eval_error_spec(fmt);
        const auto bm = (qi % 3 == 0) ? idx::BoundMode::PerHead : idx::BoundMode::SubsetNorm15;

        float q_vec[idx::kNumHeads * idx::kHeadDim]{};
        float w_vec[idx::kNumHeads]{};
        const int qkind = id_mode(rng);

        for (int h = 0; h < idx::kNumHeads; ++h) {
            float* qh = q_vec + static_cast<size_t>(h) * idx::kHeadDim;
            if (qkind == 0) {
                // Near-cancellation query (1, -1 + eps, ...)
                qh[0] = 1.0f;
                qh[1] = -1.0f + std::ldexp(ud(rng), -10 - (qi % 16));
                qh[2] = std::ldexp(ud(rng), -20 - (qi % 10));
            } else if (qkind == 1) {
                // Exact FP16 rounding midpoint on dim 1 to stress v_rcp_f32!
                qh[0] = 1.0f;
                const int k_mid = 1 + (qi % 120);
                qh[1] = -((16.0f - (static_cast<float>(k_mid) - 0.5f) / 128.0f) / 16.0f);
                qh[2] = (16.0f - (static_cast<float>(k_mid) - 0.5f) / 128.0f) / 16.0f;
            } else if (qkind == 2) {
                // Subnormal / tiny query (<= 1e-6f so q_sc == 1.0f)
                const float sc = std::ldexp(1.0f, -20 - (qi % 25));
                for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = nd(rng) * sc;
            } else if (qkind == 3) {
                // Huge query scale (tests q_sc rescaling + w_eval = w * q_sc)
                const float sc = std::ldexp(1.0f, 10 + (qi % 18));
                for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = nd(rng) * sc;
            } else if (qkind == 4) {
                // Dense Gaussian cancelling across heads (q_h1 ≈ -q_h0)
                if (h == 0) {
                    fill_unit_vec(rng, qh, idx::kHeadDim, 2.0f);
                } else {
                    for (int d = 0; d < idx::kHeadDim; ++d) {
                        qh[d] = ((h & 1) ? -1.0f : 1.0f) * q_vec[d] + nd(rng) * 0.02f;
                    }
                }
            } else {
                // General random Gaussian
                for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = nd(rng);
            }

            // Diverse weight patterns: positive, negative, all-negative, zero, extreme.
            const int wk = (qi + h) % 6;
            if (wk == 0)      w_vec[h] = std::fabs(ud(rng)) + 0.05f;
            else if (wk == 1) w_vec[h] = -(std::fabs(ud(rng)) + 0.05f);
            else if (wk == 2) w_vec[h] = 0.0f;
            else if (wk == 3) w_vec[h] = ud(rng) * 100.0f;
            else if (wk == 4) w_vec[h] = ud(rng) * 1e-6f;
            else              w_vec[h] = (h == 0) ? 1.0f : 0.0f;
        }

        idx::PreparedQuery pq;
        gsk::sid_prune_detail::PreparedEvalMeta meta;
        gsk::sid_prune_detail::prepare_eval_query(q_vec, w_vec, spec, pq, meta);

        for (int c = 0; c < kChecksPerQuery; ++c) {
            const int32_t b = (qi * 17 + c * 13) % kNumBlocks;
            const int32_t t = (qi * 31 + c * 29) % idx::kBlockSize;
            const uint8_t* blk_rows = keys.data() + static_cast<size_t>(b * idx::kBlockSize) * idx::kRowBytesI4;
            const uint8_t* row = blk_rows + static_cast<size_t>(t) * idx::kRowBytesI4;

            const AccumOrder ord = orders[(qi + c) % 5];
            const int rcp_shift = (fmt == gsk::QueryEvalFormat::ExactF32) ? 0 : id_rcp(rng);
            const float gpu_sc = simulate_gpu_score_row(q_vec, w_vec, row, fmt, ord, rcp_shift);
            if (!std::isfinite(gpu_sc)) continue;

            // 1. Block bound check
            double lb_b = 0.0, ub_b = 0.0;
            gsk::sid_prune_detail::compute_eval_bounds_0fn(pq, meta, spec, sums[static_cast<size_t>(b)], false, bm, lb_b, ub_b);
            if (!(lb_b <= static_cast<double>(gpu_sc) && static_cast<double>(gpu_sc) <= ub_b)) {
                std::fprintf(stderr,
                    "VIOLATION(block) qi=%d fmt=%u ord=%u rcp=%d b=%d t=%d: gpu=%.10g not in [%.10g, %.10g]\n",
                    qi, static_cast<unsigned>(fmt), static_cast<unsigned>(ord), rcp_shift, b, t,
                    gpu_sc, lb_b, ub_b);
                ++violations;
            }

            // 2. Slab-4096 and Slab-8192 enclosing bound check
            double lb_s4 = 0.0, ub_s4 = 0.0;
            gsk::sid_prune_detail::compute_eval_bounds_0fn(pq, meta, spec, slab4k[static_cast<size_t>(b / 16)], false, bm, lb_s4, ub_s4);
            if (!(lb_s4 <= static_cast<double>(gpu_sc) && static_cast<double>(gpu_sc) <= ub_s4)) {
                std::fprintf(stderr, "VIOLATION(slab4k) qi=%d fmt=%u b=%d t=%d: gpu=%.10g not in [%.10g, %.10g]\n",
                             qi, static_cast<unsigned>(fmt), b, t, gpu_sc, lb_s4, ub_s4);
                ++violations;
            }
            double lb_s8 = 0.0, ub_s8 = 0.0;
            gsk::sid_prune_detail::compute_eval_bounds_0fn(pq, meta, spec, slab8k[static_cast<size_t>(b / 32)], false, bm, lb_s8, ub_s8);
            if (!(lb_s8 <= static_cast<double>(gpu_sc) && static_cast<double>(gpu_sc) <= ub_s8)) {
                std::fprintf(stderr, "VIOLATION(slab8k) qi=%d fmt=%u b=%d t=%d: gpu=%.10g not in [%.10g, %.10g]\n",
                             qi, static_cast<unsigned>(fmt), b, t, gpu_sc, lb_s8, ub_s8);
                ++violations;
            }

            // 3. Certified seed lower-endpoint check (sc_lb <= gpu_sc)
            double max_sc[idx::kNumGroups]{};
            if (pq.all_finite && gsk::sid_prune_detail::compute_block_max_group_scales(blk_rows, idx::kBlockSize, spec, max_sc)) {
                const double rerr = gsk::sid_prune_detail::compute_row_score_err_bound(pq, meta, spec, max_sc);
                if (std::isfinite(rerr)) {
                    float cpu_sc = 0.0f;
                    idx::score_block_exact_avx512(pq, row, 1, &cpu_sc);
                    if (std::isfinite(cpu_sc) && std::fabs(static_cast<double>(cpu_sc)) <= gsk::sid_prune_detail::kMaxSafeF32Score) {
                        double sc_lb = static_cast<double>(cpu_sc) - rerr;
                        if (!pq.has_neg_weight && sc_lb < 0.0) sc_lb = 0.0;
                        if (spec.out_rel_err > 0.0 || spec.out_abs_err > 0.0) {
                            sc_lb -= std::fabs(sc_lb) * spec.out_rel_err + spec.out_abs_err;
                            if (!pq.has_neg_weight && sc_lb < 0.0) sc_lb = 0.0;
                        }
                        sc_lb = std::nextafter(sc_lb, -std::numeric_limits<double>::infinity());
                        if (std::isfinite(sc_lb)) {
                            ++seed_trials;
                            if (sc_lb > static_cast<double>(gpu_sc)) {
                                std::fprintf(stderr,
                                    "VIOLATION(seed) qi=%d fmt=%u ord=%u rcp=%d b=%d t=%d: sc_lb=%.10g > gpu=%.10g (cpu=%.10g rerr=%.3e)\n",
                                    qi, static_cast<unsigned>(fmt), static_cast<unsigned>(ord), rcp_shift, b, t,
                                    sc_lb, gpu_sc, cpu_sc, rerr);
                                ++violations;
                            }
                        }
                    }
                }
            }
            ++total_trials;
        }
    }

    CHECK(total_trials == 125000ULL);
    CHECK(violations == 0ULL);
    std::printf("[PASS] 5. Adversarial fuzzing: %llu bound trials + %llu seed trials -> 0 violations (0-FN)\n",
                static_cast<unsigned long long>(total_trials),
                static_cast<unsigned long long>(seed_trials));
}

// ============================================================================
// 6. End-to-End Multi-Slab Near-Tied Top-K Fuzzing (ExactF32/WmmaFp16/Bf16Fused/OpusK2Q12)
// ============================================================================
void test_end_to_end_slab_pruner_0fn_fuzz() {
    std::mt19937_64 rng(0x75E2E0F0ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    constexpr int32_t R = 4096;
    constexpr int32_t past_len = 6 * R; // 24,576
    constexpr int32_t M = 64;
    constexpr int32_t total = past_len + M;
    constexpr int32_t top_k = 512;

    uint64_t total_fn = 0;
    uint64_t total_queries_checked = 0;
    uint64_t total_slabs_pruned = 0;

    for (int trial = 0; trial < 24; ++trial) {
        const gsk::QueryEvalFormat fmt = (trial % 4 == 0) ? gsk::QueryEvalFormat::WmmaFp16
                                       : (trial % 4 == 1) ? gsk::QueryEvalFormat::Bf16Fused
                                       : (trial % 4 == 2) ? gsk::QueryEvalFormat::OpusK2Q12
                                                          : gsk::QueryEvalFormat::ExactF32;
        const uint32_t slab_r = (trial % 3 == 0) ? 8192u : 4096u;

        // Clustered + near-tied + sharp-needle synthetic keys
        std::vector<float> centers(12 * idx::kHeadDim);
        for (int c = 0; c < 12; ++c) fill_unit_vec(rng, centers.data() + c * idx::kHeadDim, idx::kHeadDim, 6.0f);
        std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
        float kv[idx::kHeadDim];
        for (int32_t j = 0; j < total; ++j) {
            const int c = (j / 2048) % 12;
            const float* ctr = centers.data() + c * idx::kHeadDim;
            const float noise = (trial % 2 == 0) ? 0.08f : 0.25f;
            for (int d = 0; d < idx::kHeadDim; ++d) kv[d] = ctr[d] + nd(rng) * noise;
            // Inject near-tied copies at slab boundaries
            if (j >= 4096 && j < 4160 && (trial % 5 == 0)) {
                for (int d = 0; d < idx::kHeadDim; ++d) kv[d] = centers[1 * idx::kHeadDim + d];
            }
            idx::pack_i4_row(kv, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4);
        }

        const int32_t nb = (total + idx::kBlockSize - 1) / idx::kBlockSize;
        std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(nb));
        idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

        std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
        std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
        const int target_c = (trial * 5 + 1) % 12;
        for (int32_t m = 0; m < M; ++m) {
            const float* ctr = centers.data() + target_c * idx::kHeadDim;
            for (int h = 0; h < idx::kNumHeads; ++h) {
                float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim;
                for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = ctr[d] * 0.15f + nd(rng) * 0.02f;
                w[static_cast<size_t>(m) * 4 + h] =
                    (trial % 6 == 5) ? -(std::fabs(ud(rng)) + 0.2f)
                                     : ((h == 3) ? -0.3f : (0.5f + 0.2f * h));
            }
        }

        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = slab_r;
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 12;
        cfg.eval_format = fmt;
        const auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), nb, keys.data(), cfg);
        CHECK(pr.ok && !pr.fail_closed && pr.slab_rows == slab_r);
        total_slabs_pruned += pr.slabs_skipped;

        // Verify exact 0-FN against BOTH Wmma16 and RtzFtz16 (+ rcp shift +-2) GPU simulation!
        for (int32_t m = 0; m < M; m += 4) {
            const int32_t rp = past_len + m + 1;
            const float* qm = q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim;
            const float* wm = w.data() + static_cast<size_t>(m) * idx::kNumHeads;
            for (auto ord : {AccumOrder::Wmma16, AccumOrder::RtzFtz16}) {
                const int rcp = (fmt == gsk::QueryEvalFormat::ExactF32) ? 0 : ((ord == AccumOrder::RtzFtz16) ? -2 : 2);
                std::vector<idx::ScoredToken> full, kept;
                full.reserve(static_cast<size_t>(rp));
                kept.reserve(static_cast<size_t>(rp));
                for (uint32_t s = 0; s < pr.slabs_total; ++s) {
                    const int32_t r0 = static_cast<int32_t>(s * slab_r);
                    if (r0 >= rp) break;
                    const int32_t r1 = std::min<int32_t>(rp, r0 + static_cast<int32_t>(slab_r));
                    const bool act = (pr.active_mask[s] != 0u);
                    for (int32_t j = r0; j < r1; ++j) {
                        const float sc = simulate_gpu_score_row(
                            qm, wm, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4, fmt, ord, rcp);
                        full.push_back(idx::ScoredToken{sc, j});
                        if (act) kept.push_back(idx::ScoredToken{sc, j});
                    }
                }
                std::partial_sort(full.begin(), full.begin() + top_k, full.end(), idx::is_better_token);
                CHECK(kept.size() >= static_cast<size_t>(top_k));
                std::partial_sort(kept.begin(), kept.begin() + top_k, kept.end(), idx::is_better_token);
                for (int32_t i = 0; i < top_k; ++i) {
                    if (kept[static_cast<size_t>(i)].idx != full[static_cast<size_t>(i)].idx ||
                        kept[static_cast<size_t>(i)].score != full[static_cast<size_t>(i)].score) {
                        ++total_fn;
                    }
                }
                ++total_queries_checked;
            }
        }
    }

    CHECK(total_fn == 0ULL);
    CHECK(total_slabs_pruned > 0ULL);
    std::printf("[PASS] 6. End-to-end multi-slab fuzzing: %llu query-order checks, %llu slabs pruned, 0 FNs\n",
                static_cast<unsigned long long>(total_queries_checked),
                static_cast<unsigned long long>(total_slabs_pruned));
}

// ============================================================================
// 7. Realistic 512K & 1M Long-Context Pruning Fraction & Latency Benchmark
// ============================================================================
// Models realistic long-context DSA key structure:
//   - Initial sink tokens (first 512 tokens)
//   - Multi-topic document segments (1 topic per 4K tokens) with heavy-tailed
//     query-topic affinity + realistic intra-block L2 dispersion + mixed-sign 4-head weights.
// Note: in D=128, isotropic noise with relative L2 radius `rel_disp` has per-coord
// std = (rel_disp * ||center||_2) / sqrt(128), so E[||noise||_2] = rel_disp * ||center||_2.
// Sweeps three dispersion regimes:
//   - rel_disp=0.15: tight semantic/code clusters
//   - rel_disp=0.35: moderate real-LLM intra-block dispersion
//   - rel_disp=0.65: heavy diffuse dispersion (honest stress lower bound)
void bench_realistic_longctx(int32_t past_len, int32_t M, const char* label, float rel_disp) {
    std::mt19937_64 rng(0x75BE4C00ULL ^ static_cast<uint64_t>(past_len) ^ static_cast<uint64_t>(rel_disp * 1000.0f));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int32_t total = past_len + M;
    const int32_t top_k = 2048;
    const int32_t n_topics = std::max(32, past_len / 8192); // ~64 topics @ 512K, ~128 topics @ 1M
    const float center_norm = 8.0f;
    const float coord_std = (rel_disp * center_norm) / std::sqrt(static_cast<float>(idx::kHeadDim));
    std::vector<float> centers(static_cast<size_t>(n_topics) * idx::kHeadDim);
    for (int32_t c = 0; c < n_topics; ++c) {
        fill_unit_vec(rng, centers.data() + static_cast<size_t>(c) * idx::kHeadDim, idx::kHeadDim, center_norm);
    }

    std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
    float kv[idx::kHeadDim];
    for (int32_t j = 0; j < total; ++j) {
        // Sink tokens (0..511) use topic 0 with higher norm; body segments shift topic every 4096 tokens
        const int32_t c = (j < 512) ? 0 : ((j / 4096) % n_topics);
        const float* ctr = centers.data() + static_cast<size_t>(c) * idx::kHeadDim;
        const float scale_j = (j < 512) ? 1.35f : 1.0f;
        for (int d = 0; d < idx::kHeadDim; ++d) {
            kv[d] = ctr[d] * scale_j + nd(rng) * coord_std;
        }
        idx::pack_i4_row(kv, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4);
    }

    const int32_t nb = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(nb));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());
    int32_t n_super = 0;
    const idx::Avx512BlockSummary* supers = idx::superblock_view(sums.data(), nb, n_super);

    // Adjacent 64-query prefill blocks attend primarily to their local topic + sink topic 0.
    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
    const float q_coord_std = (0.15f * 0.14f * center_norm) / std::sqrt(static_cast<float>(idx::kHeadDim));
    for (int32_t m = 0; m < M; ++m) {
        const int32_t primary = 1 + (((m / 64) * 5 + 3) % (n_topics - 1));
        const float* c_pri = centers.data() + static_cast<size_t>(primary) * idx::kHeadDim;
        const float* c_snk = centers.data();
        for (int h = 0; h < idx::kNumHeads; ++h) {
            float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim;
            const float* ref = (h == 0) ? c_snk : c_pri;
            for (int d = 0; d < idx::kHeadDim; ++d) {
                qh[d] = ref[d] * 0.14f + nd(rng) * q_coord_std;
            }
            w[static_cast<size_t>(m) * 4 + h] = (h == 3) ? -0.25f : (0.6f + 0.2f * h);
        }
    }

    gsk::GskSidSlabPruner pruner;
    for (auto fmt : {gsk::QueryEvalFormat::WmmaFp16,
                     gsk::QueryEvalFormat::Bf16Fused,
                     gsk::QueryEvalFormat::OpusK2Q12}) {
        const char* fn = (fmt == gsk::QueryEvalFormat::WmmaFp16) ? "WmmaFp16 "
                       : (fmt == gsk::QueryEvalFormat::Bf16Fused) ? "Bf16Fused"
                                                                  : "OpusK2Q12";
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall; // 4096
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 16;
        cfg.eval_format = fmt;

        const auto t0 = std::chrono::steady_clock::now();
        const auto pr = pruner.select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), nb, keys.data(), cfg, supers, n_super);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CHECK(pr.ok && !pr.fail_closed);

        // Spot-check exact 0-FN against full GPU simulation across the entire 512K/1M prefix!
        const int32_t m_chk = (fmt == gsk::QueryEvalFormat::OpusK2Q12) ? (M - 1) : 0;
        {
            const int32_t rp = past_len + m_chk + 1;
            const float* qm = q.data() + static_cast<size_t>(m_chk) * idx::kNumHeads * idx::kHeadDim;
            const float* wm = w.data() + static_cast<size_t>(m_chk) * idx::kNumHeads;
            const auto& sp = pr.subchunks[static_cast<size_t>(m_chk / 64)];
            std::vector<idx::ScoredToken> full, kept;
            full.reserve(static_cast<size_t>(rp));
            kept.reserve(static_cast<size_t>(rp));
            for (uint32_t s = 0; s < sp.slabs_total; ++s) {
                const int32_t r0 = static_cast<int32_t>(s * cfg.slab_rows);
                if (r0 >= rp) break;
                const int32_t r1 = std::min<int32_t>(rp, r0 + static_cast<int32_t>(cfg.slab_rows));
                const bool act = (sp.active_mask[s] != 0u);
                for (int32_t j = r0; j < r1; ++j) {
                    const float sc = simulate_gpu_score_row(
                        qm, wm, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4, fmt, AccumOrder::Wmma16, 0);
                    full.push_back(idx::ScoredToken{sc, j});
                    if (act) kept.push_back(idx::ScoredToken{sc, j});
                }
            }
            std::partial_sort(full.begin(), full.begin() + top_k, full.end(), idx::is_better_token);
            CHECK(kept.size() >= static_cast<size_t>(top_k));
            std::partial_sort(kept.begin(), kept.begin() + top_k, kept.end(), idx::is_better_token);
            for (int32_t i = 0; i < top_k; ++i) {
                CHECK(kept[static_cast<size_t>(i)].idx == full[static_cast<size_t>(i)].idx);
                CHECK(kept[static_cast<size_t>(i)].score == full[static_cast<size_t>(i)].score);
            }
        }

        std::printf("[BENCH %-13s disp=%.2f] %s: union_active=%3u/%3u union_skip=%5.1f%% sub64_skip=%5.1f%% seeds=%4u cpu=%6.1f ms (0-FN verified)\n",
                    label, static_cast<double>(rel_disp), fn,
                    pr.slabs_active, pr.slabs_total,
                    100.0 * pr.chunk_byte_skip_ratio(),
                    100.0 * pr.subchunk_byte_skip_ratio(),
                    pr.seed_blocks_read_total, ms);
    }
}

}  // namespace

int main() {
    test_astra_p0_exact();
    test_astra_p1_avx_seed_overestimate();
    test_plan_api_exact_mask_size();
    test_w75_hardening_counterexamples();
    test_randomized_adversarial_fuzz_120k();
    test_end_to_end_slab_pruner_0fn_fuzz();

    std::printf("\n-- Realistic 512K & 1M Pruning Rate Benchmarks (B_q=64, R=4096, topk=2048) --\n");
    bench_realistic_longctx(524288,  256, "512K (M=256)", 0.15f);
    bench_realistic_longctx(524288,  256, "512K (M=256)", 0.35f);
    bench_realistic_longctx(524288,  256, "512K (M=256)", 0.65f);
    bench_realistic_longctx(1048576, 256, "1M   (M=256)", 0.15f);
    bench_realistic_longctx(1048576, 256, "1M   (M=256)", 0.35f);
    bench_realistic_longctx(1048576, 256, "1M   (M=256)", 0.65f);

    std::printf("\nALL PASS: test_w75_sid_wmma_0fn_cpu (%llu checks, 0 FN)\n",
                static_cast<unsigned long long>(g_checks));
    return 0;
}
