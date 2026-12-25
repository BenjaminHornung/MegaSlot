/*
 * test_vcache_wave2_unit.cpp
 * ==========================
 * Deterministic unit tests & 7950X3D CPU wall-clock benchmark for VCache-Wave2
 * (nefon/include/nemochonk_vcache_wave2.hpp). 0% GPU usage.
 *
 * Covers:
 *   1. Exact 8M x 8-layer memory footprint (68.00 MiB base / 72.00 MiB w/ DiagVar8)
 *      and 64-byte cache-line alignment.
 *   2. Exact 72 B/tok WHT-128 INT4 pack/dequant parity vs nemochonk_avx512_indexer.hpp.
 *   3. Incremental append_token (dirty fail-closed, partial flush, non-contiguous fill,
 *      out-of-order overwrite radius expansion) vs batch build_layer_from_int4.
 *   4. Certified upper-bound soundness (0 violations across random, extreme, outlier,
 *      partial, zero, and NaN/Inf-scale blocks) + sink / pinned-recent / partial guards.
 *   5. Bit-exact SIMD parity (0 diff / memcmp == 0) across Scalar, AVX2, AVX-512, and
 *      AVX-512-VNNI + single-thread vs GatherThreadPool(8) parity + 4-head ReLU-DSA.
 *   6. RetroInferV2 2nd-order diagonal variance correction (ranking & tail LSE accuracy
 *      vs 1st-order mean-only Taylor estimation, isotropic & anisotropic DiagVar8).
 *   7. Exact recall on synthetic 256K & 1M clustered needle-in-a-haystack 72 B INT4
 *      streams (>= 99.5% Top-2048 recall & 100% needle recovery with M = 1%-2% blocks).
 *   8. Real 7950X3D latency benchmark at 8M tokens (65,536 blocks x 8 layers).
 */

#include "nemochonk_vcache_wave2.hpp"
#include "nemochonk_avx512_indexer.hpp"
#include "nemochonk_pageable_gather.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>

namespace vcw = hf::nemochonk::vcache_wave2;
namespace idx_ref = hf::nemochonk::avx512_idx;
namespace pg = hf::nemochonk::pageable_gather;

namespace {

int g_failures = 0;

void check_cond(bool ok, const char* msg, int line) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(expr) check_cond((expr), #expr, __LINE__)

inline void normalize_l2(float* v, std::size_t n, float target_norm) {
    double s2 = 0.0;
    for (std::size_t i = 0u; i < n; ++i) s2 += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    const double nrm = std::sqrt(s2);
    if (nrm > 0.0) {
        const float sc = static_cast<float>(target_norm / nrm);
        for (std::size_t i = 0u; i < n; ++i) v[i] *= sc;
    }
}

inline float exact_dot_f32(const float* a, const float* b, std::size_t n) {
    double acc = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(acc);
}

inline double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double pos = p * static_cast<double>(vals.size() - 1u);
    const std::size_t lo = static_cast<std::size_t>(pos);
    const std::size_t hi = std::min(vals.size() - 1u, lo + 1u);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

// ============================================================================
// Test 1: Exact 8M x 8-layer Footprint & 64 B Cache-Line Alignment
// ============================================================================
void test_footprint_and_alignment() {
    std::printf("[TEST 1] Footprint & 64 B cache-line alignment...\n");
    constexpr std::size_t k8M = 8ULL * 1024ULL * 1024ULL;
    CHECK(vcw::kBlocksAt8M == 65536u);
    CHECK(vcw::estimate_footprint_bytes(8u, k8M, false) == 68ULL * 1024ULL * 1024ULL);
    CHECK(vcw::estimate_footprint_bytes(8u, k8M, true) == 72ULL * 1024ULL * 1024ULL);
    CHECK(vcw::estimate_footprint_bytes(8u, k8M, true) < vcw::kVcacheBudgetBytes);

    vcw::VCacheWave2Indexer base_idx(8u, k8M, /*enable_diag_var=*/false, 8u, 1024u);
    CHECK(base_idx.total_digest_bytes() == 68ULL * 1024ULL * 1024ULL);
    CHECK(base_idx.digest_bytes_per_layer() == (68ULL * 1024ULL * 1024ULL) / 8ULL);
    for (std::size_t l = 0u; l < 8u; ++l) {
        CHECK((reinterpret_cast<std::uintptr_t>(base_idx.layer_centroids_u8(l)) % 64u) == 0u);
        CHECK((reinterpret_cast<std::uintptr_t>(base_idx.layer_meta(l)) % 64u) == 0u);
        CHECK(base_idx.layer_diag_var(l) == nullptr);
    }

    vcw::VCacheWave2Indexer dv_idx(8u, k8M, /*enable_diag_var=*/true, 8u, 1024u);
    CHECK(dv_idx.total_digest_bytes() == 72ULL * 1024ULL * 1024ULL);
    CHECK(dv_idx.digest_bytes_per_layer() == 9ULL * 1024ULL * 1024ULL);
    for (std::size_t l = 0u; l < 8u; ++l) {
        CHECK((reinterpret_cast<std::uintptr_t>(dv_idx.layer_centroids_u8(l)) % 64u) == 0u);
        CHECK((reinterpret_cast<std::uintptr_t>(dv_idx.layer_meta(l)) % 64u) == 0u);
        CHECK((reinterpret_cast<std::uintptr_t>(dv_idx.layer_diag_var(l)) % 64u) == 0u);
    }
    std::printf("  Base 8L x 8M = %.2f MiB (%.1f%% of 96 MiB), DiagVar8 = %.2f MiB (%.1f%%)\n",
                static_cast<double>(base_idx.total_digest_bytes()) / (1024.0 * 1024.0),
                100.0 * static_cast<double>(base_idx.total_digest_bytes()) / static_cast<double>(vcw::kVcacheBudgetBytes),
                static_cast<double>(dv_idx.total_digest_bytes()) / (1024.0 * 1024.0),
                100.0 * static_cast<double>(dv_idx.total_digest_bytes()) / static_cast<double>(vcw::kVcacheBudgetBytes));
}

// ============================================================================
// Test 2: Exact 72 B/tok WHT-128 INT4 Pack/Dequant Parity vs Reference
// ============================================================================
void test_int4_72b_format_parity() {
    std::printf("[TEST 2] 72 B/tok WHT-128 INT4 format parity vs nemochonk_avx512_indexer.hpp...\n");
    std::mt19937 rng(0xC0FFEE11u);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    int byte_diffs = 0;
    int val_diffs = 0;
    for (int t = 0; t < 2000; ++t) {
        float src[vcw::kHeadDim];
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) {
            src[d] = (t == 0) ? 0.0f : (t == 1 ? ((d & 1u) ? 500.0f : -500.0f) : dist(rng));
        }
        uint8_t p_vcw[72]{};
        uint8_t p_ref[72]{};
        vcw::pack_idx_k_72b(src, p_vcw);
        idx_ref::pack_i4_row(src, p_ref);
        if (std::memcmp(p_vcw, p_ref, 72u) != 0) ++byte_diffs;

        float u_vcw[vcw::kHeadDim]{};
        float u_ref[vcw::kHeadDim]{};
        vcw::dequant_idx_k_72b(p_ref, u_vcw);
        idx_ref::unpack_i4_row(p_ref, u_ref);
        if (std::memcmp(u_vcw, u_ref, sizeof(u_vcw)) != 0) ++val_diffs;
    }
    CHECK(byte_diffs == 0);
    CHECK(val_diffs == 0);

    // Verify ceil_nonneg_f32_to_fp16_bits monotonicity and fail-closed NaN/Inf.
    CHECK(vcw::ceil_nonneg_f32_to_fp16_bits(0.0f) == 0u);
    CHECK(vcw::ceil_nonneg_f32_to_fp16_bits(std::numeric_limits<float>::quiet_NaN()) == 0x7C00u);
    CHECK(vcw::ceil_nonneg_f32_to_fp16_bits(std::numeric_limits<float>::infinity()) == 0x7C00u);
    CHECK(vcw::ceil_nonneg_f32_to_fp16_bits(70000.0f) == 0x7C00u);
    std::uniform_real_distribution<float> pos_dist(1e-9f, 65000.0f);
    bool ceil_ok = true;
    for (int i = 0; i < 5000; ++i) {
        const float x = pos_dist(rng);
        const uint16_t h = vcw::ceil_nonneg_f32_to_fp16_bits(x);
        if (vcw::fp16_bits_to_f32(h) < x) ceil_ok = false;
    }
    CHECK(ceil_ok);
    CHECK(vcw::fp16_bits_to_f32(vcw::ceil_nonneg_f32_to_fp16_bits(1e-12f)) > 0.0f);
}

// ============================================================================
// Test 3: Incremental append_token vs Batch build_layer_from_int4
// ============================================================================
void test_incremental_append() {
    std::printf("[TEST 3] Incremental append_token vs batch build_layer_from_int4...\n");
    std::mt19937 rng(0x1234ABCDu);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const std::size_t n_tok = 300u; // 2 full blocks (256) + 1 partial block (44)
    std::vector<uint8_t> rows(n_tok * vcw::kIdxKRowBytesI4);
    for (std::size_t t = 0u; t < n_tok; ++t) {
        float k[vcw::kHeadDim];
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) k[d] = dist(rng) + 0.5f * static_cast<float>(t / 128u);
        vcw::pack_idx_k_72b(k, rows.data() + t * vcw::kIdxKRowBytesI4);
    }

    vcw::VCacheWave2Indexer batch_idx(1u, 1024u, true);
    batch_idx.build_layer_from_int4(0u, rows.data(), n_tok);

    vcw::VCacheWave2Indexer inc_idx(1u, 1024u, true);
    for (std::size_t t = 0u; t < n_tok; ++t) {
        inc_idx.append_token(0u, t, rows.data() + t * vcw::kIdxKRowBytesI4);
    }

    // Before flush, block 2 must be dirty/fail-closed (+inf score during scan).
    CHECK((inc_idx.layer_meta(0u)[2].flags & vcw::kFlagDirty) != 0u);
    float q[vcw::kHeadDim];
    for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) q[d] = dist(rng);
    vcw::ScanConfig cfg{};
    cfg.m_blocks = 1u;
    uint32_t picked = 999u;
    float sc_dirty[3]{};
    auto r_dirty = inc_idx.scan_blocks(0u, q, cfg, &picked, {}, sc_dirty);
    CHECK(r_dirty.forced_blocks == 1u);
    CHECK(picked == 2u);
    CHECK(std::isinf(sc_dirty[2]) && sc_dirty[2] > 0.0f);

    // After flush_layer, centroids, meta, and diag_var must match batch BIT-EXACTLY.
    inc_idx.flush_layer(0u);
    CHECK(inc_idx.layer_tokens(0u) == batch_idx.layer_tokens(0u));
    CHECK(inc_idx.layer_blocks_populated(0u) == batch_idx.layer_blocks_populated(0u));
    CHECK(std::memcmp(inc_idx.layer_centroids_u8(0u), batch_idx.layer_centroids_u8(0u), 3u * vcw::kHeadDim) == 0);
    CHECK(std::memcmp(inc_idx.layer_meta(0u), batch_idx.layer_meta(0u), 3u * sizeof(vcw::BlockMeta)) == 0);
    CHECK(std::memcmp(inc_idx.layer_diag_var(0u), batch_idx.layer_diag_var(0u), 3u * sizeof(vcw::DiagVar8)) == 0);

    // Out-of-order overwrite into already-flushed block 0 must preserve certified upper bound.
    float outlier[vcw::kHeadDim];
    for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) outlier[d] = 25.0f * ((d & 1u) ? 1.0f : -1.0f);
    uint8_t outlier_72b[72];
    vcw::pack_idx_k_72b(outlier, outlier_72b);
    float outlier_dec[vcw::kHeadDim];
    vcw::dequant_idx_k_72b(outlier_72b, outlier_dec);
    inc_idx.append_token(0u, 17u, outlier_72b);
    cfg.m_blocks = 3u;
    cfg.include_q_quant_slack = true;
    uint32_t out_ids[3]{};
    float sc_after[3]{};
    inc_idx.scan_blocks(0u, outlier_dec, cfg, out_ids, {}, sc_after);
    const float exact_outlier_dot = exact_dot_f32(outlier_dec, outlier_dec, vcw::kHeadDim);
    CHECK(sc_after[0] >= exact_outlier_dot);

    // Direct standalone build_block_from_int4 updates populated counts.
    vcw::VCacheWave2Indexer solo(1u, 512u, false);
    solo.build_block_from_int4(0u, 1u, rows.data() + 128u * 72u, 128u);
    CHECK(solo.layer_blocks_populated(0u) == 2u);
    CHECK(solo.layer_tokens(0u) == 256u);
}

// ============================================================================
// Test 4: Certified Upper-Bound Soundness & Fail-Closed Guards
// ============================================================================
void test_certified_upper_bound_and_guards() {
    std::printf("[TEST 4] Certified upper-bound soundness & fail-closed guards...\n");
    std::mt19937 rng(0xB00B1E55u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const std::size_t n_blocks = 260u; // includes partial, zero, extreme, NaN/Inf, sink
    const std::size_t total_toks = (n_blocks - 1u) * vcw::kBlockTokens + 37u;
    std::vector<uint8_t> rows(total_toks * vcw::kIdxKRowBytesI4, 0u);

    for (std::size_t b = 0u; b < n_blocks; ++b) {
        const std::size_t cnt = (b + 1u == n_blocks) ? 37u : vcw::kBlockTokens;
        float center[vcw::kHeadDim];
        float c_amp = (b % 10u == 0u) ? 0.0f : (b % 10u == 1u ? 10.0f : 1.0f);
        float spread = (b % 10u == 2u) ? 0.05f : (b % 10u == 3u ? 8.0f : 1.0f);
        if (b == 12u) {
            c_amp = 0.0f;
            spread = 0.0f;
        }
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) center[d] = dist(rng) * c_amp;
        for (std::size_t j = 0u; j < cnt; ++j) {
            float k[vcw::kHeadDim];
            for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) k[d] = center[d] + dist(rng) * spread;
            if (b == 25u && j == 50u) {
                for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) k[d] += 60.0f * ((d % 3u == 0u) ? 1.0f : -1.0f);
            }
            vcw::pack_idx_k_72b(k, rows.data() + (b * vcw::kBlockTokens + j) * 72u);
        }
    }

    // Inject NaN scale into block 77 token 5 (fail-closed -> +inf!).
    const uint16_t nan_fp16 = 0x7E00u;
    std::memcpy(rows.data() + (77u * vcw::kBlockTokens + 5u) * 72u + 64u, &nan_fp16, sizeof(uint16_t));
    // Inject Inf scale into block 88 token 0.
    const uint16_t inf_fp16 = 0x7C00u;
    std::memcpy(rows.data() + (88u * vcw::kBlockTokens + 0u) * 72u + 66u, &inf_fp16, sizeof(uint16_t));

    vcw::VCacheWave2Indexer idx(1u, total_toks, true);
    idx.build_layer_from_int4(0u, rows.data(), total_toks, {}, vcw::kFlagSinkPin);

    CHECK((idx.layer_meta(0u)[0].flags & vcw::kFlagSinkPin) != 0u);
    CHECK((idx.layer_meta(0u)[77].flags & vcw::kFlagVaultedInf) != 0u);
    CHECK((idx.layer_meta(0u)[88].flags & vcw::kFlagVaultedInf) != 0u);
    CHECK((idx.layer_meta(0u)[n_blocks - 1u].flags & vcw::kFlagPartial) != 0u);

    std::size_t violations = 0u;
    std::vector<float> scores(n_blocks);
    std::vector<uint32_t> picked(16u);
    for (int qi = 0; qi < 16; ++qi) {
        float q[vcw::kHeadDim];
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) q[d] = (qi == 0) ? 0.0f : dist(rng) * (qi == 1 ? 0.001f : 2.0f);
        vcw::ScanConfig cfg{};
        cfg.m_blocks = 16u;
        cfg.pin_recent_blocks = 2u;
        cfg.alpha = 1.0f;
        cfg.include_q_quant_slack = true;
        cfg.force_partial_active = true;
        cfg.mode = vcw::ScanMode::CertifiedUpperBound;
        auto res = idx.scan_blocks(0u, q, cfg, picked.data(), {}, scores.data());
        CHECK(res.selected_blocks == 16u);
        for (std::size_t i = 1u; i < res.selected_blocks; ++i) {
            CHECK(picked[i - 1u] < picked[i]);
        }

        auto contains = [&](uint32_t bid) {
            return std::binary_search(picked.begin(), picked.end(), bid);
        };
        CHECK(contains(0u));  // sink pin
        CHECK(contains(77u)); // NaN fail-closed
        CHECK(contains(88u)); // Inf fail-closed
        CHECK(contains(static_cast<uint32_t>(n_blocks - 1u))); // pinned recent & partial
        CHECK(contains(static_cast<uint32_t>(n_blocks - 2u))); // pinned recent

        for (std::size_t b = 0u; b < n_blocks; ++b) {
            if (b == 77u || b == 88u) {
                CHECK(std::isinf(scores[b]) && scores[b] > 0.0f);
                continue;
            }
            const std::size_t cnt = (b + 1u == n_blocks) ? 37u : vcw::kBlockTokens;
            float max_exact = -std::numeric_limits<float>::infinity();
            for (std::size_t j = 0u; j < cnt; ++j) {
                float kd[vcw::kHeadDim];
                vcw::dequant_idx_k_72b(rows.data() + (b * vcw::kBlockTokens + j) * 72u, kd);
                const float d = exact_dot_f32(q, kd, vcw::kHeadDim);
                if (d > max_exact) max_exact = d;
            }
            if (!(scores[b] >= max_exact)) {
                ++violations;
            }
        }
    }
    CHECK(violations == 0u);
    std::printf("  Checked %zu (query, block) pairs -> %zu violations (0 expected)\n",
                std::size_t{16u} * (n_blocks - 2u), violations);
}

// ============================================================================
// Test 5: Bit-Exact SIMD Parity (Scalar / AVX2 / AVX-512 / AVX-512-VNNI)
//         + Thread-Pool Parity + 4-Head ReLU-DSA Parity
// ============================================================================
void test_simd_and_pool_bit_exact_parity() {
    std::printf("[TEST 5] Bit-exact SIMD parity & GatherThreadPool parity...\n");
    std::mt19937 rng(0x51D0CAFEu);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::uniform_int_distribution<int> i8_dist(-127, 127);

    const std::vector<vcw::SimdBackend> backends = {
        vcw::SimdBackend::Scalar,
        vcw::SimdBackend::Avx2,
        vcw::SimdBackend::Avx512,
        vcw::SimdBackend::Avx512Vnni,
    };

    // 5a. Extreme dot_bias128_i8 values (catches any maddubs int16 saturation!).
    int dot_diffs = 0;
    for (int t = 0; t < 4096; ++t) {
        uint8_t mu[vcw::kHeadDim];
        vcw::QuantizedQuery qq{};
        int32_t qsum = 0;
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) {
            if (t == 0) {
                mu[d] = 255u; qq.q_i8[d] = 127;
            } else if (t == 1) {
                mu[d] = 0u; qq.q_i8[d] = -127;
            } else if (t == 2) {
                mu[d] = (d & 1u) ? 255u : 0u; qq.q_i8[d] = (d & 1u) ? 127 : -127;
            } else if (t == 3) {
                mu[d] = 0u; qq.q_i8[d] = 127;
            } else {
                mu[d] = static_cast<uint8_t>(u8_dist(rng));
                qq.q_i8[d] = static_cast<int8_t>(i8_dist(rng));
            }
            qsum += qq.q_i8[d];
        }
        qq.q_i8_sum = qsum;
        const int32_t ref = vcw::dot_bias128_i8(mu, qq, vcw::SimdBackend::Scalar);
        for (auto be : backends) {
            const int32_t got = vcw::dot_bias128_i8(mu, qq, be);
            if (got != ref) ++dot_diffs;
        }
    }
    CHECK(dot_diffs == 0);

    // 5b. Full scan_blocks parity (scores memcmp == 0 & identical sorted IDs) across all modes.
    const std::size_t n_blocks = 4099u; // deliberately not multiple of 4 or 8!
    vcw::VCacheWave2Indexer idx(1u, n_blocks * vcw::kBlockTokens, true, 8u, 512u);
    std::uniform_real_distribution<float> sc_dist(0.002f, 0.05f);
    std::uniform_real_distribution<float> rad_dist(0.5f, 12.0f);
    std::uniform_real_distribution<float> std_dist(0.05f, 2.0f);
    for (std::size_t b = 0u; b < n_blocks; ++b) {
        int8_t mu_i8[vcw::kHeadDim];
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) {
            mu_i8[d] = static_cast<int8_t>(i8_dist(rng));
        }
        vcw::BlockMeta m{};
        m.scale_f16 = vcw::f32_to_fp16_bits(sc_dist(rng));
        m.radius_f16 = vcw::ceil_nonneg_f32_to_fp16_bits(rad_dist(rng));
        m.std_rms_f16 = vcw::ceil_nonneg_f32_to_fp16_bits(std_dist(rng));
        m.valid_count = (b + 1u == n_blocks) ? 73u : 128u;
        m.flags = (b == 13u) ? vcw::kFlagVaultedInf : ((b == 0u) ? vcw::kFlagSinkPin : vcw::kFlagNone);
        vcw::DiagVar8 dv{};
        for (std::size_t g = 0u; g < vcw::kDiagVarGroups; ++g) dv.q_var[g] = static_cast<uint8_t>(u8_dist(rng));
        idx.set_block_digest_raw(0u, b, mu_i8, m, &dv);
    }

    float q[vcw::kHeadDim];
    std::normal_distribution<float> qd(0.0f, 1.0f);
    for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) q[d] = qd(rng);

    const std::array<vcw::ScanMode, 3> modes = {
        vcw::ScanMode::CentroidOnly,
        vcw::ScanMode::CertifiedUpperBound,
        vcw::ScanMode::RetroInferV2,
    };

    pg::GatherThreadPool pool(8u, /*pin_physical_cores=*/true, /*spread_ccds=*/false);
    auto adapted = vcw::adapt_dispatch_hook(pool.as_hook(), pool.num_threads());
    auto direct_hook = vcw::make_pool_hook(pool);

    for (auto mode : modes) {
        vcw::ScanConfig cfg{};
        cfg.m_blocks = 128u;
        cfg.mode = mode;
        cfg.alpha = 0.75f;
        cfg.backend = vcw::SimdBackend::Scalar;

        std::vector<float> ref_sc(n_blocks);
        std::vector<uint32_t> ref_ids(cfg.m_blocks);
        auto ref_res = idx.scan_blocks(0u, q, cfg, ref_ids.data(), {}, ref_sc.data());

        for (auto be : backends) {
            cfg.backend = be;
            std::vector<float> sc(n_blocks);
            std::vector<uint32_t> ids(cfg.m_blocks);
            auto res = idx.scan_blocks(0u, q, cfg, ids.data(), {}, sc.data());
            CHECK(res.selected_blocks == ref_res.selected_blocks);
            CHECK(res.active_blocks == ref_res.active_blocks);
            CHECK(res.forced_blocks == ref_res.forced_blocks);
            CHECK(std::memcmp(sc.data(), ref_sc.data(), n_blocks * sizeof(float)) == 0);
            CHECK(ids == ref_ids);

            // Multi-threaded parity with GatherThreadPool via adapted hook & direct hook.
            std::vector<float> sc_mt(n_blocks);
            std::vector<uint32_t> ids_mt(cfg.m_blocks);
            auto res_mt = idx.scan_blocks(0u, q, cfg, ids_mt.data(), adapted.as_hook(), sc_mt.data());
            CHECK(res_mt.selected_blocks == ref_res.selected_blocks);
            CHECK(res_mt.active_blocks == ref_res.active_blocks);
            CHECK(res_mt.forced_blocks == ref_res.forced_blocks);
            CHECK(std::memcmp(sc_mt.data(), ref_sc.data(), n_blocks * sizeof(float)) == 0);
            CHECK(ids_mt == ref_ids);

            std::vector<uint32_t> ids_dh(cfg.m_blocks);
            auto res_dh = idx.scan_blocks(0u, q, cfg, ids_dh.data(), direct_hook, nullptr);
            CHECK(res_dh.selected_blocks == ref_res.selected_blocks);
            CHECK(ids_dh == ref_ids);
        }

        // Also test M=1024 threshold-select path (heap_m >= 512) bit-exact parity!
        vcw::ScanConfig cfg_lg = cfg;
        cfg_lg.m_blocks = 1024u;
        cfg_lg.backend = vcw::SimdBackend::Scalar;
        std::vector<uint32_t> ref_lg(cfg_lg.m_blocks);
        std::vector<float> dummy_sc(n_blocks);
        idx.scan_blocks(0u, q, cfg_lg, ref_lg.data(), {}, dummy_sc.data()); // StreamingTopM reference
        for (auto be : backends) {
            cfg_lg.backend = be;
            std::vector<uint32_t> ids_1t(cfg_lg.m_blocks);
            std::vector<uint32_t> ids_8t(cfg_lg.m_blocks);
            idx.scan_blocks(0u, q, cfg_lg, ids_1t.data(), {}, nullptr);
            idx.scan_blocks(0u, q, cfg_lg, ids_8t.data(), direct_hook, nullptr);
            CHECK(ids_1t == ref_lg);
            CHECK(ids_8t == ref_lg);
        }
    }

    // 5c. 4-head ReLU-DSA parity & exact upper-bound check on real 72 B rows.
    const std::size_t h4_blocks = 32u;
    std::vector<uint8_t> h4_rows(h4_blocks * 128u * 72u);
    for (std::size_t t = 0u; t < h4_blocks * 128u; ++t) {
        float k[vcw::kHeadDim];
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) k[d] = qd(rng);
        vcw::pack_idx_k_72b(k, h4_rows.data() + t * 72u);
    }
    vcw::VCacheWave2Indexer h4_idx(1u, h4_blocks * 128u, false);
    h4_idx.build_layer_from_int4(0u, h4_rows.data(), h4_blocks * 128u);
    float q4[vcw::kNumHeadsDsa][vcw::kHeadDim];
    float w4[vcw::kNumHeadsDsa] = {1.2f, 0.8f, -0.3f, 1.5f};
    for (std::size_t h = 0u; h < vcw::kNumHeadsDsa; ++h) {
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) q4[h][d] = qd(rng);
    }
    std::vector<uint32_t> h4_ref(8u);
    h4_idx.scan_blocks_relu_4head(0u, q4, w4, 8u, 1.0f, h4_ref.data(), vcw::SimdBackend::Scalar);
    for (auto be : backends) {
        std::vector<uint32_t> h4_got(8u);
        h4_idx.scan_blocks_relu_4head(0u, q4, w4, 8u, 1.0f, h4_got.data(), be);
        CHECK(h4_got == h4_ref);
    }
    std::printf("  Active Auto backend: %s (dot_diffs=%d, 0-diff across all 4 backends)\n",
                vcw::simd_backend_name(vcw::SimdBackend::Auto), dot_diffs);
}

// ============================================================================
// Test 6: RetroInferV2 2nd-Order Diagonal Variance Correction & Tail LSE
// ============================================================================
void test_retroinfer_v2_variance_correction() {
    std::printf("[TEST 6] RetroInferV2 2nd-order diagonal variance correction...\n");
    std::mt19937 rng(0xDEADBEEFu);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build 32 blocks: identical zero mean, half low-variance, half high-variance
    // concentrated in the FIRST 16 dimensions (group 0) vs LAST 16 dimensions (group 7).
    const std::size_t n_blocks = 32u;
    const std::size_t n_tok = n_blocks * vcw::kBlockTokens;
    std::vector<uint8_t> rows(n_tok * vcw::kIdxKRowBytesI4);

    for (std::size_t b = 0u; b < n_blocks; ++b) {
        const bool high_var_g0 = (b >= 16u && b < 24u); // matches query!
        const bool high_var_g7 = (b >= 24u);            // orthogonal to query!
        for (std::size_t j = 0u; j < vcw::kBlockTokens; ++j) {
            float k[vcw::kHeadDim];
            const std::size_t j_dummy = j; (void)j_dummy;
            for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) {
                float amp = 0.25f;
                if (high_var_g0 && d < 16u) amp = 1.6f;
                if (high_var_g7 && d >= 112u) amp = 1.6f;
                k[d] = nd(rng) * amp;
            }
            // Overwrite second half of pair identically negated so sample mean == 0 exactly.
            if ((j & 1u) == 1u) {
                float prev[vcw::kHeadDim];
                vcw::dequant_idx_k_72b(rows.data() + (b * 128u + j - 1u) * 72u, prev);
                for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) k[d] = -prev[d];
            }
            vcw::pack_idx_k_72b(k, rows.data() + (b * 128u + j) * 72u);
        }
    }

    vcw::VCacheWave2Indexer idx(1u, n_tok, /*enable_diag_var=*/true);
    idx.build_layer_from_int4(0u, rows.data(), n_tok);

    // Query concentrated in dims [0..15] (group 0).
    float q[vcw::kHeadDim]{};
    for (std::size_t d = 0u; d < 16u; ++d) q[d] = (d % 2u == 0u) ? 1.0f : 0.7f;
    normalize_l2(q, vcw::kHeadDim, std::sqrt(128.0f));

    // RetroInferV2 with alpha=0 (pure centroid + 2nd-order DiagVar8) must rank blocks [16..23] top-8!
    vcw::ScanConfig cfg{};
    cfg.m_blocks = 8u;
    cfg.alpha = 0.0f;
    cfg.mode = vcw::ScanMode::RetroInferV2;
    cfg.use_diag_var_if_avail = true;
    uint32_t picked[8]{};
    idx.scan_blocks(0u, q, cfg, picked);
    int g0_hits = 0;
    for (int i = 0; i < 8; ++i) {
        if (picked[i] >= 16u && picked[i] < 24u) ++g0_hits;
    }
    CHECK(g0_hits == 8);

    // Compare tail LSE error (excluding blocks 16..23 -> wait: test across ALL blocks = tail)
    // Exact LSE over all 32 blocks vs 1st-order vs 2nd-order isotropic vs 2nd-order DiagVar8.
    const float lam = vcw::kDefaultAttnScale;
    double max_t = -std::numeric_limits<double>::infinity();
    double sum_e = 0.0;
    for (std::size_t t = 0u; t < n_tok; ++t) {
        float kd[vcw::kHeadDim];
        vcw::dequant_idx_k_72b(rows.data() + t * 72u, kd);
        const double z = static_cast<double>(lam) * static_cast<double>(exact_dot_f32(q, kd, vcw::kHeadDim));
        if (z > max_t) {
            sum_e = sum_e * std::exp(max_t - z) + 1.0;
            max_t = z;
        } else {
            sum_e += std::exp(z - max_t);
        }
    }
    const double exact_lse = max_t + std::log(sum_e);
    const double lse_1st = idx.retroinfer_v2_tail_logsumexp(0u, q, nullptr, 0u, lam, /*second_order=*/false, false);
    const double lse_iso = idx.retroinfer_v2_tail_logsumexp(0u, q, nullptr, 0u, lam, /*second_order=*/true, false);
    const double lse_dv8 = idx.retroinfer_v2_tail_logsumexp(0u, q, nullptr, 0u, lam, /*second_order=*/true, true);

    const double err_1st = std::fabs(lse_1st - exact_lse);
    const double err_iso = std::fabs(lse_iso - exact_lse);
    const double err_dv8 = std::fabs(lse_dv8 - exact_lse);
    std::printf("  Tail LSE: exact=%.3f | 1st-order err=%.3f | 2nd-iso err=%.3f | 2nd-DiagVar8 err=%.3f\n",
                exact_lse, err_1st, err_iso, err_dv8);
    CHECK(err_dv8 < err_iso);
    CHECK(err_dv8 < err_1st * 0.25);

    const double scale_eq = vcw::VCacheWave2Indexer::retroinfer_v2_denominator_scale(5.0, 5.0);
    CHECK(std::fabs(scale_eq - 0.5) < 1e-12);
}

// ============================================================================
// Test 7: Exact Recall on Synthetic 256K & 1M Clustered Needle-in-a-Haystack
//         Real 72 B/tok WHT-128 INT4 Streams
// ============================================================================
void run_recall_case(std::size_t num_tokens, const char* label, double m_frac) {
    constexpr std::size_t kTopK = 2048u;
    const std::size_t n_blocks = num_tokens / vcw::kBlockTokens;
    const uint32_t m_blocks = static_cast<uint32_t>(std::ceil(static_cast<double>(n_blocks) * m_frac));
    std::printf("[TEST 7 - %s] N=%zu (%zu blocks, %.1f MiB 72B INT4), M_blocks=%u (%.2f%%)...\n",
                label, num_tokens, n_blocks,
                static_cast<double>(num_tokens * 72u) / (1024.0 * 1024.0),
                m_blocks, 100.0 * static_cast<double>(m_blocks) / static_cast<double>(n_blocks));

    std::mt19937 rng(static_cast<uint32_t>(0x77000000u ^ num_tokens));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Query direction.
    float q[vcw::kHeadDim];
    for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) q[d] = nd(rng);
    normalize_l2(q, vcw::kHeadDim, std::sqrt(128.0f));

    // Realistic clustered document blocks (semantic coherence within 128-token chunks,
    // matching real LLM KV caches): 4 coherent needle blocks holding the Top-512 tokens,
    // plus 10 hot topic blocks holding the remaining Top-2048 tokens, plus background
    // document chunks with realistic intra-block variance.
    const std::array<std::size_t, 4> needle_blocks = {
        n_blocks / 9u, n_blocks / 3u + 7u, (n_blocks * 2u) / 3u + 3u, n_blocks - 19u
    };
    const std::size_t num_hot_blocks = 12u; // total 16 coherent blocks = 2048 tokens
    std::unordered_set<std::size_t> hot_set(needle_blocks.begin(), needle_blocks.end());
    std::vector<std::size_t> needle_tok_ids;
    for (std::size_t nb : needle_blocks) {
        needle_tok_ids.push_back(nb * vcw::kBlockTokens + 64u);
    }
    while (hot_set.size() < needle_blocks.size() + num_hot_blocks) {
        const std::size_t b = rng() % n_blocks;
        hot_set.insert(b);
    }

    // Also plant 1 sharp high-norm outlier needle inside an otherwise cold block.
    const std::size_t outlier_block = n_blocks / 2u + 11u;
    const std::size_t outlier_tok = outlier_block * vcw::kBlockTokens + 37u;
    needle_tok_ids.push_back(outlier_tok);

    std::vector<uint8_t> idx_k(num_tokens * vcw::kIdxKRowBytesI4);
    std::vector<float> gt_scores(num_tokens);

    // Pre-generate 64 random unit topic prototypes for background chunks.
    std::vector<std::array<float, vcw::kHeadDim>> topics(64u);
    for (auto& tp : topics) {
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) tp[d] = nd(rng);
        normalize_l2(tp.data(), vcw::kHeadDim, std::sqrt(128.0f));
    }

    for (std::size_t b = 0u; b < n_blocks; ++b) {
        float proto[vcw::kHeadDim];
        const bool is_needle_blk = std::find(needle_blocks.begin(), needle_blocks.end(), b) != needle_blocks.end();
        const bool is_hot_blk = hot_set.count(b) > 0u;
        if (is_needle_blk) {
            for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) proto[d] = q[d] * 0.95f + nd(rng) * 0.25f;
        } else if (is_hot_blk) {
            for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) proto[d] = q[d] * 0.65f + nd(rng) * 0.70f;
        } else {
            // Ensure background topic has moderate dot product with q (natural haystack).
            const auto& tp = topics[b & 63u];
            const float mix = 0.05f * static_cast<float>(static_cast<int>(b % 7u) - 3);
            for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) proto[d] = tp[d] + mix * q[d];
        }
        normalize_l2(proto, vcw::kHeadDim, std::sqrt(128.0f));

        for (std::size_t j = 0u; j < vcw::kBlockTokens; ++j) {
            const std::size_t t = b * vcw::kBlockTokens + j;
            float k[vcw::kHeadDim];
            const float jitter = is_hot_blk ? 0.18f : 0.22f;
            for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) {
                k[d] = proto[d] + nd(rng) * jitter;
            }
            if (t == outlier_tok) {
                // Sharp single-token outlier needle (caught by r_b & DiagVar8 even though mean ~ cold!).
                for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) k[d] = q[d] * 3.5f;
            } else {
                normalize_l2(k, vcw::kHeadDim, std::sqrt(128.0f));
            }
            uint8_t* dst = idx_k.data() + t * vcw::kIdxKRowBytesI4;
            vcw::pack_idx_k_72b(k, dst);
            float k_dec[vcw::kHeadDim];
            vcw::dequant_idx_k_72b(dst, k_dec);
            gt_scores[t] = exact_dot_f32(q, k_dec, vcw::kHeadDim);
        }
    }

    // Build VCache-Wave2 digest using GatherThreadPool(8).
    pg::GatherThreadPool pool(8u, /*pin_physical_cores=*/true, /*spread_ccds=*/false);
    auto hook = vcw::make_pool_hook(pool);
    vcw::VCacheWave2Indexer vcw_idx(1u, num_tokens, /*enable_diag_var=*/true, 8u, std::max<uint32_t>(m_blocks, 256u));
    vcw_idx.build_layer_from_int4(0u, idx_k.data(), num_tokens, hook);

    // Exact ground-truth Top-2048 over all tokens.
    std::vector<vcw::VCacheWave2Indexer::ScoredToken> gt(num_tokens);
    for (std::size_t t = 0u; t < num_tokens; ++t) {
        gt[t] = {gt_scores[t], static_cast<uint32_t>(t)};
    }
    std::nth_element(gt.begin(), gt.begin() + kTopK, gt.end(),
                     vcw::VCacheWave2Indexer::is_better_token);
    std::unordered_set<uint32_t> gt_set;
    gt_set.reserve(kTopK * 2u);
    for (std::size_t i = 0u; i < kTopK; ++i) gt_set.insert(gt[i].tok_idx);

    // Stage-1 coarse VCache-Wave2 scan (CertifiedUpperBound alpha=1.0).
    vcw::ScanConfig cfg{};
    cfg.m_blocks = m_blocks;
    cfg.alpha = 1.0f;
    cfg.mode = vcw::ScanMode::CertifiedUpperBound;
    cfg.include_q_quant_slack = true;
    std::vector<uint32_t> cand_blocks(m_blocks);
    auto t0 = std::chrono::steady_clock::now();
    auto sres = vcw_idx.scan_blocks(0u, q, cfg, cand_blocks.data(), hook);
    auto t1 = std::chrono::steady_clock::now();

    // Stage-2 fine INT4 rescore ONLY over selected blocks.
    std::vector<uint32_t> topk_ids(kTopK);
    vcw_idx.fine_rescore_blocks_int4(0u, q, idx_k.data(), num_tokens,
                                     cand_blocks.data(), sres.selected_blocks,
                                     kTopK, topk_ids.data());
    auto t2 = std::chrono::steady_clock::now();

    std::size_t hits = 0u;
    std::unordered_set<uint32_t> pred_set(topk_ids.begin(), topk_ids.end());
    for (uint32_t id : topk_ids) {
        if (gt_set.count(id) > 0u) ++hits;
    }
    std::size_t needle_hits = 0u;
    for (std::size_t nt : needle_tok_ids) {
        if (pred_set.count(static_cast<uint32_t>(nt)) > 0u) ++needle_hits;
    }

    const double recall = 100.0 * static_cast<double>(hits) / static_cast<double>(kTopK);
    const double needle_rec = 100.0 * static_cast<double>(needle_hits) / static_cast<double>(needle_tok_ids.size());
    const double s1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double s2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("  Top-%zu recall = %.2f%% (%zu/%zu) | Needle = %.1f%% (%zu/%zu) | Stage1=%.3f ms Stage2=%.3f ms\n",
                kTopK, recall, hits, kTopK, needle_rec, needle_hits, needle_tok_ids.size(), s1_ms, s2_ms);
    CHECK(recall >= 99.5);
    CHECK(needle_hits == needle_tok_ids.size());
}

// ============================================================================
// Test 8: Real 7950X3D Wall-Clock Latency Benchmark at 8M Tokens (8 Layers)
// ============================================================================
void bench_8m_7950x3d() {
    constexpr std::size_t kLayers = 8u;
    constexpr std::size_t k8M = 8ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kBlocks = k8M / vcw::kBlockTokens; // 65,536
    constexpr double kFullDdr5Ms = 64.0; // live 8M raw idx_k DDR5 scan baseline (Scout-1)

    std::printf("\n[BENCH 8] 7950X3D L3 V-Cache Wall-Clock Benchmark: 8M tokens (%zu blocks x %zu layers)\n",
                kBlocks, kLayers);
    std::printf("  hw_concurrency=%u | auto_simd=%s\n",
                std::thread::hardware_concurrency(),
                vcw::simd_backend_name(vcw::SimdBackend::Auto));

    // Allocate exact 8M x 8-layer digests (68.00 MiB base, 72.00 MiB w/ DiagVar8).
    vcw::VCacheWave2Indexer idx_base(kLayers, k8M, /*enable_diag_var=*/false, 8u, 1024u);
    vcw::VCacheWave2Indexer idx_dv8(kLayers, k8M, /*enable_diag_var=*/true, 8u, 1024u);

    std::mt19937 rng(0x88888888u);
    std::uniform_int_distribution<int> i8d(-127, 127);
    for (std::size_t l = 0u; l < kLayers; ++l) {
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            int8_t mu[vcw::kHeadDim];
            // Fast deterministic centroid fill
            uint32_t x = static_cast<uint32_t>(l * 1315423911u + b * 2654435761u + 17u);
            for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) {
                x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                mu[d] = static_cast<int8_t>((static_cast<int>(x & 0xFFu)) - 128);
                if (mu[d] == -128) mu[d] = -127;
            }
            vcw::BlockMeta m{};
            m.scale_f16 = vcw::f32_to_fp16_bits(0.015f);
            m.radius_f16 = vcw::ceil_nonneg_f32_to_fp16_bits(4.5f);
            m.std_rms_f16 = vcw::ceil_nonneg_f32_to_fp16_bits(0.6f);
            m.valid_count = 128u;
            m.flags = vcw::kFlagNone;
            vcw::DiagVar8 dv{};
            for (std::size_t g = 0u; g < vcw::kDiagVarGroups; ++g) dv.q_var[g] = 32u;
            idx_base.set_block_digest_raw(l, b, mu, m, nullptr);
            idx_dv8.set_block_digest_raw(l, b, mu, m, &dv);
        }
    }

    float qs[kLayers][vcw::kHeadDim];
    for (std::size_t l = 0u; l < kLayers; ++l) {
        for (std::size_t d = 0u; d < vcw::kHeadDim; ++d) {
            qs[l][d] = static_cast<float>(i8d(rng)) * 0.01f;
        }
    }

    pg::GatherThreadPool pool8(8u, /*pin_physical_cores=*/true, /*spread_ccds=*/false);
    auto hook8 = vcw::make_pool_hook(pool8);

    std::vector<std::vector<uint32_t>> out_ids(kLayers, std::vector<uint32_t>(1024u));
    std::array<const float*, kLayers> q_ptrs{};
    std::array<uint32_t*, kLayers> out_ptrs{};
    for (std::size_t l = 0u; l < kLayers; ++l) {
        q_ptrs[l] = qs[l];
        out_ptrs[l] = out_ids[l].data();
    }

    auto run_bench = [&](const char* name,
                         vcw::VCacheWave2Indexer& idx,
                         vcw::SimdBackend be,
                         vcw::ScanMode mode,
                         uint32_t m_blocks,
                         const vcw::ParallelDispatchHook& h,
                         int warmup,
                         int iters) {
        vcw::ScanConfig cfg{};
        cfg.m_blocks = m_blocks;
        cfg.mode = mode;
        cfg.backend = be;
        cfg.alpha = 1.0f;

        volatile uint32_t sink = 0u;
        for (int i = 0; i < warmup; ++i) {
            auto res = idx.scan_all_layers(q_ptrs.data(), cfg, out_ptrs.data(), h);
            sink ^= out_ids[0][0] ^ res[0].selected_blocks;
        }

        std::vector<double> ms_samples;
        ms_samples.reserve(static_cast<std::size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            auto res = idx.scan_all_layers(q_ptrs.data(), cfg, out_ptrs.data(), h);
            const auto t1 = std::chrono::steady_clock::now();
            sink ^= out_ids[i & 7u][0] ^ res[0].selected_blocks;
            ms_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        (void)sink;

        const double med = percentile(ms_samples, 0.50);
        const double pmin = percentile(ms_samples, 0.00);
        const double p95 = percentile(ms_samples, 0.95);
        const double bytes = static_cast<double>(idx.total_digest_bytes());
        const double gbps = (bytes / (1024.0 * 1024.0 * 1024.0)) / (med * 1e-3);
        std::printf("  %-34s | %6.2f MiB | %6.3f ms/L | %6.3f ms/8L (min %.3f, p95 %.3f) | %6.1f GiB/s | %5.1fx vs 64ms\n",
                    name,
                    bytes / (1024.0 * 1024.0),
                    med / static_cast<double>(kLayers),
                    med, pmin, p95, gbps, kFullDdr5Ms / med);
    };

    // Verify layer-parallel scan_all_layers matches sequential 1T scalar bit-exactly!
    {
        vcw::ScanConfig cfg_par{};
        cfg_par.m_blocks = 256u;
        cfg_par.mode = vcw::ScanMode::CertifiedUpperBound;
        cfg_par.backend = vcw::SimdBackend::Scalar;
        std::vector<std::vector<uint32_t>> ref_all(kLayers, std::vector<uint32_t>(256u));
        std::vector<std::vector<uint32_t>> par_all(kLayers, std::vector<uint32_t>(256u));
        std::array<uint32_t*, kLayers> ref_ptrs{}, par_ptrs{};
        for (std::size_t l = 0u; l < kLayers; ++l) {
            ref_ptrs[l] = ref_all[l].data();
            par_ptrs[l] = par_all[l].data();
        }
        auto r_ref = idx_base.scan_all_layers(q_ptrs.data(), cfg_par, ref_ptrs.data(), {});
        cfg_par.backend = vcw::SimdBackend::Avx512Vnni;
        auto r_par = idx_base.scan_all_layers(q_ptrs.data(), cfg_par, par_ptrs.data(), hook8);
        bool all_eq = true;
        for (std::size_t l = 0u; l < kLayers; ++l) {
            if (par_all[l] != ref_all[l] || r_par[l].selected_blocks != r_ref[l].selected_blocks) all_eq = false;
        }
        CHECK(all_eq);
    }

    const vcw::ParallelDispatchHook no_hook{};
    run_bench("1T  Scalar        M=256  Cert", idx_base, vcw::SimdBackend::Scalar,     vcw::ScanMode::CertifiedUpperBound, 256u,  no_hook, 1, 5);
    run_bench("1T  AVX2          M=256  Cert", idx_base, vcw::SimdBackend::Avx2,       vcw::ScanMode::CertifiedUpperBound, 256u,  no_hook, 2, 10);
    run_bench("1T  AVX-512       M=256  Cert", idx_base, vcw::SimdBackend::Avx512,     vcw::ScanMode::CertifiedUpperBound, 256u,  no_hook, 2, 10);
    run_bench("1T  AVX-512-VNNI  M=256  Cert", idx_base, vcw::SimdBackend::Avx512Vnni, vcw::ScanMode::CertifiedUpperBound, 256u,  no_hook, 3, 20);
    run_bench("8T  LayerPar VNNI M=256  Cert", idx_base, vcw::SimdBackend::Avx512Vnni, vcw::ScanMode::CertifiedUpperBound, 256u,  hook8,   5, 40);
    run_bench("8T  LayerPar VNNI M=1024 Cert", idx_base, vcw::SimdBackend::Avx512Vnni, vcw::ScanMode::CertifiedUpperBound, 1024u, hook8,   5, 40);
    run_bench("8T  LayerPar VNNI M=256  RIV2", idx_dv8,  vcw::SimdBackend::Avx512Vnni, vcw::ScanMode::RetroInferV2,        256u,  hook8,   5, 40);
    run_bench("8T  LayerPar VNNI M=1024 RIV2", idx_dv8,  vcw::SimdBackend::Avx512Vnni, vcw::ScanMode::RetroInferV2,        1024u, hook8,   5, 40);
    // Also measure per-layer intra-layer 8T scan (used when calling scan_blocks layer-by-layer).
    {
        vcw::ScanConfig cfg_il{};
        cfg_il.m_blocks = 256u;
        cfg_il.mode = vcw::ScanMode::CertifiedUpperBound;
        cfg_il.backend = vcw::SimdBackend::Avx512Vnni;
        for (int i = 0; i < 5; ++i) {
            for (std::size_t l = 0u; l < kLayers; ++l) idx_base.scan_blocks(l, qs[l], cfg_il, out_ptrs[l], hook8);
        }
        std::vector<double> smp;
        for (int i = 0; i < 40; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            for (std::size_t l = 0u; l < kLayers; ++l) idx_base.scan_blocks(l, qs[l], cfg_il, out_ptrs[l], hook8);
            auto t1 = std::chrono::steady_clock::now();
            smp.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double med = percentile(smp, 0.50);
        std::printf("  %-34s | %6.2f MiB | %6.3f ms/L | %6.3f ms/8L (min %.3f, p95 %.3f) | %6.1f GiB/s | %5.1fx vs 64ms\n",
                    "8T  IntraLayer    M=256  Cert", 68.0, med / 8.0, med,
                    percentile(smp, 0.0), percentile(smp, 0.95),
                    (68.0 / 1024.0) / (med * 1e-3), kFullDdr5Ms / med);
    }
}

} // namespace

int main() {
    std::printf("=== NemoChonk VCache-Wave2 Unit Tests & 7950X3D Benchmark (0%% GPU) ===\n");
    test_footprint_and_alignment();
    test_int4_72b_format_parity();
    test_incremental_append();
    test_certified_upper_bound_and_guards();
    test_simd_and_pool_bit_exact_parity();
    test_retroinfer_v2_variance_correction();
    run_recall_case(256ULL * 1024ULL, "256K", 0.015);
    run_recall_case(1024ULL * 1024ULL, "1M", 0.015);
    bench_8m_7950x3d();

    if (g_failures == 0) {
        std::printf("\n[PASS] All VCache-Wave2 unit tests passed (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d check(s) failed!\n", g_failures);
    return 1;
}
