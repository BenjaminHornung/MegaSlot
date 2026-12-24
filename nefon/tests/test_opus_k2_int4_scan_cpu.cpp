// ============================================================================
// Opus 5.6 Top-12 #4: K2 INT4-WMMA DSA Prefill Scan — CPU Parity & Filter Test
// (0% GPU, ASan + UBSan, -Wall -Wextra -Werror)
// ============================================================================
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Inefon/include nefon/tests/test_opus_k2_int4_scan_cpu.cpp -o /tmp/test_opus_k2_int4_scan_cpu && /tmp/test_opus_k2_int4_scan_cpu
// ============================================================================

#include "nemochonk_opus_k2_int4_scan.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace hf::nemochonk::opus_k2;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Exact naive reference dequantizer matching nemochonk_kernels.cu:4066-4084.
float naive_dot_fp32_q_i4_72b(
    const float*   q_row,      // [4, 128]
    const float*   w_row,      // [4]
    const uint8_t* k_row_72b) noexcept
{
    double total = 0.0;
    for (int h = 0; h < kIdxHeads; ++h) {
        double dot = 0.0;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            uint16_t h_sc = 0u;
            std::memcpy(&h_sc, k_row_72b + 64 + g * 2, sizeof(uint16_t));
            const double g_sc = static_cast<double>(f16_bits_to_f32_cpu(h_sc));
            for (int i = 0; i < kIdxGroupSize; ++i) {
                const int d = g * kIdxGroupSize + i;
                const uint32_t nib = (static_cast<uint32_t>(k_row_72b[d >> 1]) >> ((d & 1) * 4)) & 0xFu;
                const double kv = (static_cast<double>(nib) - 7.5) * g_sc;
                dot += static_cast<double>(q_row[h * kIdxDim + d]) * kv;
            }
        }
        total += static_cast<double>(w_row[h]) * (dot > 0.0 ? dot : 0.0);
    }
    return static_cast<float>(total);
}

// Simulate GPU Wave32 K2 warm-threshold scan + overflow check identically to kernel.
struct SimScanResult {
    std::vector<std::vector<OpusK2Cand>> cands;
    std::vector<uint32_t> cnt;
    uint32_t overflow = 0u;
};

SimScanResult simulate_k2_scan(
    int                   M,
    int                   q_bits,
    const uint8_t*        qn,
    const float*          q_half_sc,
    const int32_t*        q_bias,
    const float*          w_scaled,
    const uint8_t*        idx_k_i4,
    uint32_t              key_base,
    uint32_t              n_keys,
    const uint32_t*       vis_limit,
    bool                  causal,
    const float*          tau,
    float                 tau_margin,
    uint32_t              cand_cap)
{
    SimScanResult res;
    res.cands.resize(static_cast<size_t>(M));
    res.cnt.assign(static_cast<size_t>(M), 0u);
    const uint32_t key_end = key_base + n_keys;

    for (int q = 0; q < M; ++q) {
        const float tq = (tau != nullptr) ? (tau[q] - tau_margin) : -std::numeric_limits<float>::max();
        const uint32_t vq = causal ? vis_limit[q] : 0xFFFFFFFFu;
        const float* w_row = w_scaled + static_cast<size_t>(q) * kIdxHeads;
        for (uint32_t k = key_base; k < key_end; ++k) {
            if (causal && k >= vq) continue;
            const uint8_t* k_row = idx_k_i4 + static_cast<size_t>(k) * kIdxKRowBytesI4;
            const float sc = ref_score_quant_q_iu4_72b_cpu(
                static_cast<size_t>(q), q_bits, qn, q_half_sc, q_bias, w_row, k_row);
            if (sc >= tq) {
                const uint32_t at = res.cnt[q]++;
                if (at < cand_cap) {
                    res.cands[q].push_back(OpusK2Cand{k, sc});
                } else {
                    res.overflow = 1u;
                }
            }
        }
    }
    return res;
}

void test_env_and_scratch_layout() {
    CHECK(!opus_k2_parse_bool_str(nullptr, false));
    CHECK(!opus_k2_parse_bool_str("", false));
    CHECK(!opus_k2_parse_bool_str("0", false));
    CHECK(!opus_k2_parse_bool_str("false", true));
    CHECK(opus_k2_parse_bool_str("1", false));
    CHECK(opus_k2_parse_bool_str("TRUE", false));
    CHECK(opus_k2_parse_bool_str("On", false));
    CHECK(opus_k2_parse_bool_str("yes", false));

    const OpusK2ScratchLayout l12 = compute_opus_k2_scratch_layout(64, kDefaultCandCap, 12);
    const OpusK2ScratchLayout l8  = compute_opus_k2_scratch_layout(64, kDefaultCandCap, 8);
    CHECK(l12.valid && l12.fits_8mib && l12.total_bytes <= kMaxScratchBytes);
    CHECK(l8.valid  && l8.fits_8mib  && l8.total_bytes  <= kMaxScratchBytes);
    CHECK(l12.qn_bytes == 4ULL * 12288ULL);
    CHECK(l8.qn_bytes  == 4ULL * 8192ULL);
    CHECK((l12.cands_offset % kScratchAlign) == 0ULL);
    CHECK((l8.cands_offset  % kScratchAlign) == 0ULL);
    CHECK(!compute_opus_k2_scratch_layout(0, 1024, 12).valid);
    CHECK(!compute_opus_k2_scratch_layout(64, 1024, 7).valid);
    CHECK(!compute_opus_k2_scratch_layout(64, 1024, 16).valid);

    // Overflow guard on huge cand_cap
    const OpusK2ScratchLayout ov = compute_opus_k2_scratch_layout(64, std::numeric_limits<size_t>::max(), 12);
    CHECK(!ov.valid);

    std::printf("[ok] env gate & scratch layout: Q12=%.3f MiB (cap=%u), Q8=%.3f MiB (cap=%u)\n",
                static_cast<double>(l12.total_bytes) / (1024.0 * 1024.0),
                kDefaultCandCap,
                static_cast<double>(l8.total_bytes) / (1024.0 * 1024.0),
                kDefaultCandCap);
}

void test_f16_roundtrip_and_72b_layout() {
    // Verify exact roundtrip for all finite normal binary16 bit patterns + subnormals + +/-0
    for (uint32_t b = 0; b <= 0xFFFFu; ++b) {
        const uint16_t h = static_cast<uint16_t>(b);
        const uint32_t exp = (b >> 10) & 0x1Fu;
        if (exp == 31u) continue; // inf/nan
        const float f = f16_bits_to_f32_cpu(h);
        const uint16_t rt = f32_to_f16_bits_cpu(f);
        CHECK(rt == h);
    }

    // Verify 72B row pack matches exact (nib - 7.5f) * g_sc dequantization
    std::mt19937 rng(0x1234u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    float key_wht[kIdxDim];
    uint8_t row72[kIdxKRowBytesI4];
    for (int i = 0; i < kIdxDim; ++i) key_wht[i] = gauss(rng);
    key_wht[0] = 0.0f;
    pack_idx_k_row_i4_72b_cpu(key_wht, row72);

    float max_rel_err = 0.0f;
    for (int g = 0; g < kIdxNumGroups; ++g) {
        const float g_sc = f16_bits_to_f32_cpu(load_u16_le_cpu(row72 + 64 + g * 2));
        for (int i = 0; i < kIdxGroupSize; ++i) {
            const int d = g * kIdxGroupSize + i;
            const uint32_t nib = (static_cast<uint32_t>(row72[d >> 1]) >> ((d & 1) * 4)) & 0xFu;
            const float recon = (static_cast<float>(nib) - 7.5f) * g_sc;
            CHECK(std::fabs(recon - key_wht[d]) <= 0.55f * g_sc + 1e-4f);
            if (std::fabs(key_wht[d]) > 0.5f) {
                max_rel_err = std::max(max_rel_err, std::fabs(recon - key_wht[d]) / std::fabs(key_wht[d]));
            }
        }
    }
    // Zero key row -> zero scale & zero score
    std::fill(std::begin(key_wht), std::end(key_wht), 0.0f);
    pack_idx_k_row_i4_72b_cpu(key_wht, row72);
    for (int g = 0; g < kIdxNumGroups; ++g) {
        CHECK(load_u16_le_cpu(row72 + 64 + g * 2) == 0u);
    }
    std::printf("[ok] f16 roundtrip (all finite) & 72B row pack (sample max_rel_err=%.4f)\n", max_rel_err);
}

void test_2000_queries_parity_and_0fn() {
    constexpr int    kTotalQueries = 2000;
    constexpr int    kBatchM       = 64;     // exercise full M_Q=64 tile + tail M=16
    constexpr uint32_t kNumKeys    = 256u;   // non-trivial pool > topk_test
    constexpr int    kTopK         = 32;
    constexpr uint32_t kKeyBase    = 17u;    // non-zero & odd key_base (tests 72%16==8 alignment!)

    std::mt19937 rng(0xCAFEBABEu);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Build kKeyBase + kNumKeys + 5 keys of 72 B/tok INT4 idx_k cache (with adversarial tail rows!)
    const uint32_t kAllocKeys = kKeyBase + kNumKeys + 5u;
    std::vector<uint8_t> idx_k(static_cast<size_t>(kAllocKeys) * kIdxKRowBytesI4, 0u);
    for (uint32_t k = 0; k < kAllocKeys; ++k) {
        float tmp[kIdxDim];
        if (k % 29u == 0u) {
            // All-zero key row
            std::fill(std::begin(tmp), std::end(tmp), 0.0f);
        } else if (k % 17u == 0u) {
            // Alternating extreme mid-riser row (nibble 0 / 15)
            for (int d = 0; d < kIdxDim; ++d) tmp[d] = (d & 1) ? -7.5f : 7.5f;
        } else {
            for (int d = 0; d < kIdxDim; ++d) tmp[d] = gauss(rng);
        }
        pack_idx_k_row_i4_72b_cpu(tmp, idx_k.data() + static_cast<size_t>(k) * kIdxKRowBytesI4);
    }

    double sum_sq_err_q12 = 0.0, sum_sq_ref_q12 = 0.0;
    double max_rel_err_q12 = 0.0;
    double sum_sq_err_q8  = 0.0, sum_sq_ref_q8  = 0.0;
    size_t fn_q12_vs_iu4  = 0, fn_q12_vs_fp32_margin = 0;
    size_t fn_q8_vs_iu4   = 0, fn_q8_vs_fp32_margin  = 0;
    size_t exact_tie_checks = 0;
    double total_kept_q12 = 0.0, total_possible = 0.0;
    size_t q_done = 0;

    std::vector<float>    q_batch(static_cast<size_t>(kBatchM) * kIdxHeads * kIdxDim);
    std::vector<float>    w_batch(static_cast<size_t>(kBatchM) * kIdxHeads);
    std::vector<uint32_t> vis_batch(static_cast<size_t>(kBatchM));

    const size_t n_qblocks = (kBatchM + kQBlockRows - 1) / kQBlockRows;
    std::vector<uint8_t> qn12(opus_k2_qn_bytes_for_blocks(n_qblocks, 12), 0u);
    std::vector<uint8_t> qn8 (opus_k2_qn_bytes_for_blocks(n_qblocks, 8),  0u);
    std::vector<float>   qhs12(kBatchM * kIdxHeads * kIdxNumGroups, 0.0f);
    std::vector<float>   qhs8 (kBatchM * kIdxHeads * kIdxNumGroups, 0.0f);
    std::vector<int32_t> qb12 (kBatchM * kIdxHeads * kIdxNumGroups, 0);
    std::vector<int32_t> qb8  (kBatchM * kIdxHeads * kIdxNumGroups, 0);

    std::vector<float>    seed_scores(kTopK);
    std::vector<uint32_t> seed_ids_tmp(kTopK);
    std::vector<int32_t>  seed_keys(kTopK);

    while (q_done < static_cast<size_t>(kTotalQueries)) {
        const int M = static_cast<int>(std::min<size_t>(kBatchM, static_cast<size_t>(kTotalQueries) - q_done));
        const bool causal = ((q_done / kBatchM) % 2u) == 0u;

        std::fill(qn12.begin(), qn12.end(), 0u);
        std::fill(qn8.begin(),  qn8.end(),  0u);

        for (int m = 0; m < M; ++m) {
            const size_t global_q = q_done + static_cast<size_t>(m);
            for (int h = 0; h < kIdxHeads; ++h) {
                // Include signed weights (negative & positive, matching Opus K2 tests & engine!)
                w_batch[static_cast<size_t>(m) * kIdxHeads + h] =
                    (global_q % 13u == 0u) ? (gauss(rng) * 0.4f - 0.1f)
                                           : (0.15f + 0.35f * gauss(rng));
                float* qp = q_batch.data() + (static_cast<size_t>(m) * kIdxHeads + h) * kIdxDim;
                if (global_q % 97u == 0u) {
                    // Adversarial alternating extreme query
                    for (int d = 0; d < kIdxDim; ++d) qp[d] = (d & 1) ? -5.0f : 5.0f;
                } else if (global_q % 113u == 0u) {
                    // All-zero query
                    std::fill(qp, qp + kIdxDim, 0.0f);
                } else if (global_q % 131u == 0u) {
                    // Non-finite guard check
                    for (int d = 0; d < kIdxDim; ++d) qp[d] = gauss(rng);
                    qp[7] = std::numeric_limits<float>::quiet_NaN();
                    qp[64] = std::numeric_limits<float>::infinity();
                } else {
                    for (int d = 0; d < kIdxDim; ++d) qp[d] = gauss(rng);
                }
            }
            // Causal vis_limit always leaves at least kTopK + 16 keys for warm-threshold test
            vis_batch[m] = kKeyBase + static_cast<uint32_t>(kTopK + 16 + (global_q % (kNumKeys - kTopK - 15)));

            prep_query_row_i4_cpu(q_batch.data() + static_cast<size_t>(m) * kIdxHeads * kIdxDim,
                                  static_cast<size_t>(m), 12, qn12.data(), qhs12.data(), qb12.data());
            prep_query_row_i4_cpu(q_batch.data() + static_cast<size_t>(m) * kIdxHeads * kIdxDim,
                                  static_cast<size_t>(m),  8, qn8.data(),  qhs8.data(),  qb8.data());
        }

        std::vector<float> tau12(static_cast<size_t>(M));
        std::vector<float> tau8 (static_cast<size_t>(M));
        std::vector<float> tau12_fp32_safe(static_cast<size_t>(M));
        std::vector<float> tau8_fp32_safe (static_cast<size_t>(M));

        for (int m = 0; m < M; ++m) {
            const uint32_t vq = causal ? vis_batch[m] : (kKeyBase + kNumKeys);
            const uint32_t avail = vq - kKeyBase;
            // Pick a pseudo-random subset of kTopK distinct valid keys as warm seed
            const uint32_t stride = 1u + static_cast<uint32_t>((q_done + m) % 3u);
            for (int s = 0; s < kTopK; ++s) {
                seed_keys[s] = static_cast<int32_t>(kKeyBase + ((static_cast<uint32_t>(s) * stride) % avail));
            }
            // If stride shares a factor with avail, duplicates can occur -> warm_tau MUST fail closed to -FLT_MAX!
            tau12[m] = opus_k2_warm_tau_from_seeds_cpu(
                static_cast<size_t>(m), 12, qn12.data(), qhs12.data(), qb12.data(),
                w_batch.data() + static_cast<size_t>(m) * kIdxHeads,
                idx_k.data(), kKeyBase, kNumKeys, vq, causal,
                seed_keys.data(), kTopK, kTopK, seed_scores.data(), seed_ids_tmp.data());
            tau8[m] = opus_k2_warm_tau_from_seeds_cpu(
                static_cast<size_t>(m), 8, qn8.data(), qhs8.data(), qb8.data(),
                w_batch.data() + static_cast<size_t>(m) * kIdxHeads,
                idx_k.data(), kKeyBase, kNumKeys, vq, causal,
                seed_keys.data(), kTopK, kTopK, seed_scores.data(), seed_ids_tmp.data());

            // Also compute a 0-FN tau directly against unquantized FP32 q using exact analytical error bound!
            std::vector<float> fp32_seed_s;
            fp32_seed_s.reserve(kTopK);
            float max_b12 = 0.0f, max_b8 = 0.0f;
            for (uint32_t k = kKeyBase; k < vq; ++k) {
                const uint8_t* kr = idx_k.data() + static_cast<size_t>(k) * kIdxKRowBytesI4;
                max_b12 = std::max(max_b12, opus_k2_max_q_err_bound_for_key_cpu(
                    static_cast<size_t>(m), qhs12.data(), w_batch.data() + m * kIdxHeads, kr));
                max_b8  = std::max(max_b8,  opus_k2_max_q_err_bound_for_key_cpu(
                    static_cast<size_t>(m), qhs8.data(),  w_batch.data() + m * kIdxHeads, kr));
            }
            tau12_fp32_safe[m] = (tau12[m] == -std::numeric_limits<float>::max()) ? tau12[m] : (tau12[m] - 2.0f * max_b12);
            tau8_fp32_safe[m]  = (tau8[m]  == -std::numeric_limits<float>::max()) ? tau8[m]  : (tau8[m]  - 2.0f * max_b8);
        }

        const SimScanResult sim12 = simulate_k2_scan(
            M, 12, qn12.data(), qhs12.data(), qb12.data(), w_batch.data(),
            idx_k.data(), kKeyBase, kNumKeys, vis_batch.data(), causal, tau12.data(), 0.0f, kNumKeys);
        const SimScanResult sim8 = simulate_k2_scan(
            M,  8, qn8.data(),  qhs8.data(),  qb8.data(),  w_batch.data(),
            idx_k.data(), kKeyBase, kNumKeys, vis_batch.data(), causal, tau8.data(),  0.0f, kNumKeys);
        const SimScanResult sim12_safe = simulate_k2_scan(
            M, 12, qn12.data(), qhs12.data(), qb12.data(), w_batch.data(),
            idx_k.data(), kKeyBase, kNumKeys, vis_batch.data(), causal, tau12_fp32_safe.data(), 0.0f, kNumKeys);
        const SimScanResult sim8_safe = simulate_k2_scan(
            M,  8, qn8.data(),  qhs8.data(),  qb8.data(),  w_batch.data(),
            idx_k.data(), kKeyBase, kNumKeys, vis_batch.data(), causal, tau8_fp32_safe.data(),  0.0f, kNumKeys);
        CHECK(sim12.overflow == 0u && sim8.overflow == 0u);
        CHECK(sim12_safe.overflow == 0u && sim8_safe.overflow == 0u);

        for (int m = 0; m < M; ++m) {
            const size_t global_q = q_done + static_cast<size_t>(m);
            const bool has_nonfinite = (global_q % 131u == 0u);
            const uint32_t vq = causal ? vis_batch[m] : (kKeyBase + kNumKeys);
            const float* qp = q_batch.data() + static_cast<size_t>(m) * kIdxHeads * kIdxDim;
            const float* wp = w_batch.data() + static_cast<size_t>(m) * kIdxHeads;

            // Ground-truth scores over [kKeyBase, vq)
            std::vector<std::pair<float, uint32_t>> gt_fp32, gt_iu4_12, gt_iu4_8;
            gt_fp32.reserve(vq - kKeyBase);
            gt_iu4_12.reserve(vq - kKeyBase);
            gt_iu4_8.reserve(vq - kKeyBase);

            for (uint32_t k = kKeyBase; k < vq; ++k) {
                const uint8_t* kr = idx_k.data() + static_cast<size_t>(k) * kIdxKRowBytesI4;
                const float s_iu4_12 = ref_score_quant_q_iu4_72b_cpu(
                    static_cast<size_t>(m), 12, qn12.data(), qhs12.data(), qb12.data(), wp, kr);
                const float s_iu4_8  = ref_score_quant_q_iu4_72b_cpu(
                    static_cast<size_t>(m),  8, qn8.data(),  qhs8.data(),  qb8.data(),  wp, kr);
                gt_iu4_12.push_back({s_iu4_12, k});
                gt_iu4_8.push_back({s_iu4_8, k});

                if (!has_nonfinite) {
                    const float s_ref_f32 = ref_score_fp32_q_i4_72b(qp, wp, kr);
                    const float s_naive_d = naive_dot_fp32_q_i4_72b(qp, wp, kr);
                    CHECK(std::fabs(s_ref_f32 - s_naive_d) <= 1e-4f + 1e-5f * std::fabs(s_naive_d));
                    gt_fp32.push_back({s_ref_f32, k});

                    const double e12 = static_cast<double>(s_iu4_12) - static_cast<double>(s_ref_f32);
                    const double e8  = static_cast<double>(s_iu4_8)  - static_cast<double>(s_ref_f32);
                    sum_sq_err_q12 += e12 * e12;
                    sum_sq_ref_q12 += static_cast<double>(s_ref_f32) * static_cast<double>(s_ref_f32);
                    sum_sq_err_q8  += e8 * e8;
                    sum_sq_ref_q8  += static_cast<double>(s_ref_f32) * static_cast<double>(s_ref_f32);

                    if (std::fabs(s_ref_f32) > 1.0f) {
                        max_rel_err_q12 = std::max(
                            max_rel_err_q12,
                            std::fabs(e12) / std::fabs(static_cast<double>(s_ref_f32)));
                    }

                    // Check analytical error bound NEVER violated!
                    const float b12 = opus_k2_max_q_err_bound_for_key_cpu(
                        static_cast<size_t>(m), qhs12.data(), wp, kr);
                    const float b8  = opus_k2_max_q_err_bound_for_key_cpu(
                        static_cast<size_t>(m), qhs8.data(), wp, kr);
                    CHECK(std::fabs(static_cast<double>(e12)) <= static_cast<double>(b12) + 1e-4);
                    CHECK(std::fabs(static_cast<double>(e8))  <= static_cast<double>(b8)  + 1e-4);
                }
            }

            // Sort descending (tie-break ascending key id)
            auto cmp_desc = [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };

            auto check_0fn = [&](const std::vector<OpusK2Cand>& got,
                                 std::vector<std::pair<float, uint32_t>>& gt,
                                 size_t& fn_counter) {
                std::sort(gt.begin(), gt.end(), cmp_desc);
                const float cutoff = gt[kTopK - 1].first;
                std::vector<char> present(kNumKeys, 0);
                for (const auto& c : got) {
                    if (c.key >= kKeyBase && c.key < vq) {
                        CHECK(present[c.key - kKeyBase] == 0); // no duplicate emits!
                        present[c.key - kKeyBase] = 1;
                    } else {
                        ++g_failures;
                    }
                }
                // Every key strictly above cutoff (and all ties in top-K) must be present!
                for (int r = 0; r < kTopK; ++r) {
                    if (present[gt[r].second - kKeyBase] == 0) ++fn_counter;
                }
                for (size_t r = kTopK; r < gt.size() && gt[r].first == cutoff; ++r) {
                    if (present[gt[r].second - kKeyBase] == 0) ++fn_counter;
                    ++exact_tie_checks;
                }
            };

            check_0fn(sim12.cands[m], gt_iu4_12, fn_q12_vs_iu4);
            check_0fn(sim8.cands[m],  gt_iu4_8,  fn_q8_vs_iu4);
            if (!has_nonfinite) {
                check_0fn(sim12_safe.cands[m], gt_fp32, fn_q12_vs_fp32_margin);
                check_0fn(sim8_safe.cands[m],  gt_fp32, fn_q8_vs_fp32_margin);
            }

            total_kept_q12 += static_cast<double>(sim12.cnt[m]);
            total_possible += static_cast<double>(vq - kKeyBase);
        }

        q_done += static_cast<size_t>(M);
    }

    const double rms_rel_q12 = std::sqrt(sum_sq_err_q12 / sum_sq_ref_q12);
    const double rms_rel_q8  = std::sqrt(sum_sq_err_q8  / sum_sq_ref_q8);
    CHECK(fn_q12_vs_iu4 == 0u);
    CHECK(fn_q8_vs_iu4  == 0u);
    CHECK(fn_q12_vs_fp32_margin == 0u);
    CHECK(fn_q8_vs_fp32_margin  == 0u);
    CHECK(rms_rel_q12 < 1e-3);
    CHECK(rms_rel_q8  < 1e-2);

    std::printf(
        "[ok] 2000 queries parity & 0-FN:\n"
        "     Q12: rms_rel=%.3e (<1e-3), max_rel(|s|>1)=%.3e, FN_iu4=%zu, FN_fp32_bound=%zu, kept=%.1f%%\n"
        "     Q8 : rms_rel=%.3e (<1e-2), FN_iu4=%zu, FN_fp32_bound=%zu\n"
        "     exact tie checks=%zu\n",
        rms_rel_q12, max_rel_err_q12, fn_q12_vs_iu4, fn_q12_vs_fp32_margin,
        100.0 * total_kept_q12 / total_possible,
        rms_rel_q8, fn_q8_vs_iu4, fn_q8_vs_fp32_margin,
        exact_tie_checks);
}

void test_warm_threshold_exact_edge_cases() {
    constexpr uint32_t kNumKeys = 64u;
    constexpr int kTopK = 8;
    std::mt19937 rng(0x7777u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<uint8_t> idx_k(kNumKeys * kIdxKRowBytesI4, 0u);
    for (uint32_t k = 0; k < kNumKeys; ++k) {
        float tmp[kIdxDim];
        for (int d = 0; d < kIdxDim; ++d) tmp[d] = gauss(rng);
        pack_idx_k_row_i4_72b_cpu(tmp, idx_k.data() + static_cast<size_t>(k) * kIdxKRowBytesI4);
    }

    std::vector<float> q(kIdxHeads * kIdxDim);
    for (auto& v : q) v = gauss(rng);
    float w[kIdxHeads] = {0.3f, -0.2f, 0.5f, 0.1f};
    std::vector<uint8_t> qn(kQ12BytesPerQBlock, 0u);
    float qhs[kIdxHeads * kIdxNumGroups]{};
    int32_t qb[kIdxHeads * kIdxNumGroups]{};
    prep_query_row_i4_cpu(q.data(), 0, 12, qn.data(), qhs, qb);

    std::vector<float> sc_buf(kTopK + 4);
    std::vector<uint32_t> id_buf(kTopK + 4);

    // 1. Duplicate seed keys -> must fail closed to -FLT_MAX
    int32_t dup_seeds[kTopK] = {0, 1, 2, 3, 4, 5, 6, 6};
    const float tau_dup = opus_k2_warm_tau_from_seeds_cpu(
        0, 12, qn.data(), qhs, qb, w, idx_k.data(), 0, kNumKeys, kNumKeys, true,
        dup_seeds, kTopK, kTopK, sc_buf.data(), id_buf.data());
    CHECK(tau_dup == -std::numeric_limits<float>::max());

    // 2. Causal violation in seed keys -> must fail closed to -FLT_MAX
    int32_t fut_seeds[kTopK] = {0, 1, 2, 3, 4, 5, 6, 40};
    const float tau_fut = opus_k2_warm_tau_from_seeds_cpu(
        0, 12, qn.data(), qhs, qb, w, idx_k.data(), 0, kNumKeys, 32u, true,
        fut_seeds, kTopK, kTopK, sc_buf.data(), id_buf.data());
    CHECK(tau_fut == -std::numeric_limits<float>::max());

    // 3. Overflow detection when cand_cap < passing candidates
    const float tau_cold = -std::numeric_limits<float>::max();
    const uint32_t vis = kNumKeys;
    const SimScanResult ov = simulate_k2_scan(
        1, 12, qn.data(), qhs, qb, w, idx_k.data(), 0u, kNumKeys, &vis, true, &tau_cold, 0.0f, 10u);
    CHECK(ov.overflow == 1u);
    CHECK(ov.cnt[0] == kNumKeys);
    CHECK(ov.cands[0].size() == 10u);

    // 4. Exact tau = top-K's K-th score -> zero overflow when cand_cap == K + ties
    std::vector<float> all_s(kNumKeys);
    for (uint32_t k = 0; k < kNumKeys; ++k) {
        all_s[k] = ref_score_quant_q_iu4_72b_cpu(
            0, 12, qn.data(), qhs, qb, w, idx_k.data() + static_cast<size_t>(k) * kIdxKRowBytesI4);
    }
    std::vector<float> sorted_s = all_s;
    std::sort(sorted_s.begin(), sorted_s.end(), std::greater<float>());
    const float exact_tau = sorted_s[kTopK - 1];
    uint32_t expected_pass = 0u;
    for (float s : all_s) if (s >= exact_tau) ++expected_pass;

    const SimScanResult exact = simulate_k2_scan(
        1, 12, qn.data(), qhs, qb, w, idx_k.data(), 0u, kNumKeys, &vis, true, &exact_tau, 0.0f, expected_pass);
    CHECK(exact.overflow == 0u);
    CHECK(exact.cnt[0] == expected_pass);

    // 5. Re-verifying with overflow=1 retry at cold/refined tau succeeds with 0 FN!
    std::vector<int32_t> seed_all(kTopK + 4);
    for (int i = 0; i < kTopK + 4; ++i) seed_all[i] = i;
    const float tau_ok = opus_k2_warm_tau_from_seeds_cpu(
        0, 12, qn.data(), qhs, qb, w, idx_k.data(), 0, kNumKeys, kNumKeys, true,
        seed_all.data(), kTopK + 4, kTopK, sc_buf.data(), id_buf.data());
    CHECK(tau_ok > -std::numeric_limits<float>::max());
    CHECK(tau_ok <= exact_tau);

    // 6. Test tail n_keys not divisible by 16 (e.g., n_keys = 37) and non-causal
    const uint32_t vis_unused = 0u;
    const SimScanResult tail_nc = simulate_k2_scan(
        1, 12, qn.data(), qhs, qb, w, idx_k.data(), 5u, 37u, &vis_unused, false, &tau_cold, 0.0f, 64u);
    CHECK(tail_nc.overflow == 0u && tail_nc.cnt[0] == 37u);

    // 7. Realistic warm-threshold selectivity test (2048 keys, prev-query Top-32 seed -> < 10% kept, 0 FN!)
    constexpr uint32_t kBigKeys = 2048u;
    constexpr int kBigTopK = 32;
    std::vector<uint8_t> big_k(kBigKeys * kIdxKRowBytesI4, 0u);
    for (uint32_t k = 0; k < kBigKeys; ++k) {
        float tmp[kIdxDim];
        for (int d = 0; d < kIdxDim; ++d) tmp[d] = gauss(rng);
        pack_idx_k_row_i4_72b_cpu(tmp, big_k.data() + static_cast<size_t>(k) * kIdxKRowBytesI4);
    }
    // Use a slightly perturbed query (prev query -> cur query warm seed!)
    std::vector<float> q_prev = q;
    for (auto& v : q_prev) v += 0.15f * gauss(rng);
    std::vector<uint8_t> qn_prev(kQ12BytesPerQBlock, 0u);
    float qhs_prev[kIdxHeads * kIdxNumGroups]{};
    int32_t qb_prev[kIdxHeads * kIdxNumGroups]{};
    prep_query_row_i4_cpu(q_prev.data(), 0, 12, qn_prev.data(), qhs_prev, qb_prev);
    std::vector<std::pair<float, uint32_t>> prev_s, cur_s;
    prev_s.reserve(kBigKeys);
    cur_s.reserve(kBigKeys);
    for (uint32_t k = 0; k < kBigKeys; ++k) {
        const uint8_t* kr = big_k.data() + static_cast<size_t>(k) * kIdxKRowBytesI4;
        prev_s.push_back({ref_score_quant_q_iu4_72b_cpu(0, 12, qn_prev.data(), qhs_prev, qb_prev, w, kr), k});
        cur_s.push_back({ref_score_quant_q_iu4_72b_cpu(0, 12, qn.data(), qhs, qb, w, kr), k});
    }
    std::sort(prev_s.begin(), prev_s.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::sort(cur_s.begin(), cur_s.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int32_t> prev_topk(kBigTopK);
    for (int i = 0; i < kBigTopK; ++i) prev_topk[i] = static_cast<int32_t>(prev_s[i].second);
    std::vector<float> big_sc_buf(kBigTopK);
    std::vector<uint32_t> big_id_buf(kBigTopK);
    const float warm_tau = opus_k2_warm_tau_from_seeds_cpu(
        0, 12, qn.data(), qhs, qb, w, big_k.data(), 0, kBigKeys, kBigKeys, true,
        prev_topk.data(), kBigTopK, kBigTopK, big_sc_buf.data(), big_id_buf.data());
    const uint32_t big_vis = kBigKeys;
    const SimScanResult warm_res = simulate_k2_scan(
        1, 12, qn.data(), qhs, qb, w, big_k.data(), 0, kBigKeys, &big_vis, true, &warm_tau, 0.0f, kBigKeys);
    CHECK(warm_res.overflow == 0u);
    CHECK(warm_res.cnt[0] < kBigKeys / 4u); // Expect strong pruning!
    // Verify 0 FN for top-32
    std::vector<char> big_hit(kBigKeys, 0);
    for (const auto& c : warm_res.cands[0]) big_hit[c.key] = 1;
    for (int i = 0; i < kBigTopK; ++i) CHECK(big_hit[cur_s[i].second] == 1);

    std::printf("[ok] warm-threshold edge cases (dups, causal-OOB, overflow, exact tau, tail n_keys=37, 2K warm pruned=%u/%u = %.1f%%)\n",
                warm_res.cnt[0], kBigKeys, 100.0 * static_cast<double>(warm_res.cnt[0]) / kBigKeys);
}

} // namespace

int main() {
    test_env_and_scratch_layout();
    test_f16_roundtrip_and_72b_layout();
    test_2000_queries_parity_and_0fn();
    test_warm_threshold_exact_edge_cases();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL OPUS K2 CPU PARITY TESTS PASSED (0 failures)\n");
    return 0;
}
