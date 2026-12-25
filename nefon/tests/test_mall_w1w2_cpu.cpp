// ============================================================================
// test_mall_w1w2_cpu.cpp
// Standalone CPU Verification for W29-10:
//   nefon/include/nemochonk_mall_w1w2_fused.cuh
//
// Verifies:
//   1. Exact a1_rot <= 32.0 MiB MALL-cap invariant across M_wide = 2048, 4096,
//      6144, 8192 (E = 512, top_k = 10) for BOTH uniform and Zipfian skewed
//      expert distributions (including extreme skew where m_e > 4096).
//   2. 0 experts dropped & 100% token conservation across all groups & slices.
//   3. ClampedReLU2 + WHT-128 mathematical parity:
//        - WHT(WHT(x)) == x (involution, rel_err < 1e-6)
//        - ||WHT(x)||_2 == ||x||_2 (Parseval isometry, rel_err < 1e-6)
//        - Wave32 warp-butterfly matches canonical iterative FWHT (rel_err < 1e-6)
//        - Full Core v7 epilogue (WHT->*svh->ClampedReLU2->*suh->WHT) parity
//   4. Exact HBM bytes saved per 1K tokens (binary 1024 and decimal 1000).
// ============================================================================

#include "nemochonk_mall_w1w2_fused.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace mw = hf::nemochonk::mall_w1w2;

namespace {

int g_failures = 0;

void check_cond(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

std::vector<int32_t> make_uniform_counts(int M_wide, int E, int top_k, uint64_t seed) {
    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    const int64_t total_pairs = static_cast<int64_t>(M_wide) * top_k;
    // Balanced near-uniform with light deterministic jitter
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> dist(0, E - 1);
    for (int64_t i = 0; i < total_pairs; ++i) {
        ++counts[static_cast<size_t>(dist(rng))];
    }
    return counts;
}

std::vector<int32_t> make_exact_uniform_counts(int M_wide, int E, int top_k) {
    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    const int64_t total_pairs = static_cast<int64_t>(M_wide) * top_k;
    const int32_t base = static_cast<int32_t>(total_pairs / E);
    const int64_t rem  = total_pairs % E;
    for (int e = 0; e < E; ++e) {
        counts[static_cast<size_t>(e)] = base + (e < rem ? 1 : 0);
    }
    return counts;
}

std::vector<int32_t> make_zipf_counts(int M_wide, int E, int top_k, double alpha, uint64_t seed) {
    std::vector<double> weights(static_cast<size_t>(E), 0.0);
    for (int e = 0; e < E; ++e) {
        weights[static_cast<size_t>(e)] = 1.0 / std::pow(static_cast<double>(e + 1), alpha);
    }
    std::mt19937_64 rng(seed);
    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    const int64_t total_pairs = static_cast<int64_t>(M_wide) * top_k;
    for (int64_t i = 0; i < total_pairs; ++i) {
        ++counts[static_cast<size_t>(dist(rng))];
    }
    return counts;
}

void verify_plan(const char* label, const std::vector<int32_t>& counts, int M_wide, mw::GroupSortMode mode) {
    mw::MallW1W2PlanConfig cfg;
    cfg.sort_mode = mode;
    const mw::MallW1W2Plan plan = mw::plan_mall_w1w2_groups(counts, cfg);

    const int64_t expected_pairs = static_cast<int64_t>(M_wide) * mw::kTopK;
    int64_t recomputed_sum = 0;
    bool all_groups_capped = true;
    std::vector<int32_t> recon_counts(counts.size(), 0);

    for (const auto& g : plan.groups) {
        int32_t g_sum = 0;
        int32_t expected_local = 0;
        for (const auto& es : g.slices) {
            if (es.local_base != expected_local) all_groups_capped = false;
            expected_local += es.count;
            g_sum += es.count;
            recon_counts[static_cast<size_t>(es.expert_id)] += es.count;
        }
        if (g_sum != g.total_pairs) all_groups_capped = false;
        const size_t a1_bytes = static_cast<size_t>(g_sum) * static_cast<size_t>(mw::kFF) * mw::kFp16Bytes;
        if (a1_bytes > mw::kA1RotCapBytes) all_groups_capped = false;
        recomputed_sum += g_sum;
    }

    bool exact_per_expert = true;
    for (size_t e = 0; e < counts.size(); ++e) {
        if (recon_counts[e] != counts[e]) {
            exact_per_expert = false;
            break;
        }
    }

    int32_t max_me = 0;
    for (int32_t c : counts) max_me = std::max(max_me, c);

    std::printf(
        "%-26s M=%4d mode=%-4s | G=%2zu | max_me=%5d splits=%d | a1_max=%.2f MiB (%.1f%% MALL) a1_avg=%.2f MiB | pin_max=%.2f MiB | pad dual=%.2f%% vs u64=%.2f%%\n",
        label,
        M_wide,
        mode == mw::GroupSortMode::ByExpertId ? "id" : "desc",
        plan.groups.size(),
        max_me,
        plan.split_expert_chunks,
        static_cast<double>(plan.max_a1_rot_bytes) / static_cast<double>(1ULL << 20),
        plan.max_mall_fraction * 100.0,
        plan.avg_a1_rot_mib,
        static_cast<double>(plan.max_pinned_bytes) / static_cast<double>(1ULL << 20),
        plan.padding_waste_dual_pct,
        plan.padding_waste_u64_pct);

    check_cond(plan.cap_satisfied, "plan.cap_satisfied");
    check_cond(all_groups_capped, "every group a1_rot <= 32.0 MiB and local_base contiguous");
    check_cond(plan.max_a1_rot_bytes <= mw::kA1RotCapBytes, "max_a1_rot_bytes <= 32 MiB");
    check_cond(plan.max_pinned_bytes <= (44ULL << 20), "max_pinned_bytes <= 44 MiB (<46% MALL)");
    check_cond(plan.experts_dropped == 0, "0 experts dropped");
    check_cond(plan.total_input_pairs == expected_pairs, "total_input_pairs == M_wide * top_k");
    check_cond(plan.total_planned_pairs == expected_pairs, "total_planned_pairs == M_wide * top_k");
    check_cond(recomputed_sum == expected_pairs, "recomputed pair sum == M_wide * top_k");
    check_cond(exact_per_expert, "per-expert token count exactly conserved");
}

void test_wht_and_relu2_parity() {
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> dist(0.0f, 8.0f);

    // 1. ClampedReLU2 edge cases & formula parity
    {
        const float xs[] = {-100.0f, -1.0f, -0.0f, 0.0f, 1.0f, 8.0f, 16.0f, 32.0f, 1000.0f};
        for (float x : xs) {
            const float got = mw::clamped_relu2_f32(x, 16.0f);
            const float r = std::max(0.0f, x);
            const float t = 16.0f * std::tanh(r / 16.0f);
            const float ref = t * t;
            check_cond(got == ref, "ClampedReLU2 exact formula match");
            check_cond(got >= 0.0f && got <= 256.0f, "ClampedReLU2 bounded in [0, 256]");
        }
        check_cond(mw::clamped_relu2_f32(-5.0f, 16.0f) == 0.0f, "ClampedReLU2 negative == 0");
        check_cond(mw::clamped_relu2_f32(1000.0f, 16.0f) == 256.0f, "ClampedReLU2 saturates at 256");
    }

    // 2. WHT(WHT(x)) == x involution + Parseval energy + warp-butterfly equivalence
    double max_inv_rel = 0.0;
    double max_norm_rel = 0.0;
    double max_warp_rel = 0.0;
    for (int trial = 0; trial < 256; ++trial) {
        float x[mw::kWhtBlock], y[mw::kWhtBlock], z[mw::kWhtBlock], w[mw::kWhtBlock];
        double energy_x = 0.0, energy_y = 0.0;
        for (int i = 0; i < mw::kWhtBlock; ++i) {
            x[i] = dist(rng);
            y[i] = x[i];
            w[i] = x[i];
            energy_x += static_cast<double>(x[i]) * x[i];
        }
        mw::wht128_f32_inplace(y);
        mw::wht128_warp_sim_f32(w);
        for (int i = 0; i < mw::kWhtBlock; ++i) {
            z[i] = y[i];
            energy_y += static_cast<double>(y[i]) * y[i];
        }
        mw::wht128_f32_inplace(z);

        const double norm_x = std::sqrt(energy_x);
        const double norm_y = std::sqrt(energy_y);
        max_norm_rel = std::max(max_norm_rel, std::abs(norm_y - norm_x) / std::max(norm_x, 1e-12));

        double err_inv2 = 0.0;
        double err_warp2 = 0.0;
        for (int i = 0; i < mw::kWhtBlock; ++i) {
            const double di = static_cast<double>(z[i]) - static_cast<double>(x[i]);
            const double dw = static_cast<double>(w[i]) - static_cast<double>(y[i]);
            err_inv2 += di * di;
            err_warp2 += dw * dw;
        }
        max_inv_rel  = std::max(max_inv_rel, std::sqrt(err_inv2) / std::max(norm_x, 1e-12));
        max_warp_rel = std::max(max_warp_rel, std::sqrt(err_warp2) / std::max(norm_y, 1e-12));
    }

    // 3. Full epilogue CPU reference: canonical vs warp-butterfly across FF=4096 rows
    constexpr int kRows = 16;
    std::vector<float> w1_out(static_cast<size_t>(kRows) * mw::kFF);
    std::vector<float> svh(mw::kFF), suh(mw::kFF);
    std::vector<float> out_canon(w1_out.size()), out_warp(w1_out.size());
    std::vector<float> ep_canon(w1_out.size()), ep_warp(w1_out.size());
    std::uniform_real_distribution<float> sdist(0.5f, 1.5f);
    for (float& v : w1_out) v = dist(rng);
    for (float& v : svh) v = sdist(rng);
    for (float& v : suh) v = sdist(rng);

    mw::ref_clamped_relu2_wht128_cpu(w1_out.data(), out_canon.data(), kRows, mw::kFF, 16.0f, suh.data(), false);
    mw::ref_clamped_relu2_wht128_cpu(w1_out.data(), out_warp.data(),  kRows, mw::kFF, 16.0f, suh.data(), true);
    mw::ref_full_exl3_w1_epilogue_cpu(w1_out.data(), svh.data(), suh.data(), ep_canon.data(), kRows, mw::kFF, 16.0f, false);
    mw::ref_full_exl3_w1_epilogue_cpu(w1_out.data(), svh.data(), suh.data(), ep_warp.data(),  kRows, mw::kFF, 16.0f, true);

    double ep_num = 0.0, ep_den = 0.0;
    double full_num = 0.0, full_den = 0.0;
    for (size_t i = 0; i < w1_out.size(); ++i) {
        const double d1 = static_cast<double>(out_warp[i]) - static_cast<double>(out_canon[i]);
        ep_num += d1 * d1;
        ep_den += static_cast<double>(out_canon[i]) * out_canon[i];
        const double d2 = static_cast<double>(ep_warp[i]) - static_cast<double>(ep_canon[i]);
        full_num += d2 * d2;
        full_den += static_cast<double>(ep_canon[i]) * ep_canon[i];
    }
    const double ep_rel   = std::sqrt(ep_num / std::max(ep_den, 1e-12));
    const double full_rel = std::sqrt(full_num / std::max(full_den, 1e-12));

    std::printf(
        "\n[MATH] WHT(WHT(x))==x max_rel=%.3e | Parseval max_rel=%.3e | warp_vs_canon=%.3e | epilogue_rel=%.3e | full_exl3_ep_rel=%.3e\n",
        max_inv_rel, max_norm_rel, max_warp_rel, ep_rel, full_rel);

    check_cond(max_inv_rel  < 1e-6, "WHT involution rel_err < 1e-6");
    check_cond(max_norm_rel < 1e-6, "WHT Parseval norm rel_err < 1e-6");
    check_cond(max_warp_rel < 1e-6, "WHT warp butterfly vs canonical rel_err < 1e-6");
    check_cond(ep_rel       < 1e-6, "Fused ClampedReLU2+WHT128 epilogue rel_err < 1e-6");
    check_cond(full_rel     < 1e-6, "Full EXL3 W1 epilogue rel_err < 1e-6");
}

void print_hbm_savings() {
    const auto r_bin28 = mw::compute_hbm_savings_per_1k(1024, 28);
    const auto r_bin40 = mw::compute_hbm_savings_per_1k(1024, 40);
    const auto r_dec28 = mw::compute_hbm_savings_per_1k(1000, 28);
    const auto r_dec40 = mw::compute_hbm_savings_per_1k(1000, 40);

    std::printf("\n[HBM SAVINGS - a1_rot R/W Eliminated by <=32 MiB MALL Pinning]\n");
    std::printf("  Per 1024 tok (binary 1K) : %.2f MiB/layer | 28L: %.2f GiB (%.2f ms @750 GB/s, %.2f ms @960 GB/s) | 40L: %.2f GiB (%.2f ms @750 GB/s)\n",
                r_bin28.a1_rot_mib_per_layer,
                r_bin28.a1_rot_gib_total, r_bin28.est_ms_saved_at_750gbs, r_bin28.est_ms_saved_at_960gbs,
                r_bin40.a1_rot_gib_total, r_bin40.est_ms_saved_at_750gbs);
    std::printf("  Per 1000 tok (decimal 1K): %.2f MiB/layer | 28L: %.2f GiB (%.2f ms @750 GB/s, %.2f ms @960 GB/s) | 40L: %.2f GiB (%.2f ms @750 GB/s)\n",
                r_dec28.a1_rot_mib_per_layer,
                r_dec28.a1_rot_gib_total, r_dec28.est_ms_saved_at_750gbs, r_dec28.est_ms_saved_at_960gbs,
                r_dec40.a1_rot_gib_total, r_dec40.est_ms_saved_at_750gbs);
    std::printf("  Core v7 per-expert payload: W1=%.2f MiB (2.0 bpw) + W2=%.4f MiB (1.5 bpw) = %.4f MiB\n",
                static_cast<double>(mw::kW1WeightBytesPerExpert) / static_cast<double>(1ULL << 20),
                static_cast<double>(mw::kW2WeightBytesPerExpert) / static_cast<double>(1ULL << 20),
                static_cast<double>(mw::kTotalWeightBytesPerExpert) / static_cast<double>(1ULL << 20));
    std::printf("  Baseline EXL3_PF_MAX_GRP_PAIRS=%d (a1_rot=%.2f MiB) -> MALL-pinned cap=%d (a1_rot=%.2f MiB, 33.3%% of 96 MiB MALL)\n",
                mw::kBaselineGroupPairs,
                static_cast<double>(mw::kBaselineGroupPairs) * mw::kFF * mw::kFp16Bytes / static_cast<double>(1ULL << 20),
                mw::kMaxGroupPairs,
                static_cast<double>(mw::kA1RotCapBytes) / static_cast<double>(1ULL << 20));
    std::printf("  DS-Web-1 #4 Single-Buffer LDS tile: %dx%dx%d (padK=%d) = %zu B (%.1f KiB)\n",
                mw::kSingleBufTileM, mw::kSingleBufTileN, mw::kSingleBufTileK, mw::kSingleBufLdsPadK,
                mw::kSingleBufLdsBytes, static_cast<double>(mw::kSingleBufLdsBytes) / 1024.0);

    check_cond(r_bin28.a1_rot_rw_bytes_per_layer == 167772160ULL, "1024 tok a1_rot R/W == 160 MiB/layer");
    check_cond(r_dec28.a1_rot_rw_bytes_per_layer == 163840000ULL, "1000 tok a1_rot R/W == 156.25 MiB/layer");
}

} // namespace

int main() {
    std::printf("=== W29-10 MALL-Pinned Fused W1->ClampedReLU2->WHT128->W2 CPU Test ===\n\n");

    const int m_list[] = {2048, 4096, 6144, 8192};
    for (int M : m_list) {
        const auto exact_u = make_exact_uniform_counts(M, mw::kNumExperts, mw::kTopK);
        const auto rand_u  = make_uniform_counts(M, mw::kNumExperts, mw::kTopK, 0xA11CE000ULL + M);
        const auto zipf_08 = make_zipf_counts(M, mw::kNumExperts, mw::kTopK, 0.8, 0xBEEF0000ULL + M);
        const auto zipf_12 = make_zipf_counts(M, mw::kNumExperts, mw::kTopK, 1.2, 0xCAFE0000ULL + M);
        const auto zipf_18 = make_zipf_counts(M, mw::kNumExperts, mw::kTopK, 1.8, 0xDEAD0000ULL + M);

        verify_plan("exact_uniform", exact_u, M, mw::GroupSortMode::ByExpertId);
        verify_plan("rand_uniform",  rand_u,  M, mw::GroupSortMode::ByExpertId);
        verify_plan("zipf_a0.8",     zipf_08, M, mw::GroupSortMode::ByExpertId);
        verify_plan("zipf_a1.2",     zipf_12, M, mw::GroupSortMode::ByExpertId);
        verify_plan("zipf_a1.2_ffd", zipf_12, M, mw::GroupSortMode::ByCountDesc);
        verify_plan("zipf_a1.8_ext", zipf_18, M, mw::GroupSortMode::ByCountDesc);
    }

    test_wht_and_relu2_parity();
    print_hbm_savings();

    if (g_failures != 0) {
        std::fprintf(stderr, "\n[FAILED] %d checks failed.\n", g_failures);
        return 1;
    }
    std::printf("\n[PASS] All W29-10 CPU checks passed (0 failures).\n");
    return 0;
}
