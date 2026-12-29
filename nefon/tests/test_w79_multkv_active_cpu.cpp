// Wave-79 Active Multiplicity KV (Opus #19 Invention 5B) — exhaustive pure-CPU test suite.
// Zero GPU calls; compiles with:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I/home/hornung/AI/MegaSlot/nefon/include
//       /home/hornung/AI/MegaSlot/nefon/tests/test_w79_multkv_active_cpu.cpp -o /tmp/test_w79_multkv && /tmp/test_w79_multkv

#include "nemochonk_multkv_active.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

using namespace hf::nemochonk::multkv_active;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << msg << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

double rel_l2(const std::vector<float>& ref, const std::vector<float>& got) {
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        diff_sq += d * d;
        ref_sq  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

std::vector<float> ref_attention_full(
    const std::vector<float>& q,
    const std::vector<std::vector<float>>& keys,
    const std::vector<std::vector<float>>& vals,
    float scale)
{
    const size_t n = keys.size();
    const size_t d = q.size();
    std::vector<double> logits(n);
    double max_l = -std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < n; ++j) {
        double dot = 0.0;
        for (size_t i = 0; i < d; ++i) {
            dot += static_cast<double>(q[i]) * static_cast<double>(keys[j][i]);
        }
        logits[j] = dot * static_cast<double>(scale);
        max_l = std::max(max_l, logits[j]);
    }
    std::vector<double> acc(d, 0.0);
    double denom = 0.0;
    for (size_t j = 0; j < n; ++j) {
        const double w = std::exp(logits[j] - max_l);
        denom += w;
        for (size_t i = 0; i < d; ++i) {
            acc[i] += w * static_cast<double>(vals[j][i]);
        }
    }
    std::vector<float> out(d);
    for (size_t i = 0; i < d; ++i) out[i] = static_cast<float>(acc[i] / denom);
    return out;
}

std::vector<float> rand_vec(std::mt19937& rng, size_t dim, float stddev = 1.0f) {
    std::normal_distribution<float> nd(0.0f, stddev);
    std::vector<float> v(dim);
    for (auto& x : v) x = nd(rng);
    return v;
}

// ---------------------------------------------------------------------------
// 1. Exactness of 1 KiB logf(m) and log2f(m) LUTs [0..255] (<= 1 ULP, 0 ULP check)
// ---------------------------------------------------------------------------
void test_log_luts() {
    CHECK(sizeof(kLogMultLut) == 1024u);
    CHECK(sizeof(kLog2MultLut) == 1024u);
    CHECK(std::isinf(kLogMultLut[0]) && kLogMultLut[0] < 0.0f);
    CHECK(kLogMultLut[1] == 0.0f);
    CHECK(std::isinf(kLog2MultLut[0]) && kLog2MultLut[0] < 0.0f);
    CHECK(kLog2MultLut[1] == 0.0f);

    uint32_t max_ulp_ln = 0u, max_ulp_log2 = 0u;
    for (uint32_t m = 1u; m < 256u; ++m) {
        const float got_ln  = kLogMultLut[static_cast<uint8_t>(m)];
        const float ref_ln  = std::log(static_cast<float>(m));
        const uint32_t u_ln = std::abs(static_cast<int64_t>(std::bit_cast<uint32_t>(got_ln)) -
                                       static_cast<int64_t>(std::bit_cast<uint32_t>(ref_ln)));
        max_ulp_ln = std::max(max_ulp_ln, u_ln);

        const float got_l2  = kLog2MultLut[static_cast<uint8_t>(m)];
        const float ref_l2  = std::log2(static_cast<float>(m));
        const uint32_t u_l2 = std::abs(static_cast<int64_t>(std::bit_cast<uint32_t>(got_l2)) -
                                       static_cast<int64_t>(std::bit_cast<uint32_t>(ref_l2)));
        max_ulp_log2 = std::max(max_ulp_log2, u_l2);
    }
    CHECK(max_ulp_ln == 0u);
    CHECK(max_ulp_log2 == 0u);
    // Above 255 falls back to logf cleanly.
    CHECK(std::fabs(multkv_log_bias_u16(300u, kLogMultLut.data) - std::log(300.0f)) < 1e-6f);
    CHECK(multkv_apply_logit_bias_u8(1.5f, 0u, kLogMultLut.data) < -1e29f);
    CHECK(multkv_apply_logit_bias_u8(1.5f, 1u, kLogMultLut.data) == 1.5f);
    std::cout << "[PASS] test_log_luts (size=1024B, max_ulp_ln=" << max_ulp_ln
              << ", max_ulp_log2=" << max_ulp_log2 << ")\n";
}

// ---------------------------------------------------------------------------
// 2. Exact mathematical equivalence when K_t == K_s && V_t == V_s (merge_exact)
// ---------------------------------------------------------------------------
void test_exact_duplicate_equivalence() {
    std::mt19937 rng(42);
    constexpr size_t D = 64u;
    constexpr size_t U = 48u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    ActiveMultKvConfig cfg;
    cfg.n_layers = 1u;
    cfg.k_dim = D;
    cfg.v_dim = D;
    cfg.min_match_len = 16u;
    cfg.dist_threshold = 0.5f;
    cfg.mean_domain = MeanDomain::Fp32;
    ActiveMultKvTable<uint8_t> tab(cfg);

    std::vector<std::vector<float>> full_k, full_v;
    for (size_t i = 0; i < U; ++i) {
        auto k = rand_vec(rng, D);
        auto v = rand_vec(rng, D);
        full_k.push_back(k);
        full_v.push_back(v);
        ActiveCommitInput in;
        in.match_len = 0;
        in.k_t = k.data();
        in.v_t = v.data();
        in.k_var_scalar = 64.0f;
        in.v_var_scalar = 64.0f;
        auto r = tab.commit_token(in);
        CHECK(r.action == CommitAction::AppendedNew);
    }

    // Duplicate several spans 1..15 times (including exact K_t == K_s && V_t == V_s).
    for (size_t rep = 0; rep < 5; ++rep) {
        for (size_t i = 0; i < 24; ++i) {
            full_k.push_back(full_k[i]);
            full_v.push_back(full_v[i]);
            ActiveCommitInput in;
            in.match_len = 16;
            in.candidate_pos = i;
            in.candidate_is_phys = false;
            in.k_t = full_k[i].data();
            in.v_t = full_v[i].data();
            in.k_var_scalar = 64.0f;
            in.v_var_scalar = 64.0f;
            auto r = tab.commit_token(in);
            CHECK(r.action == CommitAction::MergedIntoSlot);
            CHECK(r.phys_slot == i);
            CHECK(r.mean_updated == false);  // bit-exact duplicate skipped mutation!
            CHECK(r.new_mult == static_cast<uint16_t>(rep + 2u));
        }
    }

    CHECK(tab.logical_len() == U + 5u * 24u);
    CHECK(tab.phys_len() == U);

    double worst_abs = 0.0;
    double worst_exp2_abs = 0.0;
    for (int qi = 0; qi < 16; ++qi) {
        auto q = rand_vec(rng, D);
        auto ref = ref_attention_full(q, full_k, full_v, scale);
        std::vector<float> got(D), got2(D);
        CHECK(tab.compute_layer_attention(0u, q.data(), scale, got.data(), false));
        CHECK(tab.compute_layer_attention(0u, q.data(), scale, got2.data(), true));
        worst_abs      = std::max(worst_abs, max_abs_diff(ref, got));
        worst_exp2_abs = std::max(worst_exp2_abs, max_abs_diff(ref, got2));
    }
    CHECK(worst_abs < 1e-6);
    CHECK(worst_exp2_abs < 1e-6);
    std::cout << "[PASS] test_exact_duplicate_equivalence (phys=" << tab.phys_len()
              << "/" << tab.logical_len() << ", max_abs_ln=" << worst_abs
              << ", max_abs_log2=" << worst_exp2_abs << ")\n";
}

// ---------------------------------------------------------------------------
// 3. Second-order error bound when dist < 0.5 (mean_merge_second_order) + K4V2
// ---------------------------------------------------------------------------
void test_second_order_mean_merge_error() {
    std::mt19937 rng(123);
    constexpr size_t D = 256u;
    constexpr size_t N_BASE = 80u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<std::vector<float>> base_k, base_v;
    std::vector<float> flat_k, flat_v;
    for (size_t i = 0; i < N_BASE; ++i) {
        auto k = rand_vec(rng, D, 1.0f);
        auto v = rand_vec(rng, D, 1.0f);
        base_k.push_back(k);
        base_v.push_back(v);
        flat_k.insert(flat_k.end(), k.begin(), k.end());
        flat_v.insert(flat_v.end(), v.begin(), v.end());
    }
    const float k_var = compute_spread_var(flat_k.data(), N_BASE, D);
    const float v_var = compute_spread_var(flat_v.data(), N_BASE, D);
    CHECK(k_var > 200.0f && v_var > 200.0f);

    // FP32 domain test with controlled perturbation giving normalized dist_sq ~ 0.15..0.45 (< 0.5)
    ActiveMultKvConfig cfg_fp;
    cfg_fp.n_layers = 1u;
    cfg_fp.k_dim = D;
    cfg_fp.v_dim = D;
    cfg_fp.dist_threshold = 0.5f;
    cfg_fp.max_mean_update_copies = 4u;
    cfg_fp.mean_domain = MeanDomain::Fp32;
    ActiveMultKvTable<uint8_t> tab_fp(cfg_fp);

    // K4V2 domain test (requantized canonical rows with max_mean_update_copies=4)
    ActiveMultKvConfig cfg_q = cfg_fp;
    cfg_q.mean_domain = MeanDomain::K4V2Requant;
    ActiveMultKvTable<uint8_t> tab_q(cfg_q);

    std::vector<std::vector<float>> full_k = base_k, full_v = base_v;
    std::vector<std::vector<float>> k4v2_unmerged_k, k4v2_unmerged_v;

    for (size_t i = 0; i < N_BASE; ++i) {
        ActiveCommitInput in;
        in.match_len = 0;
        in.k_t = base_k[i].data();
        in.v_t = base_v[i].data();
        in.k_var_scalar = k_var;
        in.v_var_scalar = v_var;
        CHECK(tab_fp.commit_token(in).action == CommitAction::AppendedNew);
        CHECK(tab_q.commit_token(in).action == CommitAction::AppendedNew);

        uint8_t row[kEdenK4V2RowStrideBytes];
        EdenK4V2Codec::pack_rotated_d256(base_k[i].data(), base_v[i].data(), row);
        std::vector<float> uk(D), uv(D);
        EdenK4V2Codec::unpack_rotated_d256(row, uk.data(), uv.data());
        k4v2_unmerged_k.push_back(uk);
        k4v2_unmerged_v.push_back(uv);
    }

    // Also compare against frozen K4V2 (max_mean_update_copies=1) to verify running mean
    // strictly beats keep-first even inside K4V2 requantized storage.
    ActiveMultKvConfig cfg_fz = cfg_q;
    cfg_fz.max_mean_update_copies = 1u;
    ActiveMultKvTable<uint8_t> tab_fz(cfg_fz);
    for (size_t i = 0; i < N_BASE; ++i) {
        ActiveCommitInput in;
        in.k_t = base_k[i].data();
        in.v_t = base_v[i].data();
        in.k_var_scalar = k_var;
        in.v_var_scalar = v_var;
        tab_fz.commit_token(in);
    }

    // Add 3 perturbed copies of the first 60 slots (sigma_eps = 0.28 => E[dist_sq] ~ 0.16 < 0.5).
    size_t merged_fp = 0u, merged_q = 0u;
    for (int copy = 0; copy < 3; ++copy) {
        for (size_t i = 0; i < 60u; ++i) {
            auto dk = rand_vec(rng, D, 0.28f);
            auto dv = rand_vec(rng, D, 0.28f);
            std::vector<float> kt(D), vt(D);
            for (size_t d = 0; d < D; ++d) {
                kt[d] = base_k[i][d] + dk[d];
                vt[d] = base_v[i][d] + dv[d];
            }
            full_k.push_back(kt);
            full_v.push_back(vt);

            ActiveCommitInput in;
            in.match_len = 32;
            in.candidate_pos = i;
            in.k_t = kt.data();
            in.v_t = vt.data();
            in.k_var_scalar = k_var;
            in.v_var_scalar = v_var;
            if (tab_fp.commit_token(in).action == CommitAction::MergedIntoSlot) ++merged_fp;
            if (tab_q.commit_token(in).action == CommitAction::MergedIntoSlot) ++merged_q;
            tab_fz.commit_token(in);

            uint8_t row[kEdenK4V2RowStrideBytes];
            EdenK4V2Codec::pack_rotated_d256(kt.data(), vt.data(), row);
            std::vector<float> uk(D), uv(D);
            EdenK4V2Codec::unpack_rotated_d256(row, uk.data(), uv.data());
            k4v2_unmerged_k.push_back(uk);
            k4v2_unmerged_v.push_back(uv);
        }
    }
    CHECK(merged_fp == 180u);
    CHECK(merged_q > 120u);

    // Also add 5th-copy perturbed tokens to verify mean-freeze after copy 4!
    auto dk5 = rand_vec(rng, D, 0.20f);
    auto dv5 = rand_vec(rng, D, 0.20f);
    std::vector<float> kt5(D), vt5(D);
    for (size_t d = 0; d < D; ++d) {
        kt5[d] = base_k[0][d] + dk5[d];
        vt5[d] = base_v[0][d] + dv5[d];
    }
    std::vector<float> k0_before(tab_fp.get_k_fp32(0, 0), tab_fp.get_k_fp32(0, 0) + D);
    ActiveCommitInput in5;
    in5.match_len = 32;
    in5.candidate_pos = 0;
    in5.k_t = kt5.data();
    in5.v_t = vt5.data();
    in5.k_var_scalar = k_var;
    in5.v_var_scalar = v_var;
    auto r5 = tab_fp.commit_token(in5);
    CHECK(r5.action == CommitAction::MergedIntoSlot);
    CHECK(r5.mean_frozen == true && r5.mean_updated == false);
    CHECK(r5.new_mult == 5u);
    CHECK(std::memcmp(k0_before.data(), tab_fp.get_k_fp32(0, 0), D * sizeof(float)) == 0);
    full_k.push_back(kt5);
    full_v.push_back(vt5);

    double sum_err_fp = 0.0, max_err_fp = 0.0;
    double sum_err_q_vs_k4v2 = 0.0, sum_err_fz_vs_k4v2 = 0.0, sum_k4v2_noise = 0.0;
    for (int qi = 0; qi < 24; ++qi) {
        auto q = rand_vec(rng, D, 1.0f);
        auto ref_fp = ref_attention_full(q, full_k, full_v, scale);
        auto ref_q  = ref_attention_full(q, k4v2_unmerged_k, k4v2_unmerged_v, scale);
        std::vector<float> got_fp(D), got_q(D), got_fz(D);
        CHECK(tab_fp.compute_layer_attention(0u, q.data(), scale, got_fp.data()));
        CHECK(tab_q.compute_layer_attention(0u, q.data(), scale, got_q.data()));
        CHECK(tab_fz.compute_layer_attention(0u, q.data(), scale, got_fz.data()));
        const double e = rel_l2(ref_fp, got_fp);
        sum_err_fp += e;
        max_err_fp = std::max(max_err_fp, e);
        sum_err_q_vs_k4v2  += rel_l2(ref_q, got_q);
        sum_err_fz_vs_k4v2 += rel_l2(ref_q, got_fz);
        sum_k4v2_noise     += rel_l2(ref_fp, ref_q);
    }
    const double mean_err_fp = sum_err_fp / 24.0;
    const double mean_err_q  = sum_err_q_vs_k4v2 / 24.0;
    const double mean_err_fz = sum_err_fz_vs_k4v2 / 24.0;
    const double k4v2_noise  = sum_k4v2_noise / 24.0;

    // 1) Opus #19 5B core claim: FP32 mean-merge error (~0.03) is >5x tighter than K4V2 noise (~0.27).
    CHECK(mean_err_fp < 0.05);
    CHECK(mean_err_fp * 5.0 < k4v2_noise);
    // 2) Inside K4V2 requantized storage, running mean strictly beats keep-first (frozen).
    //    (Note: unmerged K4V2 gets 1/sqrt(m) noise averaging across perturbed V2 copies, so
    //     K4V2Requant vs unmerged K4V2 sits near 1x V2 quantization noise ~0.28.)
    CHECK(mean_err_q < mean_err_fz);

    // 3) For exact duplicates in K4V2Requant, error vs unmerged K4V2 is exact 0 (< 1e-6).
    ActiveMultKvTable<uint8_t> tab_q_exact(cfg_q);
    std::vector<std::vector<float>> eq_k, eq_v;
    for (size_t i = 0; i < 20u; ++i) {
        ActiveCommitInput in;
        in.k_t = base_k[i].data();
        in.v_t = base_v[i].data();
        in.k_var_scalar = k_var;
        in.v_var_scalar = v_var;
        tab_q_exact.commit_token(in);
        uint8_t row[kEdenK4V2RowStrideBytes];
        EdenK4V2Codec::pack_rotated_d256(base_k[i].data(), base_v[i].data(), row);
        std::vector<float> uk(D), uv(D);
        EdenK4V2Codec::unpack_rotated_d256(row, uk.data(), uv.data());
        eq_k.push_back(uk);
        eq_v.push_back(uv);
    }
    for (int rep = 0; rep < 3; ++rep) {
        for (size_t i = 0; i < 16u; ++i) {
            ActiveCommitInput in;
            in.match_len = 24;
            in.candidate_pos = i;
            in.k_t = base_k[i].data();
            in.v_t = base_v[i].data();
            in.k_var_scalar = k_var;
            in.v_var_scalar = v_var;
            auto rr = tab_q_exact.commit_token(in);
            CHECK(rr.action == CommitAction::MergedIntoSlot);
            CHECK(rr.mean_updated == false);
            eq_k.push_back(eq_k[i]);
            eq_v.push_back(eq_v[i]);
        }
    }
    auto q_eq = rand_vec(rng, D, 1.0f);
    auto ref_eq = ref_attention_full(q_eq, eq_k, eq_v, scale);
    std::vector<float> got_eq(D);
    CHECK(tab_q_exact.compute_layer_attention(0u, q_eq.data(), scale, got_eq.data()));
    CHECK(max_abs_diff(ref_eq, got_eq) < 1e-6);

    std::cout << "[PASS] test_second_order_mean_merge_error (mean_err_fp=" << mean_err_fp
              << ", ratio_vs_k4v2=" << (k4v2_noise / mean_err_fp) << "x tighter"
              << ", k4v2_mean_err=" << mean_err_q
              << ", k4v2_frozen_err=" << mean_err_fz
              << ", k4v2_quant_noise=" << k4v2_noise
              << ", k4v2_exact_dup_diff=" << max_abs_diff(ref_eq, got_eq) << ")\n";
}

// ---------------------------------------------------------------------------
// 4. 100% lossless undo/rollback across arbitrary truncate_to & spec rejections
// ---------------------------------------------------------------------------
void test_lossless_undo_rollback_and_spec_verify() {
    std::mt19937 rng(777);
    constexpr uint32_t L = 4u;
    constexpr size_t D = 256u;
    constexpr size_t KIDX_D = 32u;

    for (MeanDomain domain : {MeanDomain::Fp32, MeanDomain::K4V2Requant}) {
        ActiveMultKvConfig cfg;
        cfg.n_layers = L;
        cfg.k_dim = D;
        cfg.v_dim = D;
        cfg.kidx_dim = KIDX_D;
        cfg.min_match_len = 16u;
        cfg.dist_threshold = 0.5f;
        cfg.max_mean_update_copies = 4u;
        cfg.mean_domain = domain;
        cfg.joint_policy = JointGroupPolicy::AllLayersPass;
        ActiveMultKvTable<uint8_t> tab(cfg);

        std::vector<PrefixSnapshotBlob<uint8_t>> checkpoints;
        std::vector<std::vector<float>> orig_k, orig_v, orig_i;

        // Commit 180 tokens mixing appends, exact merges, perturbed merges (updating mean & frozen),
        // and recording a full exported snapshot at every step to assert 0-bit exact restore!
        for (uint32_t t = 0u; t < 180u; ++t) {
            std::vector<float> kt(L * D), vt(L * D), it(L * KIDX_D);
            int32_t match_len = 0;
            size_t cand = 0u;

            if (t >= 32u && (t % 3u != 0u)) {
                cand = t % 24u;
                match_len = 20;
                const float eps = (t % 2u == 0u) ? 0.0f : 0.15f;
                for (size_t j = 0; j < L * D; ++j) {
                    std::normal_distribution<float> nd(0.0f, eps);
                    kt[j] = orig_k[cand][j] + (eps > 0.0f ? nd(rng) : 0.0f);
                    vt[j] = orig_v[cand][j] + (eps > 0.0f ? nd(rng) : 0.0f);
                }
                for (size_t j = 0; j < L * KIDX_D; ++j) {
                    std::normal_distribution<float> nd(0.0f, eps);
                    it[j] = orig_i[cand][j] + (eps > 0.0f ? nd(rng) : 0.0f);
                }
            } else {
                kt = rand_vec(rng, L * D, 1.0f);
                vt = rand_vec(rng, L * D, 1.0f);
                it = rand_vec(rng, L * KIDX_D, 1.0f);
            }
            orig_k.push_back(kt);
            orig_v.push_back(vt);
            orig_i.push_back(it);

            ActiveCommitInput in;
            in.match_len = match_len;
            in.candidate_pos = cand;
            in.k_t = kt.data();
            in.v_t = vt.data();
            in.kidx_t = it.data();
            in.k_var_scalar = 256.0f;
            in.v_var_scalar = 256.0f;
            tab.commit_token(in);
            checkpoints.push_back(tab.export_prefix_snapshot());
        }

        auto assert_matches_checkpoint = [&](uint32_t len) {
            const auto& cp = checkpoints[len - 1u];
            CHECK(tab.logical_len() == cp.logical_len);
            CHECK(tab.phys_len() == cp.phys_len);
            const auto cur = tab.export_prefix_snapshot();
            CHECK(cur.content_hash == cp.content_hash);
            CHECK(cur.mult == cp.mult);
            CHECK(cur.logical_to_phys == cp.logical_to_phys);
            CHECK(cur.orig_logical_pos == cp.orig_logical_pos);
            CHECK(cur.k_fp32 == cp.k_fp32);
            CHECK(cur.v_fp32 == cp.v_fp32);
            CHECK(cur.k4v2_rows == cp.k4v2_rows);
            CHECK(cur.kidx_fp32 == cp.kidx_fp32);
        };

        // Speculative verify rejection burst (commit 4 rows, accept 2 -> exact match checkpoint).
        const uint32_t base = tab.logical_len();
        tab.spec_verify_begin();
        for (int s = 0; s < 4; ++s) {
            std::vector<float> kt = orig_k[s % 8u], vt = orig_v[s % 8u], it = orig_i[s % 8u];
            for (float& x : kt) x += 0.05f;
            for (float& x : vt) x += 0.05f;
            ActiveCommitInput in;
            in.match_len = 24;
            in.candidate_pos = s % 8u;
            in.k_t = kt.data();
            in.v_t = vt.data();
            in.kidx_t = it.data();
            in.k_var_scalar = 256.0f;
            in.v_var_scalar = 256.0f;
            tab.commit_token(in);
        }
        CHECK(tab.logical_len() == base + 4u);
        CHECK(tab.spec_verify_abort());
        assert_matches_checkpoint(base);

        // Now accept only 2 draft rows -> rewind to 180? First test partial truncate across checkpoints.
        for (uint32_t target : {160u, 111u, 64u, 33u, 1u}) {
            CHECK(tab.truncate_to(target));
            assert_matches_checkpoint(target);
        }
        CHECK(tab.truncate_to(0u));
        CHECK(tab.logical_len() == 0u && tab.phys_len() == 0u);

        // Draft tokens must ALWAYS be rejected with zero mutation.
        ActiveCommitInput draft;
        draft.is_draft = true;
        draft.k_t = orig_k[0].data();
        draft.v_t = orig_v[0].data();
        draft.kidx_t = orig_i[0].data();
        CHECK(tab.commit_token(draft).action == CommitAction::RejectedDraft);
        CHECK(tab.logical_len() == 0u && tab.phys_len() == 0u);

        // Watermark fail-closed check: cannot truncate below committed watermark.
        ActiveCommitInput ok0;
        ok0.k_t = orig_k[0].data();
        ok0.v_t = orig_v[0].data();
        ok0.kidx_t = orig_i[0].data();
        tab.commit_token(ok0);
        tab.commit_token(ok0);
        CHECK(tab.commit_watermark(1u));
        CHECK(!tab.truncate_to(0u));
        CHECK(tab.logical_len() == 2u);
        CHECK(tab.truncate_to(1u));
        CHECK(tab.logical_len() == 1u);
    }
    std::cout << "[PASS] test_lossless_undo_rollback_and_spec_verify (FP32 + K4V2 0-bit memcmp)\n";
}

// ---------------------------------------------------------------------------
// 5. Prefix-snapshot Copy-on-Write pinning & tamper-proof restore
// ---------------------------------------------------------------------------
void test_prefix_snapshot_cow_pinning() {
    std::mt19937 rng(99);
    constexpr size_t D = 64u;
    ActiveMultKvConfig cfg;
    cfg.n_layers = 2u;
    cfg.k_dim = D;
    cfg.v_dim = D;
    cfg.enforce_cow_on_snapshots = true;
    ActiveMultKvTable<uint8_t> tab(cfg);

    std::vector<std::vector<float>> ks, vs;
    for (size_t i = 0; i < 32u; ++i) {
        ks.push_back(rand_vec(rng, 2u * D));
        vs.push_back(rand_vec(rng, 2u * D));
        ActiveCommitInput in;
        in.k_t = ks[i].data();
        in.v_t = vs[i].data();
        tab.commit_token(in);
    }

    const uint64_t snap_id = tab.capture_prefix_snapshot(/*pin_cow=*/true);
    const auto blob = tab.export_prefix_snapshot();
    CHECK(tab.verify_snapshot_integrity(snap_id));
    CHECK(tab.max_pinned_phys_len() == 32u);

    // Try merging perturbed copies into pinned slots 0..31 -> MUST redirect to fresh slots!
    for (size_t i = 0; i < 32u; ++i) {
        auto k2 = ks[i];
        auto v2 = vs[i];
        k2[0] += 0.01f;
        ActiveCommitInput in;
        in.match_len = 24;
        in.candidate_pos = i;
        in.k_t = k2.data();
        in.v_t = v2.data();
        in.k_var_scalar = 128.0f;
        in.v_var_scalar = 128.0f;
        auto r = tab.commit_token(in);
        CHECK(r.action == CommitAction::AppendedCowPinned);
        CHECK(r.cow_redirect == true);
        CHECK(r.phys_slot >= 32u);
    }
    CHECK(tab.stats().cow_redirect_appends == 32u);
    CHECK(tab.verify_snapshot_integrity(snap_id));
    // Cannot truncate below pinned snapshot boundary.
    CHECK(!tab.truncate_to(16u));
    CHECK(tab.release_prefix_snapshot(snap_id));
    CHECK(tab.max_pinned_phys_len() == 0u);
    CHECK(tab.truncate_to(16u));

    // Tampered snapshot blob must fail closed on restore.
    auto bad_blob = blob;
    bad_blob.k_fp32[0] += 1.0f;
    CHECK(!tab.restore_prefix_snapshot(bad_blob));
    CHECK(tab.logical_len() == 16u);
    // Valid blob restores exactly.
    CHECK(tab.restore_prefix_snapshot(blob));
    CHECK(tab.logical_len() == 32u && tab.phys_len() == 32u);
    std::cout << "[PASS] test_prefix_snapshot_cow_pinning\n";
}

// ---------------------------------------------------------------------------
// 6. uint8_t overflow saturation cap (255 -> Append) & uint16_t support
// ---------------------------------------------------------------------------
void test_overflow_saturation_cap() {
    std::mt19937 rng(2026);
    constexpr size_t D = 32u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    ActiveMultKvConfig cfg;
    cfg.n_layers = 1u;
    cfg.k_dim = D;
    cfg.v_dim = D;
    cfg.max_mult = kMaxMultU8;
    ActiveMultKvTable<uint8_t> tab(cfg);

    auto k0 = rand_vec(rng, D);
    auto v0 = rand_vec(rng, D);
    auto k_other = rand_vec(rng, D);
    auto v_other = rand_vec(rng, D);

    std::vector<std::vector<float>> full_k, full_v;
    ActiveCommitInput init0;
    init0.k_t = k0.data();
    init0.v_t = v0.data();
    tab.commit_token(init0);
    full_k.push_back(k0);
    full_v.push_back(v0);

    ActiveCommitInput init1;
    init1.k_t = k_other.data();
    init1.v_t = v_other.data();
    tab.commit_token(init1);
    full_k.push_back(k_other);
    full_v.push_back(v_other);

    // Repeat token 0 an additional 520 times (521 total copies > 2 * 255).
    for (int i = 0; i < 520; ++i) {
        ActiveCommitInput in;
        in.match_len = 32;
        in.candidate_pos = (i < 255) ? 0u : static_cast<size_t>(tab.logical_len() - 1u);
        in.k_t = k0.data();
        in.v_t = v0.data();
        in.k_var_scalar = 32.0f;
        in.v_var_scalar = 32.0f;
        auto r = tab.commit_token(in);
        if (i == 254) {
            CHECK(r.action == CommitAction::AppendedSaturated);
            CHECK(r.new_mult == 1u);
            CHECK(tab.get_mult(0u, 0u) == 255u);
        }
        full_k.push_back(k0);
        full_v.push_back(v0);
    }
    CHECK(tab.get_mult(0u, 0u) == 255u);
    CHECK(tab.get_mult(0u, 2u) == 255u);
    CHECK(tab.get_mult(0u, 3u) == 11u);
    CHECK(tab.phys_len() == 4u);  // 255 + 1(other) + 255 + 11

    // Exact softmax equivalence still holds even across overflow saturation!
    auto q = rand_vec(rng, D);
    auto ref = ref_attention_full(q, full_k, full_v, scale);
    std::vector<float> got(D);
    CHECK(tab.compute_layer_attention(0u, q.data(), scale, got.data()));
    CHECK(max_abs_diff(ref, got) < 1e-6);

    // Also test uint16_t handles > 255 inside ONE canonical slot without saturating!
    ActiveMultKvConfig cfg16 = cfg;
    cfg16.max_mult = kMaxMultU16;
    ActiveMultKvTable<uint16_t> tab16(cfg16);
    tab16.commit_token(init0);
    for (int i = 0; i < 400; ++i) {
        ActiveCommitInput in;
        in.match_len = 32;
        in.candidate_pos = 0u;
        in.k_t = k0.data();
        in.v_t = v0.data();
        in.k_var_scalar = 32.0f;
        in.v_var_scalar = 32.0f;
        CHECK(tab16.commit_token(in).action == CommitAction::MergedIntoSlot);
    }
    CHECK(tab16.phys_len() == 1u);
    CHECK(tab16.get_mult(0u, 0u) == 401u);

    std::cout << "[PASS] test_overflow_saturation_cap (u8 phys=" << tab.phys_len()
              << "/522, err=" << max_abs_diff(ref, got) << ", u16 m=401 in 1 slot)\n";
}

// ---------------------------------------------------------------------------
// 7. Realistic multi-round agentic prompt compression ratio (3x edited file)
// ---------------------------------------------------------------------------
void test_agentic_multi_round_compression() {
    std::mt19937 rng(31415);
    constexpr uint32_t L = 8u;
    constexpr size_t D = 128u;

    // Synthesize a 1,500-token "source file" read across 3 agent turns with small edits (~8% changed)
    // and conversational chatter between turns (~200 unique tokens each).
    constexpr int kFileTokens = 1500;
    std::vector<int> file_v1(kFileTokens);
    for (int i = 0; i < kFileTokens; ++i) file_v1[i] = 1000 + i;

    auto make_edited_copy = [&](const std::vector<int>& src, int edit_seed) {
        std::vector<int> out = src;
        // 3 localized edits of ~25 tokens each (breaks match for 16 tokens after each edit).
        for (int e = 0; e < 3; ++e) {
            const int pos = 250 + e * 400 + edit_seed * 17;
            for (int j = 0; j < 25; ++j) out[pos + j] = 90000 + edit_seed * 1000 + e * 100 + j;
        }
        return out;
    };

    std::vector<int> session;
    auto push_chatter = [&](int base, int cnt) {
        for (int i = 0; i < cnt; ++i) session.push_back(base + i);
    };
    push_chatter(50000, 180);
    session.insert(session.end(), file_v1.begin(), file_v1.end());
    push_chatter(60000, 220);
    auto file_v2 = make_edited_copy(file_v1, 1);
    session.insert(session.end(), file_v2.begin(), file_v2.end());
    push_chatter(70000, 200);
    auto file_v3 = make_edited_copy(file_v2, 2);
    session.insert(session.end(), file_v3.begin(), file_v3.end());

    // Deterministic base embedding table per token id + tiny context jitter simulating NoPE DSA keys.
    std::unordered_map<int, std::vector<float>> tok_k, tok_v;
    auto get_kv = [&](int tok, std::vector<float>& k, std::vector<float>& v) {
        auto it = tok_k.find(tok);
        if (it == tok_k.end()) {
            tok_k[tok] = rand_vec(rng, L * D, 1.0f);
            tok_v[tok] = rand_vec(rng, L * D, 1.0f);
        }
        k = tok_k[tok];
        v = tok_v[tok];
        // Tiny context drift (normalized dist_sq ~ 0.04 << 0.5).
        std::normal_distribution<float> nd(0.0f, 0.10f);
        for (size_t i = 0; i < L * D; ++i) {
            k[i] += nd(rng);
            v[i] += nd(rng);
        }
    };

    // Simple 16-gram rolling index simulating CompactTokenSAM longest_suffix_match >= 16.
    std::unordered_map<uint64_t, uint32_t> ngram_pos;
    auto ngram_hash = [&](size_t end_idx) {
        uint64_t h = 0x123456789ABCDEFULL;
        for (size_t j = end_idx - 15u; j <= end_idx; ++j) {
            h ^= static_cast<uint64_t>(session[j]) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return h;
    };

    ActiveMultKvConfig cfg;
    cfg.n_layers = L;
    cfg.k_dim = D;
    cfg.v_dim = D;
    cfg.min_match_len = 16u;
    cfg.dist_threshold = 0.5f;
    cfg.mean_domain = MeanDomain::Fp32;
    cfg.joint_policy = JointGroupPolicy::AllLayersPass;
    ActiveMultKvTable<uint8_t> tab(cfg);

    for (size_t t = 0; t < session.size(); ++t) {
        std::vector<float> kt, vt;
        get_kv(session[t], kt, vt);
        int32_t match_len = 0;
        size_t cand_pos = 0u;
        if (t >= 15u) {
            const uint64_t h = ngram_hash(t);
            auto it = ngram_pos.find(h);
            if (it != ngram_pos.end()) {
                match_len = 16;
                cand_pos = it->second;
            } else {
                ngram_pos[h] = static_cast<uint32_t>(t);
            }
        }
        ActiveCommitInput in;
        in.match_len = match_len;
        in.candidate_pos = cand_pos;
        in.k_t = kt.data();
        in.v_t = vt.data();
        in.k_var_scalar = static_cast<float>(D);
        in.v_var_scalar = static_cast<float>(D);
        tab.commit_token(in);
    }

    const double ratio = tab.compression_ratio();
    const double meta_b_per_tok = tab.metadata_bytes_per_logical_token();
    CHECK(ratio > 1.90);
    CHECK(meta_b_per_tok <= 8.0);
    // Effective unique tokens inside Top-2048 window grows directly with compression ratio.
    std::cout << "[PASS] test_agentic_multi_round_compression (logical=" << tab.logical_len()
              << ", phys=" << tab.phys_len() << ", ratio=" << ratio
              << "x, meta=" << meta_b_per_tok << " B/tok)\n";
}

// ---------------------------------------------------------------------------
// 8. Fail-closed checks (non-finite, zero var, bad key isolation tag)
// ---------------------------------------------------------------------------
void test_fail_closed_and_key_isolation() {
    ActiveMultKvConfig c1, c2;
    c1.dist_threshold = 0.5f;
    c2.dist_threshold = 0.25f;
    CHECK(c1.n_layers == 1u);
    CHECK(active_prefix_cache_key_bit(c1) != 0ULL);
    CHECK(active_prefix_cache_key_bit(c1) != active_prefix_cache_key_bit(c2));
    CHECK((active_prefix_cache_key_bit(c1) & kActiveCacheKeyFeatureBit) != 0ULL);
    CHECK((active_prefix_cache_key_bit(c1) & kActiveCacheKeyActiveBit) != 0ULL);

    ActiveMultKvTable<uint8_t> tab(c1);
    std::vector<float> k(256u, 0.5f), v(256u, -0.25f);
    ActiveCommitInput base;
    base.k_t = k.data();
    base.v_t = v.data();
    tab.commit_token(base);

    // Zero variance must fail closed to Append (never merge on degenerate variance).
    ActiveCommitInput zv = base;
    zv.match_len = 24;
    zv.candidate_pos = 0u;
    zv.k_var_scalar = 0.0f;
    zv.v_var_scalar = 256.0f;
    CHECK(tab.commit_token(zv).action == CommitAction::AppendedNew);

    // NaN input must fail closed to RejectedInvalid with zero mutation.
    auto bad_k = k;
    bad_k[10] = std::numeric_limits<float>::quiet_NaN();
    ActiveCommitInput nan_in = base;
    nan_in.k_t = bad_k.data();
    CHECK(tab.commit_token(nan_in).action == CommitAction::RejectedInvalid);
    CHECK(tab.logical_len() == 2u && tab.phys_len() == 2u);
    std::cout << "[PASS] test_fail_closed_and_key_isolation\n";
}

}  // namespace

int main() {
    test_log_luts();
    test_exact_duplicate_equivalence();
    test_second_order_mean_merge_error();
    test_lossless_undo_rollback_and_spec_verify();
    test_prefix_snapshot_cow_pinning();
    test_overflow_saturation_cap();
    test_agentic_multi_round_compression();
    test_fail_closed_and_key_isolation();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ALL Wave-79 Active Multiplicity-KV CPU tests PASSED!\n";
    return 0;
}
