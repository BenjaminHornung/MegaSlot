#define W100_B4_HYBRID_MOE_CPU_ONLY 1
#include "nemochonk_mswf_xuc.hpp"
#include "nemochonk_w100_b4_hybrid_moe.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::set<std::string> seen;
    int dupes = 0;
    int found_hybrid = 0;
    int found_mswf = 0;
    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) {
            std::fprintf(stderr, "FAIL: duplicate setting '%s'\n", s.name);
            ++dupes;
        }
        if (std::string(s.name) == "NEFON_B4_HYBRID_MOE_W100") {
            ++found_hybrid;
            check(s.type == hf::settings::Type::Bool, "NEFON_B4_HYBRID_MOE_W100 must be Bool");
            check(std::string(s.default_value) == "0", "NEFON_B4_HYBRID_MOE_W100 must default to \"0\"");
        }
        if (std::string(s.name) == "NEFON_B4_MSWF_WATERFILL") {
            ++found_mswf;
            check(s.type == hf::settings::Type::Bool, "NEFON_B4_MSWF_WATERFILL must be Bool");
            check(std::string(s.default_value) == "0", "NEFON_B4_MSWF_WATERFILL must default to \"0\"");
        }
    }
    check(dupes == 0, "settings_registry must have 0 duplicate names");
    check(found_hybrid == 1, "NEFON_B4_HYBRID_MOE_W100 registered exactly once");
    check(found_mswf == 1, "NEFON_B4_MSWF_WATERFILL registered exactly once");
}

void test_mswf_workloads_and_invariants() {
    using namespace hf::nemochonk::mswf_xuc;
    const MswfCostModel model{};

    // 1. Mixed Studio (Code .90, JSON .88, Prose .55, Hard .45) -> K=[6,5,1,0], M_tot=16
    {
        MswfPlanInput in{};
        in.B = 4;
        in.alpha = {0.90f, 0.88f, 0.55f, 0.45f};
        in.has_cpu_tail = {true, true, false, false};
        in.max_k_cap = {8, 8, 8, 8};
        const auto res = plan_mswf_draft_lengths(in, model);
        std::fprintf(stderr, "[mswf] Mixed Studio: M_tot=%d K=[%d,%d,%d,%d] E[tok]=%.2f T=%.2fms agg=%.1f tok/s\n",
                     res.chosen_m_tot, res.draft_k[0], res.draft_k[1], res.draft_k[2], res.draft_k[3],
                     res.expected_tokens, res.est_step_ms, res.est_agg_tok_per_s);
        check(res.valid && !res.fallback_nan, "Mixed Studio valid");
        check(res.chosen_m_tot == 16 && res.used_m_tot == 16, "Mixed Studio picks M_tot=16");
        check(res.draft_k == std::array<int, 4>{6, 5, 1, 0}, "Mixed Studio picks K=[6,5,1,0]");
    }

    // 2. 4x Same-Repo Code (.90, .88, .86, .85, SAM tails) -> K=[4,3,3,2], M_tot=16
    {
        MswfPlanInput in{};
        in.B = 4;
        in.alpha = {0.90f, 0.88f, 0.86f, 0.85f};
        in.has_cpu_tail = {true, true, true, true};
        in.max_k_cap = {8, 8, 8, 8};
        in.repo_affinity_gamma_scale = 0.88f;
        const auto res = plan_mswf_draft_lengths(in, model);
        std::fprintf(stderr, "[mswf] 4x Same-Repo Code: M_tot=%d K=[%d,%d,%d,%d] E[tok]=%.2f T=%.2fms agg=%.1f tok/s\n",
                     res.chosen_m_tot, res.draft_k[0], res.draft_k[1], res.draft_k[2], res.draft_k[3],
                     res.expected_tokens, res.est_step_ms, res.est_agg_tok_per_s);
        check(res.valid && !res.fallback_nan, "4x Same-Repo Code valid");
        check(res.chosen_m_tot == 16 && res.used_m_tot == 16, "4x Same-Repo Code picks M_tot=16");
        check(res.draft_k == std::array<int, 4>{4, 3, 3, 2}, "4x Same-Repo Code picks K=[4,3,3,2]");
    }

    // 3. 4x Diverse Prose (.68, .65, .62, .58, no tails) -> K=[2,2,2,2], M_tot=12
    {
        MswfPlanInput in{};
        in.B = 4;
        in.alpha = {0.68f, 0.65f, 0.62f, 0.58f};
        in.has_cpu_tail = {false, false, false, false};
        in.max_k_cap = {8, 8, 8, 8};
        const auto res = plan_mswf_draft_lengths(in, model);
        std::fprintf(stderr, "[mswf] 4x Diverse Prose: M_tot=%d K=[%d,%d,%d,%d] E[tok]=%.2f T=%.2fms agg=%.1f tok/s\n",
                     res.chosen_m_tot, res.draft_k[0], res.draft_k[1], res.draft_k[2], res.draft_k[3],
                     res.expected_tokens, res.est_step_ms, res.est_agg_tok_per_s);
        check(res.valid && !res.fallback_nan, "4x Diverse Prose valid");
        check(res.chosen_m_tot == 12 && res.used_m_tot == 12, "4x Diverse Prose picks M_tot=12");
        check(res.draft_k == std::array<int, 4>{2, 2, 2, 2}, "4x Diverse Prose picks K=[2,2,2,2]");
    }

    // 4. Boundaries B=1..4 + invalid B=0,5 + NaN/Inf fail-closed + caps=0
    for (int B = 1; B <= 4; ++B) {
        MswfPlanInput in{};
        in.B = B;
        in.alpha = {0.80f, 0.70f, 0.60f, 0.50f};
        in.has_cpu_tail = {true, false, false, false};
        in.max_k_cap = {8, 3, 3, 3};
        const auto res = plan_mswf_draft_lengths(in, model);
        check(res.valid && res.B == B, "B=1..4 valid");
        check(res.used_m_tot >= B && res.used_m_tot <= 16, "B=1..4 used_m_tot bounded");
        check(res.chosen_m_tot == 4 || res.chosen_m_tot == 8 ||
              res.chosen_m_tot == 12 || res.chosen_m_tot == 16, "B=1..4 snapped to fixed bucket");
    }
    {
        MswfPlanInput bad_b0{}; bad_b0.B = 0;
        check(!plan_mswf_draft_lengths(bad_b0, model).valid, "B=0 rejected");
        MswfPlanInput bad_b5{}; bad_b5.B = 5;
        check(!plan_mswf_draft_lengths(bad_b5, model).valid, "B=5 rejected");

        MswfPlanInput nan_in{};
        nan_in.B = 4;
        nan_in.alpha = {0.9f, std::numeric_limits<float>::quiet_NaN(), 0.7f, 0.6f};
        nan_in.max_k_cap = {8, 8, 8, 8};
        const auto rnan = plan_mswf_draft_lengths(nan_in, model);
        check(!rnan.valid && rnan.fallback_nan && rnan.draft_k == std::array<int, 4>{0, 0, 0, 0},
              "NaN alpha fails closed with K=0");

        MswfPlanInput inf_in = nan_in;
        inf_in.alpha[1] = std::numeric_limits<float>::infinity();
        const auto rinf = plan_mswf_draft_lengths(inf_in, model);
        check(!rinf.valid && rinf.fallback_nan, "Inf alpha fails closed");

        MswfPlanInput zero_cap{};
        zero_cap.B = 4;
        zero_cap.alpha = {0.9f, 0.9f, 0.9f, 0.9f};
        zero_cap.max_k_cap = {0, 0, 0, 0};
        const auto rz = plan_mswf_draft_lengths(zero_cap, model);
        check(rz.valid && rz.used_m_tot == 4 && rz.draft_k == std::array<int, 4>{0, 0, 0, 0},
              "zero caps yield K=0");
    }

    // 5. Monotone dominance over all feasible uniform K in {0..3} across 1,000 random waves.
    std::mt19937 rng(0xB41003u);
    std::uniform_real_distribution<float> dist_a(0.0f, 0.96f);
    std::bernoulli_distribution dist_t(0.5);
    bool dominated_all = true;
    for (int t = 0; t < 1000; ++t) {
        MswfPlanInput in{};
        in.B = 4;
        for (int b = 0; b < 4; ++b) {
            in.alpha[static_cast<size_t>(b)] = dist_a(rng);
            in.has_cpu_tail[static_cast<size_t>(b)] = dist_t(rng);
            in.max_k_cap[static_cast<size_t>(b)] = 8;
        }
        const auto best = plan_mswf_draft_lengths(in, model);
        for (int ku = 0; ku <= 3; ++ku) {
            const int m_u = 4 * (1 + ku);
            int mtp_s = 0;
            float e_u = 0.0f;
            for (int b = 0; b < 4; ++b) {
                e_u += expected_accepted_plus_anchor(in.alpha[static_cast<size_t>(b)], ku);
                const int em = in.has_cpu_tail[static_cast<size_t>(b)] ? std::min(ku, 2) : ku;
                mtp_s = std::max(mtp_s, em);
            }
            const float t_u = estimate_step_ms(m_u, mtp_s, model.moe_gamma, model);
            const float phi_u = (e_u / t_u) * 1000.0f;
            if (best.est_agg_tok_per_s + 0.05f < phi_u) {
                dominated_all = false;
            }
        }
    }
    check(dominated_all, "MSWF-XUC dominates all uniform K in {0..3} across 1,000 random waves");

    // 6. Latency benchmark (< 2.0 us per call in -O3).
    MswfPlanInput bench_in{};
    bench_in.B = 4;
    bench_in.alpha = {0.90f, 0.88f, 0.55f, 0.45f};
    bench_in.has_cpu_tail = {true, true, false, false};
    bench_in.max_k_cap = {8, 8, 8, 8};
    volatile int sink = 0;
    constexpr int kIters = 100000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        bench_in.alpha[2] = 0.40f + 0.0001f * static_cast<float>(i & 1023);
        const auto r = plan_mswf_draft_lengths(bench_in, model);
        sink += r.draft_k[0] + r.chosen_m_tot;
    }
    const auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    const double ns_per_call =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters);
    std::fprintf(stderr, "[mswf] Latency: %.1f ns/call (%.3f us/call)\n", ns_per_call, ns_per_call / 1000.0);
    check(ns_per_call < 2000.0, "plan_mswf_draft_lengths latency < 2.0 us");
}

void test_anchor_protected_wss_moe_10k() {
    using namespace hf::nemochonk::mswf_xuc;
    constexpr int kM = 16;
    constexpr int kK = 10;
    constexpr int kE = 512;
    constexpr int kWaves = 10000;

    std::mt19937 rng(0xC05516u);
    std::discrete_distribution<int> zipf_dist = []() {
        std::vector<double> w(kE);
        for (int e = 0; e < kE; ++e) {
            w[static_cast<size_t>(e)] = 1.0 / std::pow(static_cast<double>(e + 2), 0.72);
        }
        return std::discrete_distribution<int>(w.begin(), w.end());
    }();
    // Realistic heavy-tailed normalized-sigmoid routing amplitudes (top-1 strong, tail weak).
    const std::array<float, kK> base_w = {
        0.38f, 0.22f, 0.13f, 0.085f, 0.055f, 0.040f, 0.030f, 0.024f, 0.020f, 0.016f
    };
    const std::array<bool, kM> row_is_anchor = {
        true, false, false, false,
        true, false, false, false,
        true, false, false, false,
        true, false, false, false
    };

    uint64_t sum_base_u = 0;
    uint64_t sum_kept_u = 0;
    uint64_t total_anchor_violations = 0;
    uint64_t total_shared_violations = 0;
    uint64_t total_top1_violations = 0;
    uint64_t total_kmin_violations = 0;

    std::array<int32_t, kM * kK> ids{};
    std::array<float, kM * kK> wts{};
    std::array<float, kE> nu_row{};
    nu_row.fill(1.0f);

    for (int wave = 0; wave < kWaves; ++wave) {
        std::array<uint32_t, kE> row_mask{};
        for (int m = 0; m < kM; ++m) {
            std::array<uint8_t, kE> used{};
            int picked = 0;
            while (picked < kK) {
                const int e = zipf_dist(rng);
                if (used[static_cast<size_t>(e)]) continue;
                used[static_cast<size_t>(e)] = 1u;
                const int idx = m * kK + picked;
                ids[static_cast<size_t>(idx)] = e;
                wts[static_cast<size_t>(idx)] = base_w[static_cast<size_t>(picked)];
                row_mask[static_cast<size_t>(e)] |= (1u << static_cast<uint32_t>(m));
                ++picked;
            }
        }
        const auto res = plan_anchor_protected_wss_mask(
            ids.data(), wts.data(), row_is_anchor.data(), kM, kK, kE,
            nu_row.data(), /*eps_draft=*/0.35f, /*k_min=*/4, /*d_lat=*/768, /*z_sigma=*/3.5f);
        if (!res.valid) {
            ++total_anchor_violations;
            continue;
        }
        sum_base_u += static_cast<uint64_t>(res.base_unique);
        sum_kept_u += static_cast<uint64_t>(res.kept_unique);
        total_shared_violations += static_cast<uint64_t>(res.shared_pruned);

        for (int m = 0; m < kM; ++m) {
            int kept_cnt = 0;
            for (int j = 0; j < kK; ++j) {
                const int idx = m * kK + j;
                const uint8_t keep = res.keep_mask[static_cast<size_t>(idx)];
                if (keep) ++kept_cnt;
                if (row_is_anchor[static_cast<size_t>(m)] && !keep) ++total_anchor_violations;
                if (j == 0 && !keep) ++total_top1_violations; // base_w[0] is strictly max
                const uint32_t rm = row_mask[static_cast<size_t>(ids[static_cast<size_t>(idx)])];
                if (((rm & (rm - 1u)) != 0u) && !keep) ++total_shared_violations;
            }
            if (kept_cnt < 4) ++total_kmin_violations;
        }
    }

    const double mean_base = static_cast<double>(sum_base_u) / kWaves;
    const double mean_kept = static_cast<double>(sum_kept_u) / kWaves;
    const double reduction = (mean_base - mean_kept) / std::max(1.0, mean_base);
    std::fprintf(stderr, "[wss-moe] 10k M=16 waves: U_base=%.2f -> U_kept=%.2f (%.2f%% reduction)\n",
                 mean_base, mean_kept, reduction * 100.0);
    check(total_anchor_violations == 0, "0 anchor rows ever pruned across 10,000 waves");
    check(total_shared_violations == 0, "0 shared multi-row experts ever pruned across 10,000 waves");
    check(total_top1_violations == 0, "0 top-1 experts ever pruned across 10,000 waves");
    check(total_kmin_violations == 0, "k_kept >= k_min=4 across all rows and waves");
    check(reduction >= 0.15, "draft singleton pruning reduces U(16) by >= 15%");
}

void test_two_bucket_m1_to_m16_parity() {
    using namespace hf::nemochonk::w100_moe;
    static_assert(sizeof(W100TwoBucketPlanDev) <= kW100GrpPlanBytes,
                  "W100TwoBucketPlanDev fits in EXL3_GRP_PLAN_BYTES");

    constexpr int kL = 64;
    constexpr int kFF = 128;
    constexpr int kK = 10;
    constexpr int kE = 32;
    std::mt19937 rng(0x70016u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_w(-0.08f, 0.08f);
    std::uniform_real_distribution<float> dist_rw(0.02f, 0.4f);

    // Deterministic synthetic expert weights (W1 [E, FF, L], W2 [E, L, FF]).
    std::vector<float> W1(static_cast<size_t>(kE) * kFF * kL);
    std::vector<float> W2(static_cast<size_t>(kE) * kL * kFF);
    for (auto& v : W1) v = dist_w(rng);
    for (auto& v : W2) v = dist_w(rng);

    auto clamped_relu2 = [](double x, double c) -> double {
        if (x <= 0.0) return 0.0;
        const double s = x * x;
        return (c > 0.0) ? (c * std::tanh(s / c)) : s;
    };

    double worst_max_abs = 0.0;
    int saw_hot_bucket = 0;
    int saw_cold_u12 = 0;
    int saw_cold_36 = 0;

    for (int M = 1; M <= 16; ++M) {
        const int tp = M * kK;
        std::vector<int32_t> topk_ids(static_cast<size_t>(tp));
        std::vector<float> topk_w(static_cast<size_t>(tp));
        std::vector<float> x(static_cast<size_t>(M) * kL);
        for (auto& v : x) v = dist_x(rng);

        // Force both hot experts (cnt == M, hitting 7..16!) and diverse cold experts (cnt in 1..6).
        for (int m = 0; m < M; ++m) {
            topk_ids[static_cast<size_t>(m * kK + 0)] = 0; // hot expert #0 has cnt == M
            topk_ids[static_cast<size_t>(m * kK + 1)] = (M >= 9) ? 1 : (1 + (m % 5));
            for (int k = 2; k < kK; ++k) {
                topk_ids[static_cast<size_t>(m * kK + k)] = 6 + ((m * 3 + k * 7) % (kE - 6));
            }
            for (int k = 0; k < kK; ++k) {
                topk_w[static_cast<size_t>(m * kK + k)] = dist_rw(rng);
            }
        }

        W100TwoBucketPlanDev plan{};
        build_two_bucket_plan_cpu(topk_ids.data(), tp, kE, plan);

        // Partition exactness: 0 double-counted, 0 dropped, 0 split hot experts <= 16.
        std::vector<int> seen_pair(static_cast<size_t>(tp), 0);
        std::array<int, kE> hot_group_cnt{};
        for (int ci = 0; ci < plan.num_cold; ++ci) {
            const int u = plan.cold_idx[ci];
            const int c = plan.cold_cnt[u];
            check(c >= 1 && c <= kW100ColdMaxM, "cold group cnt in [1..6]");
            if (ci < plan.num_cold_u12) {
                check(c <= kW100ColdFastMaxM, "cold_idx fast lane cnt in [1..2]");
                ++saw_cold_u12;
            } else {
                check(c > kW100ColdFastMaxM, "cold_idx warm lane cnt in [3..6]");
                if (ci > plan.num_cold_u12) {
                    const int prev_c = plan.cold_cnt[plan.cold_idx[ci - 1]];
                    check(prev_c >= c, "cold_idx warm lane sorted descending");
                }
                ++saw_cold_36;
            }
            for (int j = 0; j < c; ++j) {
                const int p = plan.cold_pairs[u][j];
                check(p >= 0 && p < tp && topk_ids[static_cast<size_t>(p)] == plan.cold_e[u], "cold pair matches expert");
                seen_pair[static_cast<size_t>(p)] += 1;
            }
        }
        for (int h = 0; h < plan.num_hot; ++h) {
            const int c = plan.hot_cnt[h];
            check(c >= kW100HotMinM && c <= kW100HotMaxM, "hot group cnt in [7..16]");
            hot_group_cnt[static_cast<size_t>(plan.hot_e[h])] += 1;
            ++saw_hot_bucket;
            for (int j = 0; j < c; ++j) {
                const int p = plan.hot_pairs[h][j];
                check(p >= 0 && p < tp && topk_ids[static_cast<size_t>(p)] == plan.hot_e[h], "hot pair matches expert");
                seen_pair[static_cast<size_t>(p)] += 1;
            }
        }
        for (int p = 0; p < tp; ++p) {
            check(seen_pair[static_cast<size_t>(p)] == 1, "every pair processed exactly once (0 dup, 0 drop)");
        }
        for (int e = 0; e < kE; ++e) {
            check(hot_group_cnt[static_cast<size_t>(e)] <= 1, "no hot expert split for M <= 16");
        }

        // Combined Bucket A + Bucket B FP32 forward vs monolithic FP64 reference.
        std::vector<float> y_twobucket(static_cast<size_t>(M) * kL, 0.0f);
        auto run_group = [&](int e, int cnt, const int32_t* pids) {
            std::vector<float> a1(static_cast<size_t>(cnt) * kFF, 0.0f);
            for (int r = 0; r < cnt; ++r) {
                const int tok = pids[r] / kK;
                for (int n = 0; n < kFF; ++n) {
                    float acc = 0.0f;
                    const float* wr = &W1[(static_cast<size_t>(e) * kFF + n) * kL];
                    const float* xr = &x[static_cast<size_t>(tok) * kL];
                    for (int k = 0; k < kL; ++k) acc = std::fmaf(xr[k], wr[k], acc);
                    const double act = clamped_relu2(static_cast<double>(acc), 16.0);
                    a1[static_cast<size_t>(r) * kFF + n] = static_cast<float>(act);
                }
            }
            for (int r = 0; r < cnt; ++r) {
                const int p = pids[r];
                const int tok = p / kK;
                const float wt = topk_w[static_cast<size_t>(p)];
                for (int l = 0; l < kL; ++l) {
                    float acc = 0.0f;
                    const float* wr = &W2[(static_cast<size_t>(e) * kL + l) * kFF];
                    const float* ar = &a1[static_cast<size_t>(r) * kFF];
                    for (int n = 0; n < kFF; ++n) acc = std::fmaf(ar[n], wr[n], acc);
                    y_twobucket[static_cast<size_t>(tok) * kL + l] += wt * acc;
                }
            }
        };
        for (int ci = 0; ci < plan.num_cold; ++ci) {
            const int u = plan.cold_idx[ci];
            run_group(plan.cold_e[u], plan.cold_cnt[u], plan.cold_pairs[u]);
        }
        for (int h = 0; h < plan.num_hot; ++h) {
            run_group(plan.hot_e[h], plan.hot_cnt[h], plan.hot_pairs[h]);
        }

        double max_abs = 0.0;
        for (int m = 0; m < M; ++m) {
            std::vector<double> ref(kL, 0.0);
            for (int k = 0; k < kK; ++k) {
                const int p = m * kK + k;
                const int e = topk_ids[static_cast<size_t>(p)];
                const double wt = static_cast<double>(topk_w[static_cast<size_t>(p)]);
                std::vector<double> a1(kFF, 0.0);
                for (int n = 0; n < kFF; ++n) {
                    double acc = 0.0;
                    const float* wr = &W1[(static_cast<size_t>(e) * kFF + n) * kL];
                    const float* xr = &x[static_cast<size_t>(m) * kL];
                    for (int d = 0; d < kL; ++d) acc += static_cast<double>(xr[d]) * static_cast<double>(wr[d]);
                    a1[static_cast<size_t>(n)] = clamped_relu2(acc, 16.0);
                }
                for (int l = 0; l < kL; ++l) {
                    double acc = 0.0;
                    const float* wr = &W2[(static_cast<size_t>(e) * kL + l) * kFF];
                    for (int n = 0; n < kFF; ++n) acc += a1[static_cast<size_t>(n)] * static_cast<double>(wr[n]);
                    ref[static_cast<size_t>(l)] += wt * acc;
                }
            }
            for (int l = 0; l < kL; ++l) {
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(y_twobucket[static_cast<size_t>(m) * kL + l]) - ref[static_cast<size_t>(l)]));
            }
        }
        worst_max_abs = std::max(worst_max_abs, max_abs);
        check(max_abs < 1e-4, "two-bucket MoE matches monolithic FP64 reference (max_abs < 1e-4)");
    }

    // M_tot = 17 edge case: 17th visit splits safely into second hot group without overflow.
    {
        std::array<int32_t, 17 * kK> ids17{};
        for (int p = 0; p < 17 * kK; ++p) ids17[static_cast<size_t>(p)] = (p % kK == 0) ? 0 : (1 + (p % 10));
        W100TwoBucketPlanDev plan17{};
        build_two_bucket_plan_cpu(ids17.data(), 17 * kK, kE, plan17);
        int cnt17 = 0;
        for (int ci = 0; ci < plan17.num_cold; ++ci) cnt17 += plan17.cold_cnt[plan17.cold_idx[ci]];
        for (int h = 0; h < plan17.num_hot; ++h) cnt17 += plan17.hot_cnt[h];
        check(cnt17 == 17 * kK, "M_tot=17 accounts for every pair with 0 drop/dup");
    }

    std::fprintf(stderr, "[two-bucket] M=1..16 worst max_abs=%.3e hot_grps=%d cold_u12=%d cold_36=%d sizeof(plan)=%zu B\n",
                 worst_max_abs, saw_hot_bucket, saw_cold_u12, saw_cold_36, sizeof(W100TwoBucketPlanDev));
    check(saw_hot_bucket > 0 && saw_cold_u12 > 0 && saw_cold_36 > 0, "all buckets exercised");
}

} // namespace

int main() {
    test_settings_registry();
    test_mswf_workloads_and_invariants();
    test_anchor_protected_wss_moe_10k();
    test_two_bucket_m1_to_m16_parity();
    std::fprintf(stderr, "[w100-t3-cpu] %d checks run, %d failed\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
