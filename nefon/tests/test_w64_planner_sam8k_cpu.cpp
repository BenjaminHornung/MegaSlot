// CPU-only tests for Wave-64 Track 5:
//   1. Real Wave-63 measured verify-cost curve + exact Dinkelbach Dynamic-K in evict_planner.hpp
//   2. Online EMA latency calibration (Wave-63 -> post-Wave-64 cliff unlock)
//   3. AGSPEC-SAM 8K session window + cyclic 16K ring eviction
//   4. ArcFlash 0067 2-occurrence corroboration + exponential miss backoff (2..256)
//   5. SpecSplice MTP-4b auto-splice helper filling 1..2 SAM tokens up to K=3 (M=4)
//
// Pure LF, 0% GPU, no CUDA/HIP headers.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inefon/include nefon/tests/test_w64_planner_sam8k_cpu.cpp
//   g++ -std=c++20 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -Inefon/include nefon/tests/test_w64_planner_sam8k_cpu.cpp

#include "evict_planner.hpp"
#include "nemochonk_agspec_sam.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using hf::CostBasedDraftPlanner;
using hf::DraftSource;
using hf::TreeNodeSpec;
namespace ag = hf::nemochonk::agspec;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void check_near(double got, double want, double tol, const char* msg) {
    ++g_checks;
    if (!(std::fabs(got - want) <= tol)) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s (got %.6f, want %.6f, tol %.2e)\n", msg, got, want, tol);
    }
}

// Brute-force exact oracle for argmax_{k in 0..k_max} E[L(k)] / T(k).
struct OracleK {
    int    k       = 0;
    double utility = 0.0;
};

OracleK brute_force_best_k(
    const CostBasedDraftPlanner& p,
    const float* cond_probs,
    int k_max,
    const float* draft_ms = nullptr)
{
    double e[CostBasedDraftPlanner::MAX_K + 1];
    double t[CostBasedDraftPlanner::MAX_K + 1];
    e[0] = 1.0;
    t[0] = static_cast<double>(p.verify_cost(0));
    double acc = 1.0;
    for (int k = 1; k <= k_max; ++k) {
        const double pk = (cond_probs && std::isfinite(cond_probs[k - 1]))
                              ? std::clamp(static_cast<double>(cond_probs[k - 1]), 0.0, 1.0)
                              : 0.0;
        acc *= pk;
        e[k] = e[k - 1] + acc;
        const double d = (draft_ms && std::isfinite(draft_ms[k]) && draft_ms[k] > 0.0f)
                             ? static_cast<double>(draft_ms[k])
                             : 0.0;
        t[k] = static_cast<double>(p.verify_cost(k)) + d;
    }
    int best_k = 0;
    double best_u = e[0] / t[0];
    for (int k = 1; k <= k_max; ++k) {
        const double u = e[k] / t[k];
        if (u > best_u + 1e-12 || (std::fabs(u - best_u) <= 1e-12 && t[k] < t[best_k] - 1e-12)) {
            best_u = u;
            best_k = k;
        }
    }
    return OracleK{best_k, best_u};
}

// ---------------------------------------------------------------------------
// 1. Wave-63 Curve Defaults & 10,000-Trial Dominance Proof (K=2 NEVER chosen)
// ---------------------------------------------------------------------------

void test_wave63_defaults_and_dominance() {
    std::printf("[1] Wave-63 curve defaults & 10,000-trial dominance proof\n");
    const CostBasedDraftPlanner planner;

    const float expected_w63[8] = {
        8.68f, 10.49f, 12.70f, 12.68f, 15.64f, 17.75f, 18.10f, 19.00f
    };
    check_near(planner.t_m1_ms, 8.68, 1e-5, "t_m1_ms defaults to Wave-63 8.68 ms");
    check_near(planner.baseline_utility(), 1.0 / 8.68, 1e-6, "baseline_utility uses 8.68 ms");
    for (int k = 0; k <= CostBasedDraftPlanner::MAX_K; ++k) {
        check_near(CostBasedDraftPlanner::wave63_verify_cost(k), expected_w63[k], 1e-5,
                   "wave63_verify_cost table exact");
        check_near(CostBasedDraftPlanner::default_verify_cost(k), expected_w63[k], 1e-5,
                   "default_verify_cost matches Wave-63");
        check_near(planner.verify_cost(k), expected_w63[k], 1e-5,
                   "planner.verify_cost initialized to Wave-63");
    }

    // Corner cases explicitly testing p_3 == 0 (where E[L(3)] == E[L(2)] yet T(3)=12.68 < T(2)=12.70).
    {
        const float p_zero_3[7] = {1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const auto r = planner.select_dynamic_k_dinkelbach(p_zero_3, 7);
        check(r.k != 2, "p_3 == 0 still NEVER selects dominated K=2 (M=3)");
        check(r.k == 3, "p_1=p_2=1, p_3=0 selects K=3 (M=4) strictly dominating K=2 (M=3)");
        check(r.verify_rows == 4, "verify_rows == K + 1 == 4");
        check_near(r.expected_tokens, 3.0, 1e-5, "E[L(3)] == 3.0 when p_1=p_2=1, p_3=0");
        check_near(r.cost_ms, 12.68, 1e-5, "T(3) == 12.68 ms");
    }
    {
        const float p_all_zero[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const auto r = planner.select_dynamic_k_dinkelbach(p_all_zero, 7);
        check(r.k == 0 && r.verify_rows == 1, "all-zero probs select K=0 (M=1)");
    }
    {
        const float p_all_one[7] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        const auto r = planner.select_dynamic_k_dinkelbach(p_all_one, 7);
        check(r.k == 7 && r.verify_rows == 8, "all-one probs (exact copy) select K=7 (M=8)");
    }
    {
        // Low-acceptance prose regime selects K=0 or K=1, never K=2.
        const float p_prose[7] = {0.35f, 0.25f, 0.20f, 0.15f, 0.10f, 0.05f, 0.05f};
        const auto r = planner.select_dynamic_k_dinkelbach(p_prose, 7);
        check(r.k == 1, "low-acceptance prose selects K=1 (M=2)");
    }
    {
        // Typical code regime blocked at M=4 by Wave-63 M=4->5 cliff (+2.96 ms).
        const float p_code[7] = {0.85f, 0.80f, 0.78f, 0.72f, 0.68f, 0.65f, 0.60f};
        const auto r = planner.select_dynamic_k_dinkelbach(p_code, 7);
        check(r.k == 3, "Wave-63 code regime stays at K=3 (M=4) before M=4->5 cliff");
    }

    // 10,000 random acceptance distributions p_1..p_7:
    //   - K=2 (M=3) MUST NEVER be chosen for any k_max in [3..7]
    //   - Exact match against brute-force argmax E[L(K)] / T(K)
    std::mt19937 rng(20261228u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    int k2_chosen = 0;
    int oracle_mismatches = 0;
    int max_iters = 0;
    std::array<int, 8> hist{};

    for (int trial = 0; trial < 10000; ++trial) {
        float p[7];
        if (trial % 5 == 0) {
            // Sharp drop after p_2 to specifically stress-test K=2 vs K=3!
            p[0] = 0.5f + 0.5f * u01(rng);
            p[1] = 0.5f + 0.5f * u01(rng);
            p[2] = 0.05f * u01(rng);
            for (int j = 3; j < 7; ++j) p[j] = 0.05f * u01(rng);
        } else if (trial % 5 == 1) {
            // Uniform random [0, 1]
            for (int j = 0; j < 7; ++j) p[j] = u01(rng);
        } else if (trial % 5 == 2) {
            // Geometric acceptance p^j with random base
            const float base = u01(rng);
            for (int j = 0; j < 7; ++j) p[j] = base;
        } else if (trial % 5 == 3) {
            // Monotone decaying
            float cur = u01(rng);
            for (int j = 0; j < 7; ++j) {
                p[j] = cur;
                cur *= u01(rng);
            }
        } else {
            // Bimodal / high-confidence copy
            const float base = 0.70f + 0.30f * u01(rng);
            for (int j = 0; j < 7; ++j) p[j] = std::min(1.0f, base + 0.1f * (u01(rng) - 0.5f));
        }

        const int k_max = 3 + ((trial / 5) % 5);  // k_max in {3, 4, 5, 6, 7}, orthogonal to family
        const auto res = planner.select_dynamic_k_dinkelbach(p, k_max);
        const auto ref = brute_force_best_k(planner, p, k_max);
        if (res.k == 2) ++k2_chosen;
        if (res.k != ref.k || std::fabs(static_cast<double>(res.utility) - ref.utility) > 1e-5) {
            ++oracle_mismatches;
        }
        max_iters = std::max(max_iters, res.dinkelbach_iters);
        if (k_max == 7 && res.k >= 0 && res.k <= 7) ++hist[static_cast<size_t>(res.k)];
    }

    std::printf("    10,000 trials: k2_chosen=%d oracle_mismatches=%d max_dinkelbach_iters=%d\n",
                k2_chosen, oracle_mismatches, max_iters);
    std::printf("    k_max=7 hist: K0=%d K1=%d K2=%d K3=%d K4=%d K5=%d K6=%d K7=%d\n",
                hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7]);
    check(k2_chosen == 0, "dominance proof: K=2 (M=3) NEVER selected across 10,000 random distributions");
    check(oracle_mismatches == 0, "Dinkelbach matches brute-force oracle on all 10,000 trials");
    check(max_iters <= 8, "Dinkelbach converges in <= MAX_K + 1 iterations");
    check(hist[0] > 0 && hist[1] > 0 && hist[3] > 0, "K=0, K=1, K=3 all active on Wave-63 curve");

    // Non-finite inputs (NaN / Inf / negative) never poison Dinkelbach.
    {
        const float bad[7] = {std::numeric_limits<float>::quiet_NaN(), -0.5f, 2.0f,
                              std::numeric_limits<float>::infinity(), 0.5f, 0.5f, 0.5f};
        const auto r = planner.select_dynamic_k_dinkelbach(bad, 7);
        check(r.k == 0 && std::isfinite(r.utility), "NaN/negative/Inf probs fail safely to K=0");
    }

    // select_optimal_tree_measured: 1,000 random trees vs exhaustive 2^7 prefix-closed oracle.
    {
        int tree_k2 = 0;
        int tree_mismatches = 0;
        for (int trial = 0; trial < 1000; ++trial) {
            std::array<TreeNodeSpec, 7> tree{};
            float rem[8];
            std::fill_n(rem, 8, 1.0f);
            for (int i = 0; i < 7; ++i) {
                const int par = static_cast<int>(rng() % static_cast<uint32_t>(i + 1)) - 1;
                const float edge = rem[par + 1] * u01(rng);
                rem[par + 1] -= edge;
                tree[static_cast<size_t>(i)] = TreeNodeSpec{par, edge};
            }
            const auto pr = planner.select_optimal_tree_measured(tree.data(), 7, 8);
            if (pr.verify_rows == 3) ++tree_k2;

            // Exhaustive prefix-closed oracle over all 128 subsets.
            double best_u = 1.0 / static_cast<double>(planner.verify_cost(0));
            for (unsigned mask = 1; mask < 128u; ++mask) {
                bool ok = true;
                double e = 1.0;
                for (int i = 0; i < 7; ++i) {
                    if (!(mask & (1u << i))) continue;
                    double reach = 1.0;
                    for (int j = i; j >= 0; j = tree[static_cast<size_t>(j)].parent) {
                        if (!(mask & (1u << j))) { ok = false; break; }
                        reach *= static_cast<double>(tree[static_cast<size_t>(j)].accept_probability);
                    }
                    if (!ok) break;
                    e += reach;
                }
                if (!ok) continue;
                const int k = std::popcount(mask);
                const double u = e / static_cast<double>(planner.verify_cost(k));
                if (u > best_u) best_u = u;
            }
            if (std::fabs(static_cast<double>(pr.utility) - best_u) > 1e-5) ++tree_mismatches;
        }
        check(tree_k2 == 0, "select_optimal_tree_measured NEVER selects M=3 (K=2) under Wave-63");
        check(tree_mismatches == 0, "select_optimal_tree_measured matches exhaustive 2^7 oracle");
    }
}

// ---------------------------------------------------------------------------
// 2. Post-Wave-64 Cliff Unlock + Online EMA Latency Calibration
// ---------------------------------------------------------------------------

void test_post_wave64_unlock_and_ema() {
    std::printf("[2] Post-Wave-64 cliff unlock & online EMA latency calibration\n");

    // Post-Wave-64 cliff-fixed Exact 8/8 curve (from Neon XHigh #2 audit):
    // M=5..8 drop sharply once the 4 M<=4 cliffs are removed.
    const float w64_exact[8] = {
        8.68f, 10.49f, 11.75f, 12.68f, 13.85f, 14.95f, 16.05f, 17.10f
    };
    const float w64_turbo[8] = {
        8.68f, 10.15f, 11.20f, 12.00f, 12.90f, 13.80f, 14.65f, 15.50f
    };

    // High-acceptance code profile: stays at K=3 under Wave-63, unlocks K>=4 post-Wave-64!
    const float p_high_code[7] = {0.88f, 0.85f, 0.82f, 0.80f, 0.78f, 0.76f, 0.74f};

    CostBasedDraftPlanner w63;
    const auto r_w63 = w63.select_dynamic_k_dinkelbach(p_high_code, 7);
    check(r_w63.k == 3, "Wave-63 holds high-code at K=3 (M=4) due to M=4->5 cliff");

    CostBasedDraftPlanner w64;
    w64.set_verify_cost_table(w64_exact, 8);
    const auto r_w64_exact = w64.select_dynamic_k_dinkelbach(p_high_code, 7);
    check(r_w64_exact.k >= 4, "post-Wave-64 Exact curve unlocks K >= 4 on high-code");
    check(r_w64_exact.utility > r_w63.utility, "post-Wave-64 Exact throughput strictly improves");

    w64.set_verify_cost_table(w64_turbo, 8);
    const auto r_w64_turbo = w64.select_dynamic_k_dinkelbach(p_high_code, 7);
    check(r_w64_turbo.k >= 6, "post-Wave-64 Turbo curve unlocks K=6..7 on high-code");
    check(r_w64_turbo.utility > r_w64_exact.utility, "Turbo throughput strictly exceeds Exact");

    // Verify 2,000 random trials match brute-force oracle on post-Wave-64 Exact curve.
    {
        w64.set_verify_cost_table(w64_exact, 8);
        std::mt19937 rng(6464u);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        int mismatches = 0;
        std::array<int, 8> hist{};
        for (int i = 0; i < 2000; ++i) {
            float p[7];
            const float base = 0.55f + 0.45f * u01(rng);
            for (int j = 0; j < 7; ++j) p[j] = std::clamp(base + 0.15f * (u01(rng) - 0.5f), 0.0f, 1.0f);
            const auto r = w64.select_dynamic_k_dinkelbach(p, 7);
            const auto ref = brute_force_best_k(w64, p, 7);
            if (r.k != ref.k || std::fabs(static_cast<double>(r.utility) - ref.utility) > 1e-5) ++mismatches;
            ++hist[static_cast<size_t>(r.k)];
        }
        check(mismatches == 0, "post-Wave-64 Dinkelbach matches oracle on 2,000 trials");
        check(hist[4] + hist[5] + hist[6] + hist[7] > 200, "post-Wave-64 unlocks K=4..7 across high-accept trials");
    }

    // Online EMA convergence from Wave-63 defaults -> post-Wave-64 live measurements.
    {
        CostBasedDraftPlanner live;
        check(live.select_dynamic_k_dinkelbach(p_high_code, 7).k == 3,
              "live planner starts at K=3 under Wave-63 defaults");

        // Outlier spike (> 2.5x) and invalid samples are rejected cleanly.
        const float before_k4 = live.verify_cost(4);
        live.observe_verify_latency(4, 100.0f);
        live.observe_verify_latency(4, -5.0f);
        live.observe_verify_latency(4, std::numeric_limits<float>::quiet_NaN());
        check_near(live.verify_cost(4), before_k4, 1e-5, "EMA rejects outlier/negative/NaN samples");

        // Feed 40 rounds of post-Wave-64 measured latencies for k=0..7 and verify smooth convergence.
        float prev_err = 1e9f;
        bool monotonic_drop = true;
        for (int step = 0; step < 40; ++step) {
            for (int k = 0; k <= 7; ++k) {
                live.observe_verify_latency(k, w64_exact[k]);
            }
            const float err = std::fabs(live.verify_cost(4) - w64_exact[4]) +
                              std::fabs(live.verify_cost(6) - w64_exact[6]);
            if (err > prev_err + 1e-5f) monotonic_drop = false;
            prev_err = err;
        }
        check(monotonic_drop, "EMA converges monotonically toward live post-Wave-64 latencies");
        for (int k = 0; k <= 7; ++k) {
            check_near(live.verify_cost(k), w64_exact[k], 0.05, "EMA converged within 0.05 ms of live curve");
        }
        const auto r_after = live.select_dynamic_k_dinkelbach(p_high_code, 7);
        check(r_after.k >= 4, "online EMA calibration automatically unlocks K >= 4 once M=5..8 drop");
        check(r_after.utility > r_w63.utility, "calibrated planner achieves higher throughput");

        // reset_session() preserves learned EMA hardware latency curve!
        const float learned_k6 = live.verify_cost(6);
        live.reset_session();
        check_near(live.verify_cost(6), learned_k6, 1e-5, "reset_session preserves learned verify EMA");

        // load_wave63_defaults() restores Wave-63 defaults.
        live.load_wave63_defaults();
        check_near(live.verify_cost(4), 15.64, 1e-5, "load_wave63_defaults restores M=5=15.64 ms");
    }
}

// ---------------------------------------------------------------------------
// 3. AGSPEC-SAM 8K Window & Cyclic 16K Stream Eviction
// ---------------------------------------------------------------------------

void test_agspec_8k_window_cyclic_16k() {
    std::printf("[3] AGSPEC-SAM 8K session window & cyclic 16K stream\n");
    ag::AgspecConfig def;
    check(def.session_window == 8192, "default session_window raised to 8192");
    check(def.require_corroboration, "2-occurrence corroboration enabled by default");
    check(def.corroboration_min_occ == 2, "corroboration_min_occ == 2");
    check(def.single_occ_min_match == 4, "single_occ_min_match == 4");
    check(def.backoff_min_steps == 2 && def.backoff_max_steps == 256, "backoff range is 2..256");

    // Verify env/config overridable helper and clamping.
    {
        const auto c_low = ag::AgspecConfig::with_session_window(32);
        const auto c_mid = ag::AgspecConfig::with_session_window(4096);
        const auto c_hi  = ag::AgspecConfig::with_session_window(1000000);
        check(c_low.session_window == ag::AgspecConfig::kMinSessionWindow, "window clamp floor");
        check(c_mid.session_window == 4096, "window override 4096");
        check(c_hi.session_window == ag::AgspecConfig::kMaxSessionWindow, "window clamp ceiling");
    }

    // Backward-compatible 9-arg positional aggregate init (matches nemochonk_engine.cu:461).
    {
        const ag::AgspecConfig compat{
            /*session_window=*/2048,
            /*session_slack=*/512,
            /*workspace_cap=*/size_t{1} << 20,
            /*global_cap=*/size_t{1} << 20,
            /*min_match=*/2,
            /*ctx_tail=*/64,
            /*shadow_keep=*/true,
            /*shadow_delete=*/true,
            /*shadow_json=*/true};
        check(compat.session_window == 2048 && compat.require_corroboration,
              "9-arg aggregate init stays source-compatible with nemochonk_engine.cu");
    }

    // Cyclic 16K stream: unique 4-token markers placed throughout a 16,384-token stream.
    // Tokens inside the trailing 8192 window (including distances 3000..7500 back, beyond the
    // old 2048 window!) MUST remain retrievable; tokens in the evicted first ~7000 MUST be gone.
    ag::AgspecCorpus corp;
    constexpr size_t kStreamLen = 16384;
    std::vector<int32_t> stream(kStreamLen);
    // Construct stream with unique non-repeating 4-grams (token IDs encode block index)
    // so eviction vs retention is 100% deterministic with zero hash/random collisions.
    for (size_t i = 0; i < kStreamLen; ++i) {
        stream[i] = static_cast<int32_t>(1000 + i);
    }
    bool bound_ok = true;
    for (size_t i = 0; i < kStreamLen; ++i) {
        corp.session_append(stream[i]);
        if (corp.session().size() >= corp.config().session_window + corp.config().session_slack) {
            bound_ok = false;
        }
    }
    check(bound_ok, "16K stream keeps session size strictly below window + slack");
    check(corp.session().size() >= 8192, "session retains at least 8192 trailing tokens");
    check(corp.session().memory_bytes() < 1024u * 1024u, "8K session SAM stays bounded (< 1 MiB RAM, 0 B VRAM)");

    std::array<ag::Candidate, ag::kMaxRetrieveK> cands{};
    // Check markers at distances 7500, 5000, 3000, 1000 back from end (all inside 8K window,
    // first three were evicted under old 2K window!).
    for (size_t back : {size_t{7500}, size_t{5000}, size_t{3000}, size_t{1000}}) {
        const size_t pos = kStreamLen - back;
        const size_t n = corp.retrieve(stream.data() + pos, 4, 4, 8, cands.data());
        check(n >= 1 && cands[0].tier == ag::Tier::Session && cands[0].tok[0] == stream[pos + 4],
              "8K window retains and retrieves marker inside trailing 8192 tokens");
    }
    // Check markers from the evicted head (positions 0, 2000, 4000, 6000) are evicted.
    for (size_t pos : {size_t{0}, size_t{2000}, size_t{4000}, size_t{6000}}) {
        check(corp.session().find(stream.data() + pos, 4) < 0,
              "16K cyclic stream evicts markers older than 8K ring");
        check(corp.retrieve(stream.data() + pos, 4, 4, 8, cands.data()) == 0,
              "evicted markers produce zero drafts");
    }
    std::printf("    16K stream final size=%zu mem=%zu B (%.1f B/tok)\n",
                corp.session().size(), corp.session().memory_bytes(),
                static_cast<double>(corp.session().memory_bytes()) / static_cast<double>(corp.session().size()));
}

// ---------------------------------------------------------------------------
// 4. ArcFlash 0067 2-Occurrence Corroboration
// ---------------------------------------------------------------------------

void test_two_occ_corroboration() {
    std::printf("[4] ArcFlash 0067 2-occurrence corroboration\n");
    ag::AgspecCorpus corp;
    std::array<ag::Candidate, ag::kMaxRetrieveK> cands{};

    // Insert a single occurrence of pattern [10, 20, 30, 40, 50, 60].
    const int32_t seq1[] = {10, 20, 30, 40, 50, 60};
    corp.session_append(seq1, 6);

    // 1-occ 2-token coincidence [10, 20] -> MUST be rejected!
    {
        const int32_t ctx2[] = {10, 20};
        check(corp.retrieve(ctx2, 2, 4, 8, cands.data()) == 0,
              "rejects noisy 1-occurrence 2-token match");
    }
    // 1-occ 3-token match [10, 20, 30] -> MUST be rejected (< 4 tokens and occ == 1)!
    {
        const int32_t ctx3[] = {10, 20, 30};
        check(corp.retrieve(ctx3, 3, 4, 8, cands.data()) == 0,
              "rejects noisy 1-occurrence 3-token match");
    }
    // 1-occ 4-token match [10, 20, 30, 40] -> MUST be accepted (len >= 4)!
    {
        const int32_t ctx4[] = {10, 20, 30, 40};
        const size_t n = corp.retrieve(ctx4, 4, 4, 8, cands.data());
        check(n == 1 && cands[0].match_len == 4 && cands[0].occ == 1 && cands[0].tok[0] == 50,
              "accepts 1-occurrence >= 4-token match");
    }

    // Add a second occurrence of [10, 20, 30, 40] separated by unrelated tokens -> now occ == 2!
    const int32_t sep_and_seq2[] = {900, 901, 902, 10, 20, 77, 88};
    corp.session_append(sep_and_seq2, 7);

    // Now [10, 20] has occ == 2 -> MUST be accepted even at length 2!
    {
        const int32_t ctx2[] = {10, 20};
        const size_t n = corp.retrieve(ctx2, 2, 4, 8, cands.data());
        check(n == 1 && cands[0].match_len == 2 && cands[0].occ >= 2 && cands[0].tok[0] == 30,
              "accepts corroborated 2-occurrence 2-token match");
    }

    // Suffix-link fallback: [902, 10, 20] occurs once (len 3, occ 1 -> rejected),
    // its suffix link [10, 20] has len 2, occ 2 -> STILL accepted via link traversal!
    {
        const int32_t ctx_fb[] = {902, 10, 20};
        const size_t n = corp.retrieve(ctx_fb, 3, 4, 8, cands.data());
        check(n == 1 && cands[0].match_len == 2 && cands[0].occ >= 2,
              "suffix-link fallback recovers corroborated 2-occ shorter suffix");
    }

    // Opt-out flag allows legacy uncorroborated retrieval when explicitly configured.
    {
        ag::AgspecConfig legacy;
        legacy.require_corroboration = false;
        ag::AgspecCorpus lcorp(legacy);
        lcorp.session_append(seq1, 6);
        const int32_t ctx2[] = {10, 20};
        check(lcorp.retrieve(ctx2, 2, 4, 8, cands.data()) == 1,
              "require_corroboration=false preserves legacy 1-occ 2-tok retrieval");
    }
}

// ---------------------------------------------------------------------------
// 5. Exponential Miss Backoff (2 -> 4 -> 8 -> ... -> 256) & Reset on Hit / Block
// ---------------------------------------------------------------------------

void test_exponential_backoff() {
    std::printf("[5] Exponential miss backoff (2..256) & reset on hit / block ingestion\n");
    ag::MissBackoffController bo;
    check(!bo.is_backing_off() && bo.current_interval() == 0, "backoff starts clear");

    const uint32_t expected_intervals[] = {2, 4, 8, 16, 32, 64, 128, 256, 256};

    // Full-sequence verification 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 256.
    uint64_t total_expected_skips = 0;
    for (uint32_t want : expected_intervals) {
        check(bo.should_attempt(), "step is armed before miss");
        bo.observe(0, 3);  // 0 accepted out of 3 drafted -> miss
        check(bo.current_interval() == want, "interval matches 2..256 schedule");
        check(bo.remaining() == want, "cooldown initialized to interval");
        for (uint32_t s = 0; s < want; ++s) {
            check(!bo.should_attempt(), "suppressed during backoff window");
        }
        total_expected_skips += want;
        check(!bo.is_backing_off() && bo.remaining() == 0, "cooldown cleared after exact skips");
    }
    check(bo.suppressed_steps() >= total_expected_skips, "suppressed_steps counter accurate");

    // Reset immediately on verified hit while deep in backoff (interval == 256).
    check(bo.should_attempt(), "ready after 256 skips");
    bo.observe(0, 3);
    check(bo.current_interval() == 256 && bo.remaining() == 256, "re-armed at 256");
    bo.observe(1, 3);  // 1 accepted -> HIT!
    check(!bo.is_backing_off() && bo.current_interval() == 0 && bo.remaining() == 0 &&
              bo.consecutive_misses() == 0,
          "verified hit resets backoff immediately");
    check(bo.should_attempt(), "next step immediately allowed after hit");

    // End-to-end AgspecCorpus gated retrieval + reset on hit and on tool/file block ingestion.
    {
        ag::AgspecCorpus corp;
        const int32_t block[] = {100, 101, 102, 103, 104, 105, 106, 107};
        corp.session_append(block, 8);
        const int32_t ctx[] = {100, 101, 102, 103};
        std::array<ag::Candidate, ag::kMaxRetrieveK> cands{};

        check(corp.retrieve_gated(ctx, 4, 4, 8, cands.data()) == 1, "initial gated retrieve succeeds");
        corp.observe_draft_outcome(0, 3);  // miss -> backoff 2
        check(corp.backoff().current_interval() == 2, "corpus backoff armed to 2 on miss");
        check(corp.retrieve_gated(ctx, 4, 4, 8, cands.data()) == 0, "suppressed step 1/2");
        check(corp.retrieve_gated(ctx, 4, 4, 8, cands.data()) == 0, "suppressed step 2/2");
        check(corp.retrieve_gated(ctx, 4, 4, 8, cands.data()) == 1, "allowed again on step 3");

        // Trigger miss -> backoff 4, then ingest a new tool block -> resets immediately!
        corp.observe_draft_outcome(0, 3);
        check(corp.backoff().current_interval() == 4 && corp.backoff().remaining() == 4,
              "second miss doubles corpus backoff to 4");
        const int32_t tool_blk[] = {500, 501, 502, 503, 504, 505};
        corp.ingest_tool_block(tool_blk, 6);
        check(!corp.backoff().is_backing_off() && corp.backoff().current_interval() == 0,
              "ingest_tool_block clears miss backoff immediately");
        check(corp.retrieve_gated(ctx, 4, 4, 8, cands.data()) == 1,
              "gated retrieve immediately succeeds after tool block ingestion");

        // Trigger miss -> backoff 2, then add_workspace_tokens -> resets immediately!
        corp.observe_draft_outcome(0, 3);
        check(corp.backoff().remaining() == 2, "backoff re-armed to 2");
        check(corp.add_workspace_tokens(tool_blk, 6), "add_workspace_tokens succeeds");
        check(!corp.backoff().is_backing_off() && corp.backoff().current_interval() == 0,
              "add_workspace_tokens clears miss backoff immediately");

        // Trigger miss -> backoff 2, then add_workspace_file -> resets immediately!
        corp.observe_draft_outcome(0, 3);
        check(corp.backoff().remaining() == 2, "backoff re-armed to 2");
        auto simple_tok = [](std::string_view sv, std::vector<int32_t>& out) {
            for (char c : sv) out.push_back(static_cast<int32_t>(static_cast<unsigned char>(c)) + 10);
        };
        check(corp.add_workspace_file("int x = 42;\n", simple_tok), "add_workspace_file succeeds");
        check(!corp.backoff().is_backing_off() && corp.backoff().current_interval() == 0,
              "add_workspace_file clears miss backoff immediately");
    }
}

// ---------------------------------------------------------------------------
// 6. SpecSplice MTP-4b Auto-Splice Helper (Fill 1..2 SAM Tokens to K=3 / M=4)
// ---------------------------------------------------------------------------

void test_spec_splice_m4_fill() {
    std::printf("[6] SpecSplice MTP-4b auto-splice helper (K=3 / M=4 fill, TVD=0)\n");

    // 6a. Planning signal tests.
    {
        const auto p0 = ag::plan_mtp_splice_fill(0, 7);
        check(!p0.needs_mtp_fill && p0.mtp_pad_needed == 0 && p0.target_k == 0,
              "sam_k=0 does not request MTP splice pad");

        const auto p1 = ag::plan_mtp_splice_fill(1, 7);
        check(p1.needs_mtp_fill && p1.sam_tokens == 1 && p1.mtp_pad_needed == 2 && p1.target_k == 3,
              "sam_k=1 requests 2 MTP-4b pad tokens to fill K=3 (M=4)");

        const auto p2 = ag::plan_mtp_splice_fill(2, 7);
        check(p2.needs_mtp_fill && p2.sam_tokens == 2 && p2.mtp_pad_needed == 1 && p2.target_k == 3,
              "sam_k=2 requests 1 MTP-4b pad token to fill K=3 (M=4)");

        const auto p3 = ag::plan_mtp_splice_fill(3, 7);
        check(!p3.needs_mtp_fill && p3.sam_tokens == 3 && p3.mtp_pad_needed == 0 && p3.target_k == 3,
              "sam_k=3 already hits K=3 (M=4), no MTP fill needed");

        const auto p6 = ag::plan_mtp_splice_fill(6, 7);
        check(!p6.needs_mtp_fill && p6.sam_tokens == 6 && p6.mtp_pad_needed == 0 && p6.target_k == 6,
              "sam_k=6 preserves full SAM chain without MTP pad");

        const auto pcap = ag::plan_mtp_splice_fill(1, 2);
        check(pcap.needs_mtp_fill && pcap.mtp_pad_needed == 1 && pcap.target_k == 2,
              "max_k=2 caps target_k cleanly");
    }

    // 6b. Linear chain splice (SAM continuation + MTP-4b continuation padding to K=3 / M=4).
    {
        const int32_t sam1[]   = {42};
        const int32_t mtp[]    = {101, 102, 103};
        const float   probs[]  = {0.82f, 0.74f, 0.60f};
        const auto c1 = ag::splice_sam_pad_mtp_chain(sam1, 1, 0.90f, mtp, 3, probs, 7);
        check(c1.total_k == 3 && c1.sam_k == 1 && c1.mtp_k == 2 && c1.padded_to_target,
              "1 SAM + 2 MTP-4b pads cleanly to K=3 (M=4)");
        check(c1.tokens[0] == 42 && c1.tokens[1] == 101 && c1.tokens[2] == 102,
              "spliced tokens match [sam_0, mtp_0, mtp_1]");
        check(c1.source[0] == ag::kSrcCpu && c1.source[1] == ag::kSrcNeural && c1.source[2] == ag::kSrcNeural,
              "source tags distinguish SAM prefix from MTP-4b pad");
        check(c1.s_hat[0] >= c1.s_hat[1] && c1.s_hat[1] >= c1.s_hat[2] && c1.s_hat[2] > 0.0f,
              "spliced chain survival is monotone non-increasing");

        const int32_t sam2[] = {42, 43};
        const auto c2 = ag::splice_sam_pad_mtp_chain(sam2, 2, 0.88f, mtp, 3, probs, 7);
        check(c2.total_k == 3 && c2.sam_k == 2 && c2.mtp_k == 1 && c2.padded_to_target,
              "2 SAM + 1 MTP-4b pads cleanly to K=3 (M=4)");
        check(c2.tokens[0] == 42 && c2.tokens[1] == 43 && c2.tokens[2] == 101,
              "spliced tokens match [sam_0, sam_1, mtp_0]");
        check(c2.source[0] == ag::kSrcCpu && c2.source[1] == ag::kSrcCpu && c2.source[2] == ag::kSrcNeural,
              "2 SAM + 1 MTP source tags exact");

        const int32_t sam4[] = {42, 43, 44, 45};
        const auto c4 = ag::splice_sam_pad_mtp_chain(sam4, 4, 0.92f, mtp, 3, probs, 7);
        check(c4.total_k == 4 && c4.sam_k == 4 && c4.mtp_k == 0 && !c4.padded_to_target,
              "4 SAM tokens pass through unpadded");
    }

    // 6c. Prefix-trie deduplicated tree splice via SpecSpliceBuilder::build_sam_mtp_m4_tree.
    {
        ag::SpecSpliceBuilder builder;
        ag::HybridTree tree;

        // Case 1: 2 SAM tokens [10, 11] + 3 disjoint MTP-4b nodes [20 -> 21 -> 22] => K=3 (M=4).
        const int32_t sam2[] = {10, 11};
        const ag::NeuralNode mtp_disjoint[] = {
            {-1, 20, 0.80f}, {0, 21, 0.60f}, {1, 22, 0.40f}
        };
        const size_t n1 = builder.build_sam_mtp_m4_tree(sam2, 2, 0.85f, mtp_disjoint, 3, tree, 3);
        check(n1 == 3 && tree.n == 3 && ag::verify_tree(tree),
              "tree splice fills 2 SAM + 1 MTP to valid ancestor-closed K=3 (M=4)");
        bool has_10 = false, has_11 = false, has_20 = false;
        for (uint32_t i = 0; i < tree.n; ++i) {
            if (tree.token[i] == 10) has_10 = true;
            if (tree.token[i] == 11) has_11 = true;
            if (tree.token[i] == 20) has_20 = true;
        }
        check(has_10 && has_11 && has_20, "retains both SAM tokens + top MTP root token");

        // Case 2: 1 SAM token [10] + overlapping MTP-4b chain [10 -> 11 -> 12] => deduped K=3 (M=4)!
        const int32_t sam1[] = {10};
        const ag::NeuralNode mtp_overlap[] = {
            {-1, 10, 0.85f}, {0, 11, 0.70f}, {1, 12, 0.55f}
        };
        const size_t n2 = builder.build_sam_mtp_m4_tree(sam1, 1, 0.85f, mtp_overlap, 3, tree, 3);
        check(n2 == 3 && tree.n == 3 && ag::verify_tree(tree),
              "overlapping 1 SAM + 3 MTP deduplicates cleanly into K=3 (M=4)");
        check(tree.dup_edges_merged >= 1, "overlapping root edge counted as merged duplicate");
        check(tree.token[0] == 10 && tree.token[1] == 11 && tree.token[2] == 12 &&
                  tree.source[0] == (ag::kSrcNeural | ag::kSrcCpu),
              "shared SAM+MTP root carries both source bits and extends via MTP to K=3");

        // Case 3: 2 SAM tokens [10, 11] + overlapping MTP [10 -> 11 -> 12] => deduped K=3 (M=4)!
        const size_t n3 = builder.build_sam_mtp_m4_tree(sam2, 2, 0.85f, mtp_overlap, 3, tree, 3);
        check(n3 == 3 && tree.n == 3 && ag::verify_tree(tree) && tree.dup_edges_merged >= 2,
              "overlapping 2 SAM + 3 MTP deduplicates both shared edges and pads slot 3 from MTP");
    }
}

}  // namespace

int main() {
    test_wave63_defaults_and_dominance();
    test_post_wave64_unlock_and_ema();
    test_agspec_8k_window_cyclic_16k();
    test_two_occ_corroboration();
    test_exponential_backoff();
    test_spec_splice_m4_fill();
    std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails != 0 ? 1 : 0;
}
