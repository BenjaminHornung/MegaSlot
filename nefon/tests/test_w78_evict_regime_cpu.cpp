// Wave-78 Track 2 — CPU-only regression tests for the server planners (0% GPU, no model weights).
//
// Covers three Neon #4 long-context decode bugs on the live :4481 profile (335,255 tokens, effort=max):
//   E1  CostBasedDraftPlanner kept one regime-wide T_m1 / C_verify table, so a short chat's 11 ms
//       T_m1 made the k=0 floor falsely beat M=4 once C_verify[3] climbed to 53 ms after the
//       163,840-token spill, dropping 335K chats into the ~50 ms M=1 cliff (Bug V1) repeatedly.
//       Fix: per-context-regime cost tables (set_context_regime) + proportional T_m1 rescale.
//   E2  LiveTokenSAM::build(history) was suspected of scanning all 335K tokens per turn. The header
//       already bounds the build to its tail window; this pins that contract so it can never regress.
//   V2  effort=max auto tau must be 0.0 so the V4 3x1 loop keeps can_fuse_c2_r3 / fold_m2_wr /
//       v4_fuse_combine unlocked (the adapter policy already says pre_block2_tau = 0 for Max).
//
// Build: g++ -std=gnu++20 -O2 -Wall -Wextra -fsanitize=address,undefined
//        -I nefon/include -I nefon/include/hip_compat nefon/tests/test_w78_evict_regime_cpu.cpp

#include "evict_planner.hpp"
#include "nemochonk_ch_dsg_sam.hpp"
#include "nemochonk_v4_nested_adapter.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

void check_near(float got, float want, const char* what) {
    ++g_checks;
    if (!(std::fabs(got - want) <= 1e-4f)) {
        std::printf("FAIL: %s (got %.6f, want %.6f)\n", what, got, want);
        ++g_fails;
    }
}

using hf::CostBasedDraftPlanner;
using hf::DraftSource;
using Candidate = CostBasedDraftPlanner::Candidate;

constexpr int64_t kShortChat = 1500;      // regime 0 (dense)
constexpr int64_t kHotChat   = 123000;    // regime 1 (hot VRAM tier, ~123K bench length)
constexpr int64_t kSpillChat = 335255;    // regime 2 (spilled, live :4481 335K profile)

// One decode round: pick (source, k), then feed the outcome back at the regime's latencies.
struct Round {
    int  k = 0;
    bool is_probe = false;
};

Round run_round(CostBasedDraftPlanner& p, int accepted_of_3, float verify_ms, float m1_ms) {
    const Candidate cands[1] = {{DraftSource::Mtp, 3}};
    const auto d = p.choose_best(cands, 1, /*allow_probe=*/true);
    if (d.k == 0) {
        p.record_m1(m1_ms);
    } else {
        p.record_outcome(DraftSource::Mtp, d.k, std::min(accepted_of_3, d.k), 1.3f, verify_ms, d.is_probe);
    }
    return Round{d.k, d.is_probe};
}

// 47.9% per-position acceptance (live spec_accept_pct at 335K): pos0 2/3, pos1 1/3, pos2 never.
int acceptance_479(int r) { return (r % 3 == 0) ? 0 : ((r % 3 == 1) ? 1 : 2); }

void warm_short_chat(CostBasedDraftPlanner& p) {
    for (int i = 0; i < 6; ++i) p.record_m1(11.0f);
    for (int i = 0; i < 8; ++i) p.record_outcome(DraftSource::Mtp, 3, 2, 1.3f, 14.0f, false);
}

// ---------------------------------------------------------------------------
// E1: regime bucketing + T_m1 rescale
// ---------------------------------------------------------------------------
void test_e1_335k_after_short_chat_never_hits_m1_cliff() {
    CostBasedDraftPlanner p;
    warm_short_chat(p);
    const float short_m1 = p.t_m1_ms;
    const float short_v3 = p.verify_cost_ms[3];
    check(short_m1 < 11.5f && short_v3 < 14.5f, "E1: short chat warmed T_m1=11 / C_verify[3]=14");

    p.reset_session();
    p.set_context_regime(static_cast<int>(kSpillChat));
    check(p.context_regime() == 2, "E1: 335K prompt selects the spilled bucket");
    check_near(p.t_m1_ms, CostBasedDraftPlanner::kWave63VerifyMs[0],
               "E1: spilled bucket does not inherit the short chat's T_m1");
    check(p.m1_obs == 0u && p.verify_obs[3] == 0u, "E1: spilled bucket does not inherit verify samples");

    int k0 = 0;
    for (int r = 0; r < 80; ++r) {
        if (run_round(p, acceptance_479(r), /*verify_ms=*/53.0f, /*m1_ms=*/50.0f).k == 0) ++k0;
    }
    check(k0 == 0, "E1: 335K chat after a short chat never drops to k=0 (0 M=1 cliff rounds in 80)");
    check(p.verify_cost_ms[3] > 45.0f, "E1: C_verify[3] tracked the sustained 53 ms");
    check(p.t_m1_ms >= CostBasedDraftPlanner::M1_RESCALE_RATIO * 19.0f,
          "E1: T_m1 was rescaled proportionally to the shifted verify curve");
    check(p.utility(DraftSource::Mtp, 3) > p.baseline_utility(), "E1: M=4 beats the k=0 floor at 335K");

    p.reset_session();
    p.set_context_regime(static_cast<int>(kShortChat));
    check_near(p.t_m1_ms, short_m1, "E1: short chat T_m1 restored exactly (no reverse pollution)");
    check_near(p.verify_cost_ms[3], short_v3, "E1: short chat C_verify[3] restored exactly");
}

void test_e1_rescale_alone_fixes_mid_session_spill() {
    // Same request (no regime switch): the hot tier spills mid-generation at 163,840 tokens and
    // C_verify[3] jumps 14 -> 53 ms while T_m1 is warm at 11 ms. The rescale must still prevent the
    // repeated k=0 storms (Neon #4 measured 10/80 cliff rounds before the fix).
    CostBasedDraftPlanner p;
    warm_short_chat(p);
    p.reset_session();
    int k0 = 0;
    for (int r = 0; r < 60; ++r) {
        if (run_round(p, acceptance_479(r), 53.0f, 50.0f).k == 0) ++k0;
    }
    check(k0 == 0, "E1: mid-session spill without a regime switch also never drops to k=0");
}

void test_e1_regime_tables_are_isolated_round_trip() {
    CostBasedDraftPlanner p;
    warm_short_chat(p);                                       // regime 0 warm
    const float short_m1 = p.t_m1_ms;
    p.reset_session();
    p.set_context_regime(static_cast<int>(kSpillChat));       // regime 2
    for (int i = 0; i < 12; ++i) p.record_m1(50.0f);
    for (int i = 0; i < 20; ++i) p.record_outcome(DraftSource::Mtp, 3, 2, 1.3f, 53.0f, false);
    const float spill_m1 = p.t_m1_ms;
    const float spill_v3 = p.verify_cost_ms[3];
    check(spill_m1 > 40.0f && spill_v3 > 45.0f, "E1: spilled bucket warmed at 50 / 53 ms");
    check_near(p.regime_saved_[0].t_m1_ms, short_m1, "E1: slot 0 kept a short-chat-scale T_m1");

    // Alternate requests between the two regimes 5x: every restore must be exact.
    for (int i = 0; i < 5; ++i) {
        p.reset_session();
        p.set_context_regime(static_cast<int>(kSpillChat));
        check_near(p.t_m1_ms, spill_m1, "E1: alternating requests restore spilled T_m1 exactly");
        check_near(p.verify_cost_ms[3], spill_v3, "E1: alternating requests restore spilled C_verify[3] exactly");
        p.reset_session();
        p.set_context_regime(static_cast<int>(kShortChat));
        check(p.t_m1_ms < 11.5f && p.verify_cost_ms[3] < 14.5f,
              "E1: alternating requests restore the short-chat tables exactly");
    }
}

void test_e1_hot_tier_bucket_adapts_without_cross_pollution() {
    CostBasedDraftPlanner p;
    warm_short_chat(p);
    const float short_m1 = p.t_m1_ms;
    p.reset_session();
    p.set_context_regime(static_cast<int>(kHotChat));     // ~123K: hot VRAM tier, M=1 stays cheap
    check(p.context_regime() == 1 && p.m1_obs == 0u, "E1: 123K prompt selects a cold hot-tier bucket");
    // Hot-tier latencies: M=1 = 12 ms, C_verify[3] = 18 ms (merge kernel present on HBM, no cliff).
    // Phase A (47.9% acceptance): M=4 at 18 ms still beats the k=0 floor, so k >= 1 is chosen and
    // M=1 is never needed; T_m1 must stay at the hot-tier scale (no 335K-style lift).
    for (int r = 0; r < 20; ++r) run_round(p, acceptance_479(r), 18.0f, 12.0f);
    check(p.m1_obs == 0u && p.t_m1_ms < 16.0f,
          "E1: hot-tier phase A never needs M=1 and T_m1 stays at the hot-tier scale");
    check(p.verify_cost_ms[3] > 15.0f && p.verify_cost_ms[3] < 21.0f, "E1: hot-tier C_verify[3] converges to ~18 ms");
    // Phase B (0% acceptance): the k=0 floor must win and M=1 must be sampled at its hot-tier cost
    // (bucketing / rescale must never over-suppress a genuinely cheap M=1).
    for (int r = 0; r < 20; ++r) run_round(p, /*accepted_of_3=*/0, 18.0f, 12.0f);
    check(p.m1_obs > 0u, "E1: hot-tier M=1 is sampled once k=0 wins (no over-suppression)");
    check(p.t_m1_ms < 16.0f, "E1: hot-tier T_m1 stays at the hot-tier scale (never the 50 ms cliff)");
    check(p.baseline_utility() > p.utility(DraftSource::Mtp, 3), "E1: hot-tier k=0 floor beats a failing M=4");
    // Neither neighbour bucket was touched.
    check_near(p.regime_saved_[0].t_m1_ms, short_m1, "E1: hot-tier learning left slot 0 untouched");
    check_near(p.regime_saved_[2].t_m1_ms, CostBasedDraftPlanner::kWave63VerifyMs[0],
               "E1: hot-tier learning left slot 2 untouched");
}

void test_e1_rescale_only_on_shape_shift_and_self_corrects() {
    // Healthy Wave-63 curve: never rescaled (a genuinely measured M=1 must win when it is cheaper).
    CostBasedDraftPlanner q;
    for (int i = 0; i < 10; ++i) q.record_outcome(DraftSource::Mtp, 3, 2, 1.3f, 12.68f, false);
    check_near(q.t_m1_ms, CostBasedDraftPlanner::kWave63VerifyMs[0], "E1: healthy curve leaves T_m1 untouched");
    // Sustained 30 ms verify[3]: crosses 1.5x the Wave-63 shape (1.5 * 12.68 = 19.02 ms) -> rescale.
    for (int i = 0; i < 12; ++i) q.record_outcome(DraftSource::Mtp, 3, 2, 1.3f, 30.0f, false);
    check(q.t_m1_ms >= CostBasedDraftPlanner::M1_RESCALE_RATIO * 19.0f, "E1: sustained shift lifts T_m1");
    check_near(q.verify_cost_ms[0], q.t_m1_ms, "E1: verify_cost_ms[0] mirrors T_m1 after rescale");
    // Self-correcting: cheaper real M=1 samples blend T_m1 back down (no lock-in).
    const float lifted = q.t_m1_ms;
    for (int i = 0; i < 8; ++i) q.record_m1(12.0f);
    check(q.m1_obs > 0u && q.t_m1_ms < lifted - 1.0f, "E1: real M=1 samples blend a lifted T_m1 back down");
    // k=0 and garbage never rescale.
    const float before = q.t_m1_ms;
    q.rescale_m1_after_verify_shift(0);
    q.rescale_m1_after_verify_shift(CostBasedDraftPlanner::MAX_K + 1);
    q.verify_cost_ms[3] = std::nanf("");
    q.rescale_m1_after_verify_shift(3);
    check_near(q.t_m1_ms, before, "E1: k=0, out-of-range k and NaN verify never rescale");
}

// ---------------------------------------------------------------------------
// E2: LiveTokenSAM::build is bounded to the tail window (no 335K turn-start scan)
// ---------------------------------------------------------------------------
void test_e2_live_token_sam_build_is_bounded() {
    using hf::nemochonk::ch_dsg::LiveTokenSAM;
    LiveTokenSAM sam;
    // Full-history behaviour when history fits the window.
    {
        std::vector<int64_t> small(5000);
        for (size_t i = 0; i < small.size(); ++i) small[i] = static_cast<int64_t>((i * 7919) % 32000);
        sam.build(small);
        check(sam.corpus_size() == small.size(), "E2: history within the window is indexed in full");
    }
    // 335,255-token history with a unique 6-token needle at 50% depth and one in the tail window.
    std::vector<int64_t> hist(static_cast<size_t>(kSpillChat));
    for (size_t i = 0; i < hist.size(); ++i) hist[i] = static_cast<int64_t>((i * 2654435761u) % 32000);
    const int64_t mid_needle[6]   = {900001, 900002, 900003, 900004, 900005, 900006};
    const int64_t tail_needle[6]  = {910001, 910002, 910003, 910004, 910005, 910006};
    const size_t mid_pos  = hist.size() / 2;
    const size_t tail_pos = hist.size() - 2000;
    std::copy(mid_needle, mid_needle + 6, hist.begin() + static_cast<std::ptrdiff_t>(mid_pos));
    std::copy(tail_needle, tail_needle + 6, hist.begin() + static_cast<std::ptrdiff_t>(tail_pos));
    for (int i = 0; i < 6; ++i) hist[tail_pos + static_cast<size_t>(i) + 6] = 777000 + i;  // tail needle answer

    const auto t0 = std::chrono::steady_clock::now();
    sam.build(hist);
    const double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[e2] LiveTokenSAM::build(335,255 tokens): corpus=%zu states=%zu mem=%.0f KiB in %.1f ms\n",
                sam.corpus_size(), sam.state_count(),
                static_cast<double>(sam.memory_bytes()) / 1024.0, build_ms);

    check(sam.corpus_size() < 20000u, "E2: build(335K) indexes only the tail window (< 20K tokens), never 335K");
    check(sam.corpus_size() >= 15000u, "E2: tail window still covers ~16K+ recent tokens");
    check(sam.memory_bytes() <= sam.max_ram_bytes(), "E2: build(335K) stays inside the 2 MiB host-RAM cap");
    check(build_ms < 2000.0, "E2: build(335K) is bounded (no full 335K scan)");
    // The tail needle (inside the window) is found and continues with its answer; the 50%-depth
    // needle is outside the window by construction (AGSPEC-SAM indexes the tail only).
    int32_t out[8] = {};
    int ml = 0;
    const int64_t tail_q[6] = {910001, 910002, 910003, 910004, 910005, 910006};
    const int n = sam.query_continuation_i64(tail_q, 6, /*min_match_len=*/4, 6, out, &ml);
    check(n == 6 && std::equal(out, out + 6, hist.begin() + static_cast<std::ptrdiff_t>(tail_pos + 6)),
          "E2: needle inside the tail window is retrieved with its continuation");
    // sync() extends incrementally and never rebuilds a longer history.
    const uint64_t compactions_before = sam.compaction_count();
    for (int i = 0; i < 64; ++i) sam.extend(1000 + i);
    check(sam.corpus_size() < 20000u + 64u, "E2: per-step extend keeps the window bounded");
    (void)compactions_before;
}

// ---------------------------------------------------------------------------
// V2: effort=max / persistent V4 policy is unconditional 3x1 (tau = 0)
// ---------------------------------------------------------------------------
void test_v2_max_effort_policy_is_tau0() {
    namespace vn = hf::nemochonk::v4_nested;
    const auto p_max = vn::resolve_v4_effort_policy(vn::V4EffortTier::Max);
    const auto p_per = vn::resolve_v4_effort_policy(vn::V4EffortTier::Persistent);
    check(p_max.k_micro == 3 && p_max.pre_block2_tau == 0.0f, "V2: effort=max policy is 3x1 with tau=0");
    check(p_per.k_micro == 3 && p_per.pre_block2_tau == 0.0f, "V2: persistent policy is 3x1 with tau=0");
    // Gated tiers keep a positive gate tau (early-stop on easy rounds) - unchanged adapter contract.
    // (High is an unconditional 3x1 in the adapter; the server's 0.375 auto tau for it is out of scope.)
    check(vn::resolve_v4_effort_policy(vn::V4EffortTier::Low).pre_block2_tau > 0.0f, "V2: effort=low keeps tau > 0");
    check(vn::resolve_v4_effort_policy(vn::V4EffortTier::Medium).pre_block2_tau > 0.0f, "V2: effort=medium keeps tau > 0");
}

} // namespace

int main() {
    test_e1_335k_after_short_chat_never_hits_m1_cliff();
    test_e1_rescale_alone_fixes_mid_session_spill();
    test_e1_regime_tables_are_isolated_round_trip();
    test_e1_hot_tier_bucket_adapts_without_cross_pollution();
    test_e1_rescale_only_on_shape_shift_and_self_corrects();
    test_e2_live_token_sam_build_is_bounded();
    test_v2_max_effort_policy_is_tau0();
    if (g_fails == 0) {
        std::printf("ok (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("FAILED (%d of %d)\n", g_fails, g_checks);
    return 1;
}
