#include "nemochonk_batch_pareto.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace hf::nemochonk::batch_pareto;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

bool approx(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

void test_batch_planner_pareto() {
    std::cout << "=== Test 1: SharedPrefixBatchPlanner Pareto front ===\n";

    // Best-of-8 @ 312 MiB free VRAM -> (B=8, M=4)
    auto p312 = SharedPrefixBatchPlanner::plan(
        312.0, BatchMode::SharedPrefixBestOfN, 8192, true, 0.68);
    check(p312.feasible, "Best-of-8 @ 312 MiB must be feasible");
    check(p312.batch_size == 8, "Best-of-8 @ 312 MiB selects B=8");
    check(p312.verify_tokens_m == 4, "Best-of-8 @ 312 MiB selects M=4");
    check(p312.total_vram_mib <= 312.0 - 16.0, "Best-of-8 @ 312 MiB respects safety margin");
    check(p312.shadow_dtype == GdpStateDtype::Fp16, "Shadow GDP state must be strictly FP16");
    check(p312.used_fp32_anchor, "Stream 0 uses FP32 anchor");

    // Exact Core-v6 GDP-H3 accounting check for (B=8, M=4):
    //   Stream 0 FP32 anchor (30.19) + 7 * FP16 (16.1) + 8 * 4 * 0.85 = 170.09 MiB
    check(approx(p312.total_vram_mib, 170.09, 1e-6),
          "Exact Core-v6 footprint for (B=8, M=4) with FP32 anchor == 170.09 MiB");

    // Best-of-8 @ 532 MiB free VRAM -> (B=8, M=4)
    auto p532 = SharedPrefixBatchPlanner::plan(
        532.0, BatchMode::SharedPrefixBestOfN, 32768, true, 0.72);
    check(p532.feasible && p532.batch_size == 8 && p532.verify_tokens_m == 4,
          "Best-of-8 @ 532 MiB selects (B=8, M=4)");
    check(p532.total_vram_mib <= 532.0 - 16.0, "Best-of-8 @ 532 MiB respects safety margin");

    // Independent 4-Agent Chats -> (B=4, M=4)
    auto p_ind = SharedPrefixBatchPlanner::plan(
        312.0, BatchMode::IndependentChats, 4096, true, 0.65);
    check(p_ind.feasible && p_ind.batch_size == 4 && p_ind.verify_tokens_m == 4,
          "Independent 4-Agent Chats selects (B=4, M=4)");
    check(approx(p_ind.total_vram_mib, 30.19 + 3.0 * 16.1 + 4.0 * 4.0 * 0.85, 1e-6),
          "Exact Core-v6 footprint for (B=4, M=4) == 92.09 MiB");

    // Tight VRAM: 120 MiB -> gracefully scales down from B=8 to (B=4, M=4)
    auto p120 = SharedPrefixBatchPlanner::plan(
        120.0, BatchMode::SharedPrefixBestOfN, 4096, false, 0.68);
    check(p120.feasible, "Best-of-N @ 120 MiB must be feasible");
    check(p120.batch_size == 4 && p120.verify_tokens_m == 4,
          "Best-of-N @ 120 MiB falls back cleanly to (B=4, M=4)");
    check(p120.total_vram_mib <= 120.0 - 16.0, "Best-of-N @ 120 MiB respects safety margin");

    // Very tight VRAM: 75 MiB -> falls back to (B=2, M=4)
    auto p75 = SharedPrefixBatchPlanner::plan(
        75.0, BatchMode::SharedPrefixBestOfN, 4096, false, 0.68);
    check(p75.feasible && p75.batch_size == 2 && p75.verify_tokens_m == 4,
          "Best-of-N @ 75 MiB falls back cleanly to (B=2, M=4)");
    check(p75.total_vram_mib <= 75.0 - 16.0, "Best-of-N @ 75 MiB respects safety margin");

    std::cout << "  (8,4) total_vram=" << p312.total_vram_mib
              << " MiB | (4,4) total_vram=" << p_ind.total_vram_mib
              << " MiB | (2,4) total_vram=" << p75.total_vram_mib << " MiB\n";
}

void test_batch_planner_acceptance_and_oom_guard() {
    std::cout << "=== Test 2: Acceptance scaling, M=6 rejection & OOM guard ===\n";

    // Low acceptance (<0.55) -> M=2
    auto p_low = SharedPrefixBatchPlanner::plan(
        312.0, BatchMode::SharedPrefixBestOfN, 4096, false, 0.42);
    check(p_low.feasible && p_low.batch_size == 8 && p_low.verify_tokens_m == 2,
          "Low acceptance (<0.55) selects M=2");

    // High acceptance (>0.78) with B >= 4 -> rejects M=6 and caps at M=4
    auto p_hi_b8 = SharedPrefixBatchPlanner::plan(
        312.0, BatchMode::SharedPrefixBestOfN, 4096, false, 0.88);
    check(p_hi_b8.feasible && p_hi_b8.batch_size == 8 && p_hi_b8.verify_tokens_m == 4,
          "High acceptance (>0.78) with B=8 caps M at 4");
    check(p_hi_b8.rejected_m6_for_expert_union,
          "rejected_m6_for_expert_union flag set for B=8");

    auto p_hi_b4 = SharedPrefixBatchPlanner::plan(
        312.0, BatchMode::IndependentChats, 4096, false, 0.88);
    check(p_hi_b4.feasible && p_hi_b4.batch_size == 4 && p_hi_b4.verify_tokens_m == 4,
          "High acceptance (>0.78) with B=4 caps M at 4");
    check(p_hi_b4.rejected_m6_for_expert_union,
          "rejected_m6_for_expert_union flag set for B=4");

    // High acceptance (>0.78) with B <= 2 -> allows M=6
    BatchPlanRequest req_b2;
    req_b2.free_vram_mib = 312.0;
    req_b2.mode = BatchMode::SharedPrefixBestOfN;
    req_b2.mtp_accept_rate = 0.88;
    req_b2.max_batch_override = 2;
    auto p_hi_b2 = SharedPrefixBatchPlanner::plan(req_b2);
    check(p_hi_b2.feasible && p_hi_b2.batch_size == 2 && p_hi_b2.verify_tokens_m == 6,
          "High acceptance (>0.78) with B=2 allows M=6");
    check(!p_hi_b2.rejected_m6_for_expert_union,
          "rejected_m6_for_expert_union must be false for B=2");

    // Strict OOM guard across 1,000 randomized budgets, modes, and acceptance rates
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> vram_dist(0.0, 640.0);
    std::uniform_real_distribution<double> acc_dist(0.0, 1.0);
    std::uniform_real_distribution<double> margin_dist(0.0, 48.0);
    std::uniform_int_distribution<int> mode_dist(0, 1);

    bool all_oom_safe = true;
    bool all_m6_safe = true;
    for (int i = 0; i < 1000; ++i) {
        BatchPlanRequest r;
        r.free_vram_mib = vram_dist(rng);
        r.mode = (mode_dist(rng) == 0) ? BatchMode::SharedPrefixBestOfN
                                       : BatchMode::IndependentChats;
        r.mtp_accept_rate = acc_dist(rng);
        r.safety_margin_mib = margin_dist(rng);
        r.stream0_fp32_anchor = (i % 2 == 0);
        r.post_p4_savings_enabled = (i % 3 == 0);

        auto res = SharedPrefixBatchPlanner::plan(r);
        if (res.feasible) {
            if (res.total_vram_mib > r.free_vram_mib - r.safety_margin_mib + 1e-9) {
                all_oom_safe = false;
            }
            if (res.batch_size >= 4 && res.verify_tokens_m >= 6) {
                all_m6_safe = false;
            }
        }
    }
    check(all_oom_safe, "OOM guard holds across 1,000 randomized budgets");
    check(all_m6_safe, "M=6 never selected for B>=4 across 1,000 randomized configs");
}

void test_shared_prefix_fork_table() {
    std::cout << "=== Test 3: SharedPrefixForkTable ===\n";

    SharedPrefixForkTable table(65536, 8);
    check(table.prefix_token_count() == 65536, "Prefix token count preserved");
    check(table.prefix_kv_copies() == 1, "Zero prefix KV duplication (1 copy)");
    check(table.duplicated_prefix_tokens() == 0, "Zero duplicated prefix tokens");
    check(table.active_count() == 8, "All 8 streams initially active");
    check(table.active_mask() == 0xFFULL, "Active mask == 0xFF");

    for (uint32_t s = 0; s < 8; ++s) {
        check(table.append_suffix_tokens(s, 10 + s), "Append suffix succeeds for active stream");
    }
    check(table.total_suffix_tokens() == (10 + 11 + 12 + 13 + 14 + 15 + 16 + 17),
          "Total suffix token count exact");
    check(table.total_physical_kv_tokens() == 65536 + table.total_suffix_tokens(),
          "Physical KV = 1 shared prefix + sum(suffixes)");

    // Stream 3 wins early -> streams {0,1,2,4,5,6,7} cancelled immediately
    const uint64_t cancelled = table.cancel_others_on_winner(3);
    check(cancelled == (0xFFULL & ~(1ULL << 3)), "All non-winner streams cancelled");
    check(table.has_winner() && table.winner_stream_id() == 3, "Winner recorded as stream 3");
    check(table.active_count() == 0, "No active streams left after winner");
    check(table.stream(3).is_winner && !table.stream(3).cancelled, "Winner state exact");
    check(table.stream(5).cancelled && !table.stream(5).is_winner, "Loser state exact");
    check(!table.append_suffix_tokens(5, 4), "Appending to cancelled stream rejected");
    check(table.cancel_others_on_winner(1) == 0, "Second winner declaration is a no-op");
}

void test_lm_head_tiered_layout() {
    std::cout << "=== Test 4: LmHeadTieredLayout (147,456 vocab, 1,152 WGs) ===\n";

    auto u6 = LmHeadTieredLayout::from_preset(LmHeadPreset::Uniform6);
    auto u5 = LmHeadTieredLayout::from_preset(LmHeadPreset::Uniform5);
    auto opus = LmHeadTieredLayout::from_preset(LmHeadPreset::Opus50_0_50);
    auto gem = LmHeadTieredLayout::from_preset(LmHeadPreset::Gemini20_60_20);
    auto agg = LmHeadTieredLayout::from_preset(LmHeadPreset::Aggressive12_38_50);

    // Exact WG counts summing to 1,152
    check(u6.g6_wg() == 1152 && u6.g5_wg() == 0 && u6.g4_wg() == 0, "Uniform6 WG split");
    check(opus.g6_wg() == 576 && opus.g5_wg() == 0 && opus.g4_wg() == 576,
          "Opus50_0_50 WG split (576/0/576)");
    check(gem.g6_wg() == 230 && gem.g5_wg() == 692 && gem.g4_wg() == 230,
          "Gemini20_60_20 WG split (230/692/230)");
    check(gem.g6_end_wg() == 230 && gem.g5_end_wg() == 922,
          "Gemini20_60_20 cumulative boundaries (230/922)");
    check(agg.g6_wg() == 138 && agg.g5_wg() == 438 && agg.g4_wg() == 576,
          "Aggressive12_38_50 WG split (138/438/576)");
    check(agg.g6_end_wg() == 138 && agg.g5_end_wg() == 576,
          "Aggressive12_38_50 cumulative boundaries (138/576)");

    // Average bpw and exact net VRAM savings
    check(approx(u6.average_bpw(), 6.0, 1e-6), "Uniform6 avg bpw == 6.0");
    check(approx(opus.average_bpw(), 5.0, 1e-6), "Opus50_0_50 avg bpw == 5.0");
    check(approx(gem.average_bpw(), 5.0, 1e-6), "Gemini20_60_20 avg bpw == 5.0");
    check(approx(agg.average_bpw(), 4.6197916, 1e-4), "Aggressive12_38_50 avg bpw ~= 4.62");

    check(approx(LmHeadTieredLayout::inv_perm_kib(), 576.0, 1e-6), "inv_perm footprint == 576 KiB");
    check(approx(opus.net_vram_savings_mib(), 53.44, 0.05),
          "Opus50_0_50 net VRAM savings == 53.44 +/- 0.05 MiB");
    check(approx(gem.net_vram_savings_mib(), 53.44, 0.05),
          "Gemini20_60_20 net VRAM savings == 53.44 +/- 0.05 MiB");

    // Workgroup-uniform tier lookup boundaries
    check(gem.tier_for_wg(0) == LmHeadTier::Tier6Bpw, "WG 0 is 6 bpw");
    check(gem.tier_for_wg(229) == LmHeadTier::Tier6Bpw, "WG 229 is 6 bpw");
    check(gem.tier_for_wg(230) == LmHeadTier::Tier5Bpw, "WG 230 is 5 bpw");
    check(gem.tier_for_wg(921) == LmHeadTier::Tier5Bpw, "WG 921 is 5 bpw");
    check(gem.tier_for_wg(922) == LmHeadTier::Tier4Bpw, "WG 922 is 4 bpw");
    check(gem.tier_for_wg(1151) == LmHeadTier::Tier4Bpw, "WG 1151 is 4 bpw");

    // Zipf importance distribution over all 147,456 tokens
    std::vector<float> importance(kVocabSize, 0.0f);
    std::vector<double> probs(kVocabSize, 0.0);
    double prob_sum = 0.0;
    for (uint32_t i = 0; i < kVocabSize; ++i) {
        // Scrambled Zipf so sorting actually has non-trivial work to do
        const uint32_t rank = (i < 1000) ? i : (1000 + ((i - 1000) * 7919u) % (kVocabSize - 1000));
        const double w = 1.0 / std::pow(static_cast<double>(rank + 1), 1.07);
        importance[i] = static_cast<float>(w);
        probs[i] = w;
        prob_sum += w;
    }
    for (double& p : probs) {
        p /= prob_sum;
    }

    u6.build_permutation(importance, 1000);
    u5.build_permutation(importance, 0);
    opus.build_permutation(importance, 1000);
    gem.build_permutation(importance, 1000);
    agg.build_permutation(importance, 1000);

    // Exact bijection checks
    check(u6.verify_bijection(), "Uniform6 perm/inv_perm bijection");
    check(opus.verify_bijection(), "Opus50_0_50 perm/inv_perm bijection");
    check(gem.verify_bijection(), "Gemini20_60_20 perm/inv_perm bijection");
    check(agg.verify_bijection(), "Aggressive12_38_50 perm/inv_perm bijection");

    // ALL special tokens [0, 1000) strictly in 6 bpw tier
    check(u6.all_special_tokens_in_tier6(1000), "Uniform6 pins [0,1000) in 6 bpw");
    check(opus.all_special_tokens_in_tier6(1000), "Opus50_0_50 pins [0,1000) in 6 bpw");
    check(gem.all_special_tokens_in_tier6(1000), "Gemini20_60_20 pins [0,1000) in 6 bpw");
    check(agg.all_special_tokens_in_tier6(1000), "Aggressive12_38_50 pins [0,1000) in 6 bpw");

    // Monotonic expected KL ordering: Uniform6 < Gemini20_60_20 < Uniform5
    const double kl_u6 = u6.expected_kl_proxy(probs);
    const double kl_gem = gem.expected_kl_proxy(probs);
    const double kl_u5 = u5.expected_kl_proxy(probs);
    check(kl_u6 < kl_gem && kl_gem < kl_u5,
          "Expected KL strictly monotonic: Uniform6 < Gemini20_60_20 < Uniform5");

    std::cout << "  inv_perm=" << LmHeadTieredLayout::inv_perm_kib()
              << " KiB | net_savings(5.0 bpw)=" << gem.net_vram_savings_mib()
              << " MiB | KL(U6)=" << kl_u6
              << " < KL(Gem20/60/20)=" << kl_gem
              << " < KL(U5)=" << kl_u5 << "\n";
}

} // namespace

int main() {
    try {
        test_batch_planner_pareto();
        test_batch_planner_acceptance_and_oom_guard();
        test_shared_prefix_fork_table();
        test_lm_head_tiered_layout();
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] Unhandled exception: " << e.what() << "\n";
        return 2;
    }

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed\n";
    return (g_failed == 0) ? 0 : 1;
}
