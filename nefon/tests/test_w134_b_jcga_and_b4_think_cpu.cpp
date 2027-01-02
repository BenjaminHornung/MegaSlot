// ============================================================================
// Wave-134-B / CONTRACT_09: JCGA-EXL3 Dual-Guarded Scale & Cold-Tier Verifier
//   + B4-ZeroWeight-Think Hybrid Exec/AST + MoE-CD Branch Selector &
//     Headroom Controller (0 B extra weights, default OFF)
// (0% GPU, pure C++20, ASan+UBSan -Werror)
//
// Kill-gates:
//   KG-2: [1e-2, 1e2] clamp & NaN/Inf reject (exact 0 fail-closed)
//   KG-3: 1227 fail-closed vs 1228/2601/3324 exact bytes + hit-count ordering
//   KG-4: headroom < 95 MiB @ L <= 2048 & >= 2 active branches after pruning
//   KG-5: 3:1 majority-wrong trap where HybridExecMoeCd picks the 1 passing
//         branch 100 % while blind majority is blocked unless explicitly
//         unlocked with trap_vulnerable=true
//
// Build (standalone):
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -Wpedantic
//       -Inefon/include nefon/tests/test_w134_b_jcga_and_b4_think_cpu.cpp -o /tmp/test_w134b
// ============================================================================

#include "nemochonk_w134_b_jcga_and_b4_think.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) noexcept {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

// ---------------------------------------------------------------------------
// KG-2: JCGA-EXL3 scale clamp [1e-2, 1e2], NaN/Inf reject, exact 0 fail-closed
// ---------------------------------------------------------------------------
void test_kg2_jcga_scale_clamp() {
    using namespace hf::w134b;

    // In-range finite FP16-domain scales accepted (signed diagonals).
    CHECK(validate_jcga_scales(1.0f, 1.0f));
    CHECK(validate_jcga_scales(1.0e-2f, 1.0e2f));         // exact bounds
    CHECK(validate_jcga_scales(-1.0e-2f, -1.0e2f));       // signed bounds
    CHECK(validate_jcga_scales(0.5f, -0.75f));
    CHECK(validate_jcga_scales(99.99f, 0.01001f));

    // Exact 0 rejected fail-closed.
    CHECK(!validate_jcga_scales(0.0f, 1.0f));
    CHECK(!validate_jcga_scales(1.0f, 0.0f));
    CHECK(!validate_jcga_scales(0.0f, 0.0f));
    CHECK(!validate_jcga_scales(-0.0f, 1.0f));

    // Out of range / underflow / overflow rejected.
    CHECK(!validate_jcga_scales(9.999e-3f, 1.0f));        // below lo
    CHECK(!validate_jcga_scales(1.0f, 1.0001e2f + 1.0f)); // above hi
    CHECK(!validate_jcga_scales(1.0e-30f, 1.0f));          // underflow
    CHECK(!validate_jcga_scales(1.0f, 65504.0f));          // FP16 max but outside [1e-2,1e2]
    CHECK(!validate_jcga_scales(-9.0e-3f, -1.0f));
    CHECK(!validate_jcga_scales(-100.01f, 1.0f));

    // NaN / Inf rejected (zero NaN/Inf/underflow/overflow).
    const float nanv = std::numeric_limits<float>::quiet_NaN();
    const float infv = std::numeric_limits<float>::infinity();
    CHECK(!validate_jcga_scales(nanv, 1.0f));
    CHECK(!validate_jcga_scales(1.0f, nanv));
    CHECK(!validate_jcga_scales(infv, 1.0f));
    CHECK(!validate_jcga_scales(1.0f, -infv));
    CHECK(!validate_jcga_scales(nanv, nanv));
    CHECK(!validate_jcga_scales(infv, -infv));

    // Dual-guard: w_opt <= w_base*(1+w_tol) AND h_opt <= h_base + 1e-12.
    CHECK(dual_guard_accept(1.0, 1.0, 1.0, 1.0, 0.0));             // exact equal
    CHECK(dual_guard_accept(1.0, 1.0, 0.9, 0.9, 0.0));             // strict improvement
    CHECK(dual_guard_accept(1.0, 1.0, 1.05, 1.0, 0.05));           // w within tol, h equal
    CHECK(dual_guard_accept(1.0, 1.0, 1.0, 1.0 + 1.0e-12, 0.0));   // h at epsilon boundary
    CHECK(!dual_guard_accept(1.0, 1.0, 1.05 + 1.0e-9, 1.0, 0.05)); // w regression
    CHECK(!dual_guard_accept(1.0, 1.0, 1.0, 1.0 + 2.0e-12, 0.0));  // h regression
    CHECK(!dual_guard_accept(1.0, 1.0, 1.1, 1.1, 0.05));            // both regress

    // Fail-closed on non-finite / negative tolerance / negative NMSE.
    const double dnan = std::numeric_limits<double>::quiet_NaN();
    const double dinf = std::numeric_limits<double>::infinity();
    CHECK(!dual_guard_accept(dnan, 1.0, 1.0, 1.0, 0.0));
    CHECK(!dual_guard_accept(1.0, dinf, 1.0, 1.0, 0.0));
    CHECK(!dual_guard_accept(1.0, 1.0, dnan, 1.0, 0.0));
    CHECK(!dual_guard_accept(1.0, 1.0, 1.0, 1.0, dinf));
    CHECK(!dual_guard_accept(1.0, 1.0, 1.0, 1.0, -0.01)); // negative tol
    CHECK(!dual_guard_accept(-1.0, 1.0, 0.5, 1.0, 0.1));  // negative NMSE fail-closed

    std::printf("[KG-2] JCGA scale clamp + dual-guard: PASS\n");
}

// ---------------------------------------------------------------------------
// KG-3: Cold-tier VRAM budget + floor + hit-count ordering
// ---------------------------------------------------------------------------
void test_kg3_cold_tier_budget_and_ordering() {
    using namespace hf::w134b;

    // Exact constants (CONTRACT_09).
    CHECK(kColdExpertBytes == 607780);
    CHECK(kMinColdExpertsFloor == 1228);
    CHECK(kColdExpertsRejected == 1227);

    // 1227 fail-closed, 1228 passes.
    CHECK(!validate_cold_tier_floor(1227));
    CHECK(validate_cold_tier_floor(1228));
    CHECK(!validate_cold_tier_floor(0));
    CHECK(!validate_cold_tier_floor(-1));
    CHECK(validate_cold_tier_floor(1229));
    CHECK(validate_cold_tier_floor(2601));
    CHECK(validate_cold_tier_floor(3324));

    // Exact integer cold-tier VRAM budget bytes.
    CHECK(cold_tier_budget_bytes(1227) == static_cast<std::int64_t>(1227) * static_cast<std::int64_t>(607780));
    CHECK(cold_tier_budget_bytes(1228) == static_cast<std::int64_t>(1228) * static_cast<std::int64_t>(607780));
    CHECK(cold_tier_budget_bytes(2601) == 1580835780LL);
    CHECK(cold_tier_budget_bytes(3324) == 2020260720LL);
    CHECK(kColdTierBytes2601 == 1580835780LL);
    CHECK(kColdTierBytes3324 == 2020260720LL);
    CHECK(cold_tier_budget_bytes(2601) == kColdTierBytes2601);
    CHECK(cold_tier_budget_bytes(3324) == kColdTierBytes3324);
    CHECK(cold_tier_budget_bytes(-1) == -1);

    // Monotonicity / floor boundary.
    CHECK(cold_tier_budget_bytes(1228) > cold_tier_budget_bytes(1227));
    CHECK(cold_tier_budget_bytes(2601) > cold_tier_budget_bytes(1228));
    CHECK(cold_tier_budget_bytes(3324) > cold_tier_budget_bytes(2601));

    // CONTRACT_07(a) hit-count ordering: zero-hit first, then ascending hits.
    std::vector<ExpertHitCount> experts = {
        {10, 5},
        {11, 0},   // zero-hit
        {12, 2},
        {13, 0},   // zero-hit
        {14, 99},
        {15, 2},
        {16, 1},
    };
    order_cold_tier_evict(experts);

    // Expected: zero-hit experts first (id 11,13 tie-broken by id), then 1,2,2,5,99
    CHECK(experts.size() == 7);
    CHECK(experts[0].expert_id == 11 && experts[0].hit_count == 0);
    CHECK(experts[1].expert_id == 13 && experts[1].hit_count == 0);
    CHECK(experts[2].expert_id == 16 && experts[2].hit_count == 1);
    CHECK(experts[3].expert_id == 12 && experts[3].hit_count == 2);
    CHECK(experts[4].expert_id == 15 && experts[4].hit_count == 2);
    CHECK(experts[5].expert_id == 10 && experts[5].hit_count == 5);
    CHECK(experts[6].expert_id == 14 && experts[6].hit_count == 99);

    // Verify comparator property directly.
    CHECK(cold_tier_evict_before({1, 0}, {2, 1}));
    CHECK(cold_tier_evict_before({1, 0}, {2, 999}));
    CHECK(cold_tier_evict_before({1, 1}, {2, 2}));
    CHECK(!cold_tier_evict_before({1, 2}, {2, 1}));
    CHECK(!cold_tier_evict_before({1, 5}, {2, 0})); // non-zero does NOT come before zero

    std::printf("[KG-3] cold-tier floor/bytes/hit-order: PASS\n");
}

// ---------------------------------------------------------------------------
// KG-4: B4 headroom < 95 MiB @ L <= 2048 & >= 2 active branches after pruning
// ---------------------------------------------------------------------------
void test_kg4_headroom_and_pruning() {
    using namespace hf::w134b;

    // Exact constants.
    CHECK(kB4Branches == 3);
    CHECK(kGdpStateBytesPerBranch == 31653888);
    CHECK(kKvBytesPerTokLastKv2lK4v2 == 656);
    CHECK(kKvBytesPerTok8L == 2624);
    CHECK(kB4MaxThinkTokens == 2048);
    CHECK(kB4HeadroomLimitBytes == 95LL * 1024LL * 1024LL);

    // Exact formula: 3 * L_think * kv_bytes_per_tok + 3 * 31,653,888
    const std::int64_t l0 = b4_extra_bytes(0, kKvBytesPerTokLastKv2lK4v2);
    const std::int64_t l2048 = b4_extra_bytes(2048, kKvBytesPerTokLastKv2lK4v2);
    CHECK(l0 == 3LL * 31653888LL);
    CHECK(l0 == 94961664LL);
    CHECK(l2048 == 3LL * 2048LL * 656LL + 3LL * 31653888LL);
    CHECK(l2048 == 4030464LL + 94961664LL);
    CHECK(l2048 == 98992128LL);

    // 91.0–94.4 MiB range at L<=2048 for LastKV2L K4V2 (656 B/tok).
    const double l0_mib = static_cast<double>(l0) / (1024.0 * 1024.0);
    const double l2048_mib = static_cast<double>(l2048) / (1024.0 * 1024.0);
    CHECK(l0_mib >= 90.5 && l0_mib <= 91.1);       // ~90.5625 MiB
    CHECK(l2048_mib >= 94.3 && l2048_mib <= 94.5); // ~94.40625 MiB
    CHECK(l2048 < kB4HeadroomLimitBytes);            // < 95 MiB
    CHECK(l0 < kB4HeadroomLimitBytes);

    // Every L in [0, 2048] fits under 95 MiB for 656 B/tok.
    for (std::int32_t l = 0; l <= 2048; ++l) {
        const std::int64_t extra = b4_extra_bytes(l, kKvBytesPerTokLastKv2lK4v2);
        if (!(extra < kB4HeadroomLimitBytes)) {
            std::fprintf(stderr, "[FAIL] headroom exceeded at L=%d extra=%lld\n",
                         static_cast<int>(l), static_cast<long long>(extra));
            CHECK(false);
            break;
        }
    }

    // 8L (2624 B/tok) formula is exact too.
    const std::int64_t l2048_8l = b4_extra_bytes(2048, kKvBytesPerTok8L);
    CHECK(l2048_8l == 3LL * 2048LL * 2624LL + 3LL * 31653888LL);
    CHECK(l2048_8l == 16121856LL + 94961664LL);
    CHECK(l2048_8l == 111083520LL);

    // fits_headroom fail-closed.
    CHECK(fits_headroom(l2048, kB4HeadroomLimitBytes));
    CHECK(!fits_headroom(kB4HeadroomLimitBytes + 1, kB4HeadroomLimitBytes));
    CHECK(!fits_headroom(-1, kB4HeadroomLimitBytes));   // negative extra fail-closed
    CHECK(!fits_headroom(l2048, -1));                    // negative available fail-closed
    CHECK(!fits_headroom(-1, -1));
    CHECK(fits_b4_think_headroom(2048, kKvBytesPerTokLastKv2lK4v2, kB4HeadroomLimitBytes));
    CHECK(!fits_b4_think_headroom(2048, kKvBytesPerTokLastKv2lK4v2, l2048 - 1));
    CHECK(!fits_b4_think_headroom(-1, kKvBytesPerTokLastKv2lK4v2, kB4HeadroomLimitBytes));

    // Early-kill pruning: after 25% think length, prune extreme divergence/self-cost.
    // Structurally enforce active_branches >= 2 ALWAYS.
    CHECK(kB4MinActiveBranches == 2);
    CHECK(kB4PruneMinProgress == 0.25f);

    // Before 25%: no pruning.
    {
        std::vector<PruneCandidate> b = {
            {0, 9.0, 9.0, true},
            {1, 9.0, 9.0, true},
            {2, 0.1, 0.1, true},
        };
        const PruneResult r = early_kill_prune(b, 0.24f);
        CHECK(!r.progress_gate_open);
        CHECK(r.pruned_count == 0);
        CHECK(r.active_count == 3);
        CHECK(b[0].active && b[1].active && b[2].active);
    }

    // At/after 25%: extreme branches pruned but >= 2 remain.
    {
        std::vector<PruneCandidate> b = {
            {0, 9.0, 9.0, true},   // extreme
            {1, 0.1, 0.1, true},   // good
            {2, 8.0, 0.1, true},   // extreme divergence
        };
        const PruneResult r = early_kill_prune(b, 0.25f);
        CHECK(r.progress_gate_open);
        CHECK(r.active_count >= 2);
        CHECK(b[1].active); // best branch must survive
        // At least one extreme pruned, but not below 2.
        CHECK(r.active_count == 2);
        CHECK(r.pruned_count == 1);
    }

    // All extreme: still keep >= 2 (the two lowest-badness ones).
    {
        std::vector<PruneCandidate> b = {
            {0, 100.0, 100.0, true},
            {1, 3.0,   3.0,   true},  // least bad
            {2, 50.0,  50.0,  true},
            {3, 4.0,   4.0,   true},  // second least bad
        };
        const PruneResult r = early_kill_prune(b, 0.99f);
        CHECK(r.progress_gate_open);
        CHECK(r.active_count >= 2);
        CHECK(r.active_count == 2);
        CHECK(b[1].active); // lowest badness survives
        CHECK(b[3].active); // second lowest survives
        CHECK(!b[0].active);
        CHECK(!b[2].active);
    }

    // Exactly 2 branches, both extreme: keep both (cannot go below 2).
    {
        std::vector<PruneCandidate> b = {
            {0, 99.0, 99.0, true},
            {1, 99.0, 99.0, true},
        };
        const PruneResult r = early_kill_prune(b, 1.0f);
        CHECK(r.active_count == 2);
        CHECK(r.pruned_count == 0);
        CHECK(b[0].active && b[1].active);
    }

    // 3 branches, all mild: no pruning.
    {
        std::vector<PruneCandidate> b = {
            {0, 0.1, 0.1, true},
            {1, 0.2, 0.2, true},
            {2, 0.3, 0.3, true},
        };
        const PruneResult r = early_kill_prune(b, 0.50f);
        CHECK(r.active_count == 3);
        CHECK(r.pruned_count == 0);
    }

    // Non-finite divergence is extreme and prunable (but >=2 enforced).
    {
        std::vector<PruneCandidate> b = {
            {0, std::numeric_limits<double>::infinity(), 0.0, true},
            {1, 0.1, 0.1, true},
            {2, 0.2, 0.2, true},
        };
        const PruneResult r = early_kill_prune(b, 0.30f);
        CHECK(r.active_count == 2);
        CHECK(!b[0].active);
        CHECK(b[1].active);
        CHECK(b[2].active);
    }

    std::printf("[KG-4] headroom + early-kill pruning: PASS\n");
}

// ---------------------------------------------------------------------------
// KG-5: 3:1 majority-wrong trap
//   HybridExecMoeCd picks the 1 passing branch 100 %.
//   Blind majority is blocked unless explicitly unlocked with trap_vulnerable=true.
// ---------------------------------------------------------------------------
void test_kg5_majority_wrong_trap() {
    using namespace hf::w134b;

    // 4 branches: 3 failing but with majority votes, 1 passing but minority vote.
    // This is the 3:1 majority-wrong trap.
    const std::vector<BranchCandidate> trap = {
        /*id*/ /*exec*/ /*moe_cd*/ /*logprob*/ /*self_cost*/ /*votes*/
        {0, false, 0.90, -0.10, 0.05, 3}, // wrong, majority
        {1, false, 0.80, -0.20, 0.05, 3}, // wrong, majority
        {2, false, 0.70, -0.30, 0.05, 3}, // wrong, majority
        {3, true,  0.20, -1.50, 0.10, 1}, // CORRECT (exec/AST/schema passed), minority
    };

    // HybridExecMoeCd (default): must pick the 1 passing branch 100 %.
    for (int i = 0; i < 100; ++i) {
        const SelectionResult r = select_branch(trap, SelectionMode::HybridExecMoeCd, false);
        CHECK(r.ok);
        CHECK(r.selected_branch_id == 3);
        CHECK(r.mode_used == SelectionMode::HybridExecMoeCd);
        CHECK(r.trap_vulnerable == false);
    }

    // Default mode argument is HybridExecMoeCd.
    {
        const SelectionResult r = select_branch(trap);
        CHECK(r.ok);
        CHECK(r.selected_branch_id == 3);
        CHECK(r.trap_vulnerable == false);
    }

    // Blind majority is LOCKED OUT in production default.
    {
        const SelectionResult r = select_branch(trap, SelectionMode::BlindMajorityVote, false);
        CHECK(!r.ok);
        CHECK(r.selected_branch_id == -1);
        CHECK(r.trap_vulnerable == false);
        CHECK(r.mode_used == SelectionMode::BlindMajorityVote);
    }

    // Blind majority only selectable with explicit allow_blind_majority=true,
    // and then it MUST be marked trap_vulnerable=true.
    {
        const SelectionResult r = select_branch(trap, SelectionMode::BlindMajorityVote, true);
        CHECK(r.ok);
        CHECK(r.trap_vulnerable == true);
        CHECK(r.mode_used == SelectionMode::BlindMajorityVote);
        // Blind majority picks a majority-vote branch (id 0/1/2 all have vote_count 3).
        CHECK(r.selected_branch_id == 0 || r.selected_branch_id == 1 || r.selected_branch_id == 2);
        // Crucially it does NOT pick the correct passing branch in this trap.
        CHECK(r.selected_branch_id != 3);
    }

    // If multiple branches pass exec, hybrid tie-breaks by calibrated score.
    {
        const std::vector<BranchCandidate> two_pass = {
            {0, false, 0.99, -0.01, 0.0, 100}, // fails exec
            {1, true,  0.40, -0.50, 0.1, 1},   // passes exec, lower score
            {2, true,  0.80, -0.10, 0.0, 1},   // passes exec, higher score
        };
        const SelectionResult r = select_branch(two_pass, SelectionMode::HybridExecMoeCd, false);
        CHECK(r.ok);
        CHECK(r.selected_branch_id == 2); // best passing by score
        CHECK(!r.trap_vulnerable);
    }

    // If no branch passes exec, hybrid falls back to calibrated score (not majority).
    {
        const std::vector<BranchCandidate> none_pass = {
            {0, false, 0.10, -2.0, 0.5, 10},
            {1, false, 0.90, -0.1, 0.0, 1},
            {2, false, 0.50, -0.5, 0.1, 5},
        };
        const SelectionResult r = select_branch(none_pass, SelectionMode::HybridExecMoeCd, false);
        CHECK(r.ok);
        CHECK(r.selected_branch_id == 1); // best score fallback
        CHECK(!r.trap_vulnerable);
    }

    // Score validation: NaN/Inf/out-of-range scores are not selectable over valid ones.
    {
        const std::vector<BranchCandidate> bad_score = {
            {0, true, std::numeric_limits<double>::quiet_NaN(), -0.1, 0.0, 1},
            {1, true, 0.5, -0.2, 0.0, 1},
        };
        const SelectionResult r = select_branch(bad_score, SelectionMode::HybridExecMoeCd, false);
        CHECK(r.ok);
        CHECK(r.selected_branch_id == 1); // valid score wins tie-break
    }

    // Empty input fail-closed.
    {
        const std::vector<BranchCandidate> empty;
        const SelectionResult r = select_branch(empty, SelectionMode::HybridExecMoeCd, false);
        CHECK(!r.ok);
        CHECK(r.selected_branch_id == -1);
    }

    std::printf("[KG-5] 3:1 majority-wrong trap: PASS\n");
}

// ---------------------------------------------------------------------------
// Settings registry: uniqueness + Wave-134-B defaults
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    CHECK(!reg.empty());

    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& sp : reg) {
        if (!seen.insert(std::string(sp.name)).second) {
            ++dupes;
            std::fprintf(stderr, "[FAIL] duplicate setting: %s\n", sp.name);
        }
    }
    CHECK(dupes == 0);

    const auto* b4 = hf::settings::find_spec("NEFON_B4_ZEROWEIGHT_THINK");
    CHECK(b4 != nullptr);
    if (b4) {
        CHECK(b4->type == hf::settings::Type::Bool);
        CHECK(std::string(b4->default_value) == "0");
        CHECK(!b4->reserved);
    }

    const auto* jcga = hf::settings::find_spec("NEFON_JCGA_EXL3_GUARD");
    CHECK(jcga != nullptr);
    if (jcga) {
        CHECK(jcga->type == hf::settings::Type::Bool);
        CHECK(std::string(jcga->default_value) == "0");
        CHECK(!jcga->reserved);
    }

    // Default-off validation path accepts "0" and "1".
    CHECK(hf::settings::validate({"NEFON_B4_ZEROWEIGHT_THINK=0"}).errors.empty());
    CHECK(hf::settings::validate({"NEFON_B4_ZEROWEIGHT_THINK=1"}).errors.empty());
    CHECK(hf::settings::validate({"NEFON_JCGA_EXL3_GUARD=0"}).errors.empty());
    CHECK(hf::settings::validate({"NEFON_JCGA_EXL3_GUARD=1"}).errors.empty());

    std::printf("[SETTINGS] registry unique (%zu entries), W134-B flags default OFF: PASS\n",
                reg.size());
}

} // namespace

int main() {
    std::printf("=== Wave-134-B / CONTRACT_09 CPU unit test (ASan+UBSan) ===\n");

    test_kg2_jcga_scale_clamp();
    test_kg3_cold_tier_budget_and_ordering();
    test_kg4_headroom_and_pruning();
    test_kg5_majority_wrong_trap();
    test_settings_registry();

    std::printf("=== RESULT: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
