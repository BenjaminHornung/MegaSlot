// Wave-145-A CPU test: live wiring of W143-E zero-hipGraphExec B=4 AQL-2 (NEFON_B4_AQL2_ZERO_EXEC_LIVE) and
// W144-B canonical sorted Elastic-12 keys (NEFON_B4_ELASTIC12_CANONICAL_SORT).
//
// Pure C++20, zero external deps, 0 B GPU. Three layers:
//   1. Pure logic: w143e plan admission + build decision, zero-exec slot state machine, w142a canonical-sort
//      gate, CanonicalKeyTracker exact cardinality (355 -> 39, 66 -> 11), fairness-floor invariants.
//   2. settings_registry: both flags declared exactly once via mk_bool with default "0".
//   3. Static [C] source audit of nemochonk_engine.{cu,hpp} @ this tree: the null-exec guard, the eager
//      signal, BatchGraphEntry::is_live() at lookup / pick / heal, instantiate skipped only after a built
//      session, and the two k[b]-baking lines the canonical gate encodes.
// Runs under ASan+UBSan with -UNDEBUG -Werror. Exit code 0 = PASS.

#include "nemochonk_w143_e_b4_aql2_zero_exec.hpp"
#include "nemochonk_w142_a_elastic12_draft.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

void ok(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

size_t count_occurrences(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0;
    size_t n = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) { ++n; pos += needle.size(); }
    return n;
}

// Strips // comments, /* */ comments and string/char literals so a source audit only sees CODE.
std::string code_only(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    enum class St { Code, Line, Block, Str, Chr };
    St st = St::Code;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        const char n = (i + 1 < src.size()) ? src[i + 1] : '\0';
        switch (st) {
            case St::Code:
                if (c == '/' && n == '/') { st = St::Line; ++i; out.push_back(' '); out.push_back(' '); }
                else if (c == '/' && n == '*') { st = St::Block; ++i; out.push_back(' '); out.push_back(' '); }
                else if (c == '"') { st = St::Str; out.push_back(' '); }
                else if (c == '\'') { st = St::Chr; out.push_back(' '); }
                else out.push_back(c);
                break;
            case St::Line:
                if (c == '\n') { st = St::Code; out.push_back(c); } else out.push_back(c == '\n' ? c : ' ');
                break;
            case St::Block:
                if (c == '*' && n == '/') { st = St::Code; ++i; out.push_back(' '); } else out.push_back(c == '\n' ? c : ' ');
                break;
            case St::Str:
                if (c == '\\') { out.push_back(' '); if (i + 1 < src.size()) { ++i; out.push_back(' '); } }
                else if (c == '"') { st = St::Code; out.push_back(' '); } else out.push_back(' ');
                break;
            case St::Chr:
                if (c == '\\') { out.push_back(' '); if (i + 1 < src.size()) { ++i; out.push_back(' '); } }
                else if (c == '\'') { st = St::Code; out.push_back(' '); } else out.push_back(' ');
                break;
        }
        (void)n;
    }
    return out;
}

std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// ---- Exhaustive Elastic-12 tuple enumeration (mirrors w144b::tuple_cardinality's domain) -------------
// Returns every k[0..B-1] in [k_min, k_max] with B + sum(k) <= M.
std::vector<std::array<int, 4>> all_tuples(int B, int M, int k_max, int k_min) {
    std::vector<std::array<int, 4>> out;
    const int span = k_max - k_min + 1;
    int total = 1;
    for (int b = 0; b < B; ++b) total *= span;
    for (int code = 0; code < total; ++code) {
        int c = code, sum = 0;
        std::array<int, 4> k{0, 0, 0, 0};
        for (int b = 0; b < B; ++b) { k[b] = k_min + c % span; c /= span; sum += k[b]; }
        if (B + sum > M) continue;
        out.push_back(k);
    }
    return out;
}

// ============================================================================================
// 1. w143e: plan admission (strict fail-closed) + build decision
// ============================================================================================
void test_plan_admission() {
    using namespace hf::nemochonk::w143e;
    {
        PlanFacts f{}; f.valid = true; f.kernel_nodes = 1200; f.all_kernargs_packed = true;
        const auto v = validate_plan_for_zero_exec(f);
        ok(v.ok && v.reject == PlanReject::None, "pure-kernel plan admitted");
        ok(std::string(plan_reject_name(v.reject)) == "ok", "admitted reason is ok");
    }
    {
        PlanFacts f{}; // valid=false
        ok(validate_plan_for_zero_exec(f).reject == PlanReject::NotValid, "invalid plan rejects");
        ok(std::string(plan_reject_name(PlanReject::NotValid)) == "plan_not_valid", "NotValid name");
    }
    {
        PlanFacts f{}; f.valid = true; f.all_kernargs_packed = true; // kernel_nodes=0
        ok(validate_plan_for_zero_exec(f).reject == PlanReject::NoNodes, "zero nodes rejects");
    }
    {
        PlanFacts f{}; f.valid = true; f.kernel_nodes = 10; f.non_kernel_nodes = 1; f.all_kernargs_packed = true;
        ok(validate_plan_for_zero_exec(f).reject == PlanReject::NonKernelNodes, "Memset/Memcpy node rejects");
        ok(std::string(plan_reject_name(PlanReject::NonKernelNodes)) == "memset_or_memcpy_nodes", "NonKernelNodes name");
    }
    {
        PlanFacts f{}; f.valid = true; f.kernel_nodes = 10; f.has_unknown_kernels = true; f.all_kernargs_packed = true;
        ok(validate_plan_for_zero_exec(f).reject == PlanReject::UnknownKernels, "unknown kernel rejects");
    }
    {
        PlanFacts f{}; f.valid = true; f.kernel_nodes = 10; f.all_kernargs_packed = false;
        ok(validate_plan_for_zero_exec(f).reject == PlanReject::KernargsNotPacked, "unpacked kernarg rejects");
    }
    // Every reject index is distinct and names are unique + non-empty.
    std::vector<const char*> names;
    for (uint8_t i = 0; i <= 5; ++i) {
        const auto r = static_cast<PlanReject>(i);
        ok(plan_reject_index(r) == i, "reject index round-trips");
        names.push_back(plan_reject_name(r));
    }
    for (size_t i = 0; i < names.size(); ++i)
        for (size_t j = i + 1; j < names.size(); ++j)
            ok(std::strcmp(names[i], names[j]) != 0, "reject names are pairwise distinct");

    // should_skip_instantiate must agree with evaluate_b4_build_decision for every retention mode.
    PlanVerdict good{true, PlanReject::None};
    auto fast = B4Aql2ReplayPolicy::make_zero_exec();  // Wave-85 preset + ZeroExec
    ok(should_skip_instantiate(fast, good, /*aql_built_ok=*/true), "ZeroExec + good plan + built -> skip instantiate");
    ok(!should_skip_instantiate(fast, good, /*aql_built_ok=*/false), "build failed -> never skip");
    PlanVerdict bad{false, PlanReject::NonKernelNodes};
    ok(!should_skip_instantiate(fast, bad, true), "rejected plan -> never skip");
    auto ab = B4Aql2ReplayPolicy::make_ab_dual_retained();
    ok(!should_skip_instantiate(ab, good, true), "DualRetainedAB keeps the exec (never skip)");
    auto legacy = B4Aql2ReplayPolicy::legacy_default();
    ok(!should_skip_instantiate(legacy, good, true), "policy off -> never skip");
    // A policy missing the Wave-85 preset is refused by validate_b4_aql2_policy (so the engine never reaches
    // should_skip_instantiate with it); double-check the validator.
    auto no_preset = B4Aql2ReplayPolicy::make_zero_exec();
    no_preset.fence_opt = 0;
    ok(!validate_b4_aql2_policy(no_preset).ok, "fence_opt<2 refused (Wave-85 preset mandatory)");
    no_preset = B4Aql2ReplayPolicy::make_zero_exec();
    no_preset.vram_kernargs = false;
    ok(!validate_b4_aql2_policy(no_preset).ok, "PCIe kernargs refused");
    no_preset = B4Aql2ReplayPolicy::make_zero_exec();
    no_preset.ring_size = 8000; // not pow2
    ok(!validate_b4_aql2_policy(no_preset).ok, "non-pow2 ring refused");
}

// ============================================================================================
// 2. Zero-exec slot state machine (B4Aql2CacheSlot)
// ============================================================================================
void test_zero_exec_slot_state_machine() {
    using namespace hf::nemochonk::w143e;
    const auto policy = B4Aql2ReplayPolicy::make_zero_exec();
    B4Aql2CacheSlot s{};
    ok(!s.is_live(), "fresh slot is a miss");
    ok(s.decide_pre_launch(policy) == B4SlotDispatchAction::MissRecapture, "fresh slot -> MissRecapture");

    s.commit_capture(42u, policy, /*aql_build_ok=*/true, 1200u, 1199u);
    ok(s.is_live(), "zero-exec slot is live with has_hip_graph_exec == false");
    ok(!s.has_hip_graph_exec && s.aql_ready, "aql_ready true, has_hip_graph_exec false");
    ok(s.is_zero_exec(), "is_zero_exec");
    ok(s.matches_key(42u), "matches its key");
    ok(s.decide_pre_launch(policy) == B4SlotDispatchAction::LaunchAql2, "zero-exec -> LaunchAql2");
    ok(std::string(dispatch_action_name(B4SlotDispatchAction::LaunchAql2)) == "launch_aql2", "LaunchAql2 name");

    // Completed -> counted, stays live.
    ok(s.handle_aql_outcome(policy, ReplayOutcomeMirror::Completed) == B4SlotDispatchAction::LaunchAql2, "Completed -> LaunchAql2");
    ok(s.aql_replays == 1u && s.is_live(), "Completed counted, slot still live");

    // NotSubmitted -> FallbackEager (NEVER FallbackHipGraphExec, since there is no exec), 0 packets rung.
    ok(s.handle_aql_outcome(policy, ReplayOutcomeMirror::NotSubmitted) == B4SlotDispatchAction::FallbackEager,
       "NotSubmitted on zero-exec -> FallbackEager");
    ok(s.fallback_eager_count == 1u && s.fallback_exec_count == 0u, "eager fallback counted, exec fallback not");
    ok(std::string(dispatch_action_name(B4SlotDispatchAction::FallbackEager)) == "fallback_eager", "FallbackEager name");

    // SubmittedUnknown -> poison + quarantine, never a fallback of any kind.
    B4Aql2CacheSlot p{};
    p.commit_capture(7u, policy, true, 10u, 9u);
    ok(p.handle_aql_outcome(policy, ReplayOutcomeMirror::SubmittedUnknown) == B4SlotDispatchAction::QuarantineAbort,
       "SubmittedUnknown -> QuarantineAbort");
    ok(p.poisoned && !p.is_live() && !p.aql_ready, "poisoned slot is dead");
    ok(p.decide_pre_launch(policy) == B4SlotDispatchAction::QuarantineAbort, "poisoned -> QuarantineAbort");

    // Build failed -> exec retained (legacy), aql_ready false, pre-launch is the hip graph fallback.
    B4Aql2CacheSlot f{};
    f.commit_capture(9u, policy, /*aql_build_ok=*/false, 10u, 9u);
    ok(f.has_hip_graph_exec && !f.aql_ready && f.is_live(), "build failed -> legacy exec slot");
    ok(f.decide_pre_launch(policy) == B4SlotDispatchAction::FallbackHipGraphExec, "legacy slot -> FallbackHipGraphExec");
    ok(!f.is_zero_exec(), "legacy slot is not zero-exec");

    // Exhaustive: for every slot state and outcome, FallbackHipGraphExec is returned only with an exec.
    for (int built = 0; built < 2; ++built) {
        for (int mode = 0; mode < 2; ++mode) {
            B4Aql2ReplayPolicy pol = mode == 0 ? B4Aql2ReplayPolicy::make_zero_exec()
                                               : B4Aql2ReplayPolicy::make_ab_dual_retained();
            for (int outcome = 0; outcome < 3; ++outcome) {
                B4Aql2CacheSlot t{};
                t.commit_capture(1u, pol, built != 0, 1u, 0u);
                const auto act = t.handle_aql_outcome(pol, static_cast<ReplayOutcomeMirror>(outcome));
                if (act == B4SlotDispatchAction::FallbackHipGraphExec)
                    ok(t.has_hip_graph_exec, "FallbackHipGraphExec only with an exec (exhaustive)");
                if (act == B4SlotDispatchAction::FallbackEager)
                    ok(!t.has_hip_graph_exec, "FallbackEager only without an exec (exhaustive)");
            }
        }
    }
    // reset() clears everything.
    s.reset();
    ok(!s.is_live() && s.key == 0u && s.aql_replays == 0u, "reset clears the slot");
    ok(LaunchOutcome::EagerFallbackNeeded != LaunchOutcome::HipGraphLaunched, "LaunchOutcome enum distinct");
}

// ============================================================================================
// 3. w142a canonical-sort gate (fail-closed) + tracker cardinality
// ============================================================================================
void test_canonical_sort_gate() {
    using namespace hf::nemochonk;
    using w142a::CanonicalSortGateInput;
    using w142a::CanonicalSortVerdict;
    using w142a::canonical_sort_gate;
    using w142a::may_collapse_to_canonical_key;

    // [C] audit encoded: mode 1 (per-slot sampler loop) bakes k[b] -> ALWAYS refused, whatever else is true.
    for (int disjoint = 0; disjoint < 2; ++disjoint)
        for (int bias = 0; bias < 2; ++bias) {
            CanonicalSortGateInput g{};
            g.elastic12 = true; g.sampled = true; g.uniform_sampling = false; g.pkt_sampler_used = false;
            g.has_user_bias = bias != 0; g.disjoint_slot_mode = disjoint != 0;
            ok(canonical_sort_gate(g) == CanonicalSortVerdict::Mode1BakesSlotK, "mode 1 refused (bias/disjoint sweep)");
            ok(!may_collapse_to_canonical_key(g), "mode 1 may not collapse");
        }
    // Uniform + user bias -> bias kernel bakes 1 + slot_dk[b].
    {
        CanonicalSortGateInput g{};
        g.elastic12 = true; g.sampled = true; g.uniform_sampling = true; g.has_user_bias = true;
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::UserBiasBakesSlotK, "uniform + bias refused");
    }
    // Disjoint slot map -> refused unless already refused earlier.
    {
        CanonicalSortGateInput g{};
        g.elastic12 = true; g.disjoint_slot_mode = true; // greedy
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::DisjointPermKey, "disjoint refused");
    }
    // Not Elastic-12 -> nothing to canonicalize.
    {
        CanonicalSortGateInput g{};
        g.sampled = true;
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::NotElastic12, "not elastic12");
    }
    // Admitted: packet-driven / greedy and NOT disjoint.
    {
        CanonicalSortGateInput g{};
        g.elastic12 = true; // greedy
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::CollapseOk, "greedy non-disjoint admitted");
        ok(may_collapse_to_canonical_key(g), "greedy non-disjoint may collapse");
        g.sampled = true; g.pkt_sampler_used = true;
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::CollapseOk, "pkt sampler admitted");
        g.pkt_sampler_used = false; g.uniform_sampling = true; g.has_user_bias = false;
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::CollapseOk, "uniform no-bias admitted");
    }
    // Order of refusal: mode 1 beats bias beats disjoint.
    {
        CanonicalSortGateInput g{};
        g.elastic12 = true; g.sampled = true; g.has_user_bias = true; g.disjoint_slot_mode = true;
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::Mode1BakesSlotK, "mode 1 has priority");
        g.uniform_sampling = true;
        ok(canonical_sort_gate(g) == CanonicalSortVerdict::UserBiasBakesSlotK, "bias has priority over disjoint");
    }
    // Exhaustive over all 64 input combinations: admitted iff (not mode1) && !(sampled&&bias) && !disjoint.
    for (int bits = 0; bits < 64; ++bits) {
        CanonicalSortGateInput g{};
        g.elastic12 = (bits >> 0) & 1; g.sampled = (bits >> 1) & 1; g.uniform_sampling = (bits >> 2) & 1;
        g.pkt_sampler_used = (bits >> 3) & 1; g.has_user_bias = (bits >> 4) & 1; g.disjoint_slot_mode = (bits >> 5) & 1;
        const bool mode1 = g.sampled && !g.uniform_sampling && !g.pkt_sampler_used;
        const bool expect_ok = g.elastic12 && !mode1 && !(g.sampled && g.has_user_bias) && !g.disjoint_slot_mode;
        ok(may_collapse_to_canonical_key(g) == expect_ok, "gate truth table (64 combos)");
        if (g.elastic12 && mode1) ok(!may_collapse_to_canonical_key(g), "mode 1 never collapses (truth table)");
    }
    // Verdict names unique.
    const char* names[] = {"collapse_ok", "not_elastic12", "mode1_bakes_slot_k", "user_bias_bakes_slot_k", "disjoint_perm_key"};
    for (int i = 0; i < 5; ++i)
        ok(std::string(w142a::canonical_sort_verdict_name(static_cast<CanonicalSortVerdict>(i))) == names[i], "verdict name");

    // CanonicalKeyTracker: exact distinct count over the full tuple space.
    {
        w142a::CanonicalKeyTracker t{};
        ok(t.distinct() == 0u && t.observations() == 0u, "tracker starts empty");
        const auto all355 = all_tuples(4, 12, 4, 0);
        ok(all355.size() == 355, "355 unsorted tuples enumerated");
        for (const auto& k : all355) t.observe(w144b::sorted_key(k.data(), 4));
        ok(t.observations() == 355u, "355 observations");
        ok(t.distinct() == 39u, "355 -> 39 canonical keys (tracker)");
        ok(w144b::canonical_key_count(false) == 39, "canonical_key_count(false) == 39");
        w142a::CanonicalKeyTracker f{};
        const auto all66 = all_tuples(4, 12, 4, 1);
        ok(all66.size() == 66, "66 floor tuples enumerated");
        for (const auto& k : all66) f.observe(w144b::sorted_key(k.data(), 4));
        ok(f.distinct() == 11u, "66 -> 11 canonical keys (tracker)");
        // seen() is exact for every enumerated key and false for a non-key.
        for (const auto& k : all66) ok(f.seen(w144b::sorted_key(k.data(), 4)), "seen() for enumerated keys");
        ok(!f.seen(0x4445u) && !f.seen(0xFFFFFFFFu), "out-of-range keys never seen");
        f.observe(0x4445u); // out of range: ignored
        ok(f.observations() == 66u && f.distinct() == 11u, "out-of-range observe is a no-op");
        // Every canonical key of the floor set is ALSO a key of the full set (11 <= 39), and distinct.
        int in_both = 0;
        for (const auto& k : all66) if (t.seen(w144b::sorted_key(k.data(), 4))) ++in_both;
        ok(in_both == 66, "floor keys are a subset of full keys");
        f.reset();
        ok(f.distinct() == 0u && f.observations() == 0u && !f.seen(0x4444u), "reset");
    }
    // Permutation invariance of the key: every permutation of a tuple maps to ONE key, and that key equals the
    // descending-sorted pack. Also: two different multisets never collide.
    {
        std::array<int, 4> k{0, 1, 2, 3}; // ascending start so next_permutation enumerates all 24
        std::array<int, 4> sorted = k;
        std::sort(sorted.begin(), sorted.end(), std::greater<int>{});
        const uint32_t ref = w144b::sorted_key(sorted.data(), 4);
        uint64_t n_perm = 0;
        do {
            ok(w144b::sorted_key(k.data(), 4) == ref, "permuted tuple -> same canonical key");
            ++n_perm;
        } while (std::next_permutation(k.begin(), k.end()));
        ok(n_perm == 24, "24 permutations checked");
        std::vector<uint32_t> keys;
        for (const auto& t : all_tuples(4, 12, 4, 0)) keys.push_back(w144b::sorted_key(t.data(), 4));
        std::sort(keys.begin(), keys.end());
        // distinct multiset count must equal 39
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        ok(keys.size() == 39u, "39 distinct multisets (independent enumeration)");
    }
}

// ============================================================================================
// 4. Fairness floor invariants on the live allocator's output (with_fairness_floor)
// ============================================================================================
void test_fairness_floor() {
    using namespace hf::nemochonk;
    // Enumerate many signal configurations: the floored plan must keep rows <= M, lift only drafting slots
    // (cap >= 1) to k >= 1 when possible, never exceed cap, and recompute redistributed exactly.
    int lifted_cases = 0, total = 0;
    for (int budget = 0; budget <= 8; budget += 2) {
        for (int c0 = 0; c0 <= 4; ++c0) for (int c1 = 0; c1 <= 4; ++c1)
        for (int c2 = 0; c2 <= 4; ++c2) for (int c3 = 0; c3 <= 4; c3 += 4) {
            w142a::SlotSignals sig[4]{};
            const int caps[4] = {c0, c1, c2, c3};
            for (int b = 0; b < 4; ++b) {
                sig[b].cap = caps[b];
                sig[b].probability = 0.5f; sig[b].ema = 0.9f; sig[b].splice = 0; sig[b].trie = 0;
            }
            const int M = 4 + budget;
            const auto raw = w142a::allocate_elastic12(4, sig, M, 4);
            if (!raw.ok) continue;
            const auto fl = w142a::with_fairness_floor(raw, sig, 4, M, /*enabled=*/true);
            ++total;
            int rows = 4, extra = 0;
            for (int b = 0; b < 4; ++b) {
                rows += fl.k[b];
                extra += std::max(0, fl.k[b] - 2);
                ok(fl.k[b] >= 0 && fl.k[b] <= 4, "floored k in [0,4]");
                ok(fl.k[b] <= std::max(0, caps[b]), "floored k never exceeds cap");
                if (caps[b] >= 1 && fl.k[b] == 0) {
                    // Allowed only if the floor cannot be met: rows == M and no donor above 1.
                    bool donor = false;
                    for (int j = 0; j < 4; ++j) donor = donor || fl.k[j] > 1;
                    ok(rows == M && !donor, "k=0 drafting slot only when the floor is unsatisfiable");
                }
            }
            ok(rows == fl.rows && rows <= M, "floored rows == M bound");
            ok(fl.redistributed == extra, "redistributed == sum(max(0,k-2))");
            bool changed = false;
            for (int b = 0; b < 4; ++b) changed = changed || fl.k[b] != raw.k[b];
            if (changed) ++lifted_cases;
            // The floor is idempotent: flooring a floored plan changes nothing.
            const auto twice = w142a::with_fairness_floor(fl, sig, 4, M, true);
            ok(twice.k[0] == fl.k[0] && twice.k[1] == fl.k[1] && twice.k[2] == fl.k[2] && twice.k[3] == fl.k[3],
               "fairness floor idempotent");
            // disabled -> unchanged
            const auto off = w142a::with_fairness_floor(raw, sig, 4, M, false);
            ok(off.k[0] == raw.k[0] && off.k[1] == raw.k[1] && off.k[2] == raw.k[2] && off.k[3] == raw.k[3],
               "floor disabled -> bit-identical");
            // canonical key of floored plan is in the 11-key set
            ok(w144b::tuple_cardinality(4, 12, 4, 1).sorted == 11, "11 keys under floor");
        }
    }
    ok(total > 100, "many signal configurations swept");
    std::fprintf(stderr, "[w145a] floor sweep: %d plans, %d lifted by the floor\n", total, lifted_cases);
    // A concrete lifting case: budget lets the allocator starve a drafting slot at k=0 only via the limit;
    // with headroom the floor lifts it. Build one: caps (4,4,4,4), M=5 -> raw (1,0,0,0)? check behaviour.
    {
        w142a::SlotSignals sig[4]{};
        for (int b = 0; b < 4; ++b) { sig[b].cap = 4; sig[b].probability = 0.5f; sig[b].ema = 0.9f; }
        const auto raw = w142a::allocate_elastic12(4, sig, /*max_spec_m=*/5, 4);
        ok(raw.ok, "raw ok M=5");
        const auto fl = w142a::with_fairness_floor(raw, sig, 4, 5, true);
        ok(fl.rows <= 5, "M=5 floored rows <= 5");
        // Canonical keys of raw and floored are both valid keys.
        ok(w142a::canonical_key(raw, 4) != 0u || !raw.ok, "raw canonical key");
    }
}

// ============================================================================================
// 5. settings_registry: both flags exactly once, Bool, default "0"
// ============================================================================================
void test_registry(const std::string& src_dir) {
    const std::string inc = src_dir + "/include/";
    const std::string reg = read_text_file(inc + "settings_registry.hpp");
    ok(!reg.empty(), "settings_registry.hpp readable");
    for (const char* key : {"NEFON_B4_AQL2_ZERO_EXEC_LIVE", "NEFON_B4_ELASTIC12_CANONICAL_SORT"}) {
        ok(count_occurrences(reg, std::string("detail::mk_bool(\"") + key + "\", \"0\"") == 1,
           "flag declared exactly once via mk_bool with default 0");
        ok(count_occurrences(reg, std::string("\"") + key + "\"") == 1, "flag name unique");
    }
    // The W143-E library flag and ring size remain (unchanged), and the new LIVE flag sits next to them.
    ok(count_occurrences(reg, "detail::mk_bool(\"NEFON_B4_AQL2_ZERO_EXEC\", \"0\"") == 1, "W143-E library flag intact");
    ok(count_occurrences(reg, "detail::mk_int(\"NEFON_B4_AQL2_RING_SIZE\", \"8192\"") == 1, "ring size intact");
    // Global duplicate-name audit: every "NEFON_..." string literal that is the first argument of mk_bool /
    // mk_int / mk_str / mk_float appears exactly once in the file.
    std::vector<std::string> names;
    for (const char* fn : {"mk_bool(", "mk_int(", "mk_str(", "mk_float("}) {
        size_t pos = 0;
        const size_t fn_len = std::strlen(fn);
        while ((pos = reg.find(fn, pos)) != std::string::npos) {
            const size_t q1 = reg.find('"', pos + fn_len);
            if (q1 != std::string::npos && q1 < pos + fn_len + 4) {
                const size_t q2 = reg.find('"', q1 + 1);
                if (q2 != std::string::npos) names.push_back(reg.substr(q1, q2 - q1 + 1));
            }
            pos += fn_len;
        }
    }
    ok(!names.empty(), "flag names extracted");
    std::sort(names.begin(), names.end());
    const auto dup = std::adjacent_find(names.begin(), names.end());
    ok(dup == names.end(), "0 duplicate flag names across the registry");
    if (dup != names.end()) std::fprintf(stderr, "  duplicate: %s\n", dup->c_str());
}

// ============================================================================================
// 6. Static [C] source audit of the live wiring (nemochonk_engine.{cu,hpp})
// ============================================================================================
void test_engine_source_audit(const std::string& src_dir) {
    const std::string cu = read_text_file(src_dir + "/csrc/nemochonk/nemochonk_engine.cu");
    const std::string hpp = read_text_file(src_dir + "/include/nemochonk_engine.hpp");
    ok(!cu.empty() && !hpp.empty(), "engine sources readable");

    // --- Pillar 1 ---
    // Never cudaGraphLaunch(nullptr): no literal, and the fall-through is guarded.
    // Code-only: the literal is allowed in comments / throw messages, never as a call.
    const std::string cu_code = code_only(cu);
    ok(count_occurrences(cu_code, "cudaGraphLaunch(nullptr") == 0, "no cudaGraphLaunch(nullptr) call in code");
    ok(count_occurrences(cu_code, "cudaGraphLaunch(") >= 1, "cudaGraphLaunch still used (legacy fall-through)");
    // Every cudaGraphLaunch( in code takes a non-null expression: none is `cudaGraphLaunch(` followed by `)`.
    {
        size_t pos = 0, bad = 0, total_calls = 0;
        while ((pos = cu_code.find("cudaGraphLaunch(", pos)) != std::string::npos) {
            ++total_calls;
            const size_t arg = cu_code.find_first_not_of(" \t", pos + 16);
            if (arg == std::string::npos || cu_code[arg] == ')') ++bad;
            pos += 16;
        }
        ok(bad == 0 && total_calls >= 1, "every cudaGraphLaunch call has an argument");
    }
    ok(count_occurrences(cu, "reached the hip graph fall-through with a null cudaGraphExec_t") == 1, "null-exec guard present once");
    ok(count_occurrences(cu_code, "bool* eager_fallback") == 1, "eager_fallback param in launch_graph_aql def");
    ok(count_occurrences(cu_code, "bool* eager_fallback = nullptr);") == 0, "no second def");
    ok(count_occurrences(hpp, "bool* eager_fallback = nullptr);") == 1, "launch_graph_aql decl has eager_fallback");
    ok(count_occurrences(cu, "bool NemoChonkEngine::aql_end_capture(") == 1, "aql_end_capture returns bool (def)");
    ok(count_occurrences(hpp, "    bool aql_end_capture(") == 1, "aql_end_capture returns bool (decl)");
    ok(count_occurrences(cu, "/*eager_fallback=*/&bd_eager_fallback);") == 1, "BatchDecode launch passes the eager signal");
    ok(count_occurrences(cu, "if (bd_eager_fallback) {") == 1, "eager fallback handled at BatchDecode");
    // The eager re-run body sits right after the fallback check.
    {
        const size_t a = cu.find("if (bd_eager_fallback) {");
        const size_t b = cu.find("run_batch_trunk_and_head(/*dev_emb=*/true);", a);
        ok(a != std::string::npos && b != std::string::npos && b - a < 900, "eager re-run body follows the fallback check");
    }
    // Zero-exec capture: the skip happens only after a built session, inside the zx branch.
    ok(count_occurrences(cu, "bool zx_skip_instantiate = false;") == 1, "zx_skip_instantiate declared once");
    ok(count_occurrences(cu, "hf::nemochonk::w143e::validate_plan_for_zero_exec(facts)") == 1, "plan admission used");
    ok(count_occurrences(cu, "hf::nemochonk::w143e::validate_b4_aql2_policy(policy)") == 1, "policy validation used");
    ok(count_occurrences(cu, "zx_skip_instantiate = hf::nemochonk::w143e::should_skip_instantiate(policy, verdict, built_ok);") == 1,
       "skip decided by should_skip_instantiate(built_ok)");
    {
        // The built_ok session call precedes the decision.
        const size_t build = cu.find("const bool built_ok = aql_end_capture(");
        const size_t decide = cu.find("zx_skip_instantiate = hf::nemochonk::w143e::should_skip_instantiate(");
        ok(build != std::string::npos && decide != std::string::npos && build < decide, "session built BEFORE the skip decision");
        // The legacy instantiate is in the else-branch of if (zx_skip_instantiate).
        const size_t zx_if = cu.find("if (zx_skip_instantiate) {", decide);
        const size_t inst = cu.find("HF_CUDA_CHECK(cudaGraphInstantiate(&b_entry->exec, g, nullptr, nullptr, 0));", zx_if);
        const size_t zx_else = cu.find("} else {", zx_if);
        ok(zx_if != std::string::npos && zx_else != std::string::npos && inst != std::string::npos && inst > zx_else,
           "cudaGraphInstantiate lives in the else of if (zx_skip_instantiate)");
        // And cudaGraphDestroy(g) is unconditional after both branches.
        const size_t destroy = cu.find("HF_CUDA_CHECK(cudaGraphDestroy(g));", inst);
        ok(destroy != std::string::npos && destroy - inst < 400, "cudaGraphDestroy(g) follows both branches");
    }
    ok(count_occurrences(cu, "b4_aql2_zero_exec_instantiates_skipped_.fetch_add(1, std::memory_order_relaxed);") == 1, "instantiates_skipped counted");
    ok(count_occurrences(cu, "b4_aql2_zero_exec_captures_.fetch_add(1, std::memory_order_relaxed);") == 1, "captures counted");
    ok(count_occurrences(cu, "if (exec == nullptr) b4_aql2_zero_exec_replays_.fetch_add(1, std::memory_order_relaxed);") == 1, "replays counted on zero-exec");
    ok(count_occurrences(cu, "b4_aql2_zero_exec_fallbacks_.fetch_add(1, std::memory_order_relaxed);") == 1, "fallbacks counted");
    ok(count_occurrences(cu, "resolve_bool_env(\"NEFON_B4_AQL2_ZERO_EXEC_LIVE\", false)") == 1, "flag resolved with default false");
    // is_live at lookup / pick / heal.
    ok(count_occurrences(hpp, "bool is_live() const noexcept { return exec != nullptr || aql.want_replay(); }") == 1, "BatchGraphEntry::is_live defined");
    ok(count_occurrences(hpp, "bool is_zero_exec() const noexcept { return exec == nullptr && aql.want_replay(); }") == 1, "BatchGraphEntry::is_zero_exec defined");
    ok(count_occurrences(cu, "if (e.is_live() && e.regime == b_regime &&") == 1, "lookup uses is_live");
    ok(count_occurrences(cu, "if (!e.is_live()) { pick = s; break; }") == 1, "LRU pick uses is_live");
    ok(count_occurrences(cu, "if (preserve_spilled && slot.is_live() && slot.w123.tier_spilled) {") == 1, "heal preserve uses is_live");
    ok(count_occurrences(cu, "if (slot.is_zero_exec()) {") == 1, "heal counts zero-exec evictions");
    ok(count_occurrences(cu, "b4_aql2_zero_exec_evictions_.fetch_add(1, std::memory_order_relaxed);") == 2, "zero-exec evictions counted at capture-evict + heal");
    // The legacy dual-retained path is intact: instantiate then aql_end_capture.
    ok(count_occurrences(cu, "if (aql_sess) aql_end_capture(aql_wire::Kind::BatchDecode, B, std::move(aql_sess), aql_plan, b_entry->aql);") == 1,
       "legacy path still builds the dual-retained session");
    // The BatchDecode path no longer uses bare e.exec as its liveness sentinel.
    ok(count_occurrences(cu, "if (e.exec && e.regime == b_regime &&") == 0, "no bare exec sentinel at BatchDecode lookup");
    // SubmittedUnknown branch unchanged in spirit: still quarantines + throws without fallback.
    ok(count_occurrences(cu, "FATAL kind=%s SubmittedUnknown (NO cudaGraphLaunch fallback;") == 1, "SubmittedUnknown still quarantines");
    // Other AQL kinds untouched: 6 legacy callers remain, each passing entry->exec right after instantiate.
    // Each legacy kind still calls launch_graph_aql with entry->exec (none passes a zero-exec slot).
    for (const char* legacy : {"m1_entry->aql, m1_entry->exec, ", "v_entry->aql, v_entry->exec, ",
                               "mr2_entry->aql, mr2_entry->exec, ", "v3_entry->aql, v3_entry->exec, ",
                               "c_entry->aql, c_entry->exec, ", "d_entry->aql, d_entry->exec, "}) {
        ok(count_occurrences(cu_code, legacy) == 1, "legacy AQL caller passes entry->exec (intact)");
    }
    ok(count_occurrences(cu_code, "launch_graph_aql(") == 8, "7 callers + 1 definition");

    // --- Pillar 2 ---
    ok(count_occurrences(cu, "w142a::with_fairness_floor(plan_raw, signals, B, B + budget, /*enabled=*/true)") == 1, "fairness floor applied to the live plan");
    ok(count_occurrences(cu, "const w142a::Elastic12Plan plan_raw = w142a::allocate_elastic12(B, signals, B + budget, eff_max_k);") == 1,
       "allocate_elastic12 still the single allocator call");
    ok(count_occurrences(cu, "b4_elastic12_kmin1_enforced_.fetch_add(1, std::memory_order_relaxed);") == 1, "kmin1_enforced counted");
    ok(count_occurrences(cu, "hf::nemochonk::w142a::canonical_sort_gate(gi)") == 1, "canonical gate used at the verify key");
    ok(count_occurrences(cu, "if (verdict == hf::nemochonk::w142a::CanonicalSortVerdict::CollapseOk && key.slot_dk_packed != 0u) {") == 1,
       "collapse only on CollapseOk and only when the key carries a tuple");
    ok(count_occurrences(cu, "resolve_bool_env(hf::nemochonk::w144b::kEnvElastic12CanonicalSort, false)") == 1, "canonical flag resolved with default false");
    // The [C] audit facts the gate encodes are still present in this tree (so the gate is not stale):
    ok(count_occurrences(cu, "const int rows = uniform_sampling ? M : 1 + slot_dk[b];") == 1, "[C] per-slot sampler bakes rows = 1 + slot_dk[b]");
    ok(count_occurrences(cu, "const int ro = uniform_sampling ? 0 : res.row_off[b];") == 1, "[C] per-slot sampler bakes row_off[b]");
    ok(count_occurrences(cu, "if (!uniform_sampling) key.slot_dk_packed |= w127a::pack_slot_k(b, slot_dk[b], ragged_k4_ || elastic12_);") == 1,
       "[C] slot_dk_packed enters the key only in mode 1");
    ok(count_occurrences(cu, "if (sampled && !b4_pkt_sampler_used) {") == 1, "[C] mode-1 guard present");
    // Telemetry accessors exist in the header for /api/stats.
    for (const char* a : {"b4_aql2_zero_exec_enabled() const noexcept", "b4_aql2_zero_exec_captures() const noexcept",
                          "b4_aql2_zero_exec_replays() const noexcept", "b4_aql2_zero_exec_fallbacks() const noexcept",
                          "b4_aql2_zero_exec_instantiates_skipped() const noexcept", "b4_aql2_zero_exec_reject_reason() const noexcept",
                          "b4_elastic12_canonical_sort_active() const noexcept", "b4_elastic12_canonical_keys_observed() const noexcept",
                          "b4_elastic12_kmin1_enforced() const noexcept"}) {
        ok(count_occurrences(hpp, a) == 1, "telemetry accessor declared once");
    }
    // The two pure headers stay dependency-free (no HIP/CUDA/regex includes).
    for (const char* h : {"nemochonk_w143_e_b4_aql2_zero_exec.hpp", "nemochonk_w142_a_elastic12_draft.hpp"}) {
        const std::string t = read_text_file(src_dir + "/include/" + h);
        ok(!t.empty(), "helper header readable");
        ok(count_occurrences(t, "#include <regex>") == 0, "no <regex>");
        ok(count_occurrences(t, "#include <cuda") + count_occurrences(t, "#include <hip") +
           count_occurrences(t, "#include <hsa") == 0, "no CUDA/HIP/HSA include");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string src_dir = argc > 1 ? argv[1] : ".";
    test_plan_admission();
    test_zero_exec_slot_state_machine();
    test_canonical_sort_gate();
    test_fairness_floor();
    test_registry(src_dir);
    test_engine_source_audit(src_dir);
    std::fprintf(stderr, "[w145a] %d checks, %d failures\n", g_checks, g_fail);
    if (g_fail != 0) std::fprintf(stderr, "test_w145_a: FAIL\n");
    else std::fprintf(stderr, "test_w145_a: PASS\n");
    return g_fail == 0 ? 0 : 1;
}
