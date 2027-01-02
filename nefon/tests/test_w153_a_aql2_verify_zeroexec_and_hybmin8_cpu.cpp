// Wave-153-A CPU Unit & Audit Test:
//   Pillar 1: AQL-2 Zero-Exec on batch_verify_graph_cache_ (NEFON_B4_AQL2_VERIFY_ZERO_EXEC)
//   Pillar 2: Live NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER=8 (select_global_cold_experts_hybrid_min)
//
// Pure ISO C++20, 0% GPU. Runs under ASan+UBSan (-Wall -Wextra -Werror -Wpedantic -UNDEBUG)
// and clang++ -O3 (-Wall -Wextra -Werror -Wpedantic -UNDEBUG). Exit code 0 = PASS.

#include "nemochonk_w153_a_aql2_verify_zeroexec_and_hybmin8.hpp"
#include "nemochonk_w146_c_global_cold_and_l2_lora.hpp"
#include "nemochonk_w124_decode.hpp"
#include "nemochonk_w133_e_graph_vram_collapse.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

size_t count_occurrences(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0u;
    size_t count = 0u;
    size_t pos = 0u;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Mock entry matching BatchVerifyGraphEntry (supports is_live() / is_zero_exec()).
struct MockSpillExt {
    bool tier_spilled = false;
};
struct MockKey {
    uint64_t id = 0u;
    MockSpillExt w123{};
    bool operator==(const MockKey& o) const noexcept {
        return id == o.id && w123.tier_spilled == o.w123.tier_spilled;
    }
};
struct MockVerifyEntry {
    void* exec = nullptr;
    bool aql_ready = false;
    MockKey key{};
    uint64_t last_use = 0u;
    bool is_live() const noexcept { return exec != nullptr || aql_ready; }
    bool is_zero_exec() const noexcept { return exec == nullptr && aql_ready; }
};

// Legacy mock entry WITHOUT is_live()/is_zero_exec() to verify backward compatibility.
struct MockLegacyEntry {
    void* exec = nullptr;
    MockKey key{};
    uint64_t last_use = 0u;
};

void test_pillar1_gates_and_fsm() {
    using namespace hf::nemochonk;
    // 1. Truth table for should_enable_verify_zero_exec
    for (int f = 0; f <= 1; ++f) {
        for (int a = 0; a <= 1; ++a) {
            for (int d = 0; d <= 1; ++d) {
                const bool got = w153a::should_enable_verify_zero_exec(f != 0, a != 0, d != 0);
                const bool exp = (f != 0) && (a != 0) && (d == 0);
                check(got == exp, "should_enable_verify_zero_exec truth table");
            }
        }
    }

    // 2. Sync drain proof before any D2H / prefix_only select
    for (int p = 0; p <= 1; ++p) {
        for (int ac = 0; ac <= 1; ++ac) {
            for (int ro = 0; ro <= 1; ++ro) {
                for (int lp = 0; lp <= 1; ++lp) {
                    const bool got = w153a::verify_requires_sync_drain_before_d2h(
                        p != 0, ac != 0, ro != 0, lp != 0);
                    const bool exp = (p || ac || ro || lp);
                    check(got == exp, "verify_requires_sync_drain_before_d2h truth table");
                }
            }
        }
    }

    const w143e::B4Aql2ReplayPolicy zx_policy = w143e::B4Aql2ReplayPolicy::make_zero_exec(8192u);
    const w143e::B4Aql2ReplayPolicy legacy_policy = w143e::B4Aql2ReplayPolicy::legacy_default();
    w143e::B4Aql2ReplayPolicy bad_fence = zx_policy;
    bad_fence.fence_opt = 1u;
    w143e::B4Aql2ReplayPolicy bad_vram = zx_policy;
    bad_vram.vram_kernargs = false;
    w143e::B4Aql2ReplayPolicy bad_pool = zx_policy;
    bad_pool.shared_queue_pool = false;
    w143e::B4Aql2ReplayPolicy bad_ring = zx_policy;
    bad_ring.ring_size = 5000u; // non-pow2

    const w143e::PlanFacts good_facts{true, 128u, 0u, false, true};
    const w143e::PlanVerdict good_verdict = w143e::validate_plan_for_zero_exec(good_facts);
    check(good_verdict.ok, "good pure-kernel plan admitted");

    // 3. Direct zero-exec capture -> replay -> evict
    {
        w153a::VerifyZeroExecStats stats;
        w153a::VerifyZeroExecSlotState slot;
        const auto a1 = slot.commit_capture(101u, zx_policy, good_verdict, true, true, 1u, &stats);
        check(a1 == w153a::VerifySlotAction::SkipInstantiateZeroExec, "direct zero-exec skips instantiate");
        check(slot.is_live() && slot.is_zero_exec() && !slot.has_exec && slot.aql_ready, "slot is live zero-exec");
        check(slot.matches_key(101u) && !slot.matches_key(102u), "key match semantics");
        check(slot.ownership_balanced(), "ownership balanced after capture");

        check(slot.pre_launch(2u) == w153a::VerifySlotAction::ReplayAql2Sync, "pre_launch picks ReplayAql2Sync");
        check(slot.handle_aql_outcome(w143e::ReplayOutcomeMirror::Completed, &stats) ==
                  w153a::VerifySlotAction::ReplayAql2Sync,
              "Completed replay stays zero-exec");

        const auto ev = slot.evict_or_heal(&stats);
        check(ev == w153a::VerifySlotAction::EvictedZeroExec, "evict reports EvictedZeroExec");
        check(!slot.is_live() && !slot.is_zero_exec() && slot.ownership_balanced(), "clean state after evict");
        const auto snap = stats.snapshot();
        check(snap.captures == 1u && snap.execs_freed == 1u && snap.replays == 1u &&
                  snap.fallbacks == 0u && snap.evictions == 1u,
              "exact telemetry counters for capture/replay/evict");
    }

    // 4. Two-step promote: Capture -> Instantiate -> AqlCompile -> FreeExec
    {
        w153a::VerifyZeroExecStats stats;
        w153a::VerifyZeroExecSlotState slot;
        const auto a0 = slot.commit_capture(202u, legacy_policy, good_verdict, false, true, 1u, &stats);
        check(a0 == w153a::VerifySlotAction::InstantiateLegacyFallback && slot.has_exec && !slot.aql_ready,
              "legacy capture allocates exec");
        const auto a1 = slot.promote_exec_to_zero_exec(zx_policy, good_verdict, true, &stats);
        check(a1 == w153a::VerifySlotAction::DestroyExecAfterCompile, "promote frees exec after compile");
        check(slot.is_zero_exec() && slot.exec_alloc_count == 1u && slot.exec_free_count == 1u &&
                  slot.ownership_balanced(),
              "promote ownership exact");
        check(stats.snapshot().execs_freed == 1u, "promote records exec_freed");
    }

    // 5. Fail-closed fallbacks on compile failure, bad plan, bad policy
    {
        w153a::VerifyZeroExecStats stats;
        const std::array<w143e::PlanFacts, 5> bad_facts = {{
            {false, 10u, 0u, false, true},
            {true, 0u, 0u, false, true},
            {true, 10u, 1u, false, true},
            {true, 10u, 0u, true, true},
            {true, 10u, 0u, false, false},
        }};
        for (const auto& bf : bad_facts) {
            w153a::VerifyZeroExecSlotState s;
            const auto v = w143e::validate_plan_for_zero_exec(bf);
            check(!v.ok, "bad plan rejected");
            const auto a = s.commit_capture(1u, zx_policy, v, true, true, 1u, &stats);
            check(a == w153a::VerifySlotAction::InstantiateLegacyFallback && s.has_exec && !s.aql_ready,
                  "bad plan fails closed to legacy exec");
            check(s.ownership_balanced(), "bad plan ownership balanced");
        }
        for (const auto& bp : {bad_fence, bad_vram, bad_pool, bad_ring}) {
            w153a::VerifyZeroExecSlotState s;
            const auto a = s.commit_capture(2u, bp, good_verdict, true, true, 1u, &stats);
            check(a == w153a::VerifySlotAction::InstantiateLegacyFallback && s.has_exec && !s.aql_ready,
                  "bad policy fails closed to legacy exec");
            check(s.ownership_balanced(), "bad policy ownership balanced");
        }
        {
            w153a::VerifyZeroExecSlotState s;
            const auto a = s.commit_capture(3u, zx_policy, good_verdict, /*aql_built_ok=*/false, true, 1u, &stats);
            check(a == w153a::VerifySlotAction::InstantiateLegacyFallback && s.has_exec && !s.aql_ready,
                  "compile error fails closed to legacy exec");
        }
        check(stats.snapshot().fallbacks == 10u, "exact fallback count across 10 fail-closed cases");
    }

    // 6. NotSubmitted & SubmittedUnknown semantics
    {
        w153a::VerifyZeroExecStats stats;
        w153a::VerifyZeroExecSlotState s;
        s.commit_capture(55u, zx_policy, good_verdict, true, false, 1u, &stats);
        const auto ns = s.handle_aql_outcome(w143e::ReplayOutcomeMirror::NotSubmitted, &stats);
        check(ns == w153a::VerifySlotAction::FallbackEagerUncaptured,
              "zero-exec NotSubmitted requests eager uncaptured fallback (never nullptr launch)");
        check(!s.is_live() && s.ownership_balanced(), "NotSubmitted releases AQL cleanly");

        s.commit_capture(56u, zx_policy, good_verdict, true, true, 2u, &stats);
        const auto su = s.handle_aql_outcome(w143e::ReplayOutcomeMirror::SubmittedUnknown, &stats);
        check(su == w153a::VerifySlotAction::QuarantineAbort && s.poisoned && !s.is_live(),
              "SubmittedUnknown poisons and quarantines slot");
        check(s.pre_launch(3u) == w153a::VerifySlotAction::QuarantineAbort,
              "poisoned slot stays quarantined on subsequent pre_launch");
        check(s.ownership_balanced(), "ownership balanced after quarantine");
    }

    // 7. 10,000-step deterministic FSM stress fuzz (0 double-free, 0 leak, exact counter conservation)
    {
        w153a::VerifyZeroExecStats stats;
        std::array<w153a::VerifyZeroExecSlotState, 64> slots{};
        uint64_t rng = 0x153A'CAFE'BABE'0001ULL;
        uint64_t clock = 0u;
        for (int step = 0; step < 10000; ++step) {
            const uint64_t r = splitmix64(rng);
            const size_t idx = static_cast<size_t>(r & 63u);
            auto& s = slots[idx];
            const uint64_t op = (r >> 8) % 100u;
            ++clock;
            if (op < 30u) {
                const bool use_zx = ((r >> 16) & 1u) != 0u;
                const bool plan_ok = ((r >> 17) % 5u) != 0u;
                const bool build_ok = ((r >> 20) % 4u) != 0u;
                const bool spilled = ((r >> 22) & 1u) != 0u;
                const auto v = plan_ok ? good_verdict
                                       : w143e::validate_plan_for_zero_exec({true, 10u, 1u, false, true});
                (void)s.commit_capture(1000u + (r >> 24) % 512u,
                                       use_zx ? zx_policy : legacy_policy, v, build_ok, spilled, clock, &stats);
            } else if (op < 40u) {
                const bool build_ok = ((r >> 16) & 1u) != 0u;
                (void)s.promote_exec_to_zero_exec(zx_policy, good_verdict, build_ok, &stats);
            } else if (op < 85u) {
                const auto pre = s.pre_launch(clock);
                if (pre == w153a::VerifySlotAction::ReplayAql2Sync) {
                    const uint64_t out_r = (r >> 16) % 100u;
                    const auto outcome = (out_r < 90u) ? w143e::ReplayOutcomeMirror::Completed
                                         : (out_r < 98u) ? w143e::ReplayOutcomeMirror::NotSubmitted
                                                         : w143e::ReplayOutcomeMirror::SubmittedUnknown;
                    const auto res = s.handle_aql_outcome(outcome, &stats);
                    check(res != w153a::VerifySlotAction::FallbackHipGraphExec || s.has_exec,
                          "fuzz: never FallbackHipGraphExec without non-null exec");
                }
            } else if (op < 99u) {
                (void)s.evict_or_heal(&stats);
            } else {
                // Full W140-C healer reset across all 64 slots (~1% of steps)
                for (auto& all : slots) (void)all.evict_or_heal(&stats);
            }
            check(s.ownership_balanced(), "fuzz: ownership always balanced");
        }
        for (auto& s : slots) (void)s.evict_or_heal(&stats);
        uint64_t total_exec_alloc = 0u, total_exec_free = 0u;
        uint64_t total_aql_alloc = 0u, total_aql_free = 0u;
        for (const auto& s : slots) {
            total_exec_alloc += s.exec_alloc_count;
            total_exec_free += s.exec_free_count;
            total_aql_alloc += s.aql_alloc_count;
            total_aql_free += s.aql_free_count;
        }
        check(total_exec_alloc == total_exec_free, "fuzz: 0 exec leaks, 0 double-frees");
        check(total_aql_alloc == total_aql_free, "fuzz: 0 AQL session leaks, 0 double-frees");
        const auto snap = stats.snapshot();
        check(snap.captures == total_aql_alloc, "fuzz: captures == total_aql_alloc");
        check(snap.replays > 200u && snap.fallbacks > 100u && snap.evictions > 100u,
              "fuzz: exercised all major transitions");
        std::printf("[w153a] Pillar 1 FSM 10k-step fuzz ok: captures=%lu replays=%lu execs_freed=%lu fallbacks=%lu evictions=%lu\n",
                    static_cast<unsigned long>(snap.captures),
                    static_cast<unsigned long>(snap.replays),
                    static_cast<unsigned long>(snap.execs_freed),
                    static_cast<unsigned long>(snap.fallbacks),
                    static_cast<unsigned long>(snap.evictions));
    }
}

void test_pillar1_cache_lru_zero_exec_coexistence() {
    using namespace hf::nemochonk;
    // Mixed legacy + zero-exec across buckets 1..4
    std::vector<std::vector<MockVerifyEntry>> cache(5);
    for (auto& b : cache) b.resize(4);

    cache[1][0] = {reinterpret_cast<void*>(0x1001), false, {10u, {true}}, 5u};
    cache[2][0] = {nullptr, true, {20u, {true}}, 2u}; // oldest spilled (ZERO-EXEC!)
    cache[3][0] = {reinterpret_cast<void*>(0x3001), false, {30u, {true}}, 7u};
    cache[4][0] = {nullptr, true, {40u, {true}}, 9u}; // newer spilled (ZERO-EXEC!)

    // w124::graph_entry must hit on zero-exec slot without evicting
    bool ev_zx = false;
    MockKey ev_key{};
    auto& hit = w124::graph_entry(
        cache[2], MockKey{20u, {true}}, true,
        [](void* p) { check(p != nullptr, "destroy must never receive nullptr"); },
        &ev_key, &ev_zx);
    check(&hit == &cache[2][0] && hit.is_zero_exec() && !ev_zx,
          "w124::graph_entry hits zero-exec BatchVerify slot");

    // Global LRU eviction must pick cache[2][0] (zero-exec, last_use=2) WITHOUT calling destroy(nullptr)
    int destroy_calls = 0;
    std::vector<uintptr_t> destroyed_ptrs;
    int gev = w133e::evict_global_lru_spilled_verify_graphs_to_fit(
        cache, 4, /*live=*/4, /*cap=*/4,
        [&](void* p) {
            ++destroy_calls;
            check(p != nullptr, "w133e destroy must never receive nullptr");
            destroyed_ptrs.push_back(reinterpret_cast<uintptr_t>(p));
        });
    check(gev == 1, "global LRU evicted 1 zero-exec entry");
    check(!cache[2][0].is_live() && !cache[2][0].aql_ready, "evicted zero-exec entry cleared");
    check(destroy_calls == 0, "zero-exec eviction did not call destroy(nullptr)");

    // Next eviction picks cache[1][0] (legacy exec=0x1001, last_use=5) and calls destroy(0x1001)
    gev = w133e::evict_global_lru_spilled_verify_graphs_to_fit(
        cache, 4, /*live=*/3, /*cap=*/3,
        [&](void* p) {
            ++destroy_calls;
            destroyed_ptrs.push_back(reinterpret_cast<uintptr_t>(p));
        });
    check(gev == 1 && destroy_calls == 1 && destroyed_ptrs[0] == 0x1001u,
          "legacy spilled eviction still calls destroy(exec)");

    // Backward-compat: legacy entry WITHOUT is_live() still compiles & works
    std::vector<std::vector<MockLegacyEntry>> leg(3);
    for (auto& b : leg) b.resize(2);
    leg[1][0] = {reinterpret_cast<void*>(0xBEEF), {1u, {true}}, 3u};
    int leg_d = 0;
    const int lev = w133e::evict_global_lru_spilled_verify_graphs_to_fit(
        leg, 2, 1, 1, [&](void* p) { if (p) ++leg_d; });
    check(lev == 1 && leg_d == 1 && leg[1][0].exec == nullptr, "w133e legacy struct compat ok");
}

bool load_hits_json_simple(const std::string& path, int L, int E, std::vector<uint64_t>& out) {
    std::string err;
    return hf::nemochonk::w146c::load_expert_hits_counts_json_minimal(path, L, E, out, &err);
}

void test_pillar2_hybrid_min_wiring() {
    using namespace hf::nemochonk;
    // 1. Edge-case matrix for plan_global_cold_dispatch
    {
        auto p = w153a::plan_global_cold_dispatch(nullptr, 28, 512, 1400);
        check(!p.use_hybrid_min && !p.invalid_requested && p.min_per_layer == 0, "null -> legacy pure global");
        p = w153a::plan_global_cold_dispatch("", 28, 512, 1400);
        check(!p.use_hybrid_min && !p.invalid_requested && p.min_per_layer == 0, "empty -> legacy pure global");
        p = w153a::plan_global_cold_dispatch("0", 28, 512, 1400);
        check(!p.use_hybrid_min && !p.invalid_requested && p.min_per_layer == 0, "0 -> legacy pure global");
        p = w153a::plan_global_cold_dispatch("-8", 28, 512, 1400);
        check(!p.use_hybrid_min && p.invalid_requested, "negative -> fail-closed");
        p = w153a::plan_global_cold_dispatch("abc", 28, 512, 1400);
        check(!p.use_hybrid_min && p.invalid_requested, "malformed -> fail-closed");
        p = w153a::plan_global_cold_dispatch("8x", 28, 512, 1400);
        check(!p.use_hybrid_min && p.invalid_requested, "trailing garbage -> fail-closed");
        p = w153a::plan_global_cold_dispatch("513", 28, 512, 15000);
        check(!p.use_hybrid_min && p.invalid_requested, ">512 -> fail-closed");
        p = w153a::plan_global_cold_dispatch("8", 28, 4, 1400);
        check(!p.use_hybrid_min && p.invalid_requested, "min > E -> fail-closed");
        p = w153a::plan_global_cold_dispatch("8", 28, 512, 0);
        check(!p.use_hybrid_min && p.invalid_requested, "cold_slots=0 with min=8 -> fail-closed");
        p = w153a::plan_global_cold_dispatch("8", 28, 512, 223);
        check(!p.use_hybrid_min && p.invalid_requested, "28*8=224 > 223 -> fail-closed");
        p = w153a::plan_global_cold_dispatch("8", 28, 512, 224);
        check(p.use_hybrid_min && !p.invalid_requested && p.min_per_layer == 8, "28*8=224 exact -> active");
        p = w153a::plan_global_cold_dispatch("8", 28, 512, 1400);
        check(p.use_hybrid_min && !p.invalid_requested && p.min_per_layer == 8, "min=8 cold=1400 -> active");
    }

    // 2. Synthetic skewed 28x512 + HotPerm inv_perm + min=0 bit-identity
    {
        const int L = 28;
        const int E = 512;
        std::vector<uint64_t> hits(static_cast<size_t>(L * E));
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < E; ++e) {
                // Early layers very cold, deep layers very hot (triggers deep-layer starvation in pure global!).
                hits[static_cast<size_t>(l * E + e)] =
                    static_cast<uint64_t>((l + 1) * 10000ULL + e * 3ULL);
            }
        }
        // Build reversed HotPerm bijection per layer
        std::vector<std::vector<int32_t>> perm(static_cast<size_t>(L), std::vector<int32_t>(static_cast<size_t>(E)));
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < E; ++e) perm[static_cast<size_t>(l)][static_cast<size_t>(e)] = E - 1 - e;
        }
        std::vector<std::vector<int32_t>> inv_perm;
        std::string err;
        check(w146c::build_inv_perm_from_perm(perm, L, E, inv_perm, &err), "build_inv_perm_from_perm ok");

        const auto pure = w146c::select_global_cold_experts(hits, L, E, 1400, inv_perm);
        const auto hyb0 = w146c::select_global_cold_experts_hybrid_min(hits, L, E, 1400, 0, inv_perm);
        check(pure.ok && hyb0.ok, "pure and hyb0 both ok");
        check(pure.is_cold_new == hyb0.is_cold_new && pure.upload_order_new == hyb0.upload_order_new,
              "min_per_layer=0 is 100% bit-identical to pure global");
        check(pure.per_layer_cold_count[static_cast<size_t>(L - 1)] == 0,
              "synthetic confirms pure global starves deep layer");

        const auto hyb8 = w146c::select_global_cold_experts_hybrid_min(hits, L, E, 1400, 8, inv_perm);
        check(hyb8.ok, "hyb8 ok on synthetic 28x512");
        check(w153a::verify_hybrid_min_floor(hyb8.per_layer_cold_count, L, 8, 1400),
              "hyb8 guarantees >=8 cold slots on EVERY layer and exact total 1400");
        check(hyb8.upload_order_new.size() == static_cast<size_t>(L * E),
              "hyb8 upload_order_new covers all L*E pairs");
    }

    // 3. Real 17-wave hits JSON (if present)
    const std::string json_path = "/home/hornung/AI/scratch/w151_rocket/live_expert_hits_17waves.json";
    std::vector<uint64_t> real_hits;
    if (load_hits_json_simple(json_path, 28, 512, real_hits)) {
        for (int cold_slots : {224, 448, 896, 1400, 2000}) {
            const auto plan = w153a::plan_global_cold_dispatch("8", 28, 512, cold_slots);
            check(plan.use_hybrid_min && plan.min_per_layer == 8, "real 17-wave plan active");
            const auto pure = w146c::select_global_cold_experts(real_hits, 28, 512, cold_slots);
            const auto hyb8 = w146c::select_global_cold_experts_hybrid_min(real_hits, 28, 512, cold_slots, 8);
            check(pure.ok && hyb8.ok, "real 17-wave pure/hyb8 ok");
            check(w153a::verify_hybrid_min_floor(hyb8.per_layer_cold_count, 28, 8, cold_slots),
                  "real 17-wave >=8 floor on ALL 28 layers and exact budget");
            const int pure_min = *std::min_element(pure.per_layer_cold_count.begin(), pure.per_layer_cold_count.end());
            const int hyb_min = *std::min_element(hyb8.per_layer_cold_count.begin(), hyb8.per_layer_cold_count.end());
            check(hyb_min >= 8 && hyb_min >= pure_min, "hyb8 never worse min-layer coverage than pure");
            std::printf("[w153a] real 17-wave cold=%d: pure_min=%d hyb8_min=%d hyb8_cold_hits=%lu (pure=%lu)\n",
                        cold_slots, pure_min, hyb_min,
                        static_cast<unsigned long>(hyb8.global_cold_hits),
                        static_cast<unsigned long>(pure.global_cold_hits));
        }
    } else {
        std::printf("[w153a] note: %s not accessible; skipped real 17-wave subtest\n", json_path.c_str());
    }
}

void test_registry_and_source_audit() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& s : reg) {
        if (!seen.insert(std::string(s.name)).second) {
            ++dupes;
            std::fprintf(stderr, "DUPLICATE setting: %s\n", s.name);
        }
    }
    check(dupes == 0, "zero duplicate settings in settings_registry");

    const auto* zx = hf::settings::find_spec("NEFON_B4_AQL2_VERIFY_ZERO_EXEC");
    check(zx != nullptr, "NEFON_B4_AQL2_VERIFY_ZERO_EXEC registered");
    if (zx) {
        check(zx->type == hf::settings::Type::Bool, "NEFON_B4_AQL2_VERIFY_ZERO_EXEC is Bool");
        check(std::string(zx->default_value) == "0", "NEFON_B4_AQL2_VERIFY_ZERO_EXEC defaults to 0");
    }
    const auto* mpl = hf::settings::find_spec("NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER");
    check(mpl != nullptr, "NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER registered");
    if (mpl) {
        check(mpl->type == hf::settings::Type::Int, "NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER is Int");
        check(std::string(mpl->default_value) == "0", "NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER defaults to 0");
    }

    // Locate repo root from NEFON_SOURCE_DIR or __FILE__
    std::string nefon_dir;
    if (const char* env_dir = std::getenv("NEFON_SOURCE_DIR"); env_dir && env_dir[0]) {
        nefon_dir = env_dir;
    } else {
        std::string f = __FILE__;
        const size_t pos = f.rfind("/tests/");
        if (pos != std::string::npos) nefon_dir = f.substr(0, pos);
    }
    check(!nefon_dir.empty(), "resolved nefon source dir for static audit");
    if (nefon_dir.empty()) return;

    const std::string hdr = read_file_text(nefon_dir + "/include/nemochonk_w153_a_aql2_verify_zeroexec_and_hybmin8.hpp");
    check(!hdr.empty(), "w153a header readable");
    check(hdr.find("#include <regex>") == std::string::npos, "zero <regex> in w153a header");
    check(hdr.find("__int128") == std::string::npos, "zero __int128 in w153a header");
    check(hdr.find("cuda_runtime") == std::string::npos && hdr.find("hip_runtime") == std::string::npos,
          "zero CUDA/HIP includes in w153a header");

    const std::string eng_hpp = read_file_text(nefon_dir + "/include/nemochonk_engine.hpp");
    const std::string eng_cu = read_file_text(nefon_dir + "/csrc/nemochonk/nemochonk_engine.cu");
    const std::string moe_cu = read_file_text(nefon_dir + "/csrc/nemochonk/nemochonk_moe_pool.cu");
    const std::string w133_hpp = read_file_text(nefon_dir + "/include/nemochonk_w133_e_graph_vram_collapse.hpp");

    check(count_occurrences(eng_hpp, "BatchVerify = 5, Count = 6") == 1u, "aql_wire::Kind::BatchVerify added");
    check(count_occurrences(eng_hpp, "bool launch_batch_verify_graph_aql(") == 1u, "launch_batch_verify_graph_aql declared");
    check(count_occurrences(eng_hpp, "b4_aql2_verify_zero_exec_replays()") == 1u, "verify zero-exec replays getter");
    check(count_occurrences(eng_hpp, "b4_aql2_verify_zero_exec_execs_freed()") == 1u, "verify zero-exec execs_freed getter");
    check(count_occurrences(eng_hpp, "b4_aql2_verify_zero_exec_fallbacks()") == 1u, "verify zero-exec fallbacks getter");
    check(count_occurrences(eng_cu, "aql_wire::Kind::BatchVerify") >= 2u, "BatchVerify wired at capture & build");
    check(count_occurrences(eng_cu, "launch_batch_verify_graph_aql(") == 2u, "1 def + 1 caller for BatchVerify launch");
    check(count_occurrences(eng_cu, "if (preserve_spilled && e.is_live() && e.key.w123.tier_spilled)") == 1u,
          "destroy_batch_graphs preserves live zero-exec verify entries");
    check(count_occurrences(eng_cu, "b4_aql2_verify_zero_exec_stats_.record_eviction()") == 2u,
          "verify zero-exec evictions counted at LRU + destroy_batch_graphs");
    check(count_occurrences(moe_cu, "select_global_cold_experts_hybrid_min(") == 1u,
          "nemochonk_moe_pool.cu calls select_global_cold_experts_hybrid_min");
    check(count_occurrences(moe_cu, "plan_global_cold_dispatch(") == 1u,
          "nemochonk_moe_pool.cu uses plan_global_cold_dispatch");
    check(count_occurrences(w133_hpp, "if (victim->exec) destroy(victim->exec);") == 1u,
          "w133e global LRU eviction guards against destroy(nullptr)");
}

} // namespace

int main() {
    test_pillar1_gates_and_fsm();
    test_pillar1_cache_lru_zero_exec_coexistence();
    test_pillar2_hybrid_min_wiring();
    test_registry_and_source_audit();
    std::printf("[w153a] %d checks, %d failures\n", g_checks, g_fail);
    if (g_fail != 0) {
        std::fprintf(stderr, "test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu: FAIL\n");
        return 1;
    }
    std::printf("test_w153_a_aql2_verify_zeroexec_and_hybmin8_cpu: PASS\n");
    return 0;
}
