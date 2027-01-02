#pragma once
// ============================================================================
// Wave-153-A:
//   Pillar 1: AQL-2 Zero-Exec on batch_verify_graph_cache_
//             (NEFON_B4_AQL2_VERIFY_ZERO_EXEC, default "0").
//             Decouples BatchVerifyGraphEntry liveness from exec != nullptr
//             so pure-kernel verify plans skip cudaGraphInstantiate (freeing
//             ~40..150 MiB of hipGraphExec_t VRAM) and replay synchronously
//             via GraphKind::Verify before D2H logits/accept readback
//             (0 RAW/WAW hazard). Any doubt fails closed to legacy
//             cudaGraphInstantiate / cudaGraphLaunch.
//
//   Pillar 2: Live wiring of NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER (default "0")
//             in nemochonk_moe_pool.cu to call w146c::select_global_cold_experts_hybrid_min
//             when min_per_layer > 0 (0 = bit-identical pure global legacy).
//
// Pure ISO C++20 header: zero regex, zero 128-bit GNU int ext, zero GPU runtime includes.
// Compiles cleanly under -Wall -Wextra -Werror -Wpedantic -UNDEBUG.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

#include "nemochonk_w143_e_b4_aql2_zero_exec.hpp"

namespace hf {
namespace nemochonk {
namespace w153a {

// ============================================================================
// 0. Environment Flag Constants
// ============================================================================

inline constexpr const char* kEnvVerifyZeroExec = "NEFON_B4_AQL2_VERIFY_ZERO_EXEC";
inline constexpr const char* kEnvGlobalColdMinPerLayer = "NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER";
inline constexpr int kDefaultGlobalColdMinPerLayer = 0;
inline constexpr int kMaxGlobalColdMinPerLayer = 512;

// ============================================================================
// 1. Pillar 1: BatchVerify AQL-2 Zero-Exec Telemetry & FSM
// ============================================================================

struct VerifyZeroExecSnapshot {
    uint64_t captures = 0u;
    uint64_t replays = 0u;
    uint64_t execs_freed = 0u;
    uint64_t fallbacks = 0u;
    uint64_t evictions = 0u;
};

struct VerifyZeroExecStats {
    std::atomic<uint64_t> captures{0u};
    std::atomic<uint64_t> replays{0u};
    std::atomic<uint64_t> execs_freed{0u};
    std::atomic<uint64_t> fallbacks{0u};
    std::atomic<uint64_t> evictions{0u};

    void reset() noexcept {
        captures.store(0u, std::memory_order_relaxed);
        replays.store(0u, std::memory_order_relaxed);
        execs_freed.store(0u, std::memory_order_relaxed);
        fallbacks.store(0u, std::memory_order_relaxed);
        evictions.store(0u, std::memory_order_relaxed);
    }

    void record_capture() noexcept { captures.fetch_add(1u, std::memory_order_relaxed); }
    void record_replay() noexcept { replays.fetch_add(1u, std::memory_order_relaxed); }
    void record_exec_freed() noexcept { execs_freed.fetch_add(1u, std::memory_order_relaxed); }
    void record_fallback() noexcept { fallbacks.fetch_add(1u, std::memory_order_relaxed); }
    void record_eviction() noexcept { evictions.fetch_add(1u, std::memory_order_relaxed); }

    VerifyZeroExecSnapshot snapshot() const noexcept {
        VerifyZeroExecSnapshot s{};
        s.captures = captures.load(std::memory_order_relaxed);
        s.replays = replays.load(std::memory_order_relaxed);
        s.execs_freed = execs_freed.load(std::memory_order_relaxed);
        s.fallbacks = fallbacks.load(std::memory_order_relaxed);
        s.evictions = evictions.load(std::memory_order_relaxed);
        return s;
    }
};

// Strict fail-closed enable predicate for BatchVerify AQL-2 Zero-Exec.
[[nodiscard]] constexpr bool should_enable_verify_zero_exec(bool flag_enabled,
                                                            bool aql_mode_on,
                                                            bool aql_disabled) noexcept {
    return flag_enabled && aql_mode_on && !aql_disabled;
}

// Synchronous drain proof: BatchVerify MUST drain (complete AQL execution) before
// ANY post-verify emit_select() (prefix_only) or D2H readback (accept counts,
// argmax/sampled outputs, logprobs). Returning true mandates sync completion.
[[nodiscard]] constexpr bool verify_requires_sync_drain_before_d2h(bool prefix_only,
                                                                   bool read_accept_counts,
                                                                   bool read_outputs,
                                                                   bool read_logprobs) noexcept {
    return prefix_only || read_accept_counts || read_outputs || read_logprobs;
}

// Action returned by VerifyZeroExecSlotState transitions.
enum class VerifySlotAction : uint8_t {
    None = 0,
    SkipInstantiateZeroExec = 1,
    DestroyExecAfterCompile = 2,
    InstantiateLegacyFallback = 3,
    ReplayAql2Sync = 4,
    FallbackHipGraphExec = 5,
    FallbackEagerUncaptured = 6,
    QuarantineAbort = 7,
    EvictedZeroExec = 8,
    EvictedLegacyExec = 9,
};

// Pure state machine mirroring BatchVerifyGraphEntry lifecycle:
//   Empty -> Capture -> AqlCompile -> (SkipInstantiate | FreeExec) -> Replay -> Evict/HealerReset
// Guarantees:
//   - Never releases/destroys exec twice (no double-free).
//   - Never returns cudaGraphLaunch(nullptr) (zero-exec NotSubmitted => FallbackEagerUncaptured).
//   - SubmittedUnknown ALWAYS poisons and quarantines (NO fallback).
//   - Any AQL compile/policy/plan failure keeps legacy exec intact.
struct VerifyZeroExecSlotState {
    uint64_t key = 0u;
    bool aql_ready = false;
    bool has_exec = false;
    bool poisoned = false;
    bool tier_spilled = false;
    uint64_t last_use = 0u;
    uint64_t exec_alloc_count = 0u;
    uint64_t exec_free_count = 0u;
    uint64_t aql_alloc_count = 0u;
    uint64_t aql_free_count = 0u;
    uint64_t aql_replays = 0u;
    uint64_t fallbacks = 0u;

    [[nodiscard]] constexpr bool is_live() const noexcept {
        return !poisoned && (has_exec || aql_ready);
    }

    [[nodiscard]] constexpr bool is_zero_exec() const noexcept {
        return !poisoned && !has_exec && aql_ready;
    }

    [[nodiscard]] constexpr bool matches_key(uint64_t k) const noexcept {
        return is_live() && key == k;
    }

    // Balanced ownership check (0 leaks, 0 double-frees).
    [[nodiscard]] constexpr bool ownership_balanced() const noexcept {
        return (exec_alloc_count >= exec_free_count) &&
               (aql_alloc_count >= aql_free_count) &&
               ((exec_alloc_count - exec_free_count) == (has_exec ? 1u : 0u)) &&
               ((aql_alloc_count - aql_free_count) == (aql_ready ? 1u : 0u));
    }

    // Direct capture path matching BatchDecode / BatchVerify W145-A pattern:
    // AQL session is built BEFORE cudaGraphInstantiate; if admissible, skip instantiate entirely.
    VerifySlotAction commit_capture(uint64_t slot_key,
                                    const w143e::B4Aql2ReplayPolicy& policy,
                                    const w143e::PlanVerdict& plan_verdict,
                                    bool aql_built_ok,
                                    bool spilled,
                                    uint64_t use_clock,
                                    VerifyZeroExecStats* stats = nullptr) noexcept {
        // Teardown any prior occupant cleanly before committing new capture.
        if (has_exec || aql_ready || poisoned) {
            (void)evict_or_heal(stats);
        }
        key = slot_key;
        tier_spilled = spilled;
        last_use = use_clock;
        poisoned = false;

        if (w143e::should_skip_instantiate(policy, plan_verdict, aql_built_ok)) {
            aql_ready = true;
            ++aql_alloc_count;
            has_exec = false;
            if (stats != nullptr) {
                stats->record_capture();
                stats->record_exec_freed();
            }
            return VerifySlotAction::SkipInstantiateZeroExec;
        }

        // Legacy fail-closed fallback: keep hipGraphExec_t alive.
        has_exec = true;
        ++exec_alloc_count;
        aql_ready = false;
        ++fallbacks;
        if (policy.zero_exec_enabled && stats != nullptr) {
            stats->record_fallback();
        }
        return VerifySlotAction::InstantiateLegacyFallback;
    }

    // Alternative two-step path: Capture -> Instantiate(exec) -> AqlCompile -> FreeExec.
    // Useful when an existing legacy exec is promoted to zero-exec after AQL compile succeeds.
    VerifySlotAction promote_exec_to_zero_exec(const w143e::B4Aql2ReplayPolicy& policy,
                                               const w143e::PlanVerdict& plan_verdict,
                                               bool aql_built_ok,
                                               VerifyZeroExecStats* stats = nullptr) noexcept {
        if (poisoned) return VerifySlotAction::QuarantineAbort;
        if (!has_exec) return VerifySlotAction::None;
        if (!w143e::should_skip_instantiate(policy, plan_verdict, aql_built_ok)) {
            ++fallbacks;
            if (policy.zero_exec_enabled && stats != nullptr) {
                stats->record_fallback();
            }
            return VerifySlotAction::InstantiateLegacyFallback;
        }
        // Compile succeeded: attach AQL session and destroy existing exec to free VRAM.
        if (!aql_ready) {
            aql_ready = true;
            ++aql_alloc_count;
        }
        has_exec = false;
        ++exec_free_count;
        if (stats != nullptr) {
            stats->record_capture();
            stats->record_exec_freed();
        }
        return VerifySlotAction::DestroyExecAfterCompile;
    }

    VerifySlotAction pre_launch(uint64_t use_clock) noexcept {
        if (poisoned) return VerifySlotAction::QuarantineAbort;
        if (!is_live()) return VerifySlotAction::None;
        last_use = use_clock;
        if (aql_ready) return VerifySlotAction::ReplayAql2Sync;
        return VerifySlotAction::FallbackHipGraphExec;
    }

    VerifySlotAction handle_aql_outcome(w143e::ReplayOutcomeMirror outcome,
                                        VerifyZeroExecStats* stats = nullptr) noexcept {
        if (poisoned) return VerifySlotAction::QuarantineAbort;
        if (outcome == w143e::ReplayOutcomeMirror::Completed) {
            ++aql_replays;
            if (stats != nullptr) stats->record_replay();
            return VerifySlotAction::ReplayAql2Sync;
        }
        if (outcome == w143e::ReplayOutcomeMirror::SubmittedUnknown) {
            // Drain/quarantine contract: session is moved to quarantine vector, NEVER fallback.
            if (aql_ready) {
                aql_ready = false;
                ++aql_free_count;
            }
            poisoned = true;
            return VerifySlotAction::QuarantineAbort;
        }
        // NotSubmitted: 0 packets rung; drop session safely and fall back.
        if (aql_ready) {
            aql_ready = false;
            ++aql_free_count;
        }
        ++fallbacks;
        if (stats != nullptr) stats->record_fallback();
        return has_exec ? VerifySlotAction::FallbackHipGraphExec
                        : VerifySlotAction::FallbackEagerUncaptured;
    }

    // Evict or low-VRAM healer reset: deterministically release AQL session and exec (if any).
    VerifySlotAction evict_or_heal(VerifyZeroExecStats* stats = nullptr) noexcept {
        const bool was_zero = is_zero_exec();
        const bool was_exec = has_exec;
        if (aql_ready) {
            aql_ready = false;
            ++aql_free_count;
        }
        if (has_exec) {
            has_exec = false;
            ++exec_free_count;
        }
        poisoned = false;
        key = 0u;
        tier_spilled = false;
        last_use = 0u;
        if (was_zero) {
            if (stats != nullptr) stats->record_eviction();
            return VerifySlotAction::EvictedZeroExec;
        }
        if (was_exec) return VerifySlotAction::EvictedLegacyExec;
        return VerifySlotAction::None;
    }
};

// Generic liveness helper matching w124::entry_is_live / w124::entry_is_zero_exec.
template <class E>
constexpr bool verify_entry_is_live(const E& e) noexcept {
    if constexpr (requires { { e.is_live() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(e.is_live());
    } else {
        return e.exec != nullptr;
    }
}

template <class E>
constexpr bool verify_entry_is_zero_exec(const E& e) noexcept {
    if constexpr (requires { { e.is_zero_exec() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(e.is_zero_exec());
    } else {
        return false;
    }
}

// ============================================================================
// 2. Pillar 2: NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER Live Dispatch Planner
// ============================================================================

struct GlobalColdDispatchPlan {
    bool use_hybrid_min = false;
    bool invalid_requested = false;
    int min_per_layer = 0;
    std::string_view reason = "legacy_pure_global";
};

// Pure fail-closed parser & planner for NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER.
// - Null / empty / "0" / negative / malformed => legacy pure global (min_per_layer == 0).
// - Positive value > kMaxGlobalColdMinPerLayer or > experts_per_layer => invalid_requested (fail-closed).
// - Positive value with explicit_cold_slots <= 0 or L * min_per_layer > explicit_cold_slots
//   => invalid_requested (fail-closed to legacy partial upload with diagnostic).
// - Otherwise => use_hybrid_min = true, min_per_layer = parsed.
[[nodiscard]] inline GlobalColdDispatchPlan plan_global_cold_dispatch(const char* raw_min_env,
                                                                      int trunk_layers,
                                                                      int experts_per_layer,
                                                                      int explicit_cold_slots) noexcept {
    GlobalColdDispatchPlan p{};
    if (raw_min_env == nullptr || raw_min_env[0] == '\0') {
        p.reason = "unset_legacy_pure_global";
        return p;
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(raw_min_env, &end, 10);
    if (end == raw_min_env || *end != '\0') {
        p.invalid_requested = true;
        p.reason = "malformed_min_per_layer";
        return p;
    }
    if (parsed <= 0) {
        if (parsed < 0) {
            p.invalid_requested = true;
            p.reason = "negative_min_per_layer";
            return p;
        }
        p.reason = "zero_legacy_pure_global";
        return p;
    }
    if (parsed > static_cast<long long>(kMaxGlobalColdMinPerLayer)) {
        p.invalid_requested = true;
        p.reason = "min_per_layer_exceeds_max_512";
        return p;
    }
    const int min_pl = static_cast<int>(parsed);
    if (trunk_layers <= 0 || experts_per_layer <= 0) {
        p.invalid_requested = true;
        p.reason = "invalid_layer_or_expert_count";
        return p;
    }
    if (min_pl > experts_per_layer) {
        p.invalid_requested = true;
        p.reason = "min_per_layer_exceeds_experts_per_layer";
        return p;
    }
    if (explicit_cold_slots <= 0) {
        p.invalid_requested = true;
        p.reason = "min_per_layer_requires_explicit_cold_slots";
        return p;
    }
    const int64_t required_floor =
        static_cast<int64_t>(trunk_layers) * static_cast<int64_t>(min_pl);
    if (required_floor > static_cast<int64_t>(explicit_cold_slots)) {
        p.invalid_requested = true;
        p.reason = "L_times_min_per_layer_exceeds_cold_slots";
        return p;
    }
    p.use_hybrid_min = true;
    p.min_per_layer = min_pl;
    p.reason = "hybrid_min_active";
    return p;
}

// Verifies the exact per-layer cold floor invariant and exact total cold budget.
[[nodiscard]] inline bool verify_hybrid_min_floor(const std::vector<int>& per_layer_cold_count,
                                                  int num_layers,
                                                  int min_per_layer,
                                                  int expected_total_cold) noexcept {
    if (num_layers <= 0 || min_per_layer < 0 || expected_total_cold < 0) return false;
    if (static_cast<int>(per_layer_cold_count.size()) != num_layers) return false;
    int64_t sum = 0;
    for (int c : per_layer_cold_count) {
        if (c < min_per_layer) return false;
        sum += c;
    }
    return sum == static_cast<int64_t>(expected_total_cold);
}

} // namespace w153a
} // namespace nemochonk
} // namespace hf
