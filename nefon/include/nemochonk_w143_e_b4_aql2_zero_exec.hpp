#pragma once
// ============================================================================
// Wave-143-E (INV-24B): B=4 M=12 Zero-hipGraphExec Static HSA AQL-2 Replay
// Engine Contract, Packet-Budget Validator, and Exact VRAM Ledger.
//
// Zero external dependencies (pure C++20 STL only; NO <regex>, NO HIP/HSA).
// Drop-in contract ready for Wave-144 1-line hookup in batch_verify_graph_cache_
// (nemochonk_engine.cu).
//
// Default OFF (NEFON_B4_AQL2_ZERO_EXEC=0); 100% legacy-identical when OFF.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace hf {
namespace nemochonk {
namespace w143e {

// ============================================================================
// 0. Constants
// ============================================================================

inline constexpr uint32_t kMinRingSize = 4096u;
inline constexpr uint32_t kDefaultB4RingSize = 8192u;
inline constexpr uint32_t kMaxRingSize = 32768u;
inline constexpr uint32_t kAqlPacketBytes = 64u;
inline constexpr uint32_t kKernargAlignBytes = 64u;
inline constexpr uint32_t kCompletionControlPackets = 2u; // trailing BARRIER_AND + completion headroom
inline constexpr uint32_t kSignalAndMetaBytesPerSlot = 256u;
inline constexpr uint64_t kVramBudget15MiB = 15ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;

// Mirrors aql_replay::ReplayOutcome without introducing header coupling.
enum class ReplayOutcomeMirror : uint8_t {
    NotSubmitted = 0,     // Safe: zero packets rung; fallback legal
    Completed = 1,        // Success: SYSTEM-scoped completion observed
    SubmittedUnknown = 2, // UNSAFE: quarantine & abort (NO fallback!)
};

enum class B4ReplayRetentionMode : uint8_t {
    DualRetainedAB = 0, // Keeps hipGraphExec_t alive as safe fallback on NotSubmitted (silicon A/B mode)
    ZeroExec = 1,       // Destroys cudaGraph_t after AQL build, NEVER calls cudaGraphInstantiate (0 B exec VRAM)
};

enum class B4SlotDispatchAction : uint8_t {
    MissRecapture = 0,
    LaunchAql2 = 1,
    FallbackHipGraphExec = 2,
    FallbackEager = 3,
    QuarantineAbort = 4,
};

// ============================================================================
// 1. Pure Arithmetic Helpers
// ============================================================================

constexpr bool is_pow2_u32(uint32_t x) noexcept {
    return x != 0u && (x & (x - 1u)) == 0u;
}

constexpr bool is_valid_b4_ring_size(uint32_t ring_size) noexcept {
    return ring_size >= kMinRingSize && ring_size <= kMaxRingSize && is_pow2_u32(ring_size);
}

constexpr uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x == 0u) return 1u;
    if (x > (1u << 31)) return 0u;
    uint32_t v = x - 1u;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

constexpr bool checked_align_up_u64(uint64_t value, uint64_t align, uint64_t* out) noexcept {
    if (out == nullptr || align == 0u) return false;
    const uint64_t rem = value % align;
    if (rem == 0u) {
        *out = value;
        return true;
    }
    const uint64_t add = align - rem;
    if (value > std::numeric_limits<uint64_t>::max() - add) return false;
    *out = value + add;
    return true;
}

// ============================================================================
// 2. B=4 M=12 Packet-Budget Validator
// ============================================================================
// Proves total_packets = n_kernels + n_barriers + 2 <= ring_size / 2 so
// double-buffered / wrap-free submission never stalls on ring-full.

struct PacketBudgetInput {
    uint32_t n_kernels = 0u;
    uint32_t n_barriers = 0u;
    uint32_t ring_size = kDefaultB4RingSize;
    uint32_t completion_control_packets = kCompletionControlPackets;
};

struct PacketBudgetReport {
    bool ok = false;
    uint64_t total_packets = 0u;
    uint32_t half_ring_limit = 0u;
    uint32_t ring_size = 0u;
    uint32_t headroom_packets = 0u;
    uint32_t recommended_ring_size = 0u;
    std::string_view reason = "unvalidated";
};

constexpr uint32_t recommend_b4_ring_size(uint32_t n_kernels,
                                          uint32_t n_barriers,
                                          uint32_t completion_control_packets = kCompletionControlPackets) noexcept {
    const uint64_t total = static_cast<uint64_t>(n_kernels) +
                           static_cast<uint64_t>(n_barriers) +
                           static_cast<uint64_t>(completion_control_packets);
    if (total == 0u || total > (kMaxRingSize / 2u)) return 0u;
    const uint64_t doubled = total * 2u;
    const uint32_t pow2 = next_pow2_u32(static_cast<uint32_t>(doubled));
    if (pow2 == 0u) return 0u;
    return std::max(kMinRingSize, pow2);
}

constexpr PacketBudgetReport validate_b4_packet_budget(const PacketBudgetInput& in) noexcept {
    PacketBudgetReport rep{};
    rep.ring_size = in.ring_size;
    if (in.n_kernels == 0u) {
        rep.reason = "n_kernels must be > 0";
        return rep;
    }
    if (in.completion_control_packets < kCompletionControlPackets) {
        rep.reason = "completion_control_packets must be >= 2";
        return rep;
    }
    const uint64_t total = static_cast<uint64_t>(in.n_kernels) +
                           static_cast<uint64_t>(in.n_barriers) +
                           static_cast<uint64_t>(in.completion_control_packets);
    rep.total_packets = total;
    rep.recommended_ring_size = recommend_b4_ring_size(
        in.n_kernels, in.n_barriers, in.completion_control_packets);
    if (!is_valid_b4_ring_size(in.ring_size)) {
        rep.reason = "ring_size must be a power of two in [4096, 32768]";
        return rep;
    }
    rep.half_ring_limit = in.ring_size / 2u;
    if (total > rep.half_ring_limit) {
        rep.reason = "total_packets exceeds ring_size / 2 (risk of wrap-around ring-full stall)";
        return rep;
    }
    rep.headroom_packets = static_cast<uint32_t>(rep.half_ring_limit - total);
    rep.ok = true;
    rep.reason = "ok";
    return rep;
}

// ============================================================================
// 3. Zero-hipGraphExec B=4 Replay Policy & Build/Fallback Decisions
// ============================================================================

struct B4Aql2ReplayPolicy {
    // Mapped from NEFON_B4_AQL2_ZERO_EXEC (default false = legacy-identical).
    bool zero_exec_enabled = false;
    // Mapped from NEFON_B4_AQL2_RING_SIZE (default 8192, pow2 in [4096, 32768]).
    uint32_t ring_size = kDefaultB4RingSize;
    // Retention mode:
    // - DualRetainedAB: keep hipGraphExec_t alive as fallback on NotSubmitted (safe silicon A/B).
    // - ZeroExec:       destroy cudaGraph_t immediately after AQL build succeeds, NEVER instantiate exec.
    B4ReplayRetentionMode retention_mode = B4ReplayRetentionMode::DualRetainedAB;
    // Mandatory Wave-85 fast preset for B=4 (NEVER permit slow PCIe-kernarg replay on B=4!).
    bool vram_kernargs = true;
    uint8_t fence_opt = 2u; // gfx1100 GL2-coherent AGENT release elision
    bool shared_queue_pool = true;

    static constexpr B4Aql2ReplayPolicy legacy_default() noexcept {
        return B4Aql2ReplayPolicy{};
    }

    static constexpr B4Aql2ReplayPolicy make_ab_dual_retained(uint32_t ring_sz = kDefaultB4RingSize) noexcept {
        B4Aql2ReplayPolicy p{};
        p.zero_exec_enabled = true;
        p.ring_size = ring_sz;
        p.retention_mode = B4ReplayRetentionMode::DualRetainedAB;
        p.vram_kernargs = true;
        p.fence_opt = 2u;
        p.shared_queue_pool = true;
        return p;
    }

    static constexpr B4Aql2ReplayPolicy make_zero_exec(uint32_t ring_sz = kDefaultB4RingSize) noexcept {
        B4Aql2ReplayPolicy p{};
        p.zero_exec_enabled = true;
        p.ring_size = ring_sz;
        p.retention_mode = B4ReplayRetentionMode::ZeroExec;
        p.vram_kernargs = true;
        p.fence_opt = 2u;
        p.shared_queue_pool = true;
        return p;
    }
};

struct PolicyValidation {
    bool ok = false;
    std::string_view reason = "unvalidated";
};

constexpr PolicyValidation validate_b4_aql2_policy(const B4Aql2ReplayPolicy& p) noexcept {
    if (!is_valid_b4_ring_size(p.ring_size)) {
        return {false, "ring_size must be a power of two in [4096, 32768]"};
    }
    if (!p.zero_exec_enabled) {
        return {true, "disabled (legacy hipGraphExec path)"};
    }
    // Fail closed if caller attempts to disable any mandatory Wave-85 B=4 fast-preset invariant.
    if (!p.vram_kernargs) {
        return {false, "B=4 AQL-2 requires vram_kernargs=true (PCIe kernarg stall forbidden)"};
    }
    if (p.fence_opt < 2u) {
        return {false, "B=4 AQL-2 requires fence_opt>=2 (RDNA3 GL2-coherent AGENT release elision)"};
    }
    if (!p.shared_queue_pool) {
        return {false, "B=4 AQL-2 requires shared_queue_pool=true"};
    }
    if (p.retention_mode != B4ReplayRetentionMode::DualRetainedAB &&
        p.retention_mode != B4ReplayRetentionMode::ZeroExec) {
        return {false, "unknown retention_mode"};
    }
    return {true, "ok"};
}

struct B4BuildDecision {
    bool allow_aql_build = false;
    bool instantiate_hip_graph = true;
    bool destroy_captured_graph_immediately = false;
    bool eager_fallback_on_not_submitted = false;
    std::string_view reason = "legacy";
};

// Decides exact capture->destroy/instantiate lifecycle for batch_verify_graph_cache_.
// When aql_build_ok==true and ZeroExec policy is valid, cudaGraph_t is destroyed immediately
// and cudaGraphInstantiate is NEVER called (0 B hipGraphExec_t VRAM).
constexpr B4BuildDecision evaluate_b4_build_decision(const B4Aql2ReplayPolicy& policy,
                                                     bool aql_build_ok) noexcept {
    if (!policy.zero_exec_enabled) {
        return {false, true, false, false, "NEFON_B4_AQL2_ZERO_EXEC=0 (legacy)"};
    }
    const PolicyValidation pv = validate_b4_aql2_policy(policy);
    if (!pv.ok) {
        // Fail closed back to legacy hipGraphExec path; never run slow PCIe-kernarg replay on B=4.
        return {false, true, false, false, pv.reason};
    }
    if (!aql_build_ok) {
        // AQL build failed -> instantiate hipGraphExec_t so serving remains functional.
        return {true, true, false, false, "aql_build_failed_fallback_to_hip_graph"};
    }
    if (policy.retention_mode == B4ReplayRetentionMode::ZeroExec) {
        return {true, false, true, true, "zero_exec_destroy_graph_never_instantiate"};
    }
    return {true, true, false, false, "ab_dual_retained_keep_exec_fallback"};
}

// ============================================================================
// 4. B4Aql2CacheSlot — Solves `exec == nullptr` Miss-Sentinel Blocker
// ============================================================================
// Drop-in replacement state for BatchVerifyGraphEntry in nemochonk_engine.cu.
// Decouples `aql_ready` from `has_hip_graph_exec` (`exec != nullptr`).

struct B4Aql2CacheSlot {
    uint64_t key = 0u;
    bool aql_ready = false;
    bool has_hip_graph_exec = false; // Mirrors (entry.exec != nullptr)
    bool poisoned = false;           // Set on SubmittedUnknown; slot MUST NOT be reused
    uint32_t ring_size = 0u;
    uint32_t kernel_count = 0u;
    uint32_t barrier_count = 0u;
    uint64_t aql_replays = 0u;
    uint64_t fallback_exec_count = 0u;
    uint64_t fallback_eager_count = 0u;

    // Replaces `if (e.exec && e.key == key)`!
    constexpr bool is_live() const noexcept {
        return !poisoned && (aql_ready || has_hip_graph_exec);
    }

    constexpr bool matches_key(uint64_t slot_key) const noexcept {
        return is_live() && key == slot_key;
    }

    constexpr bool is_zero_exec() const noexcept {
        return aql_ready && !has_hip_graph_exec;
    }

    // Commits a completed capture according to policy & AQL build result.
    void commit_capture(uint64_t slot_key,
                        const B4Aql2ReplayPolicy& policy,
                        bool aql_build_ok,
                        uint32_t n_kernels,
                        uint32_t n_barriers) noexcept {
        key = slot_key;
        poisoned = false;
        kernel_count = n_kernels;
        barrier_count = n_barriers;
        const B4BuildDecision dec = evaluate_b4_build_decision(policy, aql_build_ok);
        aql_ready = dec.allow_aql_build && aql_build_ok;
        has_hip_graph_exec = dec.instantiate_hip_graph;
        ring_size = aql_ready ? policy.ring_size : 0u;
    }

    // Selects pre-launch dispatch route.
    B4SlotDispatchAction decide_pre_launch(const B4Aql2ReplayPolicy& policy) const noexcept {
        if (poisoned) return B4SlotDispatchAction::QuarantineAbort;
        if (!is_live()) return B4SlotDispatchAction::MissRecapture;
        if (policy.zero_exec_enabled && aql_ready && validate_b4_aql2_policy(policy).ok) {
            return B4SlotDispatchAction::LaunchAql2;
        }
        if (has_hip_graph_exec) return B4SlotDispatchAction::FallbackHipGraphExec;
        return B4SlotDispatchAction::FallbackEager;
    }

    // Handles 3-state replay outcome from AqlReplaySession::replay_sync_ex().
    // CRITICAL: SubmittedUnknown ALWAYS quarantines & poisons (NO fallback!).
    B4SlotDispatchAction handle_aql_outcome(const B4Aql2ReplayPolicy& policy,
                                            ReplayOutcomeMirror outcome) noexcept {
        if (outcome == ReplayOutcomeMirror::Completed) {
            ++aql_replays;
            return B4SlotDispatchAction::LaunchAql2;
        }
        if (outcome == ReplayOutcomeMirror::SubmittedUnknown) {
            poisoned = true;
            aql_ready = false;
            return B4SlotDispatchAction::QuarantineAbort;
        }
        // NotSubmitted: safe pre-submit failure (0 packets emitted, 0 doorbell rings).
        if (has_hip_graph_exec && policy.retention_mode == B4ReplayRetentionMode::DualRetainedAB) {
            ++fallback_exec_count;
            return B4SlotDispatchAction::FallbackHipGraphExec;
        }
        if (has_hip_graph_exec) {
            ++fallback_exec_count;
            return B4SlotDispatchAction::FallbackHipGraphExec;
        }
        ++fallback_eager_count;
        return B4SlotDispatchAction::FallbackEager;
    }

    void reset() noexcept {
        *this = B4Aql2CacheSlot{};
    }
};

// ============================================================================
// 5. Exact VRAM Ledger Calculator (16..64 B=4 Static AQL-2 Rings)
// ============================================================================

struct VramLedgerInput {
    uint32_t n_kernels = 1000u;
    uint32_t avg_kernarg_bytes = 240u; // Rounded up to 64B alignment per kernel
    uint32_t n_rings = 64u;
    uint32_t ring_size = kDefaultB4RingSize;
    bool kernargs_in_vram = true;
    bool host_ring_only = true;     // gfx1100 HW invariant: AQL ring MUST stay in host memory
    bool shared_queue_pool = true;  // Shared pool caps live host rings to pooled_queues
    uint32_t pooled_queues = 4u;
    uint64_t est_hip_graph_exec_bytes_low = 140ULL * kMiB;
    uint64_t est_hip_graph_exec_bytes_high = 460ULL * kMiB;
};

struct VramLedgerReport {
    bool ok = false;
    uint64_t aligned_kernarg_per_kernel = 0u;
    uint64_t kernarg_slab_bytes_per_ring = 0u;
    uint64_t ring_bytes_per_queue = 0u;
    uint32_t effective_host_queues = 0u;
    uint64_t host_ring_bytes_total = 0u;
    uint64_t vram_ring_bytes_total = 0u;
    uint64_t vram_kernarg_bytes_total = 0u;
    uint64_t host_kernarg_bytes_total = 0u;
    uint64_t signal_and_meta_bytes_total = 0u;
    uint64_t total_vram_bytes = 0u;
    uint64_t total_host_bytes = 0u;
    uint64_t total_all_bytes = 0u;
    int64_t net_vram_saved_bytes_low = 0;
    int64_t net_vram_saved_bytes_high = 0;
    bool within_15mib_budget = false;
    std::string_view reason = "uncomputed";
};

constexpr VramLedgerReport compute_b4_vram_ledger(const VramLedgerInput& in) noexcept {
    VramLedgerReport r{};
    if (in.n_kernels == 0u || in.n_rings == 0u) {
        r.reason = "n_kernels and n_rings must be > 0";
        return r;
    }
    if (!is_valid_b4_ring_size(in.ring_size)) {
        r.reason = "ring_size must be a power of two in [4096, 32768]";
        return r;
    }
    uint64_t aligned_ka = 0u;
    if (!checked_align_up_u64(std::max<uint64_t>(kKernargAlignBytes, in.avg_kernarg_bytes),
                              kKernargAlignBytes, &aligned_ka)) {
        r.reason = "avg_kernarg_bytes alignment overflow";
        return r;
    }
    r.aligned_kernarg_per_kernel = aligned_ka;
    r.kernarg_slab_bytes_per_ring = static_cast<uint64_t>(in.n_kernels) * aligned_ka;
    r.ring_bytes_per_queue = static_cast<uint64_t>(in.ring_size) * kAqlPacketBytes;
    r.effective_host_queues = in.shared_queue_pool ? std::max<uint32_t>(1u, in.pooled_queues) : in.n_rings;

    const uint64_t total_ring_bytes = static_cast<uint64_t>(r.effective_host_queues) * r.ring_bytes_per_queue;
    if (in.host_ring_only) {
        r.host_ring_bytes_total = total_ring_bytes;
        r.vram_ring_bytes_total = 0u;
    } else {
        r.host_ring_bytes_total = 0u;
        r.vram_ring_bytes_total = total_ring_bytes;
    }

    const uint64_t total_ka_bytes = static_cast<uint64_t>(in.n_rings) * r.kernarg_slab_bytes_per_ring;
    if (in.kernargs_in_vram) {
        r.vram_kernarg_bytes_total = total_ka_bytes;
        r.host_kernarg_bytes_total = 0u;
    } else {
        r.vram_kernarg_bytes_total = 0u;
        r.host_kernarg_bytes_total = total_ka_bytes;
    }

    r.signal_and_meta_bytes_total = static_cast<uint64_t>(in.n_rings) * kSignalAndMetaBytesPerSlot;
    r.total_vram_bytes = r.vram_ring_bytes_total + r.vram_kernarg_bytes_total;
    r.total_host_bytes = r.host_ring_bytes_total + r.host_kernarg_bytes_total + r.signal_and_meta_bytes_total;
    r.total_all_bytes = r.total_vram_bytes + r.total_host_bytes;
    r.within_15mib_budget = (r.total_vram_bytes <= kVramBudget15MiB);
    r.net_vram_saved_bytes_low =
        static_cast<int64_t>(in.est_hip_graph_exec_bytes_low) - static_cast<int64_t>(r.total_vram_bytes);
    r.net_vram_saved_bytes_high =
        static_cast<int64_t>(in.est_hip_graph_exec_bytes_high) - static_cast<int64_t>(r.total_vram_bytes);
    r.ok = true;
    r.reason = r.within_15mib_budget ? "ok" : "vram_exceeds_15mib_budget";
    return r;
}

// Convenience helper mirroring audit #10 / INV-24B exact ring footprint estimate
// (16..64 static rings @ 237 KiB/ring = 3.70..14.80 MiB).
constexpr uint64_t plan_vram_bytes(uint32_t n_kernels,
                                   uint32_t kernarg_bytes_per_kernel,
                                   uint32_t n_rings,
                                   uint32_t ring_size = kDefaultB4RingSize) noexcept {
    VramLedgerInput in{};
    in.n_kernels = n_kernels;
    in.avg_kernarg_bytes = kernarg_bytes_per_kernel;
    in.n_rings = n_rings;
    in.ring_size = ring_size;
    in.kernargs_in_vram = true;
    in.host_ring_only = true;
    in.shared_queue_pool = true;
    in.pooled_queues = 4u;
    const VramLedgerReport rep = compute_b4_vram_ledger(in);
    return rep.ok ? rep.total_vram_bytes : 0u;
}

// ============================================================================
// 6. Wave-145-A live-wiring helpers (pure C++20; no graph_any_order/HIP include)
// ============================================================================

// Facts an ExportedGraphPlan contributes to the zero-exec admission decision. The engine maps its
// plan into this POD; the header stays dependency-free so the gate is unit-testable on the CPU.
struct PlanFacts {
    bool valid = false;
    size_t kernel_nodes = 0u;
    size_t non_kernel_nodes = 0u;   // Memcpy + Memset nodes
    bool has_unknown_kernels = false;
    bool all_kernargs_packed = false;
};

enum class PlanReject : uint8_t {
    None = 0,            // admitted
    NotValid = 1,        // export never reached a usable plan
    NoNodes = 2,         // nodes == 0: nothing to replay, nothing to instantiate
    NonKernelNodes = 3,  // Memset/Memcpy nodes are NOT representable as kernel AQL packets
    UnknownKernels = 4,  // a kernel without COV5 metadata cannot become an AQL packet
    KernargsNotPacked = 5, // at least one kernel has no packed kernarg slab entry
};

struct PlanVerdict {
    bool ok = false;
    PlanReject reject = PlanReject::NotValid;
};

// Strict fail-closed admission: EVERY node must be a known kernel with packed kernargs. Any deviation
// rejects (the engine then takes the legacy cudaGraphInstantiate path, preserving 100 % safety).
constexpr PlanVerdict validate_plan_for_zero_exec(const PlanFacts& f) noexcept {
    if (!f.valid) return {false, PlanReject::NotValid};
    if (f.kernel_nodes == 0u) return {false, PlanReject::NoNodes};
    if (f.non_kernel_nodes != 0u) return {false, PlanReject::NonKernelNodes};
    if (f.has_unknown_kernels) return {false, PlanReject::UnknownKernels};
    if (!f.all_kernargs_packed) return {false, PlanReject::KernargsNotPacked};
    return {true, PlanReject::None};
}

constexpr const char* plan_reject_name(PlanReject r) noexcept {
    switch (r) {
        case PlanReject::None: return "ok";
        case PlanReject::NotValid: return "plan_not_valid";
        case PlanReject::NoNodes: return "zero_nodes";
        case PlanReject::NonKernelNodes: return "memset_or_memcpy_nodes";
        case PlanReject::UnknownKernels: return "unknown_kernel_nodes";
        case PlanReject::KernargsNotPacked: return "kernargs_not_packed";
    }
    return "?";
}

constexpr uint8_t plan_reject_index(PlanReject r) noexcept {
    return static_cast<uint8_t>(r);
}

constexpr const char* dispatch_action_name(B4SlotDispatchAction a) noexcept {
    switch (a) {
        case B4SlotDispatchAction::MissRecapture: return "miss_recapture";
        case B4SlotDispatchAction::LaunchAql2: return "launch_aql2";
        case B4SlotDispatchAction::FallbackHipGraphExec: return "fallback_hip_graph_exec";
        case B4SlotDispatchAction::FallbackEager: return "fallback_eager";
        case B4SlotDispatchAction::QuarantineAbort: return "quarantine_abort";
    }
    return "?";
}

// Outcome of one launch_graph_aql() call. `HipGraphLaunched` is the legacy fall-through; `ReplayCompleted`
// means AQL ran and nothing else was launched; `EagerFallbackNeeded` means the slot had NO hipGraphExec
// and the AQL pre-submit failed with 0 packets rung, so the caller must re-run the body uncaptured.
enum class LaunchOutcome : uint8_t { ReplayCompleted = 0, HipGraphLaunched = 1, EagerFallbackNeeded = 2 };

// The one decision the capture site makes: with a validated plan and a successfully built session,
// zero-exec skips cudaGraphInstantiate; everything else instantiates the legacy hipGraphExec_t.
constexpr bool should_skip_instantiate(const B4Aql2ReplayPolicy& policy, const PlanVerdict& plan,
                                       bool aql_built_ok) noexcept {
    if (!policy.zero_exec_enabled || !plan.ok || !aql_built_ok) return false;
    const B4BuildDecision dec = evaluate_b4_build_decision(policy, /*aql_build_ok=*/true);
    return dec.allow_aql_build && !dec.instantiate_hip_graph && dec.destroy_captured_graph_immediately;
}

} // namespace w143e
} // namespace nemochonk
} // namespace hf
