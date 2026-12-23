#pragma once

// Session-Slots Stufe 1: Pure C++20 State Machine Core (Zero External Dependencies)
//
// Components:
//   1. HotSlotPool          - 4-8 (configurable 1..16) DDR5 hot-resident session slots
//                             (30.19 MiB GDP-H3 state + indirect K4V2/indexer table IDs).
//                             Designed for ROCm/hip#3887 (no baked device pointers in graphs)
//                             and Strata-rdna3#14 (explicit hipEvent sync / 1.2 ms fallback flag).
//   2. ToolWaitArbitrator   - RUNNING -> TOOL_WAIT_HOT(ttl_ms=30000) preemption machine.
//                             Protects primary 4M KV + VRAM index (0 B eviction) while admitting
//                             waiting secondary/background requests as non-evicting guests inside
//                             the 16-32 MiB guest budget. TTL expiry demotes to PARKED_DDR5.
//   3. QuantumYieldController - Token-quantum time-slicing (default 64 tok ~ 400 ms, 0 = off)
//                             with round-robin anti-starvation fairness across interactive streams.
//   4. WarmChunkPreemptGuard - Chunk-granular /api/warm cancel guard (512-token boundary).
//                             Never aborts mid-chunk; preserves valid GDP-H3 state with <= 511 tok waste.
//   5. HybridCowPrefixTree  - Content-addressed refcounted CoW block tree (256/512 tok pages)
//                             separating shared K4V2/indexer pages from fixed 30.19 MiB GDP-H3 checkpoints.

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

// Exact GDP-H3 FP32 state dimensions from MegaSlot engine:
//   SSM  = 32 layers * 24 heads * 64 * 128 * 4 B = 25,165,824 B (24.0000 MiB)
//   Conv = 32 layers * 16896    * 3        * 4 B =  6,488,064 B ( 6.1875 MiB)
//   Sum  =                                         31,653,888 B (30.1875 MiB ~ 30.19 MiB)
inline constexpr uint64_t kGdpSsmBytes = 32ULL * 24ULL * 64ULL * 128ULL * sizeof(float);
inline constexpr uint64_t kGdpConvBytes = 32ULL * 16896ULL * 3ULL * sizeof(float);
inline constexpr uint64_t kGdpH3StateBytes = kGdpSsmBytes + kGdpConvBytes;

inline constexpr size_t kMinHotSlots = 1;
inline constexpr size_t kDefaultHotSlots = 8;
inline constexpr size_t kMaxHotSlots = 16;

inline constexpr uint64_t kDefaultGuestBudgetBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB (16-32 MiB range)
inline constexpr uint64_t kMinGuestBudgetBytes = 16ULL * 1024ULL * 1024ULL;     // 16 MiB
inline constexpr uint64_t kDefaultToolWaitTtlMs = 30000ULL;                     // 30 s
inline constexpr uint32_t kDefaultQuantumTokens = 64u;                          // ~400 ms @ 6.25 ms/tok
inline constexpr uint32_t kDefaultSyncFallbackUs = 1200u;                       // 1.2 ms GDP restore / sync fallback
inline constexpr uint64_t kDefaultTokenTimeUs = 6250ULL;                        // ~6.25 ms/tok
inline constexpr size_t kDefaultWarmChunkTokens = 512u;
inline constexpr uint32_t kDefaultCowPageTokens = 256u;

// Standalone 128-bit content hash compatible with hf::Hash128 (hi, lo) without header coupling.
struct SessionHash128 {
    uint64_t hi = 0;
    uint64_t lo = 0;

    constexpr bool operator==(const SessionHash128& o) const noexcept {
        return hi == o.hi && lo == o.lo;
    }
    constexpr bool operator!=(const SessionHash128& o) const noexcept {
        return !(*this == o);
    }
    constexpr bool is_zero() const noexcept {
        return hi == 0 && lo == 0;
    }

    template <typename H>
    requires requires(const H& x) { x.hi; x.lo; }
    static constexpr SessionHash128 from_hash(const H& h) noexcept {
        return SessionHash128{static_cast<uint64_t>(h.hi), static_cast<uint64_t>(h.lo)};
    }
};

struct SessionHash128Hasher {
    size_t operator()(const SessionHash128& h) const noexcept {
        return static_cast<size_t>(h.hi ^ (h.lo * 0x9E3779B97F4A7C15ULL));
    }
};

enum class HotSlotState : uint8_t {
    Idle = 0,
    Running = 1,
    ToolWaitHot = 2,
    ParkedDdr5 = 3,
    GuestActive = 4,
};

inline const char* hot_slot_state_name(HotSlotState s) noexcept {
    switch (s) {
        case HotSlotState::Idle:        return "IDLE";
        case HotSlotState::Running:     return "RUNNING";
        case HotSlotState::ToolWaitHot: return "TOOL_WAIT_HOT";
        case HotSlotState::ParkedDdr5:  return "PARKED_DDR5";
        case HotSlotState::GuestActive: return "GUEST_ACTIVE";
    }
    return "UNKNOWN";
}

enum class SessionPriorityClass : uint8_t {
    Interactive = 0,
    Background = 1,
};

// Indirect device-resident table slot descriptor (ROCm/hip#3887 safe):
// graphs capture `slot_id` and index into a device-resident table; raw session
// pointers are NEVER baked into captured HIP/CUDA graphs.
struct DeviceSlotTableEntry {
    uint32_t slot_id = 0;
    uint32_t kv_table_index = 0;      // indirection index into device K4V2 pointer table
    uint32_t idx_table_index = 0;     // indirection index into device VRAM indexer table
    uint32_t page_count = 0;
    uint64_t generation = 0;          // bumped on every rebind/release to catch stale handles
    bool graph_pointer_baked = false; // invariant: always false (ROCm/hip#3887)
};

// ============================================================================
// 1. HotSlotPool (DDR5 Hot-Slot Registry, default 8 slots, configurable 1..16)
// ============================================================================
class HotSlotPool {
public:
    struct Slot {
        uint32_t slot_id = 0;
        std::string session_id;
        HotSlotState state = HotSlotState::Idle;
        SessionPriorityClass priority = SessionPriorityClass::Interactive;
        bool is_pinned_4m_primary = false;
        uint64_t gdp_state_bytes = kGdpH3StateBytes;
        uint64_t kv_bytes = 0;
        uint64_t idx_bytes = 0;
        DeviceSlotTableEntry table_entry{};
        uint64_t tool_wait_entered_ms = 0;
        uint64_t tool_wait_deadline_ms = 0;
        uint64_t last_active_ms = 0;
        uint64_t last_use_seq = 0;
        // Strata-rdna3#14 explicit hipEvent sync / 1.2 ms fallback flag.
        bool needs_event_sync = true;
        bool sync_fallback_active = false;
        uint32_t sync_fallback_us = kDefaultSyncFallbackUs;
        uint64_t sync_event_epoch = 0;
        SessionHash128 last_prefix_hash{};

        bool is_eviction_protected() const noexcept {
            return is_pinned_4m_primary ||
                   state == HotSlotState::Running ||
                   state == HotSlotState::ToolWaitHot ||
                   state == HotSlotState::GuestActive;
        }
    };

    struct Summary {
        size_t total_slots = 0;
        size_t idle_slots = 0;
        size_t running_slots = 0;
        size_t tool_wait_slots = 0;
        size_t parked_slots = 0;
        size_t guest_slots = 0;
        size_t pinned_4m_slots = 0;
        uint64_t total_ddr5_state_bytes = 0;
        uint64_t protected_kv_bytes = 0;
        bool all_graph_ptrs_indirect = true;
    };

    explicit HotSlotPool(size_t num_slots = kDefaultHotSlots,
                         uint64_t gdp_state_bytes = kGdpH3StateBytes) noexcept
        : gdp_state_bytes_(gdp_state_bytes > 0 ? gdp_state_bytes : kGdpH3StateBytes) {
        const size_t cap = std::clamp(num_slots, kMinHotSlots, kMaxHotSlots);
        slots_.resize(cap);
        for (size_t i = 0; i < cap; ++i) {
            slots_[i].slot_id = static_cast<uint32_t>(i);
            slots_[i].gdp_state_bytes = gdp_state_bytes_;
            slots_[i].table_entry.slot_id = static_cast<uint32_t>(i);
            slots_[i].table_entry.kv_table_index = static_cast<uint32_t>(i);
            slots_[i].table_entry.idx_table_index = static_cast<uint32_t>(i);
            slots_[i].table_entry.graph_pointer_baked = false;
        }
    }

    size_t capacity() const noexcept { return slots_.size(); }
    uint64_t gdp_state_bytes_per_slot() const noexcept { return gdp_state_bytes_; }
    uint64_t total_ddr5_state_bytes() const noexcept {
        return static_cast<uint64_t>(slots_.size()) * gdp_state_bytes_;
    }

    int find_by_session(std::string_view session_id) const noexcept {
        if (session_id.empty()) return -1;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].state != HotSlotState::Idle && slots_[i].session_id == session_id) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    // Allocates an idle slot or reuses an existing slot for `session_id`.
    // When full, evicts ONLY the LRU unpinned PARKED_DDR5 slot.
    // NEVER evicts RUNNING, GUEST_ACTIVE, TOOL_WAIT_HOT, or is_pinned_4m_primary slots.
    int allocate_or_get(std::string_view session_id,
                        uint64_t now_ms,
                        SessionPriorityClass prio,
                        bool pin_4m_primary,
                        uint64_t kv_bytes,
                        uint64_t idx_bytes,
                        uint64_t* out_evicted_kv_bytes = nullptr,
                        bool* out_evicted_protected = nullptr) noexcept {
        if (out_evicted_kv_bytes) *out_evicted_kv_bytes = 0;
        if (out_evicted_protected) *out_evicted_protected = false;
        if (session_id.empty()) return -1;

        const int existing = find_by_session(session_id);
        if (existing >= 0) {
            Slot& s = slots_[static_cast<size_t>(existing)];
            s.priority = prio;
            s.is_pinned_4m_primary = s.is_pinned_4m_primary || pin_4m_primary;
            if (kv_bytes > 0) s.kv_bytes = kv_bytes;
            if (idx_bytes > 0) s.idx_bytes = idx_bytes;
            s.last_active_ms = now_ms;
            s.last_use_seq = ++use_seq_;
            return existing;
        }

        // Prefer IDLE slots first.
        int victim = -1;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].state == HotSlotState::Idle) {
                victim = static_cast<int>(i);
                break;
            }
        }

        // Otherwise evict strictly LRU unpinned PARKED_DDR5 slot.
        if (victim < 0) {
            uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < slots_.size(); ++i) {
                const Slot& s = slots_[i];
                if (s.state == HotSlotState::ParkedDdr5 && !s.is_eviction_protected()) {
                    if (s.last_use_seq < oldest_seq) {
                        oldest_seq = s.last_use_seq;
                        victim = static_cast<int>(i);
                    }
                }
            }
        }

        if (victim < 0) {
            // Every slot is active or protected: refuse eviction rather than corrupt primary!
            return -1;
        }

        Slot& s = slots_[static_cast<size_t>(victim)];
        if (s.state == HotSlotState::ParkedDdr5) {
            if (out_evicted_kv_bytes) *out_evicted_kv_bytes = s.kv_bytes;
        }
        const uint64_t next_gen = s.table_entry.generation + 1;
        const uint32_t sid = s.slot_id;
        s = Slot{};
        s.slot_id = sid;
        s.gdp_state_bytes = gdp_state_bytes_;
        s.session_id.assign(session_id);
        s.state = HotSlotState::ParkedDdr5;
        s.priority = prio;
        s.is_pinned_4m_primary = pin_4m_primary;
        s.kv_bytes = kv_bytes;
        s.idx_bytes = idx_bytes;
        s.table_entry.slot_id = sid;
        s.table_entry.kv_table_index = sid;
        s.table_entry.idx_table_index = sid;
        s.table_entry.generation = next_gen;
        s.table_entry.graph_pointer_baked = false;
        s.last_active_ms = now_ms;
        s.last_use_seq = ++use_seq_;
        s.needs_event_sync = true;
        s.sync_fallback_active = false;
        s.sync_fallback_us = kDefaultSyncFallbackUs;
        s.sync_event_epoch = next_gen;
        return victim;
    }

    bool mark_running(int slot_id, uint64_t now_ms, bool sync_fallback_used = false) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s || s->session_id.empty()) return false;
        s->state = HotSlotState::Running;
        s->tool_wait_entered_ms = 0;
        s->tool_wait_deadline_ms = 0;
        s->last_active_ms = now_ms;
        s->last_use_seq = ++use_seq_;
        s->needs_event_sync = true;
        s->sync_fallback_active = sync_fallback_used;
        ++s->sync_event_epoch;
        return true;
    }

    bool enter_tool_wait(int slot_id, uint64_t now_ms, uint64_t ttl_ms) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s || s->session_id.empty()) return false;
        if (s->state != HotSlotState::Running && s->state != HotSlotState::ToolWaitHot) return false;
        s->state = HotSlotState::ToolWaitHot;
        s->tool_wait_entered_ms = now_ms;
        s->tool_wait_deadline_ms = saturating_add(now_ms, ttl_ms);
        s->last_active_ms = now_ms;
        s->last_use_seq = ++use_seq_;
        s->needs_event_sync = true;
        ++s->sync_event_epoch;
        return true;
    }

    bool enter_guest(int slot_id, uint64_t now_ms) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s || s->session_id.empty()) return false;
        s->state = HotSlotState::GuestActive;
        s->tool_wait_entered_ms = 0;
        s->tool_wait_deadline_ms = 0;
        s->last_active_ms = now_ms;
        s->last_use_seq = ++use_seq_;
        s->needs_event_sync = true;
        ++s->sync_event_epoch;
        return true;
    }

    bool park_slot(int slot_id, uint64_t now_ms) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s || s->session_id.empty()) return false;
        s->state = HotSlotState::ParkedDdr5;
        s->tool_wait_entered_ms = 0;
        s->tool_wait_deadline_ms = 0;
        s->last_active_ms = now_ms;
        s->last_use_seq = ++use_seq_;
        s->needs_event_sync = true;
        ++s->sync_event_epoch;
        return true;
    }

    bool set_pinned_4m_primary(int slot_id, bool pinned) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s || s->session_id.empty()) return false;
        s->is_pinned_4m_primary = pinned;
        return true;
    }

    bool release_slot(int slot_id) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s) return false;
        const uint64_t next_gen = s->table_entry.generation + 1;
        const uint32_t sid = s->slot_id;
        *s = Slot{};
        s->slot_id = sid;
        s->gdp_state_bytes = gdp_state_bytes_;
        s->table_entry.slot_id = sid;
        s->table_entry.kv_table_index = sid;
        s->table_entry.idx_table_index = sid;
        s->table_entry.generation = next_gen;
        s->table_entry.graph_pointer_baked = false;
        return true;
    }

    // TTL liveness: cleanly demotes expired TOOL_WAIT_HOT slots to PARKED_DDR5.
    // Returns slot IDs that expired so higher layers can clear active tool-wait flags.
    std::vector<int> expire_tool_waits(uint64_t now_ms) {
        std::vector<int> expired;
        for (size_t i = 0; i < slots_.size(); ++i) {
            Slot& s = slots_[i];
            if (s.state == HotSlotState::ToolWaitHot && now_ms >= s.tool_wait_deadline_ms) {
                s.state = HotSlotState::ParkedDdr5;
                s.tool_wait_entered_ms = 0;
                s.tool_wait_deadline_ms = 0;
                s.last_active_ms = now_ms;
                s.needs_event_sync = true;
                ++s.sync_event_epoch;
                expired.push_back(static_cast<int>(i));
            }
        }
        return expired;
    }

    // Binds indirect device-resident table indices for graph capture (ROCm/hip#3887).
    DeviceSlotTableEntry bind_graph_slot(int slot_id,
                                         uint32_t kv_table_index,
                                         uint32_t idx_table_index,
                                         uint32_t page_count) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s) return DeviceSlotTableEntry{};
        s->table_entry.slot_id = s->slot_id;
        s->table_entry.kv_table_index = kv_table_index;
        s->table_entry.idx_table_index = idx_table_index;
        s->table_entry.page_count = page_count;
        ++s->table_entry.generation;
        s->table_entry.graph_pointer_baked = false; // strictly enforced
        s->needs_event_sync = true;
        ++s->sync_event_epoch;
        return s->table_entry;
    }

    // Records completion of Strata-rdna3#14 explicit hipEvent sync (or 1.2 ms fallback).
    bool complete_event_sync(int slot_id, bool used_fallback) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s) return false;
        s->needs_event_sync = false;
        s->sync_fallback_active = used_fallback;
        return true;
    }

    bool set_prefix_hash(int slot_id, SessionHash128 h) noexcept {
        Slot* s = slot_ptr(slot_id);
        if (!s) return false;
        s->last_prefix_hash = h;
        return true;
    }

    std::optional<Slot> get_slot(int slot_id) const {
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return std::nullopt;
        return slots_[static_cast<size_t>(slot_id)];
    }

    std::vector<Slot> all_slots() const { return slots_; }

    Summary summary() const noexcept {
        Summary sum;
        sum.total_slots = slots_.size();
        sum.total_ddr5_state_bytes = total_ddr5_state_bytes();
        for (const Slot& s : slots_) {
            switch (s.state) {
                case HotSlotState::Idle:        ++sum.idle_slots; break;
                case HotSlotState::Running:     ++sum.running_slots; break;
                case HotSlotState::ToolWaitHot: ++sum.tool_wait_slots; break;
                case HotSlotState::ParkedDdr5:  ++sum.parked_slots; break;
                case HotSlotState::GuestActive: ++sum.guest_slots; break;
            }
            if (s.is_pinned_4m_primary) ++sum.pinned_4m_slots;
            if (s.is_eviction_protected()) sum.protected_kv_bytes += s.kv_bytes;
            if (s.table_entry.graph_pointer_baked) sum.all_graph_ptrs_indirect = false;
        }
        return sum;
    }

    static constexpr uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
        return (std::numeric_limits<uint64_t>::max() - a < b)
            ? std::numeric_limits<uint64_t>::max()
            : (a + b);
    }

private:
    Slot* slot_ptr(int slot_id) noexcept {
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return nullptr;
        return &slots_[static_cast<size_t>(slot_id)];
    }

    uint64_t gdp_state_bytes_ = kGdpH3StateBytes;
    uint64_t use_seq_ = 0;
    std::vector<Slot> slots_;
};

// ============================================================================
// 2. ToolWaitArbitrator (Thread-Safe Tool-Wait Preemption & Guest Protection)
// ============================================================================
struct ToolWaitConfig {
    size_t hot_slots = kDefaultHotSlots;
    uint64_t gdp_state_bytes = kGdpH3StateBytes;
    uint64_t tool_wait_ttl_ms = kDefaultToolWaitTtlMs;
    uint64_t guest_budget_bytes = kDefaultGuestBudgetBytes;
    uint64_t restore_cost_us = kDefaultSyncFallbackUs; // ~1.2 ms GDP restore
    bool enabled = true;
};

enum class ArbitrateDecision : uint8_t {
    RunPrimary = 0,
    ResumePrimary = 1,
    RunNonEvictingGuest = 2,
    ProtectPrimaryConstrained = 3,
    WaitForGuestYield = 4,
    QueueWait = 5,
    RejectedNoSlot = 6,
};

inline const char* arbitrate_decision_name(ArbitrateDecision d) noexcept {
    switch (d) {
        case ArbitrateDecision::RunPrimary:                return "RUN_PRIMARY";
        case ArbitrateDecision::ResumePrimary:             return "RESUME_PRIMARY";
        case ArbitrateDecision::RunNonEvictingGuest:       return "RUN_NON_EVICTING_GUEST";
        case ArbitrateDecision::ProtectPrimaryConstrained: return "PROTECT_PRIMARY_CONSTRAINED";
        case ArbitrateDecision::WaitForGuestYield:         return "WAIT_FOR_GUEST_YIELD";
        case ArbitrateDecision::QueueWait:                 return "QUEUE_WAIT";
        case ArbitrateDecision::RejectedNoSlot:            return "REJECTED_NO_SLOT";
    }
    return "UNKNOWN";
}

inline bool is_tool_call_finish_reason(std::string_view finish_reason) noexcept {
    return finish_reason == "tool_calls" || finish_reason == "tool_use";
}

class ToolWaitArbitrator {
public:
    struct IncomingRequest {
        std::string session_id;
        std::string label;
        SessionPriorityClass priority = SessionPriorityClass::Interactive;
        bool is_tool_continuation = false;
        bool is_guest_eligible = true;
        bool request_4m_pin = false;
        uint64_t estimated_budget_bytes = 0;
        uint64_t kv_bytes = 0;
        uint64_t idx_bytes = 0;
        bool force_sync_fallback = false;
    };

    struct ArbitrateResult {
        ArbitrateDecision decision = ArbitrateDecision::QueueWait;
        int slot_id = -1;
        uint64_t evicted_primary_bytes = 0;
        uint64_t restore_cost_us = 0;
        bool primary_protected = false;
        bool preempt_guest_requested = false;
        bool used_sync_fallback = false;
        std::string reason;
    };

    struct Status {
        bool enabled = true;
        bool tool_wait_hot = false;
        int primary_slot_id = -1;
        std::string primary_session_id;
        uint64_t ttl_remaining_ms = 0;
        bool guest_active = false;
        int active_guest_slot_id = -1;
        std::string active_guest_label;
        bool primary_resume_pending = false;
        uint64_t guest_budget_bytes = kDefaultGuestBudgetBytes;
        uint64_t total_primary_evicted_bytes = 0;
        uint64_t total_tool_waits_entered = 0;
        uint64_t total_tool_resumes = 0;
        uint64_t total_ttl_expiries = 0;
        uint64_t total_guests_admitted = 0;
        uint64_t total_protected_blocks = 0;
        size_t hot_slots_used = 0;
        size_t hot_slots_total = 0;
        uint64_t total_ddr5_state_bytes = 0;
    };

    explicit ToolWaitArbitrator(ToolWaitConfig cfg = {})
        : cfg_(cfg), pool_(cfg.hot_slots, cfg.gdp_state_bytes) {}

    void configure(bool enabled, uint64_t ttl_ms, uint64_t guest_budget_bytes = kDefaultGuestBudgetBytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_.enabled = enabled;
        cfg_.tool_wait_ttl_ms = ttl_ms;
        if (guest_budget_bytes > 0) cfg_.guest_budget_bytes = guest_budget_bytes;
    }

    size_t tick_ttl(uint64_t now_ms) {
        std::lock_guard<std::mutex> lk(mtx_);
        return tick_ttl_locked(now_ms);
    }

    ArbitrateResult admit_request(const IncomingRequest& req, uint64_t now_ms) {
        std::lock_guard<std::mutex> lk(mtx_);
        (void)tick_ttl_locked(now_ms);

        ArbitrateResult out;
        if (req.session_id.empty()) {
            out.decision = ArbitrateDecision::RejectedNoSlot;
            out.reason = "empty_session_id";
            return out;
        }

        // Case 1: Primary session is currently in TOOL_WAIT_HOT.
        if (tool_wait_hot_ && primary_slot_id_ >= 0) {
            out.primary_protected = true;
            out.evicted_primary_bytes = 0; // mathematically guaranteed 0 B!

            // Case 1a: Primary sends its tool-result continuation.
            if (req.session_id == primary_session_id_ || req.is_tool_continuation) {
                if (active_guest_slot_id_ >= 0) {
                    primary_resume_pending_ = true;
                    out.decision = ArbitrateDecision::WaitForGuestYield;
                    out.slot_id = primary_slot_id_;
                    out.preempt_guest_requested = true;
                    out.restore_cost_us = cfg_.restore_cost_us;
                    out.reason = "primary_waiting_for_guest_yield";
                    return out;
                }
                primary_resume_pending_ = false;
                tool_wait_hot_ = false;
                pool_.mark_running(primary_slot_id_, now_ms, req.force_sync_fallback);
                active_running_slot_id_ = primary_slot_id_;
                ++total_tool_resumes_;
                out.decision = ArbitrateDecision::ResumePrimary;
                out.slot_id = primary_slot_id_;
                out.restore_cost_us = cfg_.restore_cost_us;
                out.used_sync_fallback = req.force_sync_fallback;
                out.reason = "resume_primary_from_tool_wait";
                return out;
            }

            // Case 1b: Secondary / background request while primary is TOOL_WAIT_HOT.
            if (active_guest_slot_id_ >= 0) {
                // Only one active guest executes at a time; never evict primary!
                out.decision = ArbitrateDecision::QueueWait;
                out.reason = "guest_lane_busy_primary_protected";
                ++total_protected_blocks_;
                return out;
            }

            const bool fits_guest_budget =
                (req.estimated_budget_bytes <= cfg_.guest_budget_bytes);
            if (!req.is_guest_eligible || !fits_guest_budget) {
                // Even for larger side/background requests, primary MUST NOT be evicted!
                out.decision = ArbitrateDecision::ProtectPrimaryConstrained;
                out.slot_id = -1;
                out.evicted_primary_bytes = 0;
                out.reason = fits_guest_budget
                    ? "not_guest_eligible_primary_protected"
                    : "exceeds_guest_budget_primary_protected";
                ++total_protected_blocks_;
                return out;
            }

            // Admit non-evicting guest inside the 16-32 MiB guest budget.
            uint64_t ev_bytes = 0;
            const int gslot = pool_.allocate_or_get(
                req.session_id, now_ms, req.priority, /*pin_4m_primary=*/false,
                req.kv_bytes, req.idx_bytes, &ev_bytes, nullptr);
            if (gslot < 0) {
                out.decision = ArbitrateDecision::QueueWait;
                out.evicted_primary_bytes = 0;
                out.reason = "no_free_guest_slot_primary_protected";
                ++total_protected_blocks_;
                return out;
            }
            pool_.enter_guest(gslot, now_ms);
            active_guest_slot_id_ = gslot;
            active_guest_session_id_ = req.session_id;
            active_guest_label_ = req.label.empty() ? req.session_id : req.label;
            ++total_guests_admitted_;
            out.decision = ArbitrateDecision::RunNonEvictingGuest;
            out.slot_id = gslot;
            out.evicted_primary_bytes = 0; // primary was TOOL_WAIT_HOT and untouched!
            out.reason = "guest_admitted_while_primary_tool_wait";
            return out;
        }

        // Case 2: Another session is actively running (not TOOL_WAIT_HOT).
        if (active_running_slot_id_ >= 0) {
            const auto run_slot = pool_.get_slot(active_running_slot_id_);
            if (run_slot && run_slot->session_id != req.session_id) {
                out.primary_protected = run_slot->is_eviction_protected();
                out.evicted_primary_bytes = 0;
                out.decision = ArbitrateDecision::QueueWait;
                out.reason = (req.priority == SessionPriorityClass::Background)
                    ? "background_cannot_preempt_running_interactive"
                    : "wait_for_quantum_yield";
                return out;
            }
        }

        // Case 3: Slot idle or parked — admit or resume directly.
        uint64_t ev_bytes = 0;
        const bool was_parked = (pool_.find_by_session(req.session_id) >= 0);
        const int sid = pool_.allocate_or_get(
            req.session_id, now_ms, req.priority, /*pin_4m_primary=*/false,
            req.kv_bytes, req.idx_bytes, &ev_bytes, nullptr);
        if (sid < 0) {
            out.decision = ArbitrateDecision::RejectedNoSlot;
            out.reason = "all_hot_slots_protected";
            return out;
        }

        pool_.mark_running(sid, now_ms, req.force_sync_fallback);
        active_running_slot_id_ = sid;
        if (req.request_4m_pin || primary_slot_id_ < 0 || req.priority == SessionPriorityClass::Interactive) {
            if (primary_slot_id_ < 0 || req.request_4m_pin || primary_session_id_ == req.session_id) {
                if (primary_slot_id_ >= 0 && primary_slot_id_ != sid) {
                    (void)pool_.set_pinned_4m_primary(primary_slot_id_, false);
                }
                primary_slot_id_ = sid;
                primary_session_id_ = req.session_id;
                (void)pool_.set_pinned_4m_primary(sid, req.request_4m_pin);
            }
        }
        out.slot_id = sid;
        out.decision = was_parked ? ArbitrateDecision::ResumePrimary : ArbitrateDecision::RunPrimary;
        out.restore_cost_us = was_parked ? cfg_.restore_cost_us : 0;
        out.used_sync_fallback = req.force_sync_fallback;
        out.evicted_primary_bytes = 0;
        out.reason = was_parked ? "resume_parked_ddr5" : "run_primary";
        return out;
    }

    // Completes a turn for `session_id`:
    //   - If finish_reason is "tool_calls" or "tool_use" (and enabled), enters TOOL_WAIT_HOT(ttl_ms).
    //   - If the session was GUEST_ACTIVE, frees/parks the guest slot cleanly.
    //   - Otherwise parks (if pinned 4M primary) or releases the slot.
    bool finish_turn(const std::string& session_id,
                     std::string_view finish_reason,
                     uint64_t now_ms,
                     uint64_t ttl_ms_override = 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        (void)tick_ttl_locked(now_ms);
        const int sid = pool_.find_by_session(session_id);
        return finish_turn_by_slot_locked(sid, finish_reason, now_ms, ttl_ms_override);
    }

    bool finish_turn_by_slot(int slot_id,
                             std::string_view finish_reason,
                             uint64_t now_ms,
                             uint64_t ttl_ms_override = 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        (void)tick_ttl_locked(now_ms);
        return finish_turn_by_slot_locked(slot_id, finish_reason, now_ms, ttl_ms_override);
    }

    // Promotes an already-completed non-guest turn (which parked on RAII exit) into TOOL_WAIT_HOT.
    bool promote_to_tool_wait(const std::string& session_id,
                              uint64_t now_ms,
                              uint64_t ttl_ms_override = 0,
                              bool pin_4m_primary = false,
                              uint64_t kv_bytes = 0,
                              uint64_t idx_bytes = 0) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!cfg_.enabled || session_id.empty()) return false;
        (void)tick_ttl_locked(now_ms);
        int sid = pool_.find_by_session(session_id);
        if (sid < 0) {
            sid = pool_.allocate_or_get(
                session_id, now_ms, SessionPriorityClass::Interactive, /*pin_4m_primary=*/false,
                kv_bytes, idx_bytes, nullptr, nullptr);
            if (sid < 0) return false;
        }
        pool_.mark_running(sid, now_ms, false);
        const uint64_t ttl = (ttl_ms_override > 0) ? ttl_ms_override : cfg_.tool_wait_ttl_ms;
        if (!pool_.enter_tool_wait(sid, now_ms, ttl)) return false;
        if (primary_slot_id_ >= 0 && primary_slot_id_ != sid) {
            (void)pool_.set_pinned_4m_primary(primary_slot_id_, false);
        }
        if (pin_4m_primary) {
            (void)pool_.set_pinned_4m_primary(sid, true);
        }
        active_running_slot_id_ = -1;
        primary_slot_id_ = sid;
        primary_session_id_ = session_id;
        tool_wait_hot_ = true;
        primary_resume_pending_ = false;
        ++total_tool_waits_entered_;
        return true;
    }

    // Resumes the pending primary immediately after the active guest finishes or hits a yield boundary.
    bool resume_pending_primary(uint64_t now_ms, ArbitrateResult& out) {
        std::lock_guard<std::mutex> lk(mtx_);
        (void)tick_ttl_locked(now_ms);
        out = ArbitrateResult{};
        if (!primary_resume_pending_ || !tool_wait_hot_ || primary_slot_id_ < 0) return false;
        if (active_guest_slot_id_ >= 0) return false;
        primary_resume_pending_ = false;
        tool_wait_hot_ = false;
        pool_.mark_running(primary_slot_id_, now_ms, false);
        active_running_slot_id_ = primary_slot_id_;
        ++total_tool_resumes_;
        out.decision = ArbitrateDecision::ResumePrimary;
        out.slot_id = primary_slot_id_;
        out.primary_protected = true;
        out.evicted_primary_bytes = 0;
        out.restore_cost_us = cfg_.restore_cost_us;
        out.reason = "resumed_pending_primary_after_guest_yield";
        return true;
    }

    // Yields an active guest cleanly (parking it) so waiting primary resumes immediately.
    bool yield_active_guest(uint64_t now_ms) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (active_guest_slot_id_ < 0) return false;
        pool_.park_slot(active_guest_slot_id_, now_ms);
        active_guest_slot_id_ = -1;
        active_guest_session_id_.clear();
        active_guest_label_.clear();
        return true;
    }

    Status status(uint64_t now_ms) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        Status st;
        st.enabled = cfg_.enabled;
        st.guest_budget_bytes = cfg_.guest_budget_bytes;
        st.total_primary_evicted_bytes = total_primary_evicted_bytes_;
        st.total_tool_waits_entered = total_tool_waits_entered_;
        st.total_tool_resumes = total_tool_resumes_;
        st.total_ttl_expiries = total_ttl_expiries_;
        st.total_guests_admitted = total_guests_admitted_;
        st.total_protected_blocks = total_protected_blocks_;
        const auto psum = pool_.summary();
        st.hot_slots_total = psum.total_slots;
        st.hot_slots_used = psum.total_slots - psum.idle_slots;
        st.total_ddr5_state_bytes = psum.total_ddr5_state_bytes;
        st.guest_active = (active_guest_slot_id_ >= 0);
        st.active_guest_slot_id = active_guest_slot_id_;
        st.active_guest_label = active_guest_label_;
        st.primary_resume_pending = primary_resume_pending_;
        st.primary_slot_id = primary_slot_id_;
        st.primary_session_id = primary_session_id_;
        if (tool_wait_hot_ && primary_slot_id_ >= 0) {
            const auto ps = pool_.get_slot(primary_slot_id_);
            if (ps && ps->state == HotSlotState::ToolWaitHot && now_ms < ps->tool_wait_deadline_ms) {
                st.tool_wait_hot = true;
                st.ttl_remaining_ms = ps->tool_wait_deadline_ms - now_ms;
            }
        }
        return st;
    }

    std::optional<HotSlotPool::Slot> get_slot_copy(int slot_id) const {
        std::lock_guard<std::mutex> lk(mtx_);
        return pool_.get_slot(slot_id);
    }

    HotSlotPool::Summary pool_summary() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return pool_.summary();
    }

    DeviceSlotTableEntry bind_graph_slot(int slot_id,
                                         uint32_t kv_table_index,
                                         uint32_t idx_table_index,
                                         uint32_t page_count) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return pool_.bind_graph_slot(slot_id, kv_table_index, idx_table_index, page_count);
    }

    bool complete_event_sync(int slot_id, bool used_fallback) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return pool_.complete_event_sync(slot_id, used_fallback);
    }

private:
    bool finish_turn_by_slot_locked(int sid,
                                    std::string_view finish_reason,
                                    uint64_t now_ms,
                                    uint64_t ttl_ms_override) {
        if (sid < 0) return false;
        const auto sopt = pool_.get_slot(sid);
        if (!sopt || sopt->state == HotSlotState::Idle) return false;

        // Guest turn completion.
        if (sid == active_guest_slot_id_ || sopt->state == HotSlotState::GuestActive) {
            pool_.release_slot(sid);
            if (sid == active_guest_slot_id_) {
                active_guest_slot_id_ = -1;
                active_guest_session_id_.clear();
                active_guest_label_.clear();
            }
            return true;
        }

        // Non-guest running turn completion.
        if (sid == active_running_slot_id_) {
            active_running_slot_id_ = -1;
        }

        if (cfg_.enabled && is_tool_call_finish_reason(finish_reason)) {
            const uint64_t ttl = (ttl_ms_override > 0) ? ttl_ms_override : cfg_.tool_wait_ttl_ms;
            if (pool_.enter_tool_wait(sid, now_ms, ttl)) {
                if (primary_slot_id_ >= 0 && primary_slot_id_ != sid) {
                    (void)pool_.set_pinned_4m_primary(primary_slot_id_, false);
                }
                primary_slot_id_ = sid;
                primary_session_id_ = sopt->session_id;
                tool_wait_hot_ = true;
                primary_resume_pending_ = false;
                ++total_tool_waits_entered_;
                return true;
            }
        }

        pool_.park_slot(sid, now_ms);
        if (sid == primary_slot_id_ && tool_wait_hot_) {
            tool_wait_hot_ = false;
            primary_resume_pending_ = false;
        }
        return true;
    }

    size_t tick_ttl_locked(uint64_t now_ms) {
        const std::vector<int> expired = pool_.expire_tool_waits(now_ms);
        for (int sid : expired) {
            ++total_ttl_expiries_;
            if (sid == primary_slot_id_) {
                tool_wait_hot_ = false;
                primary_resume_pending_ = false;
            }
        }
        return expired.size();
    }

    mutable std::mutex mtx_;
    ToolWaitConfig cfg_;
    HotSlotPool pool_;
    int primary_slot_id_ = -1;
    std::string primary_session_id_;
    int active_running_slot_id_ = -1;
    int active_guest_slot_id_ = -1;
    std::string active_guest_session_id_;
    std::string active_guest_label_;
    bool tool_wait_hot_ = false;
    bool primary_resume_pending_ = false;
    uint64_t total_primary_evicted_bytes_ = 0;
    uint64_t total_tool_waits_entered_ = 0;
    uint64_t total_tool_resumes_ = 0;
    uint64_t total_ttl_expiries_ = 0;
    uint64_t total_guests_admitted_ = 0;
    uint64_t total_protected_blocks_ = 0;
};

// ============================================================================
// 3. QuantumYieldController (Token-Quantum Round-Robin Fairness Controller)
// ============================================================================
struct QuantumConfig {
    uint32_t quantum_tokens = kDefaultQuantumTokens; // 64 tok (~400 ms), 0 = disabled
    size_t min_other_waiters = 1;
    uint64_t swap_cost_us = kDefaultSyncFallbackUs;  // 1.2 ms GDP restore
    uint64_t token_time_us = kDefaultTokenTimeUs;    // 6.25 ms/tok
};

class QuantumYieldController {
public:
    explicit QuantumYieldController(QuantumConfig cfg = {}) noexcept : cfg_(cfg) {}

    const QuantumConfig& config() const noexcept { return cfg_; }

    void enqueue(std::string_view session_id, SessionPriorityClass prio) {
        if (session_id.empty() || session_id == active_session_id_) return;
        if (contains(interactive_waiters_, session_id) || contains(background_waiters_, session_id)) {
            return;
        }
        if (prio == SessionPriorityClass::Interactive) {
            interactive_waiters_.emplace_back(session_id);
        } else {
            background_waiters_.emplace_back(session_id);
        }
    }

    void remove(std::string_view session_id) {
        erase_id(interactive_waiters_, session_id);
        erase_id(background_waiters_, session_id);
    }

    void start_active(std::string_view session_id, SessionPriorityClass prio) {
        remove(session_id);
        active_session_id_.assign(session_id);
        active_priority_ = prio;
        tokens_in_quantum_ = 0;
    }

    void on_decode_token(uint32_t n_tokens = 1) {
        if (active_session_id_.empty() || n_tokens == 0) return;
        tokens_in_quantum_ += n_tokens;
        tokens_served_[active_session_id_] += n_tokens;
        total_decode_tokens_ += n_tokens;
        total_decode_us_ += static_cast<uint64_t>(n_tokens) * cfg_.token_time_us;
    }

    bool should_yield(bool primary_tool_wait_or_idle,
                      bool primary_resume_pending = false) const noexcept {
        if (active_session_id_.empty()) return false;
        // Resuming primary from TOOL_WAIT_HOT always preempts active background guest immediately.
        if (active_priority_ == SessionPriorityClass::Background &&
            (primary_resume_pending || !interactive_waiters_.empty())) {
            return true;
        }
        if (cfg_.quantum_tokens == 0) return false;
        if (active_priority_ == SessionPriorityClass::Interactive) {
            if (interactive_waiters_.size() >= cfg_.min_other_waiters &&
                tokens_in_quantum_ >= cfg_.quantum_tokens) {
                return true;
            }
            // Background requests NEVER preempt interactive unless primary is TOOL_WAIT_HOT or IDLE.
            if (primary_tool_wait_or_idle &&
                background_waiters_.size() >= cfg_.min_other_waiters &&
                tokens_in_quantum_ >= cfg_.quantum_tokens) {
                return true;
            }
            return false;
        }
        // Active background guest with another background waiter honors quantum slicing.
        if (background_waiters_.size() >= cfg_.min_other_waiters &&
            tokens_in_quantum_ >= cfg_.quantum_tokens) {
            return true;
        }
        return false;
    }

    // Performs a round-robin yield at a decode-step boundary.
    // Returns the newly selected active session ID (or current active if no eligible switch).
    std::optional<std::string> yield_and_select_next(bool primary_tool_wait_or_idle,
                                                       bool primary_resume_pending = false,
                                                       std::string_view pending_primary_id = {}) {
        if (primary_resume_pending && !pending_primary_id.empty()) {
            if (active_session_id_ == pending_primary_id) {
                tokens_in_quantum_ = 0;
                return active_session_id_;
            }
            const std::string prev = active_session_id_;
            const SessionPriorityClass prev_prio = active_priority_;
            remove(pending_primary_id);
            if (!prev.empty()) {
                enqueue_back(prev, prev_prio);
                ++total_yields_;
                total_swap_us_ += cfg_.swap_cost_us;
            }
            active_session_id_.assign(pending_primary_id);
            active_priority_ = SessionPriorityClass::Interactive;
            tokens_in_quantum_ = 0;
            return active_session_id_;
        }

        if (!should_yield(primary_tool_wait_or_idle, primary_resume_pending)) {
            return active_session_id_.empty() ? std::nullopt : std::optional<std::string>(active_session_id_);
        }

        std::string next_id;
        SessionPriorityClass next_prio = SessionPriorityClass::Interactive;
        if (!interactive_waiters_.empty()) {
            next_id = std::move(interactive_waiters_.front());
            interactive_waiters_.pop_front();
            next_prio = SessionPriorityClass::Interactive;
        } else if (primary_tool_wait_or_idle && !background_waiters_.empty()) {
            next_id = std::move(background_waiters_.front());
            background_waiters_.pop_front();
            next_prio = SessionPriorityClass::Background;
        } else {
            return active_session_id_.empty() ? std::nullopt : std::optional<std::string>(active_session_id_);
        }

        if (!active_session_id_.empty()) {
            enqueue_back(active_session_id_, active_priority_);
            ++total_yields_;
            total_swap_us_ += cfg_.swap_cost_us;
        }
        active_session_id_ = std::move(next_id);
        active_priority_ = next_prio;
        tokens_in_quantum_ = 0;
        return active_session_id_;
    }

    std::optional<std::string> finish_active_and_select_next(
        bool primary_tool_wait_or_idle,
        bool primary_resume_pending = false,
        std::string_view pending_primary_id = {}) {
        active_session_id_.clear();
        tokens_in_quantum_ = 0;
        if (primary_resume_pending && !pending_primary_id.empty()) {
            remove(pending_primary_id);
            active_session_id_.assign(pending_primary_id);
            active_priority_ = SessionPriorityClass::Interactive;
            return active_session_id_;
        }
        if (!interactive_waiters_.empty()) {
            active_session_id_ = std::move(interactive_waiters_.front());
            interactive_waiters_.pop_front();
            active_priority_ = SessionPriorityClass::Interactive;
            return active_session_id_;
        }
        if (primary_tool_wait_or_idle && !background_waiters_.empty()) {
            active_session_id_ = std::move(background_waiters_.front());
            background_waiters_.pop_front();
            active_priority_ = SessionPriorityClass::Background;
            return active_session_id_;
        }
        return std::nullopt;
    }

    const std::string& active_session() const noexcept { return active_session_id_; }
    uint32_t tokens_in_quantum() const noexcept { return tokens_in_quantum_; }
    size_t interactive_waiter_count() const noexcept { return interactive_waiters_.size(); }
    size_t background_waiter_count() const noexcept { return background_waiters_.size(); }
    uint64_t total_yields() const noexcept { return total_yields_; }
    uint64_t total_swap_us() const noexcept { return total_swap_us_; }
    uint64_t total_decode_us() const noexcept { return total_decode_us_; }
    uint64_t total_decode_tokens() const noexcept { return total_decode_tokens_; }

    uint64_t tokens_served(const std::string& session_id) const {
        auto it = tokens_served_.find(session_id);
        return (it == tokens_served_.end()) ? 0ULL : it->second;
    }

    double swap_overhead_ratio() const noexcept {
        return (total_decode_us_ > 0)
            ? (static_cast<double>(total_swap_us_) / static_cast<double>(total_decode_us_))
            : 0.0;
    }

private:
    static bool contains(const std::deque<std::string>& q, std::string_view id) noexcept {
        for (const auto& s : q) {
            if (s == id) return true;
        }
        return false;
    }

    static void erase_id(std::deque<std::string>& q, std::string_view id) {
        auto it = std::find(q.begin(), q.end(), id);
        if (it != q.end()) q.erase(it);
    }

    void enqueue_back(const std::string& id, SessionPriorityClass prio) {
        if (prio == SessionPriorityClass::Interactive) {
            interactive_waiters_.push_back(id);
        } else {
            background_waiters_.push_back(id);
        }
    }

    QuantumConfig cfg_;
    std::string active_session_id_;
    SessionPriorityClass active_priority_ = SessionPriorityClass::Interactive;
    uint32_t tokens_in_quantum_ = 0;
    std::deque<std::string> interactive_waiters_;
    std::deque<std::string> background_waiters_;
    uint64_t total_yields_ = 0;
    uint64_t total_swap_us_ = 0;
    uint64_t total_decode_us_ = 0;
    uint64_t total_decode_tokens_ = 0;
    std::unordered_map<std::string, uint64_t> tokens_served_;
};

// ============================================================================
// 4. WarmChunkPreemptGuard (Chunk-Granular Preemptible Warmup, 512-tok boundary)
// ============================================================================
enum class WarmChunkAction : uint8_t {
    Continue = 0,
    CommitAndYield = 1,
    CommitAndFinish = 2,
};

class WarmChunkPreemptGuard {
public:
    explicit WarmChunkPreemptGuard(size_t chunk_size = kDefaultWarmChunkTokens) noexcept
        : chunk_size_(chunk_size > 0 ? chunk_size : kDefaultWarmChunkTokens) {}

    void begin(size_t start_pos, size_t target_end) noexcept {
        start_pos_ = start_pos;
        target_end_ = std::max(start_pos, target_end);
        current_pos_ = start_pos;
        committed_end_ = start_pos;
        in_chunk_tokens_ = 0;
        current_chunk_target_ = 0;
        chunk_active_ = false;
        cancel_requested_ = false;
        has_cancel_pos_ = false;
        cancel_at_pos_ = 0;
        gdp_valid_at_committed_ = true;
        yielded_ = false;
        finished_ = (start_pos_ == target_end_);
        chunks_completed_ = 0;
        wasted_tokens_ = 0;
        cold_restarts_ = 0;
    }

    // Returns the next chunk length (<= chunk_size_), or 0 if done or cancelled cleanly at a boundary.
    size_t begin_next_chunk() noexcept {
        if (finished_ || yielded_ || current_pos_ >= target_end_) return 0;
        if (cancel_requested_) {
            // Strictly between chunks: yield cleanly with 0 wasted tokens and valid GDP-H3 state!
            yielded_ = true;
            return 0;
        }
        const size_t rem = target_end_ - current_pos_;
        const size_t len = std::min(chunk_size_, rem);
        chunk_active_ = true;
        current_chunk_target_ = len;
        in_chunk_tokens_ = 0;
        return len;
    }

    // Records cancel intent. NEVER aborts mid-chunk; takes effect at the next completed boundary.
    void request_cancel() noexcept {
        if (!cancel_requested_) {
            cancel_requested_ = true;
            has_cancel_pos_ = true;
            cancel_at_pos_ = current_pos_ + in_chunk_tokens_;
        }
    }

    // Tracks in-chunk progress (e.g., per layer/micro-step). Never permits mid-chunk abort.
    void observe_in_chunk_progress(size_t tokens_done_in_chunk) noexcept {
        if (!chunk_active_) return;
        in_chunk_tokens_ = std::min(tokens_done_in_chunk, current_chunk_target_);
    }

    bool can_abort_now() const noexcept {
        return !chunk_active_ || in_chunk_tokens_ == 0 || in_chunk_tokens_ >= current_chunk_target_;
    }

    WarmChunkAction on_chunk_completed(size_t completed_tokens, bool gdp_state_valid) noexcept {
        if (chunk_active_) {
            const size_t step = std::min(completed_tokens, current_chunk_target_);
            current_pos_ += step;
            chunk_active_ = false;
            in_chunk_tokens_ = 0;
            current_chunk_target_ = 0;
        } else {
            const size_t rem = (target_end_ > current_pos_) ? (target_end_ - current_pos_) : 0;
            current_pos_ += std::min(completed_tokens, rem);
        }
        if (gdp_state_valid) {
            committed_end_ = current_pos_;
            gdp_valid_at_committed_ = true;
            ++chunks_completed_;
        } else {
            gdp_valid_at_committed_ = false;
        }

        if (cancel_requested_) {
            yielded_ = true;
            if (has_cancel_pos_ && committed_end_ > cancel_at_pos_) {
                wasted_tokens_ = committed_end_ - cancel_at_pos_;
            } else {
                wasted_tokens_ = 0;
            }
            return WarmChunkAction::CommitAndYield;
        }
        if (current_pos_ >= target_end_) {
            finished_ = true;
            return WarmChunkAction::CommitAndFinish;
        }
        return WarmChunkAction::Continue;
    }

    size_t chunk_size() const noexcept { return chunk_size_; }
    size_t start_pos() const noexcept { return start_pos_; }
    size_t target_end() const noexcept { return target_end_; }
    size_t committed_end() const noexcept { return committed_end_; }
    size_t committed_delta() const noexcept { return committed_end_ - start_pos_; }
    size_t chunks_completed() const noexcept { return chunks_completed_; }
    size_t wasted_tokens() const noexcept { return wasted_tokens_; }
    size_t cold_restarts() const noexcept { return cold_restarts_; }
    bool cancel_requested() const noexcept { return cancel_requested_; }
    bool gdp_valid_at_boundary() const noexcept { return gdp_valid_at_committed_; }
    bool yielded() const noexcept { return yielded_; }
    bool finished() const noexcept { return finished_; }

private:
    size_t chunk_size_ = kDefaultWarmChunkTokens;
    size_t start_pos_ = 0;
    size_t target_end_ = 0;
    size_t current_pos_ = 0;
    size_t committed_end_ = 0;
    size_t current_chunk_target_ = 0;
    size_t in_chunk_tokens_ = 0;
    bool chunk_active_ = false;
    bool cancel_requested_ = false;
    bool has_cancel_pos_ = false;
    size_t cancel_at_pos_ = 0;
    bool gdp_valid_at_committed_ = true;
    bool yielded_ = false;
    bool finished_ = false;
    size_t chunks_completed_ = 0;
    size_t wasted_tokens_ = 0;
    size_t cold_restarts_ = 0;
};

// ============================================================================
// 5. HybridCowPrefixTree (Content-Addressed Refcounted KV + GDP-H3 Checkpoints)
// ============================================================================
class HybridCowPrefixTree {
public:
    struct KvPage {
        uint64_t page_id = 0;
        SessionHash128 hash{};
        SessionHash128 parent_hash{};
        uint32_t page_idx = 0;
        uint64_t kv_bytes = 0;
        uint64_t idx_bytes = 0;
        uint32_t refcount = 0;
        uint32_t pin_count = 0;
        uint64_t last_use = 0;

        uint64_t total_bytes() const noexcept { return kv_bytes + idx_bytes; }
        bool is_pinned() const noexcept { return pin_count > 0; }
    };

    struct GdpCheckpoint {
        uint64_t ckpt_id = 0;
        SessionHash128 hash{};
        SessionHash128 parent_hash{};
        uint32_t prefix_tokens = 0;
        uint64_t state_bytes = kGdpH3StateBytes;
        uint32_t refcount = 0;
        uint32_t pin_count = 0;
        uint64_t last_use = 0;

        bool is_pinned() const noexcept { return pin_count > 0; }
    };

    struct EvictResult {
        size_t pages_evicted = 0;
        size_t ckpts_evicted = 0;
        uint64_t bytes_freed = 0;
    };

    struct Accounting {
        size_t live_branches = 0;
        size_t total_pages = 0;
        size_t active_pages = 0;
        size_t unreferenced_pages = 0;
        size_t total_ckpts = 0;
        size_t active_ckpts = 0;
        uint64_t sum_page_refcounts = 0;
        uint64_t total_branch_page_handles = 0;
        uint64_t sum_ckpt_refcounts = 0;
        uint64_t total_branch_ckpt_handles = 0;
        uint64_t logical_kv_bytes = 0;
        uint64_t physical_kv_bytes = 0;
        uint64_t cached_zero_ref_kv_bytes = 0;
        uint64_t saved_kv_bytes = 0;
        double kv_dedup_ratio = 1.0;
        uint64_t logical_ckpt_bytes = 0;
        uint64_t physical_ckpt_bytes = 0;
        uint64_t saved_ckpt_bytes = 0;
    };

    explicit HybridCowPrefixTree(uint32_t page_tokens = kDefaultCowPageTokens,
                                 uint64_t default_kv_bytes_per_page = 65536ULL,
                                 uint64_t default_idx_bytes_per_page = 4096ULL,
                                 uint64_t gdp_state_bytes = kGdpH3StateBytes) noexcept
        : page_tokens_(page_tokens == 512u ? 512u : 256u),
          default_kv_bytes_(default_kv_bytes_per_page),
          default_idx_bytes_(default_idx_bytes_per_page),
          gdp_state_bytes_(gdp_state_bytes > 0 ? gdp_state_bytes : kGdpH3StateBytes) {}

    uint32_t page_tokens() const noexcept { return page_tokens_; }

    bool create_branch(std::string_view branch_id) {
        if (branch_id.empty()) return false;
        std::string key(branch_id);
        if (branches_.find(key) != branches_.end()) return false;
        Branch b;
        b.branch_id = key;
        branches_.emplace(std::move(key), std::move(b));
        return true;
    }

    bool has_branch(std::string_view branch_id) const {
        return branches_.find(std::string(branch_id)) != branches_.end();
    }

    size_t branch_page_count(std::string_view branch_id) const {
        auto it = branches_.find(std::string(branch_id));
        return (it == branches_.end()) ? 0u : it->second.page_ids.size();
    }

    size_t branch_ckpt_count(std::string_view branch_id) const {
        auto it = branches_.find(std::string(branch_id));
        return (it == branches_.end()) ? 0u : it->second.ckpt_ids.size();
    }

    bool fork_branch(std::string_view parent_id,
                     std::string_view child_id,
                     uint32_t fork_page_count = std::numeric_limits<uint32_t>::max(),
                     bool attach_gdp_ckpt = true) {
        if (parent_id.empty() || child_id.empty()) return false;
        auto pit = branches_.find(std::string(parent_id));
        if (pit == branches_.end()) return false;
        std::string ckey(child_id);
        if (branches_.find(ckey) != branches_.end()) return false;

        Branch& parent = pit->second;
        const size_t n = std::min<size_t>(parent.page_ids.size(), fork_page_count);
        const uint32_t fork_tokens = static_cast<uint32_t>(n) * page_tokens_;

        Branch child;
        child.branch_id = ckey;
        child.page_ids.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t pid = parent.page_ids[i];
            KvPage& p = pages_.at(pid);
            ++p.refcount;
            p.last_use = ++clock_;
            child.page_ids.push_back(pid);
        }

        // Reuse any parent GDP-H3 checkpoint within the forked prefix.
        bool has_exact_fork_ckpt = false;
        for (uint64_t cid : parent.ckpt_ids) {
            GdpCheckpoint& c = ckpts_.at(cid);
            if (c.prefix_tokens <= fork_tokens) {
                ++c.refcount;
                c.last_use = ++clock_;
                child.ckpt_ids.push_back(cid);
                if (c.prefix_tokens == fork_tokens) has_exact_fork_ckpt = true;
            }
        }

        // Attach a single shared fixed-size 30.19 MiB GDP-H3 checkpoint at the fork boundary.
        if (attach_gdp_ckpt && n > 0 && !has_exact_fork_ckpt) {
            const KvPage& tail = pages_.at(child.page_ids.back());
            const uint64_t cid = acquire_or_create_ckpt(tail.hash, tail.parent_hash, fork_tokens, false);
            child.ckpt_ids.push_back(cid);
        }

        branches_.emplace(std::move(ckey), std::move(child));
        return true;
    }

    bool append_pages(std::string_view branch_id,
                      const std::vector<SessionHash128>& page_hashes,
                      bool attach_gdp_ckpt = true,
                      uint64_t kv_bytes_override = 0,
                      uint64_t idx_bytes_override = 0) {
        auto it = branches_.find(std::string(branch_id));
        if (it == branches_.end()) return false;
        if (page_hashes.empty()) return true;

        Branch& br = it->second;
        const uint64_t kv_b = (kv_bytes_override > 0) ? kv_bytes_override : default_kv_bytes_;
        const uint64_t idx_b = (idx_bytes_override > 0) ? idx_bytes_override : default_idx_bytes_;

        SessionHash128 parent_h{};
        if (!br.page_ids.empty()) {
            parent_h = pages_.at(br.page_ids.back()).hash;
        }
        for (const SessionHash128& h : page_hashes) {
            const uint32_t page_idx = static_cast<uint32_t>(br.page_ids.size());
            const uint64_t pid = acquire_or_create_page(h, parent_h, page_idx, kv_b, idx_b, br.pinned);
            br.page_ids.push_back(pid);
            parent_h = h;
        }

        if (attach_gdp_ckpt && !br.page_ids.empty()) {
            const uint32_t prefix_tokens = static_cast<uint32_t>(br.page_ids.size()) * page_tokens_;
            const KvPage& tail = pages_.at(br.page_ids.back());
            const uint64_t cid = acquire_or_create_ckpt(tail.hash, tail.parent_hash, prefix_tokens, br.pinned);
            if (std::find(br.ckpt_ids.begin(), br.ckpt_ids.end(), cid) == br.ckpt_ids.end()) {
                br.ckpt_ids.push_back(cid);
            } else {
                // Already owned by this branch; undo the extra refcount/pin bump from acquire_or_create_ckpt.
                GdpCheckpoint& c = ckpts_.at(cid);
                --c.refcount;
                if (br.pinned && c.pin_count > 0) --c.pin_count;
            }
        }
        return true;
    }

    bool pin_branch(std::string_view branch_id, bool pinned) {
        auto it = branches_.find(std::string(branch_id));
        if (it == branches_.end()) return false;
        Branch& br = it->second;
        if (br.pinned == pinned) return true;
        br.pinned = pinned;
        for (uint64_t pid : br.page_ids) {
            KvPage& p = pages_.at(pid);
            if (pinned) ++p.pin_count;
            else if (p.pin_count > 0) --p.pin_count;
        }
        for (uint64_t cid : br.ckpt_ids) {
            GdpCheckpoint& c = ckpts_.at(cid);
            if (pinned) ++c.pin_count;
            else if (c.pin_count > 0) --c.pin_count;
        }
        return true;
    }

    bool release_branch(std::string_view branch_id) {
        auto it = branches_.find(std::string(branch_id));
        if (it == branches_.end()) return false;
        Branch& br = it->second;
        for (uint64_t pid : br.page_ids) {
            KvPage& p = pages_.at(pid);
            if (br.pinned && p.pin_count > 0) --p.pin_count;
            if (p.refcount > 0) --p.refcount;
            p.last_use = ++clock_;
        }
        for (uint64_t cid : br.ckpt_ids) {
            GdpCheckpoint& c = ckpts_.at(cid);
            if (br.pinned && c.pin_count > 0) --c.pin_count;
            if (c.refcount > 0) --c.refcount;
            c.last_use = ++clock_;
        }
        branches_.erase(it);
        return true;
    }

    // Evicts ONLY unreferenced (refcount == 0) AND unpinned (pin_count == 0) entries in LRU order.
    EvictResult evict_lru_unpinned(uint64_t target_bytes_to_free) {
        EvictResult res;
        if (target_bytes_to_free == 0) return res;

        struct Candidate {
            bool is_page = true;
            uint64_t id = 0;
            uint64_t last_use = 0;
            uint64_t bytes = 0;
        };
        std::vector<Candidate> cands;
        for (const auto& [pid, p] : pages_) {
            if (p.refcount == 0 && p.pin_count == 0) {
                cands.push_back(Candidate{true, pid, p.last_use, p.total_bytes()});
            }
        }
        for (const auto& [cid, c] : ckpts_) {
            if (c.refcount == 0 && c.pin_count == 0) {
                cands.push_back(Candidate{false, cid, c.last_use, c.state_bytes});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            if (a.last_use != b.last_use) return a.last_use < b.last_use;
            return a.id < b.id;
        });

        for (const Candidate& cand : cands) {
            if (res.bytes_freed >= target_bytes_to_free) break;
            if (cand.is_page) {
                auto it = pages_.find(cand.id);
                if (it == pages_.end() || it->second.refcount != 0 || it->second.pin_count != 0) continue;
                const PageKey pk{it->second.parent_hash, it->second.page_idx, it->second.hash};
                page_index_.erase(pk);
                res.bytes_freed += it->second.total_bytes();
                ++res.pages_evicted;
                pages_.erase(it);
            } else {
                auto it = ckpts_.find(cand.id);
                if (it == ckpts_.end() || it->second.refcount != 0 || it->second.pin_count != 0) continue;
                const CkptKey ck{it->second.parent_hash, it->second.prefix_tokens, it->second.hash};
                ckpt_index_.erase(ck);
                res.bytes_freed += it->second.state_bytes;
                ++res.ckpts_evicted;
                ckpts_.erase(it);
            }
        }
        return res;
    }

    EvictResult evict_all_unreferenced_unpinned() {
        return evict_lru_unpinned(std::numeric_limits<uint64_t>::max());
    }

    Accounting accounting() const noexcept {
        Accounting a;
        a.live_branches = branches_.size();
        a.total_pages = pages_.size();
        a.total_ckpts = ckpts_.size();

        for (const auto& [pid, p] : pages_) {
            (void)pid;
            a.sum_page_refcounts += p.refcount;
            if (p.refcount > 0) {
                ++a.active_pages;
                a.physical_kv_bytes += p.total_bytes();
            } else {
                ++a.unreferenced_pages;
                a.cached_zero_ref_kv_bytes += p.total_bytes();
            }
        }
        for (const auto& [cid, c] : ckpts_) {
            (void)cid;
            a.sum_ckpt_refcounts += c.refcount;
            if (c.refcount > 0) {
                ++a.active_ckpts;
                a.physical_ckpt_bytes += c.state_bytes;
            }
        }
        for (const auto& [name, br] : branches_) {
            (void)name;
            a.total_branch_page_handles += br.page_ids.size();
            a.total_branch_ckpt_handles += br.ckpt_ids.size();
            for (uint64_t pid : br.page_ids) {
                auto it = pages_.find(pid);
                if (it != pages_.end()) a.logical_kv_bytes += it->second.total_bytes();
            }
            for (uint64_t cid : br.ckpt_ids) {
                auto it = ckpts_.find(cid);
                if (it != ckpts_.end()) a.logical_ckpt_bytes += it->second.state_bytes;
            }
        }
        a.saved_kv_bytes = (a.logical_kv_bytes >= a.physical_kv_bytes)
            ? (a.logical_kv_bytes - a.physical_kv_bytes)
            : 0;
        a.kv_dedup_ratio = (a.physical_kv_bytes > 0)
            ? (static_cast<double>(a.logical_kv_bytes) / static_cast<double>(a.physical_kv_bytes))
            : 1.0;
        a.saved_ckpt_bytes = (a.logical_ckpt_bytes >= a.physical_ckpt_bytes)
            ? (a.logical_ckpt_bytes - a.physical_ckpt_bytes)
            : 0;
        return a;
    }

    // Exhaustive invariant checker used by formal proof & randomized stress tests.
    bool verify_invariants(std::string* err_out = nullptr) const {
        auto fail = [&](const std::string& msg) {
            if (err_out) *err_out = msg;
            return false;
        };

        std::unordered_map<uint64_t, uint32_t> exp_page_refs;
        std::unordered_map<uint64_t, uint32_t> exp_page_pins;
        std::unordered_map<uint64_t, uint32_t> exp_ckpt_refs;
        std::unordered_map<uint64_t, uint32_t> exp_ckpt_pins;

        for (const auto& [bname, br] : branches_) {
            for (size_t i = 0; i < br.page_ids.size(); ++i) {
                const uint64_t pid = br.page_ids[i];
                auto pit = pages_.find(pid);
                if (pit == pages_.end()) {
                    return fail("use-after-free: branch '" + bname + "' references missing page_id");
                }
                if (pit->second.page_idx != static_cast<uint32_t>(i)) {
                    return fail("page_idx mismatch on branch '" + bname + "'");
                }
                ++exp_page_refs[pid];
                if (br.pinned) ++exp_page_pins[pid];
            }
            for (uint64_t cid : br.ckpt_ids) {
                auto cit = ckpts_.find(cid);
                if (cit == ckpts_.end()) {
                    return fail("use-after-free: branch '" + bname + "' references missing ckpt_id");
                }
                ++exp_ckpt_refs[cid];
                if (br.pinned) ++exp_ckpt_pins[cid];
            }
        }

        for (const auto& [pid, p] : pages_) {
            const uint32_t er = exp_page_refs.count(pid) ? exp_page_refs[pid] : 0u;
            const uint32_t ep = exp_page_pins.count(pid) ? exp_page_pins[pid] : 0u;
            if (p.refcount != er) return fail("page refcount leak/mismatch");
            if (p.pin_count != ep) return fail("page pin_count mismatch");
        }
        for (const auto& [cid, c] : ckpts_) {
            const uint32_t er = exp_ckpt_refs.count(cid) ? exp_ckpt_refs[cid] : 0u;
            const uint32_t ep = exp_ckpt_pins.count(cid) ? exp_ckpt_pins[cid] : 0u;
            if (c.refcount != er) return fail("ckpt refcount leak/mismatch");
            if (c.pin_count != ep) return fail("ckpt pin_count mismatch");
        }

        if (page_index_.size() != pages_.size()) return fail("page_index_ size mismatch");
        for (const auto& [pk, pid] : page_index_) {
            auto it = pages_.find(pid);
            if (it == pages_.end()) return fail("dangling page_index_ entry");
            if (it->second.parent_hash != pk.parent_hash ||
                it->second.page_idx != pk.page_idx ||
                it->second.hash != pk.hash) {
                return fail("page_index_ key mismatch");
            }
        }
        if (ckpt_index_.size() != ckpts_.size()) return fail("ckpt_index_ size mismatch");
        for (const auto& [ck, cid] : ckpt_index_) {
            auto it = ckpts_.find(cid);
            if (it == ckpts_.end()) return fail("dangling ckpt_index_ entry");
            if (it->second.parent_hash != ck.parent_hash ||
                it->second.prefix_tokens != ck.prefix_tokens ||
                it->second.hash != ck.hash) {
                return fail("ckpt_index_ key mismatch");
            }
        }

        const Accounting acc = accounting();
        if (acc.sum_page_refcounts != acc.total_branch_page_handles) {
            return fail("page refcount conservation violated");
        }
        if (acc.sum_ckpt_refcounts != acc.total_branch_ckpt_handles) {
            return fail("ckpt refcount conservation violated");
        }
        if (acc.logical_kv_bytes < acc.physical_kv_bytes) {
            return fail("logical_kv_bytes < physical_kv_bytes");
        }
        return true;
    }

private:
    struct PageKey {
        SessionHash128 parent_hash{};
        uint32_t page_idx = 0;
        SessionHash128 hash{};
        bool operator==(const PageKey& o) const noexcept {
            return page_idx == o.page_idx && parent_hash == o.parent_hash && hash == o.hash;
        }
    };
    struct PageKeyHasher {
        size_t operator()(const PageKey& k) const noexcept {
            SessionHash128Hasher h;
            return h(k.parent_hash) ^ (h(k.hash) * 0xBF58476D1CE4E5B9ULL) ^ (size_t(k.page_idx) * 0x94D049BB133111EBULL);
        }
    };
    struct CkptKey {
        SessionHash128 parent_hash{};
        uint32_t prefix_tokens = 0;
        SessionHash128 hash{};
        bool operator==(const CkptKey& o) const noexcept {
            return prefix_tokens == o.prefix_tokens && parent_hash == o.parent_hash && hash == o.hash;
        }
    };
    struct CkptKeyHasher {
        size_t operator()(const CkptKey& k) const noexcept {
            SessionHash128Hasher h;
            return h(k.parent_hash) ^ (h(k.hash) * 0x9E3779B97F4A7C15ULL) ^ (size_t(k.prefix_tokens) * 0xD6E8FEB86659FD93ULL);
        }
    };
    struct Branch {
        std::string branch_id;
        bool pinned = false;
        std::vector<uint64_t> page_ids;
        std::vector<uint64_t> ckpt_ids;
    };

    uint64_t acquire_or_create_page(SessionHash128 hash,
                                    SessionHash128 parent_hash,
                                    uint32_t page_idx,
                                    uint64_t kv_bytes,
                                    uint64_t idx_bytes,
                                    bool pinned) {
        const PageKey pk{parent_hash, page_idx, hash};
        auto it = page_index_.find(pk);
        if (it != page_index_.end()) {
            KvPage& p = pages_.at(it->second);
            ++p.refcount;
            if (pinned) ++p.pin_count;
            p.last_use = ++clock_;
            return p.page_id;
        }
        const uint64_t pid = next_page_id_++;
        KvPage p;
        p.page_id = pid;
        p.hash = hash;
        p.parent_hash = parent_hash;
        p.page_idx = page_idx;
        p.kv_bytes = kv_bytes;
        p.idx_bytes = idx_bytes;
        p.refcount = 1;
        p.pin_count = pinned ? 1u : 0u;
        p.last_use = ++clock_;
        pages_.emplace(pid, p);
        page_index_.emplace(pk, pid);
        return pid;
    }

    uint64_t acquire_or_create_ckpt(SessionHash128 hash,
                                    SessionHash128 parent_hash,
                                    uint32_t prefix_tokens,
                                    bool pinned) {
        const CkptKey ck{parent_hash, prefix_tokens, hash};
        auto it = ckpt_index_.find(ck);
        if (it != ckpt_index_.end()) {
            GdpCheckpoint& c = ckpts_.at(it->second);
            ++c.refcount;
            if (pinned) ++c.pin_count;
            c.last_use = ++clock_;
            return c.ckpt_id;
        }
        const uint64_t cid = next_ckpt_id_++;
        GdpCheckpoint c;
        c.ckpt_id = cid;
        c.hash = hash;
        c.parent_hash = parent_hash;
        c.prefix_tokens = prefix_tokens;
        c.state_bytes = gdp_state_bytes_;
        c.refcount = 1;
        c.pin_count = pinned ? 1u : 0u;
        c.last_use = ++clock_;
        ckpts_.emplace(cid, c);
        ckpt_index_.emplace(ck, cid);
        return cid;
    }

    uint32_t page_tokens_ = kDefaultCowPageTokens;
    uint64_t default_kv_bytes_ = 65536ULL;
    uint64_t default_idx_bytes_ = 4096ULL;
    uint64_t gdp_state_bytes_ = kGdpH3StateBytes;
    uint64_t clock_ = 0;
    uint64_t next_page_id_ = 1;
    uint64_t next_ckpt_id_ = 1;
    std::unordered_map<uint64_t, KvPage> pages_;
    std::unordered_map<PageKey, uint64_t, PageKeyHasher> page_index_;
    std::unordered_map<uint64_t, GdpCheckpoint> ckpts_;
    std::unordered_map<CkptKey, uint64_t, CkptKeyHasher> ckpt_index_;
    std::unordered_map<std::string, Branch> branches_;
};

} // namespace nemochonk
} // namespace hf
