#pragma once

// ============================================================================
// Wave-99 Patch 02 — B=4 Multi-Agent Studio Unlock Policy & Helpers
//
// Pure C++20 header (zero CUDA/HIP dependencies) shared by:
//   - nefon/include/nemochonk_engine.hpp
//   - nefon/csrc/nemochonk/nemochonk_engine.cu
//   - nefon/include/nemochonk_http_server.hpp
//   - nefon/csrc/nemochonk/nemochonk_http_server.cpp
//   - nefon/tests/test_w99_pro7_async_ax_b4_unlock_cpu.cpp
//
// Strictly gated by NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1 (default "0") and
// NEFON_BATCH_MAX_SLOT_TOKENS (default "65536", range 65536..524288).
// When disabled, every policy returns the exact pre-Wave-99 legacy decision.
//
// Four concrete B=4 multi-agent studio unlocks:
//   1. Disjoint 2-MiB-aligned per-slot HugePagePinnedPool & native-pin partitions
//      for max_batch_slots > 1 (zero byte overlap, zero shared 2-MiB page across
//      slots 0..B-1).
//   2. Budget-guarded per-slot token cap lift from 65,536 -> 262,144 (configurable
//      up to 524,288 via NEFON_BATCH_MAX_SLOT_TOKENS), fail-closed clamped to
//      available VRAM and host-RAM pool capacity (NEVER OOMs).
//   3. Shared-LoRA cohort admission & independent per-slot constrained grammar
//      CPU logit-row masking inside HeteroStreamBatchRunner (keeping media /
//      multimodal and divergent-LoRA slots strictly solo-gated).
//   4. Safe multi-slot spill guard preventing silent throw/abort when >1 slot
//      approaches the hot-tier spill threshold (gracefully spills per-slot to
//      disjoint 2-MiB host partitions or rejects new admission cleanly with
//      backpressure).
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace batch_unlock {

inline constexpr uint64_t kHugePage2MiB                 = uint64_t{2} << 20;
inline constexpr int      kMaxBatchSlots                = 4;
inline constexpr int      kLegacySlotCapTokens          = 65536;
inline constexpr int      kDefaultUnlockedSlotCapTokens = 262144;
inline constexpr int      kMaxUnlockedSlotCapTokens     = 524288;
inline constexpr int      kSlotRowAlignTokens           = 256;

// Note: for Core v7.5-S / v8 (256 B K4V2 + 72 B INT4 IdxK), 262,144 rows is the
// exact smallest row stride where BOTH 262,144 * 256 B (64 MiB = 32 x 2 MiB) AND
// 262,144 * 72 B (18 MiB = 9 x 2 MiB) are exact 2-MiB hugepage multiples!
inline constexpr int kExact2MiBRowStrideK4V2IdxI4 = 262144;
static_assert((uint64_t{kExact2MiBRowStrideK4V2IdxI4} * 256ull) % kHugePage2MiB == 0ull,
              "262,144 K4V2 rows must be an exact 2-MiB multiple (64 MiB)");
static_assert((uint64_t{kExact2MiBRowStrideK4V2IdxI4} * 72ull) % kHugePage2MiB == 0ull,
              "262,144 INT4 IdxK rows must be an exact 2-MiB multiple (18 MiB)");

inline constexpr uint64_t align_up_2mib(uint64_t bytes) noexcept {
    if (bytes == 0ull) return 0ull;
    const uint64_t mask = kHugePage2MiB - 1ull;
    if (bytes > UINT64_MAX - mask) return 0ull;
    return (bytes + mask) & ~mask;
}

inline constexpr bool is_2mib_aligned(uint64_t bytes) noexcept {
    return (bytes & (kHugePage2MiB - 1ull)) == 0ull;
}

inline bool parse_bool_flag(const char* v, bool def = false) noexcept {
    if (!v || !v[0]) return def;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes")) return true;
    if (eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) return false;
    return def;
}

// Parses NEFON_BATCH_MAX_SLOT_TOKENS:
//   - When unlock_enabled==false: always returns legacy 65,536.
//   - When unlock_enabled==true and raw is unset/empty: lifts default cleanly to 262,144.
//   - When unlock_enabled==true and raw is set: clamps explicitly to [65536, 524288].
inline int resolve_batch_max_slot_tokens_value(bool unlock_enabled, const char* raw) noexcept {
    if (!unlock_enabled) return kLegacySlotCapTokens;
    if (!raw || !raw[0]) return kDefaultUnlockedSlotCapTokens;
    char* endp = nullptr;
    const long long parsed = std::strtoll(raw, &endp, 10);
    if (endp == raw || *endp != '\0') return kDefaultUnlockedSlotCapTokens;
    const long long clamped = std::clamp<long long>(
        parsed, kLegacySlotCapTokens, kMaxUnlockedSlotCapTokens);
    return static_cast<int>((clamped / kSlotRowAlignTokens) * kSlotRowAlignTokens);
}

// ---------------------------------------------------------------------------
// 1. Disjoint 2-MiB Per-Slot HugePage Partition Planner
// ---------------------------------------------------------------------------

struct SlotHugePageSlice {
    int      slot_id        = -1;
    int      row_begin      = 0;
    int      row_end        = 0;
    uint64_t kv_byte_begin  = 0; // per-layer byte offset inside KV hugepage pool (2-MiB aligned)
    uint64_t kv_byte_end    = 0;
    uint64_t idx_byte_begin = 0; // per-layer byte offset inside IdxK hugepage pool (2-MiB aligned)
    uint64_t idx_byte_end   = 0;
};

struct BatchHugePagePartitionPlan {
    bool     ok                       = false;
    int      max_batch_slots          = 0;
    int      slot_tokens              = 0;
    uint64_t per_layer_slot_kv_bytes  = 0;
    uint64_t per_layer_slot_idx_bytes = 0;
    uint64_t per_layer_kv_stride      = 0; // total per-layer bytes across all B slots (2-MiB aligned)
    uint64_t per_layer_idx_stride     = 0;
    uint64_t total_kv_bytes_required  = 0;
    uint64_t total_idx_bytes_required = 0;
    std::array<SlotHugePageSlice, kMaxBatchSlots> slices{};

    // Exhaustive invariant check: every active slot is 2-MiB aligned, strictly disjoint
    // from every other slot (0 byte overlap, 0 shared 2-MiB hugepage), and within totals.
    bool verify_disjoint_2mib() const noexcept {
        if (!ok || max_batch_slots < 1 || max_batch_slots > kMaxBatchSlots || slot_tokens <= 0) {
            return false;
        }
        if (!is_2mib_aligned(per_layer_slot_kv_bytes) || !is_2mib_aligned(per_layer_slot_idx_bytes)) {
            return false;
        }
        for (int s = 0; s < max_batch_slots; ++s) {
            const auto& sl = slices[static_cast<size_t>(s)];
            if (sl.slot_id != s) return false;
            if (sl.row_end - sl.row_begin != slot_tokens) return false;
            if (!is_2mib_aligned(sl.kv_byte_begin) || !is_2mib_aligned(sl.kv_byte_end)) return false;
            if (!is_2mib_aligned(sl.idx_byte_begin) || !is_2mib_aligned(sl.idx_byte_end)) return false;
            if (sl.kv_byte_end <= sl.kv_byte_begin || sl.idx_byte_end <= sl.idx_byte_begin) return false;
            if (sl.kv_byte_end > per_layer_kv_stride || sl.idx_byte_end > per_layer_idx_stride) return false;
            for (int t = s + 1; t < max_batch_slots; ++t) {
                const auto& o = slices[static_cast<size_t>(t)];
                const bool row_overlap = !(sl.row_end <= o.row_begin || o.row_end <= sl.row_begin);
                const bool kv_overlap  = !(sl.kv_byte_end <= o.kv_byte_begin || o.kv_byte_end <= sl.kv_byte_begin);
                const bool idx_overlap = !(sl.idx_byte_end <= o.idx_byte_begin || o.idx_byte_end <= sl.idx_byte_begin);
                if (row_overlap || kv_overlap || idx_overlap) return false;
                // Also verify hugepage frame indices (offset >> 21) never share a 2-MiB page!
                const uint64_t kv_pg_end_s  = (sl.kv_byte_end - 1ull) >> 21;
                const uint64_t kv_pg_beg_t  = o.kv_byte_begin >> 21;
                const uint64_t idx_pg_end_s = (sl.idx_byte_end - 1ull) >> 21;
                const uint64_t idx_pg_beg_t = o.idx_byte_begin >> 21;
                if (kv_pg_end_s >= kv_pg_beg_t || idx_pg_end_s >= idx_pg_beg_t) return false;
            }
        }
        return true;
    }
};

inline BatchHugePagePartitionPlan plan_batch_hugepage_partitions(
    int max_batch_slots,
    int slot_tokens,
    uint64_t kv_row_bytes,
    uint64_t idx_row_bytes,
    int n_dsa_layers,
    int n_idx_layers,
    uint64_t avail_host_kv_bytes,
    uint64_t avail_host_idx_bytes) noexcept
{
    BatchHugePagePartitionPlan plan{};
    if (max_batch_slots < 1 || max_batch_slots > kMaxBatchSlots ||
        slot_tokens <= 0 || kv_row_bytes == 0 || idx_row_bytes == 0 ||
        n_dsa_layers <= 0 || n_idx_layers <= 0) {
        return plan;
    }
    const uint64_t raw_kv  = static_cast<uint64_t>(slot_tokens) * kv_row_bytes;
    const uint64_t raw_idx = static_cast<uint64_t>(slot_tokens) * idx_row_bytes;
    const uint64_t slot_kv_2m  = align_up_2mib(raw_kv);
    const uint64_t slot_idx_2m = align_up_2mib(raw_idx);
    if (slot_kv_2m == 0 || slot_idx_2m == 0) return plan;

    const uint64_t B = static_cast<uint64_t>(max_batch_slots);
    const uint64_t layer_kv  = slot_kv_2m * B;
    const uint64_t layer_idx = slot_idx_2m * B;
    const uint64_t tot_kv  = layer_kv * static_cast<uint64_t>(n_dsa_layers);
    const uint64_t tot_idx = layer_idx * static_cast<uint64_t>(n_idx_layers);
    if (tot_kv > avail_host_kv_bytes || tot_idx > avail_host_idx_bytes) {
        plan.total_kv_bytes_required  = tot_kv;
        plan.total_idx_bytes_required = tot_idx;
        return plan; // fail-closed: exceeds host pool budget
    }

    plan.ok                       = true;
    plan.max_batch_slots          = max_batch_slots;
    plan.slot_tokens              = slot_tokens;
    plan.per_layer_slot_kv_bytes  = slot_kv_2m;
    plan.per_layer_slot_idx_bytes = slot_idx_2m;
    plan.per_layer_kv_stride      = layer_kv;
    plan.per_layer_idx_stride     = layer_idx;
    plan.total_kv_bytes_required  = tot_kv;
    plan.total_idx_bytes_required = tot_idx;
    for (int s = 0; s < max_batch_slots; ++s) {
        auto& sl = plan.slices[static_cast<size_t>(s)];
        sl.slot_id        = s;
        sl.row_begin      = s * slot_tokens;
        sl.row_end        = (s + 1) * slot_tokens;
        sl.kv_byte_begin  = static_cast<uint64_t>(s) * slot_kv_2m;
        sl.kv_byte_end    = sl.kv_byte_begin + slot_kv_2m;
        sl.idx_byte_begin = static_cast<uint64_t>(s) * slot_idx_2m;
        sl.idx_byte_end   = sl.idx_byte_begin + slot_idx_2m;
    }
    return plan;
}

// ---------------------------------------------------------------------------
// 2. Budget-Guarded Per-Slot Token Cap Planner (65.5K -> 262K / 524K)
// ---------------------------------------------------------------------------

enum class SlotCapClampReason : uint8_t {
    None                 = 0,
    UnlockDisabledLegacy = 1,
    VramBudget           = 2,
    HostRamBudget        = 3,
    PageablePoolCap      = 4,
    NoHostBacking        = 5,
    InvalidConfig        = 6,
};

struct BatchSlotCapInput {
    bool     unlock_enabled              = false;
    int      requested_max_slot_tokens   = kLegacySlotCapTokens;
    int      max_batch_slots             = 4;
    int      hot_vram_tier_tokens        = 262144;
    int      pageable_slot_cap           = 2097152;
    uint64_t avail_vram_bytes            = 0;
    uint64_t avail_host_ram_bytes        = 0;
    uint64_t kv_row_bytes                = 256ull;
    uint64_t idx_row_bytes               = 72ull;
    int      n_dsa_layers                = 8;
    int      n_idx_layers                = 8;
    bool     hugepage_host_backing_ready = false;
};

struct BatchSlotCapPlan {
    bool               ok                        = false;
    int                requested_slot_tokens     = 0;
    int                effective_slot_tokens     = 0;
    int                hot_vram_slot_tokens      = 0;
    int                host_overflow_slot_tokens = 0;
    uint64_t           required_vram_bytes       = 0;
    uint64_t           required_host_ram_bytes   = 0;
    bool               clamped_by_budget         = false;
    SlotCapClampReason clamp_reason              = SlotCapClampReason::InvalidConfig;
};

inline constexpr int align_down_256(int v) noexcept {
    return (v <= 0) ? 0 : ((v / kSlotRowAlignTokens) * kSlotRowAlignTokens);
}

inline BatchSlotCapPlan plan_batch_slot_token_cap(const BatchSlotCapInput& in) noexcept {
    BatchSlotCapPlan out{};
    if (in.max_batch_slots < 1 || in.max_batch_slots > kMaxBatchSlots ||
        in.kv_row_bytes == 0 || in.idx_row_bytes == 0 ||
        in.n_dsa_layers <= 0 || in.n_idx_layers <= 0) {
        out.clamp_reason = SlotCapClampReason::InvalidConfig;
        return out;
    }

    const int B = in.max_batch_slots;
    const uint64_t vram_bpt = static_cast<uint64_t>(in.n_idx_layers) * in.idx_row_bytes;
    const uint64_t host_bpt = static_cast<uint64_t>(in.n_dsa_layers) * in.kv_row_bytes + vram_bpt;
    const int hot_per_slot_raw = align_down_256(in.hot_vram_tier_tokens / B);
    const int vram_budget_per_slot = (in.avail_vram_bytes > 0)
        ? align_down_256(static_cast<int>(std::min<uint64_t>(
              static_cast<uint64_t>(kMaxUnlockedSlotCapTokens),
              in.avail_vram_bytes / (static_cast<uint64_t>(B) * vram_bpt))))
        : hot_per_slot_raw;
    const int hot_per_slot = std::min(hot_per_slot_raw, vram_budget_per_slot);

    if (!in.unlock_enabled) {
        out.ok                    = (hot_per_slot > 0);
        out.requested_slot_tokens = kLegacySlotCapTokens;
        out.effective_slot_tokens = hot_per_slot;
        out.hot_vram_slot_tokens  = hot_per_slot;
        out.host_overflow_slot_tokens = 0;
        out.required_vram_bytes   = static_cast<uint64_t>(B) * static_cast<uint64_t>(hot_per_slot) * vram_bpt;
        out.required_host_ram_bytes = static_cast<uint64_t>(B) * static_cast<uint64_t>(hot_per_slot) * host_bpt;
        out.clamped_by_budget     = false;
        out.clamp_reason          = SlotCapClampReason::UnlockDisabledLegacy;
        return out;
    }

    const int target = align_down_256(std::clamp(
        in.requested_max_slot_tokens, kLegacySlotCapTokens, kMaxUnlockedSlotCapTokens));
    out.requested_slot_tokens = target;

    const int host_budget_per_slot = (in.avail_host_ram_bytes > 0)
        ? align_down_256(static_cast<int>(std::min<uint64_t>(
              static_cast<uint64_t>(kMaxUnlockedSlotCapTokens),
              in.avail_host_ram_bytes / (static_cast<uint64_t>(B) * host_bpt))))
        : 0;
    const int pageable_cap = (in.pageable_slot_cap > 0)
        ? align_down_256(std::min(in.pageable_slot_cap, kMaxUnlockedSlotCapTokens))
        : 0;

    int eff = target;
    SlotCapClampReason reason = SlotCapClampReason::None;

    if (!in.hugepage_host_backing_ready) {
        // Without host 2-MiB backing, strictly fail-closed to VRAM hot partition!
        if (hot_per_slot < eff) {
            eff = hot_per_slot;
            reason = (vram_budget_per_slot < hot_per_slot_raw)
                ? SlotCapClampReason::VramBudget
                : SlotCapClampReason::NoHostBacking;
        }
        if (in.avail_host_ram_bytes > 0 && host_budget_per_slot < eff) {
            eff = host_budget_per_slot;
            reason = SlotCapClampReason::HostRamBudget;
        }
    } else {
        if (pageable_cap < eff) {
            eff = pageable_cap;
            reason = SlotCapClampReason::PageablePoolCap;
        }
        if (host_budget_per_slot < eff) {
            eff = host_budget_per_slot;
            reason = SlotCapClampReason::HostRamBudget;
        }
        // Account for 2-MiB page alignment overhead per slot across all layers!
        while (eff >= kSlotRowAlignTokens) {
            const uint64_t kv_need =
                static_cast<uint64_t>(in.n_dsa_layers) * static_cast<uint64_t>(B) *
                align_up_2mib(static_cast<uint64_t>(eff) * in.kv_row_bytes);
            const uint64_t idx_need =
                static_cast<uint64_t>(in.n_idx_layers) * static_cast<uint64_t>(B) *
                align_up_2mib(static_cast<uint64_t>(eff) * in.idx_row_bytes);
            if (kv_need + idx_need <= in.avail_host_ram_bytes) break;
            eff -= kSlotRowAlignTokens;
            reason = SlotCapClampReason::HostRamBudget;
        }
    }

    eff = align_down_256(eff);
    out.ok                        = (eff > 0);
    out.effective_slot_tokens     = eff;
    out.hot_vram_slot_tokens      = std::min(eff, hot_per_slot);
    out.host_overflow_slot_tokens = std::max(0, eff - out.hot_vram_slot_tokens);
    out.required_vram_bytes       = static_cast<uint64_t>(B) * static_cast<uint64_t>(out.hot_vram_slot_tokens) * vram_bpt;
    out.required_host_ram_bytes   = in.hugepage_host_backing_ready
        ? (static_cast<uint64_t>(in.n_dsa_layers) * static_cast<uint64_t>(B) *
               align_up_2mib(static_cast<uint64_t>(eff) * in.kv_row_bytes) +
           static_cast<uint64_t>(in.n_idx_layers) * static_cast<uint64_t>(B) *
               align_up_2mib(static_cast<uint64_t>(eff) * in.idx_row_bytes))
        : (static_cast<uint64_t>(B) * static_cast<uint64_t>(eff) * host_bpt);
    out.clamped_by_budget         = (eff < target);
    out.clamp_reason              = out.clamped_by_budget ? reason : SlotCapClampReason::None;
    return out;
}

// ---------------------------------------------------------------------------
// 3. Safe Multi-Slot Spill Guard (No Silent Throw / Abort When >1 Slot Active)
// ---------------------------------------------------------------------------

enum class MultiSlotSpillAction : uint8_t {
    NoOp                        = 0,
    SpillSingleSlotToHost2MiB   = 1,
    SpillPerSlotToHost2MiB      = 2,
    BackpressureRejectAdmission = 3,
    LegacyFailOtherSlotActive   = 4,
};

struct MultiSlotSpillInput {
    bool     unlock_enabled              = false;
    bool     hot_vram_tier_active        = false;
    bool     w49a_batch_decode           = false;
    int      max_batch_slots             = 1;
    int      active_slot_count           = 0; // total active slots including current
    int      needed_slot_end             = 0; // logical token end for slot requesting growth
    int      hot_vram_tier_tokens        = 0; // total hot tier rows (solo threshold)
    int      slot_hot_vram_cap           = 0; // per-slot hot tier threshold when B>1
    int      unlocked_host_slot_cap      = 0; // disjoint 2-MiB host slot capacity
    bool     host_2mib_spill_ready       = false;
    bool     is_admission_check          = false; // true when deciding whether to admit a NEW slot
};

inline constexpr MultiSlotSpillAction evaluate_multislot_spill(
    const MultiSlotSpillInput& in) noexcept
{
    if (!in.hot_vram_tier_active) return MultiSlotSpillAction::NoOp;
    const bool multi_active = (in.active_slot_count > 1) ||
                              (in.is_admission_check && in.active_slot_count >= 1);
    const int threshold = (in.w49a_batch_decode && in.max_batch_slots > 1 && multi_active)
        ? ((in.slot_hot_vram_cap > 0) ? in.slot_hot_vram_cap : (in.hot_vram_tier_tokens / in.max_batch_slots))
        : in.hot_vram_tier_tokens;
    if (in.needed_slot_end <= threshold) {
        return MultiSlotSpillAction::NoOp;
    }
    if (!in.w49a_batch_decode || in.max_batch_slots <= 1 || !multi_active) {
        return MultiSlotSpillAction::SpillSingleSlotToHost2MiB;
    }
    if (!in.unlock_enabled) {
        return MultiSlotSpillAction::LegacyFailOtherSlotActive;
    }
    if (in.host_2mib_spill_ready && in.unlocked_host_slot_cap > 0 &&
        in.needed_slot_end <= in.unlocked_host_slot_cap) {
        return MultiSlotSpillAction::SpillPerSlotToHost2MiB;
    }
    return MultiSlotSpillAction::BackpressureRejectAdmission;
}

// ---------------------------------------------------------------------------
// 4. Shared-LoRA Cohort Guard & Independent Per-Slot Grammar Admission/Masking
// ---------------------------------------------------------------------------

inline std::string make_canonical_lora_stack_id(
    std::string_view adapter_name, int resolved_phase_gate)
{
    if (adapter_name.empty()) return {};
    std::string out;
    out.reserve(adapter_name.size() + 12u);
    out.append(adapter_name.data(), adapter_name.size());
    out.append("#p=");
    out.append(std::to_string(resolved_phase_gate));
    return out;
}

class SharedLoraCohortGuard {
public:
    bool locked() const noexcept { return locked_; }
    int active_slots() const noexcept { return active_slots_; }
    const std::string& active_stack_id() const noexcept { return active_stack_id_; }

    bool can_admit(std::string_view req_stack_id) const noexcept {
        if (!locked_) return true;
        return active_stack_id_ == req_stack_id;
    }

    bool try_admit(std::string_view req_stack_id) {
        if (!can_admit(req_stack_id)) return false;
        if (!locked_) {
            active_stack_id_.assign(req_stack_id.data(), req_stack_id.size());
            locked_ = true;
        }
        ++active_slots_;
        return true;
    }

    void release_one() noexcept {
        if (active_slots_ > 0) --active_slots_;
        if (active_slots_ == 0) {
            locked_ = false;
            active_stack_id_.clear();
        }
    }

    void reset() noexcept {
        locked_ = false;
        active_slots_ = 0;
        active_stack_id_.clear();
    }

private:
    bool        locked_       = false;
    int         active_slots_ = 0;
    std::string active_stack_id_;
};

struct BatchAdmissionPolicyInput {
    bool             unlock_enabled                   = false;
    size_t           prompt_tokens                    = 0;
    int              max_tokens                       = 0;
    bool             has_media                        = false;
    bool             persistent_mode                  = false;
    bool             has_grammar                      = false;
    bool             forced_tool                      = false;
    bool             deepconf                         = false;
    bool             has_cache_breakpoints            = false;
    bool             allow_advisory_cache_breakpoints = false;
    bool             has_runtime_lora                 = false;
    std::string_view req_lora_stack_id{};
    bool             cohort_lora_locked               = false;
    std::string_view cohort_lora_stack_id{};
    bool             has_decensor                     = false;
    bool             decensor_batch_per_row_supported = false;
    bool             clm_residual_active              = false;
    bool             b4_persistent_batch              = false;
    bool             allow_shared_lora                = false;
};

// Returns "" when eligible for B=2..4 batching, or exact solo-fallback reason otherwise.
inline const char* evaluate_studio_unlock_admission(
    const BatchAdmissionPolicyInput& in) noexcept
{
    if (in.prompt_tokens < 2u) return "prompt_too_short";
    if (in.max_tokens <= 0) return "invalid_max_tokens";
    // Multimodal / media frames ALWAYS stay solo-gated (zero cross-slot vision splice hazard).
    if (in.has_media) return "media";
    if (in.persistent_mode && !in.b4_persistent_batch) return "persistent";
    if (in.has_grammar && !in.unlock_enabled) return "grammar";
    if (in.forced_tool) return "forced_tool";
    if (in.deepconf) return "deepconf";
    if (!in.allow_advisory_cache_breakpoints && in.has_cache_breakpoints) return "cache_breakpoints";
    const bool lora_batch_allowed = in.unlock_enabled || in.allow_shared_lora;
    if (in.has_runtime_lora || !in.req_lora_stack_id.empty()) {
        if (!lora_batch_allowed) return "runtime_lora";
        // Shared-LoRA batch unlock: allow ONLY when all active slots share the identical
        // canonical LoRA cartridge stack ID; divergent-LoRA routes fail-closed to solo!
        if (in.cohort_lora_locked && in.cohort_lora_stack_id != in.req_lora_stack_id) {
            return "divergent_lora_stack";
        }
    } else if (lora_batch_allowed && in.cohort_lora_locked && !in.cohort_lora_stack_id.empty()) {
        // Base request (no LoRA) cannot mix into an active LoRA cohort!
        return "divergent_lora_stack";
    }
    if (in.has_decensor && !in.decensor_batch_per_row_supported) return "decensor";
    if (in.clm_residual_active) return "clm_residual";
    return "";
}

// Type-erased per-slot constrained grammar hook (keeps HeteroStreamBatchRunner
// header-only and decoupled from constrained_grammar.cpp while binding directly to
// ReasoningAwareGrammar in nemochonk_http_server.cpp).
struct SlotGrammarHooks {
    std::function<bool()>            should_mask;
    std::function<const uint32_t*()> current_mask;
    std::function<void(int64_t)>     observe;

    bool active() const noexcept {
        return static_cast<bool>(should_mask) && static_cast<bool>(current_mask);
    }
};

// Per-slot CPU logit-row grammar masker & sampler (zero mutation of input logits,
// strictly isolated per slot row b in 0..B-1).
struct SlotGrammarSampleConfig {
    float temperature        = 0.0f;
    float top_p              = 1.0f;
    float min_p              = 0.0f;
    int   top_k              = 0;
    float repetition_penalty = 1.0f;
    float presence_penalty   = 0.0f;
    float frequency_penalty  = 0.0f;
    int32_t banned_tok       = -1;
    int32_t banned_tok2      = -1;
    int32_t eos_id           = 2;
};

inline bool grammar_mask_allows(const uint32_t* mask, int tok_id, int vocab_size) noexcept {
    if (tok_id < 0 || tok_id >= vocab_size) return false;
    if (!mask) return true;
    return ((mask[tok_id >> 5] >> (tok_id & 31)) & 1u) != 0u;
}

inline uint64_t slot_sampler_splitmix64(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline int32_t apply_slot_grammar_mask_and_sample(
    const float* logits_row,
    int vocab_size,
    const uint32_t* grammar_mask,
    const SlotGrammarSampleConfig& cfg,
    const int32_t* bias_ids,
    const float* bias_vals,
    int num_biases,
    const std::unordered_map<int32_t, int32_t>* pen_counts,
    uint64_t& rng_state)
{
    if (!logits_row || vocab_size <= 0) return cfg.eos_id;

    const bool has_pen = pen_counts && !pen_counts->empty() &&
        (std::fabs(cfg.repetition_penalty - 1.0f) > 1e-5f ||
         std::fabs(cfg.presence_penalty) > 1e-5f ||
         std::fabs(cfg.frequency_penalty) > 1e-5f);
    const bool has_bias = (bias_ids != nullptr && bias_vals != nullptr && num_biases > 0);

    std::vector<float> buf;
    const float* src = logits_row;
    if (has_pen || has_bias) {
        buf.assign(logits_row, logits_row + vocab_size);
        if (has_pen) {
            for (const auto& kv : *pen_counts) {
                const int32_t t = kv.first;
                if (t < 0 || t >= vocab_size) continue;
                float v = buf[static_cast<size_t>(t)];
                if (std::fabs(cfg.repetition_penalty - 1.0f) > 1e-5f) {
                    v = (v > 0.0f) ? (v / cfg.repetition_penalty) : (v * cfg.repetition_penalty);
                }
                v -= cfg.presence_penalty;
                v -= cfg.frequency_penalty * static_cast<float>(kv.second);
                buf[static_cast<size_t>(t)] = v;
            }
        }
        if (has_bias) {
            for (int i = 0; i < num_biases; ++i) {
                const int32_t t = bias_ids[i];
                if (t < 0 || t >= vocab_size) continue;
                const float b = bias_vals[i];
                buf[static_cast<size_t>(t)] = (b <= -1e29f) ? -1e30f : (buf[static_cast<size_t>(t)] + b);
            }
        }
        src = buf.data();
    }

    auto allowed = [&](int i) noexcept -> bool {
        if (i == cfg.banned_tok || i == cfg.banned_tok2) return false;
        return grammar_mask_allows(grammar_mask, i, vocab_size);
    };

    if (cfg.temperature <= 1e-6f || cfg.top_k == 1) {
        int32_t best = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (!allowed(i)) continue;
            const float v = src[i];
            if (best < 0 || v > best_v) {
                best_v = v;
                best = i;
            }
        }
        return (best >= 0) ? best : cfg.eos_id;
    }

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(grammar_mask ? 256u : static_cast<size_t>(std::min(vocab_size, 1024)));
    for (int i = 0; i < vocab_size; ++i) {
        if (!allowed(i)) continue;
        cand.emplace_back(src[i], i);
    }
    if (cand.empty()) return cfg.eos_id;

    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) noexcept {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    if (cfg.top_k > 1 && static_cast<size_t>(cfg.top_k) < cand.size()) {
        cand.resize(static_cast<size_t>(cfg.top_k));
    }

    const float inv_t = 1.0f / cfg.temperature;
    const float max_l = cand[0].first;
    std::vector<float> probs(cand.size(), 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        const float p = std::exp((cand[i].first - max_l) * inv_t);
        probs[i] = p;
        sum += static_cast<double>(p);
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return cand[0].second;
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (float& p : probs) p *= inv_sum;

    size_t keep = cand.size();
    if (cfg.min_p > 0.0f && cfg.min_p < 1.0f) {
        const float cut = probs[0] * cfg.min_p;
        size_t k = 1u;
        while (k < keep && probs[k] >= cut) ++k;
        keep = k;
    }
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        float cum = 0.0f;
        size_t k = 0u;
        while (k < keep) {
            cum += probs[k];
            ++k;
            if (cum >= cfg.top_p) break;
        }
        keep = std::max<size_t>(1u, k);
    }

    double keep_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) keep_sum += static_cast<double>(probs[i]);
    const double u = static_cast<double>(slot_sampler_splitmix64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    double target = u * keep_sum;
    for (size_t i = 0; i < keep; ++i) {
        target -= static_cast<double>(probs[i]);
        if (target <= 0.0) return cand[i].second;
    }
    return cand[keep - 1u].second;
}

} // namespace batch_unlock
} // namespace nemochonk
} // namespace hf
