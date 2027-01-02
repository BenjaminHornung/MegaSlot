#pragma once
// ============================================================================
// Wave-111 Track A: B=4 54.2ms -> <20ms (350-450+ agg tok/s) Turbo Policy Helpers
//
// Pure C++20 header (zero CUDA/HIP runtime dependencies; 100% unit-testable on CPU).
// Centralizes the deterministic contracts for:
//   1. M=9..16 EXL3 Split-K + Graph Scratch Narrowing unblock (NEFON_B4_M16_SPLITK=1)
//   2. Per-row in-graph static nowait_bias (eliminates +10.4ms/step eager fallback on
//      mixed max+persistent and mixed [THINK]/answer B=4 batches)
//   3. Parallel (H_V, B) GDP-H3 + exact B=4 V4 READ_ONLY_GHOST (NEFON_B4_GDP_PARALLEL=1,
//      NEFON_B4_V4_RO_GHOST=1; eliminates 4x serial slot state reload + double-advancing
//      d_v4_gdp_state_ corruption at k_micro=3)
//   4. draft_mtp_batch isolated-DIG MQA parallel dispatch (kills 8 serial 2-CTA launches)
//   5. Idle "" -> hot-resident adapter cohort admission (kills cold-start divergent_lora_stack)
//   6. Per-step B=4 SpecDepth 1x1 routing on unanimous easy tokens (NEFON_B4_SPECDEPTH=0)
// ============================================================================

#include "env_compat.hpp"
#include "nemochonk_v4_ingraph_dice_nowait.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace hf::nemochonk::w111 {

inline constexpr int kB4TurboMaxM = 16;
inline constexpr int kB4TurboMaxSlots = 4;
inline constexpr float kB4SpecDepthDefaultHEasyNats = 0.15f;

inline bool parse_env_bool_default(const char* name, bool default_val) noexcept {
    const char* s = hf::env::get(name);
    if (!s || s[0] == '\0') return default_val;
    if (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') return false;
    return true;
}

inline bool b4_m16_splitk_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_M16_SPLITK", true);
    return enabled;
}

inline bool b4_gdp_parallel_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_GDP_PARALLEL", true);
    return enabled;
}

inline bool b4_v4_ro_ghost_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_V4_RO_GHOST", true);
    return enabled;
}

// Wave-136-A (default OFF): pass spectral anchor mask/flag into the B=4 batch-parallel GDP-H3
// kernel so the anchor recovery pulse is not silently skipped on batch/ghost paths when
// NEFON_GDP_SPECTRAL_ANCHOR is armed (CMP_GDP_MASK live). 0-ULP when anchor flag is 0.
inline bool b4_gdp_parallel_spectral_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_GDP_PARALLEL_SPECTRAL", false);
    return enabled;
}

// Wave-136-A (default OFF): allow batch-parallel GDP-H3 dispatch when B=4 mixed compaction
// produces M_hard < B rows (some slots empty). The kernel already handles per-slot row counts;
// the old M<B guard forced a 24-CTA serial fallback (25% CU utilization on gfx1100).
inline bool b4_gdp_parallel_compact_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_GDP_PARALLEL_COMPACT", false);
    return enabled;
}

inline bool b4_specdepth_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_SPECDEPTH", false);
    return enabled;
}

// Wave-125-B1 (default OFF): per-SLOT SpecDepth decisions + real active-row compaction of the V4
// m=2..k micro-passes (0 B extra VRAM). Acts only when NEFON_B4_SPECDEPTH=1 as well; OFF keeps the
// W111 batch-worst-H vote bit-for-bit.
inline bool b4_per_row_specdepth_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_PER_ROW_SPECDEPTH", false);
    return enabled;
}

// Wave-125-B2 (default OFF): stash the active DSA layer's gathered K4V2 rows (<= 8.00 MiB inside the
// lifetime-dead d_idx_scores_ tail of d_shared_big_) across V4 m=1 -> m=2 -> m=3 so only m=1 gathers
// over PCIe (-67% K4V2 gather traffic on spilled B=4). OFF = legacy direct Host DDR5 MQA, bit-identical.
inline bool b4_kv_gather_stash_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_KV_GATHER_STASH", false);
    return enabled;
}

// Wave-125-B1: the implicit H_easy default when neither NEFON_B4_SPECDEPTH_H_EASY nor the policy
// file provides one. Per-row mode aligns it with the production launcher (0.20 nats); the legacy
// batch vote keeps its W111 default (0.15 nats) so flag OFF is bit-identical.
[[nodiscard]] constexpr float b4_specdepth_default_h_easy_nats_for(bool per_row_enabled) noexcept {
    return per_row_enabled ? 0.20f : kB4SpecDepthDefaultHEasyNats;
}
[[nodiscard]] inline float b4_specdepth_default_h_easy_nats() noexcept {
    return b4_specdepth_default_h_easy_nats_for(b4_per_row_specdepth_enabled());
}

inline float b4_specdepth_h_easy_nats(float policy_h_easy_nats = -1.0f) noexcept {
    static const float env_val = []() noexcept -> float {
        const char* s = hf::env::get("NEFON_B4_SPECDEPTH_H_EASY");
        if (!s || s[0] == '\0') return -1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return -1.0f;
        return std::clamp(v, 0.0f, 2.0f);
    }();
    if (env_val >= 0.0f) return env_val;
    if (std::isfinite(policy_h_easy_nats) && policy_h_easy_nats >= 0.0f) {
        return std::clamp(policy_h_easy_nats, 0.0f, 2.0f);
    }
    return b4_specdepth_default_h_easy_nats();
}

// Wave-115 P1: opt-in persistent-slot participation in the unanimous B=4 SpecDepth vote.
// Default OFF (bit-identical to W111..W114: any persistent stop-guarded slot keeps the whole
// cohort at full V4). When ON, persistent slots are NOT skipped -- they must pass their own
// (by default equal or stricter) H_min threshold NEFON_B4_SPECDEPTH_H_EASY_PERSISTENT.
inline bool b4_specdepth_allow_persistent_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_SPECDEPTH_ALLOW_PERSISTENT", false);
    return enabled;
}

// Resolves the persistent-slot threshold. Unset/invalid => same as h_easy. Never looser than
// h_easy (clamped to [0, h_easy]) so enabling persistent participation can only be stricter.
[[nodiscard]] inline float resolve_b4_specdepth_h_easy_persistent(const char* s, float h_easy) noexcept {
    const float base = (std::isfinite(h_easy) && h_easy >= 0.0f) ? h_easy : kB4SpecDepthDefaultHEasyNats;
    if (!s || s[0] == '\0') return base;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v)) return base;
    return std::clamp(v, 0.0f, base);
}

inline float b4_specdepth_h_easy_persistent_nats(float h_easy) noexcept {
    return resolve_b4_specdepth_h_easy_persistent(
        hf::env::get("NEFON_B4_SPECDEPTH_H_EASY_PERSISTENT"), h_easy);
}

// Wave-134-D (default OFF): NoDraft EMA rescue — when a slot has NoDraft but its recent draft
// entropy EMA is easy, classify as Easy instead of fail-closed Hard.
inline bool b4_specdepth_nodraft_ema_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_SPECDEPTH_NODRAFT_EMA", false);
    return enabled;
}
inline constexpr float kB4SpecDepthNoDraftEmaAlpha = 0.35f; // fixed, auditable

// Wave-134-D (default 0.0 OFF): Schmitt-trigger hysteresis band on h_easy (nats).
// When previously Easy, stay Easy up to h_easy + hysteresis. Range [0.0, 0.25].
[[nodiscard]] inline float b4_specdepth_hysteresis_nats() noexcept {
    const char* s = hf::env::get("NEFON_B4_SPECDEPTH_HYSTERESIS");
    if (!s || !*s) return 0.0f;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v) || v <= 0.0f) return 0.0f;
    return std::clamp(v, 0.0f, 0.25f);
}

[[nodiscard]] constexpr int b4_exl3_splitk_max_m(int exl3_max_decode_m, bool m16_enabled) noexcept {
    if (!m16_enabled) return (exl3_max_decode_m < 8) ? exl3_max_decode_m : 8;
    return (exl3_max_decode_m < kB4TurboMaxM) ? exl3_max_decode_m : kB4TurboMaxM;
}

// ============================================================================
// 1. Per-row in-graph static nowait_bias planner (B=1..4)
// ============================================================================
struct B4PerRowNowaitSlotInput {
    const int32_t* bias_ids = nullptr;
    const float* bias_vals = nullptr;
    int num_bias = 0;
};

struct B4PerRowNowaitPlan {
    bool ingraph_ok = false;   // true iff all B slots can stay in-graph (no eager user-bias loop)
    bool any_nonzero = false;  // true iff at least one slot has nowait strength < 0
    bool uniform = false;      // true iff all B slots share identical strength < 0
    float uniform_strength = 0.0f;
    int32_t ban_a = -1;
    int32_t ban_b = -1;
    float slot_strength[kB4TurboMaxSlots] = {};
};

inline B4PerRowNowaitPlan plan_b4_per_row_nowait_bias(
    const B4PerRowNowaitSlotInput* slots,
    int B,
    const int32_t* table_ids,
    int table_len) noexcept
{
    B4PerRowNowaitPlan out{};
    if (!slots || B <= 0 || B > kB4TurboMaxSlots || !table_ids || table_len <= 0) {
        return out;
    }

    int32_t shared_ban[2] = {-1, -1};
    int32_t rem_ids[hf::nemochonk::v4_ingraph::kMaxStaticNowaitBiasTokens];
    float rem_vals[hf::nemochonk::v4_ingraph::kMaxStaticNowaitBiasTokens];

    bool any_nz = false;
    bool all_same_nz = true;
    uint32_t first_bits = 0u;
    float first_str = 0.0f;

    for (int b = 0; b < B; ++b) {
        const auto& sp = slots[b];
        const int n = (sp.bias_ids && sp.bias_vals) ? std::max(0, sp.num_bias) : 0;
        int32_t cb[2] = {-1, -1};
        int nb = 0;
        int nr = 0;
        for (int i = 0; i < n; ++i) {
            if (sp.bias_vals[i] <= -1e29f) {
                if (nb >= 2) return out;
                cb[nb++] = sp.bias_ids[i];
            } else {
                if (nr >= hf::nemochonk::v4_ingraph::kMaxStaticNowaitBiasTokens) return out;
                rem_ids[nr] = sp.bias_ids[i];
                rem_vals[nr] = sp.bias_vals[i];
                ++nr;
            }
        }
        if (cb[0] > cb[1]) std::swap(cb[0], cb[1]);
        if (b == 0) {
            shared_ban[0] = cb[0];
            shared_ban[1] = cb[1];
        } else if (cb[0] != shared_ban[0] || cb[1] != shared_ban[1]) {
            return out;
        }

        float s_b = 0.0f;
        if (nr > 0) {
            const auto match = hf::nemochonk::v4_ingraph::match_static_nowait_bias(
                rem_ids, rem_vals, nr,
                /*has_penalties=*/false,
                table_ids, table_len,
                shared_ban[0], shared_ban[1]);
            if (!match.ingraph_ok || !(match.strength < 0.0f)) {
                return out;
            }
            s_b = match.strength;
            any_nz = true;
        }
        out.slot_strength[b] = s_b;

        uint32_t bits = 0u;
        std::memcpy(&bits, &s_b, sizeof(uint32_t));
        if (b == 0) {
            first_bits = bits;
            first_str = s_b;
            if (!(s_b < 0.0f)) all_same_nz = false;
        } else if (bits != first_bits) {
            all_same_nz = false;
        }
    }

    out.ingraph_ok = true;
    out.any_nonzero = any_nz;
    out.uniform = any_nz && all_same_nz;
    out.uniform_strength = out.uniform ? first_str : 0.0f;
    out.ban_a = shared_ban[0];
    out.ban_b = shared_ban[1];
    return out;
}

// ============================================================================
// 2. Idle "" -> hot-resident LoRA cohort admission (fixes cold-start race)
// ============================================================================
struct IdleLoraCohortAdmissionInput {
    std::string_view req_adapter;
    std::string_view cur_gpu_adapter;
    int req_phase_override = -1;
    int cur_gpu_phase = 0;
    std::string_view req_stack_id;
    bool cohort_locked = false;
    std::string_view cohort_stack_id;
    bool req_hot_resident = false;
    bool shared_lora_cohort_on = false;
    bool mixed_resident_lora = false;
};

struct IdleLoraCohortDecision {
    bool allow = false;
    bool needs_prefill_hot_swap = false;
    const char* reject_reason = "";
};

[[nodiscard]] constexpr IdleLoraCohortDecision resolve_idle_lora_cohort_admission(
    const IdleLoraCohortAdmissionInput& in) noexcept
{
    if (in.mixed_resident_lora) {
        return {true, false, ""};
    }
    if (in.req_adapter.empty()) {
        // Wave-112 Track A (P0 #2): request explicitly wants Base "".
        // Never allow Base "" into a live cohort locked to a non-empty LoRA stack!
        if (in.cohort_locked && !in.cohort_stack_id.empty()) {
            return {false, false, "divergent_lora_stack"};
        }
        // When runner is idle (!cohort_locked) or locked to Base "" (arrivals 2..4 coalescing
        // while arrival 1 hasn't run prefill yet), permit a 0 us unload from any stale solo GPU
        // adapter (e.g., slot3b -> "") under engine lease!
        if (!in.cur_gpu_adapter.empty()) {
            if (in.shared_lora_cohort_on && in.req_phase_override < 0) {
                return {true, true, ""};
            }
            return {false, false, "divergent_lora_stack"};
        }
        return {true, false, ""};
    }
    const bool matches_gpu =
        (in.req_adapter == in.cur_gpu_adapter) &&
        (in.req_phase_override < 0 || in.req_phase_override == in.cur_gpu_phase);
    if (matches_gpu) {
        if (in.cohort_locked && in.cohort_stack_id != in.req_stack_id) {
            return {false, false, "divergent_lora_stack"};
        }
        return {true, false, ""};
    }
    // Request wants a different adapter than what is currently active on GPU (e.g. "" -> slot3a
    // or slot3b -> slot3a). Permit a 0 us hot-pool pointer swap ONLY when:
    //   (a) shared_lora_cohort_on && req_hot_resident && req_phase_override < 0, AND
    //   (b) runner is idle (!cohort_locked), OR already locked to this exact req_stack_id
    //       (concurrent arrivals 2..4 while arrival 1 is coalescing before prefill).
    // Never swap GPU LoRA weights mid-batch across divergent cohorts!
    if (in.shared_lora_cohort_on && in.req_hot_resident && in.req_phase_override < 0) {
        if (!in.cohort_locked) {
            return {true, true, ""};
        }
        if (!in.req_stack_id.empty() && in.cohort_stack_id == in.req_stack_id) {
            return {true, true, ""};
        }
    }
    return {false, false, "divergent_lora_stack"};
}

// ============================================================================
// 3. Per-step B=4 SpecDepth 1x1 easy-token routing (0 B extra VRAM, 0 new graphs)
// ============================================================================
struct B4SpecDepthStepInput {
    bool enabled = false;
    bool step_v4_active = false;
    int B = 0;
    const int32_t* slot_ids = nullptr;
    const int* slot_dk = nullptr;
    const bool* slot_v4_skip = nullptr;
    const int32_t* slot_stop_tok = nullptr;  // >= 0 marks persistent verify slot
    const float* last_draft_prob = nullptr;
    const bool* last_draft_prob_valid = nullptr;
    int max_slots = kB4TurboMaxSlots;
    float h_easy_nats = kB4SpecDepthDefaultHEasyNats;
    bool allow_with_persistent = false;
    // Wave-115 P1: threshold for persistent slots when allow_with_persistent (< 0 => h_easy_nats).
    float h_easy_persistent_nats = -1.0f;
    // Wave-134-D (default OFF): NoDraft EMA rescue + hysteresis (bit-identical when zeroed).
    bool nodraft_ema_rescue = false;
    const float* slot_ema_h = nullptr;        // [max_slots]
    const bool* slot_ema_valid = nullptr;      // [max_slots]
    float hysteresis_nats = 0.0f;
    const uint8_t* prev_easy = nullptr;        // [max_slots]
};

// Wave-115 P1: exact fail-closed reason of a B=4 SpecDepth step (telemetry precedence order).
enum class B4SpecDepthReject : uint8_t {
    None = 0,          // routed to Base 1x1 (all evaluated slots easy)
    Inactive = 1,      // disabled / V4 inactive / invalid input
    PersistentSlot = 2,// persistent stop-guarded slot present and NEFON_B4_SPECDEPTH_ALLOW_PERSISTENT=0
    NoDraft = 3,       // slot with dk<=0 or no fresh draft probability
    InvalidProb = 4,   // non-finite or <=0 draft probability
    HardSlot = 5,      // some slot's H_min above its threshold
    AllSkipped = 6,    // every slot is effort=none (V4 already skipped per-slot)
};
inline constexpr int kB4SpecDepthRejectCount = 7;
inline constexpr const char* kB4SpecDepthRejectStr[kB4SpecDepthRejectCount] = {
    "none", "inactive", "persistent_slot", "no_draft", "invalid_prob", "hard_slot", "all_skipped",
};

// Wave-115 P1: worst-slot H_min histogram (nats) for calibrating NEFON_B4_SPECDEPTH_H_EASY.
// Bucket i counts steps whose worst evaluated slot H_min <= kB4SpecDepthHistEdges[i]
// (and > edge[i-1]); the last bucket is > 1.0 nats. p0 >= exp(-edge).
inline constexpr int kB4SpecDepthHistBuckets = 8;
inline constexpr float kB4SpecDepthHistEdges[kB4SpecDepthHistBuckets - 1] = {
    0.05f, 0.10f, 0.15f, 0.20f, 0.30f, 0.50f, 1.00f,
};
[[nodiscard]] constexpr int b4_specdepth_h_bucket(float h) noexcept {
    if (!(h >= 0.0f)) return 0;
    for (int i = 0; i < kB4SpecDepthHistBuckets - 1; ++i) {
        if (h <= kB4SpecDepthHistEdges[i]) return i;
    }
    return kB4SpecDepthHistBuckets - 1;
}

struct B4SpecDepthDecision {
    bool route_base_1x1 = false;  // true => skip V4 m=2,3 on this verify step (reuses Base graph!)
    float max_slot_h_min = 0.0f;
    int evaluated_slots = 0;
    B4SpecDepthReject reject = B4SpecDepthReject::Inactive;  // Wave-115 P1
    int persistent_slots = 0;     // Wave-115 P1: persistent slots seen before the decision
};

inline B4SpecDepthDecision resolve_b4_specdepth_step(const B4SpecDepthStepInput& in) noexcept {
    B4SpecDepthDecision out{};
    if (!in.enabled || !in.step_v4_active || in.B <= 0 || in.B > in.max_slots ||
        !in.slot_ids || !in.slot_dk || !in.last_draft_prob || !in.last_draft_prob_valid ||
        !(in.h_easy_nats >= 0.0f) || !std::isfinite(in.h_easy_nats)) {
        return out;  // reject = Inactive
    }
    // Persistent threshold: never looser than h_easy (fail-closed on garbage).
    const float h_pers = (std::isfinite(in.h_easy_persistent_nats) && in.h_easy_persistent_nats >= 0.0f)
        ? std::min(in.h_easy_persistent_nats, in.h_easy_nats)
        : in.h_easy_nats;
    // Wave-134-D: hysteresis (default OFF).
    const float hyst = (std::isfinite(in.hysteresis_nats) && in.hysteresis_nats > 0.0f)
        ? std::min(in.hysteresis_nats, 0.25f) : 0.0f;

    float worst_h = 0.0f;
    int eval_cnt = 0;
    for (int b = 0; b < in.B; ++b) {
        const int slot = in.slot_ids[b];
        if (slot < 0 || slot >= in.max_slots) return out;
        if (in.slot_v4_skip && in.slot_v4_skip[slot]) {
            continue;  // effort=none slot does not require V4
        }
        const bool persistent = in.slot_stop_tok && in.slot_stop_tok[b] >= 0;
        if (persistent) {
            ++out.persistent_slots;
            if (!in.allow_with_persistent) {
                out.reject = B4SpecDepthReject::PersistentSlot;
                out.max_slot_h_min = worst_h;
                out.evaluated_slots = eval_cnt;
                return out;  // keep persistent verification slots at full V4 precision
            }
        }
        const bool was_easy = (hyst > 0.0f && in.prev_easy && in.prev_easy[slot] != 0u);
        const float base_thr = (persistent ? h_pers : in.h_easy_nats);
        const float thr = base_thr + (was_easy ? hyst : 0.0f);
        if (in.slot_dk[b] <= 0 || !in.last_draft_prob_valid[slot]) {
            // Wave-134-D: NoDraft EMA rescue (fail-closed).
            if (in.nodraft_ema_rescue && in.slot_ema_valid && in.slot_ema_h && in.slot_ema_valid[slot]) {
                const float ema_h = in.slot_ema_h[slot];
                if (std::isfinite(ema_h) && ema_h >= 0.0f && ema_h <= thr) {
                    if (ema_h > worst_h) worst_h = ema_h;
                    ++eval_cnt;
                    continue; // rescued NoDraft -> treat as Easy
                }
            }
            out.reject = B4SpecDepthReject::NoDraft;
            out.max_slot_h_min = worst_h;
            out.evaluated_slots = eval_cnt;
            return out;  // no fresh draft probability -> fail closed to full V4
        }
        const float p0 = in.last_draft_prob[slot];
        if (!std::isfinite(p0) || p0 <= 0.0f) {
            out.reject = B4SpecDepthReject::InvalidProb;
            out.max_slot_h_min = worst_h;
            out.evaluated_slots = eval_cnt;
            return out;
        }
        const float clamped = std::clamp(p0, 1e-7f, 1.0f);
        const float h_min = -std::log(clamped);
        if (h_min > worst_h) worst_h = h_min;
        ++eval_cnt;
        if (h_min > thr) {
            out.reject = B4SpecDepthReject::HardSlot;
            out.max_slot_h_min = worst_h;
            out.evaluated_slots = eval_cnt;
            return out;
        }
    }
    if (eval_cnt <= 0) {
        out.reject = B4SpecDepthReject::AllSkipped;
        return out;
    }
    out.route_base_1x1 = true;
    out.reject = B4SpecDepthReject::None;
    out.max_slot_h_min = worst_h;
    out.evaluated_slots = eval_cnt;
    return out;
}

// ============================================================================
// 4. draft_mtp_batch isolated-DIG MQA dispatch mode (kills 2-CTA serial wall)
// ============================================================================
enum class DraftMtpDigMqaDispatchMode : uint8_t {
    StandardBatched = 0,   // non-DIG or W > topk_cap: single batched M=n_act call, topk_cap
    DigBatchedDense = 1,   // DIG W <= topk_cap && !use_sparse_mqa: single batched M=n_act, eff_mqa_topk, plan.mqa_splits
    DigPerSlotSplitK = 2,  // DIG W <= topk_cap && use_sparse_mqa: per-slot M=1 with full single-row mqa_splits
};

struct DraftMtpDigMqaPlan {
    DraftMtpDigMqaDispatchMode mode = DraftMtpDigMqaDispatchMode::StandardBatched;
    int mqa_splits = 1;
    int topk_arg = 0;
};

[[nodiscard]] constexpr DraftMtpDigMqaPlan resolve_draft_mtp_dig_mqa_dispatch(
    bool iso_dig_active,
    int mtp_slot_cap_eff,
    int topk_cap,
    int eff_mqa_topk,
    bool use_sparse_mqa,
    int batch_mqa_splits,
    int single_row_mqa_splits) noexcept
{
    const int safe_batch_splits = (batch_mqa_splits > 0) ? batch_mqa_splits : 1;
    const int safe_single_splits = (single_row_mqa_splits > 0) ? single_row_mqa_splits : 1;
    if (iso_dig_active && mtp_slot_cap_eff <= topk_cap) {
        if (!use_sparse_mqa) {
            return {DraftMtpDigMqaDispatchMode::DigBatchedDense, safe_batch_splits, eff_mqa_topk};
        }
        return {DraftMtpDigMqaDispatchMode::DigPerSlotSplitK, safe_single_splits, eff_mqa_topk};
    }
    return {DraftMtpDigMqaDispatchMode::StandardBatched, safe_batch_splits, topk_cap};
}

// ============================================================================
// 5. Parallel (H_V, B) GDP-H3 & B=4 V4 READ_ONLY_GHOST eligibility
// ============================================================================
struct B4GdpParallelPlan {
    bool use_parallel = false;
    bool use_v4_ro_ghost = false;
    bool save_v4_pre_state = false;
    bool save_v4_m0_delta = false;
};

[[nodiscard]] constexpr B4GdpParallelPlan resolve_b4_gdp_parallel_plan(
    bool parallel_enabled,
    bool ro_ghost_enabled,
    int B,
    int M,
    bool gdp_use_v4_m2_lane,
    bool is_v4_pair_m1,
    bool has_v4_pre_buffers,
    bool has_v4_m0_delta_buf,
    int v4_m0_delta_max_drafts,
    bool has_batch_delta,
    bool compact_enabled = false) noexcept
{
    B4GdpParallelPlan p{};
    // Wave-136-A: mixed compaction can produce M_hard < B (some slots empty, row_off
    // selects the active rows). The batch-parallel kernel handles n_rows==0 slots and
    // arbitrary row_off layouts, so relax the M<B guard when compact mode is opted in.
    const int min_m = compact_enabled ? 1 : B;
    if (!parallel_enabled || B < 1 || B > kB4TurboMaxSlots || M < min_m || M > kB4TurboMaxM) {
        return p;
    }
    p.use_parallel = true;
    const bool m0_delta_ready = !has_batch_delta || (has_v4_m0_delta_buf && v4_m0_delta_max_drafts >= B);
    const bool ghost_ready = ro_ghost_enabled && has_v4_pre_buffers && m0_delta_ready;
    if (gdp_use_v4_m2_lane) {
        p.use_v4_ro_ghost = ghost_ready;
    } else if (is_v4_pair_m1 && ghost_ready) {
        p.save_v4_pre_state = true;
        p.save_v4_m0_delta = has_batch_delta && has_v4_m0_delta_buf && (v4_m0_delta_max_drafts >= B);
    }
    return p;
}

// ============================================================================
// 6. Wave-112 Track A: B=4 450+ agg tok/s & 100K HOT decode regression fixes
// ============================================================================
inline constexpr int kDefaultMacroR2TopkReuseMinPos = 8192;
inline constexpr int kDefaultSpecDepthLongCtxNoM1Pos = 32768;

inline int parse_env_int_clamped(const char* name, int default_val, int lo, int hi) noexcept {
    const char* s = hf::env::get(name);
    if (!s || s[0] == '\0') return default_val;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s) return default_val;
    if (v < static_cast<long>(lo)) return lo;
    if (v > static_cast<long>(hi)) return hi;
    return static_cast<int>(v);
}

inline bool cg_ass_force_full_vram_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_CG_ASS_FORCE_FULL_VRAM", false);
    return enabled;
}

inline int v4_macro_r2_topk_reuse_min_pos() noexcept {
    static const int val = parse_env_int_clamped(
        "NEFON_V4_MACRO_R2_TOPK_REUSE_MIN_POS", kDefaultMacroR2TopkReuseMinPos, 0, 8388608);
    return val;
}

inline int specdepth_longctx_no_m1_pos() noexcept {
    static const int val = parse_env_int_clamped(
        "NEFON_SPECDEPTH_LONGCTX_NO_M1_POS", kDefaultSpecDepthLongCtxNoM1Pos, 0, 8388608);
    return val;
}

// P0 #1 (cg_ass full-VRAM bypass): on full-VRAM EXL3 B=4 batches, PCIe miss savings are 0.00 ms
// while cg_ass still executes all M rows, discards ~21% of valid drafts, and blocks
// fused_router_plan_dispatched across all 28 MoE layers. Bypass unless explicitly forced.
[[nodiscard]] constexpr bool resolve_cg_ass_full_vram_active(
    bool cg_ass_enable,
    bool has_buffers,
    int total_drafts,
    bool b4_studio_turbo,
    bool full_vram_exl3,
    bool force_full_vram) noexcept
{
    if (!cg_ass_enable || !has_buffers || total_drafts <= 0) return false;
    if (b4_studio_turbo && full_vram_exl3 && !force_full_vram) return false;
    return true;
}

// P0 #1 (homogeneous B=4 LoRA cohort guard): when all slots in a decode or CoW prefill batch
// share the exact same adapter name, keep that adapter bound across [THINK]/answer phases
// (GPU per-row lora_phase already zeros [THINK] deltas without stream sync or graph recapture!).
[[nodiscard]] inline bool b4_cohort_is_homogeneous_adapter(
    const std::string_view* adapters, int n) noexcept
{
    if (!adapters || n <= 0) return true;
    const std::string_view first = adapters[0];
    for (int i = 1; i < n; ++i) {
        if (adapters[i] != first) return false;
    }
    return true;
}

// P0 #1 (slab_mode B=4 DSA indexer slot run coalescing):
// Groups contiguous rows belonging to the SAME disjoint slot with identical hist11 regime and
// strictly sequential row_last_pos[r] == row_last_pos[r0] + (r - r0) into multi-row runs
// (collapsing 12..16 serial M=1 scans -> 4 M_slot=3/4 fast-VRAM scans per DSA layer).
struct B4SlabIdxRun {
    int start = 0;
    int count = 0;
    int slot_phys_base = 0;
    bool hist11 = false;
};

[[nodiscard]] inline int plan_b4_slab_indexer_runs(
    const int32_t* slot_phys_base,
    const int32_t* row_lens,
    const int32_t* row_last_pos,
    int M,
    int max_run_len,
    B4SlabIdxRun* out_runs,
    int out_cap) noexcept
{
    if (!slot_phys_base || !row_lens || !row_last_pos || !out_runs || M <= 0 || out_cap <= 0) {
        return 0;
    }
    const int run_cap = std::clamp(max_run_len, 1, 8);
    int n_runs = 0;
    for (int r = 0; r < M && n_runs < out_cap; ) {
        const int base = slot_phys_base[r];
        const bool h11 = (row_lens[r] >= 2048);
        const int p0 = row_last_pos[r];
        int len = 1;
        while (r + len < M && len < run_cap) {
            if (slot_phys_base[r + len] != base) break;
            if ((row_lens[r + len] >= 2048) != h11) break;
            if (row_last_pos[r + len] != p0 + len) break;
            ++len;
        }
        out_runs[n_runs++] = B4SlabIdxRun{r, len, base, h11};
        r += len;
    }
    return n_runs;
}

// P0 #3 (Bug 3-B): Pass-1 verify graph skips nemochonk_verify_commit_kernel when
// (step_v4_macro_r2 && v_greedy_commit) so commit runs once on halt or in Pass 2.
// Therefore emit_ingraph_step0_mtp_tail MUST NOT run in Pass 1 for greedy Macro-r=2
// (otherwise it reads stale d_last_trunk_hidden_ from the prior round AND blocks defer_p1_mtp).
[[nodiscard]] constexpr bool should_disable_ingraph_step0_for_macro_greedy(
    bool skip_p1_commit_for_macro,
    bool step_v4_macro_r2,
    bool v_greedy_commit,
    bool v_greedy_commit_wy,
    bool v_sampled_commit_any) noexcept
{
    return skip_p1_commit_for_macro ||
           (step_v4_macro_r2 && v_greedy_commit && !v_greedy_commit_wy && !v_sampled_commit_any);
}

// P0 #3 (Bug 3-C): Extend Pass-2 Macro-r=2 DSA top-K reuse to XTX HOT VRAM contexts
// (cur_pos >= min_pos, default 8192) while preserving exact legacy spilled >hot_vram reuse.
[[nodiscard]] constexpr bool resolve_macro_r2_topk_reuse_hot(
    bool env_topk_reuse,
    bool macro_rtr_ro_active,
    bool has_topk_bufs,
    int cur_pos,
    int hot_vram_tokens,
    bool hot_vram_spilled,
    int M,
    int cap_m,
    int min_hot_pos) noexcept
{
    if (!env_topk_reuse || !macro_rtr_ro_active || !has_topk_bufs || M < 1 || M > cap_m) {
        return false;
    }
    const bool spilled_reuse =
        hot_vram_spilled || (hot_vram_tokens > 0 && cur_pos > hot_vram_tokens);
    if (spilled_reuse) return true;
    return (min_hot_pos > 0) && (cur_pos >= min_hot_pos);
}

// P0 #3 (Bug 3-D): At long context (pos >= min_pos, default 32768), scanning 8x 100K INT4
// indexer keys costs nearly identical bandwidth at M=1 vs M=4, so collapsing Hard_3x2_M1
// (eff_dk = 0) destroys tok/round by ~3x and forces cold M=1 graph captures. Upgrade
// Hard_3x2_M1 -> Hard_3x2_M4 cleanly while keeping full 3x2 V4 verification depth!
template <typename DecisionT>
[[nodiscard]] inline DecisionT adjust_specdepth_for_longctx(
    DecisionT dec,
    int pos,
    int orig_dk,
    int hard_r_macro,
    int min_pos) noexcept
{
    using RouteT = decltype(dec.route);
    if (!dec.applied || min_pos <= 0 || pos < min_pos || orig_dk <= 0) {
        return dec;
    }
    if (dec.route == RouteT::Hard_3x2_M1) {
        dec.route = RouteT::Hard_3x2_M4;
        dec.eff_dk = orig_dk;
        dec.r_macro_override = (hard_r_macro >= 2) ? 2 : 1;
        dec.evict_v4_tier_override = (dec.r_macro_override >= 2) ? 2 : 1;
    }
    return dec;
}

// Wave-115 P0 #1: optional long-context SpecDepth bypass. W109 (162.7 tok/s @ 114K-125K HOT)
// ran with NO SpecDepth policy; W114 enables the short-context-calibrated policy at every pos.
// NEFON_SPECDEPTH_LONGCTX_BYPASS_POS > 0 restores the exact W109 routing (sd_dec.applied=false,
// base V4 depth, unclamped dk) for rounds at pos >= threshold while keeping SpecDepth below it.
// Default 0 = OFF (bit-identical to W114).
inline int specdepth_longctx_bypass_pos() noexcept {
    static const int val = parse_env_int_clamped("NEFON_SPECDEPTH_LONGCTX_BYPASS_POS", 0, 0, 8388608);
    return val;
}
[[nodiscard]] constexpr bool specdepth_longctx_bypass(int pos, int bypass_pos) noexcept {
    return bypass_pos > 0 && pos >= bypass_pos;
}
static_assert(!specdepth_longctx_bypass(200000, 0), "default OFF");
static_assert(!specdepth_longctx_bypass(65535, 65536));
static_assert(specdepth_longctx_bypass(104206, 65536), "104K HOT round bypasses SpecDepth");
inline std::atomic<uint64_t>& specdepth_longctx_bypass_rounds() noexcept {
    static std::atomic<uint64_t> n{0};
    return n;
}

// P0 #4 + NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1 bonus safety:
// Decides whether an idle B=4 cohort under engine lease should re-arm Hot-VRAM, stay on
// disjoint 2-MiB spilled host partitions (32K..262K Pi agents), or fail closed to retry_solo.
enum class B4CohortHotVramAction : uint8_t {
    ReadyAsIs = 0,          // slab_mode OR Hot-VRAM already active OR 32K..262K spilled host partition ready
    RearmHotVram = 1,       // Hot-VRAM spilled, all cohort prompts <= slot_hot_vram_cap -> re-arm for fast graphs
    FailClosedRetrySolo = 2 // Neither Hot-VRAM nor 2-MiB spilled host partition can serve cohort (NEVER throw 500!)
};

[[nodiscard]] constexpr B4CohortHotVramAction resolve_b4_cohort_hot_vram_action(
    bool batch_slab_mode,
    bool hot_vram_configured,
    bool hot_vram_active,
    bool batch_disjoint_ready,
    size_t max_needed_tokens,
    int slot_hot_vram_cap) noexcept
{
    if (batch_slab_mode) return B4CohortHotVramAction::ReadyAsIs;
    if (hot_vram_configured && !hot_vram_active && slot_hot_vram_cap >= 2 &&
        max_needed_tokens <= static_cast<size_t>(slot_hot_vram_cap)) {
        return B4CohortHotVramAction::RearmHotVram;
    }
    if (batch_disjoint_ready) return B4CohortHotVramAction::ReadyAsIs;
    return B4CohortHotVramAction::FailClosedRetrySolo;
}

// P0 #4 + Unlock bonus safety: forward_batch_verify MUST NOT capture/replay Hot-VRAM HIP
// graphs while spilled to host 2-MiB partitions or offloading DSA to Pro VII B=4 multi-slot.
[[nodiscard]] constexpr bool resolve_b4_verify_graph_tier_safe(
    bool w49a_spilled_host_active,
    bool pro7_b4_step_wants_remote) noexcept
{
    return !w49a_spilled_host_active && !pro7_b4_step_wants_remote;
}

}  // namespace hf::nemochonk::w111
