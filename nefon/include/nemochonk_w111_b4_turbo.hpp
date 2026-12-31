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

inline bool b4_specdepth_enabled() noexcept {
    static const bool enabled = parse_env_bool_default("NEFON_B4_SPECDEPTH", false);
    return enabled;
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
    return kB4SpecDepthDefaultHEasyNats;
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
    if (in.req_adapter.empty() || in.mixed_resident_lora) {
        return {true, false, ""};
    }
    const bool matches_gpu =
        (in.req_adapter == in.cur_gpu_adapter) &&
        (in.req_phase_override < 0 || in.req_phase_override == in.cur_gpu_phase);
    if (matches_gpu) {
        if (in.cohort_locked && !in.cohort_stack_id.empty() && in.cohort_stack_id != in.req_stack_id) {
            return {false, false, "divergent_lora_stack"};
        }
        return {true, false, ""};
    }
    // Request wants a different adapter than what is currently active on GPU.
    // Permit a 0 us hot-pool pointer swap ONLY when:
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
};

struct B4SpecDepthDecision {
    bool route_base_1x1 = false;  // true => skip V4 m=2,3 on this verify step (reuses Base graph!)
    float max_slot_h_min = 0.0f;
    int evaluated_slots = 0;
};

inline B4SpecDepthDecision resolve_b4_specdepth_step(const B4SpecDepthStepInput& in) noexcept {
    B4SpecDepthDecision out{};
    if (!in.enabled || !in.step_v4_active || in.B <= 0 || in.B > in.max_slots ||
        !in.slot_ids || !in.slot_dk || !in.last_draft_prob || !in.last_draft_prob_valid ||
        !(in.h_easy_nats >= 0.0f) || !std::isfinite(in.h_easy_nats)) {
        return out;
    }

    float worst_h = 0.0f;
    int eval_cnt = 0;
    for (int b = 0; b < in.B; ++b) {
        const int slot = in.slot_ids[b];
        if (slot < 0 || slot >= in.max_slots) return out;
        if (in.slot_v4_skip && in.slot_v4_skip[slot]) {
            continue;  // effort=none slot does not require V4
        }
        if (!in.allow_with_persistent && in.slot_stop_tok && in.slot_stop_tok[b] >= 0) {
            return out;  // keep persistent verification slots at full V4 precision
        }
        if (in.slot_dk[b] <= 0 || !in.last_draft_prob_valid[slot]) {
            return out;  // no fresh draft probability -> fail closed to full V4
        }
        const float p0 = in.last_draft_prob[slot];
        if (!std::isfinite(p0) || p0 <= 0.0f) {
            return out;
        }
        const float clamped = std::clamp(p0, 1e-7f, 1.0f);
        const float h_min = -std::log(clamped);
        if (h_min > worst_h) worst_h = h_min;
        ++eval_cnt;
        if (h_min > in.h_easy_nats) {
            out.max_slot_h_min = worst_h;
            out.evaluated_slots = eval_cnt;
            return out;
        }
    }
    if (eval_cnt <= 0) return out;
    out.route_base_1x1 = true;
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
    bool has_batch_delta) noexcept
{
    B4GdpParallelPlan p{};
    if (!parallel_enabled || B < 1 || B > kB4TurboMaxSlots || M < B || M > kB4TurboMaxM) {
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

}  // namespace hf::nemochonk::w111
