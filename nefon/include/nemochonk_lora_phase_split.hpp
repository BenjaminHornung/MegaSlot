#pragma once

// ============================================================================
// Wave-106 Track 4: isolate a single trailing [/INST] token on :answer cassettes
// when effort=none (lora_expect_think=false) so it does not flip
// lora_batch_active_=true for an entire 2048/4096/8192-row prefill chunk.
//
// Exactness invariant:
//   Mirrors NemoChonkEngine::stage_runtime_lora_think_flags() branch-for-branch.
//   Only splits when:
//     - gate_mask == (1u << 2) (LoRAPhaseGate::AnswerOnly)
//     - no slot0/slot1 always-on LoRA is active
//     - chat markers (inst_open_id >= 0 && inst_close_id >= 0) exist
//     - lora_expect_think == false (effort=none)
//     - tokens[m - 1] == inst_close_id and peek_next_tok != think_open_id
//     - NO token in tokens[0 .. m - 2] produces phase >= 2u
//     - split_m (largest align-multiple strictly < m) >= min_prefix_rows
//   Default align = 16 matches gdp_wy_wmma::kChunkC and bt32's M%16==0 guard so
//   the clean prefix keeps fused GDP 4-out, 2B QKV, and idx_cache eligibility.
//   Every token's phase ph[i] and final lora_phase_state_ remain 100% identical
//   to an unsplit scan across chunk boundaries and prefix-cache snapshots.
// ============================================================================

#include <cstdint>

namespace hf::nemochonk::lora_phase_split {

struct Plan {
    int split_m = 0;
    bool did_split = false;
};

struct Input {
    bool enabled = false;
    bool has_runtime_lora = false;
    int active_runtime_lora_idx = 0;
    bool has_slot0_eff = false;
    bool has_slot1_eff = false;
    uint8_t gate_mask = 0u;
    bool lora_expect_think = false;
    uint8_t initial_phase_state = 2u;
    int64_t inst_open_id = -1;
    int64_t inst_close_id = -1;
    int64_t think_open_id = -1;
    int64_t think_close_id = -1;
    int64_t phase_eos_id = -1;
    int64_t tool_calls_id = -1;
    bool lora_answer_skip_tool_calls = true;
    int row_think_cap = 0;
    const int64_t* tokens = nullptr;
    int m = 0;
    int64_t peek_next_tok = -1;
    int align = 16;
    int min_prefix_rows = 256;
};

inline constexpr uint8_t step_phase(
    uint8_t ph, int64_t tid, int64_t next_t,
    bool has_chat_markers, bool lora_expect_think,
    int64_t inst_open_id, int64_t inst_close_id,
    int64_t think_open_id, int64_t think_close_id,
    int64_t phase_eos_id,
    int64_t tool_calls_id = -1,
    bool lora_answer_skip_tool_calls = false) noexcept
{
    if (think_open_id >= 0 && tid == think_open_id) {
        return 1u;
    }
    if (think_close_id >= 0 && tid == think_close_id) {
        return 2u;
    }
    if (lora_answer_skip_tool_calls && tool_calls_id >= 0 && tid == tool_calls_id) {
        return 0u;
    }
    if (has_chat_markers) {
        if (tid == inst_open_id || (phase_eos_id >= 0 && tid == phase_eos_id)) {
            return 0u;
        }
        if (tid == inst_close_id) {
            const bool next_is_think =
                lora_expect_think || (think_open_id >= 0 && next_t == think_open_id);
            return next_is_think ? 0u : 2u;
        }
    }
    return ph;
}

inline Plan plan_trailing_inst_close_split(const Input& in) noexcept {
    const Plan keep{in.m, false};
    if (!in.enabled || !in.tokens || in.m < 2) return keep;
    if (!in.has_runtime_lora || in.active_runtime_lora_idx == 0) return keep;
    if (in.has_slot0_eff || in.has_slot1_eff) return keep;
    if (in.gate_mask != static_cast<uint8_t>(1u << 2)) return keep;
    if (in.lora_expect_think) return keep;
    if (in.inst_open_id < 0 || in.inst_close_id < 0) return keep;
    if (in.row_think_cap > 0 && in.m > in.row_think_cap) return keep;
    if (in.align <= 0 || in.min_prefix_rows < 1) return keep;

    const int last_idx = in.m - 1;
    if (in.tokens[last_idx] != in.inst_close_id) return keep;
    if (in.think_open_id >= 0 && in.peek_next_tok == in.think_open_id) return keep;

    const int split_m = (in.align > 1)
        ? ((last_idx / in.align) * in.align)
        : last_idx;
    if (split_m < in.min_prefix_rows || split_m >= in.m) return keep;

    uint8_t ph = in.initial_phase_state;
    for (int i = 0; i < last_idx; ++i) {
        ph = step_phase(
            ph, in.tokens[i], in.tokens[i + 1],
            /*has_chat_markers=*/true, in.lora_expect_think,
            in.inst_open_id, in.inst_close_id,
            in.think_open_id, in.think_close_id,
            in.phase_eos_id,
            in.tool_calls_id, in.lora_answer_skip_tool_calls);
        if (ph >= 2u) return keep;
    }

    const uint8_t last_ph = step_phase(
        ph, in.tokens[last_idx], in.peek_next_tok,
        /*has_chat_markers=*/true, in.lora_expect_think,
        in.inst_open_id, in.inst_close_id,
        in.think_open_id, in.think_close_id,
        in.phase_eos_id,
        in.tool_calls_id, in.lora_answer_skip_tool_calls);
    if (last_ph < 2u) return keep;

    return {split_m, true};
}

} // namespace hf::nemochonk::lora_phase_split
