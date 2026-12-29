#pragma once

#include <cstdint>

namespace hf {
namespace nemochonk {
namespace ingraph_step0 {

// Pure C++20 decision and validation logic for Wave-82 Patch 07a:
// In-Graph Step-0 MTP Completion (`NEFON_MTP_INGRAPH_STEP0`, default 0).
//
// Zero-dependency header shared between nemochonk_engine.cu and CPU unit tests
// so every eligibility guard, position computation, latch check, and consume
// key check is tested directly against the production implementation.

struct EligibilityInput {
    bool enabled = false;
    bool v_mtp_spec = false;
    bool has_ingraph_commit = false;      // v_greedy_commit || v_greedy_commit_wy || v_sampled_commit_wy
    bool v4_active = false;
    bool skip_p1_commit_for_macro = false;
    int  M = 0;                           // K + 1; requires M >= 3 (K >= 2)
    bool dfly21_active = false;
    bool nanospec_valid = false;
    int  mtp_window_tokens = 0;
    bool tok_emb_wide = false;
    bool has_dev_emb = false;
    bool has_turbo_v3_ctrl = false;
    bool mtp_moe_graph_ok = true;
    bool sampled_dice_ok = true;          // false if sampled DICE without DH16 or missing row seeds
    int  past_len = 0;
    int  max_seq_len = 0;
    int  regime_at_min_acc = -1;          // regime_for_pos(past_len)
    int  regime_at_max_acc = -1;          // regime_for_pos(past_len + M - 1)
    bool edm_active = false;
    bool audit_enabled = false;
    bool dig_active = false;
    bool has_mtp_idx_pos = false;
    bool aql_bridge_ok = true;            // !aql_bridge_bound_ || ptr_in_aql_bridge(d_turbo_v3_ctrl_)
    bool dice_coupled_seed_active = false;// Wave-82 P0: round t+1 seed S_{t+1} is drawn after round t verify
    bool dice_next_seed_staged = false;   // Wave-84 TB: true iff S_{t+1} is pre-staged in d_sample_row_seeds_[M]
    bool dsa_str_active = false;          // Wave-82 P07b: Step-0 needs TRACK_STR_TOP8 in draft_mtp
    bool allow_v4 = false;                // Wave-83 Track 2: opt-in when NEFON_V4_SAMPLED_INGRAPH_COMMIT=1
    bool v4_dh_active = false;            // Wave-83 Track 2: fail closed if V4 DH delta runs in draft_mtp
};

inline constexpr bool eligible(const EligibilityInput& in) noexcept {
    if (!in.enabled || !in.v_mtp_spec || !in.has_ingraph_commit) return false;
    if ((in.v4_active && !in.allow_v4) || (in.v4_active && in.v4_dh_active) || in.skip_p1_commit_for_macro) return false;
    if (in.M < 3) return false; // Clean fallback when K = M - 1 <= 1
    if (in.dfly21_active || in.nanospec_valid || in.mtp_window_tokens > 0) return false;
    if (in.tok_emb_wide || !in.has_dev_emb || !in.has_turbo_v3_ctrl) return false;
    if (!in.mtp_moe_graph_ok || !in.sampled_dice_ok) return false;
    if ((in.dice_coupled_seed_active && !in.dice_next_seed_staged) || in.dsa_str_active) return false;
    if (!in.aql_bridge_ok || in.edm_active || in.audit_enabled) return false;
    if (in.dig_active && !in.has_mtp_idx_pos) return false;
    const int K = in.M - 1;
    if (in.past_len < 0 || in.max_seq_len <= 0) return false;
    if (static_cast<int64_t>(in.past_len) + static_cast<int64_t>(K) >= static_cast<int64_t>(in.max_seq_len)) {
        return false;
    }
    if (in.regime_at_min_acc < 0 || in.regime_at_min_acc != in.regime_at_max_acc) {
        return false;
    }
    return true;
}

inline constexpr int32_t clamp_token_id(int32_t tok, int32_t vocab_size) noexcept {
    return (tok < 0 || tok >= vocab_size) ? 0 : tok;
}

inline constexpr int32_t kStep0Sentinel = 1;

struct PreparedStep0 {
    int32_t tok_in = 0;
    int32_t kv_pos = -1;
    int32_t stop_flag = 1;
    int32_t n_acc = 0;
    int32_t sentinel = 0;
};

// Exact host mirror of nemochonk_prepare_ingraph_step0_kernel.
inline constexpr PreparedStep0 prepare_step0_host(
    const int32_t* d_argmax,
    const int32_t* d_sample_tokens,
    const int32_t* d_toks,
    const int32_t* d_wy_accept_count,
    int32_t past_len,
    int K,
    int32_t vocab_size,
    int32_t max_seq_len,
    const int32_t* d_sample_accepted = nullptr) noexcept
{
    PreparedStep0 out{};
    int n_acc = 0;
    if (d_wy_accept_count != nullptr) {
        n_acc = d_wy_accept_count[0] - 1;
        if (n_acc < 0) n_acc = 0;
        if (n_acc > K) n_acc = K;
    } else if (d_sample_accepted != nullptr) {
        while (n_acc < K && d_sample_accepted[n_acc] != 0) {
            ++n_acc;
        }
    } else if (d_argmax != nullptr && d_toks != nullptr) {
        while (n_acc < K && d_argmax[n_acc] == d_toks[1 + n_acc]) {
            ++n_acc;
        }
    }
    const int64_t kv_pos64 = static_cast<int64_t>(past_len) + static_cast<int64_t>(n_acc);
    if (kv_pos64 < 0 || kv_pos64 >= static_cast<int64_t>(max_seq_len)) {
        out.stop_flag = 1;
        out.n_acc = n_acc;
        out.sentinel = 0;
        return out;
    }
    const int32_t raw_tok = (d_sample_tokens != nullptr)
        ? d_sample_tokens[n_acc]
        : (d_argmax != nullptr ? d_argmax[n_acc] : 0);
    out.tok_in = clamp_token_id(raw_tok, vocab_size);
    out.kv_pos = static_cast<int32_t>(kv_pos64);
    out.stop_flag = 0;
    out.n_acc = n_acc;
    out.sentinel = kStep0Sentinel;
    return out;
}

struct LatchCheckInput {
    bool    last_verify_ingraph_step0 = false;
    int32_t ctrl_tok_in = -1;
    int32_t ctrl_kv_pos = -1;
    int32_t ctrl_stop_flag = 1;
    int32_t ctrl_n_acc = -1;
    int32_t ctrl_sentinel = 0;
    int32_t expected_n_acc = -1;
    int32_t expected_next_tok = -1;
    int32_t expected_kv_pos = -1;
    int32_t vocab_size = 0;
};

inline constexpr bool can_latch(const LatchCheckInput& in) noexcept {
    if (!in.last_verify_ingraph_step0) return false;
    if (in.ctrl_sentinel != kStep0Sentinel || in.ctrl_stop_flag != 0) return false;
    if (in.expected_n_acc < 0 || in.ctrl_n_acc != in.expected_n_acc) return false;
    if (in.expected_kv_pos < 0 || in.ctrl_kv_pos != in.expected_kv_pos) return false;
    if (in.ctrl_tok_in != clamp_token_id(in.expected_next_tok, in.vocab_size)) return false;
    return true;
}

struct ConsumeKey {
    bool    enabled = false;
    bool    valid = false;
    int64_t tok_in = -1;
    int32_t kv_pos = -1;
    int     lora_variant = -1;
    bool    use_sl = false;
    int     sl_refreshes = -1;
    bool    dice_16k = false;
    float   dice_temp = 0.0f;
    float   dice_min_p = 0.0f;
    bool    dice_dh16_fix = false;
    uint64_t dice_seed = 0;
    bool    mask_reserved = false;
    int32_t banned_tok = -1;
    int32_t banned_tok2 = -1;
    float   nowait_strength = 0.0f;       // Wave-83 Track 2: DH16 nowait bias delta in effect (0.0f outside [THINK])
};

inline constexpr bool can_consume(const ConsumeKey& latched, const ConsumeKey& cur, int max_k) noexcept {
    if (!cur.enabled || !latched.valid || max_k < 1) return false;
    if (latched.tok_in != cur.tok_in || latched.kv_pos != cur.kv_pos) return false;
    if (latched.lora_variant != cur.lora_variant) return false;
    if (latched.use_sl != cur.use_sl || latched.sl_refreshes != cur.sl_refreshes) return false;
    if (latched.nowait_strength != cur.nowait_strength) return false;
    if (latched.dice_16k != cur.dice_16k) return false;
    if (cur.dice_16k) {
        if (latched.dice_temp != cur.dice_temp || latched.dice_seed != cur.dice_seed) return false;
        if (latched.dice_min_p != cur.dice_min_p || latched.dice_dh16_fix != cur.dice_dh16_fix) return false;
        if (latched.mask_reserved != cur.mask_reserved) return false;
        if (latched.banned_tok != cur.banned_tok || latched.banned_tok2 != cur.banned_tok2) return false;
    }
    return true;
}

} // namespace ingraph_step0
} // namespace nemochonk
} // namespace hf
