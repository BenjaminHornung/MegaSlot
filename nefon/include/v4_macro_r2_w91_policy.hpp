#pragma once
// ============================================================================
// Wave-91 T2: Pure C++20 Policy, Graph Cache Key & Safety Helpers for V4 3x2 rtr_ro
//
// Zero GPU/HIP dependencies so CPU/ASan unit tests execute the exact production
// predicates and cache-key equality logic directly.
// ============================================================================
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf::v4_macro_r2_w91 {

struct EffortMacroPolicy {
    bool allow_macro;
    float macro_tau;
};

inline float clamp_effort_macro_tau(float tau) noexcept {
    if (!std::isfinite(tau) || tau < -1.0f) return -1.0f;
    return tau > 1.0f ? 1.0f : tau;
}

// V4EffortTier ordinals, independent of the device adapter header.
inline EffortMacroPolicy resolve_effort_macro_policy(
    int tier, bool policy_set, float base_tau, bool enable_high,
    float tau_high, float tau_max, float tau_persistent) noexcept
{
    if (!policy_set) return {true, base_tau};
    float tau;
    switch (tier) {
        case 3: // High
            if (!enable_high) return {false, 0.0f};
            tau = tau_high;
            break;
        case 4: tau = tau_max; break;
        case 5: tau = tau_persistent; break;
        default: return {false, 0.0f};
    }
    tau = clamp_effort_macro_tau(tau);
    return {true, tau >= 0.0f ? tau : base_tau};
}

constexpr bool should_bypass_leapstep_in_pass1(
    bool step_v4_macro_r2, float step_v4_macro_tau, bool v_macro_zlh_halt_step) noexcept
{
    return step_v4_macro_r2 && (step_v4_macro_tau == 0.0f || v_macro_zlh_halt_step);
}

// Exact cache key for verify_macro_r2_graph_cache_ (P1-1 bugfix).
// Includes the 4 previously omitted fields:
//   dynamic_pos_topk, dynamic_k_min, stride_is_refresh, stride_r_base
struct VerifyMacroR2GraphKey {
    int regime = 0;
    int32_t banned_tok = -2;
    int32_t banned_tok2 = -2;
    bool dev_emb = false;
    int lora_variant = 0;
    bool skip_argmax = false;
    bool dynamic_pos_topk = false;
    int dynamic_k_min = 0;
    bool stride_is_refresh = false;
    int stride_r_base = 0;
    bool v4_active = false;
    int v4_k_micro = 1;
    float v4_gate_tau = -1.0f;
    int dual_zone_hot_rows = 0;
    bool sid64_active = false;
    bool macro_r2_topk_reuse = false;
    bool macro_tau_positive = false;

    constexpr bool operator==(const VerifyMacroR2GraphKey& o) const noexcept {
        return regime == o.regime &&
               banned_tok == o.banned_tok &&
               banned_tok2 == o.banned_tok2 &&
               dev_emb == o.dev_emb &&
               lora_variant == o.lora_variant &&
               skip_argmax == o.skip_argmax &&
               dynamic_pos_topk == o.dynamic_pos_topk &&
               dynamic_k_min == o.dynamic_k_min &&
               stride_is_refresh == o.stride_is_refresh &&
               stride_r_base == o.stride_r_base &&
               v4_active == o.v4_active &&
               v4_k_micro == o.v4_k_micro &&
               v4_gate_tau == o.v4_gate_tau &&
               dual_zone_hot_rows == o.dual_zone_hot_rows &&
               sid64_active == o.sid64_active &&
               macro_r2_topk_reuse == o.macro_r2_topk_reuse &&
               macro_tau_positive == o.macro_tau_positive;
    }
    constexpr bool operator!=(const VerifyMacroR2GraphKey& o) const noexcept {
        return !(*this == o);
    }
};

// Wave-96: opt-in V4 3x2 Macro Pass-2 reuse of Pass-1 per-layer TopK (skips 2nd cold PCIe IdxK scan).
constexpr bool should_reuse_macro_r2_topk(
    bool flag_enabled,
    bool macro_r2_active,
    bool has_buffers,
    int cur_pos,
    int hot_vram_tokens,
    bool spilled,
    int M,
    int cap_m) noexcept
{
    if (!flag_enabled || !macro_r2_active || !has_buffers) return false;
    if (M < 1 || M > cap_m) return false;
    return spilled || (cur_pos > hot_vram_tokens);
}

// P1-3: Dead Pass-1 lm_head/argmax/vh-copy skip & duplicate Pass-1 MTP deferral policy.
// Active only when NEFON_V4_MACRO_R2_W91_OPT=1 (strictly default 0).
struct P1MacroSkipInput {
    bool w91_opt = false;
    bool step_v4_macro_r2 = false;
    float macro_tau = 0.0f;
    bool return_logits = false;
    bool caller_needs_logits = false;
    bool dfly21_active = false;
    bool dola_active = false;
    bool sampled_commit_any = false;
    bool rwf_verify_active = false;
    bool audit_enabled = false;
    bool v_mtp_spec = false;
    bool greedy_commit_wy = false;
    bool ingraph_step0 = false;
};

struct P1MacroSkipDecision {
    // True when TAU == 0.0 unconditionally escalates to r=2 and no side-channel reads Pass-1 logits/argmax/vh.
    bool skip_p1_lmhead = false;
    // True when TAU > 0.0 and Pass-1 MTP prep+linear+KV can be deferred so it runs exactly once
    // (either inside r=2 when run_r2_now==true, or right before commit when run_r2_now==false).
    bool defer_p1_mtp = false;
};

constexpr P1MacroSkipDecision resolve_p1_macro_skip(const P1MacroSkipInput& in) noexcept {
    P1MacroSkipDecision out{};
    if (!in.w91_opt || !in.step_v4_macro_r2) return out;
    if (in.macro_tau == 0.0f) {
        out.skip_p1_lmhead =
            !in.return_logits &&
            !in.caller_needs_logits &&
            !in.dfly21_active &&
            !in.dola_active &&
            !in.sampled_commit_any &&
            !in.rwf_verify_active &&
            !in.audit_enabled;
    } else if (in.macro_tau > 0.0f) {
        out.defer_p1_mtp =
            in.v_mtp_spec &&
            !in.greedy_commit_wy &&
            !in.sampled_commit_any &&
            !in.ingraph_step0;
    }
    return out;
}

// P1-5: Batch DIG-MTP KV + idx_k store into 2 launches instead of 2*M launches.
constexpr bool should_batch_dig_mtp_kv_store(bool w91_opt, bool dig_active, int M) noexcept {
    return w91_opt && dig_active && M > 1;
}

// W89-T4 P2 defensive safety predicates.
constexpr bool dh16_arrivals_valid(uint32_t num_part_wgs) noexcept {
    return num_part_wgs > 0u;
}
constexpr bool lora_finish_stage1_groups_valid(int groups) noexcept {
    return groups >= 1;
}
constexpr bool lora_finish_stage1_rows_valid(int M) noexcept {
    return M >= 1;
}

// P1-6: Canonical FP24 FiLM constants matching v4_macro_pass_film_r2_fp24_kernel.
inline constexpr int kWrFilmH = 3072;
inline constexpr int kWrFilmStreams = 3;
inline constexpr float kWrFilmRmsEps = 1e-6f;

// Pure CPU reference for P1-6 fused write + FiLM + dual RMSNorm read (exact FP24 round-trips).
inline float wr_sigmoid_safe_cpu(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x))) : (std::exp(x) / (1.0f + std::exp(x)));
}
inline float wr_sigmoid_neg_safe_cpu(float x) noexcept {
    return (x >= 0.0f) ? (std::exp(-x) / (1.0f + std::exp(-x))) : (1.0f / (1.0f + std::exp(x)));
}

// Pure C++20 FP24 (E8M15) codec mirroring wide_res_fp24.cuh bit-for-bit (zero CUDA/HIP macros).
inline void fp32_to_fp24_rne_cpu(float v, uint16_t& hi, uint8_t& lo) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const bool is_special = ((bits & 0x7F800000u) == 0x7F800000u);
    const uint32_t lsb = (bits >> 8) & 1u;
    const uint32_t rb = is_special ? bits : (bits + 0x7Fu + lsb);
    const uint32_t safe = (!is_special && ((rb & 0x7F800000u) == 0x7F800000u))
                              ? ((bits & 0x80000000u) | 0x7F7FFF00u)
                              : rb;
    hi = static_cast<uint16_t>(safe >> 16);
    lo = static_cast<uint8_t>((safe >> 8) & 0xFFu);
}

inline float fp24_to_fp32_cpu(uint16_t hi, uint8_t lo) noexcept {
    const uint32_t bits = (static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline void wide_res_write_film_dual_read_row_cpu(
    uint16_t* streams_hi,
    uint8_t* streams_lo,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* film_gamma,
    const float* film_beta,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int H, int R, float eps) noexcept
{
    const bool has_write = (update != nullptr && write_logit != nullptr && retention_logit != nullptr);
    const bool has_out2 = (out2 != nullptr && read_logit2 != nullptr);

    // Stage 1: optional FP24 residual write + per-stream FiLM sum-of-squares.
    for (int s = 0; s < R; ++s) {
        const float w_s = has_write ? (2.0f * wr_sigmoid_safe_cpu(write_logit[s])) : 0.0f;
        const float ret_s = has_write ? (1.0f - max_forget * wr_sigmoid_neg_safe_cpu(retention_logit[s])) : 1.0f;
        uint16_t* hi_s = streams_hi + static_cast<size_t>(s) * static_cast<size_t>(H);
        uint8_t* lo_s = streams_lo + static_cast<size_t>(s) * static_cast<size_t>(H);
        float sq_f = 0.0f;
        for (int d = 0; d < H; ++d) {
            float v = fp24_to_fp32_cpu(hi_s[d], lo_s[d]);
            if (has_write) {
                const float x = update[d] + (extra_update ? extra_update[d] : 0.0f);
                const float upd = std::fma(v, ret_s, x * w_s);
                fp32_to_fp24_rne_cpu(upd, hi_s[d], lo_s[d]);
                v = fp24_to_fp32_cpu(hi_s[d], lo_s[d]);
            }
            sq_f = std::fma(v, v, sq_f);
        }
        // Stage 2a: apply FiLM and commit FP24.
        const float inv_f = 1.0f / std::sqrt(sq_f / static_cast<float>(H) + kWrFilmRmsEps);
        for (int d = 0; d < H; ++d) {
            const float v = fp24_to_fp32_cpu(hi_s[d], lo_s[d]);
            const float vf = v * (1.0f + film_gamma[d]) + film_beta[d] * (v * inv_f);
            fp32_to_fp24_rne_cpu(vf, hi_s[d], lo_s[d]);
        }
    }

    // Stage 2b + 3: dual RMSNorm read from post-FiLM FP24 planes.
    float sq1 = 0.0f, sq2 = 0.0f;
    for (int d = 0; d < H; ++d) {
        float m1 = 0.0f, m2 = 0.0f;
        for (int s = 0; s < R; ++s) {
            const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d);
            const float v = fp24_to_fp32_cpu(streams_hi[off], streams_lo[off]);
            m1 = std::fma(wr_sigmoid_safe_cpu(read_logit1[s]), v, m1);
            if (has_out2) m2 = std::fma(wr_sigmoid_safe_cpu(read_logit2[s]), v, m2);
        }
        out1[d] = m1;
        sq1 = std::fma(m1, m1, sq1);
        if (has_out2) {
            out2[d] = m2;
            sq2 = std::fma(m2, m2, sq2);
        }
    }
    const float inv1 = 1.0f / std::sqrt(sq1 / static_cast<float>(H) + eps);
    const float inv2 = has_out2 ? (1.0f / std::sqrt(sq2 / static_cast<float>(H) + eps)) : 0.0f;
    for (int d = 0; d < H; ++d) {
        out1[d] = out1[d] * inv1 * (norm_w1 ? norm_w1[d] : 1.0f);
        if (has_out2) out2[d] = out2[d] * inv2 * (norm_w2 ? norm_w2[d] : 1.0f);
    }
}

} // namespace hf::v4_macro_r2_w91
