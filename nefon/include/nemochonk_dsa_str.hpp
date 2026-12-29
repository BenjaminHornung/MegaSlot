#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace dsa_str {

// Wave-82 Patch 07b: 1-Warp NoPE-DSA Pointer-Copy & Contiguous Continuation (DSA-STR).
//
// Zero-dependency header shared between nemochonk_kernels.cu, nemochonk_engine.cu,
// and CPU ASan/UBSan/LSan tests:
//   - 0 B extra permanent VRAM (reuses d_argmax_scratch_ [0..8704) during DH16 draft_mtp)
//   - 0 extra GEMMs and 0 extra KV reads (reuses MTP NoPE-DSA Q*K logits & LSE)
//   - TVD = 0 unconditionally (verify_whole validates every proposal against the exact target model)
//   - Strict bounds + DIG-MTP sink/ring/guard/floor fail-closed checks

inline constexpr int kTopK = 8;
inline constexpr int kMaxSplits = 64;
inline constexpr int kMtpHeads = 16;
inline constexpr size_t kCandBytes = size_t(kMaxSplits) * size_t(kMtpHeads) * 8ULL; // 8,192 B
inline constexpr size_t kTop8OffsetBytes = kCandBytes;
inline constexpr int kMaxDraftSteps = 8;
inline constexpr size_t kTop8StrideBytes = 64ULL;
inline constexpr size_t kMinScratchBytes = kTop8OffsetBytes + size_t(kMaxDraftSteps) * kTop8StrideBytes; // 8,704 B

inline constexpr float kDefaultPtrThresh = 0.35f;
inline constexpr float kDefaultLambda = 0.25f;
inline constexpr float kDefaultInductionLambda = 0.55f;
inline constexpr float kDefaultOovThresh = 0.50f;
inline constexpr float kDefaultContThresh = 0.50f;

struct alignas(8) Cand {
    int32_t pos;
    float   logit;
};
static_assert(sizeof(Cand) == 8, "dsa_str::Cand must be 8 bytes");

struct alignas(64) Top8 {
    int32_t pos[kTopK];
    float   weight[kTopK];
};
static_assert(sizeof(Top8) == 64, "dsa_str::Top8 must be 64 bytes");

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEFON_DSA_STR_HD __host__ __device__ __forceinline__
#else
#define NEFON_DSA_STR_HD inline
#endif

// Exact DIG-MTP + linear-KV logical-position resolver with strict fail-closed bounds checks.
// Mirrors nemochonk_remap_mtp_dig_topk_kernel AND additionally forbids self-attention (mapped >= base)
// so a pointer-copy candidate always refers to a strictly historical MTP KV slot.
NEFON_DSA_STR_HD int32_t map_slot_to_logical_checked(
    int32_t slot,
    int32_t base,
    int32_t cap,
    int32_t sink_slots,
    int32_t guard_slots,
    int32_t floor_pos,
    bool dig_active,
    bool kv_is_ring) noexcept
{
    if (slot < 0 || base <= 0 || cap <= 0 || slot >= cap) return -1;
    if (dig_active && kv_is_ring) {
        const int32_t s = (sink_slots > 0 && sink_slots < cap) ? sink_slots : 0;
        const int32_t ring = cap - s;
        if (ring <= 0) return -1;
        const int32_t eff_guard = (guard_slots > 0 && guard_slots < ring) ? guard_slots : 0;
        if (slot < s) {
            if (slot >= base) return -1;
            if (floor_pos > 0 && slot < floor_pos) return -1;
            return slot;
        }
        const int32_t u = slot - s;
        const int32_t base_u = (base >= s) ? ((base - s) % ring) : 0;
        int32_t fwd = u - base_u;
        if (fwd < 0) fwd += ring;
        int32_t diff = base_u - u;
        if (diff < 0) diff += ring;
        const int32_t mapped = base - diff;
        if (eff_guard > 0 && base + eff_guard >= cap && fwd >= 1 && fwd <= eff_guard) {
            return -1; // inside cyclic future-slot guard band
        }
        if (mapped < s || mapped >= base) return -1;
        if (floor_pos > 0 && mapped < floor_pos) return -1;
        return mapped;
    }
    if (slot >= base) return -1;
    if (floor_pos > 0 && slot < floor_pos) return -1;
    return slot;
}

#undef NEFON_DSA_STR_HD

struct Params {
    float ptr_thresh = kDefaultPtrThresh;
    float lambda = kDefaultLambda;
    float induction_lambda = kDefaultInductionLambda;
    float oov_thresh = kDefaultOovThresh;
    float cont_thresh = kDefaultContThresh;
};

struct EligibilityInput {
    bool enabled = false;
    bool draft_head_16k_active = false;
    bool mtp_window_active = false;
    bool nanospec_valid = false;
    bool dice_coupled_active = false; // Wave-82 P0-DICE: fail closed to coupled DH16 in T>0 DICE mode
    bool kv_k4v2_eden = false;
    int  n_heads = 0;
    int  head_dim = 0;
    bool has_argmax_scratch = false;
    size_t scratch_bytes = 0;
    int  k_steps = 0;
};

inline constexpr bool eligible(const EligibilityInput& in) noexcept {
    if (!in.enabled || !in.draft_head_16k_active) return false;
    if (in.mtp_window_active || in.nanospec_valid || in.dice_coupled_active) return false;
    if (!in.kv_k4v2_eden || in.n_heads != kMtpHeads || in.head_dim != 256) return false;
    if (!in.has_argmax_scratch || in.scratch_bytes < kMinScratchBytes) return false;
    if (in.k_steps <= 0 || in.k_steps > kMaxDraftSteps) return false;
    return true;
}

struct MixResult {
    int32_t tok = 0;
    float   prob = 0.0f;
    bool    used_pointer = false;
    bool    changed_tok = false;
    int32_t top1_pos = -1;
    float   top1_weight = 0.0f;
    int32_t best_ptr_tok = -1;
    float   best_ptr_weight = 0.0f;
};

inline bool is_token_allowed(
    int32_t tok,
    int32_t vocab_size,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2) noexcept
{
    if (tok < 0 || tok >= vocab_size) return false;
    if (mask_reserved_992_995 && tok >= 992 && tok <= 995) return false;
    if (banned_tok >= 0 && tok == banned_tok) return false;
    if (banned_tok2 >= 0 && tok == banned_tok2) return false;
    return true;
}

// Host mirror of dsa_str_reduce_top8_w32_kernel for exact CPU parity tests.
inline Top8 reduce_top8_from_splits_cpu(
    const Cand* cands,
    const float* split_m,
    const float* split_l,
    int num_splits,
    int n_heads,
    int32_t base,
    int32_t cap,
    int32_t sink_slots,
    int32_t guard_slots,
    int32_t floor_pos,
    bool dig_active,
    bool kv_is_ring) noexcept
{
    Top8 out{};
    for (int i = 0; i < kTopK; ++i) {
        out.pos[i] = -1;
        out.weight[i] = 0.0f;
    }
    if (cands == nullptr || num_splits <= 0 || num_splits > kMaxSplits ||
        n_heads <= 0 || n_heads > kMtpHeads) {
        return out;
    }
    const float inv_h = 1.0f / static_cast<float>(n_heads);
    int32_t u_pos[kMtpHeads];
    float   u_w[kMtpHeads];
    int     u_n = 0;
    for (int h = 0; h < n_heads; ++h) {
        int32_t logical = -1;
        float contrib = 0.0f;
        if (num_splits == 1 || split_m == nullptr || split_l == nullptr) {
            const Cand c = cands[h];
            const int32_t mapped = map_slot_to_logical_checked(
                c.pos, base, cap, sink_slots, guard_slots, floor_pos, dig_active, kv_is_ring);
            if (mapped >= 0 && std::isfinite(c.logit) && c.logit > 0.0f) {
                logical = mapped;
                contrib = std::min(1.0f, c.logit) * inv_h;
            }
        } else {
            float m_tot = -1.0e38f;
            int32_t best_slot = -1;
            float best_logit = -1.0e38f;
            for (int s = 0; s < num_splits; ++s) {
                const float ls = split_l[h * num_splits + s];
                const float ms = split_m[h * num_splits + s];
                if (ls > 0.0f && std::isfinite(ms) && ms > m_tot) m_tot = ms;
                const Cand c = cands[s * kMtpHeads + h];
                if (c.pos >= 0 && std::isfinite(c.logit) && c.logit > best_logit) {
                    best_logit = c.logit;
                    best_slot = c.pos;
                }
            }
            if (best_slot < 0 || !std::isfinite(m_tot)) continue;
            float l_tot = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                const float ls = split_l[h * num_splits + s];
                const float ms = split_m[h * num_splits + s];
                if (ls > 0.0f && std::isfinite(ms)) {
                    l_tot += ls * std::exp(ms - m_tot);
                }
            }
            if (!(l_tot > 0.0f) || !std::isfinite(l_tot)) continue;
            const int32_t mapped = map_slot_to_logical_checked(
                best_slot, base, cap, sink_slots, guard_slots, floor_pos, dig_active, kv_is_ring);
            if (mapped < 0) continue;
            const float w_h = std::exp(best_logit - m_tot) / l_tot;
            if (!(w_h > 0.0f) || !std::isfinite(w_h)) continue;
            logical = mapped;
            contrib = std::min(1.0f, w_h) * inv_h;
        }
        if (logical < 0 || !(contrib > 0.0f)) continue;
        int found = -1;
        for (int k = 0; k < u_n; ++k) {
            if (u_pos[k] == logical) { found = k; break; }
        }
        if (found >= 0) {
            u_w[found] += contrib;
        } else if (u_n < kMtpHeads) {
            u_pos[u_n] = logical;
            u_w[u_n] = contrib;
            ++u_n;
        }
    }
    for (int i = 0; i < kTopK; ++i) {
        int pick = -1;
        float bw = 0.0f;
        for (int k = 0; k < u_n; ++k) {
            if (u_w[k] > bw || (u_w[k] == bw && pick >= 0 && u_pos[k] > u_pos[pick])) {
                bw = u_w[k];
                pick = k;
            }
        }
        if (pick < 0 || !(bw > 0.0f)) break;
        out.pos[i] = u_pos[pick];
        out.weight[i] = bw;
        u_w[pick] = -1.0f;
    }
    return out;
}

// Applies parameter-free NoPE-DSA pointer-copy mixture over Top8 strictly historical MTP KV slots.
// Note on MTP KV slot alignment (verified against nemochonk_engine.cu:36402-36407):
//   MTP KV slot j stores (e(t_{j+1}), h_j), so its anchor token is tok_at(j + 1) and the next token
//   to copy is tok_at(j + 2). Strictly rejects any j where j < 0, j >= base, or j + 2 > seq_len_at_step.
template <typename TokAtFn>
inline MixResult apply_pointer_copy_mix(
    int32_t dh16_tok,
    float   dh16_prob,
    int32_t cur_tok,
    const Top8& top8,
    TokAtFn&& tok_at,
    int32_t seq_len_at_step,
    int32_t floor_pos,
    int32_t vocab_size,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const Params& params = {}) noexcept
{
    MixResult res{};
    res.tok = dh16_tok;
    res.prob = dh16_prob;
    res.top1_pos = top8.pos[0];
    res.top1_weight = top8.weight[0];

    const int32_t base = seq_len_at_step - 1;
    if (base <= 0 || vocab_size <= 0) return res;

    struct Accum {
        int32_t tok = -1;
        float   w = 0.0f;
        bool    matched_cur = false;
    };
    Accum acc[kTopK];
    int n_acc = 0;

    for (int i = 0; i < kTopK; ++i) {
        const int32_t p = top8.pos[i];
        const float w = top8.weight[i];
        if (p < 0 || p >= base || (floor_pos > 0 && p < floor_pos)) continue;
        if (!(w > 0.0f && std::isfinite(w) && w <= 1.0005f)) continue;
        if (static_cast<int64_t>(p) + 2LL > static_cast<int64_t>(seq_len_at_step)) continue;
        const int32_t anchor_tok = tok_at(p + 1);
        const int32_t next_tok = tok_at(p + 2);
        if (!is_token_allowed(next_tok, vocab_size, mask_reserved_992_995, banned_tok, banned_tok2)) {
            continue;
        }
        const bool match_cur = (cur_tok >= 0 && anchor_tok == cur_tok);
        int found = -1;
        for (int k = 0; k < n_acc; ++k) {
            if (acc[k].tok == next_tok) { found = k; break; }
        }
        if (found >= 0) {
            acc[found].w += w;
            acc[found].matched_cur = acc[found].matched_cur || match_cur;
        } else if (n_acc < kTopK) {
            acc[n_acc++] = Accum{next_tok, w, match_cur};
        }
    }

    int best_i = -1;
    for (int k = 0; k < n_acc; ++k) {
        if (best_i < 0 || acc[k].w > acc[best_i].w ||
            (acc[k].w == acc[best_i].w && acc[k].tok < acc[best_i].tok)) {
            best_i = k;
        }
    }
    if (best_i < 0) return res;

    res.best_ptr_tok = acc[best_i].tok;
    res.best_ptr_weight = std::min(1.0f, acc[best_i].w);
    if (res.best_ptr_weight <= params.ptr_thresh) return res;

    const float eff_lam = (acc[best_i].matched_cur && res.best_ptr_weight > params.oov_thresh)
        ? params.induction_lambda
        : params.lambda;
    const float safe_dh_prob = (std::isfinite(dh16_prob) && dh16_prob >= 0.0f)
        ? std::min(1.0f, dh16_prob) : 0.0f;

    if (res.best_ptr_tok == dh16_tok) {
        res.prob = std::min(1.0f, (1.0f - eff_lam) * safe_dh_prob + eff_lam * res.best_ptr_weight);
        res.used_pointer = true;
        return res;
    }

    const float mix_dh16 = (1.0f - eff_lam) * safe_dh_prob;
    const float mix_ptr  = eff_lam * res.best_ptr_weight;
    if (mix_ptr > mix_dh16) {
        res.tok = res.best_ptr_tok;
        res.prob = std::min(1.0f, mix_ptr);
        res.used_pointer = true;
        res.changed_tok = true;
    }
    return res;
}

// 0-ms contiguous continuation when two consecutive draft steps lock onto adjacent NoPE-DSA keys.
template <typename TokAtFn>
inline int propose_contiguous_continuation(
    int32_t prev_top1_pos,
    float   prev_top1_w,
    int32_t cur_top1_pos,
    float   cur_top1_w,
    TokAtFn&& tok_at,
    int32_t seq_len_at_step,
    int32_t floor_pos,
    int32_t vocab_size,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    int max_extra,
    int64_t* out_extra,
    const Params& params = {}) noexcept
{
    if (max_extra <= 0 || out_extra == nullptr) return 0;
    if (prev_top1_pos < 0 || cur_top1_pos < 0) return 0;
    if (cur_top1_pos != prev_top1_pos + 1) return 0;
    if (!(prev_top1_w > params.cont_thresh && cur_top1_w > params.cont_thresh)) return 0;
    if (floor_pos > 0 && prev_top1_pos < floor_pos) return 0;
    int emitted = 0;
    for (int j = 1; j <= max_extra; ++j) {
        const int64_t src_pos = static_cast<int64_t>(cur_top1_pos) + 2LL + static_cast<int64_t>(j);
        if (src_pos > static_cast<int64_t>(seq_len_at_step)) break;
        const int32_t tok = tok_at(static_cast<int32_t>(src_pos));
        if (!is_token_allowed(tok, vocab_size, mask_reserved_992_995, banned_tok, banned_tok2)) {
            break;
        }
        out_extra[emitted++] = static_cast<int64_t>(tok);
    }
    return emitted;
}

} // namespace dsa_str
} // namespace nemochonk
} // namespace hf
