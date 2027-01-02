#pragma once

// Wave-70 Track A: Schnellspur (Opus #20) — Lossless Long-Copy Burst Controller & Verifier.
//
// Pure C++20, zero CUDA/HIP headers, pure LF.
// Implements the exact state machine and decision math proved in SchnellspurBeweise.lean
// (Lean 4.37.1, 7/7 theorems, standard axioms only):
//   1. round_is_greedy       : burst verify emits exact greedy AR tokens [d_0..d_{a-1}, t_a].
//   2. round_progress        : every round emits >= 1 token (1 <= a + 1 <= K + 1).
//   3. replay_exact          : restoring pre_burst_state and replaying [p, d_0..d_{a-1}] yields
//                              the exact state of token-by-token AR; 2 snapshots suffice (~60-75 MiB).
//   4. full_match_commits    : when a == K, burst-end state is already exact (0 replay tokens).
//   5. doubling_waste        : doubling K (16 -> 32 -> 64) bounds the failing burst to
//                              already_copied + k_init.
//   6. doubling_rounds       : r full doubling rounds cover k_init * (2^r - 1) tokens.
//   7. turn_speculation_exact: speculative tool-turn state commits iff guess == real exactly.
//
// Note: Lean proofs cover exact deterministic transitions; floating-point batch-width
// rounding differences between decode (M=1..8) and prefill (M=17..65) must still be gated
// on silicon parity (default NEFON_SCHNELLSPUR=0 opt-in).

#include "env_compat.hpp"
#include "nemochonk_w153_e_block_verify_tool_copy_follow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace schnellspur {

inline constexpr int kMinBurstK = 16;
inline constexpr int kMidBurstK = 32;
inline constexpr int kMaxBurstK = 64;
inline constexpr int kV4MinBurstK = 8;
inline constexpr int kV4MidBurstK = 16;
inline constexpr int kV4MaxBurstK = 32;
inline constexpr int kV4GhostSliceRows = 8;
inline constexpr int kV4GhostMaxSlices = (kV4MaxBurstK + 1 + kV4GhostSliceRows - 1) / kV4GhostSliceRows;  // 5
inline constexpr int kDefaultMinMatchLen = 32;
inline constexpr std::array<int, 3> kBurstKCandidates = {kMinBurstK, kMidBurstK, kMaxBurstK};
inline constexpr std::array<int, 3> kV4BurstKCandidates = {kV4MinBurstK, kV4MidBurstK, kV4MaxBurstK};

// Default Opus #20 midpoint latencies (ms): T(16)=27, T(32)=41, T(64)=57 (GO threshold: T(64) <= 85 ms).
inline constexpr double kDefaultBurstMs16 = 27.0;
inline constexpr double kDefaultBurstMs32 = 41.0;
inline constexpr double kDefaultBurstMs64 = 57.0;
// Opus #20 baseline: 16 rounds of K<=6 at 11.6 ms = 185.6 ms (~64 tokens, ~345 tok/s).
inline constexpr double kDefaultBaselineMsPerTok = 185.6 / 64.0;
inline constexpr double kDefaultBaselineTokPerMs = 64.0 / 185.6;

// Modeled V4 2x1/3x1 single-pass burst priors (ms); EMA-adapted on first live bursts.
inline constexpr double kDefaultV4BurstMs8  = 38.0;
inline constexpr double kDefaultV4BurstMs16 = 56.0;
inline constexpr double kDefaultV4BurstMs32 = 82.0;
// Conservative V4 baseline throughput prior (~180 tok/s) for break-even gating.
inline constexpr double kDefaultV4BaselineTokPerMs = 0.18;

enum class CommitStateSource : uint8_t {
    BurstEndState = 0,   // Theorem 4: full match (a == K), zero replay needed.
    PreBurstReplay = 1,  // Theorem 3: restore pre_burst_state and replay prefix.
};

enum class SkipReason : uint8_t {
    None = 0,
    Disabled,
    NonGreedyUnsupported,
    GrammarActive,
    PenaltiesActive,
    LogitBiasActive,
    ForceToolActive,
    V4Guard,
    Cooldown,
    MatchTooShort,
    DraftTooShort,
    InsufficientHeadroom,
    BelowBreakEven,
};

inline constexpr const char* skip_reason_name(SkipReason r) noexcept {
    switch (r) {
        case SkipReason::None:                 return "none";
        case SkipReason::Disabled:             return "disabled";
        case SkipReason::NonGreedyUnsupported: return "non_greedy_unsupported";
        case SkipReason::GrammarActive:        return "grammar_active";
        case SkipReason::PenaltiesActive:      return "penalties_active";
        case SkipReason::LogitBiasActive:      return "logit_bias_active";
        case SkipReason::ForceToolActive:      return "force_tool_active";
        case SkipReason::V4Guard:              return "v4_guard";
        case SkipReason::Cooldown:             return "cooldown";
        case SkipReason::MatchTooShort:        return "match_too_short";
        case SkipReason::DraftTooShort:        return "draft_too_short";
        case SkipReason::InsufficientHeadroom: return "insufficient_headroom";
        case SkipReason::BelowBreakEven:       return "below_break_even";
        default:                               return "unknown";
    }
}

// ============================================================================
// Pure Lean-4-proved Schnellspur math (SchnellspurBeweise.lean, 7/7 theorems)
// ============================================================================

struct GreedyVerifyOutcome {
    int accepted_len = 0;         // a in [0..draft_k]
    int32_t bonus_token = 0;      // target_argmax[a]
    int emitted_len = 1;          // a + 1 (Theorem 2: >= 1)
    bool full_match = false;      // a == draft_k (Theorem 4)
    bool needs_replay = true;     // a < draft_k (Theorem 3)
};

// Theorems 1 & 2: Exact greedy verification over draft[0..draft_k-1] and
// target_argmax[0..draft_k] (length draft_k + 1, produced by forwarding [pending, draft...]).
template <typename DraftInt, typename ArgmaxInt>
inline GreedyVerifyOutcome verify_burst_greedy(
    const DraftInt* draft,
    int draft_k,
    const ArgmaxInt* target_argmax) noexcept
{
    GreedyVerifyOutcome out{};
    if (draft_k <= 0 || !target_argmax) {
        out.bonus_token = target_argmax ? static_cast<int32_t>(target_argmax[0]) : 0;
        out.full_match = (draft_k == 0);
        out.needs_replay = (draft_k < 0);
        return out;
    }
    int a = 0;
    while (a < draft_k && draft &&
           static_cast<int64_t>(target_argmax[a]) == static_cast<int64_t>(draft[a])) {
        ++a;
    }
    out.accepted_len = a;
    out.bonus_token = static_cast<int32_t>(target_argmax[a]);
    out.emitted_len = a + 1;
    out.full_match = (a == draft_k);
    out.needs_replay = (a < draft_k);
    return out;
}

// ============================================================================
// Wave-89 Track 3: Exact Lossless TVD=0 Point-Mass Rejection Sampling
// ============================================================================
//
// For a SAM/suffix burst draft [d_0, ..., d_{K-1}], the proposal at row i is the
// point mass q(x) = 1_{x == d_i}. Under Leviathan/Chen speculative verification:
//   - Accept d_i with exact probability min(1, p_i(d_i) / 1) = p_i(d_i), using
//     strict test u_i < p_i(d_i) where u_i ~ U[0, 1) from SplitMix64 (guarantees
//     P(accept | p_i(d_i)=0) == 0 and P(accept | p_i(d_i)=1) == 1 identically).
//   - On first rejection at i* (guaranteed p_{i*}(d_{i*}) < 1), sample the bonus
//     token from exact residual p_res(x) = p_{i*}(x) * 1_{x != d_{i*}} / (1 - p_{i*}(d_{i*})),
//     using an independent u_res ~ U[0, 1) to avoid IEEE-754 mantissa loss when
//     p(d_i) is close to 1.
//   - Marginal emission proof:
//       P(emit d_i) = p(d_i) + (1 - p(d_i)) * 0 = p(d_i)
//       P(emit x != d_i) = (1 - p(d_i)) * p(x) / (1 - p(d_i)) = p(x)
//     Hence TVD(P_emit, p_i) == 0 identically for every distribution p_i.

inline uint64_t splitmix64_next(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double uniform01_splitmix64(uint64_t& rng) noexcept {
    return static_cast<double>(splitmix64_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

inline constexpr int kReservedMaskLo = 992;
inline constexpr int kReservedMaskHi = 995;

struct PointMassSampleConfig {
    float temperature = 0.0f;
    float top_p = 0.0f;
    float min_p = 0.0f;
    int top_k = 0;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int32_t banned_tok = -1;
    int32_t banned_tok2 = -1;
    bool mask_reserved_992_995 = false;
    int32_t eos_id = 0;
};

struct PointMassRowResult {
    bool accepted = false;
    int32_t token = 0;
    double target_prob_of_draft = 0.0;
    double residual_mass = 0.0;
    int support_size = 0;
};

struct PointMassScratch {
    std::vector<float> logits_buf;
    std::vector<std::pair<float, int32_t>> top;
    std::vector<double> probs;
    std::vector<int32_t> bias_ids;
    std::vector<float> bias_vals;
    std::unordered_map<int32_t, int> pen_counts;
};

inline void apply_penalties_and_bias_row(
    const float* raw_logits,
    int vocab_size,
    const PointMassSampleConfig& cfg,
    const std::unordered_map<int32_t, int>* pen_counts,
    const int32_t* bias_ids,
    const float* bias_vals,
    int num_bias,
    std::vector<float>& out_buf)
{
    out_buf.assign(raw_logits, raw_logits + vocab_size);
    const bool has_pen =
        pen_counts && !pen_counts->empty() &&
        (std::fabs(cfg.repetition_penalty - 1.0f) > 1e-5f ||
         std::fabs(cfg.presence_penalty) > 1e-5f ||
         std::fabs(cfg.frequency_penalty) > 1e-5f);
    // Exact order parity with sample_logits() and launch_sampler_apply_penalties_bias():
    // penalties FIRST, logit_bias / hard-ban sentinels (<= -1e29f -> -1e30f) SECOND.
    if (has_pen) {
        const bool use_rep = std::fabs(cfg.repetition_penalty - 1.0f) > 1e-5f;
        for (const auto& [tok, cnt] : *pen_counts) {
            if (tok < 0 || tok >= vocab_size || cnt <= 0) continue;
            float v = out_buf[static_cast<size_t>(tok)];
            if (use_rep) {
                v = (v > 0.0f) ? (v / cfg.repetition_penalty) : (v * cfg.repetition_penalty);
            }
            v -= cfg.presence_penalty;
            v -= cfg.frequency_penalty * static_cast<float>(cnt);
            out_buf[static_cast<size_t>(tok)] = v;
        }
    }
    if (bias_ids && bias_vals && num_bias > 0) {
        for (int i = 0; i < num_bias; ++i) {
            const int32_t tok = bias_ids[i];
            if (tok >= 0 && tok < vocab_size) {
                const float b = bias_vals[i];
                out_buf[static_cast<size_t>(tok)] = (b <= -1e29f)
                    ? -1e30f
                    : (out_buf[static_cast<size_t>(tok)] + b);
            }
        }
    }
}

// Verifies one row against exact target distribution p (matching sample_logits() semantics
// including penalties, logit_bias/nowait_bias/think_close_ramp, bans, reserved 992..995,
// grammar mask, temperature, top_k, min_p, top_p) in IEEE-754 double precision.
inline PointMassRowResult verify_point_mass_sampled_row(
    const float* raw_logits,
    int vocab_size,
    bool has_draft,
    int32_t draft_token,
    const PointMassSampleConfig& cfg,
    const std::unordered_map<int32_t, int>* pen_counts,
    const int32_t* bias_ids,
    const float* bias_vals,
    int num_bias,
    const uint32_t* grammar_mask,
    uint64_t& rng_state,
    PointMassScratch& scratch)
{
    PointMassRowResult res{};
    res.token = cfg.eos_id;
    if (!raw_logits || vocab_size <= 0) {
        return res;
    }

    const bool mask_res = cfg.mask_reserved_992_995 && (vocab_size > kReservedMaskHi);
    auto mask_allows = [grammar_mask, mask_res](int i) noexcept -> bool {
        if (mask_res && i >= kReservedMaskLo && i <= kReservedMaskHi) return false;
        return !grammar_mask || (((grammar_mask[i >> 5] >> (i & 31)) & 1u) != 0u);
    };

    const bool has_pen =
        pen_counts && !pen_counts->empty() &&
        (std::fabs(cfg.repetition_penalty - 1.0f) > 1e-5f ||
         std::fabs(cfg.presence_penalty) > 1e-5f ||
         std::fabs(cfg.frequency_penalty) > 1e-5f);
    const bool has_bias = (bias_ids && bias_vals && num_bias > 0);
    const float* lptr = raw_logits;
    if (has_pen || has_bias) {
        apply_penalties_and_bias_row(
            raw_logits, vocab_size, cfg, pen_counts, bias_ids, bias_vals, num_bias,
            scratch.logits_buf);
        lptr = scratch.logits_buf.data();
    }

    // Greedy path (also exact for top_k == 1): point-mass target on argmax.
    if (cfg.temperature <= 1e-6f || cfg.top_k == 1) {
        int32_t best = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (i == cfg.banned_tok || i == cfg.banned_tok2) continue;
            if (!mask_allows(i)) continue;
            const float v = lptr[i];
            if (best < 0 || v > best_v) {
                best_v = v;
                best = i;
            }
        }
        res.token = (best >= 0) ? best : cfg.eos_id;
        res.support_size = (best >= 0) ? 1 : 0;
        if (has_draft) {
            res.accepted = (best >= 0 && res.token == draft_token);
            res.target_prob_of_draft = res.accepted ? 1.0 : 0.0;
            res.residual_mass = res.accepted ? 0.0 : 1.0;
        }
        return res;
    }

    const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
    auto& top = scratch.top;
    top.clear();

    if (cfg.top_k > 1 && cfg.top_k <= 256) {
        const size_t target_k = static_cast<size_t>(cfg.top_k);
        top.reserve(std::min(target_k, static_cast<size_t>(vocab_size)));
        auto worse = [](const auto& a, const auto& b) noexcept { return a.first > b.first; };
        for (int i = 0; i < vocab_size; ++i) {
            if (i == cfg.banned_tok || i == cfg.banned_tok2) continue;
            if (!mask_allows(i)) continue;
            const float v = lptr[i];
            if (top.size() < target_k) {
                top.emplace_back(v, i);
                if (top.size() == target_k) {
                    std::make_heap(top.begin(), top.end(), worse);
                }
            } else if (v > top[0].first) {
                std::pop_heap(top.begin(), top.end(), worse);
                top.back() = {v, i};
                std::push_heap(top.begin(), top.end(), worse);
            }
        }
        if (top.empty()) return res;
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    } else {
        float max_scan = -std::numeric_limits<float>::infinity();
        bool any_allowed = false;
        bool all_finite = true;
        for (int i = 0; i < vocab_size; ++i) {
            if (i == cfg.banned_tok || i == cfg.banned_tok2) continue;
            if (!mask_allows(i)) continue;
            const float v = lptr[i];
            if (!std::isfinite(v)) all_finite = false;
            if (!any_allowed || v > max_scan) {
                max_scan = v;
                any_allowed = true;
            }
        }
        if (!any_allowed) return res;

        const bool can_prune = all_finite && std::isfinite(max_scan);
        if (can_prune) {
            // Margin exp(-37) < 2^-53 ensures exact double-precision tail when min_p == 0;
            // when min_p > 0, +1e-2 guarantees no token surviving min_p is ever pruned.
            double neg_cut = 37.0;
            if (cfg.min_p > 0.0f && cfg.min_p < 1.0f) {
                const double min_p_neg = -std::log(static_cast<double>(cfg.min_p)) + 1e-2;
                if (min_p_neg >= 0.0 && min_p_neg < neg_cut) {
                    neg_cut = min_p_neg;
                }
            }
            top.reserve(grammar_mask ? 256u : 1024u);
            for (int i = 0; i < vocab_size; ++i) {
                if (i == cfg.banned_tok || i == cfg.banned_tok2) continue;
                if (!mask_allows(i)) continue;
                const float v = lptr[i];
                if ((static_cast<double>(v) - static_cast<double>(max_scan)) * inv_t >= -neg_cut) {
                    top.emplace_back(v, i);
                }
            }
        } else {
            top.reserve(grammar_mask ? 1024u : static_cast<size_t>(vocab_size));
            for (int i = 0; i < vocab_size; ++i) {
                if (i == cfg.banned_tok || i == cfg.banned_tok2) continue;
                if (!mask_allows(i)) continue;
                top.emplace_back(lptr[i], i);
            }
        }
        if (top.empty()) return res;

        const int avail = static_cast<int>(top.size());
        const bool use_topk = (cfg.top_k > 0 && cfg.top_k < avail);
        const int k_sel = use_topk ? cfg.top_k : avail;
        if (use_topk) {
            std::nth_element(top.begin(), top.begin() + k_sel, top.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            top.resize(static_cast<size_t>(k_sel));
        }
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const int k = static_cast<int>(top.size());
    const double max_l = static_cast<double>(top[0].first);
    auto& probs = scratch.probs;
    probs.resize(static_cast<size_t>(k));
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const double p = std::exp((static_cast<double>(top[i].first) - max_l) * inv_t);
        probs[static_cast<size_t>(i)] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        res.token = top[0].second;
        res.support_size = 1;
        if (has_draft) {
            res.accepted = (res.token == draft_token);
            res.target_prob_of_draft = res.accepted ? 1.0 : 0.0;
            res.residual_mass = res.accepted ? 0.0 : 1.0;
        }
        return res;
    }

    int keep = k;
    if (cfg.min_p > 0.0f && cfg.min_p < 1.0f) {
        const double thresh = probs[0] * static_cast<double>(cfg.min_p);
        for (int i = 1; i < keep; ++i) {
            if (probs[static_cast<size_t>(i)] < thresh) {
                keep = i;
                break;
            }
        }
    }
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        const double inv_sum = 1.0 / sum;
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum += probs[static_cast<size_t>(i)] * inv_sum;
            if (cum >= static_cast<double>(cfg.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    keep = std::max(1, keep);
    res.support_size = keep;

    double draft_w = 0.0;
    double rem_sum = 0.0;
    int draft_idx = -1;
    int last_non_draft_idx = -1;
    for (int i = 0; i < keep; ++i) {
        const double w = probs[static_cast<size_t>(i)];
        if (has_draft && top[static_cast<size_t>(i)].second == draft_token) {
            draft_w = w;
            draft_idx = i;
        } else {
            rem_sum += w;
            last_non_draft_idx = i;
        }
    }
    const double total_w = draft_w + rem_sum;
    if (!(total_w > 0.0) || !std::isfinite(total_w)) {
        res.token = top[0].second;
        if (has_draft) {
            res.accepted = (res.token == draft_token);
            res.target_prob_of_draft = res.accepted ? 1.0 : 0.0;
            res.residual_mass = res.accepted ? 0.0 : 1.0;
        }
        return res;
    }

    if (!has_draft) {
        const double r = uniform01_splitmix64(rng_state) * total_w;
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs[static_cast<size_t>(i)];
            if (acc >= r) {
                res.token = top[static_cast<size_t>(i)].second;
                return res;
            }
        }
        res.token = top[static_cast<size_t>(keep - 1)].second;
        return res;
    }

    // Exact point-mass acceptance test: u < p(d), with u in [0, 1).
    const double p_d = (draft_idx >= 0) ? (draft_w / total_w) : 0.0;
    res.target_prob_of_draft = p_d;
    res.residual_mass = (total_w > 0.0) ? (rem_sum / total_w) : 0.0;
    const double u = uniform01_splitmix64(rng_state);
    if (draft_idx >= 0 && (rem_sum <= 0.0 || u < p_d)) {
        res.accepted = true;
        res.token = draft_token;
        return res;
    }

    // Reject: sample exact residual p_res(x) = p(x) * 1_{x != d} / (1 - p(d)) with fresh u_res.
    res.accepted = false;
    if (last_non_draft_idx < 0 || !(rem_sum > 0.0)) {
        // Defensive unreachable guard (if rem_sum == 0 and draft_idx >= 0, accepted above).
        res.token = top[0].second;
        return res;
    }
    const double r = uniform01_splitmix64(rng_state) * rem_sum;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        if (i == draft_idx) continue;
        acc += probs[static_cast<size_t>(i)];
        if (acc >= r) {
            res.token = top[static_cast<size_t>(i)].second;
            return res;
        }
    }
    res.token = top[static_cast<size_t>(last_non_draft_idx)].second;
    return res;
}

struct SampledBurstParams {
    float temperature = 0.0f;
    float top_p = 0.0f;
    float min_p = 0.0f;
    int top_k = 0;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t rng_seed = 0;
    const int64_t* history_ids = nullptr;  // generated tokens so far (includes pending_token)
    size_t history_len = 0;
    const int32_t* base_bias_ids = nullptr;
    const float* base_bias_vals = nullptr;
    int num_base_bias = 0;
    // Dynamic per-row bias callback (e.g. NoWaitBiasController at think_used + row_idx).
    void (*append_row_bias)(int row_idx, std::vector<int32_t>& ids, std::vector<float>& vals, void* ctx) = nullptr;
    void* row_bias_ctx = nullptr;
    // Optional grammar bitmask rows: [draft_k + 1, grammar_stride_words].
    const uint32_t* grammar_row_masks = nullptr;
    int grammar_stride_words = 0;
    int32_t eos_id = 0;
    bool mask_reserved_992_995 = false;
    int32_t banned_tok = -1;
    int32_t banned_tok2 = -1;
    bool allow_v4_burst = false;
    bool use_block_verify_2403 = false;  // Wave-153-E: opt-in Sun et al. (2024) BlockVerify (default OFF)
};

inline void init_point_mass_penalty_counts(
    const SampledBurstParams& sp,
    int vocab_size,
    std::unordered_map<int32_t, int>& out_counts)
{
    out_counts.clear();
    const bool need_pen =
        sp.history_ids && sp.history_len > 0 &&
        (std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f ||
         std::fabs(sp.presence_penalty) > 1e-5f ||
         std::fabs(sp.frequency_penalty) > 1e-5f);
    if (!need_pen) return;
    out_counts.reserve(sp.history_len + 64u);
    for (size_t i = 0; i < sp.history_len; ++i) {
        const int64_t tid = sp.history_ids[i];
        if (tid >= 0 && tid < vocab_size) {
            ++out_counts[static_cast<int32_t>(tid)];
        }
    }
}

inline PointMassSampleConfig to_point_mass_config(const SampledBurstParams& sp) noexcept {
    PointMassSampleConfig c{};
    c.temperature = sp.temperature;
    c.top_p = sp.top_p;
    c.min_p = sp.min_p;
    c.top_k = sp.top_k;
    c.repetition_penalty = sp.repetition_penalty;
    c.presence_penalty = sp.presence_penalty;
    c.frequency_penalty = sp.frequency_penalty;
    c.banned_tok = sp.banned_tok;
    c.banned_tok2 = sp.banned_tok2;
    c.mask_reserved_992_995 = sp.mask_reserved_992_995;
    c.eos_id = sp.eos_id;
    return c;
}

inline void prepare_row_biases(
    const SampledBurstParams& sp,
    int row_idx,
    std::vector<int32_t>& ids,
    std::vector<float>& vals)
{
    ids.clear();
    vals.clear();
    if (sp.base_bias_ids && sp.base_bias_vals && sp.num_base_bias > 0) {
        ids.assign(sp.base_bias_ids, sp.base_bias_ids + sp.num_base_bias);
        vals.assign(sp.base_bias_vals, sp.base_bias_vals + sp.num_base_bias);
    }
    if (sp.append_row_bias) {
        sp.append_row_bias(row_idx, ids, vals, sp.row_bias_ctx);
    }
}

struct SampledVerifyOutcome {
    int accepted_len = 0;
    int32_t bonus_token = 0;
    int emitted_len = 1;
    bool full_match = false;
    bool needs_replay = true;
};

// Wave-153-E: Exact TVD=0 SunBlockVerifier (arXiv:2403.10444) point-mass path over row logits.
template <typename DraftInt>
inline SampledVerifyOutcome verify_burst_block_2403_sampled(
    const float* row_logits,
    int vocab_size,
    const DraftInt* draft,
    int draft_k,
    const SampledBurstParams& sp,
    uint64_t& rng_state,
    PointMassScratch* ext_scratch = nullptr)
{
    PointMassScratch local_scratch;
    PointMassScratch& scratch = ext_scratch ? *ext_scratch : local_scratch;
    const PointMassSampleConfig pcfg = to_point_mass_config(sp);
    init_point_mass_penalty_counts(sp, vocab_size, scratch.pen_counts);
    const bool track_pen =
        (std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f ||
         std::fabs(sp.presence_penalty) > 1e-5f ||
         std::fabs(sp.frequency_penalty) > 1e-5f);

    const int k = std::max(0, draft_k);
    const bool mask_res = pcfg.mask_reserved_992_995 && (vocab_size > kReservedMaskHi);

    struct RowSupport {
        std::vector<std::pair<int32_t, double>> items;
        double total_w = 0.0;
        double p_draft = 0.0;
    };
    std::vector<RowSupport> rows(static_cast<size_t>(k + 1));
    std::vector<double> p_at(static_cast<size_t>(k), 0.0);
    std::vector<int32_t> draft_i32(static_cast<size_t>(k), 0);

    for (int row = 0; row <= k; ++row) {
        const bool has_draft = (row < k && draft != nullptr);
        const int32_t d_tok = has_draft ? static_cast<int32_t>(draft[row]) : -1;
        if (has_draft) draft_i32[static_cast<size_t>(row)] = d_tok;

        prepare_row_biases(sp, row, scratch.bias_ids, scratch.bias_vals);
        const uint32_t* gmask =
            (sp.grammar_row_masks && sp.grammar_stride_words > 0)
                ? (sp.grammar_row_masks + static_cast<size_t>(row) * static_cast<size_t>(sp.grammar_stride_words))
                : nullptr;
        auto mask_allows = [gmask, mask_res](int i) noexcept -> bool {
            if (mask_res && i >= kReservedMaskLo && i <= kReservedMaskHi) return false;
            return !gmask || (((gmask[i >> 5] >> (i & 31)) & 1u) != 0u);
        };

        const float* raw_logits = row_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
        const bool has_pen =
            track_pen && !scratch.pen_counts.empty();
        const bool has_bias = (!scratch.bias_ids.empty() && !scratch.bias_vals.empty());
        const float* lptr = raw_logits;
        if (has_pen || has_bias) {
            apply_penalties_and_bias_row(
                raw_logits, vocab_size, pcfg,
                track_pen ? &scratch.pen_counts : nullptr,
                scratch.bias_ids.empty() ? nullptr : scratch.bias_ids.data(),
                scratch.bias_vals.empty() ? nullptr : scratch.bias_vals.data(),
                static_cast<int>(scratch.bias_ids.size()),
                scratch.logits_buf);
            lptr = scratch.logits_buf.data();
        }

        RowSupport& rs = rows[static_cast<size_t>(row)];
        if (pcfg.temperature <= 1e-6f || pcfg.top_k == 1) {
            int32_t best = -1;
            float best_v = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < vocab_size; ++i) {
                if (i == pcfg.banned_tok || i == pcfg.banned_tok2) continue;
                if (!mask_allows(i)) continue;
                const float v = lptr[i];
                if (best < 0 || v > best_v) { best_v = v; best = i; }
            }
            const int32_t tok = (best >= 0) ? best : pcfg.eos_id;
            rs.items.emplace_back(tok, 1.0);
            rs.total_w = 1.0;
            rs.p_draft = (has_draft && best >= 0 && tok == d_tok) ? 1.0 : 0.0;
        } else {
            const double inv_t = 1.0 / static_cast<double>(pcfg.temperature);
            auto& top = scratch.top;
            top.clear();
            float max_scan = -std::numeric_limits<float>::infinity();
            bool any_allowed = false;
            bool all_finite = true;
            for (int i = 0; i < vocab_size; ++i) {
                if (i == pcfg.banned_tok || i == pcfg.banned_tok2) continue;
                if (!mask_allows(i)) continue;
                const float v = lptr[i];
                if (!std::isfinite(v)) all_finite = false;
                if (!any_allowed || v > max_scan) { max_scan = v; any_allowed = true; }
            }
            if (!any_allowed) {
                rs.items.emplace_back(pcfg.eos_id, 1.0);
                rs.total_w = 1.0;
                rs.p_draft = 0.0;
            } else {
                const double neg_cut = (all_finite && std::isfinite(max_scan)) ? 37.0 : std::numeric_limits<double>::infinity();
                for (int i = 0; i < vocab_size; ++i) {
                    if (i == pcfg.banned_tok || i == pcfg.banned_tok2) continue;
                    if (!mask_allows(i)) continue;
                    const float v = lptr[i];
                    if (!std::isfinite(neg_cut) ||
                        (static_cast<double>(v) - static_cast<double>(max_scan)) * inv_t >= -neg_cut) {
                        top.emplace_back(v, i);
                    }
                }
                const int avail = static_cast<int>(top.size());
                const bool use_topk = (pcfg.top_k > 0 && pcfg.top_k < avail);
                const int k_sel = use_topk ? pcfg.top_k : avail;
                if (use_topk) {
                    std::nth_element(top.begin(), top.begin() + k_sel, top.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    top.resize(static_cast<size_t>(k_sel));
                }
                std::sort(top.begin(), top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
                const double max_l = static_cast<double>(top[0].first);
                auto& probs = scratch.probs;
                probs.resize(top.size());
                double sum = 0.0;
                for (size_t i = 0; i < top.size(); ++i) {
                    const double p = std::exp((static_cast<double>(top[i].first) - max_l) * inv_t);
                    probs[i] = p;
                    sum += p;
                }
                int keep = static_cast<int>(top.size());
                if (pcfg.min_p > 0.0f && pcfg.min_p < 1.0f) {
                    const double thresh = probs[0] * static_cast<double>(pcfg.min_p);
                    for (int i = 1; i < keep; ++i) {
                        if (probs[static_cast<size_t>(i)] < thresh) { keep = i; break; }
                    }
                }
                if (pcfg.top_p > 0.0f && pcfg.top_p < 1.0f && sum > 0.0) {
                    const double inv_sum = 1.0 / sum;
                    double cum = 0.0;
                    for (int i = 0; i < keep; ++i) {
                        cum += probs[static_cast<size_t>(i)] * inv_sum;
                        if (cum >= static_cast<double>(pcfg.top_p)) { keep = i + 1; break; }
                    }
                }
                keep = std::max(1, keep);
                double tw = 0.0;
                double dw = 0.0;
                rs.items.reserve(static_cast<size_t>(keep));
                for (int i = 0; i < keep; ++i) {
                    const int32_t tid = top[static_cast<size_t>(i)].second;
                    const double w = probs[static_cast<size_t>(i)];
                    rs.items.emplace_back(tid, w);
                    tw += w;
                    if (has_draft && tid == d_tok) dw = w;
                }
                rs.total_w = tw;
                rs.p_draft = (tw > 0.0) ? (dw / tw) : 0.0;
            }
        }

        if (has_draft) {
            p_at[static_cast<size_t>(row)] = rs.p_draft;
            if (track_pen && d_tok >= 0 && d_tok < vocab_size) {
                ++scratch.pen_counts[d_tok];
            }
        }
    }

    auto sample_cb = [&rows, &pcfg](int row_idx, int excl, double u) -> int32_t {
        if (row_idx < 0 || row_idx >= static_cast<int>(rows.size())) return pcfg.eos_id;
        const RowSupport& rs = rows[static_cast<size_t>(row_idx)];
        if (rs.items.empty()) return pcfg.eos_id;
        double sum = 0.0;
        int32_t last_tok = rs.items[0].first;
        bool any_ok = false;
        for (const auto& [tid, w] : rs.items) {
            if (excl >= 0 && tid == excl) continue;
            if (w > 0.0) { sum += w; last_tok = tid; any_ok = true; }
        }
        if (!any_ok || !(sum > 0.0)) {
            if (excl >= 0) {
                sum = 0.0;
                for (const auto& [tid, w] : rs.items) {
                    if (w > 0.0) { sum += w; last_tok = tid; }
                }
                if (!(sum > 0.0)) return rs.items[0].first;
                const double r = std::clamp(u, 0.0, 1.0 - std::numeric_limits<double>::epsilon()) * sum;
                double acc = 0.0;
                for (const auto& [tid, w] : rs.items) {
                    acc += w;
                    if (r < acc) return tid;
                }
                return last_tok;
            }
            return rs.items[0].first;
        }
        const double r = std::clamp(u, 0.0, 1.0 - std::numeric_limits<double>::epsilon()) * sum;
        double acc = 0.0;
        for (const auto& [tid, w] : rs.items) {
            if (excl >= 0 && tid == excl) continue;
            acc += w;
            if (r < acc) return tid;
        }
        return last_tok;
    };

    const w153e::BlockVerifyResult bvr = w153e::SunBlockVerifier::verify_block_point_mass(
        k > 0 ? p_at.data() : nullptr,
        k > 0 ? draft_i32.data() : nullptr,
        k, rng_state, sample_cb);
    w153e::telemetry().block_verify_calls.fetch_add(1u, std::memory_order_relaxed);
    w153e::telemetry().block_verify_point_mass_calls.fetch_add(1u, std::memory_order_relaxed);
    w153e::telemetry().block_verify_kept_tokens.fetch_add(
        static_cast<uint64_t>(std::max(0, bvr.kept)), std::memory_order_relaxed);

    SampledVerifyOutcome out{};
    out.accepted_len = bvr.kept;
    out.bonus_token = bvr.next_token;
    out.emitted_len = bvr.emitted_len;
    out.full_match = bvr.full_match;
    out.needs_replay = (bvr.kept < k);
    return out;
}

// Pure C++20 full-burst TVD=0 verifier over contiguous row logits [draft_k + 1, vocab_size].
// Matches NemoChonkEngine::verify_schnellspur_burst_sampled() row-for-row.
template <typename DraftInt>
inline SampledVerifyOutcome verify_burst_point_mass_sampled(
    const float* row_logits,
    int vocab_size,
    const DraftInt* draft,
    int draft_k,
    const SampledBurstParams& sp,
    uint64_t& rng_state,
    PointMassScratch* ext_scratch = nullptr)
{
    if (sp.use_block_verify_2403) {
        return verify_burst_block_2403_sampled(
            row_logits, vocab_size, draft, draft_k, sp, rng_state, ext_scratch);
    }
    PointMassScratch local_scratch;
    PointMassScratch& scratch = ext_scratch ? *ext_scratch : local_scratch;
    const PointMassSampleConfig pcfg = to_point_mass_config(sp);
    init_point_mass_penalty_counts(sp, vocab_size, scratch.pen_counts);
    const bool track_pen =
        (std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f ||
         std::fabs(sp.presence_penalty) > 1e-5f ||
         std::fabs(sp.frequency_penalty) > 1e-5f);

    SampledVerifyOutcome out{};
    const int k = std::max(0, draft_k);
    for (int row = 0; row <= k; ++row) {
        const bool has_draft = (row < k && draft != nullptr);
        const int32_t d_tok = has_draft ? static_cast<int32_t>(draft[row]) : 0;
        prepare_row_biases(sp, row, scratch.bias_ids, scratch.bias_vals);
        const uint32_t* gmask =
            (sp.grammar_row_masks && sp.grammar_stride_words > 0)
                ? (sp.grammar_row_masks + static_cast<size_t>(row) * static_cast<size_t>(sp.grammar_stride_words))
                : nullptr;
        const PointMassRowResult rr = verify_point_mass_sampled_row(
            row_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size),
            vocab_size, has_draft, d_tok, pcfg,
            track_pen ? &scratch.pen_counts : nullptr,
            scratch.bias_ids.empty() ? nullptr : scratch.bias_ids.data(),
            scratch.bias_vals.empty() ? nullptr : scratch.bias_vals.data(),
            static_cast<int>(scratch.bias_ids.size()),
            gmask, rng_state, scratch);
        if (!has_draft) {
            out.accepted_len = k;
            out.bonus_token = rr.token;
            out.emitted_len = k + 1;
            out.full_match = true;
            out.needs_replay = false;
            return out;
        }
        if (!rr.accepted) {
            out.accepted_len = row;
            out.bonus_token = rr.token;
            out.emitted_len = row + 1;
            out.full_match = false;
            out.needs_replay = true;
            return out;
        }
        if (track_pen && d_tok >= 0 && d_tok < vocab_size) {
            ++scratch.pen_counts[d_tok];
        }
    }
    return out;
}

// Optional exact lossless speculative sampling verification (Leviathan/Chen rule).
// For row i in [0..draft_k-1]:
//   - accept d_i if u_i <= min(1, p_target(d_i) / p_draft(d_i))
//   - on first rejection at i=a, caller resamples bonus token from norm(max(0, p_target - p_draft)).
// When p_draft is one-hot on draft[i] and p_target is one-hot on target_argmax[i], this reduces
// identically to verify_burst_greedy().
inline SampledVerifyOutcome verify_burst_sampled(
    const int64_t* draft,
    int draft_k,
    const double* target_prob_of_draft,   // [draft_k], p_target(draft[i])
    const double* draft_prob_of_draft,    // [draft_k], p_draft(draft[i]) > 0
    const double* uniform_u,              // [draft_k], u_i in [0, 1)
    int32_t (*resample_bonus)(int row_idx, void* ctx),
    void* ctx) noexcept
{
    SampledVerifyOutcome out{};
    if (draft_k <= 0) {
        out.bonus_token = resample_bonus ? resample_bonus(0, ctx) : 0;
        out.full_match = true;
        out.needs_replay = false;
        return out;
    }
    int a = 0;
    while (a < draft_k && draft && target_prob_of_draft && draft_prob_of_draft && uniform_u) {
        const double pd = draft_prob_of_draft[a];
        const double pt = target_prob_of_draft[a];
        if (pd <= 0.0 || !std::isfinite(pd) || !std::isfinite(pt) || pt <= 0.0) break;
        const double accept_p = std::min(1.0, pt / pd);
        if (uniform_u[a] <= accept_p) {
            ++a;
        } else {
            break;
        }
    }
    out.accepted_len = a;
    out.bonus_token = resample_bonus ? resample_bonus(a, ctx) : 0;
    out.emitted_len = a + 1;
    out.full_match = (a == draft_k);
    out.needs_replay = (a < draft_k);
    return out;
}

// Compute the exact residual bonus distribution norm(max(0, p_target - p_draft)).
// Returns false if degenerate (caller should fall back to normalized p_target).
inline bool compute_speculative_residual(
    const double* p_target,
    const double* p_draft,
    size_t vocab_size,
    std::vector<double>& out_residual)
{
    out_residual.assign(vocab_size, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const double d = std::max(0.0, p_target[i] - p_draft[i]);
        out_residual[i] = d;
        sum += d;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
    const double inv = 1.0 / sum;
    for (double& v : out_residual) v *= inv;
    return true;
}

// Theorems 3 & 4: Commit / Replay plan for a burst of `draft_k` draft tokens (+1 pending token).
//   - If `accepted_len == draft_k` and `keep_accepted == draft_k` (no truncation):
//       BurstEndState is already exact at pos + draft_k + 1; replay_tokens == 0.
//   - Otherwise:
//       Restore pre_burst_state (pos) and replay [pending_token, draft[0..keep_accepted-1]]
//       unless `reeval_last_emitted` is true (e.g. mid-burst stop/budget/grammar transition where
//       the last emitted token draft[keep_accepted-1] stays pending for M=1 re-evaluation).
struct CommitReplayPlan {
    CommitStateSource state_source = CommitStateSource::PreBurstReplay;
    bool needs_replay = true;
    int replay_tokens = 0;   // Number of tokens to feed from pre_burst_state (includes pending token).
    int next_pos_delta = 0;  // Engine cursor advance from pre-burst `pos`.
};

inline CommitReplayPlan plan_commit_replay(
    int draft_k,
    int accepted_len,
    int keep_accepted,
    bool reeval_last_emitted = false) noexcept
{
    const int k = std::max(0, draft_k);
    const int a = std::clamp(accepted_len, 0, k);
    const int keep = std::clamp(keep_accepted, 0, a);

    CommitReplayPlan p{};
    if (!reeval_last_emitted && a == k && keep == k) {
        // Theorem 4: full_match_commits — burst-end state is exact, 0 replay!
        p.state_source = CommitStateSource::BurstEndState;
        p.needs_replay = false;
        p.replay_tokens = 0;
        p.next_pos_delta = k + 1;
        return p;
    }
    // Theorem 3: replay_exact — restore pre_burst_state and replay prefix.
    const int feed_len = reeval_last_emitted ? keep : (keep + 1);
    p.state_source = CommitStateSource::PreBurstReplay;
    p.needs_replay = true;
    p.replay_tokens = std::max(0, feed_len);
    p.next_pos_delta = p.replay_tokens;
    return p;
}

// Theorem 5 & 6: covered(k, r) = k * (2^r - 1).
inline uint64_t covered_tokens(int k_init, int full_rounds) noexcept {
    if (k_init <= 0 || full_rounds <= 0) return 0ULL;
    const uint64_t k = static_cast<uint64_t>(k_init);
    if (full_rounds >= 63) return std::numeric_limits<uint64_t>::max();
    const uint64_t pow2 = 1ULL << static_cast<unsigned>(full_rounds);
    const uint64_t mult = pow2 - 1ULL;
    if (k > std::numeric_limits<uint64_t>::max() / mult) {
        return std::numeric_limits<uint64_t>::max();
    }
    return k * mult;
}

// Theorem 5: doubling_waste — returns the next burst length k_init * 2^full_rounds,
// guaranteed <= covered_tokens(k_init, full_rounds) + k_init.
inline uint64_t doubling_draft_len(int k_init, int full_rounds) noexcept {
    if (k_init <= 0) return 0ULL;
    const int r = std::max(0, full_rounds);
    if (r >= 62) return std::numeric_limits<uint64_t>::max();
    const uint64_t k = static_cast<uint64_t>(k_init);
    const uint64_t mult = 1ULL << static_cast<unsigned>(r);
    if (k > std::numeric_limits<uint64_t>::max() / mult) {
        return std::numeric_limits<uint64_t>::max();
    }
    return k * mult;
}

// Theorem 6: minimum number of full doubling rounds `r` such that copy_len <= covered(k_init, r).
inline int doubling_rounds_needed(int k_init, uint64_t copy_len) noexcept {
    if (copy_len == 0ULL) return 0;
    if (k_init <= 0) return 63;
    int r = 0;
    while (r < 63 && covered_tokens(k_init, r) < copy_len) {
        ++r;
    }
    return r;
}

// Theorem 7: turn_speculation_exact — prepared state is safe to commit iff guess == real identically.
inline bool can_commit_turn_speculation(
    const int64_t* guess_tokens, size_t guess_len,
    const int64_t* real_tokens, size_t real_len) noexcept
{
    if (guess_len != real_len) return false;
    if (guess_len == 0) return true;
    if (!guess_tokens || !real_tokens) return false;
    return std::equal(guess_tokens, guess_tokens + guess_len, real_tokens);
}

// ============================================================================
// 2-Snapshot Memory Contract (~60-75 MiB instead of ~1.9-2.4 GiB for K=64)
// ============================================================================

struct SnapshotBytesPlan {
    size_t per_snapshot_bytes = 0;
    size_t total_two_snapshot_bytes = 0;
    size_t naive_ring_bytes = 0;
};

inline SnapshotBytesPlan estimate_snapshot_bytes(
    size_t gdp_state_bytes,
    size_t gdp_conv_bytes,
    size_t v4_extra_bytes,
    size_t trunk_hidden_bytes = 0,
    int max_burst_k = kMaxBurstK) noexcept
{
    const size_t one = gdp_state_bytes + gdp_conv_bytes + v4_extra_bytes + trunk_hidden_bytes;
    SnapshotBytesPlan plan{};
    plan.per_snapshot_bytes = one;
    plan.total_two_snapshot_bytes = one * 2ULL;
    plan.naive_ring_bytes = one * static_cast<size_t>(std::max(1, max_burst_k + 1));
    return plan;
}

// Generic 2-snapshot container modeling (pre_burst_state, committed_state).
template <typename State>
struct StateSnapshotPair {
    State pre_burst_state{};
    State committed_state{};
    bool pre_burst_valid = false;
    bool committed_valid = false;

    void capture_pre_burst(const State& live) {
        pre_burst_state = live;
        pre_burst_valid = true;
        committed_valid = false;
    }

    void commit_burst_end(const State& burst_end_live) {
        committed_state = burst_end_live;
        committed_valid = true;
    }

    bool restore_pre_burst(State& live) const {
        if (!pre_burst_valid) return false;
        live = pre_burst_state;
        return true;
    }

    void commit_replayed(const State& replayed_live) {
        committed_state = replayed_live;
        committed_valid = true;
    }

    void clear() noexcept {
        pre_burst_valid = false;
        committed_valid = false;
    }
};

// ============================================================================
// V4 effort guard + Opus #20 empirical survival curve
// ============================================================================

// V4 Nested-Exact guard: allow Schnellspur when V4 is off, effort is "none",
// or zero V4 rows are active.
inline bool v4_effort_allowed(
    bool v4_enabled,
    std::string_view effort,
    int active_v4_rows,
    bool allow_only_when_inactive = true) noexcept
{
    if (!v4_enabled || !allow_only_when_inactive) return true;
    if (effort == "none") return true;
    return active_v4_rows <= 0;
}

// Wave-89 Track 3: Single authoritative V4 single-pass burst eligibility contract.
// Fail-closed on: macro r=2 (3x2), v4_scratch_rows < M, M > max_chunk,
// readonly_ghost without DeltaLog-GDP3, unaligned H3/DeltaLog strides,
// and non-ghost 3x1 (which shares d_v4_gdp_state_ across m=2 and m=3 per token).
struct V4BurstPolicyInput {
    bool initialized = false;
    bool in_guest_mode = false;
    bool batch_slab_mode = false;
    bool has_runtime_lora = false;
    bool dola_active = false;
    bool v4_loop_enabled = false;
    bool v4_skip_request_active = false;
    bool v4_macro_active_for_request = false;
    int draft_k = kV4MinBurstK;
    int v4_scratch_rows = 0;
    int max_chunk = 0;
    int eff_k_micro = 1;
    bool v4_readonly_ghost = false;
    bool gdp_decode_fused = false;
    bool gdp_deltalog_active = false;
    int gdp_ring_slot = 0;
    bool h3_shape_ok = false;
    bool deltalog_ptrs_ready = false;
    bool strides_aligned16 = false;
};

inline constexpr bool can_verify_schnellspur(const V4BurstPolicyInput& in) noexcept {
    return in.initialized && !in.in_guest_mode && !in.batch_slab_mode &&
           !in.has_runtime_lora && !in.dola_active && (!in.v4_loop_enabled || in.v4_skip_request_active);
}

inline constexpr bool can_verify_schnellspur_v4_two_stage(
    const V4BurstPolicyInput& in, int verify_rows) noexcept {
    return in.initialized && !in.in_guest_mode && !in.batch_slab_mode &&
           !in.has_runtime_lora && !in.dola_active && in.v4_loop_enabled && verify_rows >= 5;
}

inline constexpr bool v4_single_pass_burst_eligible(const V4BurstPolicyInput& in) noexcept {
    if (!in.initialized || in.in_guest_mode || in.batch_slab_mode ||
        in.has_runtime_lora || in.dola_active || !in.v4_loop_enabled) {
        return false;
    }
    if (in.v4_skip_request_active) return false;
    if (in.v4_macro_active_for_request) return false;
    if (in.draft_k < kV4MinBurstK || in.draft_k > kV4MaxBurstK) return false;
    const int M = in.draft_k + 1;
    if (in.v4_scratch_rows < M || M > in.max_chunk) return false;
    if (in.eff_k_micro < 1 || in.eff_k_micro > 3) return false;
    if (in.v4_readonly_ghost) {
        return in.gdp_decode_fused && in.gdp_deltalog_active &&
               in.gdp_ring_slot == 0 && in.h3_shape_ok &&
               in.deltalog_ptrs_ready && in.strides_aligned16;
    }
    return in.eff_k_micro <= 2;
}

inline constexpr size_t estimate_v4_burst_ghost_scratch_bytes(
    bool v4_burst_enabled,
    size_t ssm_layer_elems,
    size_t conv_layer_elems,
    size_t dl_row_elems) noexcept
{
    if (!v4_burst_enabled) return 0ULL;
    const size_t slices = static_cast<size_t>(kV4GhostMaxSlices);
    const size_t drafts_per_slice = static_cast<size_t>(kV4GhostSliceRows - 1);
    return slices * (ssm_layer_elems + conv_layer_elems +
                     (1ULL + drafts_per_slice) * dl_row_elems) * sizeof(float);
}

// Empirical 8-token hit probability from Opus #20 (hebel_bericht.md §1.3, Suchen/Ersetzen):
//   match 4 -> 14%, 6-7 -> 16%, 8-11 -> 23%, 16-31 -> 44%, >= 32 -> 81%.
// Converts to per-token conditional survival probability q = p_8^(1/8).
inline double prior_token_survival_for_match_len(int matched_len) noexcept {
    double p8 = 0.05;
    if (matched_len >= 32)      p8 = 0.81;
    else if (matched_len >= 16) p8 = 0.44;
    else if (matched_len >= 8)  p8 = 0.23;
    else if (matched_len >= 6)  p8 = 0.16;
    else if (matched_len >= 4)  p8 = 0.14;
    return std::pow(p8, 1.0 / 8.0);
}

// Closed-form expected emitted tokens E[L(K)] = 1 + sum_{j=1..K} q^j (includes bonus token).
inline double expected_burst_emitted_tokens(int burst_k, double q) noexcept {
    if (burst_k <= 0) return 1.0;
    const double qc = std::clamp(q, 0.0, 1.0);
    if (qc >= 1.0 - 1e-9) return static_cast<double>(burst_k + 1);
    return (1.0 - std::pow(qc, static_cast<double>(burst_k + 1))) / (1.0 - qc);
}

// Expected replay length E[a + 1 | a < K] given per-token survival q.
inline double expected_replay_len_given_miss(int burst_k, double q) noexcept {
    if (burst_k <= 0) return 1.0;
    const double qc = std::clamp(q, 0.0, 1.0 - 1e-9);
    const double p_full = std::pow(qc, static_cast<double>(burst_k));
    const double p_miss = 1.0 - p_full;
    if (p_miss <= 1e-9) return 1.0;
    double weighted = 0.0;
    double cur = 1.0;
    for (int a = 0; a < burst_k; ++a) {
        const double pa = cur * (1.0 - qc);
        weighted += pa * static_cast<double>(a + 1);
        cur *= qc;
    }
    return std::clamp(weighted / p_miss, 1.0, static_cast<double>(burst_k));
}

// ============================================================================
// Engine Burst Output Contract (shared by nemochonk_http_server.cpp & Engine)
// ============================================================================

struct EngineBurstOut {
    int draft_k = 0;
    int accepted_len = 0;        // a in [0..draft_k]
    int32_t bonus_token = 0;     // argmax[a] or exact TVD=0 residual/target sample at row a
    bool replayed = false;       // true iff a < draft_k required pre_burst replay
    bool v4_burst = false;       // true iff executed on V4 2x1/3x1 single-pass burst path
    bool sampled = false;        // true iff verified via TVD=0 point-mass rejection sampling
    uint64_t rng_state_out = 0;  // updated SplitMix64 state after burst (when sampled==true)
    double burst_ms = 0.0;       // wall ms for M = draft_k + 1 burst pass
    double replay_ms = 0.0;      // wall ms for replay pass (0.0 when full match)
};

// ============================================================================
// Dynamic Schnellspur Controller (Base K in {16, 32, 64}; V4 K in {8, 16, 32})
// ============================================================================

struct Config {
    bool enabled = false;                   // NEFON_SCHNELLSPUR (default 0 until silicon parity)
    int min_match_len = kDefaultMinMatchLen;
    int min_burst_k = kMinBurstK;
    int max_burst_k = kMaxBurstK;
    int v4_min_burst_k = kV4MinBurstK;
    int v4_max_burst_k = kV4MaxBurstK;
    int miss_cooldown_steps = 4;
    int max_cooldown_steps = 16;
    double min_accept_ratio_to_continue = 0.50;
    double accept_ema_alpha = 0.25;
    double timing_ema_alpha = 0.20;
    double baseline_tok_per_ms = kDefaultBaselineTokPerMs;
    double v4_baseline_tok_per_ms = kDefaultV4BaselineTokPerMs;
    double burst_ms_16 = kDefaultBurstMs16;
    double burst_ms_32 = kDefaultBurstMs32;
    double burst_ms_64 = kDefaultBurstMs64;
    double v4_burst_ms_8 = kDefaultV4BurstMs8;
    double v4_burst_ms_16 = kDefaultV4BurstMs16;
    double v4_burst_ms_32 = kDefaultV4BurstMs32;
    double replay_base_ms = 3.8;            // D2D restore + fixed launch overhead
    double replay_scale_ms = 5.1;           // Opus #20 T(L) ≈ 3.6 + 5.1 * L^0.545
    double replay_exponent = 0.545;
    double v4_replay_base_ms = 5.5;         // V4 D2D restore (base + V4 lanes) + fixed launch overhead
    double v4_replay_scale_ms = 7.2;
    bool allow_v4_only_when_inactive = true;
    bool allow_v4_two_stage = false;        // NEFON_SCHNELLSPUR_V4_ROUTE_A (default 0 for clean A/B)
    bool allow_v4_burst = false;            // NEFON_SCHNELLSPUR_V4 (default 0)
    bool allow_sampled_verify = false;      // NEFON_SCHNELLSPUR_SAMPLED (default 0)
    bool use_block_verify_2403 = false;     // Wave-153-E: NEFON_B4_BLOCK_VERIFY_2403 (default 0)
    bool allow_wide_copy_256 = false;       // Wave-153-E: NEFON_SCHNELLSPUR_V2_WIDE_256 (default 0)
};

inline bool parse_env_bool_default_false(const char* s) noexcept {
    if (!s || !s[0]) return false;
    return std::strcmp(s, "1") == 0 ||
           std::strcmp(s, "true") == 0 ||
           std::strcmp(s, "TRUE") == 0 ||
           std::strcmp(s, "on") == 0 ||
           std::strcmp(s, "ON") == 0 ||
           std::strcmp(s, "yes") == 0;
}

inline Config config_from_env() noexcept {
    Config cfg{};
    cfg.enabled = parse_env_bool_default_false(hf::env::get("NEFON_SCHNELLSPUR"));
    cfg.allow_v4_two_stage = parse_env_bool_default_false(hf::env::get("NEFON_SCHNELLSPUR_V4_ROUTE_A"));
    cfg.allow_v4_burst = parse_env_bool_default_false(hf::env::get("NEFON_SCHNELLSPUR_V4"));
    cfg.allow_sampled_verify = parse_env_bool_default_false(hf::env::get("NEFON_SCHNELLSPUR_SAMPLED"));
    cfg.use_block_verify_2403 = parse_env_bool_default_false(hf::env::get("NEFON_B4_BLOCK_VERIFY_2403"));
    cfg.allow_wide_copy_256 = parse_env_bool_default_false(hf::env::get("NEFON_SCHNELLSPUR_V2_WIDE_256"));
    if (const char* mm = hf::env::get("NEFON_SCHNELLSPUR_MIN_MATCH"); mm && mm[0]) {
        cfg.min_match_len = std::clamp(std::atoi(mm), 4, 256);
    }
    if (const char* mk = hf::env::get("NEFON_SCHNELLSPUR_MAX_K"); mk && mk[0]) {
        const int v = std::atoi(mk);
        if (v >= kMaxBurstK)      cfg.max_burst_k = kMaxBurstK;
        else if (v >= kMidBurstK) cfg.max_burst_k = kMidBurstK;
        else                      cfg.max_burst_k = kMinBurstK;
    }
    if (const char* vmk = hf::env::get("NEFON_SCHNELLSPUR_V4_MAX_K"); vmk && vmk[0]) {
        const int v = std::atoi(vmk);
        if (v >= kV4MaxBurstK)      cfg.v4_max_burst_k = kV4MaxBurstK;
        else if (v >= kV4MidBurstK) cfg.v4_max_burst_k = kV4MidBurstK;
        else                        cfg.v4_max_burst_k = kV4MinBurstK;
    }
    return cfg;
}

// Lossless Route A chunk size for verifying draft_ids[off..burst_k-1] via M <= 7 V4 decode graphs.
inline int v4_two_stage_next_step_k(int off, int burst_k, int max_verify_k) noexcept {
    if (off < 0 || off >= burst_k || max_verify_k <= 0) return 0;
    const int rem = burst_k - off;
    const int cap = std::min(max_verify_k, 6);
    return (rem < cap) ? rem : cap;
}

struct GateInput {
    int matched_len = 0;            // Raw match length from PromptSuffixIndex (up to 32+)
    int available_draft_len = 0;    // Draft tokens available after phase-barrier trimming
    int headroom = 0;               // Max draft tokens allowed by ctx / max_new / think_budget (-1 for bonus)
    bool is_sticky_source = false;  // Came from PromptSuffixIndex::query_source continuity
    float temperature = 0.0f;
    bool has_grammar = false;
    bool grammar_speculative_ok = false; // True iff grammar supports speculative per-row masks (!ch_dsg && can_speculate)
    bool has_penalties = false;
    bool has_logit_bias = false;
    bool force_tool_active = false;
    bool v4_enabled = false;
    bool v4_burst_engine_ok = false; // Engine passed can_verify_schnellspur_v4()
    std::string_view effort = "none";
    int active_v4_rows = 0;
    double baseline_tok_per_ms = 0.0; // <= 0 uses cfg.baseline_tok_per_ms (or v4_baseline_tok_per_ms)
};

struct Decision {
    bool trigger = false;
    bool two_stage_v4 = false;      // Route A: verify draft tokens via M<=7 V4 decode graphs (100% exact)
    bool v4_burst = false;          // Wave-89: single-pass V4 2x1/3x1 burst (K in {8, 16, 32})
    bool sampled = false;           // Wave-89: TVD=0 point-mass rejection sampler path
    int burst_k = 0;                // Base: 16/32/64; V4: 8/16/32
    double expected_tokens = 0.0;
    double expected_tok_per_ms = 0.0;
    double est_burst_ms = 0.0;
    SkipReason reason = SkipReason::None;
};

struct Stats {
    uint64_t bursts_attempted = 0;
    uint64_t bursts_accepted_tokens = 0;
    uint64_t bursts_emitted_tokens = 0;
    uint64_t bursts_drafted_tokens = 0;
    uint64_t bursts_aborted = 0;
    uint64_t bursts_full_match = 0;
    uint64_t bursts_partial_match = 0;
    uint64_t bursts_zero_match = 0;
    uint64_t bursts_replayed = 0;
    uint64_t bursts_skipped_cooldown = 0;
    uint64_t bursts_skipped_v4 = 0;
    uint64_t bursts_skipped_gate = 0;
    double total_burst_ms = 0.0;
    double total_replay_ms = 0.0;

    double avg_burst_accept_len() const noexcept {
        return (bursts_attempted > 0)
            ? (static_cast<double>(bursts_accepted_tokens) / static_cast<double>(bursts_attempted))
            : 0.0;
    }

    double accept_rate() const noexcept {
        return (bursts_drafted_tokens > 0)
            ? (static_cast<double>(bursts_accepted_tokens) / static_cast<double>(bursts_drafted_tokens))
            : 0.0;
    }

    double effective_tok_per_ms() const noexcept {
        const double ms = total_burst_ms + total_replay_ms;
        return (ms > 0.0) ? (static_cast<double>(bursts_emitted_tokens) / ms) : 0.0;
    }
};

class SchnellspurController {
public:
    explicit SchnellspurController(Config cfg = config_from_env()) noexcept
        : cfg_(cfg), wide_copy_ctrl_(cfg.allow_wide_copy_256) {
        init_costs();
    }

    w153e::SchnellspurV2WideCopyController& wide_copy_ctrl() noexcept { return wide_copy_ctrl_; }
    const w153e::SchnellspurV2WideCopyController& wide_copy_ctrl() const noexcept { return wide_copy_ctrl_; }

    void reset_session() noexcept {
        cooldown_remaining_ = 0;
        consecutive_full_matches_ = 0;
        consecutive_misses_ = 0;
        // Keep learned hardware burst timings & stats across session resets only if caller doesn't call reset_all().
    }

    void reset_all() noexcept {
        reset_session();
        stats_ = Stats{};
        ema_accept_ratio_ = 0.0;
        has_ema_ = false;
        init_costs();
    }

    const Config& config() const noexcept { return cfg_; }
    void set_config(const Config& cfg) noexcept {
        cfg_ = cfg;
        wide_copy_ctrl_.set_enabled(cfg.allow_wide_copy_256);
        init_costs();
    }
    bool enabled() const noexcept { return cfg_.enabled; }
    const Stats& stats() const noexcept { return stats_; }
    int cooldown_remaining() const noexcept { return cooldown_remaining_; }
    int consecutive_full_matches() const noexcept { return consecutive_full_matches_; }
    double ema_accept_ratio() const noexcept { return has_ema_ ? ema_accept_ratio_ : 0.0; }

    double estimate_burst_ms(int burst_k, bool v4_burst = false) const noexcept {
        return v4_burst ? v4_burst_ms_[idx_for_v4_k(burst_k)] : burst_ms_[idx_for_k(burst_k)];
    }

    double estimate_replay_ms(double replay_len, bool v4_burst = false) const noexcept {
        const double l = std::max(1.0, replay_len);
        const double base = v4_burst ? cfg_.v4_replay_base_ms : cfg_.replay_base_ms;
        const double scale = v4_burst ? cfg_.v4_replay_scale_ms : cfg_.replay_scale_ms;
        return base + scale * std::pow(l, cfg_.replay_exponent);
    }

    // Current Lean-4 doubling ceiling: Base 16 -> 32 -> 64; V4 8 -> 16 -> 32.
    int current_doubling_cap(bool v4_burst = false) const noexcept {
        const int min_k = v4_burst ? cfg_.v4_min_burst_k : cfg_.min_burst_k;
        const int max_k = v4_burst ? cfg_.v4_max_burst_k : cfg_.max_burst_k;
        const uint64_t dk = doubling_draft_len(min_k, std::min(consecutive_full_matches_, 8));
        const uint64_t cap = static_cast<uint64_t>(std::max(min_k, max_k));
        int eff = static_cast<int>(std::min(dk, cap));
        if (v4_burst && has_ema_ && stats_.bursts_attempted >= 2 && ema_accept_ratio_ < 0.70) {
            eff = std::max(min_k, eff / 2);
        }
        return eff;
    }

    Decision evaluate(const GateInput& in) noexcept {
        Decision d{};
        if (!cfg_.enabled) {
            d.reason = SkipReason::Disabled;
            return d;
        }
        const bool is_sampled = (in.temperature > 0.0f);
        if (is_sampled && !cfg_.allow_sampled_verify) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::NonGreedyUnsupported;
            return d;
        }
        if (in.has_grammar && !(cfg_.allow_sampled_verify && in.grammar_speculative_ok)) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::GrammarActive;
            return d;
        }
        if (in.has_penalties && !cfg_.allow_sampled_verify) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::PenaltiesActive;
            return d;
        }
        if (in.has_logit_bias && !cfg_.allow_sampled_verify) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::LogitBiasActive;
            return d;
        }
        if (in.force_tool_active) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::ForceToolActive;
            return d;
        }
        const bool v4_active_for_req = in.v4_enabled && in.effort != "none" && in.active_v4_rows > 0;
        bool use_two_stage_v4 = false;
        bool use_v4_burst = false;
        if (!v4_effort_allowed(in.v4_enabled, in.effort, in.active_v4_rows,
                               cfg_.allow_v4_only_when_inactive)) {
            if (cfg_.allow_v4_burst && in.v4_burst_engine_ok && v4_active_for_req) {
                use_v4_burst = true;
            } else if (cfg_.allow_v4_two_stage && v4_active_for_req &&
                       !is_sampled && !in.has_grammar && !in.has_penalties && !in.has_logit_bias) {
                use_two_stage_v4 = true;
            } else {
                ++stats_.bursts_skipped_v4;
                d.reason = SkipReason::V4Guard;
                return d;
            }
        }
        if (cooldown_remaining_ > 0) {
            ++stats_.bursts_skipped_cooldown;
            d.reason = SkipReason::Cooldown;
            return d;
        }
        if (in.matched_len < cfg_.min_match_len) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::MatchTooShort;
            return d;
        }
        const int eff_min_k = use_v4_burst ? cfg_.v4_min_burst_k : cfg_.min_burst_k;
        const int eff_max_k = use_v4_burst ? cfg_.v4_max_burst_k : cfg_.max_burst_k;
        if (in.available_draft_len < eff_min_k) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::DraftTooShort;
            return d;
        }
        if (in.headroom < eff_min_k) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::InsufficientHeadroom;
            return d;
        }

        const int hard_cap = std::min({eff_max_k, in.available_draft_len, in.headroom});
        const int dbl_cap = in.is_sticky_source
            ? current_doubling_cap(use_v4_burst)
            : ((has_ema_ && ema_accept_ratio_ >= 0.90 && stats_.bursts_attempted >= 2)
                   ? std::max(eff_min_k, current_doubling_cap(use_v4_burst))
                   : eff_min_k);
        const int eff_cap = std::min(hard_cap, dbl_cap);
        const bool use_sampled_path =
            cfg_.allow_sampled_verify &&
            (is_sampled || in.has_grammar || in.has_penalties || in.has_logit_bias);

        if (use_two_stage_v4) {
            int chosen_k = 0;
            for (int cand_k : kBurstKCandidates) {
                if (cand_k >= cfg_.min_burst_k && cand_k <= eff_cap) {
                    chosen_k = cand_k;
                }
            }
            if (chosen_k < cfg_.min_burst_k) {
                ++stats_.bursts_skipped_gate;
                d.reason = SkipReason::InsufficientHeadroom;
                return d;
            }
            Decision best{};
            best.trigger = true;
            best.two_stage_v4 = true;
            best.burst_k = chosen_k;
            best.reason = SkipReason::None;
            return best;
        }

        const double default_base = use_v4_burst ? cfg_.v4_baseline_tok_per_ms : cfg_.baseline_tok_per_ms;
        const double base_tpm = (in.baseline_tok_per_ms > 0.0 && std::isfinite(in.baseline_tok_per_ms))
            ? in.baseline_tok_per_ms
            : default_base;

        // Per-token survival estimate blends Opus #20 empirical prior with observed Schnellspur EMA.
        const double prior_q = prior_token_survival_for_match_len(in.matched_len);
        double q = prior_q;
        if (has_ema_) {
            const double ema_q = std::clamp(ema_accept_ratio_, 0.50, 0.999);
            const double w = std::min(0.75, 0.25 * static_cast<double>(stats_.bursts_attempted));
            q = (1.0 - w) * prior_q + w * ema_q;
        }
        if (consecutive_full_matches_ >= 1) {
            q = std::max(q, 0.985);
        }

        Decision best{};
        best.reason = SkipReason::BelowBreakEven;
        double best_tpm = base_tpm;

        const auto& cands = use_v4_burst ? kV4BurstKCandidates : kBurstKCandidates;
        for (int cand_k : cands) {
            if (cand_k < eff_min_k || cand_k > eff_cap) continue;
            const double exp_tok = expected_burst_emitted_tokens(cand_k, q);
            const double p_full = std::pow(std::clamp(q, 0.0, 1.0), static_cast<double>(cand_k));
            const double p_miss = 1.0 - p_full;
            const double est_b_ms = estimate_burst_ms(cand_k, use_v4_burst);
            const double est_r_ms = (p_miss > 1e-6)
                ? (p_miss * estimate_replay_ms(expected_replay_len_given_miss(cand_k, q), use_v4_burst))
                : 0.0;
            const double est_total_ms = est_b_ms + est_r_ms;
            if (!(est_total_ms > 0.0)) continue;
            const double tpm = exp_tok / est_total_ms;
            if (tpm > best_tpm) {
                best_tpm = tpm;
                best.trigger = true;
                best.v4_burst = use_v4_burst;
                best.sampled = use_sampled_path;
                best.burst_k = cand_k;
                best.expected_tokens = exp_tok;
                best.expected_tok_per_ms = tpm;
                best.est_burst_ms = est_b_ms;
                best.reason = SkipReason::None;
            }
        }
        if (!best.trigger) {
            ++stats_.bursts_skipped_gate;
        }
        return best;
    }

    // Call on every non-burst decode step so cooldown expires cleanly.
    void tick_non_burst_step() noexcept {
        if (cooldown_remaining_ > 0) --cooldown_remaining_;
    }

    void record_outcome(
        int draft_k,
        int accepted_len,
        double burst_ms,
        double replay_ms,
        bool truncated_early = false,
        bool v4_burst = false) noexcept
    {
        if (draft_k <= 0) return;
        const int a = std::clamp(accepted_len, 0, draft_k);
        ++stats_.bursts_attempted;
        stats_.bursts_drafted_tokens += static_cast<uint64_t>(draft_k);
        stats_.bursts_accepted_tokens += static_cast<uint64_t>(a);
        stats_.bursts_emitted_tokens += static_cast<uint64_t>(a + 1);
        if (burst_ms > 0.0 && std::isfinite(burst_ms)) {
            stats_.total_burst_ms += burst_ms;
            const double alpha = std::clamp(cfg_.timing_ema_alpha, 0.01, 1.0);
            if (v4_burst) {
                const size_t idx = idx_for_v4_k(draft_k);
                v4_burst_ms_[idx] = (1.0 - alpha) * v4_burst_ms_[idx] + alpha * burst_ms;
            } else {
                const size_t idx = idx_for_k(draft_k);
                burst_ms_[idx] = (1.0 - alpha) * burst_ms_[idx] + alpha * burst_ms;
            }
        }
        if (replay_ms > 0.0 && std::isfinite(replay_ms)) {
            stats_.total_replay_ms += replay_ms;
        }

        const double ratio = static_cast<double>(a) / static_cast<double>(draft_k);
        if (!has_ema_) {
            ema_accept_ratio_ = ratio;
            has_ema_ = true;
        } else {
            const double alpha = std::clamp(cfg_.accept_ema_alpha, 0.01, 1.0);
            ema_accept_ratio_ = (1.0 - alpha) * ema_accept_ratio_ + alpha * ratio;
        }

        if (a == draft_k && !truncated_early) {
            ++stats_.bursts_full_match;
            ++consecutive_full_matches_;
            consecutive_misses_ = 0;
            cooldown_remaining_ = 0;
        } else if (a == 0) {
            ++stats_.bursts_zero_match;
            ++stats_.bursts_replayed;
            consecutive_full_matches_ = 0;
            ++consecutive_misses_;
            const int shift = std::min(consecutive_misses_ - 1, 2);
            cooldown_remaining_ = std::min(cfg_.max_cooldown_steps, cfg_.miss_cooldown_steps << shift);
        } else {
            ++stats_.bursts_partial_match;
            if (a < draft_k || truncated_early) ++stats_.bursts_replayed;
            consecutive_full_matches_ = 0;
            if (ratio < cfg_.min_accept_ratio_to_continue * 0.5 || truncated_early) {
                ++consecutive_misses_;
                const int shift = std::min(consecutive_misses_ - 1, 2);
                cooldown_remaining_ = std::min(cfg_.max_cooldown_steps, cfg_.miss_cooldown_steps << shift);
            } else {
                consecutive_misses_ = 0;
                cooldown_remaining_ = 0;
            }
        }
    }

    void record_abort() noexcept {
        ++stats_.bursts_aborted;
        consecutive_full_matches_ = 0;
        ++consecutive_misses_;
        const int shift = std::min(consecutive_misses_ - 1, 2);
        cooldown_remaining_ = std::min(cfg_.max_cooldown_steps, cfg_.miss_cooldown_steps << shift);
    }

private:
    static constexpr size_t idx_for_k(int burst_k) noexcept {
        if (burst_k >= kMaxBurstK) return 2u;
        if (burst_k >= kMidBurstK) return 1u;
        return 0u;
    }

    static constexpr size_t idx_for_v4_k(int burst_k) noexcept {
        if (burst_k >= kV4MaxBurstK) return 2u;
        if (burst_k >= kV4MidBurstK) return 1u;
        return 0u;
    }

    void init_costs() noexcept {
        burst_ms_[0] = cfg_.burst_ms_16;
        burst_ms_[1] = cfg_.burst_ms_32;
        burst_ms_[2] = cfg_.burst_ms_64;
        v4_burst_ms_[0] = cfg_.v4_burst_ms_8;
        v4_burst_ms_[1] = cfg_.v4_burst_ms_16;
        v4_burst_ms_[2] = cfg_.v4_burst_ms_32;
    }

    Config cfg_{};
    Stats stats_{};
    std::array<double, 3> burst_ms_ = {kDefaultBurstMs16, kDefaultBurstMs32, kDefaultBurstMs64};
    std::array<double, 3> v4_burst_ms_ = {kDefaultV4BurstMs8, kDefaultV4BurstMs16, kDefaultV4BurstMs32};
    double ema_accept_ratio_ = 0.0;
    bool has_ema_ = false;
    int cooldown_remaining_ = 0;
    int consecutive_full_matches_ = 0;
    int consecutive_misses_ = 0;
    w153e::SchnellspurV2WideCopyController wide_copy_ctrl_{false};
};

}  // namespace schnellspur
}  // namespace nemochonk
}  // namespace hf
