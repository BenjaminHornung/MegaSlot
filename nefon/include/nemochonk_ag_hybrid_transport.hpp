#pragma once

// ============================================================================
// Invention AG — AG-Hybrid-Transport (Position-Free NoPE-DSA Suffix Reuse)
//
// Pure C++20 header (zero CUDA/HIP dependencies) shared by:
//   - nefon/include/nemochonk_engine.hpp
//   - nefon/csrc/nemochonk/nemochonk_engine.cu
//   - nefon/tests/test_w97_ag_transport_b4_cow_cpu.cpp
//
// Strictly gated by NEFON_AG_HYBRID_TRANSPORT=1 (default "0").
// When disabled, callers observe 0 B RAM/VRAM overhead and 100% base behavior.
//
// Core mathematical contract (Invention AG, CoreV8Wave16FrontierProofs AG1-AG5):
//   - All 8 NemoChonk attention layers are strictly position-free NoPE-DSA
//     (rope_head_dim = 0, match_nope = true), so relocating unchanged suffix
//     KV (256 B/tok/L) + IdxK (72 B/tok/L) from p -> p' incurs exact 0.000 RoPE
//     phase drift (both dst < src, dst == src, and dst > src).
//   - A bounded causal GDP-H3 healing window W_heal >= 64 (default 512) runs
//     immediately after the edited span [P, T_new - S) so fast/medium GDP
//     heads converge before the transported unchanged tail.
//   - All eligibility gates fail closed cleanly to exact prefix-cache (P only).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace ag_hybrid {

inline constexpr int      kMinHealWindowTokens      = 64;
inline constexpr int      kMaxHealWindowTokens      = 4096;
inline constexpr int      kDefaultHealWindowTokens  = 512;
inline constexpr double   kMinMaxEditRatio          = 0.01;
inline constexpr double   kMaxMaxEditRatio          = 0.35;
inline constexpr double   kDefaultMaxEditRatio      = 0.10;
inline constexpr double   kDefaultMaxDeltaKld       = 0.005;
inline constexpr double   kAlphaLocalMax            = 0.95;
inline constexpr double   kAlphaUnsafeMin           = 0.995;
inline constexpr int      kMinWindowAlpha95         = 256;
inline constexpr double   kMaxRatioAlpha95          = 0.10;
inline constexpr int      kMinWindowAlpha985        = 512;
inline constexpr double   kMaxRatioAlpha985         = 0.02;
inline constexpr int      kRejectWindowAlpha995     = 1024;
inline constexpr size_t   kMinSuffixSavingsTokens   = 1024u;
inline constexpr size_t   kDefaultMaxDirectChunks   = 64u;
inline constexpr size_t   kStagingTileRows          = 4096u;
inline constexpr size_t   kNopeDsaKvBytesPerTokL    = 256u;
inline constexpr size_t   kNopeDsaIdxBytesPerTokL   = 72u;
inline constexpr int      kCoreNopeDsaLayers        = 8;

enum class CopyOrder : uint8_t {
    None     = 0, // dst_start == src_start or count == 0 (zero-copy!)
    Forward  = 1, // dst_start < src_start (copy ascending)
    Backward = 2, // dst_start > src_start (copy descending)
};

struct AgHybridConfig {
    bool   enabled                  = false;
    int    heal_window_tokens       = kDefaultHealWindowTokens;
    double max_edit_ratio           = kDefaultMaxEditRatio;
    bool   monoid_teleport_enabled  = false;
    int    monoid_anchor_heads      = 79;
    // Wave-144-C / N91-Inv25A: opt-in fail-closed (alpha, max_r, delta_kld) guard.
    // Default false preserves 100% legacy behavior for all existing callers.
    bool   alpha_dkld_guard_enabled = false;
    bool   has_measured_alpha       = false;
    double measured_alpha           = std::numeric_limits<double>::quiet_NaN();
    bool   has_measured_delta_kld   = false;
    double measured_delta_kld       = std::numeric_limits<double>::quiet_NaN();
    double max_allowed_delta_kld    = kDefaultMaxDeltaKld;
};

struct AlphaDkldGuardConfig {
    bool   enabled          = false;
    double max_delta_kld    = kDefaultMaxDeltaKld;
    double alpha_local_max  = kAlphaLocalMax;
    double alpha_unsafe_min = kAlphaUnsafeMin;
    int    min_w_alpha_95   = kMinWindowAlpha95;
    double max_r_alpha_95   = kMaxRatioAlpha95;
    int    min_w_alpha_985  = kMinWindowAlpha985;
    double max_r_alpha_985  = kMaxRatioAlpha985;
    int    reject_w_alpha_995 = kRejectWindowAlpha995;
};

struct AlphaDkldGuardInput {
    bool   has_alpha      = false;
    double alpha          = std::numeric_limits<double>::quiet_NaN();
    bool   has_max_r      = false;
    double max_r          = std::numeric_limits<double>::quiet_NaN();
    bool   has_delta_kld  = false;
    double delta_kld      = std::numeric_limits<double>::quiet_NaN();
    bool   has_edit_ratio = false;
    double edit_ratio     = std::numeric_limits<double>::quiet_NaN();
    int    w_actual       = 0;
};

struct AlphaDkldGuardDecision {
    bool        allowed = false;
    const char* reason  = "guard_disabled";
};

inline AlphaDkldGuardDecision evaluate_alpha_dkld_guard(
    const AlphaDkldGuardConfig& cfg,
    const AlphaDkldGuardInput& in) noexcept
{
    if (!cfg.enabled) {
        return AlphaDkldGuardDecision{true, "guard_disabled"};
    }
    if (!std::isfinite(cfg.max_delta_kld) || cfg.max_delta_kld < 0.0 ||
        !std::isfinite(cfg.alpha_local_max) || !std::isfinite(cfg.alpha_unsafe_min) ||
        cfg.alpha_local_max <= 0.0 || cfg.alpha_unsafe_min > 1.0 ||
        cfg.alpha_local_max >= cfg.alpha_unsafe_min) {
        return AlphaDkldGuardDecision{false, "guard_config_invalid"};
    }
    if (!in.has_alpha || !std::isfinite(in.alpha) || in.alpha <= 0.0 || in.alpha > 1.0) {
        return AlphaDkldGuardDecision{false, "alpha_invalid"};
    }
    if (!in.has_max_r || !std::isfinite(in.max_r) ||
        in.max_r < kMinMaxEditRatio || in.max_r > kMaxMaxEditRatio) {
        return AlphaDkldGuardDecision{false, "max_r_invalid"};
    }
    if (!in.has_delta_kld || !std::isfinite(in.delta_kld) || in.delta_kld < 0.0) {
        return AlphaDkldGuardDecision{false, "delta_kld_invalid"};
    }
    if (in.delta_kld > cfg.max_delta_kld) {
        return AlphaDkldGuardDecision{false, "delta_kld_exceeded"};
    }
    if (in.w_actual <= 0) {
        return AlphaDkldGuardDecision{false, "window_invalid"};
    }
    const double eff_r = in.has_edit_ratio ? in.edit_ratio : in.max_r;
    if (!std::isfinite(eff_r) || eff_r < 0.0) {
        return AlphaDkldGuardDecision{false, "edit_ratio_invalid"};
    }
    if (in.alpha >= cfg.alpha_unsafe_min && in.w_actual <= cfg.reject_w_alpha_995) {
        return AlphaDkldGuardDecision{false, "alpha_995_unsafe_window"};
    }
    if (in.alpha > cfg.alpha_local_max) {
        if (eff_r > cfg.max_r_alpha_985 || in.w_actual < cfg.min_w_alpha_985) {
            return AlphaDkldGuardDecision{false, "alpha_985_exceeds_safe_r_or_w"};
        }
    } else {
        if (eff_r > cfg.max_r_alpha_95 || in.w_actual < cfg.min_w_alpha_95) {
            return AlphaDkldGuardDecision{false, "alpha_95_window_or_ratio"};
        }
    }
    return AlphaDkldGuardDecision{true, "ok"};
}

struct AgHybridGates {
    bool kv_logm_has_active_merges = false; // W95-T3 fail-closed
    bool batch_slab_mode           = false; // single-sequence only
    bool v4_state_mismatch         = false; // V4 macro depth/class mismatch
    bool nope_dsa_invariant        = true;  // 0-RoPE on all 8 NoPE-DSA layers
    bool has_multimodal_media      = false; // fail closed on [IMG]/[AUD] spans
    bool in_guest_mode             = false;
    bool mtp_window_active         = false;
    bool rqbalsa18_morphed         = false; // avoid clobbering 18 B morphed hot tier
};

struct TransportCopyChunk {
    size_t src_start = 0;
    size_t dst_start = 0;
    size_t count     = 0;
};

struct TransportCopyRange {
    size_t    src_start     = 0;
    size_t    dst_start     = 0;
    size_t    count         = 0;
    CopyOrder order         = CopyOrder::None;
    bool      overlaps      = false;
    bool      needs_staging = false;
    std::vector<TransportCopyChunk> safe_chunks; // strictly non-overlapping copy order
};

struct AgHybridStats {
    bool     enabled                = false;
    int      heal_window_tokens     = kDefaultHealWindowTokens;
    double   max_edit_ratio         = kDefaultMaxEditRatio;
    uint64_t hits                   = 0;
    uint64_t rejects                = 0;
    uint64_t saved_tokens           = 0;
    uint64_t transported_tokens     = 0;
    uint64_t last_saved_tokens      = 0;
    uint64_t last_recompute_tokens  = 0;
    const char* last_reason         = "disabled";
};

struct AgHybridPlan {
    bool        eligible               = false;
    const char* reason                 = "disabled";

    size_t old_len                     = 0;
    size_t new_len                     = 0;
    size_t common_prefix_len           = 0; // P = LCP(old, new)
    size_t common_suffix_len           = 0; // S = LCSuffix(old[P..), new[P..))

    size_t old_edit_start              = 0; // P
    size_t old_edit_end                = 0; // T_old - S
    size_t new_edit_start              = 0; // P
    size_t new_edit_end                = 0; // T_new - S
    size_t old_edit_len                = 0;
    size_t new_edit_len                = 0;
    size_t max_edit_len                = 0;
    double edit_ratio                  = 0.0;

    size_t heal_window_tokens          = 0; // W_heal = min(S, cfg.heal_window_tokens)
    size_t heal_start                  = 0; // new_edit_end
    size_t heal_end                    = 0; // new_edit_end + W_heal

    size_t transported_tokens          = 0; // S - W_heal
    size_t recompute_tokens            = 0; // new_edit_len + W_heal
    size_t baseline_suffix_tokens      = 0; // T_new - P (what exact prefix-cache must prefill)
    size_t saved_tokens                = 0; // additional tokens saved beyond exact P
    size_t total_reused_tokens         = 0; // P + transported_tokens
    double suffix_speedup_ratio        = 1.0; // baseline_suffix_tokens / recompute_tokens
    double full_prompt_speedup_ratio   = 1.0; // T_new / recompute_tokens (when P is cached)
    size_t edit_hunk_count             = 0; // 1 for single contiguous edit; >1 for bounded multi-hunk
    bool   monoid_teleport_eligible    = false; // Wave-100 T5 / AG-Monoid opt-in flag
    int    monoid_anchor_heads         = 0;

    // Exact [src_start, dst_start, count] transport range for unchanged NoPE-DSA KV + IdxK
    // rows: [T_old - S + W_heal .. T_old) -> [T_new - S + W_heal .. T_new).
    TransportCopyRange kv_range{};
    TransportCopyRange idx_range{};
};

inline int clamp_heal_window_tokens(int raw) noexcept {
    return std::clamp(raw, kMinHealWindowTokens, kMaxHealWindowTokens);
}

inline double clamp_max_edit_ratio(double raw) noexcept {
    if (!std::isfinite(raw)) return kDefaultMaxEditRatio;
    return std::clamp(raw, kMinMaxEditRatio, kMaxMaxEditRatio);
}

inline TransportCopyRange build_transport_range(
    size_t src_start,
    size_t dst_start,
    size_t count,
    size_t max_direct_chunks = kDefaultMaxDirectChunks)
{
    TransportCopyRange r{};
    r.src_start = src_start;
    r.dst_start = dst_start;
    r.count     = count;

    if (count == 0u || src_start == dst_start) {
        r.order = CopyOrder::None;
        return r;
    }

    r.order = (dst_start < src_start) ? CopyOrder::Forward : CopyOrder::Backward;
    const size_t dist = (dst_start < src_start) ? (src_start - dst_start) : (dst_start - src_start);
    r.overlaps = (dist < count);

    if (!r.overlaps) {
        r.safe_chunks.push_back(TransportCopyChunk{src_start, dst_start, count});
        return r;
    }

    // Overlapping ranges: split into strictly non-overlapping chunks of size <= dist
    // in Forward (ascending) or Backward (descending) order. If dist is tiny so the
    // chunk count would exceed max_direct_chunks, flag needs_staging for tiled copy.
    const size_t n_chunks = (count + dist - 1u) / dist;
    if (n_chunks > std::max<size_t>(1u, max_direct_chunks)) {
        r.needs_staging = true;
        return r;
    }

    r.safe_chunks.reserve(n_chunks);
    if (r.order == CopyOrder::Forward) {
        size_t done = 0;
        while (done < count) {
            const size_t n = std::min(dist, count - done);
            r.safe_chunks.push_back(TransportCopyChunk{src_start + done, dst_start + done, n});
            done += n;
        }
    } else {
        size_t rem = count;
        while (rem > 0u) {
            const size_t n = std::min(dist, rem);
            rem -= n;
            r.safe_chunks.push_back(TransportCopyChunk{src_start + rem, dst_start + rem, n});
        }
    }
    return r;
}

// Compute an upper-bounded edit hunk count inside [P, end) by detecting short
// unchanged anchor runs (>= min_anchor tokens) between divergent edits. Runs in O(edit_len).
inline size_t count_bounded_edit_hunks(
    const int64_t* old_toks,
    size_t old_len,
    const int64_t* new_toks,
    size_t new_len,
    size_t p,
    size_t s,
    size_t min_anchor = 16u) noexcept
{
    const size_t old_e = old_len - p - s;
    const size_t new_e = new_len - p - s;
    if (old_e == 0u && new_e == 0u) return 0u;
    if (old_e != new_e) return 1u; // length-changing span: conservative single bounded hunk

    size_t hunks = 0;
    bool in_diff = false;
    size_t same_run = 0;
    for (size_t i = 0; i < old_e; ++i) {
        if (old_toks[p + i] != new_toks[p + i]) {
            if (!in_diff) {
                ++hunks;
                in_diff = true;
            }
            same_run = 0;
        } else if (in_diff) {
            ++same_run;
            if (same_run >= min_anchor) {
                in_diff = false;
            }
        }
    }
    return (hunks == 0u) ? 1u : hunks;
}

// Deterministic O(T) Single-Edit / Bounded-Multi-Hunk AG-Hybrid-Transport planner.
// Computes exact P = LCP(old, new) and S = LCSuffix(old[P..), new[P..)).
// Fails closed cleanly on every invalid input or safety gate violation.
inline AgHybridPlan plan_ag_hybrid_transport(
    const int64_t* old_toks,
    size_t old_len,
    const int64_t* new_toks,
    size_t new_len,
    const AgHybridConfig& cfg,
    const AgHybridGates& gates = {})
{
    AgHybridPlan plan{};
    plan.old_len = old_len;
    plan.new_len = new_len;

    if (!cfg.enabled) {
        plan.reason = "disabled";
        return plan;
    }
    if (gates.kv_logm_has_active_merges) {
        plan.reason = "kv_logm_active_merges";
        return plan;
    }
    if (gates.batch_slab_mode) {
        plan.reason = "batch_slab_mode";
        return plan;
    }
    if (gates.v4_state_mismatch) {
        plan.reason = "v4_state_mismatch";
        return plan;
    }
    if (!gates.nope_dsa_invariant) {
        plan.reason = "nope_dsa_invariant_violated";
        return plan;
    }
    if (gates.has_multimodal_media) {
        plan.reason = "multimodal_media_disabled";
        return plan;
    }
    if (gates.in_guest_mode) {
        plan.reason = "guest_mode_disabled";
        return plan;
    }
    if (gates.mtp_window_active) {
        plan.reason = "mtp_window_disabled";
        return plan;
    }
    if (gates.rqbalsa18_morphed) {
        plan.reason = "rqbalsa18_morphed";
        return plan;
    }
    if (!old_toks || !new_toks || old_len == 0u || new_len == 0u) {
        plan.reason = "empty_prompt";
        return plan;
    }
    if (cfg.heal_window_tokens < kMinHealWindowTokens ||
        cfg.heal_window_tokens > kMaxHealWindowTokens) {
        plan.reason = "heal_window_out_of_range";
        return plan;
    }
    if (!std::isfinite(cfg.max_edit_ratio) ||
        cfg.max_edit_ratio < kMinMaxEditRatio ||
        cfg.max_edit_ratio > kMaxMaxEditRatio) {
        plan.reason = "max_edit_ratio_out_of_range";
        return plan;
    }

    // 1. Exact common prefix P = LCP(old_toks, new_toks) in O(min(T_old, T_new)).
    const size_t min_len = std::min(old_len, new_len);
    size_t p = 0;
    while (p < min_len && old_toks[p] == new_toks[p]) {
        ++p;
    }
    plan.common_prefix_len = p;

    if (p == old_len && p == new_len) {
        plan.reason = "identical_prompts";
        return plan;
    }

    // 2. Exact common suffix S = LCSuffix(old_toks[P..), new_toks[P..)) in O(min_rem).
    const size_t max_suffix = std::min(old_len - p, new_len - p);
    size_t s = 0;
    while (s < max_suffix &&
           old_toks[old_len - 1u - s] == new_toks[new_len - 1u - s]) {
        ++s;
    }
    plan.common_suffix_len = s;

    plan.old_edit_start = p;
    plan.old_edit_end   = old_len - s;
    plan.new_edit_start = p;
    plan.new_edit_end   = new_len - s;
    plan.old_edit_len   = plan.old_edit_end - p;
    plan.new_edit_len   = plan.new_edit_end - p;
    plan.max_edit_len   = std::max(plan.old_edit_len, plan.new_edit_len);

    // 3. Edit ratio gate: max(len(old_edit), len(new_edit)) / max(T_old, T_new) <= max_edit_ratio.
    const size_t max_len = std::max(old_len, new_len);
    plan.edit_ratio = static_cast<double>(plan.max_edit_len) / static_cast<double>(max_len);
    if (plan.edit_ratio > cfg.max_edit_ratio) {
        plan.reason = "edit_ratio_exceeded";
        return plan;
    }

    // 4. Healing window & meaningful suffix-savings gate: S > W_heal + 1024.
    const size_t w_heal = std::min(s, static_cast<size_t>(cfg.heal_window_tokens));
    plan.heal_window_tokens = w_heal;
    plan.heal_start         = plan.new_edit_end;
    plan.heal_end           = plan.new_edit_end + w_heal;
    if (w_heal < static_cast<size_t>(kMinHealWindowTokens)) {
        plan.reason = "heal_window_too_short";
        return plan;
    }
    if (s <= w_heal + kMinSuffixSavingsTokens) {
        plan.reason = "suffix_too_short";
        return plan;
    }

    // 4b. Wave-144-C / N91-Inv25A: optional fail-closed (alpha, max_r, delta_kld) guard.
    if (cfg.alpha_dkld_guard_enabled) {
        AlphaDkldGuardConfig gcfg{};
        gcfg.enabled       = true;
        gcfg.max_delta_kld = cfg.max_allowed_delta_kld;
        AlphaDkldGuardInput gin{};
        gin.has_alpha      = cfg.has_measured_alpha;
        gin.alpha          = cfg.measured_alpha;
        gin.has_max_r      = true;
        gin.max_r          = cfg.max_edit_ratio;
        gin.has_delta_kld  = cfg.has_measured_delta_kld;
        gin.delta_kld      = cfg.measured_delta_kld;
        gin.has_edit_ratio = true;
        gin.edit_ratio     = plan.edit_ratio;
        gin.w_actual       = static_cast<int>(std::min<size_t>(
            w_heal, static_cast<size_t>(std::numeric_limits<int>::max())));
        const AlphaDkldGuardDecision gd = evaluate_alpha_dkld_guard(gcfg, gin);
        if (!gd.allowed) {
            plan.reason = gd.reason;
            return plan;
        }
    }

    // 5. Compute savings and exact overlap-safe NoPE-DSA KV + IdxK transport range.
    const size_t transported = s - w_heal;
    const size_t old_tail_start = old_len - s + w_heal;
    const size_t new_tail_start = new_len - s + w_heal;
    const size_t recompute = plan.new_edit_len + w_heal;
    const size_t baseline_suffix = new_len - p;

    plan.transported_tokens        = transported;
    plan.recompute_tokens          = recompute;
    plan.baseline_suffix_tokens    = baseline_suffix;
    plan.saved_tokens              = transported;
    plan.total_reused_tokens       = p + transported;
    plan.suffix_speedup_ratio      = (recompute > 0u)
        ? (static_cast<double>(baseline_suffix) / static_cast<double>(recompute))
        : static_cast<double>(baseline_suffix);
    plan.full_prompt_speedup_ratio = (recompute > 0u)
        ? (static_cast<double>(new_len) / static_cast<double>(recompute))
        : static_cast<double>(new_len);
    plan.edit_hunk_count = count_bounded_edit_hunks(old_toks, old_len, new_toks, new_len, p, s);

    plan.kv_range  = build_transport_range(old_tail_start, new_tail_start, transported);
    plan.idx_range = plan.kv_range;
    plan.monoid_teleport_eligible =
        cfg.monoid_teleport_enabled &&
        cfg.monoid_anchor_heads >= 1 &&
        cfg.monoid_anchor_heads <= 768;
    plan.monoid_anchor_heads = plan.monoid_teleport_eligible ? cfg.monoid_anchor_heads : 0;
    plan.eligible  = true;
    plan.reason    = "ok";
    return plan;
}

inline AgHybridPlan plan_ag_hybrid_transport(
    const std::vector<int64_t>& old_toks,
    const std::vector<int64_t>& new_toks,
    const AgHybridConfig& cfg,
    const AgHybridGates& gates = {})
{
    return plan_ag_hybrid_transport(
        old_toks.data(), old_toks.size(),
        new_toks.data(), new_toks.size(),
        cfg, gates);
}

// Overlap-safe host row transport for a flat [num_layers][layer_stride_bytes] buffer.
// Handles dst < src, dst == src (0 B moved), and dst > src identically to memmove.
inline bool execute_host_layer_transport(
    uint8_t* base_ptr,
    int num_layers,
    size_t layer_stride_bytes,
    size_t row_bytes,
    const TransportCopyRange& range) noexcept
{
    if (range.order == CopyOrder::None || range.count == 0u || num_layers <= 0 || row_bytes == 0u) {
        return true;
    }
    if (!base_ptr) return false;
    const size_t copy_bytes = range.count * row_bytes;
    const size_t src_off = range.src_start * row_bytes;
    const size_t dst_off = range.dst_start * row_bytes;
    if (src_off + copy_bytes > layer_stride_bytes || dst_off + copy_bytes > layer_stride_bytes) {
        return false;
    }
    for (int l = 0; l < num_layers; ++l) {
        uint8_t* layer = base_ptr + static_cast<size_t>(l) * layer_stride_bytes;
        std::memmove(layer + dst_off, layer + src_off, copy_bytes);
    }
    return true;
}

// Overlap-safe device/callback transport for a flat [num_layers][layer_stride_bytes] buffer.
// Uses strictly non-overlapping sub-chunks when safe_chunks is populated, and falls back to
// bounded host-tile staging when |dst - src| is tiny so memcpy/cudaMemcpyAsync never overlaps
// and never issues O(T) tiny launches.
template <typename CopyChunkFn, typename StageTileFn>
inline bool execute_overlap_safe_layer_transport(
    int num_layers,
    size_t layer_stride_bytes,
    size_t row_bytes,
    const TransportCopyRange& range,
    CopyChunkFn&& copy_chunk_fn,
    StageTileFn&& stage_tile_fn)
{
    if (range.order == CopyOrder::None || range.count == 0u || num_layers <= 0 || row_bytes == 0u) {
        return true;
    }
    const size_t copy_bytes = range.count * row_bytes;
    const size_t src_off = range.src_start * row_bytes;
    const size_t dst_off = range.dst_start * row_bytes;
    if (src_off + copy_bytes > layer_stride_bytes || dst_off + copy_bytes > layer_stride_bytes) {
        return false;
    }
    if (!range.needs_staging) {
        for (int l = 0; l < num_layers; ++l) {
            const size_t lbase = static_cast<size_t>(l) * layer_stride_bytes;
            for (const auto& ch : range.safe_chunks) {
                copy_chunk_fn(
                    lbase + ch.dst_start * row_bytes,
                    lbase + ch.src_start * row_bytes,
                    ch.count * row_bytes);
            }
        }
        return true;
    }

    // Small-shift overlapping range: tile through a bounded staging buffer (<= kStagingTileRows rows)
    // in Forward (ascending) or Backward (descending) order.
    const size_t tile_rows = std::min(range.count, kStagingTileRows);
    const size_t tile_bytes = tile_rows * row_bytes;
    for (int l = 0; l < num_layers; ++l) {
        const size_t lbase = static_cast<size_t>(l) * layer_stride_bytes;
        if (range.order == CopyOrder::Forward) {
            size_t done = 0;
            while (done < range.count) {
                const size_t n = std::min(tile_rows, range.count - done);
                stage_tile_fn(
                    lbase + (range.dst_start + done) * row_bytes,
                    lbase + (range.src_start + done) * row_bytes,
                    n * row_bytes,
                    tile_bytes);
                done += n;
            }
        } else {
            size_t rem = range.count;
            while (rem > 0u) {
                const size_t n = std::min(tile_rows, rem);
                rem -= n;
                stage_tile_fn(
                    lbase + (range.dst_start + rem) * row_bytes,
                    lbase + (range.src_start + rem) * row_bytes,
                    n * row_bytes,
                    tile_bytes);
            }
        }
    }
    return true;
}

} // namespace ag_hybrid
} // namespace nemochonk
} // namespace hf
