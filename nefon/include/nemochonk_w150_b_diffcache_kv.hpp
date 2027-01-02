#pragma once

// ============================================================================
// Wave-150-B (H154): Diff-Cache-KV Selective Refresh Planner & TVD=0 Verifier
//
// Anchored to wave_n108_h154_diffkv_loopkv_epistrl.md (`DIRTY_PLUS_BORDER_DIFF16_T5_TVD0`):
//   - Dirty-token diff detector + capped 1-hop border expansion
//   - Maps cleanly to Pro7Opcode::DiffCacheKvRefresh (20) + 0xC000 flags
//   - Zero extra XTX VRAM (0 B)
//   - Pro-VII HBM2 footprint verification (<= 2,701.8 MiB)
//   - Fail-closed fallback to full refresh when dirty_ratio > threshold
//   - Bit-exact TVD=0.0 equivalence verifier against full KV recompute
//
// Header-only C++20, ZERO <regex>, ZERO HIP/CUDA dependencies.
// ============================================================================

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf::nemochonk::w150b {

namespace ps = hf::pro7_sidecar;

// H154 reference constants (audit wave_n108_h154_diffkv_loopkv_epistrl.md, [SIM]/[M] NOT live-measured).
inline constexpr uint32_t kH154BlockSize              = ps::kDiffCacheDefaultBlockSize; // 16
inline constexpr uint32_t kH154DraftStepsStar         = ps::kDiffCacheDefaultDraftSteps; // 5 (T*=5)
inline constexpr uint32_t kH154MaxBorderPerBlock      = ps::kDiffCacheDefaultMaxBorder;  // 9 (brd=8.96/blk)
inline constexpr double   kH154ActiveTokensRef        = 10.19;
inline constexpr double   kH154BorderTokensRef        = 8.96;
inline constexpr double   kH154Pro7BudgetMiB          = 2701.8;
inline constexpr double   kH154FootprintMiB           = 1100.26;
inline constexpr uint64_t kH154Pro7BudgetBytes        = ps::kDiffCachePro7BudgetBytes;   // 2,833,036,083 B
inline constexpr uint64_t kH154FootprintBytes         = ps::kDiffCacheH154FootprintBytes; // ~1,100.26 MiB
inline constexpr uint64_t kH154ExtraXtxVramBytes      = 0ull;
inline constexpr double   kH154XtxVerifyWindowUs      = 11087.44;
inline constexpr double   kH154FullT5Us               = 9283.95;
inline constexpr double   kH154DirtyT5ActiveUs        = 7177.65;
inline constexpr double   kH154DirtyT5FloorUs         = 7469.67;
inline constexpr double   kH154SpeedupVsFullT5        = 1.293;
inline constexpr double   kDefaultDirtyRatioThreshold = 0.75;

// Zero-ABI-break compile-time proof anchored to pro7_ipc_protocol.hpp.
static_assert(ps::kPro7MaxOpcode == 20u, "W150-B: kPro7MaxOpcode must be 20");
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::DiffCacheKvRefresh) == 20u,
              "W150-B: DiffCacheKvRefresh must be opcode 20");
static_assert(ps::kPro7FlagDiffDirty == 0x4000u);
static_assert(ps::kPro7FlagDiffBorder == 0x8000u);
static_assert(ps::kPro7FlagDiffDirtyPlusBorder == 0xC000u);
static_assert(ps::kShmAbiVer == 2u, "W150-B: kShmAbiVer must remain 2");
static_assert(sizeof(ps::Pro7CmdDesc) == 64u && alignof(ps::Pro7CmdDesc) == 64u);
static_assert(sizeof(ps::Pro7RspDesc) == 64u && alignof(ps::Pro7RspDesc) == 64u);
static_assert(sizeof(ps::Pro7ShmHeader) == 256u && alignof(ps::Pro7ShmHeader) == 64u);
static_assert(sizeof(ps::Pro7SlotwiseHdr) == 256u && alignof(ps::Pro7SlotwiseHdr) == 64u);
static_assert(sizeof(ps::Pro7DiffSpan) == 8u && alignof(ps::Pro7DiffSpan) == 8u);
static_assert(sizeof(ps::Pro7DiffCacheKvHdr) == 256u && alignof(ps::Pro7DiffCacheKvHdr) == 64u);
static_assert(kH154ExtraXtxVramBytes == 0ull);
static_assert(kH154FootprintBytes <= kH154Pro7BudgetBytes);

struct DiffCachePlanConfig {
    uint32_t slot_id               = 0u;
    uint32_t num_layers            = ps::kDsaLayers;
    uint32_t block_size            = kH154BlockSize;
    uint32_t base_kv_pos           = 0u;
    uint32_t max_border_per_block  = kH154MaxBorderPerBlock;
    uint32_t draft_steps           = kH154DraftStepsStar;
    double   dirty_ratio_threshold = kDefaultDirtyRatioThreshold;
    bool     include_border        = true;
    uint64_t row_bytes             = ps::kK4V2RowBytes;
    uint64_t draft_weights_bytes   = 750000000ull; // ~715.26 MiB 1.5B 4bpw drafter
    uint64_t workspace_bytes       = 403706229ull; // H154 drafter staging + scratch (~385 MiB)
};

struct DiffCachePlanResult {
    bool                           ok                    = false;
    bool                           fallback_full_refresh = false;
    uint32_t                       window_len            = 0u;
    uint32_t                       dirty_tokens          = 0u;
    uint32_t                       border_tokens         = 0u;
    uint32_t                       total_refresh_tokens  = 0u;
    double                         dirty_ratio           = 0.0;
    double                         refresh_ratio         = 0.0;
    uint64_t                       pro7_footprint_bytes  = 0ull;
    uint64_t                       extra_xtx_vram_bytes  = 0ull; // Strictly 0 B!
    bool                           within_pro7_budget    = false;
    ps::Pro7DiffCacheKvHdr         hdr{};
    std::vector<ps::Pro7DiffSpan>  spans;
};

[[nodiscard]] inline uint64_t estimate_pro7_footprint_bytes(
    uint32_t num_refresh_tokens,
    uint32_t num_layers,
    uint64_t row_bytes = ps::kK4V2RowBytes,
    uint64_t draft_weights_bytes = 750000000ull,
    uint64_t workspace_bytes = 403706229ull) noexcept
{
    const uint64_t kv_bytes = uint64_t{num_refresh_tokens} * uint64_t{num_layers} * row_bytes;
    return draft_weights_bytes + workspace_bytes + kv_bytes;
}

[[nodiscard]] inline bool is_valid_power_of_two_block(uint32_t b) noexcept {
    return b >= 1u && b <= ps::kDiffCacheMaxBlockSize && (b & (b - 1u)) == 0u;
}

[[nodiscard]] inline DiffCachePlanResult plan_diff_cache_kv(
    const uint32_t*            prev_tokens,
    const uint32_t*            cur_tokens,
    uint32_t                   window_len,
    const DiffCachePlanConfig& cfg = {}) noexcept
{
    DiffCachePlanResult res{};
    res.window_len = window_len;
    res.extra_xtx_vram_bytes = kH154ExtraXtxVramBytes;

    // Fail-closed config checks.
    if (window_len == 0u || prev_tokens == nullptr || cur_tokens == nullptr) return res;
    if (cfg.slot_id >= ps::kMaxPro7Slots) return res;
    if (cfg.num_layers == 0u || cfg.num_layers > ps::kDsaLayers) return res;
    if (!is_valid_power_of_two_block(cfg.block_size)) return res;
    if (!std::isfinite(cfg.dirty_ratio_threshold) ||
        cfg.dirty_ratio_threshold < 0.0 || cfg.dirty_ratio_threshold > 1.0) {
        return res;
    }
    if (uint64_t{cfg.base_kv_pos} + uint64_t{window_len} > uint64_t{UINT32_MAX}) return res;

    // 1. Exact dirty-token detection.
    std::vector<uint8_t> mark(window_len, 0u); // 0 = clean, 1 = dirty, 2 = border
    uint32_t dirty_cnt = 0u;
    for (uint32_t i = 0u; i < window_len; ++i) {
        if (prev_tokens[i] != cur_tokens[i]) {
            mark[i] = 1u;
            ++dirty_cnt;
        }
    }
    res.dirty_tokens = dirty_cnt;
    res.dirty_ratio = static_cast<double>(dirty_cnt) / static_cast<double>(window_len);
    res.pro7_footprint_bytes = estimate_pro7_footprint_bytes(
        dirty_cnt, cfg.num_layers, cfg.row_bytes, cfg.draft_weights_bytes, cfg.workspace_bytes);
    res.within_pro7_budget = (res.pro7_footprint_bytes <= kH154Pro7BudgetBytes);

    // Zero edits -> no refresh needed, valid empty plan.
    if (dirty_cnt == 0u) {
        res.ok = true;
        return res;
    }

    // Fail-closed fallback to full refresh when dirty_ratio exceeds threshold.
    if (res.dirty_ratio > cfg.dirty_ratio_threshold) {
        res.ok = true;
        res.fallback_full_refresh = true;
        res.total_refresh_tokens = window_len;
        res.refresh_ratio = 1.0;
        res.pro7_footprint_bytes = estimate_pro7_footprint_bytes(
            window_len, cfg.num_layers, cfg.row_bytes, cfg.draft_weights_bytes, cfg.workspace_bytes);
        res.within_pro7_budget = (res.pro7_footprint_bytes <= kH154Pro7BudgetBytes);
        return res;
    }

    // 2. Capped 1-hop border expansion (left + right neighbors of dirty tokens, capped per block).
    uint32_t border_cnt = 0u;
    if (cfg.include_border && cfg.max_border_per_block > 0u) {
        const uint32_t num_blks = (window_len + cfg.block_size - 1u) / cfg.block_size;
        std::vector<uint32_t> blk_border_used(num_blks, 0u);
        auto try_mark_border = [&](uint32_t pos) noexcept {
            if (mark[pos] != 0u) return;
            const uint32_t blk = pos / cfg.block_size;
            if (blk_border_used[blk] >= cfg.max_border_per_block) return;
            mark[pos] = 2u;
            ++blk_border_used[blk];
            ++border_cnt;
        };
        for (uint32_t i = 0u; i < window_len; ++i) {
            if (mark[i] != 1u) continue;
            if (i > 0u) try_mark_border(i - 1u);
            if (i + 1u < window_len) try_mark_border(i + 1u);
        }
    }

    res.border_tokens = border_cnt;
    res.total_refresh_tokens = dirty_cnt + border_cnt;
    res.refresh_ratio = static_cast<double>(res.total_refresh_tokens) / static_cast<double>(window_len);

    // 3. Coalesce contiguous runs of the same class (dirty or border) into sorted disjoint spans.
    uint32_t dirty_spans = 0u;
    uint32_t border_spans = 0u;
    uint32_t i = 0u;
    while (i < window_len) {
        if (mark[i] == 0u) {
            ++i;
            continue;
        }
        const uint8_t cls = mark[i];
        uint32_t j = i + 1u;
        while (j < window_len && mark[j] == cls && (j - i) < std::numeric_limits<uint16_t>::max()) {
            ++j;
        }
        ps::Pro7DiffSpan sp{};
        sp.token_pos = cfg.base_kv_pos + i;
        sp.count = static_cast<uint16_t>(j - i);
        sp.span_flags = (cls == 1u) ? ps::kDiffSpanFlagDirty : ps::kDiffSpanFlagBorder;
        res.spans.push_back(sp);
        if (cls == 1u) ++dirty_spans;
        else ++border_spans;
        i = j;
    }

    // Fail-closed fallback if span table exceeds wire cap (256 spans).
    if (res.spans.size() > ps::kDiffCacheMaxSpans) {
        res.spans.clear();
        res.ok = true;
        res.fallback_full_refresh = true;
        res.total_refresh_tokens = window_len;
        res.border_tokens = 0u;
        res.refresh_ratio = 1.0;
        res.pro7_footprint_bytes = estimate_pro7_footprint_bytes(
            window_len, cfg.num_layers, cfg.row_bytes, cfg.draft_weights_bytes, cfg.workspace_bytes);
        res.within_pro7_budget = (res.pro7_footprint_bytes <= kH154Pro7BudgetBytes);
        return res;
    }

    // 4. Populate & sign Pro7DiffCacheKvHdr (256 B exact).
    ps::Pro7DiffCacheKvHdr hdr{};
    hdr.magic = ps::kDiffCacheMagic;
    hdr.version = ps::kDiffCacheVersion;
    hdr.slot_id = static_cast<uint16_t>(cfg.slot_id);
    hdr.num_layers = cfg.num_layers;
    hdr.block_size = cfg.block_size;
    hdr.num_dirty_spans = dirty_spans;
    hdr.num_border_spans = border_spans;
    hdr.max_border_per_block = cfg.include_border ? cfg.max_border_per_block : 0u;
    hdr.total_refresh_tokens = res.total_refresh_tokens;
    hdr.base_kv_pos = cfg.base_kv_pos;
    hdr.window_len = window_len;
    hdr.flags = ps::kPro7FlagDiffDirty | ((border_spans > 0u) ? ps::kPro7FlagDiffBorder : 0u);
    ps::sign_diffcache_hdr(hdr, res.spans.data(), static_cast<uint32_t>(res.spans.size()));
    res.hdr = hdr;

    res.pro7_footprint_bytes = estimate_pro7_footprint_bytes(
        res.total_refresh_tokens, cfg.num_layers, cfg.row_bytes, cfg.draft_weights_bytes, cfg.workspace_bytes);
    res.within_pro7_budget = (res.pro7_footprint_bytes <= kH154Pro7BudgetBytes);
    res.ok = true;
    return res;
}

[[nodiscard]] inline ps::Pro7CmdDesc build_diffcache_cmd(
    const DiffCachePlanResult& plan,
    uint64_t                   seq,
    uint32_t                   raw_layer,
    uint64_t                   payload_offset,
    uint32_t                   payload_bytes,
    bool                       multi_slot = false,
    uint64_t                   ts_host_ns = 0ull) noexcept
{
    ps::Pro7CmdDesc cmd{};
    cmd.seq = seq;
    cmd.payload_offset = payload_offset;
    cmd.payload_bytes = payload_bytes;
    cmd.layer = multi_slot ? ps::pack_layer_slot(raw_layer, plan.hdr.slot_id) : raw_layer;
    cmd.step = 0u;
    cmd.n_tokens = plan.total_refresh_tokens;
    cmd.past_len = plan.hdr.base_kv_pos + plan.hdr.window_len;
    cmd.flags = plan.hdr.flags | (multi_slot ? ps::kPro7FlagMultiSlot : 0u);
    cmd.opcode = static_cast<uint16_t>(ps::Pro7Opcode::DiffCacheKvRefresh);
    cmd.topk = 0u;
    cmd.aux = static_cast<uint32_t>(plan.spans.size());
    cmd.ts_host_ns = ts_host_ns;
    ps::sign_cmd(cmd);
    return cmd;
}

// Exact discrete Total Variation Distance: TVD(p, q) = 0.5 * sum_i |p[i] - q[i]|.
[[nodiscard]] inline double compute_tvd(
    const std::vector<double>& p,
    const std::vector<double>& q) noexcept
{
    if (p.size() != q.size() || p.empty()) return 1.0;
    double l1 = 0.0;
    for (size_t i = 0u; i < p.size(); ++i) {
        l1 += std::fabs(p[i] - q[i]);
    }
    return 0.5 * l1;
}

[[nodiscard]] inline std::vector<double> causal_attention_dist(
    const float* query,
    const float* keys,
    uint32_t     pos_inclusive,
    uint32_t     dim) noexcept
{
    const uint32_t len = pos_inclusive + 1u;
    std::vector<double> scores(len, 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(dim));
    double m = -std::numeric_limits<double>::infinity();
    for (uint32_t t = 0u; t < len; ++t) {
        double dot = 0.0;
        const float* k_row = keys + size_t{t} * dim;
        for (uint32_t d = 0u; d < dim; ++d) {
            dot += static_cast<double>(query[d]) * static_cast<double>(k_row[d]);
        }
        scores[t] = dot * inv_sqrt_d;
        if (scores[t] > m) m = scores[t];
    }
    double sum = 0.0;
    for (uint32_t t = 0u; t < len; ++t) {
        scores[t] = std::exp(scores[t] - m);
        sum += scores[t];
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (uint32_t t = 0u; t < len; ++t) {
        scores[t] *= inv_sum;
    }
    return scores;
}

// Verifies bit-exact equivalence (max_abs_diff == 0.0, TVD == 0.0) between applying ONLY
// the DiffCachePlanResult spans onto (prev_k, prev_v) and full recomputed (cur_k, cur_v).
[[nodiscard]] inline bool verify_diffcache_tvd_zero(
    const float*               prev_k,
    const float*               prev_v,
    const float*               cur_k,
    const float*               cur_v,
    const float*               query,
    uint32_t                   window_len,
    uint32_t                   dim,
    const DiffCachePlanResult& plan,
    double&                    out_max_abs_diff,
    double&                    out_tvd) noexcept
{
    out_max_abs_diff = std::numeric_limits<double>::infinity();
    out_tvd = 1.0;
    if (!plan.ok || prev_k == nullptr || prev_v == nullptr ||
        cur_k == nullptr || cur_v == nullptr || query == nullptr ||
        window_len == 0u || dim == 0u || plan.window_len != window_len) {
        return false;
    }

    const size_t total_elems = size_t{window_len} * dim;
    std::vector<float> patched_k(prev_k, prev_k + total_elems);
    std::vector<float> patched_v(prev_v, prev_v + total_elems);

    if (plan.fallback_full_refresh) {
        patched_k.assign(cur_k, cur_k + total_elems);
        patched_v.assign(cur_v, cur_v + total_elems);
    } else {
        for (const auto& sp : plan.spans) {
            if (sp.token_pos < plan.hdr.base_kv_pos) return false;
            const uint32_t rel_lo = sp.token_pos - plan.hdr.base_kv_pos;
            if (uint64_t{rel_lo} + sp.count > window_len) return false;
            for (uint32_t off = 0u; off < sp.count; ++off) {
                const uint32_t pos = rel_lo + off;
                const size_t base = size_t{pos} * dim;
                for (uint32_t d = 0u; d < dim; ++d) {
                    patched_k[base + d] = cur_k[base + d];
                    patched_v[base + d] = cur_v[base + d];
                }
            }
        }
    }

    double max_diff = 0.0;
    for (size_t idx = 0u; idx < total_elems; ++idx) {
        const double dk = std::fabs(static_cast<double>(patched_k[idx]) - static_cast<double>(cur_k[idx]));
        const double dv = std::fabs(static_cast<double>(patched_v[idx]) - static_cast<double>(cur_v[idx]));
        if (dk > max_diff) max_diff = dk;
        if (dv > max_diff) max_diff = dv;
    }
    const auto p_full = causal_attention_dist(query, cur_k, window_len - 1u, dim);
    const auto p_patch = causal_attention_dist(query, patched_k.data(), window_len - 1u, dim);
    const double tvd = compute_tvd(p_full, p_patch);

    out_max_abs_diff = max_diff;
    out_tvd = tvd;
    return (max_diff == 0.0) && (tvd == 0.0);
}

} // namespace hf::nemochonk::w150b
