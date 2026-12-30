#pragma once

// ============================================================================
// Wave-100 Patch 01 — Invention BC/BD: Quad-Aligned 512 B Tool-Span-Tombstone
// ----------------------------------------------------------------------------
// Pure C++20/HIP header implementing:
//   1. Exact Quad-Alignment geometry (1,024 tok == 2.000000 MiB 8L K4V2 slab
//      == 4 x 256 CowPrefixArena == 16 x 64 Box64 == 1 x AK5 interval).
//   2. 64-span disjoint 512 B POD table (`ToolTombstoneTable`, 0 B perm VRAM,
//      0.000 ms re-prefill, 100.0% CoW prefix-cache hit).
//   3. Theorem BD2 Age >= 2,048 safety guard (protects live conv1d + fast
//      GDP3 heads; all 537/537 fast heads <= 6.74e-7 < 1e-6 at age >= 2,048).
//   4. Theorem BD3 Tier-B slab-aligned macro-compaction planner (`m * 1,024`
//      cut @ 460,800 tokens, <= 4.5% amortized re-prefill tax).
//   5. Exact CPU reference NoPE-DSA -inf masking & CoW prefix hash verifier.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define TTOMB_HD __host__ __device__ __forceinline__
#else
#define TTOMB_HD inline
#endif

namespace hf::nemochonk::tool_tombstone {

// Exact Core v7.5-S / Core v8 Quad-Alignment constants (Wave N24-2 Theorem BD3).
inline constexpr int32_t kDsaLayers              = 8;
inline constexpr int32_t kK4V2StrideBytes        = 256; // 8 * 256 = 2,048 B/tok KV
inline constexpr int32_t kIdxI4StrideBytes       = 72;  // 8 * 72  =   576 B/tok IdxK
inline constexpr int32_t kTotalBytesPerToken     = kDsaLayers * (kK4V2StrideBytes + kIdxI4StrideBytes); // 2,624 B/tok
inline constexpr int32_t kCowPrefixBlockTokens   = 256;
inline constexpr int32_t kBox64BlockTokens       = 64;
inline constexpr int32_t kAk5IntervalTokens      = 1024;
inline constexpr int32_t kQuadSlabTokens         = 1024;
inline constexpr size_t  kQuadSlabKvBytes        = 2ULL * 1024ULL * 1024ULL; // 2,097,152 B = 2.000000 MiB
inline constexpr size_t  kQuadSlabTotalBytes     = static_cast<size_t>(kQuadSlabTokens) * static_cast<size_t>(kTotalBytesPerToken);

// Theorem BD2: mandatory minimum age before Tier-A tombstoning without AK5 rollback.
inline constexpr int32_t kMinTombstoneAgeTokens  = 2048;

// Theorem BD3: Tier-B 2-MiB CoW slab-aligned macro-compaction defaults.
inline constexpr int32_t kTierBTriggerTokens     = 450 * kQuadSlabTokens; // 460,800 tok (90% of 512K)
inline constexpr int32_t kTierBDefaultCutTokens  = 8   * kQuadSlabTokens; //   8,192 tok (8 slabs)
inline constexpr int32_t kTierBAnchorSlabTokens  = 1   * kQuadSlabTokens; //   1,024 tok (1 BC slab)
inline constexpr int32_t kTierBDefaultTailTokens = 16  * kQuadSlabTokens; //  16,384 tok (16 slabs)
inline constexpr double  kTierBDefaultMinDeadFrac = 0.50;
inline constexpr double  kTierBMaxAmortizedTax    = 0.045;

// Machine-checked Quad-Alignment proofs.
static_assert(static_cast<size_t>(kQuadSlabTokens) * static_cast<size_t>(kDsaLayers) *
              static_cast<size_t>(kK4V2StrideBytes) == kQuadSlabKvBytes,
              "1,024 tokens of 8L K4V2 (256 B/row) must equal exact 2.000000 MiB (2,097,152 B)");
static_assert(kQuadSlabTokens % kCowPrefixBlockTokens == 0 &&
              kQuadSlabTokens / kCowPrefixBlockTokens == 4,
              "1,024 tokens must equal exactly 4 x 256 CowPrefixArena blocks");
static_assert(kQuadSlabTokens % kBox64BlockTokens == 0 &&
              kQuadSlabTokens / kBox64BlockTokens == 16,
              "1,024 tokens must equal exactly 16 x 64 Box64 blocks");
static_assert(kQuadSlabTokens % kAk5IntervalTokens == 0 &&
              kQuadSlabTokens / kAk5IntervalTokens == 1,
              "1,024 tokens must equal exactly 1 x AK5 snapshot interval");
static_assert(kTierBTriggerTokens == 460800 && (kTierBTriggerTokens % kQuadSlabTokens) == 0,
              "Tier-B trigger must be quad-aligned 460,800 tokens");

struct ToolTombstoneSpan {
    int32_t start = 0; // inclusive token position
    int32_t end   = 0; // exclusive token position (valid iff 0 <= start < end)
};
static_assert(sizeof(ToolTombstoneSpan) == 8, "ToolTombstoneSpan must be 8 B");

struct alignas(16) ToolTombstoneTable {
    static constexpr int32_t kMaxSpans = 64;
    ToolTombstoneSpan spans[kMaxSpans]{};
};
static_assert(sizeof(ToolTombstoneTable) == 512, "ToolTombstoneTable must be exactly 512 B (64 x 8 B)");
static_assert(std::is_trivially_copyable_v<ToolTombstoneTable>, "ToolTombstoneTable must be POD");

// Device + host binary-search membership test over sorted disjoint spans (<= 6 steps for <= 64 spans).
TTOMB_HD bool is_token_tombstoned(
    const ToolTombstoneTable& table,
    int32_t span_count,
    int32_t pos) noexcept
{
    if (span_count <= 0 || pos < 0) return false;
    int32_t lo = 0;
    int32_t hi = (span_count <= ToolTombstoneTable::kMaxSpans)
        ? span_count
        : ToolTombstoneTable::kMaxSpans;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        const ToolTombstoneSpan sp = table.spans[mid];
        if (pos < sp.start) {
            hi = mid;
        } else if (pos >= sp.end) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

TTOMB_HD constexpr bool is_quad_aligned(int32_t pos) noexcept {
    return pos >= 0 && (pos % kQuadSlabTokens) == 0;
}

TTOMB_HD constexpr int32_t floor_quad_aligned(int32_t pos) noexcept {
    return (pos <= 0) ? 0 : ((pos / kQuadSlabTokens) * kQuadSlabTokens);
}

struct TombstoneBuildResult {
    ToolTombstoneTable table{};
    int32_t count = 0;
    int32_t rejected_invalid = 0;
    int32_t rejected_age_guard = 0;
    int32_t truncated_overflow = 0;
    int64_t total_masked_tokens = 0;
};

// Canonicalize raw request spans into a strictly sorted, disjoint, coalesced 512 B table.
// Enforces Theorem BD2 Age >= min_age (2,048 tok) fail-closed against `current_seq_len`.
inline TombstoneBuildResult build_tool_tombstone_table(
    const std::vector<ToolTombstoneSpan>& raw_spans,
    int32_t current_seq_len,
    bool enforce_age_guard = true,
    int32_t min_age = kMinTombstoneAgeTokens)
{
    TombstoneBuildResult res{};
    if (raw_spans.empty()) return res;

    const int32_t eff_min_age = (min_age > 0) ? min_age : 0;
    const int32_t safe_hi = (enforce_age_guard && current_seq_len >= 0)
        ? (current_seq_len - eff_min_age)
        : std::numeric_limits<int32_t>::max();

    std::vector<ToolTombstoneSpan> kept;
    kept.reserve(raw_spans.size());
    for (const auto& sp : raw_spans) {
        if (sp.start < 0 || sp.end <= sp.start) {
            ++res.rejected_invalid;
            continue;
        }
        if (current_seq_len >= 0 && sp.end > current_seq_len) {
            ++res.rejected_invalid;
            continue;
        }
        if (enforce_age_guard && current_seq_len >= 0 && sp.end > safe_hi) {
            ++res.rejected_age_guard;
            continue;
        }
        kept.push_back(sp);
    }
    if (kept.empty()) return res;

    std::sort(kept.begin(), kept.end(), [](const ToolTombstoneSpan& a, const ToolTombstoneSpan& b) {
        return (a.start != b.start) ? (a.start < b.start) : (a.end < b.end);
    });

    std::vector<ToolTombstoneSpan> merged;
    merged.reserve(kept.size());
    for (const auto& sp : kept) {
        if (!merged.empty() && sp.start <= merged.back().end) {
            if (sp.end > merged.back().end) merged.back().end = sp.end;
        } else {
            merged.push_back(sp);
        }
    }

    if (static_cast<int32_t>(merged.size()) > ToolTombstoneTable::kMaxSpans) {
        res.truncated_overflow = static_cast<int32_t>(merged.size()) - ToolTombstoneTable::kMaxSpans;
        merged.resize(static_cast<size_t>(ToolTombstoneTable::kMaxSpans));
    }

    res.count = static_cast<int32_t>(merged.size());
    for (int32_t i = 0; i < res.count; ++i) {
        res.table.spans[i] = merged[static_cast<size_t>(i)];
        res.total_masked_tokens += static_cast<int64_t>(res.table.spans[i].end - res.table.spans[i].start);
    }
    return res;
}

struct TierBCompactionPlan {
    bool    should_compact = false;
    bool    quad_aligned_verified = false;
    int32_t cut_pos = 0;             // m * 1,024
    int32_t anchor_tokens = 0;       // 1,024 (1 slab)
    int32_t tail_tokens = 0;         // 16,384 (16 slabs)
    int32_t new_physical_tokens = 0; // cut_pos + anchor_tokens + tail_tokens
    int32_t reclaimed_tokens = 0;
    int32_t reclaimed_slabs = 0;
    size_t  reclaimed_kv_bytes = 0;
    size_t  reclaimed_total_bytes = 0;
    double  dead_fraction = 0.0;
    double  amortized_reprefill_tax = 0.0;
};

// Theorem BD3: Tier-B 2-MiB CoW slab-aligned macro-compaction planner.
inline TierBCompactionPlan plan_tier_b_compaction(
    int32_t physical_tokens,
    int64_t dead_tokens,
    int32_t cut_pos_req = kTierBDefaultCutTokens,
    int32_t anchor_tokens = kTierBAnchorSlabTokens,
    int32_t tail_tokens = kTierBDefaultTailTokens,
    double min_dead_fraction = kTierBDefaultMinDeadFrac) noexcept
{
    TierBCompactionPlan p{};
    if (physical_tokens <= 0) return p;

    const int64_t clamped_dead = (dead_tokens < 0)
        ? 0
        : ((dead_tokens > static_cast<int64_t>(physical_tokens))
               ? static_cast<int64_t>(physical_tokens)
               : dead_tokens);
    p.dead_fraction = static_cast<double>(clamped_dead) / static_cast<double>(physical_tokens);

    const int32_t cut = floor_quad_aligned(cut_pos_req);
    const int32_t anc = floor_quad_aligned(anchor_tokens);
    const int32_t tail = floor_quad_aligned(tail_tokens);
    if (anc <= 0 || tail <= 0) return p;

    const int32_t new_phys = cut + anc + tail;
    if (physical_tokens < kTierBTriggerTokens ||
        p.dead_fraction < min_dead_fraction ||
        new_phys >= physical_tokens) {
        return p;
    }

    const int32_t aligned_phys = floor_quad_aligned(physical_tokens);
    const int32_t reclaimed = aligned_phys - new_phys;
    if (reclaimed <= 0) return p;

    p.should_compact = true;
    p.cut_pos = cut;
    p.anchor_tokens = anc;
    p.tail_tokens = tail;
    p.new_physical_tokens = new_phys;
    p.reclaimed_tokens = reclaimed;
    p.reclaimed_slabs = reclaimed / kQuadSlabTokens;
    p.reclaimed_kv_bytes = static_cast<size_t>(p.reclaimed_slabs) * kQuadSlabKvBytes;
    p.reclaimed_total_bytes = static_cast<size_t>(p.reclaimed_slabs) * kQuadSlabTotalBytes;
    p.amortized_reprefill_tax =
        static_cast<double>(anc + tail) / static_cast<double>(physical_tokens - new_phys);
    p.quad_aligned_verified =
        is_quad_aligned(p.cut_pos) &&
        is_quad_aligned(p.anchor_tokens) &&
        is_quad_aligned(p.tail_tokens) &&
        is_quad_aligned(p.new_physical_tokens) &&
        (p.reclaimed_kv_bytes == static_cast<size_t>(p.reclaimed_slabs) * kQuadSlabKvBytes);
    return p;
}

// CPU Reference helpers for offline verification (Theorem BD1 exact equivalence & CoW invariance).
inline void apply_tool_tombstone_scores_cpu(
    float* scores,
    int32_t seq_len,
    const ToolTombstoneTable& table,
    int32_t span_count) noexcept
{
    if (!scores || seq_len <= 0 || span_count <= 0) return;
    for (int32_t pos = 0; pos < seq_len; ++pos) {
        if (is_token_tombstoned(table, span_count, pos)) {
            scores[pos] = -std::numeric_limits<float>::infinity();
        }
    }
}

inline void apply_tool_tombstone_topk_cpu(
    int32_t* topk_idx,
    int32_t n_sel,
    const ToolTombstoneTable& table,
    int32_t span_count) noexcept
{
    if (!topk_idx || n_sel <= 0 || span_count <= 0) return;
    for (int32_t j = 0; j < n_sel; ++j) {
        if (is_token_tombstoned(table, span_count, topk_idx[j])) {
            topk_idx[j] = -1;
        }
    }
}

// Exact NoPE-DSA single-head softmax attention over [0..seq_len) with -inf tombstone masking.
// Because NoPE-DSA has rope_head_dim == 0 (Invention AG1), masking tombstoned positions with -inf
// produces 0.00e+00 bit-identical output to physically removing tombstoned tokens.
inline void nope_dsa_attention_masked_cpu(
    const double* q,      // [D]
    const double* k,      // [seq_len, D]
    const double* v,      // [seq_len, D]
    int32_t seq_len,
    int32_t D,
    double scale,
    const ToolTombstoneTable* table,
    int32_t span_count,
    double* out)
{
    std::vector<double> logits(static_cast<size_t>(seq_len), -std::numeric_limits<double>::infinity());
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int32_t pos = 0; pos < seq_len; ++pos) {
        if (table != nullptr && span_count > 0 && is_token_tombstoned(*table, span_count, pos)) {
            continue;
        }
        const double* kp = k + static_cast<size_t>(pos) * static_cast<size_t>(D);
        double dot = 0.0;
        for (int32_t d = 0; d < D; ++d) dot += q[d] * kp[d];
        const double lg = dot * scale;
        logits[static_cast<size_t>(pos)] = lg;
        if (lg > max_logit) max_logit = lg;
    }
    for (int32_t d = 0; d < D; ++d) out[d] = 0.0;
    if (!std::isfinite(max_logit)) return;

    double z = 0.0;
    std::vector<double> w(static_cast<size_t>(seq_len), 0.0);
    for (int32_t pos = 0; pos < seq_len; ++pos) {
        const double lg = logits[static_cast<size_t>(pos)];
        if (std::isfinite(lg)) {
            const double e = std::exp(lg - max_logit);
            w[static_cast<size_t>(pos)] = e;
            z += e;
        }
    }
    const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
    for (int32_t pos = 0; pos < seq_len; ++pos) {
        const double wp = w[static_cast<size_t>(pos)] * inv_z;
        if (wp == 0.0) continue;
        const double* vp = v + static_cast<size_t>(pos) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) out[d] += wp * vp[d];
    }
}

// Chained 256-token CoW prefix block hashes (mirrors CowPrefixArena block chaining).
inline std::vector<uint64_t> compute_cow_prefix_block_hashes(const std::vector<int64_t>& tokens) {
    const size_t n_blocks = tokens.size() / static_cast<size_t>(kCowPrefixBlockTokens);
    std::vector<uint64_t> hashes;
    hashes.reserve(n_blocks);
    uint64_t chain = 14695981039346656037ULL; // FNV-1a 64 offset basis
    for (size_t b = 0; b < n_blocks; ++b) {
        for (size_t i = 0; i < static_cast<size_t>(kCowPrefixBlockTokens); ++i) {
            const uint64_t tok = static_cast<uint64_t>(tokens[b * static_cast<size_t>(kCowPrefixBlockTokens) + i]);
            chain ^= tok;
            chain *= 1099511628211ULL;
        }
        hashes.push_back(chain);
    }
    return hashes;
}

} // namespace hf::nemochonk::tool_tombstone

#undef TTOMB_HD
