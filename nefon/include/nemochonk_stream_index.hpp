#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "env_compat.hpp"

namespace hf {
namespace nemochonk {

// ============================================================================
// Block-2: StreamIndex (Key-Outer Streaming DSA Indexer + Safe Buffer Sizing)
// Pure C++20 header (zero CUDA/HIP dependency): shared by engine, kernels,
// and standalone CPU unit/stress tests.
// ============================================================================

inline constexpr int    kStreamIndexQueryTile      = 64;        // M_Q: fixed high query tile (WMMA-fast!)
inline constexpr int    kStreamIndexKeyBlock       = 65536;     // B_K: 64K keys/chunk -> 64 * 64K * 2B = 8 MiB
inline constexpr int    kStreamIndexDefaultTopK    = 2048;
inline constexpr int    kStreamIndexMaxTopK        = 2048;      // Fixed prefill ping-pong merge capacity in DsaFastScratch
inline constexpr size_t kLegacyIdxScoreBudgetBytes = 16ULL << 20; // 16 MiB legacy cap (prefill tiling only)
inline constexpr int    kDsaFastMaxM               = 64;
inline constexpr int    kStreamIndexMaxDecodeP     = 192;       // Max partition CTAs per decode call (2 CTAs/CU on 96-CU gfx1100; gated safely by buf_bytes)

// Native-Linux pack / G (NEFON_DSA_STREAM_KEY_BLOCK=65536..262144): keys per chunk of the prefill indexer. Above B_K keys every
// 64-query tile runs four kernels per chunk plus a merge. At 200,000 tokens that is three quarters of all prefill launches.
// 262,144 keys need a 32 MiB score buffer, which fits into d_shared_big_ of a super-batch configuration without extra VRAM.
inline int stream_index_key_block() noexcept {
    static const int v = []() {
        const char* e = hf::env::get("NEFON_DSA_STREAM_KEY_BLOCK");
        const int want = (e && e[0]) ? std::atoi(e) : kStreamIndexKeyBlock;
        return std::clamp(want / kStreamIndexKeyBlock, 1, 4) * kStreamIndexKeyBlock;
    }();
    return v;
}

struct StreamIndexSizing {
    bool   stream_index_enabled = true;
    size_t score_elem_bytes     = sizeof(uint16_t); // 2 (BF16) or 4 (FP32) for prefill
    size_t decode_elem_bytes    = sizeof(float);    // Always 4 (FP32) for dpos & MTP decode
    size_t query_tile           = 0;                // M_Q used for prefill
    size_t key_block_cap        = 0;                // min(L, B_K) in stream mode; L in legacy mode
    size_t decode_rows          = 0;                // max_spec_k + 1
    size_t prefill_need_bytes   = 0;                // query_tile * key_block_cap * score_elem_bytes
    size_t decode_need_bytes    = 0;                // decode_rows * key_block_cap * 4
    size_t alloc_bytes          = 0;                // max(prefill_need_bytes, decode_need_bytes)
    size_t alloc_floats         = 0;                // ceil(alloc_bytes / sizeof(float))
    int    idx_score_rows       = 0;                // Rows guaranteed valid at key_block_cap & score_elem_bytes
};

// Overflow-proof sizing for d_idx_scores_ across ANY max_seq_len >= 1 (no 4M ceiling).
// Guarantees:
//   allocated_bytes = alloc_floats * sizeof(float) >= alloc_bytes
//                   >= max(prefill_need_bytes, decode_need_bytes)
// In BOTH NEFON_DSA_STREAM_INDEX=1 (StreamIndex, fixed <= 8 MiB BF16 / <= 16 MiB FP32)
// AND NEFON_DSA_STREAM_INDEX=0 (legacy path WITH permanent >599K FP32 decode safety fix!).
inline StreamIndexSizing compute_idx_score_sizing(
    size_t max_seq_len,
    int    max_chunk,
    int    max_spec_k,
    bool   bf16_fused,
    bool   stream_index_enabled,
    size_t qkv_buf_bytes   = 0,
    bool   enforce_qkv_cap = false) noexcept
{
    StreamIndexSizing s{};
    const size_t L  = (max_seq_len > 0) ? max_seq_len : 1ULL;
    const size_t MS = static_cast<size_t>((max_chunk > 0) ? max_chunk : 1);
    const size_t sk = static_cast<size_t>((max_spec_k > 0) ? max_spec_k : 0);

    s.stream_index_enabled = stream_index_enabled;
    s.score_elem_bytes     = bf16_fused ? sizeof(uint16_t) : sizeof(float);
    s.decode_elem_bytes    = sizeof(float);
    s.decode_rows          = sk + 1ULL;

    if (stream_index_enabled) {
        const size_t B_K = static_cast<size_t>(stream_index_key_block());
        const size_t M_Q = static_cast<size_t>(kStreamIndexQueryTile);
        s.key_block_cap      = std::min<size_t>(L, B_K);
        s.query_tile         = std::max<size_t>(1ULL, std::min<size_t>(MS, M_Q));
        s.prefill_need_bytes = s.query_tile * s.key_block_cap * s.score_elem_bytes;
        s.decode_need_bytes  = s.decode_rows * s.key_block_cap * s.decode_elem_bytes;
        s.alloc_bytes        = std::max<size_t>(s.prefill_need_bytes, s.decode_need_bytes);
        s.alloc_floats       = (s.alloc_bytes + sizeof(float) - 1ULL) / sizeof(float);
        s.idx_score_rows     = static_cast<int>(s.query_tile);
    } else {
        s.key_block_cap = L;
        const size_t row_bytes = L * s.score_elem_bytes;
        const size_t raw_cap_16m = (row_bytes > 0) ? (kLegacyIdxScoreBudgetBytes / row_bytes) : size_t(kDsaFastMaxM);
        const size_t cap_16m = std::min<size_t>(size_t(kDsaFastMaxM), std::max<size_t>(1ULL, raw_cap_16m));
        size_t cap_rows = cap_16m;
        if (enforce_qkv_cap) {
            const size_t cap_qkv = (row_bytes > 0) ? (qkv_buf_bytes / row_bytes) : 0ULL;
            if (cap_qkv >= s.decode_rows) {
                cap_rows = std::min<size_t>(cap_16m, cap_qkv);
            }
        }
        const size_t prefill_rows = std::max<size_t>(s.decode_rows, std::min<size_t>(MS, cap_rows));
        s.query_tile         = prefill_rows;
        s.prefill_need_bytes = prefill_rows * L * s.score_elem_bytes;
        // CRITICAL >599K MEMORY-SAFETY FIX: decode (dpos & MTP M<=MAX_SPEC_K+1) ALWAYS writes FP32 (4 B/elem).
        s.decode_need_bytes  = s.decode_rows * L * s.decode_elem_bytes;
        s.alloc_bytes        = std::max<size_t>(s.prefill_need_bytes, s.decode_need_bytes);
        s.alloc_floats       = (s.alloc_bytes + sizeof(float) - 1ULL) / sizeof(float);
        s.idx_score_rows     = static_cast<int>(prefill_rows);
    }
    return s;
}

// Compute safe decode StreamIndex CTA partition count P so that:
//   P * (M + 1) * topk * sizeof(ScorePair) <= buf_bytes
//   P <= max(1, max_seq_len / topk)  (when max_seq_len > 0; pass max_seq_len_ for HIP-graph safety)
// Returns 0 if even P = 1 cannot fit.
inline int compute_stream_decode_partitions(
    size_t buf_bytes,
    int    M,
    int    topk,
    int    max_partitions = kStreamIndexMaxDecodeP,
    size_t max_seq_len    = 0ULL) noexcept
{
    if (M <= 0 || topk <= 0 || max_partitions <= 0) return 0;
    const size_t per_cta_bytes =
        (static_cast<size_t>(M) + 1ULL) * static_cast<size_t>(topk) * (2ULL * sizeof(uint32_t));
    if (per_cta_bytes == 0ULL || buf_bytes < per_cta_bytes) return 0;
    const size_t max_p = buf_bytes / per_cta_bytes;
    size_t cap_p = static_cast<size_t>(max_partitions);
    if (max_seq_len > 0ULL) {
        const size_t seq_cap = std::max<size_t>(1ULL, max_seq_len / static_cast<size_t>(topk));
        cap_p = std::min<size_t>(cap_p, seq_cap);
    }
    const size_t capped = std::min<size_t>(max_p, cap_p);
    return static_cast<int>(capped);
}

// Above 256K, keep full prefill defaults (chunk=512, MoE super-batch ON) when StreamIndex
// keeps score buffers fixed (enabled AND max_idx_k <= kStreamIndexMaxTopK) AND KV cache is
// on host (zero VRAM explosion).
inline bool allow_full_prefill_defaults_above_256k(
    bool stream_index_enabled,
    bool dsa_kv_is_host,
    int  max_idx_k = kStreamIndexMaxTopK) noexcept
{
    return stream_index_enabled && dsa_kv_is_host && (max_idx_k <= kStreamIndexMaxTopK);
}

// Monotonic uint32_t sort key matching GPU f32_to_sortable_u32 / score_to_sortable_u32 bit-for-bit:
//   - NaNs map to 0u
//   - -0.0f canonicalizes to +0.0f (0x80000000u)
//   - Total order over finite floats and +/-inf preserved monotonically.
inline uint32_t f32_to_sortable_u32_host(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline uint32_t bf16_bits_to_sortable_u32_host(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct ScorePair {
    uint32_t key = 0u;
    int32_t  idx = -1;
};

// Strict total order: score DESC, token index ASC.
inline bool score_pair_better(const ScorePair& a, const ScorePair& b) noexcept {
    if (a.key != b.key) return a.key > b.key;
    return a.idx < b.idx;
}

// Reference global Top-K over (key, idx) pairs under strict total order (key DESC, idx ASC).
inline std::vector<ScorePair> exact_global_topk_pairs_cpu(
    const ScorePair* items,
    size_t n,
    int topk)
{
    std::vector<ScorePair> out;
    if (!items || n == 0 || topk <= 0) return out;
    const size_t k = std::min<size_t>(n, static_cast<size_t>(topk));
    out.assign(items, items + n);
    std::partial_sort(
        out.begin(),
        out.begin() + static_cast<std::ptrdiff_t>(k),
        out.end(),
        score_pair_better);
    out.resize(k);
    return out;
}

// Partition-Merge Top-K over arbitrary key-chunk size B_K:
//   R_0 = {}, R_c = topK(R_{c-1} U topK(P_c))
// Mathematically identical to exact_global_topk_pairs_cpu under strict total order (key DESC, idx ASC).
inline std::vector<ScorePair> partition_merge_topk_pairs_cpu(
    const ScorePair* items,
    size_t n,
    int topk,
    size_t chunk_size)
{
    std::vector<ScorePair> running;
    if (!items || n == 0 || topk <= 0) return running;
    const size_t B = (chunk_size > 0) ? chunk_size : n;
    std::vector<ScorePair> merged;
    merged.reserve(static_cast<size_t>(topk) * 2ULL);

    for (size_t start = 0; start < n; start += B) {
        const size_t len = std::min<size_t>(B, n - start);
        const std::vector<ScorePair> chunk_top = exact_global_topk_pairs_cpu(items + start, len, topk);
        merged.clear();
        merged.insert(merged.end(), running.begin(), running.end());
        merged.insert(merged.end(), chunk_top.begin(), chunk_top.end());
        running = exact_global_topk_pairs_cpu(merged.data(), merged.size(), topk);
    }
    return running;
}

// Convenience wrapper for FP32 score arrays [0..T-1] with causal mask support (-inf for j >= seq_len).
inline void partition_merge_topk_f32_cpu(
    const float* scores,
    int seq_len,
    int topk,
    int key_block,
    int32_t* out_idx,
    int* out_count)
{
    if (out_count) *out_count = 0;
    if (!scores || !out_idx || seq_len <= 0 || topk <= 0) return;
    std::vector<ScorePair> items(static_cast<size_t>(seq_len));
    for (int j = 0; j < seq_len; ++j) {
        items[static_cast<size_t>(j)] = ScorePair{f32_to_sortable_u32_host(scores[j]), j};
    }
    const auto top = partition_merge_topk_pairs_cpu(
        items.data(), items.size(), topk, static_cast<size_t>(std::max(1, key_block)));
    for (size_t i = 0; i < top.size(); ++i) {
        out_idx[i] = top[i].idx;
    }
    if (out_count) *out_count = static_cast<int>(top.size());
}

// CPU simulation of the exact GPU StreamIndex decode threshold-filter + bounded-batch merge
// across P partitions with batch cap B (verifies threshold tracking (thresh_key, thresh_max_idx)
// produces bit-identical ordered Top-K even under all-zero ties, NaN, -inf, and monotonic ascent!).
inline std::vector<ScorePair> stream_decode_filter_merge_cpu(
    const float* scores,
    int seq_len,
    int topk,
    int num_partitions,
    int batch_cap)
{
    if (!scores || seq_len <= 0 || topk <= 0 || num_partitions <= 0) return {};
    const int P = std::max(1, num_partitions);
    const int B = std::max(1, batch_cap);
    std::vector<ScorePair> all_parts;
    all_parts.reserve(static_cast<size_t>(P) * static_cast<size_t>(topk));

    for (int p = 0; p < P; ++p) {
        const int p_begin = static_cast<int>((static_cast<int64_t>(seq_len) * p) / P);
        const int p_end   = static_cast<int>((static_cast<int64_t>(seq_len) * (p + 1)) / P);
        std::vector<ScorePair> kept;
        std::vector<ScorePair> batch;
        kept.reserve(static_cast<size_t>(topk));
        batch.reserve(static_cast<size_t>(B));

        bool thresh_active = false;
        uint32_t tk = 0u;
        int32_t  ti = -1;

        auto flush = [&]() {
            if (batch.empty()) return;
            if (static_cast<int>(kept.size() + batch.size()) <= topk) {
                kept.insert(kept.end(), batch.begin(), batch.end());
                batch.clear();
                if (static_cast<int>(kept.size()) == topk) {
                    const ScorePair kth = *std::min_element(
                        kept.begin(), kept.end(),
                        [](const ScorePair& a, const ScorePair& b) { return score_pair_better(b, a); });
                    tk = kth.key;
                    ti = kth.idx;
                    thresh_active = true;
                }
            } else {
                kept.insert(kept.end(), batch.begin(), batch.end());
                batch.clear();
                kept = exact_global_topk_pairs_cpu(kept.data(), kept.size(), topk);
                tk = kept.back().key;
                ti = kept.back().idx;
                thresh_active = true;
            }
        };

        for (int j = p_begin; j < p_end; ++j) {
            const uint32_t key = f32_to_sortable_u32_host(scores[j]);
            const bool accept = !thresh_active || (key > tk) || (key == tk && j < ti);
            if (accept) {
                batch.push_back(ScorePair{key, j});
                if (static_cast<int>(batch.size()) >= B) {
                    flush();
                }
            }
        }
        flush();
        all_parts.insert(all_parts.end(), kept.begin(), kept.end());
    }
    return exact_global_topk_pairs_cpu(all_parts.data(), all_parts.size(), topk);
}

} // namespace nemochonk
} // namespace hf
