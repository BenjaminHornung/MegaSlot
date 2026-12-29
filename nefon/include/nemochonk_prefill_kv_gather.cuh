#pragma once

// ============================================================================
// Wave-85 Track 6: Post-Spill Prefill GPU Coalesced Pinned-KV Gather
//   - Replaces CPU 8-thread tiled KV gather & legacy 1-warp/row (50% idle
//     lanes on 256-B K4V2 rows!) with a 1-bit-bitmap deduplicating, strictly
//     ascending, 2-rows-per-warp (16 rows/CTA, 32/32 lanes active) uint4
//     non-temporal PCIe gather directly into the VRAM KV stage.
//   - Zero CPU wakeup, zero CPU memcpy staging bounce, zero D2H sync!
//   - Clean fail-closed fallback to CPU gather whenever !kv_native_pinned.
//   - 0 B extra VRAM (reuses d_scratch_bf16_).
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <vector>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define W85_PFG_HAS_HIP 1
#else
#define W85_PFG_HAS_HIP 0
#endif

namespace hf {
namespace nemochonk {
namespace w85_prefill_kv_gather {

#if W85_PFG_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

inline constexpr int kWordsPerBlock   = 32;    // 32 * 32 bits = 1024 tokens per block
inline constexpr int kTokensPerBlock  = 1024;
inline constexpr int kK4V2RowBytes    = 256;
inline constexpr int kMaxGatherBlocks = 384;   // 4 CTAs/CU on 96-CU gfx1100

inline constexpr size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// Fail-closed gate: returns false if the host KV pool is not native-pinned.
inline constexpr bool prefill_gpu_pinned_kv_gather_eligible(
    bool flag_enabled,
    bool kv_native_pinned,
    bool sparse_all_rows,
    bool has_staging_buf,
    int M,
    int total_pos,
    int topk) noexcept
{
    return flag_enabled && kv_native_pinned && sparse_all_rows &&
           has_staging_buf && (M > 8) && (topk > 0) && (total_pos > topk);
}

struct PrefillKvGatherLayout {
    bool   valid           = false;
    bool   pigeonhole_safe = false;
    int    total_pos       = 0;
    int    n_words         = 0;
    int    n_blocks        = 0;
    size_t bitmap_off      = 0;
    size_t bitmap_bytes    = 0;
    size_t bcount_off      = 0;
    size_t bcount_bytes    = 0;
    size_t map_off         = 0;
    size_t map_bytes       = 0;
    size_t remap_off       = 0;
    size_t remap_bytes     = 0;
    size_t upos_off        = 0;
    size_t upos_bytes      = 0;
    size_t compact_kv_off  = 0;
    size_t max_unique_cap  = 0;
};

inline constexpr PrefillKvGatherLayout compute_pfg_layout(
    int total_pos,
    int M,
    int topk_cap,
    size_t row_bytes,
    size_t staging_bytes) noexcept
{
    PrefillKvGatherLayout L{};
    if (total_pos <= 0 || M <= 0 || topk_cap <= 0 || row_bytes == 0 || staging_bytes <= 512ULL) {
        return L;
    }
    const int n_words  = (total_pos + 31) >> 5;
    const int n_blocks = (n_words + kWordsPerBlock - 1) >> 5;
    const size_t bitmap_bytes = align256(static_cast<size_t>(n_words) * sizeof(uint32_t));
    const size_t bcount_bytes = align256(static_cast<size_t>(n_blocks + 1) * sizeof(int32_t));
    const size_t map_bytes    = align256(static_cast<size_t>(total_pos) * sizeof(int32_t));
    const size_t k = static_cast<size_t>(topk_cap);
    const size_t m = static_cast<size_t>(M);
    if (m > (std::numeric_limits<size_t>::max() / k)) return L;
    const size_t mk = m * k;
    if (mk > ((std::numeric_limits<size_t>::max() - 255ULL) / sizeof(int32_t))) return L;
    const size_t remap_bytes = align256(mk * sizeof(int32_t));

    // Overflow-safe check of fixed + remap header.
    size_t meta = 0;
    if (bitmap_bytes > staging_bytes - meta) return L;
    meta += bitmap_bytes;
    if (bcount_bytes > staging_bytes - meta) return L;
    meta += bcount_bytes;
    if (map_bytes    > staging_bytes - meta) return L;
    meta += map_bytes;
    if (remap_bytes  > staging_bytes - meta) return L;
    meta += remap_bytes;
    if (meta + row_bytes + 512ULL >= staging_bytes) return L;

    const size_t rem = staging_bytes - meta - 256ULL;
    const size_t per_u = row_bytes + sizeof(int32_t);
    const size_t max_u = rem / per_u;
    if (max_u == 0) return L;

    const size_t upos_bytes = align256(max_u * sizeof(int32_t));
    if (meta + upos_bytes >= staging_bytes) return L;
    const size_t kv_avail = staging_bytes - (meta + upos_bytes);
    const size_t kv_cap = kv_avail / row_bytes;
    const size_t eff_cap = (kv_cap < max_u) ? kv_cap : max_u;
    if (eff_cap == 0) return L;

    L.valid           = true;
    L.pigeonhole_safe = (m <= (eff_cap / k));
    L.total_pos       = total_pos;
    L.n_words         = n_words;
    L.n_blocks        = n_blocks;
    L.bitmap_off      = 0;
    L.bitmap_bytes    = bitmap_bytes;
    L.bcount_off      = bitmap_bytes;
    L.bcount_bytes    = bcount_bytes;
    L.map_off         = L.bcount_off + bcount_bytes;
    L.map_bytes       = map_bytes;
    L.remap_off       = L.map_off + map_bytes;
    L.remap_bytes     = remap_bytes;
    L.upos_off        = L.remap_off + remap_bytes;
    L.upos_bytes      = upos_bytes;
    L.compact_kv_off  = L.upos_off + upos_bytes;
    L.max_unique_cap  = eff_cap;
    return L;
}

inline constexpr int dsa_pfg_max_sub_m(
    int total_pos,
    int topk_cap,
    size_t row_bytes,
    size_t staging_bytes) noexcept
{
    if (total_pos <= 0 || topk_cap <= 0 || row_bytes == 0 || staging_bytes <= 512ULL) return 0;
    const int n_words  = (total_pos + 31) >> 5;
    const int n_blocks = (n_words + kWordsPerBlock - 1) >> 5;
    const size_t fixed_meta =
        align256(static_cast<size_t>(n_words) * sizeof(uint32_t)) +
        align256(static_cast<size_t>(n_blocks + 1) * sizeof(int32_t)) +
        align256(static_cast<size_t>(total_pos) * sizeof(int32_t));
    if (fixed_meta + row_bytes + 512ULL >= staging_bytes) return 0;
    const size_t avail = staging_bytes - fixed_meta;
    if (avail <= 768ULL) return 0;
    const size_t per_sel = row_bytes + 2ULL * sizeof(int32_t);
    const size_t k = static_cast<size_t>(topk_cap);
    if (k > (std::numeric_limits<size_t>::max() / per_sel)) return 0;
    size_t m_max = (avail - 768ULL) / (k * per_sel);
    if (m_max > 0x7FFFFFFFULL) m_max = 0x7FFFFFFFULL;
    while (m_max > 0) {
        const PrefillKvGatherLayout lay = compute_pfg_layout(
            total_pos, static_cast<int>(m_max), topk_cap, row_bytes, staging_bytes);
        if (lay.valid && lay.pigeonhole_safe) break;
        --m_max;
    }
    return static_cast<int>(m_max);
}

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

struct PfgEmulateResult {
    bool                 ok = false;
    int32_t              unique_cnt = 0;
    bool                 used_u4_fast_k4v2 = false;
    bool                 used_u4_general = false;
    std::vector<int32_t> unique_pos;
    std::vector<int32_t> remapped_topk;
    std::vector<uint8_t> compact_kv;
    PrefillKvGatherLayout layout{};
};

// Pure-CPU exact mirror of the 6 GPU kernels for bit-exact ASan/UBSan parity testing.
// Fails closed (returns ok=false) if !kv_native_pinned.
inline PfgEmulateResult w85_pfg_gather_emulate_cpu(
    bool kv_native_pinned,
    const uint8_t* kv_host_pinned,
    const uint8_t* cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    size_t staging_bytes)
{
    PfgEmulateResult res{};
    if (!kv_native_pinned || !kv_host_pinned || !topk_idx || M <= 0 || topk_cap <= 0 || row_bytes == 0) {
        return res;
    }
    if (past_len < topk_cap) return res;
    const int total_pos = past_len + M;
    const PrefillKvGatherLayout lay = compute_pfg_layout(total_pos, M, topk_cap, row_bytes, staging_bytes);
    if (!lay.valid || !lay.pigeonhole_safe) return res;
    res.layout = lay;

    // 1. Mark 1-bit-per-token bitmap (matches dsa_pfg_mark_bitmap_kernel).
    std::vector<uint32_t> bitmap(static_cast<size_t>(lay.n_words), 0u);
    for (int m = 0; m < M; ++m) {
        const int n_sel = topk_counts ? std::max(0, std::min(topk_counts[m], topk_cap)) : topk_cap;
        const int seq_len = std::min(past_len + m + 1, total_pos);
        for (int j = 0; j < n_sel; ++j) {
            const int32_t p = topk_idx[static_cast<size_t>(m) * static_cast<size_t>(topk_cap) + static_cast<size_t>(j)];
            if (p >= 0 && p < seq_len) {
                bitmap[static_cast<size_t>(p >> 5)] |= (1u << (p & 31));
            }
        }
    }

    // 2. Count 1024-token blocks (matches dsa_pfg_count_blocks_kernel).
    std::vector<int32_t> block_counts(static_cast<size_t>(lay.n_blocks + 1), 0);
    for (int blk = 0; blk < lay.n_blocks; ++blk) {
        int32_t c = 0;
        const int w0 = blk * kWordsPerBlock;
        const int w1 = std::min(w0 + kWordsPerBlock, lay.n_words);
        for (int w = w0; w < w1; ++w) {
            c += __builtin_popcount(bitmap[static_cast<size_t>(w)]);
        }
        block_counts[static_cast<size_t>(blk)] = c;
    }

    // 3. Exclusive prefix sum (matches dsa_pfg_prefix_blocks_kernel).
    int32_t running = 0;
    for (int blk = 0; blk < lay.n_blocks; ++blk) {
        const int32_t v = block_counts[static_cast<size_t>(blk)];
        block_counts[static_cast<size_t>(blk)] = running;
        running += v;
    }
    block_counts[static_cast<size_t>(lay.n_blocks)] = running;
    const int32_t ucnt = running;
    if (ucnt < 0 || static_cast<size_t>(ucnt) > lay.max_unique_cap) return res;

    // 4. Assign strictly ascending unique_pos & pos_to_compact (matches dsa_pfg_assign_compact_kernel).
    std::vector<int32_t> pos_to_compact(static_cast<size_t>(total_pos), -1);
    res.unique_pos.assign(static_cast<size_t>(ucnt), -1);
    for (int blk = 0; blk < lay.n_blocks; ++blk) {
        int32_t slot = block_counts[static_cast<size_t>(blk)];
        const int w0 = blk * kWordsPerBlock;
        const int w1 = std::min(w0 + kWordsPerBlock, lay.n_words);
        for (int w = w0; w < w1; ++w) {
            uint32_t bits = bitmap[static_cast<size_t>(w)];
            while (bits != 0u) {
                const int b = __builtin_ctz(bits);
                bits &= (bits - 1u);
                const int32_t p = (w << 5) + b;
                if (p < total_pos && static_cast<size_t>(slot) < lay.max_unique_cap) {
                    pos_to_compact[static_cast<size_t>(p)] = slot;
                    res.unique_pos[static_cast<size_t>(slot)] = p;
                }
                ++slot;
            }
        }
    }

    // 5. Gather rows mirroring GPU dispatch (fast K4V2 256-B 2-row/warp uint4, general uint4, or byte-tail).
    res.unique_cnt = ucnt;
    res.compact_kv.assign(static_cast<size_t>(ucnt) * row_bytes, 0u);
    const bool aligned16 = ((row_bytes & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<uintptr_t>(kv_host_pinned) & 15u) == 0u) &&
                           ((cur_kv == nullptr) || ((reinterpret_cast<uintptr_t>(cur_kv) & 15u) == 0u)) &&
                           ((reinterpret_cast<uintptr_t>(res.compact_kv.data()) & 15u) == 0u);
    res.used_u4_fast_k4v2 = aligned16 && (row_bytes == static_cast<size_t>(kK4V2RowBytes));
    res.used_u4_general   = aligned16 && !res.used_u4_fast_k4v2;

    for (int32_t slot = 0; slot < ucnt; ++slot) {
        const int32_t src_p = res.unique_pos[static_cast<size_t>(slot)];
        uint8_t* dst = res.compact_kv.data() + static_cast<size_t>(slot) * row_bytes;
        if (src_p < 0 || src_p >= total_pos) {
            std::memset(dst, 0, row_bytes);
            continue;
        }
        const bool in_cur = (cur_kv != nullptr) &&
                            (src_p >= cur_kv_past) &&
                            ((src_p - cur_kv_past) < cur_kv_m);
        const uint8_t* src = in_cur
            ? (cur_kv + static_cast<size_t>(src_p - cur_kv_past) * row_bytes)
            : (kv_host_pinned + static_cast<size_t>(src_p) * row_bytes);
        if (aligned16) {
            const size_t n16 = row_bytes >> 4;
            for (size_t i = 0; i < n16; ++i) {
                std::memcpy(dst + i * 16, src + i * 16, 16);
            }
        } else {
            std::memcpy(dst, src, row_bytes);
        }
    }

    // 6. Remap top-K (matches dsa_pfg_remap_topk_kernel).
    res.remapped_topk.assign(static_cast<size_t>(M) * static_cast<size_t>(topk_cap), -1);
    for (int m = 0; m < M; ++m) {
        const int n_sel = topk_counts ? std::max(0, std::min(topk_counts[m], topk_cap)) : topk_cap;
        const int seq_len = std::min(past_len + m + 1, total_pos);
        for (int j = 0; j < n_sel; ++j) {
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(topk_cap) + static_cast<size_t>(j);
            const int32_t p = topk_idx[idx];
            if (p >= 0 && p < seq_len) {
                res.remapped_topk[idx] = pos_to_compact[static_cast<size_t>(p)];
            }
        }
    }

    res.ok = true;
    return res;
}

#endif // host-only emulation helper

// ============================================================================
// HIP Zero-Sync GPU Pinned-KV Gather Launcher
//   Returns false (fail-closed) whenever !kv_native_pinned or layout ineligible.
// ============================================================================

#if W85_PFG_HAS_HIP
bool launch_dsa_prefill_pinned_kv_gather_nosync(
    bool kv_native_pinned,
    const uint8_t* kv_cache_host_dev,
    const uint8_t* d_cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    StreamHandle stream);
#endif

} // namespace w85_prefill_kv_gather
} // namespace nemochonk
} // namespace hf
