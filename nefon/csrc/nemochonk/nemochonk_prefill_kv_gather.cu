#include "nemochonk_prefill_kv_gather.cuh"

#include <algorithm>
#include <cstdint>

#if W85_PFG_HAS_HIP

namespace hf {
namespace nemochonk {
namespace w85_prefill_kv_gather {
namespace {

__device__ __forceinline__ uint4 pfg_ld_u4_nt(const uint4* p) {
    using u32x4_nt = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint32_t pfg_warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t pfg_warp_prefix_incl_u32(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// Kernel 1: Mark 1-bit-per-token bitmap of selected causal KV positions.
__global__ __launch_bounds__(256)
void dsa_pfg_mark_bitmap_kernel(
    const int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    uint32_t* __restrict__ d_bitmap,
    int past_len,
    int total_pos,
    int M,
    int topk_cap)
{
    const int m = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || j >= topk_cap) return;
    const int n_sel = d_topk_counts ? min(max(0, d_topk_counts[m]), topk_cap) : topk_cap;
    if (j >= n_sel) return;
    const int seq_len = min(past_len + m + 1, total_pos);
    const int32_t p = d_topk_idx[static_cast<size_t>(m) * static_cast<size_t>(topk_cap) + static_cast<size_t>(j)];
    if (p >= 0 && p < seq_len) {
        atomicOr(&d_bitmap[static_cast<uint32_t>(p) >> 5], 1u << (static_cast<uint32_t>(p) & 31u));
    }
}

// Kernel 2: 1 warp per 1024-token block (8 blocks/CTA) popcount reduction.
__global__ __launch_bounds__(256)
void dsa_pfg_count_blocks_kernel(
    const uint32_t* __restrict__ d_bitmap,
    int32_t* __restrict__ d_block_counts,
    int n_words,
    int n_blocks)
{
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + warp;
    if (blk >= n_blocks) return;
    const int wi = blk * kWordsPerBlock + lane;
    const uint32_t bits = (wi < n_words) ? d_bitmap[wi] : 0u;
    const uint32_t sum = pfg_warp_sum_u32(static_cast<uint32_t>(__popc(bits)));
    if (lane == 0) {
        d_block_counts[blk] = static_cast<int32_t>(sum);
    }
}

// Kernel 3: Looped single-CTA exclusive prefix scan (handles arbitrary n_blocks up to 8M+ tokens).
__global__ __launch_bounds__(256)
void dsa_pfg_prefix_blocks_kernel(
    int32_t* __restrict__ d_block_counts,
    int n_blocks)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_carry;
    if (tid == 0) s_carry = 0u;
    __syncthreads();

    for (int base = 0; base < n_blocks; base += 256) {
        const int idx = base + tid;
        const uint32_t v = (idx < n_blocks) ? static_cast<uint32_t>(d_block_counts[idx]) : 0u;
        const uint32_t incl = pfg_warp_prefix_incl_u32(v, lane);
        if (lane == 31) s_warp_tot[warp] = incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t a = s_carry;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t t = s_warp_tot[w];
                s_warp_tot[w] = a;
                a += t;
            }
            s_carry = a;
        }
        __syncthreads();
        if (idx < n_blocks) {
            d_block_counts[idx] = static_cast<int32_t>(s_warp_tot[warp] + (incl - v));
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_block_counts[n_blocks] = static_cast<int32_t>(s_carry);
    }
}

// Kernel 4: 1 warp per 1024-token block assigns strictly ascending unique_pos & pos_to_compact.
__global__ __launch_bounds__(256)
void dsa_pfg_assign_compact_kernel(
    const uint32_t* __restrict__ d_bitmap,
    const int32_t* __restrict__ d_block_counts,
    int32_t* __restrict__ d_pos_to_compact,
    int32_t* __restrict__ d_unique_pos,
    int n_words,
    int n_blocks,
    int total_pos,
    size_t max_unique_cap)
{
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + warp;
    if (blk >= n_blocks) return;

    const int wi = blk * kWordsPerBlock + lane;
    uint32_t bits = (wi < n_words) ? d_bitmap[wi] : 0u;
    const uint32_t pop = static_cast<uint32_t>(__popc(bits));
    const uint32_t incl = pfg_warp_prefix_incl_u32(pop, lane);
    const int32_t base_slot = d_block_counts[blk] + static_cast<int32_t>(incl - pop);

    int32_t slot = base_slot;
    const int p_base = wi << 5;
    while (bits != 0u) {
        const int b = __ffs(static_cast<int>(bits)) - 1;
        bits &= (bits - 1u);
        const int32_t p = p_base + b;
        if (p < total_pos && slot >= 0 && static_cast<size_t>(slot) < max_unique_cap) {
            d_pos_to_compact[static_cast<size_t>(p)] = slot;
            d_unique_pos[static_cast<size_t>(slot)] = p;
        }
        ++slot;
    }
}

// Kernel 5a: K4V2 256-B fast path — 2 rows/warp, 16 rows/CTA, 32/32 lanes active!
// Software-pipelined 2-pair unroll issues up to 2 non-temporal uint4 PCIe reads per lane.
template <bool HAS_CUR_KV>
__global__ __launch_bounds__(256)
void dsa_pfg_gather_k4v2_256_dcount_kernel(
    const uint8_t* __restrict__ kv_cache_host_dev,
    const uint8_t* __restrict__ d_cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_unique_cnt,
    int total_pos,
    size_t max_unique_cap,
    uint8_t* __restrict__ d_compact_kv)
{
    const int ucnt = *d_unique_cnt;
    if (ucnt <= 0 || static_cast<size_t>(ucnt) > max_unique_cap) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_in_pair = lane >> 4; // 0 or 1
    const int col_u4 = lane & 15;      // 0..15 (256-B coalesced transaction per half-warp)
    const int stride_rows = static_cast<int>(gridDim.x) * 16;

    auto resolve_row_u4 = [&](int slot, bool& ok, bool& from_cur) -> const uint4* {
        if (slot >= ucnt) { ok = false; from_cur = false; return nullptr; }
        const int32_t src_p = d_unique_pos[slot];
        if (src_p < 0 || src_p >= total_pos) { ok = false; from_cur = false; return nullptr; }
        ok = true;
        if constexpr (HAS_CUR_KV) {
            if (src_p >= cur_kv_past && (src_p - cur_kv_past) < cur_kv_m) {
                from_cur = true;
                return reinterpret_cast<const uint4*>(
                    d_cur_kv + static_cast<size_t>(src_p - cur_kv_past) * static_cast<size_t>(kK4V2RowBytes)) + col_u4;
            }
        }
        from_cur = false;
        return reinterpret_cast<const uint4*>(
            kv_cache_host_dev + static_cast<size_t>(src_p) * static_cast<size_t>(kK4V2RowBytes)) + col_u4;
    };

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    int base = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    for (; base + stride_rows < ucnt; base += stride_rows * 2) {
        const int s0 = base + row_in_pair;
        const int s1 = base + stride_rows + row_in_pair;
        bool ok0 = false, cur0 = false;
        bool ok1 = false, cur1 = false;
        const uint4* p0 = resolve_row_u4(s0, ok0, cur0);
        const uint4* p1 = resolve_row_u4(s1, ok1, cur1);

        // Issue both PCIe reads back-to-back before storing to HBM.
        uint4 v0 = zero4;
        uint4 v1 = zero4;
        if (ok0) v0 = cur0 ? (*p0) : pfg_ld_u4_nt(p0);
        if (ok1) v1 = cur1 ? (*p1) : pfg_ld_u4_nt(p1);

        if (s0 < ucnt) {
            uint4* d0 = reinterpret_cast<uint4*>(
                d_compact_kv + static_cast<size_t>(s0) * static_cast<size_t>(kK4V2RowBytes)) + col_u4;
            *d0 = v0;
        }
        if (s1 < ucnt) {
            uint4* d1 = reinterpret_cast<uint4*>(
                d_compact_kv + static_cast<size_t>(s1) * static_cast<size_t>(kK4V2RowBytes)) + col_u4;
            *d1 = v1;
        }
    }
    if (base < ucnt) {
        const int s0 = base + row_in_pair;
        if (s0 < ucnt) {
            bool ok0 = false, cur0 = false;
            const uint4* p0 = resolve_row_u4(s0, ok0, cur0);
            const uint4 v0 = ok0 ? (cur0 ? (*p0) : pfg_ld_u4_nt(p0)) : zero4;
            uint4* d0 = reinterpret_cast<uint4*>(
                d_compact_kv + static_cast<size_t>(s0) * static_cast<size_t>(kK4V2RowBytes)) + col_u4;
            *d0 = v0;
        }
    }
}

// Kernel 5b: General uint4 or arbitrary byte-tail gather (1 warp/row, 8 rows/CTA).
__global__ __launch_bounds__(256)
void dsa_pfg_gather_generic_dcount_kernel(
    const uint8_t* __restrict__ kv_cache_host_dev,
    const uint8_t* __restrict__ d_cur_kv,
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_unique_cnt,
    int total_pos,
    size_t max_unique_cap,
    uint8_t* __restrict__ d_compact_kv,
    size_t row_bytes)
{
    const int ucnt = *d_unique_cnt;
    if (ucnt <= 0 || static_cast<size_t>(ucnt) > max_unique_cap) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const bool u4_row = ((row_bytes & 15ULL) == 0ULL) &&
                        ((reinterpret_cast<uintptr_t>(kv_cache_host_dev) & 15u) == 0u) &&
                        ((d_cur_kv == nullptr) || ((reinterpret_cast<uintptr_t>(d_cur_kv) & 15u) == 0u)) &&
                        ((reinterpret_cast<uintptr_t>(d_compact_kv) & 15u) == 0u);
    const int n_u4 = static_cast<int>(row_bytes >> 4);
    const int stride_rows = static_cast<int>(gridDim.x) * 8;

    for (int slot = static_cast<int>(blockIdx.x) * 8 + warp; slot < ucnt; slot += stride_rows) {
        const int32_t src_p = d_unique_pos[slot];
        uint8_t* dst = d_compact_kv + static_cast<size_t>(slot) * row_bytes;
        if (src_p < 0 || src_p >= total_pos) {
            if (u4_row) {
                uint4* d4 = reinterpret_cast<uint4*>(dst);
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (int i = lane; i < n_u4; i += 32) d4[i] = z4;
            } else {
                for (size_t i = static_cast<size_t>(lane); i < row_bytes; i += 32ULL) dst[i] = 0u;
            }
            continue;
        }
        const bool in_cur = (d_cur_kv != nullptr) &&
                            (src_p >= cur_kv_past) &&
                            ((src_p - cur_kv_past) < cur_kv_m);
        const uint8_t* src = in_cur
            ? (d_cur_kv + static_cast<size_t>(src_p - cur_kv_past) * row_bytes)
            : (kv_cache_host_dev + static_cast<size_t>(src_p) * row_bytes);
        if (u4_row) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            for (int i = lane; i < n_u4; i += 32) {
                d4[i] = in_cur ? s4[i] : pfg_ld_u4_nt(s4 + i);
            }
        } else {
            for (size_t i = static_cast<size_t>(lane); i < row_bytes; i += 32ULL) {
                dst[i] = src[i];
            }
        }
    }
}

// Kernel 6: Remap top-K indices to compact VRAM stage slots.
__global__ __launch_bounds__(256)
void dsa_pfg_remap_topk_kernel(
    const int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    const int32_t* __restrict__ d_pos_to_compact,
    int32_t* __restrict__ d_remapped_topk,
    int past_len,
    int total_pos,
    int M,
    int topk_cap)
{
    const int m = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (m >= M || j >= topk_cap) return;
    const int n_sel = d_topk_counts ? min(max(0, d_topk_counts[m]), topk_cap) : topk_cap;
    const int seq_len = min(past_len + m + 1, total_pos);
    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(topk_cap) + static_cast<size_t>(j);
    if (j < n_sel) {
        const int32_t p = d_topk_idx[idx];
        d_remapped_topk[idx] = (p >= 0 && p < seq_len) ? d_pos_to_compact[static_cast<size_t>(p)] : -1;
    } else {
        d_remapped_topk[idx] = -1;
    }
}

} // namespace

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
    StreamHandle stream)
{
    out_staged_kv = kv_cache_host_dev;
    out_remapped_topk = d_topk_idx;
    if (!kv_native_pinned || !kv_cache_host_dev || !d_topk_idx || !staging_buf ||
        M <= 0 || topk_cap <= 0 || row_bytes == 0 || past_len < topk_cap) {
        return false;
    }
    const int total_pos = past_len + M;
    const PrefillKvGatherLayout lay = compute_pfg_layout(
        total_pos, M, topk_cap, row_bytes, staging_bytes);
    if (!lay.valid || !lay.pigeonhole_safe) {
        return false;
    }

    uint8_t* base = static_cast<uint8_t*>(staging_buf);
    uint32_t* d_bitmap         = reinterpret_cast<uint32_t*>(base + lay.bitmap_off);
    int32_t*  d_block_counts   = reinterpret_cast<int32_t*>(base + lay.bcount_off);
    int32_t*  d_pos_to_compact = reinterpret_cast<int32_t*>(base + lay.map_off);
    int32_t*  d_remapped_topk  = reinterpret_cast<int32_t*>(base + lay.remap_off);
    int32_t*  d_unique_pos     = reinterpret_cast<int32_t*>(base + lay.upos_off);
    uint8_t*  d_compact_kv     = base + lay.compact_kv_off;

    if (hipMemsetAsync(d_bitmap, 0, static_cast<size_t>(lay.n_words) * sizeof(uint32_t), stream) != hipSuccess) {
        return false;
    }

    const dim3 topk_grid(static_cast<unsigned>((topk_cap + 255) / 256), static_cast<unsigned>(M));
    const unsigned blk_grid = static_cast<unsigned>((lay.n_blocks + 7) / 8);

    hipLaunchKernelGGL(
        dsa_pfg_mark_bitmap_kernel,
        topk_grid, dim3(256u), 0, stream,
        d_topk_idx, d_topk_counts, d_bitmap, past_len, total_pos, M, topk_cap);
    hipLaunchKernelGGL(
        dsa_pfg_count_blocks_kernel,
        dim3(blk_grid), dim3(256u), 0, stream,
        d_bitmap, d_block_counts, lay.n_words, lay.n_blocks);
    hipLaunchKernelGGL(
        dsa_pfg_prefix_blocks_kernel,
        dim3(1u), dim3(256u), 0, stream,
        d_block_counts, lay.n_blocks);
    hipLaunchKernelGGL(
        dsa_pfg_assign_compact_kernel,
        dim3(blk_grid), dim3(256u), 0, stream,
        d_bitmap, d_block_counts, d_pos_to_compact, d_unique_pos,
        lay.n_words, lay.n_blocks, total_pos, lay.max_unique_cap);

    const bool aligned_k4v2 =
        (row_bytes == static_cast<size_t>(kK4V2RowBytes)) &&
        ((reinterpret_cast<uintptr_t>(kv_cache_host_dev) & 15u) == 0u) &&
        ((d_cur_kv == nullptr) || ((reinterpret_cast<uintptr_t>(d_cur_kv) & 15u) == 0u)) &&
        ((reinterpret_cast<uintptr_t>(d_compact_kv) & 15u) == 0u);
    const size_t est_rows = std::min<size_t>(
        static_cast<size_t>(M) * static_cast<size_t>(topk_cap),
        lay.max_unique_cap);

    if (aligned_k4v2) {
        const unsigned g_blocks = static_cast<unsigned>(
            std::clamp<size_t>((est_rows + 15ULL) / 16ULL, 1ULL, static_cast<size_t>(kMaxGatherBlocks)));
        if (d_cur_kv != nullptr && cur_kv_m > 0) {
            hipLaunchKernelGGL(
                (dsa_pfg_gather_k4v2_256_dcount_kernel<true>),
                dim3(g_blocks), dim3(256u), 0, stream,
                kv_cache_host_dev, d_cur_kv, cur_kv_past, cur_kv_m,
                d_unique_pos, d_block_counts + lay.n_blocks,
                total_pos, lay.max_unique_cap, d_compact_kv);
        } else {
            hipLaunchKernelGGL(
                (dsa_pfg_gather_k4v2_256_dcount_kernel<false>),
                dim3(g_blocks), dim3(256u), 0, stream,
                kv_cache_host_dev, nullptr, 0, 0,
                d_unique_pos, d_block_counts + lay.n_blocks,
                total_pos, lay.max_unique_cap, d_compact_kv);
        }
    } else {
        const unsigned g_blocks = static_cast<unsigned>(
            std::clamp<size_t>((est_rows + 7ULL) / 8ULL, 1ULL, static_cast<size_t>(kMaxGatherBlocks)));
        hipLaunchKernelGGL(
            dsa_pfg_gather_generic_dcount_kernel,
            dim3(g_blocks), dim3(256u), 0, stream,
            kv_cache_host_dev, d_cur_kv, cur_kv_past, cur_kv_m,
            d_unique_pos, d_block_counts + lay.n_blocks,
            total_pos, lay.max_unique_cap, d_compact_kv, row_bytes);
    }

    hipLaunchKernelGGL(
        dsa_pfg_remap_topk_kernel,
        topk_grid, dim3(256u), 0, stream,
        d_topk_idx, d_topk_counts, d_pos_to_compact, d_remapped_topk,
        past_len, total_pos, M, topk_cap);

    if (hipGetLastError() != hipSuccess) {
        return false;
    }
    out_staged_kv = d_compact_kv;
    out_remapped_topk = d_remapped_topk;
    return true;
}

} // namespace w85_prefill_kv_gather
} // namespace nemochonk
} // namespace hf

#endif // W85_PFG_HAS_HIP
