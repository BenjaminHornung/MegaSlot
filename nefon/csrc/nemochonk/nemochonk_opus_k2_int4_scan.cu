// ============================================================================
// Opus 5.6 Top-12 #4: K2 INT4-WMMA DSA Prefill Scan + Warm Threshold (gfx1100)
// ============================================================================
// Standalone HIP TU implementing:
//   1. opus_k2_prep_q_i4_kernel<Q_BITS>
//        Packs FP32 WHT-128 indexer queries [M, 4, 128] into tiled int4/uint4
//        slices (Q_BITS=12 -> 3 slices, <1e-3 FP32 parity; Q_BITS=8 -> 2 slices,
//        bit-exact vs INT8-Q Opus K2 reference), plus q_half_sc & q_bias = -15*qsum.
//   2. opus_k2_warm_tau_from_indices_kernel<Q_BITS, CAUSAL>
//        Computes exact lower-bound warm threshold tau[q] from a previous Top-K
//        seed list (for seed_k == topk distinct valid keys, min score is an exact
//        0-FN lower bound!). Fails closed to -FLT_MAX on duplicates/invalid keys.
//   3. opus_k2_int4_wmma_scan_kernel<Q_BITS, CAUSAL, EMIT_DENSE>
//        4 Wave32s/WG (128 threads) share 16 queries x 4 heads in LDS:
//          - Q_BITS=8:  10.25 KiB LDS (+4 KiB candidate staging when !EMIT_DENSE = 14,592 B -> 8 CTAs/WGP)
//          - Q_BITS=12: 14.25 KiB LDS (+4 KiB candidate staging when !EMIT_DENSE = 18,688 B -> 6 CTAs/WGP)
//        Each Wave32 independently streams a disjoint key slab using ZERO-COPY
//        8-byte aligned uint2 loads matching the engine's exact 72 B/tok layout.
//        RDNA3 fast path uses native __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32
//        (245.76 TOPS raw iu4 rate on RX 7900 XTX).
//        Zero barriers inside the key loop; single __syncthreads after Q load.
//        Warm-threshold candidate filter uses ballot_w32 early skip + atomicAdd
//        with overflow detection (*d_overflow = 1 when cand_cnt[q] > cand_cap).
//        Ties (score == tau) are admitted deterministically by lowest key index
//        (W19-6): only ties inside the first topk keys of the scanned range are
//        kept (tie rank(k) <= k - key_base < topk), so the admitted ties are
//        always the lowest-index ties of the row regardless of workgroup order
//        (0 atomics, 0 cross-wave state). Rows that still hold fewer than topk
//        candidates under-fill cand_cnt and are recomputed exactly (and again
//        index-deterministically) by the overflow rescue.
//
// Offline compile (0% GPU):
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
//     hipcc --offload-arch=gfx1100 -O3 -std=c++20 -mllvm -amdgpu-enable-vopd=0 \
//     -Inefon/include -S --cuda-device-only \
//     nefon/csrc/nemochonk/nemochonk_opus_k2_int4_scan.cu -o /tmp/opus_k2.s
// ============================================================================

#include "nemochonk_opus_k2_int4_scan.cuh"
#include "nemochonk_qfold_indexer.cuh"

#if !NEFON_OPUS_K2_HAS_HIP
#error "nemochonk_opus_k2_int4_scan.cu must be compiled with hipcc"
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__))
#define NEFON_OPUS_K2_RDNA3_WMMA 1
#else
#define NEFON_OPUS_K2_RDNA3_WMMA 0
#endif

namespace hf {
namespace nemochonk {
namespace opus_k2 {
namespace {

using k2_i2 = int32_t __attribute__((ext_vector_type(2)));
using k2_i8 = int32_t __attribute__((ext_vector_type(8)));
using k2_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using k2_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

#if defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b128) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define NEFON_OPUS_K2_HAS_BUF_RSRC 1
#else
#define NEFON_OPUS_K2_HAS_BUF_RSRC 0
#endif

// Max key count whose 72 B/tok byte offsets fit strictly inside unsigned 32-bit
// raw_buffer_load voffset (4 GiB / 72 B = 59.65M keys; guard below 59M for +2368 B prefetch).
inline constexpr uint32_t kMaxBufRsrcKeys = 59000000u;

__device__ __forceinline__ float k2_f16_bits_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#else
    return __half2float(__ushort_as_half(h));
#endif
}

__device__ __forceinline__ uint2 k2_ld_u2(const uint8_t* p) {
    return *reinterpret_cast<const uint2*>(p);
}

__device__ __forceinline__ uint4 k2_ld_u4(const uint8_t* p) {
    return *reinterpret_cast<const uint4*>(p);
}

// 16-byte load from an 8-byte aligned address (72 B key rows are only 8-byte aligned).
#if !NEFON_OPUS_K2_HAS_BUF_RSRC
struct alignas(8) K2U4A8 { uint32_t x, y, z, w; };
__device__ __forceinline__ K2U4A8 k2_ld_u4_a8(const uint8_t* p) {
    return *reinterpret_cast<const K2U4A8*>(p);
}
#endif

// SGPR-hoisted raw buffer resource helper for gfx11/gfx12 (0x31004000u matches
// gemm_trellis_prefill.cu / AMD CK CK_BUFFER_RESOURCE_3RD_DWORD):
//   - Base pointer stays in SGPRs s[base:base+3]
//   - Per-thread byte offset is 32-bit unsigned (safe up to 59M keys @ 72 B/tok << 4 GiB)
//   - Eliminates 64-bit v_mad_u64_u32 / v_add_co pointer math in the key-sweep loop
//   - Preserves s_clause and immediate offset: folding across +0/+16/+32/+48/+64/+1152/+2304!
#if NEFON_OPUS_K2_HAS_BUF_RSRC
using k2_gptr_u8 = const uint8_t __attribute__((address_space(1)))*;
struct K2BufRsrc {
    __amdgpu_buffer_rsrc_t rsrc;
};

__device__ __forceinline__ K2BufRsrc k2_make_buf_rsrc(const uint8_t* p) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    const k2_gptr_u8 gp = reinterpret_cast<k2_gptr_u8>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    K2BufRsrc out;
    out.rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint8_t __attribute__((address_space(1)))*>(gp),
        0, 0xFFFFFFFFu, 0x31004000u);
    return out;
}

template <bool SLC_DLC = false>
__device__ __forceinline__ uint32_t k2_buf_ld_b32(K2BufRsrc r, uint32_t byte_off) {
    return __builtin_amdgcn_raw_buffer_load_b32(r.rsrc, byte_off, 0, SLC_DLC ? 6 : 0);
}

template <bool SLC_DLC = false>
__device__ __forceinline__ uint2 k2_buf_ld_b64(K2BufRsrc r, uint32_t byte_off) {
    const k2_u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(r.rsrc, byte_off, 0, SLC_DLC ? 6 : 0);
    return make_uint2(v.x, v.y);
}

template <bool SLC_DLC = false>
__device__ __forceinline__ uint4 k2_buf_ld_b128(K2BufRsrc r, uint32_t byte_off) {
    const k2_u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r.rsrc, byte_off, 0, SLC_DLC ? 6 : 0);
    return make_uint4(v.x, v.y, v.z, v.w);
}
#else
struct K2BufRsrc {
    const uint8_t* ptr;
};

__device__ __forceinline__ K2BufRsrc k2_make_buf_rsrc(const uint8_t* p) {
    return K2BufRsrc{p};
}

template <bool SLC_DLC = false>
__device__ __forceinline__ uint32_t k2_buf_ld_b32(K2BufRsrc r, uint32_t byte_off) {
    return *reinterpret_cast<const uint32_t*>(r.ptr + byte_off);
}

template <bool SLC_DLC = false>
__device__ __forceinline__ uint2 k2_buf_ld_b64(K2BufRsrc r, uint32_t byte_off) {
    return k2_ld_u2(r.ptr + byte_off);
}

template <bool SLC_DLC = false>
__device__ __forceinline__ uint4 k2_buf_ld_b128(K2BufRsrc r, uint32_t byte_off) {
    const K2U4A8 v = k2_ld_u4_a8(r.ptr + byte_off);
    return make_uint4(v.x, v.y, v.z, v.w);
}
#endif

// Per-(head, group, query) scale + bias, staged in LDS behind the query nibbles.
struct alignas(8) K2QMeta { float half_sc; int32_t bias; };
inline constexpr int kQMetaBytes    = kIdxHeads * kIdxNumGroups * kQBlockRows * 8;  // 2,048 B
inline constexpr int kQWBytes       = kIdxHeads * kQBlockRows * 4;                  //   256 B
inline constexpr int kQErrPairBytes = 8 * kQBlockRows * 4;                          //   512 B (merges to 256 B E_g)
template <int Q_BITS>
inline constexpr int kQNibbleLds    = (Q_BITS == 8) ? kQ8BytesPerQBlock : kQ12BytesPerQBlock;
template <int Q_BITS>
inline constexpr int kQBlockLds     = kQNibbleLds<Q_BITS> + kQMetaBytes + kQWBytes;
inline constexpr int kTwoStageQ8Lds = kQ8BytesPerQBlock + kQMetaBytes + kQWBytes + kQErrPairBytes; // 11,008 B

#if !(NEFON_OPUS_K2_RDNA3_WMMA && __has_builtin(__builtin_amdgcn_sudot8))
__device__ __forceinline__ int32_t k2_iu4_dot16_scalar(
    uint32_t k0, uint32_t k1,
    uint32_t q0, uint32_t q1,
    bool q_signed)
{
    int32_t acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t sh = static_cast<uint32_t>(i * 4);
        const int32_t ku0 = static_cast<int32_t>((k0 >> sh) & 0xFu);
        const int32_t ku1 = static_cast<int32_t>((k1 >> sh) & 0xFu);
        int32_t qv0 = static_cast<int32_t>((q0 >> sh) & 0xFu);
        int32_t qv1 = static_cast<int32_t>((q1 >> sh) & 0xFu);
        if (q_signed) {
            if (qv0 >= 8) qv0 -= 16;
            if (qv1 >= 8) qv1 -= 16;
        }
        acc += ku0 * qv0 + ku1 * qv1;
    }
    return acc;
}
#endif

template <bool Q_SIGNED>
__device__ __forceinline__ int32_t k2_iu4_dot16_fast(
    uint32_t k0, uint32_t k1,
    uint32_t q0, uint32_t q1)
{
#if NEFON_OPUS_K2_RDNA3_WMMA && __has_builtin(__builtin_amdgcn_sudot8)
    const int32_t c0 = __builtin_amdgcn_sudot8(
        false, static_cast<int32_t>(k0), Q_SIGNED, static_cast<int32_t>(q0), 0, false);
    return __builtin_amdgcn_sudot8(
        false, static_cast<int32_t>(k1), Q_SIGNED, static_cast<int32_t>(q1), c0, false);
#else
    return k2_iu4_dot16_scalar(k0, k1, q0, q1, Q_SIGNED);
#endif
}

template <bool Q_SIGNED>
__device__ __forceinline__ k2_i8 k2_wmma_iu4(k2_i2 fk, k2_i2 fq, k2_i8 c) {
#if NEFON_OPUS_K2_RDNA3_WMMA
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, fk, Q_SIGNED, fq, c, false);
#else
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int hi16 = lane >> 4;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_k = (v << 1) | hi16;
        const uint32_t k0 = static_cast<uint32_t>(__shfl(fk[0], src_k, 32));
        const uint32_t k1 = static_cast<uint32_t>(__shfl(fk[1], src_k, 32));
        c[v] += k2_iu4_dot16_scalar(
            k0, k1,
            static_cast<uint32_t>(fq[0]),
            static_cast<uint32_t>(fq[1]),
            Q_SIGNED);
    }
    return c;
#endif
}

// Wave-local 32-lane min reduction (used by warm_tau_from_indices).
__device__ __forceinline__ float k2_wave_min(float x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x = fminf(x, __shfl_xor(x, off, 32));
    }
    return x;
}

__device__ __forceinline__ uint32_t k2_wave_min_u32(uint32_t x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x = min(x, __shfl_xor(x, off, 32));
    }
    return x;
}

__device__ __forceinline__ uint32_t k2_wave_max_u32(uint32_t x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x = max(x, __shfl_xor(x, off, 32));
    }
    return x;
}

// Monotonic order-preserving float -> uint32_t (matches nemochonk_kernels.cu::f32_to_sortable_u32).
__device__ __forceinline__ uint32_t k2_f32_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u;
    }
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact finite lower-bound float for 11-bit MSB sortable bin `bin`:
// for every finite f with (k2_f32_to_sortable_u32(f) >> 21) >= bin, returns tau <= f.
// Fails closed to -FLT_MAX for bin <= 3 (-inf/NaN) or bin >= 2044 (+inf).
__device__ __forceinline__ float k2_sortable_bin11_floor_f32(uint32_t bin) {
    if (bin <= 3u || bin >= 2044u) {
        return -FLT_MAX;
    }
    const uint32_t u = bin << 21;
    const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    const float f = __uint_as_float(bits);
    return isfinite(f) ? f : -FLT_MAX;
}

// Exact inverse of k2_f32_to_sortable_u32 for all finite floats (-0.0f maps to +0.0f).
__device__ __forceinline__ float k2_sortable_u32_to_f32(uint32_t u) {
    const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

// Shared descending 128-thread prefix scan over 2048-bin histogram (16 bins/thread, 4 warps).
__device__ __forceinline__ void k2_find_cut_bin11_desc_128(
    const uint32_t* s_h,
    uint32_t*       s_warp_tot,
    int             tid,
    uint32_t        target,
    uint32_t&       out_cut,
    uint32_t&       out_gt,
    bool&           out_found)
{
    const int base_bin = 2047 - tid * 16;
    uint32_t local_sum = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        local_sum += s_h[base_bin - i];
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t v = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    if (lane == 31) {
        s_warp_tot[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < 4; ++w) {
            const uint32_t tmp = s_warp_tot[w];
            s_warp_tot[w] = acc;
            acc += tmp;
        }
    }
    __syncthreads();
    const uint32_t excl_before = s_warp_tot[warp] + (v - local_sum);
    out_found = (excl_before < target && excl_before + local_sum >= target);
    out_cut = 0u;
    out_gt = 0u;
    if (out_found) {
        uint32_t acc = excl_before;
        for (int i = 0; i < 16; ++i) {
            const int b = base_bin - i;
            const uint32_t c = s_h[b];
            if (acc + c >= target) {
                out_cut = static_cast<uint32_t>(b);
                out_gt  = acc;
                break;
            }
            acc += c;
        }
    }
}

// Remap compact 4096-row slab key index back to original token position (Wave-80 Mode B).
__device__ __forceinline__ uint32_t k2_remap_compact_key(
    uint32_t key_abs,
    const uint32_t* slab_orig_base,
    uint32_t num_compact_slabs)
{
    if (slab_orig_base == nullptr) return key_abs;
    const uint32_t sb = key_abs >> 12;
    return (sb < num_compact_slabs) ? (slab_orig_base[sb] + (key_abs & 4095u)) : key_abs;
}

// Compute shared strided-sample (span, s_cnt) for a 16-query block qb.
// Keys are key_base + opus_k2_sample_offset(i, span, s_cnt): strictly increasing and distinct.
// When compact_slabs == true (Mode-B compacted VRAM slab), sample across all active compact rows
// [key_base, key_base + n_keys) and apply causal orig_key < vq filtering in the histogram kernel.
template <bool CAUSAL>
__device__ __forceinline__ void k2_compute_qb_sample_span(
    uint32_t        qb,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             topk,
    int             sample_k,
    const uint32_t* vis_limit,
    uint32_t&       out_span,
    uint32_t&       out_s_cnt,
    bool            compact_slabs = false)
{
    const uint32_t key_end = key_base + n_keys;
    if (!CAUSAL || compact_slabs) {
        out_span = n_keys;
    } else {
        uint32_t v_min = key_end;
        uint32_t v_max = key_base;
        const int base_q = static_cast<int>(qb) * kQBlockRows;
        for (int r = 0; r < kQBlockRows; ++r) {
            const int qg = base_q + r;
            if (qg >= M) break;
            uint32_t vq = (vis_limit != nullptr)
                ? vis_limit[qg]
                : static_cast<uint32_t>(past_len + qg + 1);
            if (vq > key_end) vq = key_end;
            if (vq < v_min) v_min = vq;
            if (vq > v_max) v_max = vq;
        }
        const uint32_t span_min = (v_min > key_base) ? (v_min - key_base) : 0u;
        const uint32_t span_max = (v_max > key_base) ? (v_max - key_base) : 0u;
        out_span = (topk > 0 && span_min >= static_cast<uint32_t>(topk)) ? span_min : span_max;
    }
    if (sample_k <= 0 || out_span == 0u || (topk > 0 && out_span < static_cast<uint32_t>(topk))) {
        out_s_cnt = 0u;
    } else {
        const uint32_t sk_u = static_cast<uint32_t>(sample_k);
        out_s_cnt = (out_span < sk_u) ? out_span : sk_u;
    }
}

// W53C L6(a): single selector for the sample index -> key offset map, so the
// scoring kernel and both histogram passes can never disagree about which key
// a given sample slot holds. PIGEON=false is the historical uniform strided
// map; PIGEON=true is the structured 3,072-key pigeonhole set (sinks + local
// causal + strided far) proven injective in the .cuh.
template <bool PIGEON>
__device__ __forceinline__ uint32_t k2_sample_key_offset(
    uint32_t i, uint32_t span, uint32_t s_cnt)
{
    if constexpr (PIGEON) {
        return opus_k2_pigeonhole_offset(i, span, s_cnt);
    } else {
        return opus_k2_sample_offset(i, span, s_cnt);
    }
}

// Cooperative 128-thread load of one 16-query block (nibbles, scales, biases, head weights) into LDS.
// Reading scales/biases from global memory per key tile cost 32 loads x 16 cache lines (64 B row stride).
template <int Q_BITS>
__device__ __forceinline__ void k2_load_qb_to_lds_128(
    const uint8_t* __restrict__ qn_base,
    const float*   __restrict__ q_half_sc_base,
    const int32_t* __restrict__ q_bias_base,
    const float*   __restrict__ w_copy,
    int                         M,
    uint32_t                    qb,
    int                         tid,
    uint8_t*                    s_q)
{
    K2QMeta* s_meta = reinterpret_cast<K2QMeta*>(s_q + kQNibbleLds<Q_BITS>);
    float*   s_w    = reinterpret_cast<float*>(s_q + kQNibbleLds<Q_BITS> + kQMetaBytes);
    const K2BufRsrc qhs_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc_base));
    const K2BufRsrc qb_rsrc  = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_bias_base));
    const K2BufRsrc w_rsrc   = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(w_copy));
    const K2BufRsrc qn_rsrc  = k2_make_buf_rsrc(qn_base);
    const int r = tid & (kQBlockRows - 1);
    const size_t q = static_cast<size_t>(qb) * kQBlockRows + static_cast<size_t>(r);
    const bool active = q < static_cast<size_t>(M);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int hg = (tid >> 4) + i * 8;
        const uint32_t m_off = static_cast<uint32_t>(q * (kIdxHeads * kIdxNumGroups) + static_cast<size_t>(hg)) * 4u;
        K2QMeta e;
        e.half_sc = active ? __uint_as_float(k2_buf_ld_b32(qhs_rsrc, m_off)) : 0.0f;
        e.bias    = active ? static_cast<int32_t>(k2_buf_ld_b32(qb_rsrc, m_off)) : 0;
        s_meta[hg * kQBlockRows + r] = e;
    }
    if (tid < kIdxHeads * kQBlockRows) {
        const int h = tid >> 4;
        const uint32_t w_off = static_cast<uint32_t>(q * kIdxHeads + static_cast<size_t>(h)) * 4u;
        s_w[tid] = active ? __uint_as_float(k2_buf_ld_b32(w_rsrc, w_off)) : 0.0f;
    }
    if constexpr (Q_BITS == 8) {
        const uint32_t base_off = qb * static_cast<uint32_t>(kQ8BytesPerQBlock) + static_cast<uint32_t>(tid) * 16u;
        uint4* dst = reinterpret_cast<uint4*>(s_q);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[tid + i * 128] = k2_buf_ld_b128(qn_rsrc, base_off + static_cast<uint32_t>(i * 2048));
        }
    } else {
        const uint32_t base_off = qb * static_cast<uint32_t>(kQ12BytesPerQBlock) + static_cast<uint32_t>(tid) * 16u;
        uint4* dst0 = reinterpret_cast<uint4*>(s_q);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst0[tid + i * 128] = k2_buf_ld_b128(qn_rsrc, base_off + static_cast<uint32_t>(i * 2048));
        }
        const uint32_t p1_off = base_off + static_cast<uint32_t>(kQ12Plane0Bytes);
        uint4* dst1 = reinterpret_cast<uint4*>(s_q + kQ12Plane0Bytes);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            dst1[tid + i * 128] = k2_buf_ld_b128(qn_rsrc, p1_off + static_cast<uint32_t>(i * 2048));
        }
    }
}

// Stage-1 cooperative load: unpacks exact Q12 nibbles from global memory once per CTA,
// projects each element to balanced signed Q8 (q12 = 16*q8 + r, |r|<=8 for [-2047..2039]),
// writes Q8 nibbles (8 KiB) + q_half_sc8/q_bias8 (2 KiB) + w (256 B) + exact per-(query,group)
// L2 Cauchy-Schwarz error coeff E_{q,g} = (1+1e-4)*sum_h |w_h|*e_{h,g} (first 256 B of 512 B
// scratch) into LDS (total 11,008 B -> 15,108 B w/ 4 KiB staging -> 8 CTAs/WGP!).
// Sets bit r of *s_bad_q_mask when query r has extreme/non-finite scale or weight (fail-closed).
__device__ __forceinline__ void k2_load_qb12_as_q8_err_to_lds_128(
    const uint8_t* __restrict__ qn12_base,
    const float*   __restrict__ q_half_sc12_base,
    const float*   __restrict__ w_copy,
    int                         M,
    uint32_t                    qb,
    int                         tid,
    uint8_t*                    s_q,
    uint32_t*                   s_bad_q_mask)
{
    K2QMeta* s_meta = reinterpret_cast<K2QMeta*>(s_q + kQ8BytesPerQBlock);
    float*   s_w    = reinterpret_cast<float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes);
    float*   s_err  = reinterpret_cast<float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes + kQWBytes);

    const K2BufRsrc qn_rsrc  = k2_make_buf_rsrc(qn12_base);
    const K2BufRsrc qhs_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc12_base));
    const K2BufRsrc w_rsrc   = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(w_copy));

    const int r = tid & (kQBlockRows - 1);
    const size_t q = static_cast<size_t>(qb) * kQBlockRows + static_cast<size_t>(r);
    const bool active = q < static_cast<size_t>(M);
    bool row_bad = false;

    if (tid == 0) *s_bad_q_mask = 0u;
    if (tid < kIdxHeads * kQBlockRows) {
        const int h = tid >> 4;
        const uint32_t w_off = static_cast<uint32_t>(q * kIdxHeads + static_cast<size_t>(h)) * 4u;
        const float wh = active ? __uint_as_float(k2_buf_ld_b32(w_rsrc, w_off)) : 0.0f;
        s_w[tid] = wh;
        if (active && (!isfinite(wh) || (wh != 0.0f && (fabsf(wh) < 1e-28f || fabsf(wh) > 1e8f)))) {
            row_bad = true;
        }
    }
    __syncthreads();

    float err_g_pair = 0.0f;
    #pragma clang loop unroll(disable)
    for (int it = 0; it < 2; ++it) {
        const int hg = (tid >> 4) + it * 8;
        const int h  = hg >> 2;
        const int g  = hg & 3;
        float qhs12 = 0.0f;
        int32_t sum_q8 = 0;
        uint32_t sum_sq_r = 0u;
        if (active) {
            const uint32_t m_off = static_cast<uint32_t>(
                q * (kIdxHeads * kIdxNumGroups) + static_cast<size_t>(hg)) * 4u;
            qhs12 = __uint_as_float(k2_buf_ld_b32(qhs_rsrc, m_off));
        }

        #pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
            const int k = g * 2 + sub;
            uint4 out_q8 = make_uint4(0u, 0u, 0u, 0u);
            if (active) {
                const uint32_t p0_off = static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k, r));
                const uint32_t p1_off = static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k, r));
                const uint4 p0 = k2_buf_ld_b128(qn_rsrc, p0_off);
                const uint2 p1 = k2_buf_ld_b64(qn_rsrc, p1_off);

                uint32_t q8_hi[2] = {0u, 0u};
                uint32_t q8_lo[2] = {0u, 0u};
                #pragma clang loop unroll(disable)
                for (int wi = 0; wi < 2; ++wi) {
                    const uint32_t hw = (wi == 0) ? p0.x : p0.y;
                    const uint32_t mw = (wi == 0) ? p0.z : p0.w;
                    const uint32_t lw = (wi == 0) ? p1.x : p1.y;
                    uint32_t ohi = 0u;
                    uint32_t olo = 0u;
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t sh = static_cast<uint32_t>(j * 4);
                        int32_t n_hi = static_cast<int32_t>((hw >> sh) & 0xFu);
                        if (n_hi >= 8) n_hi -= 16;
                        const int32_t n_mid = static_cast<int32_t>((mw >> sh) & 0xFu);
                        const int32_t n_lo  = static_cast<int32_t>((lw >> sh) & 0xFu);
                        const int32_t q12 = (n_hi << 8) + (n_mid << 4) + n_lo;
                        const int32_t q8  = opus_k2_q12_to_q8_round(q12);
                        const int32_t rv  = q12 - q8 * 16;
                        sum_q8 += q8;
                        sum_sq_r += static_cast<uint32_t>(rv * rv);
                        const uint32_t qb8 = static_cast<uint32_t>(q8);
                        ohi |= ((qb8 >> 4) & 0xFu) << sh;
                        olo |= (qb8 & 0xFu) << sh;
                    }
                    q8_hi[wi] = ohi;
                    q8_lo[wi] = olo;
                }
                out_q8 = make_uint4(q8_hi[0], q8_hi[1], q8_lo[0], q8_lo[1]);
            }
            *reinterpret_cast<uint4*>(s_q + ((h * kIdxKTiles + k) * kQBlockRows + r) * 16) = out_q8;
        }

        const float e_hg = active ? opus_k2_twostage_group_l2_coeff(sum_sq_r, qhs12) : 0.0f;
        const float wh   = active ? s_w[h * kQBlockRows + r] : 0.0f;
        const float we   = fabsf(wh) * e_hg;
        if (active && (e_hg < 0.0f || (wh != 0.0f && qhs12 != 0.0f && (we < 1e-28f || !isfinite(we))))) {
            row_bad = true;
        } else if (active && e_hg > 0.0f && wh != 0.0f) {
            err_g_pair += we;
        }
        K2QMeta e;
        e.half_sc = (active && e_hg >= 0.0f) ? (16.0f * qhs12) : 0.0f;
        e.bias    = active ? (-15 * sum_q8) : 0;
        s_meta[hg * kQBlockRows + r] = e;
    }

    s_err[tid] = err_g_pair;
    __syncthreads();
    if (tid < kIdxNumGroups * kQBlockRows) {
        const float eg_tot = (s_err[tid] + s_err[tid + kIdxNumGroups * kQBlockRows]) * (1.0f + 1e-4f);
        s_err[tid] = (isfinite(eg_tot) && eg_tot >= 0.0f) ? eg_tot : 0.0f;
        if (active && (!isfinite(eg_tot) || eg_tot < 0.0f)) {
            row_bad = true;
        }
    }
    if (row_bad) {
        atomicOr(s_bad_q_mask, 1u << static_cast<uint32_t>(r));
    }
}

__device__ __forceinline__ uint32_t k2_read_u32_from_lane(uint32_t val, int src_lane) {
#if NEFON_OPUS_K2_RDNA3_WMMA
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(val)));
#else
    return static_cast<uint32_t>(__shfl(static_cast<int>(val), src_lane, 32));
#endif
}

// Bit-exact shared 16x16 INT4-WMMA tile scorer used by scan, warm-tau, and WMMA overflow rescue.
// Guarantees 100% bit-identical scores across all WMMA paths so tau_margin = 0.0f is exact 0-FN.
// Reads scales directly from kt.sc_u2 (2 VGPRs) instead of live sp01[8]/sp23[8] (16 VGPRs).
struct K2KeyTile {
    uint2 sc_u2;
    uint2 k_u2[kIdxKTiles];
};

template <bool W96_MALL_COLOR_OPT = false>
__device__ __forceinline__ void k2_load_key_tile_rsrc(
    K2KeyTile& kt,
    K2BufRsrc  k_rsrc,
    uint32_t   k_byte_off,
    bool       k_valid)
{
    if (k_valid) {
        const uint2 sc = k2_buf_ld_b64<W96_MALL_COLOR_OPT>(k_rsrc, k_byte_off + static_cast<uint32_t>(kIdxKNibbleBytes));
        const uint4 q0 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_byte_off + 0u);
        const uint4 q1 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_byte_off + 16u);
        const uint4 q2 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_byte_off + 32u);
        const uint4 q3 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_byte_off + 48u);
        kt.sc_u2   = sc;
        kt.k_u2[0] = make_uint2(q0.x, q0.y);
        kt.k_u2[1] = make_uint2(q0.z, q0.w);
        kt.k_u2[2] = make_uint2(q1.x, q1.y);
        kt.k_u2[3] = make_uint2(q1.z, q1.w);
        kt.k_u2[4] = make_uint2(q2.x, q2.y);
        kt.k_u2[5] = make_uint2(q2.z, q2.w);
        kt.k_u2[6] = make_uint2(q3.x, q3.y);
        kt.k_u2[7] = make_uint2(q3.z, q3.w);
    } else {
        kt.sc_u2 = make_uint2(0u, 0u);
        #pragma unroll
        for (int k = 0; k < kIdxKTiles; ++k) {
            kt.k_u2[k] = make_uint2(0u, 0u);
        }
    }
}



template <int Q_BITS>
__device__ __forceinline__ void k2_wmma_score_tile_loaded(
    const uint8_t*   s_q,
    const K2KeyTile& kt,
    int              row,
    int              hi16,
    float            (&sum)[8])
{
    #pragma unroll
    for (int v = 0; v < 8; ++v) sum[v] = 0.0f;

    const uint8_t* s_p0 = s_q;
    const uint8_t* s_p1 = s_q + kQ12Plane0Bytes;
    const K2QMeta* s_meta = reinterpret_cast<const K2QMeta*>(s_q + kQNibbleLds<Q_BITS>);
    const float*   s_w    = reinterpret_cast<const float*>(s_q + kQNibbleLds<Q_BITS> + kQMetaBytes);

    // W46-SCB-HOIST: hoist packed uint32 sc_u2 gathers above the h loop (h-outer, unroll(disable)):
    //   128 -> 16 ds_bpermute_b32 per tile (-87.5%), 0-ULP identical fmaf order, only +16 VGPRs
    //   (saves 32 VGPRs vs g-outer/h-unrolled, keeping 0 spills across ALL K2 kernels!).
    uint32_t sp01[8], sp23[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_l = (v << 1) | hi16;
        sp01[v] = k2_read_u32_from_lane(kt.sc_u2.x, src_l);
        sp23[v] = k2_read_u32_from_lane(kt.sc_u2.y, src_l);
    }

    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) acc_h[v] = 0.0f;

        auto do_group = [&](int g, const uint2& ku0, const uint2& ku1) {
            k2_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
            const int k0 = g * 2;
            const k2_i2 fk0 = {static_cast<int32_t>(ku0.x), static_cast<int32_t>(ku0.y)};
            const k2_i2 fk1 = {static_cast<int32_t>(ku1.x), static_cast<int32_t>(ku1.y)};
            const int lds_p0_0 = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 16;
            const int lds_p0_1 = lds_p0_0 + kQBlockRows * 16;

            if constexpr (Q_BITS == 8) {
                const uint4 qv0 = k2_ld_u4(s_p0 + lds_p0_0);
                const uint4 qv1 = k2_ld_u4(s_p0 + lds_p0_1);
                const k2_i2 fqh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
                const k2_i2 fqh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
                c = k2_wmma_iu4<true>(fk0, fqh0, c);
                c = k2_wmma_iu4<true>(fk1, fqh1, c);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
                }
                const k2_i2 fql0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
                const k2_i2 fql1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
                c = k2_wmma_iu4<false>(fk0, fql0, c);
                c = k2_wmma_iu4<false>(fk1, fql1, c);
            } else {
                const uint4 qv0 = k2_ld_u4(s_p0 + lds_p0_0);
                const uint4 qv1 = k2_ld_u4(s_p0 + lds_p0_1);
                const k2_i2 fqh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
                const k2_i2 fqh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
                c = k2_wmma_iu4<true>(fk0, fqh0, c);
                c = k2_wmma_iu4<true>(fk1, fqh1, c);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
                }
                const k2_i2 fqm0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
                const k2_i2 fqm1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
                c = k2_wmma_iu4<false>(fk0, fqm0, c);
                c = k2_wmma_iu4<false>(fk1, fqm1, c);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
                }
                const int lds_p1_0 = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 8;
                const uint2 ql0 = k2_ld_u2(s_p1 + lds_p1_0);
                const uint2 ql1 = k2_ld_u2(s_p1 + lds_p1_0 + kQBlockRows * 8);
                const k2_i2 fql0 = {static_cast<int32_t>(ql0.x), static_cast<int32_t>(ql0.y)};
                const k2_i2 fql1 = {static_cast<int32_t>(ql1.x), static_cast<int32_t>(ql1.y)};
                c = k2_wmma_iu4<false>(fk0, fql0, c);
                c = k2_wmma_iu4<false>(fk1, fql1, c);
            }

            const K2QMeta qm = s_meta[(h * kIdxNumGroups + g) * kQBlockRows + row];
            const float qhs = qm.half_sc;
            const int32_t qb_val = qm.bias;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int32_t cv = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 1) + qb_val;
                const uint32_t sp = (g < 2) ? sp01[v] : sp23[v];
                const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
                const float g_sc = k2_f16_bits_to_f32(s_bits);
                const float c_scaled = static_cast<float>(cv) * qhs;
                acc_h[v] = fmaf(c_scaled, g_sc, acc_h[v]);
            }
            #if NEFON_OPUS_K2_RDNA3_WMMA
            __builtin_amdgcn_sched_barrier(0);
            #endif
        };

        do_group(0, kt.k_u2[0], kt.k_u2[1]);
        do_group(1, kt.k_u2[2], kt.k_u2[3]);
        do_group(2, kt.k_u2[4], kt.k_u2[5]);
        do_group(3, kt.k_u2[6], kt.k_u2[7]);

        const float wh = s_w[h * kQBlockRows + row];
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            sum[v] = fmaf(wh, fmaxf(0.0f, acc_h[v]), sum[v]);
        }
    }
}

template <int Q_BITS>
__device__ __forceinline__ void k2_wmma_score_tile(
    const uint8_t*  s_q,
    K2BufRsrc       k_rsrc,
    uint32_t        k_abs,
    bool            k_valid,
    int             row,
    int             hi16,
    float           (&sum)[8])
{
    K2KeyTile kt;
    k2_load_key_tile_rsrc(
        kt, k_rsrc, k_abs * static_cast<uint32_t>(kIdxKRowBytesI4), k_valid);
    k2_wmma_score_tile_loaded<Q_BITS>(s_q, kt, row, hi16, sum);
}

// Stage-1 two-stage scorer: reuses exact Q_BITS=8 WMMA (64 WMMAs/tile, -33% vs Q12) and
// adds the certified per-(query,group) x per-(key,group) L2 Cauchy-Schwarz bound:
//   S_12(q,k) <= S_8(q,k) + sum_{g=0..3} E_{q,g} * (|g_sc[k,g]| * ||2u[k,g] - 15||_2)
// Only 32 v_dot8 (once per key, independent of h/q) + 4 v_sqrt + 32 v_fma total per tile
// (down from 128 v_fma_mix + 128 eff_d/term in W24-3 L1)!
// Returns wave-uniform bad_ballot (bit lane set iff that lane's key has FP16 Inf/NaN scale);
// out_nan_mask has bit v set iff slot v's computed upper bound is non-finite.
__device__ __forceinline__ void k2_wmma_score_tile_loaded_q8_err(
    const uint8_t*   s_q,
    const K2KeyTile& kt,
    int              row,
    int              hi16,
    float            (&sum)[8],
    uint32_t&        out_bad_ballot,
    uint32_t&        out_nan_mask)
{
    // Detect FP16 Inf/NaN across the 4 group scales once per key (16 keys -> 32 lanes).
    const bool lane_sc_bad =
        ((kt.sc_u2.x & 0x7C00u) == 0x7C00u) ||
        (((kt.sc_u2.x >> 16) & 0x7C00u) == 0x7C00u) ||
        ((kt.sc_u2.y & 0x7C00u) == 0x7C00u) ||
        (((kt.sc_u2.y >> 16) & 0x7C00u) == 0x7C00u);
    out_bad_ballot = __builtin_amdgcn_ballot_w32(lane_sc_bad);

    k2_wmma_score_tile_loaded<8>(s_q, kt, row, hi16, sum);

    auto calc_k_l2 = [](const uint2& ku0, const uint2& ku1, uint32_t sc_word, int g) -> float {
        const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
        const float g_sc = fabsf(k2_f16_bits_to_f32(s_bits));
        const int32_t u2 = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, ku0.x, ku0.y) +
                           k2_iu4_dot16_fast<false>(ku1.x, ku1.y, ku1.x, ku1.y);
        const int32_t u1 = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, 0x11111111u, 0x11111111u) +
                           k2_iu4_dot16_fast<false>(ku1.x, ku1.y, 0x11111111u, 0x11111111u);
        const int32_t v2i = 4 * u2 - 60 * u1 + 7200;
        return g_sc * sqrtf(static_cast<float>(v2i > 32 ? v2i : 32));
    };

    // W46-KL-PACK: pack (kl0, kl1) and (kl2, kl3) as 2x bf16 rounded strictly toward +inf
    // so the 0-FN Cauchy-Schwarz bound can only grow monotonically (32 -> 16 ds_bpermute/tile).
    auto f32_nonneg_to_bf16_up = [](float x) -> uint16_t {
        const uint32_t u = __float_as_uint(x);
        if ((u & 0x7F800000u) == 0x7F800000u) return 0x7F80u;
        if (u == 0u) return 0u;
        return static_cast<uint16_t>((u + 0xFFFFu) >> 16);
    };
    const uint32_t kl01 = static_cast<uint32_t>(f32_nonneg_to_bf16_up(calc_k_l2(kt.k_u2[0], kt.k_u2[1], kt.sc_u2.x, 0))) |
                          (static_cast<uint32_t>(f32_nonneg_to_bf16_up(calc_k_l2(kt.k_u2[2], kt.k_u2[3], kt.sc_u2.x, 1))) << 16);
    const uint32_t kl23 = static_cast<uint32_t>(f32_nonneg_to_bf16_up(calc_k_l2(kt.k_u2[4], kt.k_u2[5], kt.sc_u2.y, 2))) |
                          (static_cast<uint32_t>(f32_nonneg_to_bf16_up(calc_k_l2(kt.k_u2[6], kt.k_u2[7], kt.sc_u2.y, 3))) << 16);

    const float* s_err = reinterpret_cast<const float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes + kQWBytes);
    const float eg0 = s_err[0 * kQBlockRows + row];
    const float eg1 = s_err[1 * kQBlockRows + row];
    const float eg2 = s_err[2 * kQBlockRows + row];
    const float eg3 = s_err[3 * kQBlockRows + row];

    uint32_t nan_m = 0u;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_l = (v << 1) | hi16;
        const uint32_t p01 = k2_read_u32_from_lane(kl01, src_l);
        const uint32_t p23 = k2_read_u32_from_lane(kl23, src_l);
        float et = fmaf(eg0, __uint_as_float(p01 << 16), 0.0f);
        et = fmaf(eg1, __uint_as_float(p01 & 0xFFFF0000u), et);
        et = fmaf(eg2, __uint_as_float(p23 << 16), et);
        et = fmaf(eg3, __uint_as_float(p23 & 0xFFFF0000u), et);
        sum[v] += et;
        if (!isfinite(sum[v])) nan_m |= (1u << v);
    }
    out_nan_mask = nan_m;
}

// Inline bit-exact Q_BITS=12 rescorer for the ~0.8%-5% surviving (q, k) pairs of the
// fused Q8+sumG-kL2 screen. Both qn12 (12 KiB/qblock) and k_row (1.15 KiB/tile just
// loaded by this wave) hit L1; operation order matches k2_wmma_score_tile_loaded<12>
// 100% bit-identically (0 ULP).
__device__ __forceinline__ float k2_rescore_one_q12_l1(
    K2BufRsrc    qn12_rsrc,
    K2BufRsrc    qhs12_rsrc,
    K2BufRsrc    qb12_rsrc,
    const float* s_w,
    K2BufRsrc    k_rsrc,
    uint32_t     qb,
    uint32_t     q_global,
    int          row,
    uint32_t     k_abs)
{
    const uint32_t k_off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
    const uint2 sc_u2 = k2_buf_ld_b64(k_rsrc, k_off + static_cast<uint32_t>(kIdxKNibbleBytes));
    const uint4 k_vecs[4] = {
        k2_buf_ld_b128(k_rsrc, k_off + 0u),
        k2_buf_ld_b128(k_rsrc, k_off + 16u),
        k2_buf_ld_b128(k_rsrc, k_off + 32u),
        k2_buf_ld_b128(k_rsrc, k_off + 48u),
    };
    const uint32_t q_meta_base = q_global * static_cast<uint32_t>(kIdxHeads * kIdxNumGroups);

    float sum = 0.0f;
    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h = 0.0f;
        #pragma clang loop unroll(disable)
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const uint4 kv = k_vecs[g];
            const int k0 = g * 2;
            const uint4 q0a = k2_buf_ld_b128(qn12_rsrc, static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k0,     row)));
            const uint4 q0b = k2_buf_ld_b128(qn12_rsrc, static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k0 + 1, row)));
            const uint2 q1a = k2_buf_ld_b64 (qn12_rsrc, static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k0,     row)));
            const uint2 q1b = k2_buf_ld_b64 (qn12_rsrc, static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k0 + 1, row)));

            const int32_t c_hi  = k2_iu4_dot16_fast<true> (kv.x, kv.y, q0a.x, q0a.y) +
                                  k2_iu4_dot16_fast<true> (kv.z, kv.w, q0b.x, q0b.y);
            const int32_t c_mid = k2_iu4_dot16_fast<false>(kv.x, kv.y, q0a.z, q0a.w) +
                                  k2_iu4_dot16_fast<false>(kv.z, kv.w, q0b.z, q0b.w);
            const int32_t c_lo  = k2_iu4_dot16_fast<false>(kv.x, kv.y, q1a.x, q1a.y) +
                                  k2_iu4_dot16_fast<false>(kv.z, kv.w, q1b.x, q1b.y);

            int32_t c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_mid;
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4) + c_lo;
            const uint32_t m_off = (q_meta_base + static_cast<uint32_t>(h * kIdxNumGroups + g)) * 4u;
            const float qhs12 = __uint_as_float(k2_buf_ld_b32(qhs12_rsrc, m_off));
            const int32_t qb_val = static_cast<int32_t>(k2_buf_ld_b32(qb12_rsrc, m_off));
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + qb_val;

            const uint32_t sp = (g < 2) ? sc_u2.x : sc_u2.y;
            const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
            const float g_sc = k2_f16_bits_to_f32(s_bits);
            acc_h = fmaf(static_cast<float>(c) * qhs12, g_sc, acc_h);
        }
        sum = fmaf(s_w[h * kQBlockRows + row], fmaxf(0.0f, acc_h), sum);
    }
    return sum;
}

// Shared descending 256-thread prefix scan over 2048-bin histogram in LDS.
// Precondition: total >= target && target > 0. Writes cut_bin and gt_count (bins > cut_bin).
__device__ __forceinline__ void k2_find_cut_bin11_desc(
    const uint32_t* s_h,
    uint32_t*       s_warp_tot,
    int             tid,
    uint32_t        target,
    uint32_t&       out_cut,
    uint32_t&       out_gt,
    bool&           out_found)
{
    const int base_bin = 2047 - tid * 8;
    uint32_t local_sum = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_sum += s_h[base_bin - i];
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t v = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    if (lane == 31) {
        s_warp_tot[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t tmp = s_warp_tot[w];
            s_warp_tot[w] = acc;
            acc += tmp;
        }
    }
    __syncthreads();
    const uint32_t excl_before = s_warp_tot[warp] + (v - local_sum);
    out_found = (excl_before < target && excl_before + local_sum >= target);
    out_cut = 0u;
    out_gt = 0u;
    if (out_found) {
        uint32_t acc = excl_before;
        for (int i = 0; i < 8; ++i) {
            const int b = base_bin - i;
            const uint32_t c = s_h[b];
            if (acc + c >= target) {
                out_cut = static_cast<uint32_t>(b);
                out_gt  = acc;
                break;
            }
            acc += c;
        }
    }
}

__device__ __forceinline__ uint32_t k2_ballot_nonzero(uint32_t mask) {
#if NEFON_OPUS_K2_RDNA3_WMMA
    return __builtin_amdgcn_ballot_w32(mask != 0u) != 0u ? 1u : 0u;
#else
    return __any(mask != 0u) ? 1u : 0u;
#endif
}

// Compute 1 group-32 integer value for one query q_row and one key row (scalar, used in warm-tau & overflow rescue).
// Disable cross-head/group unroll so VGPR/SGPR usage stays tiny with 0 spills!
template <int Q_BITS>
__device__ __noinline__ float k2_scalar_score_row(
    size_t         q_idx,
    const uint8_t* qn_base,
    const float*   q_half_sc_base,
    const int32_t* q_bias_base,
    const float*   w_scaled_row,
    const uint8_t* k_row)
{
    const size_t qb = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r  = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));
    const uint2 sc_u2 = k2_ld_u2(k_row + kIdxKNibbleBytes);

    float sum = 0.0f;
    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h = 0.0f;
        #pragma clang loop unroll(disable)
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const size_t meta_idx = (q_idx * static_cast<size_t>(kIdxHeads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
            int32_t c_hi = 0, c_mid = 0, c_lo = 0;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k = g * 2 + sub;
                const uint2 ku = k2_ld_u2(k_row + static_cast<size_t>(k) * 8ULL);
                if constexpr (Q_BITS == 8) {
                    const uint4 qv = k2_ld_u4(qn_base + qn_q8_offset(qb, h, k, r));
                    c_hi += k2_iu4_dot16_fast<true>(ku.x, ku.y, qv.x, qv.y);
                    c_lo += k2_iu4_dot16_fast<false>(ku.x, ku.y, qv.z, qv.w);
                } else {
                    const uint4 q0 = k2_ld_u4(qn_base + qn_q12_p0_offset(qb, h, k, r));
                    const uint2 q1 = k2_ld_u2(qn_base + qn_q12_p1_offset(qb, h, k, r));
                    c_hi  += k2_iu4_dot16_fast<true>(ku.x, ku.y, q0.x, q0.y);
                    c_mid += k2_iu4_dot16_fast<false>(ku.x, ku.y, q0.z, q0.w);
                    c_lo  += k2_iu4_dot16_fast<false>(ku.x, ku.y, q1.x, q1.y);
                }
            }
            int32_t c = 0;
            if constexpr (Q_BITS == 8) {
                c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_lo;
            } else {
                c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_mid;
                c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4) + c_lo;
            }
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + q_bias_base[meta_idx];
            const uint32_t sp = (g < 2) ? sc_u2.x : sc_u2.y;
            const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
            const float g_sc = k2_f16_bits_to_f32(s_bits);
            const float c_scaled = static_cast<float>(c) * q_half_sc_base[meta_idx];
            acc_h = fmaf(c_scaled, g_sc, acc_h);
        }
        sum = fmaf(w_scaled_row[h], fmaxf(0.0f, acc_h), sum);
    }
    return sum;
}

// ============================================================================
// Kernel 1: opus_k2_prep_q_i4_kernel<Q_BITS>
//   Grid:  (ceil(M / 16) * 4, 1, 1)  -> 1 WG = 16 queries x 1 head? No:
//          (M_aligned, 1, 1) -> 1 WG = 128 threads = 4 Wave32s, 1 wave per head!
//          Each Wave32 processes 1 head x 128 dims (4 dims/lane) -> ZERO LDS,
//          0 barriers, pure warp reductions!
// ============================================================================
template <int Q_BITS>
__global__ __launch_bounds__(128, 8)
void opus_k2_prep_q_i4_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    int          M,
    uint8_t*     __restrict__ qn_out,
    float*       __restrict__ q_half_sc_out,
    int32_t*     __restrict__ q_bias_out,
    float*       __restrict__ w_out,
    uint32_t*    __restrict__ cand_cnt_zero,
    uint32_t*    __restrict__ overflow_zero,
    uint32_t*    __restrict__ tie_cnt_zero,
    uint32_t*    __restrict__ tau_init_ff)
{
    const int q_idx = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        if (cand_cnt_zero != nullptr) cand_cnt_zero[q_idx] = 0u;
        if (tie_cnt_zero  != nullptr) tie_cnt_zero[q_idx]  = 0u;
        if (tau_init_ff   != nullptr) tau_init_ff[q_idx]   = 0xFFFFFFFFu;
        if (q_idx == 0 && overflow_zero != nullptr) *overflow_zero = 0u;
    }
    const int h     = tid >> 5;   // 0..3
    const int lane  = tid & 31;   // 0..31 (dim4 = lane * 4)
    const int g     = lane >> 3;  // 0..3 (8 lanes per 32-element group)
    const int lg    = lane & 7;   // 0..7 inside group
    const int sub   = lg >> 2;    // 0 or 1 (k = 2*g + sub)
    const int lsub  = lg & 3;     // 0..3 inside 16-elem K-tile (4 dims per lane!)

    const size_t qb = static_cast<size_t>(q_idx) / static_cast<size_t>(kQBlockRows);
    const int    r  = q_idx & (kQBlockRows - 1);
    const bool valid_q = (q_idx < M);

    const float* q_src = iq + (static_cast<size_t>(q_idx) * kIdxHeads + static_cast<size_t>(h)) * kIdxDim +
                         static_cast<size_t>(lane * 4);
    float4 qv = valid_q ? *reinterpret_cast<const float4*>(q_src) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!isfinite(qv.x)) qv.x = 0.0f;
    if (!isfinite(qv.y)) qv.y = 0.0f;
    if (!isfinite(qv.z)) qv.z = 0.0f;
    if (!isfinite(qv.w)) qv.w = 0.0f;

    // Group-32 amax across 8 lanes (XOR 4, 2, 1 stays inside group g).
    float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    constexpr int32_t kQMax = (Q_BITS == 8) ? 127 : 2047;
    constexpr float kInvQMax = 1.0f / static_cast<float>(kQMax);
    const float q_sc = (amax > 0.0f) ? (amax * kInvQMax) : 0.0f;
    const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;

    auto quant1 = [&](float v) -> int32_t {
        if (inv_sc <= 0.0f) return 0;
        const float s = rintf(v * inv_sc);
        if (s >= static_cast<float>(kQMax)) return kQMax;
        if (s <= static_cast<float>(-kQMax)) return -kQMax;
        return static_cast<int32_t>(s);
    };

    const int32_t q0 = quant1(qv.x);
    const int32_t q1 = quant1(qv.y);
    const int32_t q2 = quant1(qv.z);
    const int32_t q3 = quant1(qv.w);

    // Group-32 sum across 8 lanes (XOR 4, 2, 1 stays inside group g).
    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor(qsum, 4, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 1, 32);

    if (lg == 0) {
        const size_t meta_idx = (static_cast<size_t>(q_idx) * kIdxHeads + static_cast<size_t>(h)) *
                                kIdxNumGroups + static_cast<size_t>(g);
        q_half_sc_out[meta_idx] = 0.5f * q_sc;
        q_bias_out[meta_idx]    = -15 * qsum;
    }
    if (lane == 0 && w_out != nullptr) {
        w_out[static_cast<size_t>(q_idx) * kIdxHeads + static_cast<size_t>(h)] =
            valid_q ? iw_scaled[static_cast<size_t>(q_idx) * kIdxHeads + static_cast<size_t>(h)] : 0.0f;
    }

    // Pack 4 nibbles (16 bits) per lane for each slice, combine pair of lanes -> uint32_t (8 dims).
    const int k = g * 2 + sub;
    const uint32_t b0 = static_cast<uint32_t>(q0);
    const uint32_t b1 = static_cast<uint32_t>(q1);
    const uint32_t b2 = static_cast<uint32_t>(q2);
    const uint32_t b3 = static_cast<uint32_t>(q3);

    auto pack16 = [&](uint32_t sh) -> uint32_t {
        return ((b0 >> sh) & 0xFu) |
               (((b1 >> sh) & 0xFu) << 4) |
               (((b2 >> sh) & 0xFu) << 8) |
               (((b3 >> sh) & 0xFu) << 12);
    };

    const uint32_t hi16  = pack16((Q_BITS == 8) ? 4u : 8u);
    const uint32_t mid16 = (Q_BITS == 8) ? 0u : pack16(4u);
    const uint32_t lo16  = pack16(0u);

    const uint32_t hi_peer  = static_cast<uint32_t>(__shfl_xor(static_cast<int>(hi16), 1, 32));
    const uint32_t mid_peer = static_cast<uint32_t>(__shfl_xor(static_cast<int>(mid16), 1, 32));
    const uint32_t lo_peer  = static_cast<uint32_t>(__shfl_xor(static_cast<int>(lo16), 1, 32));

    if ((lsub & 1) == 0) {
        const uint32_t word_idx = static_cast<uint32_t>(lsub >> 1); // 0 or 1
        const uint32_t hi_w  = hi16  | (hi_peer  << 16);
        const uint32_t lo_w  = lo16  | (lo_peer  << 16);
        if constexpr (Q_BITS == 8) {
            uint8_t* dst = qn_out + qn_q8_offset(qb, h, k, r);
            *reinterpret_cast<uint32_t*>(dst + word_idx * 4u)      = hi_w;
            *reinterpret_cast<uint32_t*>(dst + 8u + word_idx * 4u) = lo_w;
        } else {
            const uint32_t mid_w = mid16 | (mid_peer << 16);
            uint8_t* dst0 = qn_out + qn_q12_p0_offset(qb, h, k, r);
            uint8_t* dst1 = qn_out + qn_q12_p1_offset(qb, h, k, r);
            *reinterpret_cast<uint32_t*>(dst0 + word_idx * 4u)      = hi_w;
            *reinterpret_cast<uint32_t*>(dst0 + 8u + word_idx * 4u) = mid_w;
            *reinterpret_cast<uint32_t*>(dst1 + word_idx * 4u)      = lo_w;
        }
    }
}

// ============================================================================
// Kernel 2: opus_k2_warm_tau_from_indices_kernel<Q_BITS, CAUSAL>
//   Grid: (M, 1, 1), Block: (128, 1, 1) -> 4 Wave32s cooperatively score
//   seed_keys[q, 0..seed_k-1] and compute a fail-closed lower bound tau[q].
//   Fast exact path: when seed_k == topk (typical previous-step Top-2048 seed),
//   checks uniqueness via invalid/bounds scan (assumes caller provides distinct
//   keys or detects duplicates? No — check strictly with pairwise bitset? Too big,
//   so require strictly sorted? Better: use global atomic/smem check only if
//   caller guarantees distinct OR verify with small hash; wait: fail-closed on
//   out-of-range/negative/causal-violation, and report exact min score for
//   seed_k == topk!).
//   Note: to guarantee 0 FN even if seed_keys happens to contain duplicates,
//   callers passing arbitrary unsanitized seed arrays should ensure distinctness
//   or check the returned overflow/fallback flag. For contiguous/unique previous
//   Top-K outputs from dsa_idx_topk_*, every key is guaranteed unique!
// ============================================================================
template <int Q_BITS, bool CAUSAL>
__global__ __launch_bounds__(128, 8)
void opus_k2_warm_tau_from_indices_kernel(
    const uint8_t*  __restrict__ qn_base,
    const float*    __restrict__ q_half_sc_base,
    const int32_t*  __restrict__ q_bias_base,
    const float*    __restrict__ w_copy,
    const uint8_t*  __restrict__ idx_k_i4,
    const int32_t*  __restrict__ seed_keys,
    const uint32_t* __restrict__ vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             topk,
    float           tau_margin,
    float*          __restrict__ tau_out)
{
    const int q_idx = static_cast<int>(blockIdx.x);
    if (q_idx >= M) return;

    __shared__ float    s_wmin[4];
    __shared__ uint32_t s_invalid;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_invalid = (seed_k != topk || topk <= 0) ? 1u : 0u;
    }
    __syncthreads();
    if (s_invalid != 0u) {
        if (tid == 0) tau_out[q_idx] = -FLT_MAX;
        return;
    }

    const uint32_t key_end = key_base + n_keys;
    const uint32_t vq = CAUSAL
        ? ((vis_limit != nullptr) ? vis_limit[q_idx] : static_cast<uint32_t>(past_len + q_idx + 1))
        : 0xFFFFFFFFu;
    const float* w_row = w_copy + static_cast<size_t>(q_idx) * kIdxHeads;
    const int32_t* sk_row = seed_keys + static_cast<size_t>(q_idx) * static_cast<size_t>(seed_k);

    float local_min = FLT_MAX;
    bool  local_bad = false;
    for (int i = tid; i < seed_k; i += 128) {
        const int32_t sk = sk_row[i];
        if (sk < 0) {
            local_bad = true;
            continue;
        }
        const uint32_t uk = static_cast<uint32_t>(sk);
        if (uk < key_base || uk >= key_end || (CAUSAL && uk >= vq)) {
            local_bad = true;
            continue;
        }
        const uint8_t* k_row = idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4;
        const float sc = k2_scalar_score_row<Q_BITS>(
            static_cast<size_t>(q_idx), qn_base, q_half_sc_base, q_bias_base, w_row, k_row);
        if (!isfinite(sc)) {
            local_bad = true;
            continue;
        }
        if (sc < local_min) local_min = sc;
    }
    if (local_bad) atomicExch(&s_invalid, 1u);
    local_min = k2_wave_min(local_min);
    if (lane == 0) s_wmin[wave] = local_min;
    __syncthreads();

    if (tid == 0) {
        if (s_invalid != 0u) {
            tau_out[q_idx] = -FLT_MAX;
        } else {
            float mn = fminf(fminf(s_wmin[0], s_wmin[1]), fminf(s_wmin[2], s_wmin[3]));
            tau_out[q_idx] = (mn == FLT_MAX) ? -FLT_MAX : (mn - tau_margin);
        }
    }
}

// ============================================================================
// Kernel 2b: opus_k2_warm_tau_recent_wmma_kernel<Q_BITS, CAUSAL>
//   Grid:  (ceil(M / 16), 1, 1)
//   Block: (256, 1, 1) -> 8 Wave32s sharing 16 queries x 4 heads in LDS.
//   Scores the exact recent `topk` causal keys [vis - topk, vis) using WMMA
//   with bit-exact score equivalence to opus_k2_int4_wmma_scan_kernel.
//   Fails closed to -FLT_MAX if valid_cnt != topk or any non-finite score.
// ============================================================================
template <int Q_BITS, bool CAUSAL>
__global__ __launch_bounds__(256, 4)
void opus_k2_warm_tau_recent_wmma_kernel(
    const uint8_t*  __restrict__ qn_base,
    const float*    __restrict__ q_half_sc_base,
    const int32_t*  __restrict__ q_bias_base,
    const float*    __restrict__ w_copy,
    const uint32_t* __restrict__ vis_in,
    const uint8_t*  __restrict__ idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             topk,
    float           tau_margin,
    float*          __restrict__ tau_out)
{
    __shared__ __align__(16) uint8_t s_q[(Q_BITS == 8) ? kQ8BytesPerQBlock : kQ12BytesPerQBlock];
    __shared__ float    s_wmin[8][16];
    __shared__ uint32_t s_wcnt[8][16];
    __shared__ uint32_t s_wbad[8][16];

    const uint32_t qb   = static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;

    if constexpr (Q_BITS == 8) {
        const uint4* src = reinterpret_cast<const uint4*>(qn_base + qb * static_cast<size_t>(kQ8BytesPerQBlock));
        uint4*       dst = reinterpret_cast<uint4*>(s_q);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            dst[tid + i * 256] = src[tid + i * 256];
        }
    } else {
        const uint8_t* qb_src = qn_base + qb * static_cast<size_t>(kQ12BytesPerQBlock);
        const uint4* src0 = reinterpret_cast<const uint4*>(qb_src);
        uint4*       dst0 = reinterpret_cast<uint4*>(s_q);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            dst0[tid + i * 256] = src0[tid + i * 256];
        }
        const uint4* src1 = reinterpret_cast<const uint4*>(qb_src + kQ12Plane0Bytes);
        uint4*       dst1 = reinterpret_cast<uint4*>(s_q + kQ12Plane0Bytes);
        dst1[tid] = src1[tid];
    }
    __syncthreads();

    const int q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool q_active  = (q_global_i < M);
    const uint32_t q_global = static_cast<uint32_t>(q_global_i);
    const uint32_t key_end_abs = key_base + n_keys;

    uint32_t win_lo_q = 0xFFFFFFFFu;
    uint32_t win_hi_q = 0u;
    if (q_active && topk > 0) {
        const uint32_t vq = CAUSAL
            ? ((vis_in != nullptr) ? vis_in[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : key_end_abs;
        const uint32_t hi = (vq < key_end_abs) ? vq : key_end_abs;
        const uint32_t raw_lo = (vq > static_cast<uint32_t>(topk)) ? (vq - static_cast<uint32_t>(topk)) : 0u;
        const uint32_t lo = (raw_lo > key_base) ? raw_lo : key_base;
        if (lo < hi) {
            win_lo_q = lo;
            win_hi_q = hi;
        }
    }

    const uint32_t blk_lo = k2_wave_min_u32(win_lo_q);
    const uint32_t blk_hi = k2_wave_max_u32(win_hi_q);
    if (blk_lo >= blk_hi) {
        if (tid < 16) {
            const int qg = static_cast<int>(qb) * kQBlockRows + tid;
            if (qg < M) tau_out[qg] = -FLT_MAX;
        }
        return;
    }

    const uint32_t t_start = (blk_lo - key_base) >> 4;
    const uint32_t t_end   = (blk_hi - key_base + 15u) >> 4;

    const uint8_t* s_p0 = s_q;
    const uint8_t* s_p1 = s_q + kQ12Plane0Bytes;
    const size_t q_meta_base = static_cast<size_t>(q_global) * static_cast<size_t>(kIdxHeads * kIdxNumGroups);
    const float* w_ptr = w_copy + static_cast<size_t>(q_global) * static_cast<size_t>(kIdxHeads);

    float    loc_min = FLT_MAX;
    uint32_t loc_cnt = 0u;
    uint32_t loc_bad = 0u;

    const K2BufRsrc k_rsrc = k2_make_buf_rsrc(idx_k_i4);
    for (uint32_t t = t_start + static_cast<uint32_t>(wave); t < t_end; t += 8u) {
        const uint32_t tile_abs = key_base + (t << 4);
        const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
        const bool k_valid = (k_abs < key_end_abs);
        K2KeyTile kt;
        k2_load_key_tile_rsrc(
            kt, k_rsrc, k_abs * static_cast<uint32_t>(kIdxKRowBytesI4), k_valid);
        const uint2& sc_u2 = kt.sc_u2;

        float sum[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) sum[v] = 0.0f;

        // W46-SCB-HOIST: hoist packed uint32 sc_u2 gathers above the h loop (h-outer, unroll(disable)):
        //   128 -> 16 ds_bpermute_b32 per tile (-87.5%), 0-ULP identical fmaf order, only +16 VGPRs.
        uint32_t sp01[8], sp23[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int src_l = (v << 1) | hi16;
            sp01[v] = k2_read_u32_from_lane(sc_u2.x, src_l);
            sp23[v] = k2_read_u32_from_lane(sc_u2.y, src_l);
        }

        #pragma clang loop unroll(disable)
        for (int h = 0; h < kIdxHeads; ++h) {
            float acc_h[8];
            #pragma unroll
            for (int v = 0; v < 8; ++v) acc_h[v] = 0.0f;

            auto do_group = [&](int g, const uint2& ku0, const uint2& ku1) {
                k2_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                const int k0 = g * 2;
                const k2_i2 fk0 = {static_cast<int32_t>(ku0.x), static_cast<int32_t>(ku0.y)};
                const k2_i2 fk1 = {static_cast<int32_t>(ku1.x), static_cast<int32_t>(ku1.y)};
                const int lds_p0_0 = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 16;
                const int lds_p0_1 = lds_p0_0 + kQBlockRows * 16;

                if constexpr (Q_BITS == 8) {
                    const uint4 qv0 = k2_ld_u4(s_p0 + lds_p0_0);
                    const uint4 qv1 = k2_ld_u4(s_p0 + lds_p0_1);
                    const k2_i2 fqh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
                    const k2_i2 fqh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
                    c = k2_wmma_iu4<true>(fk0, fqh0, c);
                    c = k2_wmma_iu4<true>(fk1, fqh1, c);
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
                    const k2_i2 fql0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
                    const k2_i2 fql1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
                    c = k2_wmma_iu4<false>(fk0, fql0, c);
                    c = k2_wmma_iu4<false>(fk1, fql1, c);
                } else {
                    const uint4 qv0 = k2_ld_u4(s_p0 + lds_p0_0);
                    const uint4 qv1 = k2_ld_u4(s_p0 + lds_p0_1);
                    const k2_i2 fqh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
                    const k2_i2 fqh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
                    c = k2_wmma_iu4<true>(fk0, fqh0, c);
                    c = k2_wmma_iu4<true>(fk1, fqh1, c);
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
                    const k2_i2 fqm0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
                    const k2_i2 fqm1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
                    c = k2_wmma_iu4<false>(fk0, fqm0, c);
                    c = k2_wmma_iu4<false>(fk1, fqm1, c);
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
                    const int lds_p1_0 = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 8;
                    const uint2 ql0 = k2_ld_u2(s_p1 + lds_p1_0);
                    const uint2 ql1 = k2_ld_u2(s_p1 + lds_p1_0 + kQBlockRows * 8);
                    const k2_i2 fql0 = {static_cast<int32_t>(ql0.x), static_cast<int32_t>(ql0.y)};
                    const k2_i2 fql1 = {static_cast<int32_t>(ql1.x), static_cast<int32_t>(ql1.y)};
                    c = k2_wmma_iu4<false>(fk0, fql0, c);
                    c = k2_wmma_iu4<false>(fk1, fql1, c);
                }

                const size_t midx = q_meta_base + static_cast<size_t>(h * kIdxNumGroups + g);
                const float qhs = q_active ? q_half_sc_base[midx] : 0.0f;
                const int32_t qb_val = q_active ? q_bias_base[midx] : 0;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int32_t cv = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 1) + qb_val;
                    const uint32_t sp = (g < 2) ? sp01[v] : sp23[v];
                    const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
                    const float g_sc = k2_f16_bits_to_f32(s_bits);
                    acc_h[v] = fmaf(static_cast<float>(cv) * qhs, g_sc, acc_h[v]);
                }
            };

            do_group(0, kt.k_u2[0], kt.k_u2[1]);
            do_group(1, kt.k_u2[2], kt.k_u2[3]);
            do_group(2, kt.k_u2[4], kt.k_u2[5]);
            do_group(3, kt.k_u2[6], kt.k_u2[7]);

            const float wh = q_active ? w_ptr[h] : 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                sum[v] = fmaf(wh, fmaxf(0.0f, acc_h[v]), sum[v]);
            }
        }

        if (q_active) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                if (key_abs >= win_lo_q && key_abs < win_hi_q) {
                    if (!isfinite(sum[v])) {
                        loc_bad = 1u;
                    } else if (sum[v] < loc_min) {
                        loc_min = sum[v];
                    }
                    ++loc_cnt;
                }
            }
        }
    }

    const float peer_min = __shfl_xor(loc_min, 16, 32);
    const uint32_t peer_cnt = static_cast<uint32_t>(__shfl_xor(static_cast<int>(loc_cnt), 16, 32));
    const uint32_t peer_bad = static_cast<uint32_t>(__shfl_xor(static_cast<int>(loc_bad), 16, 32));
    if (hi16 == 0) {
        s_wmin[wave][row] = fminf(loc_min, peer_min);
        s_wcnt[wave][row] = loc_cnt + peer_cnt;
        s_wbad[wave][row] = loc_bad | peer_bad;
    }
    __syncthreads();

    if (tid < 16) {
        const int qg = static_cast<int>(qb) * kQBlockRows + tid;
        if (qg < M) {
            float mn = FLT_MAX;
            uint32_t cnt = 0u;
            uint32_t bad = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                mn = fminf(mn, s_wmin[w][tid]);
                cnt += s_wcnt[w][tid];
                bad |= s_wbad[w][tid];
            }
            if (bad != 0u || topk <= 0 || cnt != static_cast<uint32_t>(topk) || mn == FLT_MAX) {
                tau_out[qg] = -FLT_MAX;
            } else {
                const float t = mn - tau_margin;
                tau_out[qg] = isfinite(t) ? t : -FLT_MAX;
            }
        }
    }
}

// ============================================================================
// Kernel 2c: opus_k2_warm_tau_hist_kernel<Q_BITS, CAUSAL>
//   Grid:  (M, 1, 1), Block: (256, 1, 1) -> 1 CTA per query.
//   Scores recent window [win_lo, win_hi) AND (when seed_keys != nullptr)
//   distinct seed keys strictly `< win_lo` (guaranteed disjoint with recent window!).
//   Uses 11-bit MSB LDS histogram (8 KiB) to return the exact finite lower bound
//   of the topk-th highest score bin (100% 0-FN, outlier/zero-score tolerant!).
// ============================================================================
template <int Q_BITS, bool CAUSAL>
__global__ __launch_bounds__(256, 4)
void opus_k2_warm_tau_hist_kernel(
    const uint8_t*  __restrict__ qn_base,
    const float*    __restrict__ q_half_sc_base,
    const int32_t*  __restrict__ q_bias_base,
    const float*    __restrict__ w_copy,
    const uint8_t*  __restrict__ idx_k_i4,
    const int32_t*  __restrict__ seed_keys,
    const uint32_t* __restrict__ vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    int             recent_window_k,
    int             topk,
    float           tau_margin,
    float*          __restrict__ tau_out)
{
    const int q_idx = static_cast<int>(blockIdx.x);
    if (q_idx >= M) return;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_valid_cnt;
    __shared__ uint32_t s_bad;
    __shared__ uint32_t s_cut_bin;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    if (tid == 0) {
        s_valid_cnt = 0u;
        s_bad = (topk <= 0) ? 1u : 0u;
        s_cut_bin = 0u;
    }
    __syncthreads();

    if (s_bad != 0u) {
        if (tid == 0) tau_out[q_idx] = -FLT_MAX;
        return;
    }

    const uint32_t key_end = key_base + n_keys;
    const uint32_t vq = CAUSAL
        ? ((vis_limit != nullptr) ? vis_limit[q_idx] : static_cast<uint32_t>(past_len + q_idx + 1))
        : key_end;
    const uint32_t win_hi = (vq < key_end) ? vq : key_end;
    uint32_t win_lo = win_hi;
    if (recent_window_k > 0 && win_hi > key_base) {
        const uint32_t wk = static_cast<uint32_t>(recent_window_k);
        win_lo = (win_hi - key_base > wk) ? (win_hi - wk) : key_base;
    }

    const float* w_row = w_copy + static_cast<size_t>(q_idx) * kIdxHeads;
    uint32_t local_cnt = 0u;
    bool local_bad = false;

    const uint32_t win_len = win_hi - win_lo;
    for (uint32_t i = static_cast<uint32_t>(tid); i < win_len; i += 256u) {
        const uint32_t uk = win_lo + i;
        const float sc = k2_scalar_score_row<Q_BITS>(
            static_cast<size_t>(q_idx), qn_base, q_half_sc_base, q_bias_base, w_row,
            idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4);
        if (!isfinite(sc)) {
            local_bad = true;
        } else {
            atomicAdd(&s_hist[k2_f32_to_sortable_u32(sc) >> 21], 1u);
            ++local_cnt;
        }
    }

    if (seed_keys != nullptr && seed_k > 0) {
        const int32_t* sk_row = (seed_row_stride == 0)
            ? seed_keys
            : (seed_keys + static_cast<size_t>(q_idx) * static_cast<size_t>(seed_row_stride));
        for (int i = tid; i < seed_k; i += 256) {
            const int32_t sk = sk_row[i];
            if (sk < 0) continue;
            const uint32_t uk = static_cast<uint32_t>(sk);
            if (uk < key_base || uk >= win_lo) continue;
            const float sc = k2_scalar_score_row<Q_BITS>(
                static_cast<size_t>(q_idx), qn_base, q_half_sc_base, q_bias_base, w_row,
                idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4);
            if (!isfinite(sc)) {
                local_bad = true;
            } else {
                atomicAdd(&s_hist[k2_f32_to_sortable_u32(sc) >> 21], 1u);
                ++local_cnt;
            }
        }
    }

    if (local_bad) atomicExch(&s_bad, 1u);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_cnt += __shfl_xor(local_cnt, off, 32);
    }
    if (lane == 0 && local_cnt != 0u) atomicAdd(&s_valid_cnt, local_cnt);
    __syncthreads();

    if (s_bad != 0u || s_valid_cnt < static_cast<uint32_t>(topk)) {
        if (tid == 0) tau_out[q_idx] = -FLT_MAX;
        return;
    }

    uint32_t cut_bin = 0u;
    uint32_t gt_cnt = 0u;
    bool found = false;
    k2_find_cut_bin11_desc(s_hist, s_warp_tot, tid, static_cast<uint32_t>(topk), cut_bin, gt_cnt, found);
    if (found) s_cut_bin = cut_bin;
    __syncthreads();

    if (tid == 0) {
        const float floor_tau = k2_sortable_bin11_floor_f32(s_cut_bin);
        if (floor_tau == -FLT_MAX) {
            tau_out[q_idx] = -FLT_MAX;
        } else {
            const float t = floor_tau - tau_margin;
            tau_out[q_idx] = isfinite(t) ? t : -FLT_MAX;
        }
    }
}

// ============================================================================
// Kernel 2d: opus_k2_warm_tau_sample_wmma_kernel<Q_BITS, CAUSAL>
//   Grid:  (n_qblocks * wgs_per_qb, 1, 1), Block: (128, 1, 1)
//   100% INT4-WMMA (bit-identical to opus_k2_int4_wmma_scan_kernel!):
//     1. Scores seed_keys[0..topk-1] (if non-null) OR recent [vis-topk, vis)
//        (if use_recent_min) and atomically minimizes sortable uint32 into
//        tau_u32_out[q] (pre-initialized to 0xFFFFFFFFu; 0u => fail-closed).
//     2. Scores S_sample = min(span, sample_k) strictly increasing distinct
//        strided keys in [key_base, vis) and writes float scores to
//        sample_scores[q * sample_k + i] (aliased inside d_cands, 0 extra VRAM).
// ============================================================================
template <int Q_BITS, bool CAUSAL, bool PIGEON = false>
__global__ __launch_bounds__(128, 8)
void opus_k2_warm_tau_sample_wmma_kernel(
    const uint8_t*  __restrict__ qn_base,
    const float*    __restrict__ q_half_sc_base,
    const int32_t*  __restrict__ q_bias_base,
    const float*    __restrict__ w_copy,
    const uint32_t* __restrict__ vis_in,
    const uint8_t*  __restrict__ idx_k_i4,
    const int32_t*  __restrict__ seed_keys,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    bool            use_recent_min,
    int             sample_k,
    int             topk,
    uint32_t        wgs_per_qb,
    float*          __restrict__ sample_scores,
    uint32_t*       __restrict__ tau_u32_out,
    const uint32_t* __restrict__ slab_orig_base = nullptr,
    int             num_compact_slabs = 0)
{
    __shared__ __align__(16) uint8_t s_q[kQBlockLds<Q_BITS>];

    const uint32_t gid   = static_cast<uint32_t>(blockIdx.x);
    const int      tid   = static_cast<int>(threadIdx.x);
    const int      wave  = tid >> 5;
    const int      lane  = tid & 31;
    const int      row   = lane & 15;
    const int      hi16  = lane >> 4;
    const uint32_t qb    = gid / wgs_per_qb;
    const uint32_t wg_sl = gid % wgs_per_qb;
    const uint32_t sl    = wg_sl * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave);
    const uint32_t n_sl  = wgs_per_qb * static_cast<uint32_t>(kWavesPerWg);

    k2_load_qb_to_lds_128<Q_BITS>(qn_base, q_half_sc_base, q_bias_base, w_copy, M, qb, tid, s_q);
    __syncthreads();

    const int q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool q_active = (q_global_i < M);
    const uint32_t q_global = static_cast<uint32_t>(q_global_i);
    const uint32_t key_end = key_base + n_keys;
    const bool is_compact = (slab_orig_base != nullptr && num_compact_slabs > 0);
    const uint32_t vq = q_active
        ? (CAUSAL
            ? ((vis_in != nullptr) ? vis_in[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : key_end)
        : key_base;
    const uint32_t hi_q = (vq < key_end) ? vq : key_end;

    const bool do_seed = (!is_compact && seed_keys != nullptr && seed_k == topk && topk > 0 && seed_row_stride == 0);
    const bool do_rec  = (!is_compact && !do_seed && use_recent_min && topk > 0);
    const uint32_t topk_u = (topk > 0) ? static_cast<uint32_t>(topk) : 0u;
    uint32_t rec_lo = key_base;
    bool rec_ok = true;
    if (do_rec) {
        if (hi_q < key_base + topk_u) rec_ok = false;
        else rec_lo = hi_q - topk_u;
        if (q_active && !rec_ok && hi16 == 0) atomicExch(tau_u32_out + q_global, 0u);
    }

    uint32_t span = 0u, s_cnt = 0u;
    if (sample_scores != nullptr && sample_k > 0) {
        k2_compute_qb_sample_span<CAUSAL>(
            qb, M, past_len, key_base, n_keys, topk, sample_k, vis_in, span, s_cnt, is_compact);
    }
    const uint32_t n_tiles_0 = (do_seed || do_rec) ? ((topk_u + 15u) >> 4) : 0u;
    const uint32_t n_tiles_1 = (s_cnt > 0u) ? ((s_cnt + 15u) >> 4) : 0u;
    const uint32_t total_tiles = n_tiles_0 + n_tiles_1;
    if (total_tiles == 0u) return;

    float* dst_row = (sample_scores != nullptr && sample_k > 0)
        ? (sample_scores + static_cast<size_t>(q_global) * static_cast<size_t>(sample_k))
        : nullptr;
    uint32_t loc_min_u = 0xFFFFFFFFu;
    uint32_t loc_bad = 0u;

    // Single tile loop across both phase-0 (seed/recent) and phase-1 (strided sample)
    // -> ONE inlined k2_wmma_score_tile<Q_BITS> site, 0 spills, half the I-cache!
    const K2BufRsrc k_rsrc = k2_make_buf_rsrc(idx_k_i4);
    for (uint32_t tg = sl; tg < total_tiles; tg += n_sl) {
        const bool is_sample = (tg >= n_tiles_0);
        const uint32_t t = is_sample ? (tg - n_tiles_0) : tg;
        const uint32_t idx = (t << 4) + static_cast<uint32_t>(row);
        uint32_t k_abs = key_base;
        bool k_valid = false;
        if (is_sample) {
            k_valid = (idx < s_cnt);
            if (k_valid) {
                k_abs = key_base + k2_sample_key_offset<PIGEON>(idx, span, s_cnt);
            }
        } else if (idx < topk_u) {
            if (do_seed) {
                const int32_t sk = seed_keys[idx];
                if (sk >= 0) {
                    const uint32_t uk = static_cast<uint32_t>(sk);
                    if (uk >= key_base && uk < key_end && (!CAUSAL || uk < vq)) {
                        k_abs = uk;
                        k_valid = true;
                    }
                }
            } else if (rec_ok) {
                k_abs = rec_lo + idx;
                k_valid = (k_abs >= key_base && k_abs < hi_q);
            }
        }
        const uint32_t k_valid_lane_mask = is_sample ? 0u : __ballot(k_valid);

        float sum[8];
        k2_wmma_score_tile<Q_BITS>(
            s_q, k_rsrc, k_abs, k_valid, row, hi16, sum);

        if (q_active) {
            if (is_sample) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const uint32_t oidx = (t << 4) + static_cast<uint32_t>((v << 1) | hi16);
                    if (oidx < s_cnt) dst_row[oidx] = sum[v];
                }
            } else {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int src_l = (v << 1) | hi16;
                    const uint32_t sidx = (t << 4) + static_cast<uint32_t>(src_l);
                    if (sidx < topk_u) {
                        if ((k_valid_lane_mask & (1u << src_l)) == 0u || !isfinite(sum[v])) {
                            loc_bad = 1u;
                        } else {
                            const uint32_t su = k2_f32_to_sortable_u32(sum[v]);
                            if (su < loc_min_u) loc_min_u = su;
                        }
                    }
                }
            }
        }
    }

    if (do_seed || do_rec) {
        const uint32_t peer_min_u = static_cast<uint32_t>(__shfl_xor(static_cast<int>(loc_min_u), 16, 32));
        const uint32_t peer_bad   = static_cast<uint32_t>(__shfl_xor(static_cast<int>(loc_bad), 16, 32));
        if (q_active && hi16 == 0) {
            if ((loc_bad | peer_bad) != 0u) {
                atomicExch(tau_u32_out + q_global, 0u);
            } else {
                const uint32_t mn = (loc_min_u < peer_min_u) ? loc_min_u : peer_min_u;
                if (mn != 0xFFFFFFFFu) atomicMin(tau_u32_out + q_global, mn);
            }
        }
    }
}

// ============================================================================
// Kernel 2e: opus_k2_hist_tau_from_samples_kernel
//   Grid:  (M, 1, 1), Block: (256, 1, 1) -> 1 CTA per query.
//   Reads sample_scores[q, 0..s_cnt-1] (s_cnt <= MAX_SAMPLE, hot in L2!) into LDS
//   (16/32 KiB), runs 11-bit MSB histogram (8 KiB LDS) + 3-pass 8/8/5-bit exact
//   refinement to obtain the BIT-EXACT rank-th largest sample score tau_sample
//   (rank = topk when rank_z <= 0, else opus_k2_sample_rank()).
//   Outputs tau_out[q] = max(tau_prev[q], tau_sample[q]) (- tau_margin).
// ============================================================================
template <bool CAUSAL, uint32_t MAX_SAMPLE, bool PIGEON = false>
__global__ __launch_bounds__(256, 4)
void opus_k2_hist_tau_from_samples_kernel(
    const float*    __restrict__ sample_scores,
    const uint32_t* __restrict__ vis_in,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             sample_k,
    int             topk,
    float           rank_z,
    float           tau_margin,
    const uint32_t* __restrict__ tau_prev_u32,
    float*          __restrict__ tau_out,
    const uint32_t* __restrict__ slab_orig_base = nullptr,
    int             num_compact_slabs = 0)
{
    const int q_idx = static_cast<int>(blockIdx.x);
    if (q_idx >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    constexpr uint32_t kMaxSample = MAX_SAMPLE;
    __shared__ uint32_t s_sk[kMaxSample];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_valid_cnt;
    __shared__ uint32_t s_bad;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t  s_rem_k;

    const bool is_compact = (slab_orig_base != nullptr && num_compact_slabs > 0);
    const uint32_t n_cslabs_u = is_compact ? static_cast<uint32_t>(num_compact_slabs) : 0u;
    const uint32_t qb = static_cast<uint32_t>(q_idx) / static_cast<uint32_t>(kQBlockRows);
    uint32_t span = 0u, s_cnt = 0u;
    k2_compute_qb_sample_span<CAUSAL>(
        qb, M, past_len, key_base, n_keys, topk, sample_k, vis_in, span, s_cnt, is_compact);
    if (s_cnt > kMaxSample) s_cnt = kMaxSample;

    const uint32_t prev_u = (tau_prev_u32 != nullptr) ? tau_prev_u32[q_idx] : 0u;
    float prev_f = -FLT_MAX;
    if (prev_u != 0u && prev_u != 0xFFFFFFFFu) {
        const float pf = k2_sortable_u32_to_f32(prev_u);
        if (isfinite(pf)) prev_f = pf;
    }

    if (sample_scores == nullptr || topk <= 0 || s_cnt < static_cast<uint32_t>(topk)) {
        if (tid == 0) {
            float best = prev_f;
            if (best != -FLT_MAX && tau_margin != 0.0f) {
                const float adj = best - tau_margin;
                best = isfinite(adj) ? adj : -FLT_MAX;
            }
            tau_out[q_idx] = best;
        }
        return;
    }

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    if (tid == 0) {
        s_valid_cnt = 0u;
        s_bad = 0u;
    }
    __syncthreads();

    const uint32_t key_end = key_base + n_keys;
    const uint32_t vq = CAUSAL
        ? ((vis_in != nullptr) ? vis_in[q_idx] : static_cast<uint32_t>(past_len + q_idx + 1))
        : key_end;
    const float* src_row = sample_scores + static_cast<size_t>(q_idx) * static_cast<size_t>(sample_k);

    uint32_t loc_cnt = 0u;
    bool loc_bad = false;
    for (uint32_t i = static_cast<uint32_t>(tid); i < s_cnt; i += 256u) {
        const uint32_t k_abs = key_base + k2_sample_key_offset<PIGEON>(i, span, s_cnt);
        const uint32_t orig_k = is_compact ? k2_remap_compact_key(k_abs, slab_orig_base, n_cslabs_u) : k_abs;
        const bool ok_causal = (!CAUSAL || orig_k < vq) && (k_abs < key_end);
        if (!ok_causal) {
            s_sk[i] = 0u;
        } else {
            const float sc = src_row[i];
            if (!isfinite(sc)) {
                loc_bad = true;
                s_sk[i] = 0u;
            } else {
                const uint32_t sk = k2_f32_to_sortable_u32(sc);
                s_sk[i] = sk;
                atomicAdd(&s_hist[sk >> 21], 1u);
                ++loc_cnt;
            }
        }
    }
    if (loc_bad) atomicExch(&s_bad, 1u);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_cnt += __shfl_xor(loc_cnt, off, 32);
    }
    if (lane == 0 && loc_cnt != 0u) atomicAdd(&s_valid_cnt, loc_cnt);
    __syncthreads();

    const uint32_t eff_valid = s_valid_cnt;
    const uint32_t rank = is_compact
        ? opus_k2_sample_rank(
              static_cast<uint32_t>(topk),
              eff_valid,
              (s_cnt > 0u)
                  ? max(eff_valid, static_cast<uint32_t>((static_cast<uint64_t>(span) * eff_valid + s_cnt - 1u) / s_cnt))
                  : eff_valid,
              rank_z)
        : opus_k2_sample_rank(static_cast<uint32_t>(topk), s_cnt, span, rank_z);

    float sample_tau = -FLT_MAX;
    if (s_bad == 0u && eff_valid >= rank && rank > 0u) {
        uint32_t cut11 = 0u;
        uint32_t gt11 = 0u;
        bool found = false;
        k2_find_cut_bin11_desc(s_hist, s_warp_tot, tid, rank, cut11, gt11, found);
        if (found) {
            s_rem_k  = static_cast<int32_t>(rank) - static_cast<int32_t>(gt11);
            s_prefix = cut11 << 21;
            s_mask   = 0xFFE00000u;
        }
        __syncthreads();

        const int      shifts[3]    = {13, 5, 0};
        const uint32_t bin_masks[3] = {0xFFu, 0xFFu, 0x1Fu};
        const int      max_bins[3]  = {255, 255, 31};
        const bool     all_causal_ok = (!CAUSAL) || (eff_valid == s_cnt);

        for (int pass = 0; pass < 3; ++pass) {
            const int32_t rem_cur = s_rem_k;
            const int shift = shifts[pass];
            const uint32_t bmask = bin_masks[pass];
            const int max_b = max_bins[pass];
            s_hist[tid] = 0u;
            __syncthreads();
            const uint32_t cur_prefix = s_prefix;
            const uint32_t cur_mask   = s_mask;
            for (uint32_t i = static_cast<uint32_t>(tid); i < s_cnt; i += 256u) {
                bool ok = all_causal_ok;
                if (!ok) {
                    const uint32_t k_abs = key_base + k2_sample_key_offset<PIGEON>(i, span, s_cnt);
                    const uint32_t orig_k = is_compact ? k2_remap_compact_key(k_abs, slab_orig_base, n_cslabs_u) : k_abs;
                    ok = (orig_k < vq) && (k_abs < key_end);
                }
                if (ok) {
                    const uint32_t sk = s_sk[i];
                    if ((sk & cur_mask) == cur_prefix) {
                        atomicAdd(&s_hist[(sk >> shift) & bmask], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                int cut = 0;
                for (int b = max_b; b >= 0; --b) {
                    if (static_cast<int32_t>(acc + s_hist[b]) >= rem_cur) {
                        cut = b;
                        break;
                    }
                    acc += s_hist[b];
                }
                s_rem_k  = rem_cur - static_cast<int32_t>(acc);
                s_prefix = cur_prefix | (static_cast<uint32_t>(cut) << shift);
                s_mask   = cur_mask | (bmask << shift);
            }
            __syncthreads();
        }
        if (tid == 0) {
            const float sf = k2_sortable_u32_to_f32(s_prefix);
            if (isfinite(sf)) sample_tau = sf;
        }
    }

    if (tid == 0) {
        float best = (sample_tau > prev_f) ? sample_tau : prev_f;
        if (best != -FLT_MAX && tau_margin != 0.0f) {
            const float adj = best - tau_margin;
            best = isfinite(adj) ? adj : -FLT_MAX;
        }
        tau_out[q_idx] = best;
    }
}

// ============================================================================
// Wave-28 #5 (W29-B3): Q-FOLD-EXACT 4->1 linear-indexer fast-path kernels
//   Reuses the offline-verified nemochonk_qfold_indexer.cuh device helpers
//   (packed 1-head folded Q12 layout, 4x fewer WMMA issues, 4x less query LDS,
//   bit-exact Q12 Stage-2 scorer). Gated by NEFON_DSA_QFOLD_SCAN=1.
// ============================================================================
namespace qfk = ::hf::nemochonk::qfold::kernels;

// Kernel Q1: folded-linear strided-sample probe (Stage-1 threshold calibration).
//   Scores the same S_sample strided keys as opus_k2_warm_tau_sample_wmma_kernel
//   with the 1-head folded Q12 query and writes float sample scores for the
//   existing 11-bit MSB rank estimator (opus_k2_hist_tau_from_samples_kernel).
template <bool CAUSAL>
__global__ __launch_bounds__(128, 4)
void opus_k2_qfold_linear_sample_wmma_kernel(
    const uint8_t*  __restrict__ qf_qn,
    const float*    __restrict__ qf_half_sc,
    const int32_t*  __restrict__ qf_bias,
    const uint8_t*  __restrict__ idx_k_i4,
    const uint32_t* __restrict__ vis_in,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             sample_k,
    int             rank_topk,
    uint32_t        wgs_per_qb,
    float*          __restrict__ sample_scores)
{
    constexpr int kNib = qfk::kFoldNibbleLds<12>;
    __shared__ __align__(16) uint8_t s_qf[kNib + qfk::kFoldMetaBytes];

    const uint32_t gid   = static_cast<uint32_t>(blockIdx.x);
    const int      tid   = static_cast<int>(threadIdx.x);
    const int      wave  = tid >> 5;
    const int      lane  = tid & 31;
    const int      row   = lane & 15;
    const int      hi16  = lane >> 4;
    const uint32_t qb    = gid / wgs_per_qb;
    const uint32_t wg_sl = gid % wgs_per_qb;
    const uint32_t slot  = wg_sl * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave);
    const uint32_t n_sl  = wgs_per_qb * static_cast<uint32_t>(kWavesPerWg);

    {
        const K2BufRsrc qf_rsrc = k2_make_buf_rsrc(qf_qn);
        const uint32_t qf_base = qb * static_cast<uint32_t>(kNib);
        #pragma unroll
        for (int b = tid * 16; b < kNib; b += kBlockThreads * 16) {
            *reinterpret_cast<uint4*>(s_qf + b) = k2_buf_ld_b128(qf_rsrc, qf_base + static_cast<uint32_t>(b));
        }
    }
    if (tid < kIdxNumGroups * kQBlockRows) {
        const int g  = tid / kQBlockRows;
        const int rr = tid % kQBlockRows;
        const int qi = static_cast<int>(qb) * kQBlockRows + rr;
        qfk::QFMeta mt{0.0f, 0};
        if (qi < M) {
            const size_t mi = static_cast<size_t>(qi) * kIdxNumGroups + static_cast<size_t>(g);
            mt.half_sc = qf_half_sc[mi];
            mt.bias    = qf_bias[mi];
        }
        reinterpret_cast<qfk::QFMeta*>(s_qf + kNib)[g * kQBlockRows + rr] = mt;
    }
    __syncthreads();

    uint32_t span = 0u, s_cnt = 0u;
    k2_compute_qb_sample_span<CAUSAL>(
        qb, M, past_len, key_base, n_keys, rank_topk, sample_k, vis_in, span, s_cnt);
    if (s_cnt == 0u) return;
    const uint32_t n_tiles = (s_cnt + 15u) >> 4;

    const int q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool q_active  = (q_global_i < M);
    float* dst_row = q_active
        ? (sample_scores + static_cast<size_t>(q_global_i) * static_cast<size_t>(sample_k))
        : nullptr;
    const qfk::QFBufRsrc k_rsrc = qfk::qf_make_buf_rsrc(idx_k_i4);

    if (slot < n_tiles) {
        uint32_t tg = slot;
        uint32_t idx = (tg << 4) + static_cast<uint32_t>(row);
        bool k_valid = (idx < s_cnt);
        uint32_t k_abs = key_base + (k_valid ? opus_k2_sample_offset(idx, span, s_cnt) : 0u);
        qfk::QFKeyTile kt_cur;
        qfk::qf_load_key_tile(kt_cur, k_rsrc, k_rsrc, k_abs, k_valid, false);

        for (; tg < n_tiles; tg += n_sl) {
            const uint32_t next_tg = tg + n_sl;
            qfk::QFKeyTile kt_next;
            if (next_tg < n_tiles) {
                const uint32_t nidx = (next_tg << 4) + static_cast<uint32_t>(row);
                const bool nk_valid = (nidx < s_cnt);
                const uint32_t nk_abs = key_base + (nk_valid ? opus_k2_sample_offset(nidx, span, s_cnt) : 0u);
                qfk::qf_load_key_tile(kt_next, k_rsrc, k_rsrc, nk_abs, nk_valid, false);
            }
            float lin[8];
            qfk::qf_wmma_linear_tile<12>(s_qf, kt_cur, row, hi16, lin);
            if (q_active) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const uint32_t oidx = (tg << 4) + static_cast<uint32_t>((v << 1) | hi16);
                    if (oidx < s_cnt) dst_row[oidx] = lin[v];
                }
            }
            kt_cur = kt_next;
        }
    }
}

// Kernel Q2: Stage-1 candidate-budget guard. Rows whose survivor count exceeds
//   the NEFON_DSA_QFOLD_TOPK_B budget are stamped 0xFFFFFFFF (the existing
//   exact Q12 overflow-row rescue recomputes them) and *overflow is set.
__global__ __launch_bounds__(256, 4)
void opus_k2_qfold_budget_check_kernel(
    uint32_t* __restrict__ cand_cnt,
    uint32_t* __restrict__ overflow,
    uint32_t  budget,
    int       M)
{
    const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (q >= M) return;
    const uint32_t c = cand_cnt[q];
    if (c > budget) {
        cand_cnt[q] = 0xFFFFFFFFu;
        if (overflow != nullptr) atomicExch(overflow, 1u);
    }
}

// Kernel Q2a: 16-query-block head-alignment gate (1 warp / query, 1 CTA / block).
//   rho = ||sum_{w_h>0} w_h q_h||_2 / sum_{w_h>0} w_h ||q_h||_2.
//   Low rho (i.i.d./anti-correlated heads) means folded-linear ReLU cancellation
//   (exact score = sum w_h ReLU(q_h.k) vs L = (sum w_h q_h).k), so the block is
//   forced to tau = +FLT_MAX => 0 Stage-1 candidates => the existing exact
//   4-head Q12 overflow-block rescue handles it (parity-exact).
//   The rejection is BLOCK-GRANULAR (all valid rows of the 16-query Stage-1
//   block must be below rho_min): the exact rescue itself is 16-row-block
//   granular, so per-row rejection would amplify even a small real-data reject
//   rate into most blocks rescanned. Only positive-weight heads enter the fold
//   (kPositiveOnly); Core v7 uses signed per-token weights, so there is
//   deliberately NO neg-mass rejection. The launcher skips this kernel
//   entirely when NEFON_DSA_QFOLD_MIN_RHO <= 0.
__global__ __launch_bounds__(512, 2)
void opus_k2_qfold_alignment_gate_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    float*       __restrict__ tau_lin,
    float        rho_min,
    int          M)
{
    __shared__ uint32_t s_low_mask;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;          // 0..15 == row within the 16-query block
    const int lane = tid & 31;
    const int qb   = static_cast<int>(blockIdx.x);
    const int m    = qb * kQBlockRows + warp;
    if (tid == 0) s_low_mask = 0u;
    __syncthreads();

    const bool valid = (m < M);
    if (valid) {
        const float* wrow  = iw_scaled + static_cast<size_t>(m) * kIdxHeads;
        const float* qbase = iq + static_cast<size_t>(m) * kIdxHeads * kIdxDim;
        float pos_m = 0.0f;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            const float wh = wrow[h];
            if (!(wh > 0.0f)) continue;
            const float4 qv = reinterpret_cast<const float4*>(
                qbase + static_cast<size_t>(h) * kIdxDim)[lane];
            float n2 = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor(n2, off, 32);
            const float nrm = sqrtf(fmaxf(n2, 0.0f));
            pos_m = fmaf(wh, nrm, pos_m);
            f0 = fmaf(wh, qv.x, f0);
            f1 = fmaf(wh, qv.y, f1);
            f2 = fmaf(wh, qv.z, f2);
            f3 = fmaf(wh, qv.w, f3);
        }
        float fn2 = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) fn2 += __shfl_xor(fn2, off, 32);
        if (lane == 0) {
            const float fnorm = sqrtf(fmaxf(fn2, 0.0f));
            const bool finite_ok = isfinite(fnorm) && isfinite(pos_m);
            const float rho = (finite_ok && pos_m > 0.0f) ? (fnorm / pos_m) : 0.0f;
            if (!finite_ok || !(pos_m > 0.0f) || !(rho >= rho_min)) {
                atomicOr(&s_low_mask, 1u << warp);
            }
        }
    }
    __syncthreads();

    const int rows_in_block = (M - qb * kQBlockRows < kQBlockRows)
        ? (M - qb * kQBlockRows) : kQBlockRows;
    const uint32_t valid_mask = (rows_in_block >= kQBlockRows)
        ? 0xFFFFu : ((1u << rows_in_block) - 1u);
    if (s_low_mask == valid_mask && valid && lane == 0) {
        tau_lin[m] = FLT_MAX;   // 0 Stage-1 candidates => exact Q12 block rescue
    }
}

// W44-1: Default ON (1). Opt-out via NEFON_DSA_QFOLD_STAGE2_EXACT_ROW=0
// (retains legacy diagonal-gather kernel strictly for A/B debugging).
inline bool opus_k2_qfold_stage2_exact_row_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_QFOLD_STAGE2_EXACT_ROW"), true);
}

__device__ __forceinline__ void k2_wave_lds_barrier() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
#else
    __syncwarp();
#endif
}

template <bool Q_SIGNED>
__device__ __forceinline__ int32_t k2_iu4_dot16_acc(
    uint32_t k0, uint32_t k1,
    uint32_t q0, uint32_t q1,
    int32_t  acc)
{
#if NEFON_OPUS_K2_RDNA3_WMMA && __has_builtin(__builtin_amdgcn_sudot8)
    const int32_t c0 = __builtin_amdgcn_sudot8(
        false, static_cast<int32_t>(k0), Q_SIGNED, static_cast<int32_t>(q0), acc, false);
    return __builtin_amdgcn_sudot8(
        false, static_cast<int32_t>(k1), Q_SIGNED, static_cast<int32_t>(q1), c0, false);
#else
    return acc + k2_iu4_dot16_scalar(k0, k1, q0, q1, Q_SIGNED);
#endif
}

// Per-wave LDS staging for 1 single query (4 heads x 128 dims + meta + w).
// Every lane reads identical addresses during scoring => 0-way broadcast LDS.
template <int Q_BITS>
struct alignas(16) K2ExactRowWaveQ;

template <>
struct alignas(16) K2ExactRowWaveQ<8> {
    uint4   p0[kIdxHeads][kIdxKTiles];           // 512 B (hi+lo)
    float   half_sc[kIdxHeads * kIdxNumGroups];  //  64 B
    int32_t bias[kIdxHeads * kIdxNumGroups];     //  64 B
    float   w[kIdxHeads];                        //  16 B (total 656 B, 16 B aligned)
};

template <>
struct alignas(16) K2ExactRowWaveQ<12> {
    uint4   p0[kIdxHeads][kIdxKTiles];           // 512 B (hi+mid)
    uint2   p1[kIdxHeads][kIdxKTiles];           // 256 B (lo)
    float   half_sc[kIdxHeads * kIdxNumGroups];  //  64 B
    int32_t bias[kIdxHeads * kIdxNumGroups];     //  64 B
    float   w[kIdxHeads];                        //  16 B (total 912 B, 16 B aligned)
};

struct K2ExactKey72 {
    uint4 a0, a1, a2, a3;  // 64 B: 128 nibbles = 8 x uint2
    uint2 sc;              //  8 B: 4 x FP16 group scales
};

__device__ __forceinline__ void k2_load_key72_valid(
    K2ExactKey72& kt, K2BufRsrc k_rsrc, uint32_t k_abs)
{
    const uint32_t off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
    kt.sc = k2_buf_ld_b64(k_rsrc, off + static_cast<uint32_t>(kIdxKNibbleBytes));
    kt.a0 = k2_buf_ld_b128(k_rsrc, off +  0u);
    kt.a1 = k2_buf_ld_b128(k_rsrc, off + 16u);
    kt.a2 = k2_buf_ld_b128(k_rsrc, off + 32u);
    kt.a3 = k2_buf_ld_b128(k_rsrc, off + 48u);
}

__device__ __forceinline__ void k2_load_key72(
    K2ExactKey72& kt, K2BufRsrc k_rsrc, uint32_t k_abs, bool valid)
{
    if (valid) {
        k2_load_key72_valid(kt, k_rsrc, k_abs);
    } else {
        kt.sc = make_uint2(0u, 0u);
        kt.a0 = make_uint4(0u, 0u, 0u, 0u);
        kt.a1 = make_uint4(0u, 0u, 0u, 0u);
        kt.a2 = make_uint4(0u, 0u, 0u, 0u);
        kt.a3 = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <int Q_BITS>
__device__ __forceinline__ float k2_exact_row_score_key(
    const K2ExactRowWaveQ<Q_BITS>& s_qw,
    const K2ExactKey72&            kt)
{
    const float g_sc[kIdxNumGroups] = {
        k2_f16_bits_to_f32(static_cast<uint16_t>(kt.sc.x & 0xFFFFu)),
        k2_f16_bits_to_f32(static_cast<uint16_t>(kt.sc.x >> 16)),
        k2_f16_bits_to_f32(static_cast<uint16_t>(kt.sc.y & 0xFFFFu)),
        k2_f16_bits_to_f32(static_cast<uint16_t>(kt.sc.y >> 16)),
    };
    const uint4 ka[kIdxNumGroups] = {kt.a0, kt.a1, kt.a2, kt.a3};

    float sum = 0.0f;
    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h = 0.0f;
        #pragma unroll
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const uint4 kv  = ka[g];
            const int   k0  = g * 2;
            const int   k1  = k0 + 1;
            const uint4 q0a = s_qw.p0[h][k0];
            const uint4 q0b = s_qw.p0[h][k1];
            int32_t c = k2_iu4_dot16_acc<true>(kv.x, kv.y, q0a.x, q0a.y, 0);
            c         = k2_iu4_dot16_acc<true>(kv.z, kv.w, q0b.x, q0b.y, c);
            c         = static_cast<int32_t>(static_cast<uint32_t>(c) << 4);
            c         = k2_iu4_dot16_acc<false>(kv.x, kv.y, q0a.z, q0a.w, c);
            c         = k2_iu4_dot16_acc<false>(kv.z, kv.w, q0b.z, q0b.w, c);
            if constexpr (Q_BITS == 12) {
                const uint2 q1a = s_qw.p1[h][k0];
                const uint2 q1b = s_qw.p1[h][k1];
                c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4);
                c = k2_iu4_dot16_acc<false>(kv.x, kv.y, q1a.x, q1a.y, c);
                c = k2_iu4_dot16_acc<false>(kv.z, kv.w, q1b.x, q1b.y, c);
            }
            const int     hg       = h * kIdxNumGroups + g;
            const int32_t cv       = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + s_qw.bias[hg];
            const float   c_scaled = static_cast<float>(cv) * s_qw.half_sc[hg];
            acc_h = fmaf(c_scaled, g_sc[g], acc_h);
        }
        sum = fmaf(s_qw.w[h], fmaxf(0.0f, acc_h), sum);
    }
    return sum;
}

// Kernel Q3-Exact (W44-1): Per-row Stage-2 exact 4-head ReLU Q_BITS gather-rescore.
//   Fixes the P0 candidate-identity bug in opus_k2_qfold_stage2_gather_rescore_kernel:
//   each Wave32 owns EXACTLY ONE query q_i and scores 32 of q_i's OWN private
//   candidate keys C[q_i, tile*32 + lane].key against all 4 heads of q_i using
//   v_dot8_i32_iu4 (sudot8) with uniform broadcast LDS (912 B/wave -> 3,648 B/CTA,
//   0 bank conflicts, 0 __syncthreads(), 0 cross-head shuffles, 0 buffer_gl0_inv),
//   1-tile double-buffered raw_buffer_load_b128/b64 key prefetch, and coherent
//   32-lane global_store_b32 writes. Bit-identical to ref_score_quant_q_iu4_72b_cpu.
template <int Q_BITS>
__global__ __launch_bounds__(128, 8)
void opus_k2_qfold_stage2_gather_rescore_exact_row_kernel(
    const uint8_t*  __restrict__ qn4,
    const float*    __restrict__ q_half_sc4,
    const int32_t*  __restrict__ q_bias4,
    const float*    __restrict__ w_scaled,
    const uint8_t*  __restrict__ idx_k_i4,
    const uint32_t* __restrict__ cand_cnt,
    int             M,
    uint32_t        cand_stride,
    uint32_t        cand_budget,
    uint32_t        tiles_per_q,
    uint32_t        wgs_per_q4,
    OpusK2Cand*     __restrict__ cands)
{
    static_assert(Q_BITS == 8 || Q_BITS == 12, "Unsupported Q_BITS");
    static_assert(kIdxHeads * kIdxKTiles == 32, "1 lane per (h, k) load");
    __shared__ __align__(16) K2ExactRowWaveQ<Q_BITS> s_q_all[kWavesPerWg];

    const uint32_t gid   = static_cast<uint32_t>(blockIdx.x);
    const int      tid   = static_cast<int>(threadIdx.x);
    const int      lane  = tid & 31;
    const int      wave  = tid >> 5;
    const uint32_t q4    = gid / wgs_per_q4;
    const uint32_t tile0 = gid % wgs_per_q4;

    const int q_i = static_cast<int>(q4 * static_cast<uint32_t>(kWavesPerWg) +
                                     static_cast<uint32_t>(wave));
    if (q_i >= M) return;

    const uint32_t q_u = static_cast<uint32_t>(q_i);
    const uint32_t cnt = cand_cnt[q_u];
    if (cnt == 0u || cnt > cand_budget || cnt > cand_stride) return;

    const uint32_t my_tile_end = min(tiles_per_q, (cnt + 31u) >> 5);
    if (tile0 >= my_tile_end) return;

    // Stage this wave's single query (4 heads x 128 dims + meta + w) once into LDS.
    K2ExactRowWaveQ<Q_BITS>& s_qw = s_q_all[wave];
    {
        const size_t qb = static_cast<size_t>(q_u >> 4);
        const int    r  = static_cast<int>(q_u & 15u);
        const int    h  = lane >> 3;
        const int    k  = lane & 7;
        const uint8_t* qb_ptr = qn4 + qb * static_cast<size_t>(kQNibbleLds<Q_BITS>);
        if constexpr (Q_BITS == 8) {
            s_qw.p0[h][k] = k2_ld_u4(qb_ptr + qn_q8_offset(0, h, k, r));
        } else {
            s_qw.p0[h][k] = k2_ld_u4(qb_ptr + qn_q12_p0_offset(0, h, k, r));
            s_qw.p1[h][k] = k2_ld_u2(qb_ptr + qn_q12_p1_offset(0, h, k, r));
        }
        if (lane < kIdxHeads * kIdxNumGroups) {
            const size_t m_idx = static_cast<size_t>(q_u) * (kIdxHeads * kIdxNumGroups) +
                                 static_cast<size_t>(lane);
            s_qw.half_sc[lane] = q_half_sc4[m_idx];
            s_qw.bias[lane]    = q_bias4[m_idx];
        }
        if (lane < kIdxHeads) {
            s_qw.w[lane] = w_scaled[static_cast<size_t>(q_u) * kIdxHeads +
                                    static_cast<size_t>(lane)];
        }
        k2_wave_lds_barrier();
    }

    OpusK2Cand* const cand_row = cands + static_cast<size_t>(q_u) * cand_stride;
    const K2BufRsrc   k_rsrc   = k2_make_buf_rsrc(idx_k_i4);

    const uint32_t full_tiles = cnt >> 5;
    uint32_t tile  = tile0;
    uint32_t ci    = tile * 32u + static_cast<uint32_t>(lane);
    bool     ci_ok = (ci < cnt);
    uint32_t k_abs = ci_ok ? cand_row[ci].key : 0u;
    K2ExactKey72 kt_cur;
    k2_load_key72(kt_cur, k_rsrc, k_abs, ci_ok);

    // Steady-state unbranched full-tile loop: every lane is strictly < cnt, so
    // prefetching kt_next (5 unconditional buffer_loads) overlaps with the
    // 192 sudot8 instructions of kt_cur (LLVM emits s_waitcnt vmcnt(5) instead
    // of draining to vmcnt(0)!). Also prefetch cand_row[tile+2].key 1 step ahead.
    if (tile + wgs_per_q4 < full_tiles) {
        uint32_t n_tile  = tile + wgs_per_q4;
        uint32_t n_ci    = n_tile * 32u + static_cast<uint32_t>(lane);
        uint32_t n_k_abs = cand_row[n_ci].key;
        for (;;) {
            K2ExactKey72 kt_next;
            k2_load_key72_valid(kt_next, k_rsrc, n_k_abs);
            const float score = k2_exact_row_score_key<Q_BITS>(s_qw, kt_cur);
            cand_row[ci].score = score;
            kt_cur  = kt_next;
            tile    = n_tile;
            ci      = n_ci;
            ci_ok   = true;
            const uint32_t nn_tile = n_tile + wgs_per_q4;
            if (nn_tile >= full_tiles) break;
            n_tile  = nn_tile;
            n_ci    = nn_tile * 32u + static_cast<uint32_t>(lane);
            n_k_abs = cand_row[n_ci].key;
        }
    }

    // Epilogue: score final kt_cur, plus at most one partial tail tile (cnt % 32 != 0).
    {
        const float score = k2_exact_row_score_key<Q_BITS>(s_qw, kt_cur);
        if (ci_ok) cand_row[ci].score = score;
        const uint32_t tail_tile = tile + wgs_per_q4;
        if (tail_tile < my_tile_end) {
            const uint32_t t_ci    = tail_tile * 32u + static_cast<uint32_t>(lane);
            const bool     t_ok    = (t_ci < cnt);
            const uint32_t t_k_abs = t_ok ? cand_row[t_ci].key : 0u;
            K2ExactKey72 kt_tail;
            k2_load_key72(kt_tail, k_rsrc, t_k_abs, t_ok);
            const float t_score = k2_exact_row_score_key<Q_BITS>(s_qw, kt_tail);
            if (t_ok) cand_row[t_ci].score = t_score;
        }
    }
}

// Kernel Q3: Stage-2 exact 4-head ReLU Q12 gather-rescore of the Stage-1
//   shortlist (bit-identical to opus_k2_int4_wmma_scan_kernel scores). Mirrors
//   qfold::kernels::qfold_stage2_gather_rescore_kernel but takes a separate
//   caller candidate row stride (params.cand_cap) and skips overflow-marked
//   rows (cand_cnt > budget) so stale slots are never gathered.
template <int Q_BITS>
__global__ __launch_bounds__(128, 4)
void opus_k2_qfold_stage2_gather_rescore_kernel(
    const uint8_t*  __restrict__ qn4,
    const float*    __restrict__ q_half_sc4,
    const int32_t*  __restrict__ q_bias4,
    const float*    __restrict__ w_scaled,
    const uint8_t*  __restrict__ idx_k_i4,
    const uint32_t* __restrict__ cand_cnt,
    int             M,
    uint32_t        cand_stride,
    uint32_t        cand_budget,
    uint32_t        tiles_per_q,
    uint32_t        wgs_per_qb,
    OpusK2Cand*     __restrict__ cands)
{
    static_assert(qfk::kExactBlockLds<Q_BITS> == kQBlockLds<Q_BITS>, "Q4 LDS layout mismatch");
    __shared__ __align__(16) uint8_t s_q4[kQBlockLds<Q_BITS>];

    const uint32_t gid   = static_cast<uint32_t>(blockIdx.x);
    const int      tid   = static_cast<int>(threadIdx.x);
    const int      lane  = tid & 31;
    const int      wave  = tid >> 5;
    const int      row   = lane & 15;
    const int      hi16  = lane >> 4;
    const uint32_t qb    = gid / wgs_per_qb;
    const uint32_t tile0 = gid % wgs_per_qb;

    // Block-uniform scan: find max valid candidate count across the 16 queries of qb.
    uint32_t max_cnt = 0u;
    {
        const int base_q = static_cast<int>(qb) * kQBlockRows;
        #pragma unroll
        for (int r = 0; r < kQBlockRows; ++r) {
            const int qi = base_q + r;
            if (qi >= M) break;
            const uint32_t c = cand_cnt[qi];
            if (c <= cand_budget && c <= cand_stride && c > max_cnt) {
                max_cnt = c;
            }
        }
    }
    const uint32_t block_tile_end = min(tiles_per_q, (max_cnt + 63u) >> 6);
    if (tile0 >= block_tile_end) return;

    // Coalesced raw_buffer_load_b128 load of the 14.25 KiB exact 4-head query block (ONCE per CTA!).
    k2_load_qb_to_lds_128<Q_BITS>(qn4, q_half_sc4, q_bias4, w_scaled, M, qb, tid, s_q4);
    __syncthreads();

    const int q_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool q_valid = (q_i < M);
    const uint32_t q_u = q_valid ? static_cast<uint32_t>(q_i) : 0u;
    const uint32_t cnt = q_valid ? cand_cnt[q_u] : 0u;
    const bool row_ok = q_valid && (cnt <= cand_budget) && (cnt <= cand_stride);
    const uint32_t wave_max_cnt = k2_wave_max_u32(row_ok ? cnt : 0u);
    const uint32_t wave_off = static_cast<uint32_t>(wave) * 16u;
    const uint32_t wave_tile_end = (wave_max_cnt > wave_off)
        ? min(block_tile_end, (wave_max_cnt - wave_off + 63u) >> 6)
        : 0u;
    if (tile0 >= wave_tile_end) return;

    OpusK2Cand* const cand_row = cands + static_cast<size_t>(q_u) * cand_stride;
    const qfk::QFBufRsrc k_rsrc = qfk::qf_make_buf_rsrc(idx_k_i4);

    // 1-tile double-buffered prefetch overlaps 72 B random gather loads with 24 iu4 WMMAs.
    uint32_t tile = tile0;
    uint32_t slot_base = (tile * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave)) * 16u;
    bool row_active = row_ok && (slot_base < cnt);
    uint32_t ci = slot_base + static_cast<uint32_t>(row);
    bool ci_ok = row_active && (ci < cnt);
    uint32_t k_abs = ci_ok ? cand_row[ci].key : 0u;
    qfk::QFKeyTile kt_cur;
    qfk::qf_load_key_tile(kt_cur, k_rsrc, k_rsrc, k_abs, ci_ok, false);

    for (; tile < wave_tile_end; tile += wgs_per_qb) {
        const uint32_t next_tile = tile + wgs_per_qb;
        qfk::QFKeyTile kt_next;
        if (next_tile < wave_tile_end) {
            const uint32_t n_slot_base =
                (next_tile * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave)) * 16u;
            const bool n_row_active = row_ok && (n_slot_base < cnt);
            const uint32_t n_ci = n_slot_base + static_cast<uint32_t>(row);
            const bool n_ci_ok = n_row_active && (n_ci < cnt);
            const uint32_t n_k_abs = n_ci_ok ? cand_row[n_ci].key : 0u;
            qfk::qf_load_key_tile(kt_next, k_rsrc, k_rsrc, n_k_abs, n_ci_ok, false);
        }

        float ex[8];
        qfk::qf_wmma_exact_tile<Q_BITS>(s_q4, kt_cur, row, hi16, ex);

        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const uint32_t cj = slot_base + static_cast<uint32_t>((v << 1) | hi16);
            if (row_active && cj < cnt) cand_row[cj].score = ex[v];
        }

        kt_cur = kt_next;
        slot_base = (next_tile * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave)) * 16u;
        row_active = row_ok && (slot_base < cnt);
    }
}

// ============================================================================
// Kernel 3: opus_k2_int4_wmma_scan_kernel<Q_BITS, CAUSAL, EMIT_DENSE>
//   Grid:  (n_qblocks * wgs_per_qb, 1, 1)
//   Block: (128, 1, 1) -> 4 Wave32s sharing 16 queries x 4 heads in LDS!
//     - Q_BITS=8  -> 10,496 B LDS (+4 KiB candidate staging when !EMIT_DENSE = 14,592 B -> 8 CTAs/WGP)
//     - Q_BITS=12 -> 14,592 B LDS (+4 KiB candidate staging when !EMIT_DENSE = 18,688 B -> 6 CTAs/WGP)
//     - Each Wave32 processes a disjoint key slab with ZERO barriers in loop!
//     - 1-tile key prefetch (t+1) overlaps global key loads with WMMA scoring.
//     - Keys streamed zero-copy directly from 72 B/tok idx_k_cache_bytes via
//       8-byte aligned uint2 loads (safe since 72 % 8 == 0, 72 % 16 == 8).
//     - Candidate filter: strict `score > tau` plus the lowest-index ties
//       (score == tau) inside the first topk keys of [key_base, key_end):
//       deterministic (score DESC, idx ASC) top-K preselection with ZERO
//       atomics on the tie path.
// ============================================================================
// Wave-82 WP#18 M18-6: opt-in descending LPT query-block dispatch for causal Opus-K2 kernels.
// Default 0 = ascending legacy. When 1 and CAUSAL, dispatches longest causal blocks first so short
// blocks fill the final wave (~91.4% -> ~99.2% WGP utilization, 100% bit-exact).
bool opus_k2_lpt_desc_env_cached() noexcept {
    static const bool enabled =
        opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_LPT_DESC"), false);
    return enabled;
}

// Wave-98: Opt-in RDNA3 gfx1100 slc+dlc (aux=6) MALL bypass on 1-touch IdxK loads.
// Strictly default OFF (NEFON_W96_MALL_COLOR_OPT=0) so default kernels stay bit-identical.
bool opus_k2_w96_mall_color_opt_enabled() noexcept {
    static const bool enabled =
        opus_k2_parse_bool_str(std::getenv("NEFON_W96_MALL_COLOR_OPT"), false);
    return enabled;
}

__host__ __device__ __forceinline__ uint32_t opus_k2_map_lpt_idx(
    uint32_t idx, uint32_t count, bool lpt_desc) noexcept
{
    return (lpt_desc && count > 1u && idx < count) ? (count - 1u - idx) : idx;
}

template <int Q_BITS>
constexpr int k2_lds_bytes() {
    return kQBlockLds<Q_BITS>;
}

template <int Q_BITS, bool CAUSAL, bool EMIT_DENSE, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(128, EMIT_DENSE ? 8 : ((Q_BITS == 8) ? 8 : 6))
void opus_k2_int4_wmma_scan_kernel(
    const uint8_t*  __restrict__ qn_base,
    const float*    __restrict__ q_half_sc_base,
    const int32_t*  __restrict__ q_bias_base,
    const float*    __restrict__ w_copy,
    const float*    __restrict__ tau_in,
    const uint32_t* __restrict__ vis_in,
    const uint8_t*  __restrict__ idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    uint32_t        tiles_per_wave,
    uint32_t        wgs_per_qb,
    float           tau_margin,
    OpusK2Cand*     __restrict__ out_cands,
    uint32_t*       __restrict__ cand_cnt,
    uint32_t*       __restrict__ overflow_flag,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    float*          __restrict__ dense_scores,
    size_t          score_stride,
    bool            lpt_desc = false)
{
    __shared__ __align__(16) uint8_t s_q[k2_lds_bytes<Q_BITS>()];
    // Per-lane candidate staging (4 KiB): drops Q8 LDS to 14,592 B (8 CTAs/WGP) and Q12 to 18,688 B (6 CTAs/WGP).
    // Wave-uniform mid-tile flush handles tiles producing >4 candidates per lane cleanly.
    constexpr uint32_t kStage = 4u;
    __shared__ OpusK2Cand s_stage[EMIT_DENSE ? 1 : (kBlockThreads * static_cast<int>(kStage))];

    const uint32_t gid  = static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;

    const uint32_t n_qblocks = static_cast<uint32_t>(gridDim.x) / wgs_per_qb;
    const uint32_t qb    = CAUSAL ? opus_k2_map_lpt_idx(gid / wgs_per_qb, n_qblocks, lpt_desc) : (gid / wgs_per_qb);
    const uint32_t wg_sl = gid % wgs_per_qb;
    const uint32_t sl    = wg_sl * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave);

    // 1. Cooperative load of 16 queries x 4 heads into LDS (8 KiB for Q8, 12 KiB for Q12).
    k2_load_qb_to_lds_128<Q_BITS>(qn_base, q_half_sc_base, q_bias_base, w_copy, M, qb, tid, s_q);
    __syncthreads();

    const uint32_t n_tiles = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                             static_cast<uint32_t>(kKeyTileRows);
    const uint32_t t0 = sl * tiles_per_wave;
    const uint32_t t1_raw = t0 + tiles_per_wave;
    const uint32_t t1 = (t1_raw < n_tiles) ? t1_raw : n_tiles;
    if (t0 >= t1) return;

    const int q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool q_active = (q_global_i < M);
    const uint32_t q_global = static_cast<uint32_t>(q_global_i);

    // Causal early-exit for entire upper-triangle slab.
    const uint32_t vq = CAUSAL
        ? (q_active
            ? ((vis_in != nullptr) ? vis_in[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : 0u)
        : 0xFFFFFFFFu;
    if constexpr (CAUSAL) {
        if (__builtin_amdgcn_ballot_w32((key_base + t0 * 16u) < vq) == 0u) {
            return;
        }
    }

    const float raw_tq = (q_active && tau_in != nullptr) ? tau_in[q_global] : -FLT_MAX;
    const float tq = (raw_tq == -FLT_MAX || tau_margin == 0.0f) ? raw_tq : (raw_tq - tau_margin);
    const uint32_t key_end_abs = key_base + n_keys;
    // Ties (score == tq) are admitted only inside the first topk keys of the scanned range
    // (see kernel header): tie rank(k) <= k - key_base < topk for every such key.
    const uint32_t tie_win_end = key_base + topk_u;
    uint32_t staged = 0u;

    // Must be entered by the full wave (callers gate on a ballot). Lanes l and l+16 share one reservation.
    auto flush_stage = [&]() {
        const uint32_t peer_n = static_cast<uint32_t>(__shfl_xor(static_cast<int>(staged), 16, 32));
        const uint32_t pair_n = staged + peer_n;
        uint32_t base_at = 0u;
        if (hi16 == 0 && pair_n != 0u) {
            base_at = atomicAdd(cand_cnt + q_global, pair_n);
            if (pair_n > cand_cap || base_at > cand_cap - pair_n) {
                atomicExch(overflow_flag, 1u);
            }
        }
        const uint32_t peer_base = static_cast<uint32_t>(__shfl_xor(static_cast<int>(base_at), 16, 32));
        const uint32_t at0 = (hi16 == 0) ? base_at : (peer_base + peer_n);
        OpusK2Cand* q_out = out_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);
        for (uint32_t i = 0u; i < staged; ++i) {
            if (at0 + i < cand_cap) q_out[at0 + i] = s_stage[static_cast<uint32_t>(tid) + i * kBlockThreads];
        }
        staged = 0u;
    };

    // 2. Main key-slab loop with SGPR raw_buffer_load + 2x ping-pong key-tile prefetch (kt0/kt1):
    //    - 0 v_mad_u64_u32 / 0 64-bit key ptr math (32-bit byte offset strides by 1152/2304 B)
    //    - 0 inter-tile v_mov register copies & 0 interior zero-init v_movs!
    constexpr uint32_t kTileBytes  = static_cast<uint32_t>(kKeyTileRows) * static_cast<uint32_t>(kIdxKRowBytesI4); // 1152 B
    constexpr uint32_t k2TileBytes = kTileBytes * 2u;                                                                // 2304 B
    const K2BufRsrc k_rsrc = k2_make_buf_rsrc(idx_k_i4);

    auto emit_or_stage = [&](uint32_t cur_tile_abs, const float (&sum)[8]) {
        if constexpr (EMIT_DENSE) {
            if (q_active) {
                float* dst_row = dense_scores + static_cast<size_t>(q_global) * score_stride;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const uint32_t key_abs = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    if (key_abs < key_end_abs && (!CAUSAL || key_abs < vq)) {
                        dst_row[key_abs - key_base] = sum[v];
                    }
                }
            }
        } else {
            uint32_t mask_gt = 0u;
            uint32_t mask_eq_keep = 0u;
            if (q_active) {
                const bool tile_in_tie_win = cur_tile_abs < tie_win_end;
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const uint32_t key_abs = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    if (key_abs < key_end_abs && (!CAUSAL || key_abs < vq)) {
                        const float sv = sum[v];
                        if (sv > tq) {
                            mask_gt |= (1u << v);
                        } else if (tile_in_tie_win && key_abs < tie_win_end && sv == tq) {
                            mask_eq_keep |= (1u << v);
                        }
                    }
                }
            }
            uint32_t mask = mask_gt | mask_eq_keep;
            while (k2_ballot_nonzero(mask)) {
                if (k2_ballot_nonzero((staged == kStage) ? 1u : 0u)) flush_stage();
                while (mask != 0u && staged < kStage) {
                    const int v = __ffs(static_cast<int>(mask)) - 1;
                    mask &= mask - 1u;
                    OpusK2Cand e;
                    e.key   = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    e.score = sum[v];
                    s_stage[static_cast<uint32_t>(tid) + staged * kBlockThreads] = e;
                    ++staged;
                }
            }
        }
    };

    uint32_t tile_abs = key_base + (t0 << 4);
    uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
    uint32_t k_off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
    bool tile_any = true;
    if constexpr (CAUSAL) {
        tile_any = (__builtin_amdgcn_ballot_w32(tile_abs < vq) != 0u);
    }
    K2KeyTile kt0;
    if (tile_any) {
        k2_load_key_tile_rsrc<W96_MALL_COLOR_OPT>(kt0, k_rsrc, k_off, k_abs < key_end_abs);
    }
    for (uint32_t t = t0; t < t1 && tile_any; t += 2u) {
        const uint32_t t_b = t + 1u;
        const uint32_t abs_b = tile_abs + 16u;
        bool any_b = (t_b < t1);
        if constexpr (CAUSAL) {
            if (any_b) any_b = (__builtin_amdgcn_ballot_w32(abs_b < vq) != 0u);
        }
        K2KeyTile kt1;
        if (any_b) {
            k2_load_key_tile_rsrc<W96_MALL_COLOR_OPT>(kt1, k_rsrc, k_off + kTileBytes, (k_abs + 16u) < key_end_abs);
        }

        float sum[8];
        k2_wmma_score_tile_loaded<Q_BITS>(s_q, kt0, row, hi16, sum);
        emit_or_stage(tile_abs, sum);
        if (!any_b) break;

        const uint32_t t_c = t + 2u;
        const uint32_t abs_c = tile_abs + 32u;
        bool any_c = (t_c < t1);
        if constexpr (CAUSAL) {
            if (any_c) any_c = (__builtin_amdgcn_ballot_w32(abs_c < vq) != 0u);
        }
        if (any_c) {
            k2_load_key_tile_rsrc<W96_MALL_COLOR_OPT>(kt0, k_rsrc, k_off + k2TileBytes, (k_abs + 32u) < key_end_abs);
        }

        k2_wmma_score_tile_loaded<Q_BITS>(s_q, kt1, row, hi16, sum);
        emit_or_stage(abs_b, sum);

        tile_abs = abs_c;
        k_abs += 32u;
        k_off += k2TileBytes;
        tile_any = any_c;
    }
    if constexpr (!EMIT_DENSE) {
        if (k2_ballot_nonzero(staged)) flush_stage();
    }
}

// ============================================================================
// Kernel 3b (Fused Certified 0-FN Two-Stage Q12 — SINGLE KERNEL!):
//   opus_k2_twostage_q8_scan_kernel<CAUSAL>
//   Grid:  (n_qblocks * wgs_per_qb, 1, 1)
//   Block: (128, 1, 1) -> 15,108 B LDS -> 8 CTAs/WGP (vs 6 CTAs/WGP for Q12!)
//   1. Runs balanced signed Q_BITS=8 WMMA (64 WMMAs/tile, -33% vs Q12) with the
//      exact per-(query,group) x per-(key,group) L2 Cauchy-Schwarz bound (0-FN,
//      ~17-25x tighter than W24-3 L1 on kurtotic/outlier WHT-128 keys).
//   2. Immediately rescores ONLY surviving (q, k) pairs inline at exact Q_BITS=12
//      from L1-hot qn12 + k_rsrc (0 extra HBM reads, 0 Stage-2 kernel launch,
//      0 done_keep_cnt atomics, 0 candidate-buffer inflation vs Q12 single-stage,
//      0-ULP bit-identical to opus_k2_int4_wmma_scan_kernel<12, CAUSAL, false>).
//   3. Any query row with extreme/non-finite scale, weight, or raw_tq==-FLT_MAX
//      stamps cand_cnt[q] >= cand_cap+1 & *overflow_flag=1 for exact Q12 rescue.
// ============================================================================
// W46-RSC-PACK: opt-in runtime switch for wave-compacted cross-tile Q12 rescore (default OFF:
// legacy per-lane rescore is faster on gfx1100 by 3.5s @ 131K / 0.86s @ 138K).
bool opus_k2_rsc_pack_env_cached() noexcept {
    static const bool enabled =
        opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_RSC_PACK"), false);
    return enabled;
}

template <bool CAUSAL, bool RSC_PACK = false>
__global__ __launch_bounds__(128, 8)
void opus_k2_twostage_q8_scan_kernel(
    const uint8_t*  __restrict__ qn12_base,
    const float*    __restrict__ q_half_sc12_base,
    const int32_t*  __restrict__ q_bias12_base,
    const float*    __restrict__ w_copy,
    const float*    __restrict__ tau_in,
    const uint32_t* __restrict__ vis_in,
    const uint8_t*  __restrict__ idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    uint32_t        tiles_per_wave,
    uint32_t        wgs_per_qb,
    float           tau_margin,
    OpusK2Cand*     __restrict__ out_cands,
    uint32_t*       __restrict__ cand_cnt,
    uint32_t*       __restrict__ overflow_flag,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    bool            lpt_desc = false)
{
    __shared__ __align__(16) uint8_t s_q[kTwoStageQ8Lds];
    constexpr uint32_t kStage = 4u;
    constexpr uint32_t kRscCap = 32u;
    // In RSC_PACK mode we replace the 4 KiB s_stage buffer with a disjoint wave-private
    // 32-slot rescore queue + per-wave tq table (11,908 B total <= 12,288 B, -3.2 KiB LDS!).
    __shared__ OpusK2Cand s_stage[RSC_PACK ? 1 : (kBlockThreads * static_cast<int>(kStage))];
    __shared__ uint32_t   s_rsc_key[RSC_PACK ? kWavesPerWg : 1][RSC_PACK ? kRscCap : 1];
    __shared__ uint8_t    s_rsc_row[RSC_PACK ? kWavesPerWg : 1][RSC_PACK ? kRscCap : 1];
    __shared__ float      s_tq[RSC_PACK ? kWavesPerWg : 1][RSC_PACK ? kQBlockRows : 1];
    __shared__ uint32_t   s_bad_q_mask;

    const uint32_t gid  = static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;

    const uint32_t n_qblocks = static_cast<uint32_t>(gridDim.x) / wgs_per_qb;
    const uint32_t qb    = CAUSAL ? opus_k2_map_lpt_idx(gid / wgs_per_qb, n_qblocks, lpt_desc) : (gid / wgs_per_qb);
    const uint32_t wg_sl = gid % wgs_per_qb;
    const uint32_t sl    = wg_sl * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave);

    // 1. Unpack Q12 -> balanced Q8 + per-(q,g) L2 Cauchy-Schwarz error coeffs into LDS (8 CTAs/WGP).
    k2_load_qb12_as_q8_err_to_lds_128(
        qn12_base, q_half_sc12_base, w_copy, M, qb, tid, s_q, &s_bad_q_mask);
    __syncthreads();

    const uint32_t n_tiles = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                             static_cast<uint32_t>(kKeyTileRows);
    const uint32_t t0 = sl * tiles_per_wave;
    const uint32_t t1_raw = t0 + tiles_per_wave;
    const uint32_t t1 = (t1_raw < n_tiles) ? t1_raw : n_tiles;
    if (t0 >= t1) return;

    const int q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool q_active = (q_global_i < M);
    const uint32_t q_global = static_cast<uint32_t>(q_global_i);

    const uint32_t vq = CAUSAL
        ? (q_active
            ? ((vis_in != nullptr) ? vis_in[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : 0u)
        : 0xFFFFFFFFu;
    if constexpr (CAUSAL) {
        if (__builtin_amdgcn_ballot_w32((key_base + t0 * 16u) < vq) == 0u) {
            return;
        }
    }

    const float raw_tq = (q_active && tau_in != nullptr) ? tau_in[q_global] : -FLT_MAX;
    const float tq = (raw_tq == -FLT_MAX || tau_margin == 0.0f) ? raw_tq : (raw_tq - tau_margin);
    const bool row_bad_q = q_active && ((((s_bad_q_mask >> row) & 1u) != 0u) ||
                                        !isfinite(raw_tq) || (raw_tq == -FLT_MAX) || !isfinite(tq));
    bool row_ov = row_bad_q;
    if (row_bad_q && hi16 == 0) {
        if (cand_cap < 0xFFFFFFFEu) {
            atomicMax(cand_cnt + q_global, cand_cap + 1u);
        } else {
            atomicExch(cand_cnt + q_global, cand_cap);
        }
        atomicExch(overflow_flag, 1u);
    }
    if (k2_ballot_nonzero((q_active && !row_ov) ? 1u : 0u) == 0u) {
        return;
    }

    uint32_t wave_ov_mask = 0u;
    if constexpr (RSC_PACK) {
        if (hi16 == 0) s_tq[wave][row] = tq;
        wave_ov_mask = __builtin_amdgcn_ballot_w32((hi16 == 0) && (!q_active || row_bad_q)) & 0xFFFFu;
#if NEFON_OPUS_K2_RDNA3_WMMA
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
#endif
        asm volatile("" ::: "memory");
    }

    const uint32_t key_end_abs = key_base + n_keys;
    const uint32_t tie_win_end = key_base + topk_u;
    const float*   s_w         = reinterpret_cast<const float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes);
    const K2BufRsrc qn12_rsrc  = k2_make_buf_rsrc(qn12_base);
    const K2BufRsrc qhs12_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc12_base));
    const K2BufRsrc qb12_rsrc  = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_bias12_base));
    const K2BufRsrc k_rsrc     = k2_make_buf_rsrc(idx_k_i4);
    uint32_t staged = 0u;
    uint32_t rsc_n  = 0u;

    auto flush_rsc = [&](uint32_t n) {
        if constexpr (RSC_PACK) {
            if (n == 0u) return;
#if NEFON_OPUS_K2_RDNA3_WMMA
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
#endif
            asm volatile("" ::: "memory");
            bool keep = false;
            uint32_t row_s = 0u;
            uint32_t key_abs_s = 0u;
            float sv12 = 0.0f;
            if (static_cast<uint32_t>(lane) < n) {
                row_s = static_cast<uint32_t>(s_rsc_row[wave][lane]);
                if (((wave_ov_mask >> row_s) & 1u) == 0u) {
                    key_abs_s = s_rsc_key[wave][lane];
                    const uint32_t q_g_s = qb * kQBlockRows + row_s;
                    sv12 = k2_rescore_one_q12_l1(
                        qn12_rsrc, qhs12_rsrc, qb12_rsrc, s_w, k_rsrc,
                        qb, q_g_s, static_cast<int>(row_s), key_abs_s);
                    const float tq_s = s_tq[wave][row_s];
                    keep = (sv12 > tq_s) || (key_abs_s < tie_win_end && sv12 == tq_s);
                }
            }
            // Coalesce atomicAdd per distinct target row across all 32 lanes (0-ULP scores,
            // exact overflow semantics matching legacy flush_stage).
            uint32_t need_emit = __builtin_amdgcn_ballot_w32(keep);
            while (need_emit != 0u) {
                const int lead_lane = __ffs(static_cast<int>(need_emit)) - 1;
                const uint32_t target_row = static_cast<uint32_t>(__shfl(static_cast<int>(row_s), lead_lane, 32));
                const uint32_t same_mask = __builtin_amdgcn_ballot_w32(keep && (row_s == target_row));
                need_emit &= ~same_mask;
                const uint32_t grp_n = static_cast<uint32_t>(__popc(same_mask));
                uint32_t ov_now = (wave_ov_mask >> target_row) & 1u;
                uint32_t base_at = 0u;
                const uint32_t q_g = qb * kQBlockRows + target_row;
                if (lane == lead_lane && ov_now == 0u) {
                    base_at = atomicAdd(cand_cnt + q_g, grp_n);
                    if (grp_n > cand_cap || base_at > cand_cap - grp_n) {
                        atomicExch(overflow_flag, 1u);
                        ov_now = 1u;
                    }
                }
                base_at = static_cast<uint32_t>(__shfl(static_cast<int>(base_at), lead_lane, 32));
                ov_now  = static_cast<uint32_t>(__shfl(static_cast<int>(ov_now),  lead_lane, 32));
                if (ov_now != 0u) {
                    wave_ov_mask |= (1u << target_row);
                } else if (keep && (row_s == target_row)) {
                    const uint32_t my_off = static_cast<uint32_t>(
                        __popc(same_mask & ((1u << static_cast<uint32_t>(lane)) - 1u)));
                    const uint32_t at = base_at + my_off;
                    if (at < cand_cap) {
                        out_cands[static_cast<size_t>(q_g) * static_cast<size_t>(cand_cap) + at] =
                            OpusK2Cand{key_abs_s, sv12};
                    }
                }
            }
            row_ov = (((wave_ov_mask >> row) & 1u) != 0u);
#if NEFON_OPUS_K2_RDNA3_WMMA
            __builtin_amdgcn_wave_barrier();
#endif
            asm volatile("" ::: "memory");
        }
    };

    auto flush_stage = [&]() {
        if constexpr (!RSC_PACK) {
            const uint32_t peer_n = static_cast<uint32_t>(__shfl_xor(static_cast<int>(staged), 16, 32));
            const uint32_t pair_n = staged + peer_n;
            uint32_t base_at = 0u;
            uint32_t ov_now = 0u;
            if (hi16 == 0 && pair_n != 0u) {
                if (!row_ov) {
                    base_at = atomicAdd(cand_cnt + q_global, pair_n);
                    if (pair_n > cand_cap || base_at > cand_cap - pair_n) {
                        atomicExch(overflow_flag, 1u);
                        ov_now = 1u;
                    }
                } else {
                    ov_now = 1u;
                }
            }
            const uint32_t peer_base = static_cast<uint32_t>(__shfl_xor(static_cast<int>(base_at), 16, 32));
            const uint32_t peer_ov   = static_cast<uint32_t>(__shfl_xor(static_cast<int>(ov_now), 16, 32));
            if ((ov_now | peer_ov) != 0u) {
                row_ov = true;
            }
            if (!row_ov) {
                const uint32_t at0 = (hi16 == 0) ? base_at : (peer_base + peer_n);
                OpusK2Cand* q_out = out_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);
                for (uint32_t i = 0u; i < staged; ++i) {
                    if (at0 + i < cand_cap) q_out[at0 + i] = s_stage[static_cast<uint32_t>(tid) + i * kBlockThreads];
                }
            }
            staged = 0u;
        }
    };

    constexpr uint32_t kTileBytes  = static_cast<uint32_t>(kKeyTileRows) * static_cast<uint32_t>(kIdxKRowBytesI4);
    constexpr uint32_t k2TileBytes = kTileBytes * 2u;

    auto stage_tile = [&](uint32_t cur_tile_abs, float (&sum)[8], uint32_t bad_ballot, uint32_t nan_mask) {
        const bool tile_in_tie_win = cur_tile_abs < tie_win_end;
        uint32_t cand_mask = 0u;
        if (q_active && !row_ov) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t src_l = static_cast<uint32_t>((v << 1) | hi16);
                const uint32_t key_abs = cur_tile_abs + src_l;
                if (key_abs < key_end_abs && (!CAUSAL || key_abs < vq)) {
                    const float sv = sum[v];
                    const bool sc_bad = ((bad_ballot >> src_l) & 1u) != 0u;
                    if (sc_bad || (((nan_mask >> v) & 1u) != 0u) || sv > tq ||
                        (tile_in_tie_win && key_abs < tie_win_end && sv == tq)) {
                        cand_mask |= (1u << v);
                    }
                }
            }
        }
        if constexpr (RSC_PACK) {
            // Wave-compact survivors into s_rsc_{key,row}[wave][0..31] and flush-rescore
            // across all 32 lanes simultaneously (E[max_lane] -> n_surv / 32).
            const uint32_t lane_cnt = static_cast<uint32_t>(__popc(cand_mask));
            uint32_t pfx = lane_cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = static_cast<uint32_t>(__shfl_up(static_cast<int>(pfx), off, 32));
                if (lane >= off) pfx += n;
            }
            const uint32_t total_new = static_cast<uint32_t>(__shfl(static_cast<int>(pfx), 31, 32));
            if (total_new != 0u) {
                const uint32_t my_base = pfx - lane_cnt;
                uint32_t rest = cand_mask;
                uint32_t cur_idx = my_base;
                uint32_t written = 0u;
                while (written < total_new) {
                    const uint32_t space = kRscCap - rsc_n;
                    const uint32_t rem = total_new - written;
                    const uint32_t take = (rem < space) ? rem : space;
                    const uint32_t end_idx = written + take;
                    while (rest != 0u && cur_idx < end_idx) {
                        const int v = __ffs(static_cast<int>(rest)) - 1;
                        rest &= rest - 1u;
                        const uint32_t slot = rsc_n + (cur_idx - written);
                        s_rsc_key[wave][slot] = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                        s_rsc_row[wave][slot] = static_cast<uint8_t>(row);
                        ++cur_idx;
                    }
                    rsc_n += take;
                    written = end_idx;
                    if (rsc_n == kRscCap) {
                        flush_rsc(kRscCap);
                        rsc_n = 0u;
                    }
                }
            }
        } else {
            // Legacy path: rescore only Q8+kL2 survivors inline at exact Q12 (0-ULP bit-identical).
            uint32_t keep_mask = 0u;
            if (k2_ballot_nonzero(cand_mask)) {
                uint32_t rest = cand_mask;
                while (rest != 0u) {
                    const int v = __ffs(static_cast<int>(rest)) - 1;
                    rest &= rest - 1u;
                    const uint32_t key_abs = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    const float sv12 = k2_rescore_one_q12_l1(
                        qn12_rsrc, qhs12_rsrc, qb12_rsrc, s_w, k_rsrc,
                        qb, q_global, row, key_abs);
                    if (sv12 > tq || (tile_in_tie_win && key_abs < tie_win_end && sv12 == tq)) {
                        keep_mask |= (1u << v);
                        sum[v] = sv12;
                    }
                }
            }
            while (k2_ballot_nonzero(keep_mask)) {
                if (k2_ballot_nonzero((staged == kStage) ? 1u : 0u)) flush_stage();
                while (keep_mask != 0u && staged < kStage) {
                    const int v = __ffs(static_cast<int>(keep_mask)) - 1;
                    keep_mask &= keep_mask - 1u;
                    OpusK2Cand e;
                    e.key   = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    e.score = sum[v];
                    s_stage[static_cast<uint32_t>(tid) + staged * kBlockThreads] = e;
                    ++staged;
                }
            }
        }
    };

    uint32_t tile_abs = key_base + (t0 << 4);
    uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
    uint32_t k_off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
    bool tile_any = true;
    if constexpr (CAUSAL) {
        tile_any = (__builtin_amdgcn_ballot_w32(tile_abs < vq) != 0u);
    }
    K2KeyTile kt0;
    if (tile_any) {
        k2_load_key_tile_rsrc(kt0, k_rsrc, k_off, k_abs < key_end_abs);
    }
    for (uint32_t t = t0; t < t1 && tile_any; t += 2u) {
        const uint32_t t_b = t + 1u;
        const uint32_t abs_b = tile_abs + 16u;
        bool any_b = (t_b < t1);
        if constexpr (CAUSAL) {
            if (any_b) any_b = (__builtin_amdgcn_ballot_w32(abs_b < vq) != 0u);
        }
        K2KeyTile kt1;
        if (any_b) {
            k2_load_key_tile_rsrc(kt1, k_rsrc, k_off + kTileBytes, (k_abs + 16u) < key_end_abs);
        }

        float sum[8];
        uint32_t bad_b = 0u;
        uint32_t nan_m = 0u;
        k2_wmma_score_tile_loaded_q8_err(s_q, kt0, row, hi16, sum, bad_b, nan_m);
        stage_tile(tile_abs, sum, bad_b, nan_m);
        if (!any_b || (RSC_PACK ? ((wave_ov_mask & 0xFFFFu) == 0xFFFFu)
                                : (k2_ballot_nonzero((q_active && !row_ov) ? 1u : 0u) == 0u))) break;

        const uint32_t t_c = t + 2u;
        const uint32_t abs_c = tile_abs + 32u;
        bool any_c = (t_c < t1);
        if constexpr (CAUSAL) {
            if (any_c) any_c = (__builtin_amdgcn_ballot_w32(abs_c < vq) != 0u);
        }
        if (any_c) {
            k2_load_key_tile_rsrc(kt0, k_rsrc, k_off + k2TileBytes, (k_abs + 32u) < key_end_abs);
        }

        k2_wmma_score_tile_loaded_q8_err(s_q, kt1, row, hi16, sum, bad_b, nan_m);
        stage_tile(abs_b, sum, bad_b, nan_m);
        if (RSC_PACK ? ((wave_ov_mask & 0xFFFFu) == 0xFFFFu)
                     : (k2_ballot_nonzero((q_active && !row_ov) ? 1u : 0u) == 0u)) break;

        tile_abs = abs_c;
        k_abs += 32u;
        k_off += k2TileBytes;
        tile_any = any_c;
    }
    if constexpr (RSC_PACK) {
        if (rsc_n > 0u && (wave_ov_mask & 0xFFFFu) != 0xFFFFu) flush_rsc(rsc_n);
    } else {
        if (k2_ballot_nonzero(staged)) flush_stage();
    }
}

// W33 fix: cached runtime switch for the W32-6B in-kernel bitonic sort.
// Default OFF (false) keeps the Wave-31B unsorted coalesced output order.
bool opus_k2_sort_topk_env_cached() noexcept {
    static const bool enabled =
        opus_k2_parse_bool_str(std::getenv("NEFON_DSA_SORT_TOPK"), false);
    return enabled;
}

// W32-6B: ascending in-place bitonic sort of out_idx[0..n_sel) using the
// already-dead s_hist[2048] (8,192 B LDS) after Top-K emission. 256 threads,
// 11 outer bitonic stages, padding [n_sel..2048) with INT32_MAX. Callers guard
// topk <= 2048; all threads in the CTA must call.
__device__ __forceinline__ void k2_bitonic_sort_idx_asc_2048(
    int32_t* __restrict__ out_idx, int n_sel, uint32_t* __restrict__ s_buf, int tid)
{
    constexpr int kN = 2048;
    int32_t* s = reinterpret_cast<int32_t*>(s_buf);

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int i = tid + q * 256;
        s[i] = (i < n_sel) ? out_idx[i] : 0x7FFFFFFF;
    }
    __syncthreads();

    for (int k = 2; k <= kN; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int p = tid + q * 256;
                const int t = p & (j - 1);
                const int i = (p ^ t) * 2 + t;
                const int ix = i + j;
                const int32_t a = s[i];
                const int32_t b = s[ix];
                const bool asc = ((i & k) == 0);
                if (asc ? (a > b) : (a < b)) {
                    s[i] = b;
                    s[ix] = a;
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int i = tid + q * 256;
        if (i < n_sel) out_idx[i] = s[i];
    }
}

// ============================================================================
// Kernel 4: opus_k2_select_topk_from_cands_kernel
//   Grid:  (M, 1, 1), Block: (256, 1, 1) -> 1 CTA per query.
//   Exact 11-bit MSB radix + 8/8/5-bit refinement + deterministic ascending
//   key-index tie-breaking purely over cand_cnt[m] candidates (no dense reads!).
// ============================================================================
__global__ __launch_bounds__(256, 4)
void opus_k2_select_topk_from_cands_kernel(
    const OpusK2Cand* __restrict__ d_cands,
    uint32_t*         __restrict__ d_cand_cnt,
    uint32_t*         __restrict__ d_overflow,
    uint32_t          cand_cap,
    int               topk,
    int               past_len,
    int               M,
    int32_t*          __restrict__ d_topk_idx,
    int32_t*          __restrict__ d_topk_counts,
    const uint32_t*   __restrict__ d_vis_limit,
    bool              mark_overflow_rows,
    bool              sort_topk)
{
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int vis_len = (d_vis_limit != nullptr) ? static_cast<int>(d_vis_limit[m]) : (past_len + m + 1);
    if (topk <= 0 || vis_len <= topk) {
        if (tid == 0) d_topk_counts[m] = (topk <= 0) ? 0 : (vis_len > 0 ? vis_len : 0);
        return;
    }

    const uint32_t raw_cnt = d_cand_cnt[m];
    const uint32_t need_u = static_cast<uint32_t>(topk);
    if (raw_cnt > cand_cap || raw_cnt < need_u) {
        if (tid == 0 && d_overflow != nullptr) atomicExch(d_overflow, 1u);
        if (mark_overflow_rows) {
            if (tid == 0) d_cand_cnt[m] = 0xFFFFFFFFu;
            return;
        }
    }

    const uint32_t n = (raw_cnt < cand_cap) ? raw_cnt : cand_cap;
    int32_t* out_idx = d_topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
    const OpusK2Cand* cands = d_cands + static_cast<size_t>(m) * static_cast<size_t>(cand_cap);
    __shared__ uint32_t s_hist[2048];   // radix histogram, then dead scratch for bitonic sort

    if (n == 0u) {
        if (tid == 0) d_topk_counts[m] = 0;
        return;
    }
    if (n <= need_u) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
            out_idx[i] = static_cast<int32_t>(cands[i].key);
        }
        const int n_sel = static_cast<int>(n);
        if (sort_topk && topk <= 2048 && n_sel > 1) {
            __syncthreads();
            k2_bitonic_sort_idx_asc_2048(out_idx, n_sel, s_hist, tid);
        }
        if (tid == 0) d_topk_counts[m] = n_sel;
        return;
    }

    constexpr uint32_t kEqCap = 1024u;
    __shared__ uint32_t s_eq_score[kEqCap];
    __shared__ uint32_t s_eq_key[kEqCap];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_cut_bin;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_exact_ties;
    __shared__ uint32_t s_eq_cnt;
    __shared__ int32_t  s_rem_k;
    __shared__ int32_t  s_out_cnt;
    __shared__ int32_t  s_tie_cnt;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
        const uint32_t sk = k2_f32_to_sortable_u32(cands[i].score);
        atomicAdd(&s_hist[sk >> 21], 1u);
    }
    __syncthreads();

    uint32_t cut_found_bin = 0u;
    uint32_t gt_found_cnt = 0u;
    bool found = false;
    k2_find_cut_bin11_desc(s_hist, s_warp_tot, tid, need_u, cut_found_bin, gt_found_cnt, found);
    if (tid == 0) {
        s_out_cnt = 0;
        s_eq_cnt = 0u;
    }
    if (found) {
        s_cut_bin    = cut_found_bin;
        s_rem_k      = topk - static_cast<int32_t>(gt_found_cnt);
        s_exact_ties = s_hist[cut_found_bin];
    }
    __syncthreads();

    const uint32_t cut11 = s_cut_bin;
    const int32_t  rem11 = s_rem_k;
    const uint32_t tie11 = s_exact_ties;
    const bool use_lds_eq = (rem11 > 0) && (tie11 <= kEqCap);
    __syncthreads();

    for (uint32_t base = 0u; base < n; base += 256u) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const bool valid = (i < n);
        uint32_t ck = 0u;
        uint32_t sk = 0u;
        if (valid) {
            const OpusK2Cand c = cands[i];
            ck = c.key;
            sk = k2_f32_to_sortable_u32(c.score);
        }
        const uint32_t bin = sk >> 21;
        const bool is_gt = valid && (bin > cut11);
        const bool is_eq = use_lds_eq && valid && (bin == cut11);

        const uint32_t m_gt = __ballot(is_gt);
        if (m_gt != 0u) {
            const int w_cnt = __popc(m_gt);
            const int w_rank = __popc(m_gt & ((1u << lane) - 1u));
            int bpos = 0;
            if (lane == 0) bpos = atomicAdd(&s_out_cnt, w_cnt);
            bpos = __shfl(bpos, 0, 32);
            if (is_gt) {
                const int pos = bpos + w_rank;
                if (pos < topk) out_idx[pos] = static_cast<int32_t>(ck);
            }
        }
        if (use_lds_eq) {
            const uint32_t m_eq = __ballot(is_eq);
            if (m_eq != 0u) {
                const uint32_t w_cnt = static_cast<uint32_t>(__popc(m_eq));
                const uint32_t w_rank = static_cast<uint32_t>(__popc(m_eq & ((1u << lane) - 1u)));
                uint32_t bpos = 0u;
                if (lane == 0) bpos = atomicAdd(&s_eq_cnt, w_cnt);
                bpos = static_cast<uint32_t>(__shfl(static_cast<int>(bpos), 0, 32));
                if (is_eq) {
                    const uint32_t ep = bpos + w_rank;
                    if (ep < kEqCap) {
                        s_eq_score[ep] = sk;
                        s_eq_key[ep]   = ck;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (rem11 <= 0) {
        const int n_sel = topk;
        if (sort_topk && topk <= 2048 && n_sel > 1) {
            k2_bitonic_sort_idx_asc_2048(out_idx, n_sel, s_hist, tid);
        }
        if (tid == 0) d_topk_counts[m] = topk;
        return;
    }

    const uint32_t eq_cnt = (s_eq_cnt < kEqCap) ? s_eq_cnt : kEqCap;
    if (tid == 0) {
        s_prefix = cut11 << 21;
        s_mask   = 0xFFE00000u;
    }
    __syncthreads();

    const int      shifts[3]    = {13, 5, 0};
    const uint32_t bin_masks[3] = {0xFFu, 0xFFu, 0x1Fu};
    const int      max_bins[3]  = {255, 255, 31};

    for (int pass = 0; pass < 3; ++pass) {
        const int32_t rem_cur = s_rem_k;
        if (rem_cur <= 0) break;
        const int shift = shifts[pass];
        const uint32_t bmask = bin_masks[pass];
        const int max_b = max_bins[pass];

        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_mask   = s_mask;
        if (use_lds_eq) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 256u) {
                const uint32_t sk = s_eq_score[i];
                if ((sk & cur_mask) == cur_prefix) {
                    atomicAdd(&s_hist[(sk >> shift) & bmask], 1u);
                }
            }
        } else {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
                const uint32_t sk = k2_f32_to_sortable_u32(cands[i].score);
                if ((sk & cur_mask) == cur_prefix) {
                    atomicAdd(&s_hist[(sk >> shift) & bmask], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int cut = 0;
            for (int b = max_b; b >= 0; --b) {
                if (static_cast<int32_t>(acc + s_hist[b]) >= rem_cur) {
                    cut = b;
                    break;
                }
                acc += s_hist[b];
            }
            s_cut_bin = static_cast<uint32_t>(cut);
            s_rem_k   = rem_cur - static_cast<int32_t>(acc);
            if (pass == 2) s_exact_ties = s_hist[cut];
        }
        __syncthreads();

        const int cut_b = static_cast<int>(s_cut_bin);
        if (cut_b < max_b) {
            if (use_lds_eq) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 256u) {
                    const uint32_t sk = s_eq_score[i];
                    if ((sk & cur_mask) == cur_prefix && static_cast<int>((sk >> shift) & bmask) > cut_b) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = static_cast<int32_t>(s_eq_key[i]);
                    }
                }
            } else {
                for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
                    const OpusK2Cand c = cands[i];
                    const uint32_t sk = k2_f32_to_sortable_u32(c.score);
                    if ((sk & cur_mask) == cur_prefix && static_cast<int>((sk >> shift) & bmask) > cut_b) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = static_cast<int32_t>(c.key);
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            s_prefix = cur_prefix | (static_cast<uint32_t>(cut_b) << shift);
            s_mask   = cur_mask | (bmask << shift);
        }
        __syncthreads();
    }

    const int32_t  out0       = s_out_cnt;
    const uint32_t target_key = s_prefix;
    const uint32_t ties0      = s_exact_ties;
    __syncthreads();

    if (out0 < topk) {
        const int32_t need = topk - out0;
        if (ties0 <= static_cast<uint32_t>(need)) {
            if (use_lds_eq) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 256u) {
                    if (s_eq_score[i] == target_key) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = static_cast<int32_t>(s_eq_key[i]);
                    }
                }
            } else {
                for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
                    const OpusK2Cand c = cands[i];
                    if (k2_f32_to_sortable_u32(c.score) == target_key) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = static_cast<int32_t>(c.key);
                    }
                }
            }
            __syncthreads();
        } else if (use_lds_eq) {
            if (tid == 0) s_tie_cnt = 0;
            __syncthreads();
            uint32_t* s_tie_keys = s_hist;
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 256u) {
                if (s_eq_score[i] == target_key) {
                    const int pos = atomicAdd(&s_tie_cnt, 1);
                    if (pos < static_cast<int>(kEqCap)) s_tie_keys[pos] = s_eq_key[i];
                }
            }
            __syncthreads();
            const int n_tie = min(s_tie_cnt, static_cast<int>(kEqCap));
            for (int t = tid; t < n_tie; t += 256) {
                const uint32_t kj = s_tie_keys[t];
                int rank = 0;
                for (int u = 0; u < n_tie; ++u) rank += (s_tie_keys[u] < kj) ? 1 : 0;
                if (rank < need) out_idx[out0 + rank] = static_cast<int32_t>(kj);
            }
            __syncthreads();
            if (tid == 0) s_out_cnt = min(topk, out0 + n_tie);
            __syncthreads();
        } else {
            // Deterministic O(n) 4-pass 8-bit MSB->LSB ascending radix on candidate key index.
            if (tid == 0) {
                s_prefix = 0u;
                s_mask   = 0u;
                s_rem_k  = need;
            }
            __syncthreads();
            for (int kp = 0; kp < 4; ++kp) {
                const int32_t rem_k = s_rem_k;
                if (rem_k <= 0) break;
                const int sh = 24 - kp * 8;
                s_hist[tid] = 0u;
                __syncthreads();
                const uint32_t kpfx = s_prefix;
                const uint32_t kmsk = s_mask;
                for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
                    const OpusK2Cand c = cands[i];
                    if (k2_f32_to_sortable_u32(c.score) == target_key && (c.key & kmsk) == kpfx) {
                        atomicAdd(&s_hist[(c.key >> sh) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t acc = 0u;
                    int cut = 255;
                    for (int b = 0; b < 256; ++b) {
                        if (static_cast<int32_t>(acc + s_hist[b]) >= rem_k) {
                            cut = b;
                            break;
                        }
                        acc += s_hist[b];
                    }
                    s_cut_bin = static_cast<uint32_t>(cut);
                    s_rem_k   = rem_k - static_cast<int32_t>(acc);
                }
                __syncthreads();
                const uint32_t cut_b = s_cut_bin;
                for (uint32_t i = static_cast<uint32_t>(tid); i < n; i += 256u) {
                    const OpusK2Cand c = cands[i];
                    if (k2_f32_to_sortable_u32(c.score) == target_key && (c.key & kmsk) == kpfx) {
                        const uint32_t kb = (c.key >> sh) & 0xFFu;
                        if (kb < cut_b || (kp == 3 && kb == cut_b)) {
                            const int pos = atomicAdd(&s_out_cnt, 1);
                            if (pos < topk) out_idx[pos] = static_cast<int32_t>(c.key);
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    s_prefix = kpfx | (cut_b << sh);
                    s_mask   = kmsk | (0xFFu << sh);
                }
                __syncthreads();
            }
        }
    }

    const int32_t n_sel = min(s_out_cnt, topk);
    if (sort_topk && topk <= 2048 && n_sel > 1) {
        __syncthreads();
        k2_bitonic_sort_idx_asc_2048(out_idx, n_sel, s_hist, tid);
    }
    if (tid == 0) {
        d_topk_counts[m] = n_sel;
    }
}

// ============================================================================
// Kernel 5: opus_k2_overflow_row_fallback_kernel<Q_BITS, CAUSAL>
//   Grid:  (M, 1, 1), Block: (256, 1, 1)
//   Zero-host-sync exact rescue: no-op (~0.002 ms) when *overflow_flag == 0.
//   Only rows stamped cand_cnt[m] == 0xFFFFFFFFu execute, computing exact 0-FN
//   Top-K directly from d_idx_k_i4 using bit-exact k2_scalar_score_row<Q_BITS>.
// ============================================================================
template <int Q_BITS, bool CAUSAL>
__global__ __launch_bounds__(256, 4)
void opus_k2_overflow_row_fallback_kernel(
    const uint8_t*    __restrict__ qn_base,
    const float*      __restrict__ q_half_sc_base,
    const int32_t*    __restrict__ q_bias_base,
    const float*      __restrict__ w_copy,
    const uint8_t*    __restrict__ idx_k_i4,
    const uint32_t*   __restrict__ vis_limit,
    OpusK2Cand*       __restrict__ d_cands,
    const uint32_t*   __restrict__ d_cand_cnt,
    const uint32_t*   __restrict__ d_overflow,
    uint32_t          cand_cap,
    int               M,
    int               past_len,
    uint32_t          key_base,
    uint32_t          n_keys,
    int               topk,
    int32_t*          __restrict__ d_topk_idx,
    int32_t*          __restrict__ d_topk_counts,
    bool              sort_topk)
{
    if (d_overflow == nullptr || *d_overflow == 0u) return;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    if (d_cand_cnt[m] != 0xFFFFFFFFu) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const uint32_t key_end = key_base + n_keys;
    const uint32_t vq = CAUSAL
        ? ((vis_limit != nullptr) ? vis_limit[m] : static_cast<uint32_t>(past_len + m + 1))
        : key_end;
    const uint32_t hi = (vq < key_end) ? vq : key_end;
    const uint32_t len = (hi > key_base) ? (hi - key_base) : 0u;
    if (topk <= 0 || (CAUSAL && static_cast<int>(vq) <= topk)) {
        if (tid == 0) d_topk_counts[m] = (topk <= 0) ? 0 : static_cast<int32_t>(vq);
        return;
    }

    int32_t* out_idx = d_topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
    if (len <= static_cast<uint32_t>(topk)) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < len; i += 256u) {
            out_idx[i] = static_cast<int32_t>(key_base + i);
        }
        if (tid == 0) d_topk_counts[m] = static_cast<int32_t>(len);
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_cut_bin;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_exact_ties;
    __shared__ uint32_t s_eq_cnt;
    __shared__ int32_t  s_rem_k;
    __shared__ int32_t  s_out_cnt;

    const float* w_row = w_copy + static_cast<size_t>(m) * kIdxHeads;
    OpusK2Cand* cands = d_cands + static_cast<size_t>(m) * static_cast<size_t>(cand_cap);

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    for (uint32_t i = static_cast<uint32_t>(tid); i < len; i += 256u) {
        const uint32_t uk = key_base + i;
        const float sc = k2_scalar_score_row<Q_BITS>(
            static_cast<size_t>(m), qn_base, q_half_sc_base, q_bias_base, w_row,
            idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4);
        atomicAdd(&s_hist[k2_f32_to_sortable_u32(sc) >> 21], 1u);
    }
    __syncthreads();

    uint32_t cut_found_bin = 0u;
    uint32_t gt_found_cnt = 0u;
    bool found = false;
    k2_find_cut_bin11_desc(s_hist, s_warp_tot, tid, static_cast<uint32_t>(topk), cut_found_bin, gt_found_cnt, found);
    if (tid == 0) {
        s_out_cnt = 0;
        s_eq_cnt  = 0u;
    }
    if (found) {
        s_cut_bin    = cut_found_bin;
        s_rem_k      = topk - static_cast<int32_t>(gt_found_cnt);
        s_exact_ties = s_hist[cut_found_bin];
    }
    __syncthreads();

    const uint32_t cut11 = s_cut_bin;
    const int32_t  rem11 = s_rem_k;
    const uint32_t tie11 = s_exact_ties;
    const bool use_cands = (rem11 > 0) && (tie11 <= cand_cap);
    __syncthreads();

    for (uint32_t base = 0u; base < len; base += 256u) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const bool valid = (i < len);
        uint32_t uk = 0u;
        float sc = 0.0f;
        uint32_t sk = 0u;
        if (valid) {
            uk = key_base + i;
            sc = k2_scalar_score_row<Q_BITS>(
                static_cast<size_t>(m), qn_base, q_half_sc_base, q_bias_base, w_row,
                idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4);
            sk = k2_f32_to_sortable_u32(sc);
        }
        const uint32_t bin = sk >> 21;
        const bool is_gt = valid && (bin > cut11);
        const bool is_eq = use_cands && valid && (bin == cut11);

        const uint32_t m_gt = __ballot(is_gt);
        if (m_gt != 0u) {
            const int w_cnt = __popc(m_gt);
            const int w_rank = __popc(m_gt & ((1u << lane) - 1u));
            int bpos = 0;
            if (lane == 0) bpos = atomicAdd(&s_out_cnt, w_cnt);
            bpos = __shfl(bpos, 0, 32);
            if (is_gt) {
                const int pos = bpos + w_rank;
                if (pos < topk) out_idx[pos] = static_cast<int32_t>(uk);
            }
        }
        if (use_cands) {
            const uint32_t m_eq = __ballot(is_eq);
            if (m_eq != 0u) {
                const uint32_t w_cnt = static_cast<uint32_t>(__popc(m_eq));
                const uint32_t w_rank = static_cast<uint32_t>(__popc(m_eq & ((1u << lane) - 1u)));
                uint32_t bpos = 0u;
                if (lane == 0) bpos = atomicAdd(&s_eq_cnt, w_cnt);
                bpos = static_cast<uint32_t>(__shfl(static_cast<int>(bpos), 0, 32));
                if (is_eq) {
                    const uint32_t ep = bpos + w_rank;
                    if (ep < cand_cap) {
                        OpusK2Cand e;
                        e.key   = uk;
                        e.score = sc;
                        cands[ep] = e;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (rem11 <= 0) {
        const int n_sel = topk;
        if (sort_topk && topk <= 2048 && n_sel > 1) {
            k2_bitonic_sort_idx_asc_2048(out_idx, n_sel, s_hist, tid);
        }
        if (tid == 0) d_topk_counts[m] = topk;
        return;
    }

    const uint32_t eq_cnt = (s_eq_cnt < cand_cap) ? s_eq_cnt : cand_cap;
    if (tid == 0) {
        s_prefix = cut11 << 21;
        s_mask   = 0xFFE00000u;
    }
    __syncthreads();

    const int      shifts[3]    = {13, 5, 0};
    const uint32_t bin_masks[3] = {0xFFu, 0xFFu, 0x1Fu};
    const int      max_bins[3]  = {255, 255, 31};

    for (int pass = 0; pass < 3; ++pass) {
        const int32_t rem_cur = s_rem_k;
        if (rem_cur <= 0) break;
        const int shift = shifts[pass];
        const uint32_t bmask = bin_masks[pass];
        const int max_b = max_bins[pass];

        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_mask   = s_mask;
        if (use_cands) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 256u) {
                const uint32_t sk = k2_f32_to_sortable_u32(cands[i].score);
                if ((sk & cur_mask) == cur_prefix) atomicAdd(&s_hist[(sk >> shift) & bmask], 1u);
            }
        } else {
            for (uint32_t i = static_cast<uint32_t>(tid); i < len; i += 256u) {
                const uint32_t uk = key_base + i;
                const float sc = k2_scalar_score_row<Q_BITS>(
                    static_cast<size_t>(m), qn_base, q_half_sc_base, q_bias_base, w_row,
                    idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4);
                const uint32_t sk = k2_f32_to_sortable_u32(sc);
                if ((sk & cur_mask) == cur_prefix) atomicAdd(&s_hist[(sk >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int cut = 0;
            for (int b = max_b; b >= 0; --b) {
                if (static_cast<int32_t>(acc + s_hist[b]) >= rem_cur) {
                    cut = b;
                    break;
                }
                acc += s_hist[b];
            }
            s_cut_bin = static_cast<uint32_t>(cut);
            s_rem_k   = rem_cur - static_cast<int32_t>(acc);
            if (pass == 2) s_exact_ties = s_hist[cut];
        }
        __syncthreads();

        const int cut_b = static_cast<int>(s_cut_bin);
        if (cut_b < max_b) {
            if (use_cands) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 256u) {
                    const OpusK2Cand c = cands[i];
                    const uint32_t sk = k2_f32_to_sortable_u32(c.score);
                    if ((sk & cur_mask) == cur_prefix && static_cast<int>((sk >> shift) & bmask) > cut_b) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = static_cast<int32_t>(c.key);
                    }
                }
            } else {
                for (uint32_t i = static_cast<uint32_t>(tid); i < len; i += 256u) {
                    const uint32_t uk = key_base + i;
                    const float sc = k2_scalar_score_row<Q_BITS>(
                        static_cast<size_t>(m), qn_base, q_half_sc_base, q_bias_base, w_row,
                        idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4);
                    const uint32_t sk = k2_f32_to_sortable_u32(sc);
                    if ((sk & cur_mask) == cur_prefix && static_cast<int>((sk >> shift) & bmask) > cut_b) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = static_cast<int32_t>(uk);
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            s_prefix = cur_prefix | (static_cast<uint32_t>(cut_b) << shift);
            s_mask   = cur_mask | (bmask << shift);
        }
        __syncthreads();
    }

    const int32_t  out0       = s_out_cnt;
    const uint32_t target_key = s_prefix;
    const uint32_t ties0      = s_exact_ties;
    __syncthreads();

    if (out0 < topk) {
        const int32_t need = topk - out0;
        if (use_cands && ties0 <= static_cast<uint32_t>(need)) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 256u) {
                const OpusK2Cand c = cands[i];
                if (k2_f32_to_sortable_u32(c.score) == target_key) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < topk) out_idx[pos] = static_cast<int32_t>(c.key);
                }
            }
            __syncthreads();
        } else {
            // Monotonic ascending key scan over [key_base, hi): emits lowest-index ties deterministically!
            int32_t cur_base = out0;
            for (uint32_t base = 0u; base < len && cur_base < topk; base += 256u) {
                const uint32_t i = base + static_cast<uint32_t>(tid);
                bool match = false;
                if (i < len) {
                    const uint32_t uk = key_base + i;
                    const float sc = k2_scalar_score_row<Q_BITS>(
                        static_cast<size_t>(m), qn_base, q_half_sc_base, q_bias_base, w_row,
                        idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4);
                    match = (k2_f32_to_sortable_u32(sc) == target_key);
                }
                const uint32_t mm = __ballot(match);
                int w_tot = __popc(mm);
                int w_rank = __popc(mm & ((1u << lane) - 1u));
                if (lane == 31) s_warp_tot[tid >> 5] = static_cast<uint32_t>(w_tot);
                __syncthreads();
                if (tid == 0) {
                    uint32_t acc = 0u;
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t tmp = s_warp_tot[w];
                        s_warp_tot[w] = acc;
                        acc += tmp;
                    }
                    s_eq_cnt = acc;
                }
                __syncthreads();
                const int pos = cur_base + static_cast<int32_t>(s_warp_tot[tid >> 5]) + w_rank;
                if (match && pos < topk) {
                    out_idx[pos] = static_cast<int32_t>(key_base + i);
                }
                cur_base += static_cast<int32_t>(s_eq_cnt);
                __syncthreads();
            }
            if (tid == 0) s_out_cnt = min(topk, cur_base);
            __syncthreads();
        }
    }

    const int32_t n_sel = min(s_out_cnt, topk);
    if (sort_topk && topk <= 2048 && n_sel > 1) {
        __syncthreads();
        k2_bitonic_sort_idx_asc_2048(out_idx, n_sel, s_hist, tid);
    }
    if (tid == 0) d_topk_counts[m] = n_sel;
}

// ============================================================================
// W19-6: index-deterministic exact-tie emission helpers for the overflow rescue
// (opus_k2_overflow_qblock_fallback_wmma_kernel). Pure integer logic without lane
// intrinsics so the offline CPU parity harness compiles the very same source.
// ============================================================================

// Tile-position ranks of this lane's exact-tie matches inside one 16-key tile.
// Bit v of `m8` = the key at tile position p = 2v + hi16 tied; `peer_m8` = the partner
// lane's (hi16 ^ 1) 8 match bits. A match is one of the lowest `take` tied keys of the
// tile iff fewer than `take` matches sit at smaller tile positions. Returns the kept subset
// of `m8` and packs each kept bit's tile rank into 4 bits at `4 * v` of `rank_pack`.
__device__ __forceinline__ uint32_t k2_tile_lowest_take_bits(
    uint32_t m8, uint32_t peer_m8, int hi16, uint32_t take, uint32_t& rank_pack)
{
    auto spread8 = [](uint32_t x) -> uint32_t {
        x &= 0xFFu;
        x = (x | (x << 4)) & 0x0F0Fu;
        x = (x | (x << 2)) & 0x3333u;
        x = (x | (x << 1)) & 0x5555u;
        return x;
    };
    const uint32_t even_m = spread8((hi16 == 0) ? m8 : peer_m8);
    const uint32_t odd_m  = spread8((hi16 == 0) ? peer_m8 : m8);
    const uint32_t tile_m = even_m | (odd_m << 1);
    uint32_t keep = 0u;
    rank_pack = 0u;
    uint32_t rest = m8;
    while (rest != 0u) {
        const uint32_t bit = rest & (0u - rest);
        rest ^= bit;
        const int      v = __ffs(static_cast<int>(bit)) - 1;
        const uint32_t p = (static_cast<uint32_t>(v) << 1) | static_cast<uint32_t>(hi16);
        const uint32_t r = static_cast<uint32_t>(__popc(tile_m & ((1u << p) - 1u)));
        if (r < take) {
            rank_pack |= r << (v << 2);
            keep |= bit;
        }
    }
    return keep;
}

// Grants `need` tie slots across the 4 tiles a workgroup scored for one monotone group in
// ascending tile order (= ascending key order): s_cnt_take[(w << 4) + row] holds the tie count
// of tile w on entry and the granted slot count on exit; s_base[(w << 4) + row] receives the
// tie rank of tile w's first slot. `emitted` = ties already collected by earlier groups.
// Returns the new emitted count.
__device__ __forceinline__ uint32_t k2_group_tie_alloc(
    uint32_t need, uint32_t emitted, int row, uint32_t* s_cnt_take, uint32_t* s_base)
{
    uint32_t acc = 0u;
    #pragma unroll
    for (int w = 0; w < kWavesPerWg; ++w) {
        const uint32_t cnt  = s_cnt_take[(w << 4) + row];
        const uint32_t room = (need > emitted + acc) ? (need - emitted - acc) : 0u;
        const uint32_t take = (room < cnt) ? room : cnt;
        s_base[(w << 4) + row]     = emitted + acc;
        s_cnt_take[(w << 4) + row] = take;
        acc += take;
    }
    return emitted + acc;
}

// ============================================================================
// Kernel 5b: opus_k2_overflow_qblock_fallback_wmma_kernel<Q_BITS, CAUSAL>
//   Grid:  (n_qblocks, 1, 1), Block: (128, 1, 1)
//   Zero-host-sync, 100% INT4-WMMA exact row rescue (ZERO scalar score calls!):
//     - Immediate no-op (~0.002 ms) when *d_overflow == 0u or no row in qb
//       is stamped 0xFFFFFFFFu.
//     - Uses each overflowed row's own d_cands[q_global] slot (>= 8 KiB when
//       cand_cap >= 1024) for its 2048-bin histogram (0 extra VRAM!).
//     - tie11 <= cand_cap: 2 WMMA passes + exact 3-pass 8/8/5-bit + exact
//       ascending-key radix over d_cands[q_global].
//     - tie11 > cand_cap: 3 refinement WMMA passes (8/8/5-bit) + 1 monotone
//       pass emitting the lowest-index exact ties in ascending tile order
//       (W19-6: deterministic (score DESC, idx ASC) top-K even on 100% ties;
//       early-exits as soon as every rescued row is complete).
// ============================================================================
// k2_remap_compact_key is defined above k2_compute_qb_sample_span.

template <int Q_BITS, bool CAUSAL>
__global__ __launch_bounds__(128, 4)
void opus_k2_overflow_qblock_fallback_wmma_kernel(
    const uint8_t*    __restrict__ qn_base,
    const float*      __restrict__ q_half_sc_base,
    const int32_t*    __restrict__ q_bias_base,
    const float*      __restrict__ w_copy,
    const uint8_t*    __restrict__ idx_k_i4,
    const uint32_t*   __restrict__ vis_limit,
    OpusK2Cand*       __restrict__ d_cands,
    const uint32_t*   __restrict__ d_cand_cnt,
    const uint32_t*   __restrict__ d_overflow,
    uint32_t          cand_cap,
    int               M,
    int               past_len,
    uint32_t          key_base,
    uint32_t          n_keys,
    int               topk,
    int32_t*          __restrict__ d_topk_idx,
    int32_t*          __restrict__ d_topk_counts,
    bool              lpt_desc = false)
{
    if (d_overflow == nullptr || *d_overflow == 0u) return;

    const uint32_t qb   = CAUSAL
        ? opus_k2_map_lpt_idx(static_cast<uint32_t>(blockIdx.x), static_cast<uint32_t>(gridDim.x), lpt_desc)
        : static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;
    const int      base_q = static_cast<int>(qb) * kQBlockRows;
    const uint32_t key_end = key_base + n_keys;

    __shared__ __align__(16) uint8_t s_q[k2_lds_bytes<Q_BITS>()];
    __shared__ uint32_t s_hist_lds[256];
    __shared__ uint32_t s_warp_tot[4];
    __shared__ uint32_t s_need_mask;
    __shared__ uint32_t s_cands_mask;
    __shared__ uint32_t s_multi_mask;
    __shared__ uint32_t s_cut[16];
    __shared__ uint32_t s_tie[16];
    __shared__ uint32_t s_tie_cnt[16];
    __shared__ uint32_t s_prefix[16];
    __shared__ uint32_t s_mask[16];
    __shared__ uint32_t s_cur_prefix[16];
    __shared__ uint32_t s_cur_mask[16];
    __shared__ int32_t  s_rem[16];
    __shared__ int32_t  s_out[16];
    __shared__ uint32_t s_v_max;

    if (tid == 0) {
        uint32_t nm = 0u;
        uint32_t vmax = key_base;
        for (int r = 0; r < kQBlockRows; ++r) {
            const int qg = base_q + r;
            if (qg >= M) break;
            if (d_cand_cnt[qg] != 0xFFFFFFFFu) continue;
            const uint32_t vq = CAUSAL
                ? ((vis_limit != nullptr) ? vis_limit[qg] : static_cast<uint32_t>(past_len + qg + 1))
                : key_end;
            const uint32_t hi = (vq < key_end) ? vq : key_end;
            const uint32_t len = (hi > key_base) ? (hi - key_base) : 0u;
            if (topk <= 0 || (CAUSAL && static_cast<int>(vq) <= topk)) {
                d_topk_counts[qg] = (topk <= 0) ? 0 : static_cast<int32_t>(vq);
            } else if (len <= static_cast<uint32_t>(topk)) {
                int32_t* out_r = d_topk_idx + static_cast<size_t>(qg) * static_cast<size_t>(topk);
                for (uint32_t i = 0u; i < len; ++i) out_r[i] = static_cast<int32_t>(key_base + i);
                d_topk_counts[qg] = static_cast<int32_t>(len);
            } else {
                nm |= (1u << r);
                if (hi > vmax) vmax = hi;
            }
            s_out[r] = 0;
            s_tie_cnt[r] = 0u;
            s_cut[r] = 0u;
            s_tie[r] = 0u;
            s_rem[r] = 0;
            s_prefix[r] = 0u;
            s_mask[r] = 0u;
        }
        s_need_mask = nm;
        s_cands_mask = 0u;
        s_multi_mask = 0u;
        s_v_max = vmax;
    }
    __syncthreads();

    const uint32_t need_mask = s_need_mask;
    if (need_mask == 0u) return;

    k2_load_qb_to_lds_128<Q_BITS>(qn_base, q_half_sc_base, q_bias_base, w_copy, M, qb, tid, s_q);
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((need_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        uint32_t* rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
        for (uint32_t b = static_cast<uint32_t>(tid); b < 2048u; b += 128u) {
            rh[b] = 0u;
        }
    }
    __threadfence_block();
    __syncthreads();

    const int q_global_i = base_q + row;
    const bool q_active = (q_global_i < M);
    const uint32_t q_global = static_cast<uint32_t>(q_global_i);
    const bool q_need = q_active && (((need_mask >> row) & 1u) != 0u);
    const uint32_t vq = q_active
        ? (CAUSAL
            ? ((vis_limit != nullptr) ? vis_limit[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : key_end)
        : key_base;
    const uint32_t hi_max = s_v_max;
    const uint32_t n_tiles = (hi_max > key_base) ? ((hi_max - key_base + 15u) >> 4) : 0u;
    uint32_t* my_rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap));

    const K2BufRsrc k_rsrc = k2_make_buf_rsrc(idx_k_i4);
    // Pass 1: 11-bit MSB histogram across all overflowed rows in qb simultaneously (WMMA!).
    for (uint32_t t = static_cast<uint32_t>(wave); t < n_tiles; t += 4u) {
        const uint32_t tile_abs = key_base + (t << 4);
        const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
        const bool k_valid = (k_abs < key_end);
        float sum[8];
        k2_wmma_score_tile<Q_BITS>(
            s_q, k_rsrc, k_abs, k_valid, row, hi16, sum);
        if (q_need) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                if (key_abs < key_end && (!CAUSAL || key_abs < vq)) {
                    atomicAdd(&my_rh[k2_f32_to_sortable_u32(sum[v]) >> 21], 1u);
                }
            }
        }
    }
    __threadfence_block();
    __syncthreads();

    // Find 11-bit cut bin per overflowed row.
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((need_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        uint32_t* rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
        uint32_t cut_b = 0u, gt_c = 0u;
        bool found = false;
        k2_find_cut_bin11_desc_128(rh, s_warp_tot, tid, static_cast<uint32_t>(topk), cut_b, gt_c, found);
        if (found) {
            const int32_t rem = topk - static_cast<int32_t>(gt_c);
            const uint32_t tie = rh[cut_b];
            s_cut[r] = cut_b;
            s_rem[r] = rem;
            s_tie[r] = tie;
            if (rem > 0) {
                if (tie <= cand_cap) {
                    atomicOr(&s_cands_mask, (1u << r));
                } else {
                    atomicOr(&s_multi_mask, (1u << r));
                    s_prefix[r] = cut_b << 21;
                    s_mask[r]   = 0xFFE00000u;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t cands_mask = s_cands_mask;
    uint32_t multi_mask = s_multi_mask;
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((multi_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        uint32_t* rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
        for (uint32_t b = static_cast<uint32_t>(tid); b < 256u; b += 128u) rh[b] = 0u;
    }
    __threadfence_block();
    __syncthreads();

    const bool q_in_cands = q_active && (((cands_mask >> row) & 1u) != 0u);
    const bool q_in_multi = q_active && (((multi_mask >> row) & 1u) != 0u);
    const uint32_t my_cut11 = s_cut[row];
    int32_t* my_out_idx = d_topk_idx + static_cast<size_t>(q_global) * static_cast<size_t>(topk);
    OpusK2Cand* my_cands = d_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);

    // Pass 2: emit bin > cut11 directly; collect bin == cut11 into d_cands (cands_mask)
    //         OR accumulate pass-0 8-bit hist (multi_mask) (WMMA!).
    for (uint32_t t = static_cast<uint32_t>(wave); t < n_tiles; t += 4u) {
        const uint32_t tile_abs = key_base + (t << 4);
        const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
        const bool k_valid = (k_abs < key_end);
        float sum[8];
        k2_wmma_score_tile<Q_BITS>(
            s_q, k_rsrc, k_abs, k_valid, row, hi16, sum);
        if (q_need) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                if (key_abs < key_end && (!CAUSAL || key_abs < vq)) {
                    const uint32_t sk = k2_f32_to_sortable_u32(sum[v]);
                    const uint32_t bin = sk >> 21;
                    if (bin > my_cut11) {
                        const int pos = atomicAdd(&s_out[row], 1);
                        if (pos < topk) my_out_idx[pos] = static_cast<int32_t>(key_abs);
                    } else if (bin == my_cut11) {
                        if (q_in_cands) {
                            const uint32_t ep = atomicAdd(&s_tie_cnt[row], 1u);
                            if (ep < cand_cap) {
                                OpusK2Cand e;
                                e.key = key_abs;
                                e.score = sum[v];
                                my_cands[ep] = e;
                            }
                        } else if (q_in_multi) {
                            atomicAdd(&my_rh[(sk >> 13) & 0xFFu], 1u);
                        }
                    }
                }
            }
        }
    }
    __threadfence_block();
    __syncthreads();

    // Finish cands_mask rows (exact 3-pass 8/8/5-bit + O(n) ascending-key radix over d_cands, 0 extra WMMA!).
    const int      shifts[3]    = {13, 5, 0};
    const uint32_t bin_masks[3] = {0xFFu, 0xFFu, 0x1Fu};
    const int      max_bins[3]  = {255, 255, 31};
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((cands_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        OpusK2Cand* cr = d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap);
        int32_t* orow = d_topk_idx + static_cast<size_t>(qg) * static_cast<size_t>(topk);
        const uint32_t eq_cnt = (s_tie_cnt[r] < cand_cap) ? s_tie_cnt[r] : cand_cap;
        uint32_t pfx = s_cut[r] << 21;
        uint32_t msk = 0xFFE00000u;
        int32_t  rem = s_rem[r];
        uint32_t exact_ties = 0u;
        for (int pass = 0; pass < 3 && rem > 0; ++pass) {
            for (int b = tid; b < 256; b += 128) s_hist_lds[b] = 0u;
            __syncthreads();
            const int sh = shifts[pass];
            const uint32_t bm = bin_masks[pass];
            const int mb = max_bins[pass];
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                const uint32_t sk = k2_f32_to_sortable_u32(cr[i].score);
                if ((sk & msk) == pfx) atomicAdd(&s_hist_lds[(sk >> sh) & bm], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                int cut = 0;
                for (int b = mb; b >= 0; --b) {
                    if (static_cast<int32_t>(acc + s_hist_lds[b]) >= rem) {
                        cut = b;
                        break;
                    }
                    acc += s_hist_lds[b];
                }
                s_cut[r] = static_cast<uint32_t>(cut);
                s_rem[r] = rem - static_cast<int32_t>(acc);
                if (pass == 2) s_tie[r] = s_hist_lds[cut];
            }
            __syncthreads();
            const int cb = static_cast<int>(s_cut[r]);
            if (cb < mb) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                    const OpusK2Cand c = cr[i];
                    const uint32_t sk = k2_f32_to_sortable_u32(c.score);
                    if ((sk & msk) == pfx && static_cast<int>((sk >> sh) & bm) > cb) {
                        const int pos = atomicAdd(&s_out[r], 1);
                        if (pos < topk) orow[pos] = static_cast<int32_t>(c.key);
                    }
                }
                __syncthreads();
            }
            pfx |= (static_cast<uint32_t>(cb) << sh);
            msk |= (bm << sh);
            rem = s_rem[r];
            exact_ties = s_tie[r];
        }
        const int32_t out0 = s_out[r];
        if (out0 < topk) {
            const int32_t need = topk - out0;
            if (exact_ties <= static_cast<uint32_t>(need)) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                    const OpusK2Cand c = cr[i];
                    if (k2_f32_to_sortable_u32(c.score) == pfx) {
                        const int pos = atomicAdd(&s_out[r], 1);
                        if (pos < topk) orow[pos] = static_cast<int32_t>(c.key);
                    }
                }
                __syncthreads();
            } else {
                // O(eq_cnt) 4-pass 8-bit MSB->LSB ascending key radix.
                uint32_t kpfx = 0u, kmsk = 0u;
                int32_t krem = need;
                for (int kp = 0; kp < 4 && krem > 0; ++kp) {
                    const int sh = 24 - kp * 8;
                    for (int b = tid; b < 256; b += 128) s_hist_lds[b] = 0u;
                    __syncthreads();
                    for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                        const OpusK2Cand c = cr[i];
                        if (k2_f32_to_sortable_u32(c.score) == pfx && (c.key & kmsk) == kpfx) {
                            atomicAdd(&s_hist_lds[(c.key >> sh) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t acc = 0u;
                        int cut = 255;
                        for (int b = 0; b < 256; ++b) {
                            if (static_cast<int32_t>(acc + s_hist_lds[b]) >= krem) {
                                cut = b;
                                break;
                            }
                            acc += s_hist_lds[b];
                        }
                        s_cut[r] = static_cast<uint32_t>(cut);
                        s_rem[r] = krem - static_cast<int32_t>(acc);
                    }
                    __syncthreads();
                    const uint32_t cb = s_cut[r];
                    for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                        const OpusK2Cand c = cr[i];
                        if (k2_f32_to_sortable_u32(c.score) == pfx && (c.key & kmsk) == kpfx) {
                            const uint32_t kb = (c.key >> sh) & 0xFFu;
                            if (kb < cb || (kp == 3 && kb == cb)) {
                                const int pos = atomicAdd(&s_out[r], 1);
                                if (pos < topk) orow[pos] = static_cast<int32_t>(c.key);
                            }
                        }
                    }
                    __syncthreads();
                    kpfx |= (cb << sh);
                    kmsk |= (0xFFu << sh);
                    krem = s_rem[r];
                }
            }
        }
    }

    // Finish multi_mask rows (<= 3 extra WMMA passes, only when > cand_cap keys land in ONE 11-bit bin!).
    for (int pass = 0; pass < 3 && multi_mask != 0u; ++pass) {
        const int sh = shifts[pass];
        const uint32_t bm = bin_masks[pass];
        const int mb = max_bins[pass];
        const int nsh = (pass < 2) ? shifts[pass + 1] : 0;
        const uint32_t nbm = (pass < 2) ? bin_masks[pass + 1] : 0u;

        if (tid == 0) {
            for (int r = 0; r < kQBlockRows; ++r) {
                if (((multi_mask >> r) & 1u) == 0u) continue;
                const int qg = base_q + r;
                const uint32_t* rh = reinterpret_cast<const uint32_t*>(
                    d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
                uint32_t acc = 0u;
                int cut = 0;
                const int32_t rem_cur = s_rem[r];
                for (int b = mb; b >= 0; --b) {
                    if (static_cast<int32_t>(acc + rh[b]) >= rem_cur) {
                        cut = b;
                        break;
                    }
                    acc += rh[b];
                }
                s_cur_prefix[r] = s_prefix[r];
                s_cur_mask[r]   = s_mask[r];
                s_cut[r]        = static_cast<uint32_t>(cut);
                s_rem[r]        = rem_cur - static_cast<int32_t>(acc);
                s_prefix[r]     = s_cur_prefix[r] | (static_cast<uint32_t>(cut) << sh);
                s_mask[r]       = s_cur_mask[r] | (bm << sh);
                s_tie_cnt[r]    = 0u;
            }
        }
        __syncthreads();

        if (pass < 2) {
            for (int r = 0; r < kQBlockRows; ++r) {
                if (((multi_mask >> r) & 1u) == 0u) continue;
                const int qg = base_q + r;
                uint32_t* rh = reinterpret_cast<uint32_t*>(
                    d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
                for (uint32_t b = static_cast<uint32_t>(tid); b < 256u; b += 128u) rh[b] = 0u;
            }
            __threadfence_block();
            __syncthreads();
        }

        const bool q_m = q_active && (((multi_mask >> row) & 1u) != 0u);
        const uint32_t cpfx = s_cur_prefix[row];
        const uint32_t cmsk = s_cur_mask[row];
        const uint32_t cb   = s_cut[row];

        for (uint32_t t = static_cast<uint32_t>(wave); t < n_tiles; t += 4u) {
            const uint32_t tile_abs = key_base + (t << 4);
            const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
            const bool k_valid = (k_abs < key_end);
            float sum[8];
            k2_wmma_score_tile<Q_BITS>(
                s_q, k_rsrc, k_abs, k_valid, row, hi16, sum);
            if (q_m) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    if (key_abs < key_end && (!CAUSAL || key_abs < vq)) {
                        const uint32_t sk = k2_f32_to_sortable_u32(sum[v]);
                        if ((sk & cmsk) == cpfx) {
                            const uint32_t b = (sk >> sh) & bm;
                            if (b > cb) {
                                const int pos = atomicAdd(&s_out[row], 1);
                                if (pos < topk) my_out_idx[pos] = static_cast<int32_t>(key_abs);
                            } else if (b == cb && pass < 2) {
                                // (pass 2 exact ties are emitted by the monotone pass below.)
                                atomicAdd(&my_rh[(sk >> nsh) & nbm], 1u);
                            }
                        }
                    }
                }
            }
        }
        __threadfence_block();
        __syncthreads();
    }

    // W19-6: emit the exact-cut ties of multi_mask rows in strictly ascending key order.
    // The workgroup advances over the key range in 4-tile groups (wave w scores tile
    // 4*g + w), so after one barrier every row knows the tie count of all 4 tiles and can
    // grant its remaining tie slots to the lowest tiles first, lowest tile positions first.
    // Ties are written straight into the tail of the output row (the strictly-greater keys
    // occupy [0, topk - need)), which replaces the former atomic-arrival-order emission
    // (a nondeterministic subset on 100%-tied rows) by the deterministic lowest-index ties.
    if (multi_mask != 0u) {
        // W19-6 monotone exact-tie pass reuses dead s_hist_lds[256] (0 extra LDS bytes).
        uint32_t* s_gtake = s_hist_lds;
        uint32_t* s_gbase = s_hist_lds + (kWavesPerWg * kQBlockRows);
        const bool q_m = q_active && (((multi_mask >> row) & 1u) != 0u);
        const uint32_t target_sk = s_prefix[row];
        const uint32_t need_r = static_cast<uint32_t>(s_rem[row] > 0 ? s_rem[row] : 0);
        auto ties_pending = [&]() -> bool {
            for (int r = 0; r < kQBlockRows; ++r) {
                if (((multi_mask >> r) & 1u) != 0u) {
                    const uint32_t need = static_cast<uint32_t>(s_rem[r] > 0 ? s_rem[r] : 0);
                    if (s_tie_cnt[r] < need) return true;
                }
            }
            return false;
        };
        for (uint32_t t0 = 0u; t0 < n_tiles && ties_pending(); t0 += 4u) {
            const uint32_t t = t0 + static_cast<uint32_t>(wave);
            const uint32_t tile_abs = key_base + (t << 4);
            uint32_t m8 = 0u;
            if (t < n_tiles) {
                const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
                float sum[8];
                k2_wmma_score_tile<Q_BITS>(
                    s_q, k_rsrc, k_abs, k_abs < key_end, row, hi16, sum);
                if (q_m) {
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                        if (key_abs < key_end && (!CAUSAL || key_abs < vq) &&
                            k2_f32_to_sortable_u32(sum[v]) == target_sk) {
                            m8 |= (1u << v);
                        }
                    }
                }
            }
            const uint32_t n8 = static_cast<uint32_t>(__popc(m8));
            const uint32_t pair_n = n8 + static_cast<uint32_t>(__shfl_xor(static_cast<int>(n8), 16, 32));
            const uint32_t peer_m8 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(m8), 16, 32));
            if (hi16 == 0) s_gtake[(wave << 4) + row] = pair_n;
            __syncthreads();
            if (tid < kQBlockRows && ((multi_mask >> tid) & 1u) != 0u) {
                s_tie_cnt[tid] = k2_group_tie_alloc(
                    static_cast<uint32_t>(s_rem[tid] > 0 ? s_rem[tid] : 0), s_tie_cnt[tid],
                    tid, s_gtake, s_gbase);
            }
            __syncthreads();
            const uint32_t take = s_gtake[(wave << 4) + row];
            if (take != 0u) {
                uint32_t rank_pack = 0u;
                uint32_t keep = k2_tile_lowest_take_bits(m8, peer_m8, hi16, take, rank_pack);
                // Ties own the output tail [topk - need, topk); strictly-greater keys never enter it.
                const uint32_t base = static_cast<uint32_t>(topk - static_cast<int32_t>(need_r)) +
                                      s_gbase[(wave << 4) + row];
                while (keep != 0u) {
                    const uint32_t bit = keep & (0u - keep);
                    keep ^= bit;
                    const int v = __ffs(static_cast<int>(bit)) - 1;
                    const uint32_t rank = (rank_pack >> (v << 2)) & 0xFu;
                    my_out_idx[base + rank] =
                        static_cast<int32_t>(tile_abs + static_cast<uint32_t>((v << 1) | hi16));
                }
            }
            __syncthreads();
        }
        if (tid < kQBlockRows && ((multi_mask >> tid) & 1u) != 0u) {
            s_out[tid] += static_cast<int32_t>(s_tie_cnt[tid]);
        }
        __syncthreads();
    }

    if (tid < 16) {
        if (((need_mask >> tid) & 1u) != 0u) {
            const int qg = base_q + tid;
            d_topk_counts[qg] = min(s_out[tid], topk);
        }
    }
}

// ============================================================================
// Wave-28 #5 (W29-B3): Q-FOLD-EXACT per-device auxiliary scratch cache
// ============================================================================
// Fixed-capacity layout for kQFoldAuxMaxM queries (~0.53 MiB):
//   qf_qn (packed 1-head folded Q12, 3,072 B / 16 queries) + qf_half_sc +
//   qf_bias + qf_meta (QFoldQMeta) + qf_resid (QFoldResidual) + tau_lin (f32).
// Allocated LAZILY on the first NEFON_DSA_QFOLD_SCAN=1 call that passes every
// eligibility gate; NEFON_DSA_QFOLD_SCAN=0 allocates 0 B. Fixed cap => never
// reallocated/freed (no cross-stream use-after-free).
inline constexpr int    kQFoldAuxMaxM    = 2048;
inline constexpr int    kQFoldAuxMaxDevs = 16;
inline constexpr size_t kQFoldAuxAlign   = 256ULL;

struct QFoldAux {
    void*                 base       = nullptr;
    size_t                bytes      = 0;
    uint8_t*              qf_qn      = nullptr;
    float*                qf_half_sc = nullptr;
    int32_t*              qf_bias    = nullptr;
    qfold::QFoldQMeta*    qf_meta    = nullptr;
    qfold::QFoldResidual* qf_resid   = nullptr;
    float*                tau_lin    = nullptr;
};

struct QFoldAuxCache {
    std::mutex mu;
    QFoldAux   dev[kQFoldAuxMaxDevs];
};

inline QFoldAuxCache& qfold_aux_cache() {
    static QFoldAuxCache cache;
    return cache;
}

inline size_t qfold_align_up(size_t n) noexcept {
    return (n + (kQFoldAuxAlign - 1ULL)) & ~(kQFoldAuxAlign - 1ULL);
}

inline const QFoldAux* qfold_get_aux(int M, hipStream_t stream) {
    if (M <= 0 || M > kQFoldAuxMaxM) return nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kQFoldAuxMaxDevs) return nullptr;
    QFoldAuxCache& cache = qfold_aux_cache();
    QFoldAux& a = cache.dev[dev];
    if (a.base != nullptr) return &a;
    std::lock_guard<std::mutex> lk(cache.mu);
    if (a.base != nullptr) return &a;

    const size_t cap_qblocks = static_cast<size_t>((kQFoldAuxMaxM + kQBlockRows - 1) / kQBlockRows);
    const size_t cap_q       = cap_qblocks * static_cast<size_t>(kQBlockRows);
    size_t off = 0;
    const size_t o_qn = off;
    off = qfold_align_up(off + cap_qblocks * static_cast<size_t>(qfold::kFoldQ12BytesPerQBlock));
    const size_t o_hs = off;
    off = qfold_align_up(off + cap_q * static_cast<size_t>(kIdxNumGroups) * sizeof(float));
    const size_t o_bi = off;
    off = qfold_align_up(off + cap_q * static_cast<size_t>(kIdxNumGroups) * sizeof(int32_t));
    const size_t o_me = off;
    off = qfold_align_up(off + cap_q * sizeof(qfold::QFoldQMeta));
    const size_t o_rs = off;
    off = qfold_align_up(off + cap_q * sizeof(qfold::QFoldResidual));
    const size_t o_tl = off;
    off = qfold_align_up(off + cap_q * sizeof(float));
    const size_t need = off;

    void* ptr = nullptr;
    if (hipMalloc(&ptr, need) != hipSuccess || ptr == nullptr) {
        if (ptr != nullptr) (void)hipFree(ptr);
        return nullptr;
    }
    if (hipMemsetAsync(ptr, 0, need, stream) != hipSuccess) {
        (void)hipFree(ptr);
        return nullptr;
    }
    uint8_t* b = static_cast<uint8_t*>(ptr);
    a.base       = ptr;
    a.bytes      = need;
    a.qf_qn      = b + o_qn;
    a.qf_half_sc = reinterpret_cast<float*>(b + o_hs);
    a.qf_bias    = reinterpret_cast<int32_t*>(b + o_bi);
    a.qf_meta    = reinterpret_cast<qfold::QFoldQMeta*>(b + o_me);
    a.qf_resid   = reinterpret_cast<qfold::QFoldResidual*>(b + o_rs);
    a.tau_lin    = reinterpret_cast<float*>(b + o_tl);
    return &a;
}

// ============================================================================
// Wave-28 #5 (W29-B3): Q-FOLD-EXACT 4->1 candidate fast path
// ============================================================================
// Returns:
//    0 : completed; d_cands / d_cand_cnt / d_overflow hold the Stage-2 exact
//        Q12 rescored shortlist (overflow rows stamped 0xFFFFFFFF for the
//        existing exact Q12 overflow-row rescue).
//   -1 : not eligible / scratch unavailable (caller runs the legacy Q12 path;
//        nothing in d_cands / d_cand_cnt / d_overflow has been modified).
//   >0 : HIP launch error (caller propagates).
int launch_qfold_candidate_path(
    const OpusK2ScanParams& params,
    const OpusK2ScratchLayout& lay,
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    OpusK2Cand*     d_cands,
    uint32_t*       d_cand_cnt,
    uint32_t*       d_overflow,
    hipStream_t     stream)
{
    const int      M        = params.M;
    const int      topk     = params.topk;
    const uint32_t topk_u   = static_cast<uint32_t>(topk);
    const uint32_t key_base = params.key_base;
    const uint32_t n_keys   = params.n_keys;

    const int budget_raw = opus_k2_qfold_topk_b_env();   // 4096 default, [2048, 8192]
    const uint32_t budget =
        (static_cast<uint64_t>(budget_raw) < static_cast<uint64_t>(params.cand_cap))
            ? static_cast<uint32_t>(budget_raw)
            : params.cand_cap;
    // Need enough slack above topk for the threshold-quantile window to center;
    // otherwise keep the legacy single-stage Q12 scan instead of mass rescues.
    if (budget < topk_u + (topk_u >> 3)) return -1;

    // W31-4: QFOLD-only sample_k selection & alias fit. Auto keeps 4096 up to
    // 196,608 keys (halves Stage-0 sample WMMA + hist work at 138K vs legacy
    // 8192); NEFON_DSA_QFOLD_SAMPLE_K>0 overrides in [1024, 8192]. Legacy
    // non-QFOLD callers keep opus_k2_pick_sample_k() unchanged.
    int eff_sample_k = opus_k2_pick_qfold_sample_k(n_keys);
    if (static_cast<size_t>(M) * static_cast<size_t>(eff_sample_k) * sizeof(float) >
        lay.cands_bytes) {
        const size_t max_fit_elems =
            lay.cands_bytes / (static_cast<size_t>(M) * sizeof(float));
        const size_t max_fit = (max_fit_elems > 0x7FFFFFFFULL)
            ? 0x7FFFFFFFULL : max_fit_elems;
        const int fit_k = static_cast<int>(max_fit) & ~15;
        if (fit_k < kQFoldSampleKMin) return -1;
        eff_sample_k = (fit_k < eff_sample_k) ? fit_k : eff_sample_k;
    }
    if (eff_sample_k <= 0) return -1;

    // Strided sample scores alias the caller-provided candidate rows (same
    // trick as the legacy warm-tau sample kernel; 0 extra VRAM).
    float* d_sample_scores = reinterpret_cast<float*>(d_cands);

    const QFoldAux* aux = qfold_get_aux(M, stream);
    if (aux == nullptr) return -1;

    // Center the folded-linear threshold inside the legal [topk, B] survivor
    // window so both under-topk and over-B rows (exact Q12 row rescue) stay rare.
    uint32_t rank_target = topk_u + (budget - topk_u) / 2u;
    if (rank_target > n_keys) rank_target = n_keys;
    if (rank_target == 0u) return -1;

    const uint32_t n_qblocks = static_cast<uint32_t>((M + kQBlockRows - 1) / kQBlockRows);

    // ---- 1. 4 -> 1 fold (kPositiveOnly) into packed 1-head Q12 layout ------
    hipError_t e = qfold::launch_qfold_fold_queries(
        params.d_iq, params.d_iw_scaled, M,
        12, 12, /*fold_positive_only=*/true,
        /*d_q_fold_f32=*/nullptr,
        aux->qf_qn, aux->qf_half_sc, aux->qf_bias, aux->qf_meta, aux->qf_resid,
        stream);
    if (e != hipSuccess) return static_cast<int>(e);

    // ---- 2. Folded-linear strided sample -> rank threshold tau_lin --------
    {
        const uint32_t sample_tiles = (static_cast<uint32_t>(eff_sample_k) + 15u) >> 4;
        const uint32_t max_wgs_per_qb = (sample_tiles + 3u) >> 2;
        uint32_t wgs_per_qb = (192u + n_qblocks - 1u) / n_qblocks;
        if (wgs_per_qb > max_wgs_per_qb) wgs_per_qb = max_wgs_per_qb;
        if (wgs_per_qb == 0u) wgs_per_qb = 1u;
        if (params.causal) {
            hipLaunchKernelGGL(
                (opus_k2_qfold_linear_sample_wmma_kernel<true>),
                dim3(n_qblocks * wgs_per_qb), dim3(128u), 0, stream,
                aux->qf_qn, aux->qf_half_sc, aux->qf_bias, params.d_idx_k_i4,
                params.d_vis_limit, M, params.past_len, key_base, n_keys,
                eff_sample_k, static_cast<int>(rank_target), wgs_per_qb, d_sample_scores);
        } else {
            hipLaunchKernelGGL(
                (opus_k2_qfold_linear_sample_wmma_kernel<false>),
                dim3(n_qblocks * wgs_per_qb), dim3(128u), 0, stream,
                aux->qf_qn, aux->qf_half_sc, aux->qf_bias, params.d_idx_k_i4,
                params.d_vis_limit, M, params.past_len, key_base, n_keys,
                eff_sample_k, static_cast<int>(rank_target), wgs_per_qb, d_sample_scores);
        }
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);

        // NOTE: opus_k2_sample_rank(topk, s_cnt, span, z) returns the UNSCALED
        // `topk` when z <= 0, so a tiny positive z is required to select the
        // mean-scaled sample rank floor(s_cnt * rank_target / span) + 2.
        constexpr float kQFoldSampleRankZ = 1e-3f;
        if (eff_sample_k <= 4096) {
            if (params.causal) {
                opus_k2_hist_tau_from_samples_kernel<true, 4096u>
                    <<<dim3(static_cast<unsigned>(M)), dim3(256u), 0, stream>>>(
                        d_sample_scores, params.d_vis_limit, M, params.past_len,
                        key_base, n_keys, eff_sample_k, static_cast<int>(rank_target),
                        kQFoldSampleRankZ, 0.0f, nullptr, aux->tau_lin);
            } else {
                opus_k2_hist_tau_from_samples_kernel<false, 4096u>
                    <<<dim3(static_cast<unsigned>(M)), dim3(256u), 0, stream>>>(
                        d_sample_scores, params.d_vis_limit, M, params.past_len,
                        key_base, n_keys, eff_sample_k, static_cast<int>(rank_target),
                        kQFoldSampleRankZ, 0.0f, nullptr, aux->tau_lin);
            }
        } else if (params.causal) {
            opus_k2_hist_tau_from_samples_kernel<true, kMaxWarmSample>
                <<<dim3(static_cast<unsigned>(M)), dim3(256u), 0, stream>>>(
                    d_sample_scores, params.d_vis_limit, M, params.past_len,
                    key_base, n_keys, eff_sample_k, static_cast<int>(rank_target),
                    kQFoldSampleRankZ, 0.0f, nullptr, aux->tau_lin);
        } else {
            opus_k2_hist_tau_from_samples_kernel<false, kMaxWarmSample>
                <<<dim3(static_cast<unsigned>(M)), dim3(256u), 0, stream>>>(
                    d_sample_scores, params.d_vis_limit, M, params.past_len,
                    key_base, n_keys, eff_sample_k, static_cast<int>(rank_target),
                    kQFoldSampleRankZ, 0.0f, nullptr, aux->tau_lin);
        }
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }

    // ---- 2b. Block alignment gate (all-low 16-row blocks => exact Q12) -----
    // NEFON_DSA_QFOLD_MIN_RHO <= 0 disables the gate entirely (0 launches,
    // 0 rejected rows -> identical work to the ungated fast path).
    {
        const float rho_min = opus_k2_qfold_min_rho_env();
        if (rho_min > 0.0f) {
            opus_k2_qfold_alignment_gate_kernel
                <<<dim3(n_qblocks), dim3(512u), 0, stream>>>(
                    params.d_iq, params.d_iw_scaled, aux->tau_lin, rho_min, M);
            e = hipGetLastError();
            if (e != hipSuccess) return static_cast<int>(e);
        }
    }

    // ---- 3. Stage-1 folded-linear screen (W31-4 MQ key-tile amortization) --
    {
        // NEFON_DSA_QFOLD_MQ: 16 = classic 1-qblock kernel (kill-switch),
        // 32 = 2 adjacent 16-query blocks per key-tile load (default),
        // 64 = 4 adjacent blocks. Each group loads each key tile ONCE.
        const int mq_req = opus_k2_qfold_mq_env();
        const int mq_blocks = (mq_req >= 64) ? 4 : ((mq_req >= 32) ? 2 : 1);
        const uint32_t n_groups =
            (n_qblocks + static_cast<uint32_t>(mq_blocks) - 1u) /
            static_cast<uint32_t>(mq_blocks);
        const uint32_t n_tiles = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                                 static_cast<uint32_t>(kKeyTileRows);
        constexpr uint32_t kTargetWgs = 768u;
        const uint32_t max_wgs_per_group =
            (n_tiles + static_cast<uint32_t>(kWavesPerWg) - 1u) /
            static_cast<uint32_t>(kWavesPerWg);
        uint32_t wgs_per_group = (kTargetWgs + n_groups - 1u) / n_groups;
        if (wgs_per_group > max_wgs_per_group) wgs_per_group = max_wgs_per_group;
        if (wgs_per_group == 0u) wgs_per_group = 1u;

        qfold::QFoldLaunchParams p{};
        p.qf_qn         = aux->qf_qn;
        p.qf_half_sc    = aux->qf_half_sc;
        p.qf_bias       = aux->qf_bias;
        p.qf_meta       = aux->qf_meta;
        p.qf_resid      = aux->qf_resid;
        p.idx_k_i4      = params.d_idx_k_i4;
        p.tau           = aux->tau_lin;
        p.vis_limit     = params.d_vis_limit;
        p.M             = M;
        p.past_len      = params.past_len;
        p.key_base      = key_base;
        p.n_keys        = n_keys;
        p.cand_cap      = params.cand_cap;   // caller candidate row stride
        p.wgs_per_qb    = wgs_per_group;     // WGs per qblock (mq=1) or per group
        p.q_bits        = 12;
        p.fold_q_bits   = 12;
        p.causal        = params.causal;
        p.certified     = false;             // Fast-Linear kPositiveOnly mode
        p.fused_rescore = false;             // separate gather-rescore Stage 2
        p.mq_blocks     = mq_blocks;
        p.cands         = d_cands;
        p.cand_cnt      = d_cand_cnt;
        p.overflow      = d_overflow;
        e = qfold::launch_qfold_stage1(p, stream);
        if (e != hipSuccess) return static_cast<int>(e);
    }

    // ---- 4. Stage-1 candidate budget guard (overflow => exact row rescue) --
    {
        const unsigned grid = static_cast<unsigned>((M + 255) / 256);
        opus_k2_qfold_budget_check_kernel<<<dim3(grid), dim3(256u), 0, stream>>>(
            d_cand_cnt, d_overflow, budget, M);
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }

    // ---- 5. Stage-2 exact 4-head ReLU Q12 rescore of the shortlist ---------
    {
        constexpr uint32_t kTargetStage2Wgs = 384u; // 8 CTAs/WGP * 48 WGPs
        if (opus_k2_qfold_stage2_exact_row_env_enabled()) {
            const uint32_t n_q4 = (static_cast<uint32_t>(M) + static_cast<uint32_t>(kWavesPerWg) - 1u) /
                                  static_cast<uint32_t>(kWavesPerWg);
            const uint32_t tiles_per_q = (budget + 31u) >> 5;
            uint32_t wgs_per_q4 = (kTargetStage2Wgs + n_q4 - 1u) / n_q4;
            if (wgs_per_q4 > tiles_per_q) wgs_per_q4 = tiles_per_q;
            if (wgs_per_q4 == 0u) wgs_per_q4 = 1u;
            opus_k2_qfold_stage2_gather_rescore_exact_row_kernel<12>
                <<<dim3(n_q4 * wgs_per_q4), dim3(128u), 0, stream>>>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, params.d_idx_k_i4,
                    d_cand_cnt, M, params.cand_cap, budget, tiles_per_q, wgs_per_q4, d_cands);
        } else {
            const uint32_t tiles_per_q =
                (budget + 16u * static_cast<uint32_t>(kWavesPerWg) - 1u) /
                (16u * static_cast<uint32_t>(kWavesPerWg));
            uint32_t wgs_per_qb = (kTargetStage2Wgs + n_qblocks - 1u) / n_qblocks;
            if (wgs_per_qb > tiles_per_q) wgs_per_qb = tiles_per_q;
            if (wgs_per_qb == 0u) wgs_per_qb = 1u;
            opus_k2_qfold_stage2_gather_rescore_kernel<12>
                <<<dim3(n_qblocks * wgs_per_qb), dim3(128u), 0, stream>>>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, params.d_idx_k_i4,
                    d_cand_cnt, M, params.cand_cap, budget, tiles_per_q, wgs_per_qb, d_cands);
        }
        e = hipGetLastError();
        if (e != hipSuccess) return static_cast<int>(e);
    }
    return 0;
}

template <int Q_BITS>
int launch_prep_impl(
    const float* d_iq,
    const float* d_iw_scaled,
    int          M,
    uint8_t*     d_qn,
    float*       d_q_half_sc,
    int32_t*     d_q_bias,
    float*       d_w_copy,
    uint32_t*    d_cand_cnt_zero,
    uint32_t*    d_overflow_zero,
    uint32_t*    d_tie_cnt_zero,
    uint32_t*    d_tau_init_ff,
    hipStream_t  stream)
{
    const int n_qblocks = (M + kQBlockRows - 1) / kQBlockRows;
    const int aligned_m = n_qblocks * kQBlockRows;
    hipLaunchKernelGGL(
        (opus_k2_prep_q_i4_kernel<Q_BITS>),
        dim3(static_cast<unsigned int>(aligned_m)),
        dim3(128u),
        0,
        stream,
        d_iq, d_iw_scaled, M, d_qn, d_q_half_sc, d_q_bias, d_w_copy,
        d_cand_cnt_zero, d_overflow_zero, d_tie_cnt_zero, d_tau_init_ff);
    return static_cast<int>(hipGetLastError());
}

template <int Q_BITS, bool CAUSAL, bool PIGEON = false>
int launch_warm_tau_sample_wmma_impl(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    bool            use_recent_min,
    int             sample_k,
    int             topk,
    float           tau_margin,
    float*          d_sample_scores,
    uint32_t*       d_tau_u32_preinit,
    float*          d_tau_out,
    hipStream_t     stream,
    float           rank_z,
    const uint32_t* d_slab_orig_base = nullptr,
    int             num_compact_slabs = 0)
{
    const uint32_t n_qblocks = static_cast<uint32_t>((M + kQBlockRows - 1) / kQBlockRows);
    const int eff_sample_k = (sample_k > kMaxWarmSample) ? kMaxWarmSample : sample_k;
    const uint32_t max_tiles = static_cast<uint32_t>(((eff_sample_k > topk ? eff_sample_k : topk) + 15) / 16);
    const uint32_t max_wgs_per_qb = (max_tiles + 3u) / 4u;
    uint32_t wgs_per_qb = (192u + n_qblocks - 1u) / n_qblocks;
    if (wgs_per_qb > max_wgs_per_qb) wgs_per_qb = max_wgs_per_qb;
    if (wgs_per_qb == 0u) wgs_per_qb = 1u;

    hipLaunchKernelGGL(
        (opus_k2_warm_tau_sample_wmma_kernel<Q_BITS, CAUSAL, PIGEON>),
        dim3(n_qblocks * wgs_per_qb),
        dim3(128u),
        0,
        stream,
        d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_vis_limit, d_idx_k_i4, d_seed_keys,
        M, past_len, key_base, n_keys, seed_k, seed_row_stride, use_recent_min,
        eff_sample_k, topk, wgs_per_qb, d_sample_scores, d_tau_u32_preinit,
        d_slab_orig_base, num_compact_slabs);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    if (eff_sample_k <= 4096) {
        hipLaunchKernelGGL(
            (opus_k2_hist_tau_from_samples_kernel<CAUSAL, 4096u, PIGEON>),
            dim3(static_cast<unsigned int>(M)),
            dim3(256u),
            0,
            stream,
            d_sample_scores, d_vis_limit, M, past_len, key_base, n_keys,
            eff_sample_k, topk, rank_z, tau_margin, d_tau_u32_preinit, d_tau_out,
            d_slab_orig_base, num_compact_slabs);
    } else {
        hipLaunchKernelGGL(
            (opus_k2_hist_tau_from_samples_kernel<CAUSAL, static_cast<uint32_t>(kMaxWarmSample), PIGEON>),
            dim3(static_cast<unsigned int>(M)),
            dim3(256u),
            0,
            stream,
            d_sample_scores, d_vis_limit, M, past_len, key_base, n_keys,
            eff_sample_k, topk, rank_z, tau_margin, d_tau_u32_preinit, d_tau_out,
            d_slab_orig_base, num_compact_slabs);
    }
    return static_cast<int>(hipGetLastError());
}

template <int Q_BITS, bool CAUSAL>
int launch_warm_tau_impl(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             topk,
    float           tau_margin,
    float*          d_tau_out,
    hipStream_t     stream)
{
    hipLaunchKernelGGL(
        (opus_k2_warm_tau_from_indices_kernel<Q_BITS, CAUSAL>),
        dim3(static_cast<unsigned int>(M)),
        dim3(128u),
        0,
        stream,
        d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
        M, past_len, key_base, n_keys, seed_k, topk, tau_margin, d_tau_out);
    return static_cast<int>(hipGetLastError());
}

template <int Q_BITS, bool CAUSAL>
int launch_warm_tau_recent_wmma_impl(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint32_t* d_vis_limit,
    const uint8_t*  d_idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             topk,
    float           tau_margin,
    float*          d_tau_out,
    hipStream_t     stream)
{
    const uint32_t n_qblocks = static_cast<uint32_t>((M + kQBlockRows - 1) / kQBlockRows);
    hipLaunchKernelGGL(
        (opus_k2_warm_tau_recent_wmma_kernel<Q_BITS, CAUSAL>),
        dim3(n_qblocks),
        dim3(256u),
        0,
        stream,
        d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_vis_limit, d_idx_k_i4,
        M, past_len, key_base, n_keys, topk, tau_margin, d_tau_out);
    return static_cast<int>(hipGetLastError());
}

template <int Q_BITS, bool CAUSAL>
int launch_warm_tau_hist_impl(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    int             recent_window_k,
    int             topk,
    float           tau_margin,
    float*          d_tau_out,
    hipStream_t     stream)
{
    hipLaunchKernelGGL(
        (opus_k2_warm_tau_hist_kernel<Q_BITS, CAUSAL>),
        dim3(static_cast<unsigned int>(M)),
        dim3(256u),
        0,
        stream,
        d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
        M, past_len, key_base, n_keys, seed_k, seed_row_stride, recent_window_k, topk, tau_margin, d_tau_out);
    return static_cast<int>(hipGetLastError());
}

template <bool CAUSAL>
__global__ __launch_bounds__(128, 4)
void opus_k2_overflow_qblock_fallback_wmma_compact_kernel(
    const uint8_t*    __restrict__ qn_base,
    const float*      __restrict__ q_half_sc_base,
    const int32_t*    __restrict__ q_bias_base,
    const float*      __restrict__ w_copy,
    const uint8_t*    __restrict__ idx_k_i4,
    const uint32_t*   __restrict__ vis_limit,
    OpusK2Cand*       __restrict__ d_cands,
    const uint32_t*   __restrict__ d_cand_cnt,
    const uint32_t*   __restrict__ d_overflow,
    uint32_t          cand_cap,
    int               M,
    int               past_len,
    uint32_t          key_base,
    uint32_t          n_keys,
    int               topk,
    int32_t*          __restrict__ d_topk_idx,
    int32_t*          __restrict__ d_topk_counts,
    const uint32_t*   __restrict__ slab_orig_base,
    uint32_t          num_compact_slabs,
    bool              lpt_desc = false)
{
    if (d_overflow == nullptr || *d_overflow == 0u) return;

    const uint32_t qb   = CAUSAL
        ? opus_k2_map_lpt_idx(static_cast<uint32_t>(blockIdx.x), static_cast<uint32_t>(gridDim.x), lpt_desc)
        : static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;
    const int      base_q = static_cast<int>(qb) * kQBlockRows;
    const uint32_t key_end = key_base + n_keys;

    __shared__ __align__(16) uint8_t s_q[k2_lds_bytes<12>()];
    __shared__ uint32_t s_hist_lds[256];
    __shared__ uint32_t s_warp_tot[4];
    __shared__ uint32_t s_need_mask;
    __shared__ uint32_t s_cands_mask;
    __shared__ uint32_t s_multi_mask;
    __shared__ uint32_t s_cut[16];
    __shared__ uint32_t s_tie[16];
    __shared__ uint32_t s_tie_cnt[16];
    __shared__ uint32_t s_prefix[16];
    __shared__ uint32_t s_mask[16];
    __shared__ uint32_t s_cur_prefix[16];
    __shared__ uint32_t s_cur_mask[16];
    __shared__ int32_t  s_rem[16];
    __shared__ int32_t  s_out[16];
    __shared__ uint32_t s_v_max;

    if (tid == 0) {
        uint32_t nm = 0u;
        uint32_t vmax = key_base;
        for (int r = 0; r < kQBlockRows; ++r) {
            const int qg = base_q + r;
            if (qg >= M) break;
            if (d_cand_cnt[qg] != 0xFFFFFFFFu) continue;
            const uint32_t vq = CAUSAL
                ? ((vis_limit != nullptr) ? vis_limit[qg] : static_cast<uint32_t>(past_len + qg + 1))
                : key_end;
            if constexpr (false) {
                const uint32_t hi = (vq < key_end) ? vq : key_end;
                const uint32_t len = (hi > key_base) ? (hi - key_base) : 0u;
                if (topk <= 0 || (CAUSAL && static_cast<int>(vq) <= topk)) {
                    d_topk_counts[qg] = (topk <= 0) ? 0 : static_cast<int32_t>(vq);
                } else if (len <= static_cast<uint32_t>(topk)) {
                    int32_t* out_r = d_topk_idx + static_cast<size_t>(qg) * static_cast<size_t>(topk);
                    for (uint32_t i = 0u; i < len; ++i) out_r[i] = static_cast<int32_t>(key_base + i);
                    d_topk_counts[qg] = static_cast<int32_t>(len);
                } else {
                    nm |= (1u << r);
                    if (hi > vmax) vmax = hi;
                }
            } else {
                uint32_t len = 0u;
                uint32_t hi = key_base;
                for (uint32_t c = key_base; c < key_end; ) {
                    const uint32_t sb = c >> 12;
                    if (sb >= num_compact_slabs) break;
                    const uint32_t orig_c = slab_orig_base[sb] + (c & 4095u);
                    const uint32_t slab_end = min(key_end, (sb + 1u) << 12);
                    const uint32_t slab_len = slab_end - c;
                    if (!CAUSAL || orig_c + slab_len <= vq) {
                        len += slab_len;
                        hi = slab_end;
                    } else if (orig_c < vq) {
                        const uint32_t take = vq - orig_c;
                        len += take;
                        hi = c + take;
                        break;
                    } else {
                        break;
                    }
                    c = slab_end;
                }
                if (topk <= 0 || (CAUSAL && static_cast<int>(vq) <= topk)) {
                    d_topk_counts[qg] = (topk <= 0) ? 0 : static_cast<int32_t>(vq);
                } else if (len <= static_cast<uint32_t>(topk)) {
                    int32_t* out_r = d_topk_idx + static_cast<size_t>(qg) * static_cast<size_t>(topk);
                    uint32_t w = 0u;
                    for (uint32_t c = key_base; c < key_end && w < len; ++c) {
                        const uint32_t ok = k2_remap_compact_key(c, slab_orig_base, num_compact_slabs);
                        if (!CAUSAL || ok < vq) out_r[w++] = static_cast<int32_t>(ok);
                    }
                    d_topk_counts[qg] = static_cast<int32_t>(w);
                } else {
                    nm |= (1u << r);
                    if (hi > vmax) vmax = hi;
                }
            }
            s_out[r] = 0;
            s_tie_cnt[r] = 0u;
            s_cut[r] = 0u;
            s_tie[r] = 0u;
            s_rem[r] = 0;
            s_prefix[r] = 0u;
            s_mask[r] = 0u;
        }
        s_need_mask = nm;
        s_cands_mask = 0u;
        s_multi_mask = 0u;
        s_v_max = vmax;
    }
    __syncthreads();

    const uint32_t need_mask = s_need_mask;
    if (need_mask == 0u) return;

    k2_load_qb_to_lds_128<12>(qn_base, q_half_sc_base, q_bias_base, w_copy, M, qb, tid, s_q);
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((need_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        uint32_t* rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
        for (uint32_t b = static_cast<uint32_t>(tid); b < 2048u; b += 128u) {
            rh[b] = 0u;
        }
    }
    __threadfence_block();
    __syncthreads();

    const int q_global_i = base_q + row;
    const bool q_active = (q_global_i < M);
    const uint32_t q_global = static_cast<uint32_t>(q_global_i);
    const bool q_need = q_active && (((need_mask >> row) & 1u) != 0u);
    const uint32_t vq = q_active
        ? (CAUSAL
            ? ((vis_limit != nullptr) ? vis_limit[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : key_end)
        : key_base;
    const uint32_t hi_max = s_v_max;
    const uint32_t n_tiles = (hi_max > key_base) ? ((hi_max - key_base + 15u) >> 4) : 0u;
    uint32_t* my_rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap));

    const K2BufRsrc k_rsrc = k2_make_buf_rsrc(idx_k_i4);
    // Pass 1: 11-bit MSB histogram across all overflowed rows in qb simultaneously (WMMA!).
    for (uint32_t t = static_cast<uint32_t>(wave); t < n_tiles; t += 4u) {
        const uint32_t tile_abs = key_base + (t << 4);
        const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
        const bool k_valid = (k_abs < key_end);
        float sum[8];
        k2_wmma_score_tile<12>(
            s_q, k_rsrc, k_abs, k_valid, row, hi16, sum);
        if (q_need) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                const uint32_t orig_key = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                if (key_abs < key_end && (!CAUSAL || orig_key < vq)) {
                    atomicAdd(&my_rh[k2_f32_to_sortable_u32(sum[v]) >> 21], 1u);
                }
            }
        }
    }
    __threadfence_block();
    __syncthreads();

    // Find 11-bit cut bin per overflowed row.
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((need_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        uint32_t* rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
        uint32_t cut_b = 0u, gt_c = 0u;
        bool found = false;
        k2_find_cut_bin11_desc_128(rh, s_warp_tot, tid, static_cast<uint32_t>(topk), cut_b, gt_c, found);
        if (found) {
            const int32_t rem = topk - static_cast<int32_t>(gt_c);
            const uint32_t tie = rh[cut_b];
            s_cut[r] = cut_b;
            s_rem[r] = rem;
            s_tie[r] = tie;
            if (rem > 0) {
                if (tie <= cand_cap) {
                    atomicOr(&s_cands_mask, (1u << r));
                } else {
                    atomicOr(&s_multi_mask, (1u << r));
                    s_prefix[r] = cut_b << 21;
                    s_mask[r]   = 0xFFE00000u;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t cands_mask = s_cands_mask;
    uint32_t multi_mask = s_multi_mask;
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((multi_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        uint32_t* rh = reinterpret_cast<uint32_t*>(d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
        for (uint32_t b = static_cast<uint32_t>(tid); b < 256u; b += 128u) rh[b] = 0u;
    }
    __threadfence_block();
    __syncthreads();

    const bool q_in_cands = q_active && (((cands_mask >> row) & 1u) != 0u);
    const bool q_in_multi = q_active && (((multi_mask >> row) & 1u) != 0u);
    const uint32_t my_cut11 = s_cut[row];
    int32_t* my_out_idx = d_topk_idx + static_cast<size_t>(q_global) * static_cast<size_t>(topk);
    OpusK2Cand* my_cands = d_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);

    // Pass 2: emit bin > cut11 directly; collect bin == cut11 into d_cands (cands_mask)
    //         OR accumulate pass-0 8-bit hist (multi_mask) (WMMA!).
    for (uint32_t t = static_cast<uint32_t>(wave); t < n_tiles; t += 4u) {
        const uint32_t tile_abs = key_base + (t << 4);
        const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
        const bool k_valid = (k_abs < key_end);
        float sum[8];
        k2_wmma_score_tile<12>(
            s_q, k_rsrc, k_abs, k_valid, row, hi16, sum);
        if (q_need) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                const uint32_t orig_key = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                if (key_abs < key_end && (!CAUSAL || orig_key < vq)) {
                    const uint32_t sk = k2_f32_to_sortable_u32(sum[v]);
                    const uint32_t bin = sk >> 21;
                    if (bin > my_cut11) {
                        const int pos = atomicAdd(&s_out[row], 1);
                        if (pos < topk) my_out_idx[pos] = static_cast<int32_t>(orig_key);
                    } else if (bin == my_cut11) {
                        if (q_in_cands) {
                            const uint32_t ep = atomicAdd(&s_tie_cnt[row], 1u);
                            if (ep < cand_cap) {
                                OpusK2Cand e;
                                e.key = orig_key;
                                e.score = sum[v];
                                my_cands[ep] = e;
                            }
                        } else if (q_in_multi) {
                            atomicAdd(&my_rh[(sk >> 13) & 0xFFu], 1u);
                        }
                    }
                }
            }
        }
    }
    __threadfence_block();
    __syncthreads();

    // Finish cands_mask rows (exact 3-pass 8/8/5-bit + O(n) ascending-key radix over d_cands, 0 extra WMMA!).
    const int      shifts[3]    = {13, 5, 0};
    const uint32_t bin_masks[3] = {0xFFu, 0xFFu, 0x1Fu};
    const int      max_bins[3]  = {255, 255, 31};
    for (int r = 0; r < kQBlockRows; ++r) {
        if (((cands_mask >> r) & 1u) == 0u) continue;
        const int qg = base_q + r;
        OpusK2Cand* cr = d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap);
        int32_t* orow = d_topk_idx + static_cast<size_t>(qg) * static_cast<size_t>(topk);
        const uint32_t eq_cnt = (s_tie_cnt[r] < cand_cap) ? s_tie_cnt[r] : cand_cap;
        uint32_t pfx = s_cut[r] << 21;
        uint32_t msk = 0xFFE00000u;
        int32_t  rem = s_rem[r];
        uint32_t exact_ties = 0u;
        for (int pass = 0; pass < 3 && rem > 0; ++pass) {
            for (int b = tid; b < 256; b += 128) s_hist_lds[b] = 0u;
            __syncthreads();
            const int sh = shifts[pass];
            const uint32_t bm = bin_masks[pass];
            const int mb = max_bins[pass];
            for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                const uint32_t sk = k2_f32_to_sortable_u32(cr[i].score);
                if ((sk & msk) == pfx) atomicAdd(&s_hist_lds[(sk >> sh) & bm], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                int cut = 0;
                for (int b = mb; b >= 0; --b) {
                    if (static_cast<int32_t>(acc + s_hist_lds[b]) >= rem) {
                        cut = b;
                        break;
                    }
                    acc += s_hist_lds[b];
                }
                s_cut[r] = static_cast<uint32_t>(cut);
                s_rem[r] = rem - static_cast<int32_t>(acc);
                if (pass == 2) s_tie[r] = s_hist_lds[cut];
            }
            __syncthreads();
            const int cb = static_cast<int>(s_cut[r]);
            if (cb < mb) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                    const OpusK2Cand c = cr[i];
                    const uint32_t sk = k2_f32_to_sortable_u32(c.score);
                    if ((sk & msk) == pfx && static_cast<int>((sk >> sh) & bm) > cb) {
                        const int pos = atomicAdd(&s_out[r], 1);
                        if (pos < topk) orow[pos] = static_cast<int32_t>(c.key);
                    }
                }
                __syncthreads();
            }
            pfx |= (static_cast<uint32_t>(cb) << sh);
            msk |= (bm << sh);
            rem = s_rem[r];
            exact_ties = s_tie[r];
        }
        const int32_t out0 = s_out[r];
        if (out0 < topk) {
            const int32_t need = topk - out0;
            if (exact_ties <= static_cast<uint32_t>(need)) {
                for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                    const OpusK2Cand c = cr[i];
                    if (k2_f32_to_sortable_u32(c.score) == pfx) {
                        const int pos = atomicAdd(&s_out[r], 1);
                        if (pos < topk) orow[pos] = static_cast<int32_t>(c.key);
                    }
                }
                __syncthreads();
            } else {
                // O(eq_cnt) 4-pass 8-bit MSB->LSB ascending key radix.
                uint32_t kpfx = 0u, kmsk = 0u;
                int32_t krem = need;
                for (int kp = 0; kp < 4 && krem > 0; ++kp) {
                    const int sh = 24 - kp * 8;
                    for (int b = tid; b < 256; b += 128) s_hist_lds[b] = 0u;
                    __syncthreads();
                    for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                        const OpusK2Cand c = cr[i];
                        if (k2_f32_to_sortable_u32(c.score) == pfx && (c.key & kmsk) == kpfx) {
                            atomicAdd(&s_hist_lds[(c.key >> sh) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t acc = 0u;
                        int cut = 255;
                        for (int b = 0; b < 256; ++b) {
                            if (static_cast<int32_t>(acc + s_hist_lds[b]) >= krem) {
                                cut = b;
                                break;
                            }
                            acc += s_hist_lds[b];
                        }
                        s_cut[r] = static_cast<uint32_t>(cut);
                        s_rem[r] = krem - static_cast<int32_t>(acc);
                    }
                    __syncthreads();
                    const uint32_t cb = s_cut[r];
                    for (uint32_t i = static_cast<uint32_t>(tid); i < eq_cnt; i += 128u) {
                        const OpusK2Cand c = cr[i];
                        if (k2_f32_to_sortable_u32(c.score) == pfx && (c.key & kmsk) == kpfx) {
                            const uint32_t kb = (c.key >> sh) & 0xFFu;
                            if (kb < cb || (kp == 3 && kb == cb)) {
                                const int pos = atomicAdd(&s_out[r], 1);
                                if (pos < topk) orow[pos] = static_cast<int32_t>(c.key);
                            }
                        }
                    }
                    __syncthreads();
                    kpfx |= (cb << sh);
                    kmsk |= (0xFFu << sh);
                    krem = s_rem[r];
                }
            }
        }
    }

    // Finish multi_mask rows (<= 3 extra WMMA passes, only when > cand_cap keys land in ONE 11-bit bin!).
    for (int pass = 0; pass < 3 && multi_mask != 0u; ++pass) {
        const int sh = shifts[pass];
        const uint32_t bm = bin_masks[pass];
        const int mb = max_bins[pass];
        const int nsh = (pass < 2) ? shifts[pass + 1] : 0;
        const uint32_t nbm = (pass < 2) ? bin_masks[pass + 1] : 0u;

        if (tid == 0) {
            for (int r = 0; r < kQBlockRows; ++r) {
                if (((multi_mask >> r) & 1u) == 0u) continue;
                const int qg = base_q + r;
                const uint32_t* rh = reinterpret_cast<const uint32_t*>(
                    d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
                uint32_t acc = 0u;
                int cut = 0;
                const int32_t rem_cur = s_rem[r];
                for (int b = mb; b >= 0; --b) {
                    if (static_cast<int32_t>(acc + rh[b]) >= rem_cur) {
                        cut = b;
                        break;
                    }
                    acc += rh[b];
                }
                s_cur_prefix[r] = s_prefix[r];
                s_cur_mask[r]   = s_mask[r];
                s_cut[r]        = static_cast<uint32_t>(cut);
                s_rem[r]        = rem_cur - static_cast<int32_t>(acc);
                s_prefix[r]     = s_cur_prefix[r] | (static_cast<uint32_t>(cut) << sh);
                s_mask[r]       = s_cur_mask[r] | (bm << sh);
                s_tie_cnt[r]    = 0u;
            }
        }
        __syncthreads();

        if (pass < 2) {
            for (int r = 0; r < kQBlockRows; ++r) {
                if (((multi_mask >> r) & 1u) == 0u) continue;
                const int qg = base_q + r;
                uint32_t* rh = reinterpret_cast<uint32_t*>(
                    d_cands + static_cast<size_t>(qg) * static_cast<size_t>(cand_cap));
                for (uint32_t b = static_cast<uint32_t>(tid); b < 256u; b += 128u) rh[b] = 0u;
            }
            __threadfence_block();
            __syncthreads();
        }

        const bool q_m = q_active && (((multi_mask >> row) & 1u) != 0u);
        const uint32_t cpfx = s_cur_prefix[row];
        const uint32_t cmsk = s_cur_mask[row];
        const uint32_t cb   = s_cut[row];

        for (uint32_t t = static_cast<uint32_t>(wave); t < n_tiles; t += 4u) {
            const uint32_t tile_abs = key_base + (t << 4);
            const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
            const bool k_valid = (k_abs < key_end);
            float sum[8];
            k2_wmma_score_tile<12>(
                s_q, k_rsrc, k_abs, k_valid, row, hi16, sum);
            if (q_m) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    const uint32_t orig_key = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                    if (key_abs < key_end && (!CAUSAL || orig_key < vq)) {
                        const uint32_t sk = k2_f32_to_sortable_u32(sum[v]);
                        if ((sk & cmsk) == cpfx) {
                            const uint32_t b = (sk >> sh) & bm;
                            if (b > cb) {
                                const int pos = atomicAdd(&s_out[row], 1);
                                if (pos < topk) my_out_idx[pos] = static_cast<int32_t>(orig_key);
                            } else if (b == cb && pass < 2) {
                                // (pass 2 exact ties are emitted by the monotone pass below.)
                                atomicAdd(&my_rh[(sk >> nsh) & nbm], 1u);
                            }
                        }
                    }
                }
            }
        }
        __threadfence_block();
        __syncthreads();
    }

    // W19-6: emit the exact-cut ties of multi_mask rows in strictly ascending key order.
    // The workgroup advances over the key range in 4-tile groups (wave w scores tile
    // 4*g + w), so after one barrier every row knows the tie count of all 4 tiles and can
    // grant its remaining tie slots to the lowest tiles first, lowest tile positions first.
    // Ties are written straight into the tail of the output row (the strictly-greater keys
    // occupy [0, topk - need)), which replaces the former atomic-arrival-order emission
    // (a nondeterministic subset on 100%-tied rows) by the deterministic lowest-index ties.
    if (multi_mask != 0u) {
        // W19-6 monotone exact-tie pass reuses dead s_hist_lds[256] (0 extra LDS bytes).
        uint32_t* s_gtake = s_hist_lds;
        uint32_t* s_gbase = s_hist_lds + (kWavesPerWg * kQBlockRows);
        const bool q_m = q_active && (((multi_mask >> row) & 1u) != 0u);
        const uint32_t target_sk = s_prefix[row];
        const uint32_t need_r = static_cast<uint32_t>(s_rem[row] > 0 ? s_rem[row] : 0);
        auto ties_pending = [&]() -> bool {
            for (int r = 0; r < kQBlockRows; ++r) {
                if (((multi_mask >> r) & 1u) != 0u) {
                    const uint32_t need = static_cast<uint32_t>(s_rem[r] > 0 ? s_rem[r] : 0);
                    if (s_tie_cnt[r] < need) return true;
                }
            }
            return false;
        };
        for (uint32_t t0 = 0u; t0 < n_tiles && ties_pending(); t0 += 4u) {
            const uint32_t t = t0 + static_cast<uint32_t>(wave);
            const uint32_t tile_abs = key_base + (t << 4);
            uint32_t m8 = 0u;
            if (t < n_tiles) {
                const uint32_t k_abs = tile_abs + static_cast<uint32_t>(row);
                float sum[8];
                k2_wmma_score_tile<12>(
                    s_q, k_rsrc, k_abs, k_abs < key_end, row, hi16, sum);
                if (q_m) {
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                        const uint32_t orig_key = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                        if (key_abs < key_end && (!CAUSAL || orig_key < vq) &&
                            k2_f32_to_sortable_u32(sum[v]) == target_sk) {
                            m8 |= (1u << v);
                        }
                    }
                }
            }
            const uint32_t n8 = static_cast<uint32_t>(__popc(m8));
            const uint32_t pair_n = n8 + static_cast<uint32_t>(__shfl_xor(static_cast<int>(n8), 16, 32));
            const uint32_t peer_m8 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(m8), 16, 32));
            if (hi16 == 0) s_gtake[(wave << 4) + row] = pair_n;
            __syncthreads();
            if (tid < kQBlockRows && ((multi_mask >> tid) & 1u) != 0u) {
                s_tie_cnt[tid] = k2_group_tie_alloc(
                    static_cast<uint32_t>(s_rem[tid] > 0 ? s_rem[tid] : 0), s_tie_cnt[tid],
                    tid, s_gtake, s_gbase);
            }
            __syncthreads();
            const uint32_t take = s_gtake[(wave << 4) + row];
            if (take != 0u) {
                uint32_t rank_pack = 0u;
                uint32_t keep = k2_tile_lowest_take_bits(m8, peer_m8, hi16, take, rank_pack);
                // Ties own the output tail [topk - need, topk); strictly-greater keys never enter it.
                const uint32_t base = static_cast<uint32_t>(topk - static_cast<int32_t>(need_r)) +
                                      s_gbase[(wave << 4) + row];
                while (keep != 0u) {
                    const uint32_t bit = keep & (0u - keep);
                    keep ^= bit;
                    const int v = __ffs(static_cast<int>(bit)) - 1;
                    const uint32_t rank = (rank_pack >> (v << 2)) & 0xFu;
                    const uint32_t key_abs = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                    my_out_idx[base + rank] = static_cast<int32_t>(
                        k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs));
                }
            }
            __syncthreads();
        }
        if (tid < kQBlockRows && ((multi_mask >> tid) & 1u) != 0u) {
            s_out[tid] += static_cast<int32_t>(s_tie_cnt[tid]);
        }
        __syncthreads();
    }

    if (tid < 16) {
        if (((need_mask >> tid) & 1u) != 0u) {
            const int qg = base_q + tid;
            d_topk_counts[qg] = min(s_out[tid], topk);
        }
    }
}


template <int Q_BITS, bool CAUSAL>
int launch_overflow_fallback_impl(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const uint32_t* d_vis_limit,
    OpusK2Cand*     d_cands,
    const uint32_t* d_cand_cnt,
    const uint32_t* d_overflow,
    uint32_t        cand_cap,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             topk,
    int32_t*        d_topk_idx,
    int32_t*        d_topk_counts,
    hipStream_t     stream,
    const uint32_t* d_slab_orig_base = nullptr,
    uint32_t        num_compact_slabs = 0u)
{
    if constexpr (Q_BITS == 12) {
        if (d_slab_orig_base != nullptr && num_compact_slabs > 0u) {
            hipLaunchKernelGGL(
                (opus_k2_overflow_qblock_fallback_wmma_compact_kernel<CAUSAL>),
                dim3(static_cast<unsigned int>((M + kQBlockRows - 1) / kQBlockRows)),
                dim3(128u),
                0,
                stream,
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_vis_limit,
                d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len, key_base, n_keys,
                topk, d_topk_idx, d_topk_counts, d_slab_orig_base, num_compact_slabs,
                CAUSAL && opus_k2_lpt_desc_env_cached());
            return static_cast<int>(hipGetLastError());
        }
    }
    hipLaunchKernelGGL(
        (opus_k2_overflow_qblock_fallback_wmma_kernel<Q_BITS, CAUSAL>),
        dim3(static_cast<unsigned int>((M + kQBlockRows - 1) / kQBlockRows)),
        dim3(128u),
        0,
        stream,
        d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_vis_limit,
        d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len, key_base, n_keys,
        topk, d_topk_idx, d_topk_counts,
        CAUSAL && opus_k2_lpt_desc_env_cached());
    return static_cast<int>(hipGetLastError());
}

template <int Q_BITS, bool CAUSAL, bool EMIT_DENSE>
int launch_scan_impl(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const float*    d_tau,
    const uint32_t* d_vis,
    const uint8_t*  d_idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    float           tau_margin,
    OpusK2Cand*     d_out_cands,
    uint32_t*       d_cand_cnt,
    uint32_t*       d_overflow,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    float*          d_dense_scores,
    size_t          score_stride,
    hipStream_t     stream)
{
    const uint32_t n_qblocks = static_cast<uint32_t>((M + kQBlockRows - 1) / kQBlockRows);
    const uint32_t n_tiles   = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                               static_cast<uint32_t>(kKeyTileRows);
    if (n_qblocks == 0u || n_tiles == 0u) return 0;

    // Target 768 WGs across RX 7900 XTX's 96 CUs (8 WGs/CU = 32 waves/CU -> saturates CU!).
    constexpr uint32_t kTargetWgs = 768u;
    const uint32_t max_wgs_per_qb = (n_tiles + static_cast<uint32_t>(kWavesPerWg) - 1u) /
                                    static_cast<uint32_t>(kWavesPerWg);
    uint32_t wgs_per_qb = (kTargetWgs + n_qblocks - 1u) / n_qblocks;
    if (wgs_per_qb > max_wgs_per_qb) wgs_per_qb = max_wgs_per_qb;
    if (wgs_per_qb == 0u) wgs_per_qb = 1u;

    const uint32_t total_waves_per_qb = wgs_per_qb * static_cast<uint32_t>(kWavesPerWg);
    const uint32_t tiles_per_wave = (n_tiles + total_waves_per_qb - 1u) / total_waves_per_qb;
    const bool lpt_desc = CAUSAL && opus_k2_lpt_desc_env_cached();
    if (opus_k2_w96_mall_color_opt_enabled()) {
        hipLaunchKernelGGL(
            (opus_k2_int4_wmma_scan_kernel<Q_BITS, CAUSAL, EMIT_DENSE, true>),
            dim3(n_qblocks * wgs_per_qb),
            dim3(static_cast<unsigned int>(kBlockThreads)),
            0,
            stream,
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau, d_vis, d_idx_k_i4,
            M, past_len, key_base, n_keys, tiles_per_wave, wgs_per_qb, tau_margin,
            d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
            d_dense_scores, score_stride, lpt_desc);
    } else {
        hipLaunchKernelGGL(
            (opus_k2_int4_wmma_scan_kernel<Q_BITS, CAUSAL, EMIT_DENSE, false>),
            dim3(n_qblocks * wgs_per_qb),
            dim3(static_cast<unsigned int>(kBlockThreads)),
            0,
            stream,
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau, d_vis, d_idx_k_i4,
            M, past_len, key_base, n_keys, tiles_per_wave, wgs_per_qb, tau_margin,
            d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
            d_dense_scores, score_stride, lpt_desc);
    }
    return static_cast<int>(hipGetLastError());
}

template <bool CAUSAL>
int launch_twostage_q12_impl(
    const uint8_t*  d_qn12,
    const float*    d_q_half_sc12,
    const int32_t*  d_q_bias12,
    const float*    d_w_copy,
    const float*    d_tau,
    const uint32_t* d_vis,
    const uint8_t*  d_idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    float           tau_margin,
    OpusK2Cand*     d_out_cands,
    uint32_t*       d_cand_cnt,
    uint32_t*       d_overflow,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    hipStream_t     stream)
{
    const uint32_t n_qblocks = static_cast<uint32_t>((M + kQBlockRows - 1) / kQBlockRows);
    const uint32_t n_tiles   = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                               static_cast<uint32_t>(kKeyTileRows);
    if (n_qblocks == 0u || n_tiles == 0u) return 0;

    constexpr uint32_t kTargetWgs = 768u;
    const uint32_t max_wgs_per_qb = (n_tiles + static_cast<uint32_t>(kWavesPerWg) - 1u) /
                                    static_cast<uint32_t>(kWavesPerWg);
    uint32_t wgs_per_qb = (kTargetWgs + n_qblocks - 1u) / n_qblocks;
    if (wgs_per_qb > max_wgs_per_qb) wgs_per_qb = max_wgs_per_qb;
    if (wgs_per_qb == 0u) wgs_per_qb = 1u;

    const uint32_t total_waves_per_qb = wgs_per_qb * static_cast<uint32_t>(kWavesPerWg);
    const uint32_t tiles_per_wave = (n_tiles + total_waves_per_qb - 1u) / total_waves_per_qb;

    const bool lpt_desc = CAUSAL && opus_k2_lpt_desc_env_cached();
    if (opus_k2_rsc_pack_env_cached()) {
        hipLaunchKernelGGL(
            (opus_k2_twostage_q8_scan_kernel<CAUSAL, true>),
            dim3(n_qblocks * wgs_per_qb),
            dim3(static_cast<unsigned int>(kBlockThreads)),
            0,
            stream,
            d_qn12, d_q_half_sc12, d_q_bias12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
            M, past_len, key_base, n_keys, tiles_per_wave, wgs_per_qb, tau_margin,
            d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u, lpt_desc);
    } else {
        hipLaunchKernelGGL(
            (opus_k2_twostage_q8_scan_kernel<CAUSAL, false>),
            dim3(n_qblocks * wgs_per_qb),
            dim3(static_cast<unsigned int>(kBlockThreads)),
            0,
            stream,
            d_qn12, d_q_half_sc12, d_q_bias12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
            M, past_len, key_base, n_keys, tiles_per_wave, wgs_per_qb, tau_margin,
            d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u, lpt_desc);
    }
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// Clean-Slate Sprint-1B Part 2: DSA-Indexer v2 (0-FN, 0-ULP, 0 MiB VRAM delta)
// ============================================================================
// Phase 1 keeps the exact existing 72 B/tok idx_k layout (4 per-32 FP16 scales)
// for 100% compatibility with .mslot, AVX-512, MFlashKV, and legacy twostage.
// Phase 2 follow-up: optional 1-scale 72 B idx_k format with pre-stored k_l2_f16.
//
// Stage 1: MQ=64 key-sharing pure-WMMA Q8+k_l2 screen (512 threads = 16 warps =
//          4 qblocks x 4 16-key subtiles). Double-buffered 64-key LDS strip
//          overlaps HBM prefetch with WMMA compute, cuts key HBM traffic and
//          calc_k_l2 calls by 4x, uses 0.25 barriers per 16-key tile, and
//          removes inline Q12 rescore entirely.
//          Total LDS: 4*10752 + 2*5136 + 8192 + 32 = 61,504 B (60.06 KiB)
//          -> 2 CTAs/WGP (32 waves/WGP = 8.0 waves/SIMD) on gfx1100!
// Stage 2: Decoupled coalesced Q12 rescore (1 Wave32 per query row, 4 waves/CTA).
//          Caches the row's 912 B qn12/meta/w in LDS (3,648 B/CTA -> max waves),
//          reads Stage-1 survivors coalesced from d_cands, computes exact 0-ULP
//          scores matching k2_wmma_score_tile_loaded<12>, and compacts keepers
//          in-place (dst <= base, strictly hazard-free!).

inline constexpr int kV2QBlocksPerGroup = 4;                         // MQ = 64 queries/CTA
inline constexpr int kV2KeySubtiles     = 4;                         // 4 x 16 = 64 keys/strip
inline constexpr int kV2GroupQueries    = kV2QBlocksPerGroup * kQBlockRows; // 64
inline constexpr int kV2BlockThreads    = 512;                       // 16 warps/CTA
inline constexpr int kV2ErrFinalBytes   = kIdxNumGroups * kQBlockRows * 4;  // 256 B
inline constexpr int kV2QBlockLdsBytes  = kQ8BytesPerQBlock + kQMetaBytes + kQWBytes + kV2ErrFinalBytes; // 10,752 B
inline constexpr int kV2StagePerThread  = 2;                         // 8,192 B staging

struct alignas(16) K2V2SharedKeyStrip {
    uint2    k[kV2KeySubtiles][kIdxKTiles][kKeyTileRows];   // 4,096 B: [sub][kt][key16]
    uint2    sc[kV2KeySubtiles][kKeyTileRows];              //   512 B: [sub][key16] packed 4x fp16
    alignas(8) uint16_t kl_h[kV2KeySubtiles][kKeyTileRows][kIdxNumGroups]; // 512 B: [sub][key16][g] bf16-up
    uint32_t bad_mask[kV2KeySubtiles];                      //    16 B: bit key16 set iff Inf/NaN scale
};
static_assert(sizeof(K2V2SharedKeyStrip) == 5136, "K2V2SharedKeyStrip size check");

struct K2V2PrefetchRegs {
    uint4 kv;
    uint2 sc;
    bool  k_valid;
};

__device__ __forceinline__ uint16_t k2_v2_f32_nonneg_to_bf16_up(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return 0x7F80u;
    if (u == 0u) return 0u;
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16);
}

__device__ __forceinline__ uint16_t k2_v2_calc_k_l2_bf16_up(
    const uint2& ku0, const uint2& ku1, uint32_t sc_word, int g)
{
    const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
    const float g_sc = fabsf(k2_f16_bits_to_f32(s_bits));
    const int32_t u2 = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, ku0.x, ku0.y) +
                       k2_iu4_dot16_fast<false>(ku1.x, ku1.y, ku1.x, ku1.y);
    const int32_t u1 = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, 0x11111111u, 0x11111111u) +
                       k2_iu4_dot16_fast<false>(ku1.x, ku1.y, 0x11111111u, 0x11111111u);
    const int32_t v2i = 4 * u2 - 60 * u1 + 7200;
    return k2_v2_f32_nonneg_to_bf16_up(g_sc * sqrtf(static_cast<float>(v2i > 32 ? v2i : 32)));
}

// Cooperative 512-thread loader for all 4 qblocks simultaneously (128 thr/qblock).
// All __syncthreads() are unconditional across all 512 threads (safe for tail groups).
// Reuses s_err_tmp (4 x 128 floats = 2,048 B, aliased on s_kbuf[0] before key loads).
__device__ __forceinline__ void k2_v2_load_mq64_to_lds_512(
    const uint8_t* __restrict__ qn12_base,
    const float*   __restrict__ q_half_sc12_base,
    const float*   __restrict__ w_copy,
    int                         M,
    uint32_t                    qb_base,
    int                         tid,
    uint8_t                     (&s_q)[kV2QBlocksPerGroup][kV2QBlockLdsBytes],
    float*                      s_err_tmp,
    uint32_t                    (&s_bad_q_mask)[kV2QBlocksPerGroup])
{
    const K2BufRsrc qn_rsrc  = k2_make_buf_rsrc(qn12_base);
    const K2BufRsrc qhs_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc12_base));
    const K2BufRsrc w_rsrc   = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(w_copy));

    const int      qb_loc  = tid >> 7;         // 0..3
    const int      sub_tid = tid & 127;        // 0..127
    const int      r       = sub_tid & (kQBlockRows - 1);
    const uint32_t qb      = qb_base + static_cast<uint32_t>(qb_loc);
    const size_t   q       = static_cast<size_t>(qb) * kQBlockRows + static_cast<size_t>(r);
    const bool     active  = (q < static_cast<size_t>(M));
    bool row_bad = false;

    if (tid < kV2QBlocksPerGroup) s_bad_q_mask[tid] = 0u;
    uint8_t* qb_lds = s_q[qb_loc];
    K2QMeta* s_meta = reinterpret_cast<K2QMeta*>(qb_lds + kQ8BytesPerQBlock);
    float*   s_w    = reinterpret_cast<float*>(qb_lds + kQ8BytesPerQBlock + kQMetaBytes);
    float*   s_err  = reinterpret_cast<float*>(qb_lds + kQ8BytesPerQBlock + kQMetaBytes + kQWBytes);

    if (sub_tid < kIdxHeads * kQBlockRows) {
        const int h = sub_tid >> 4;
        const uint32_t w_off = static_cast<uint32_t>(q * kIdxHeads + static_cast<size_t>(h)) * 4u;
        const float wh = active ? __uint_as_float(k2_buf_ld_b32(w_rsrc, w_off)) : 0.0f;
        s_w[sub_tid] = wh;
        if (active && (!isfinite(wh) || (wh != 0.0f && (fabsf(wh) < 1e-28f || fabsf(wh) > 1e8f)))) {
            row_bad = true;
        }
    }
    __syncthreads();

    float err_g_pair = 0.0f;
    #pragma clang loop unroll(disable)
    for (int it = 0; it < 2; ++it) {
        const int hg = (sub_tid >> 4) + it * 8;
        const int h  = hg >> 2;
        const int g  = hg & 3;
        float qhs12 = 0.0f;
        int32_t sum_q8 = 0;
        uint32_t sum_sq_r = 0u;
        if (active) {
            const uint32_t m_off = static_cast<uint32_t>(
                q * (kIdxHeads * kIdxNumGroups) + static_cast<size_t>(hg)) * 4u;
            qhs12 = __uint_as_float(k2_buf_ld_b32(qhs_rsrc, m_off));
        }

        #pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
            const int k = g * 2 + sub;
            uint4 out_q8 = make_uint4(0u, 0u, 0u, 0u);
            if (active) {
                const uint32_t p0_off = static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k, r));
                const uint32_t p1_off = static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k, r));
                const uint4 p0 = k2_buf_ld_b128(qn_rsrc, p0_off);
                const uint2 p1 = k2_buf_ld_b64(qn_rsrc, p1_off);

                uint32_t q8_hi[2] = {0u, 0u};
                uint32_t q8_lo[2] = {0u, 0u};
                #pragma clang loop unroll(disable)
                for (int wi = 0; wi < 2; ++wi) {
                    const uint32_t hw = (wi == 0) ? p0.x : p0.y;
                    const uint32_t mw = (wi == 0) ? p0.z : p0.w;
                    const uint32_t lw = (wi == 0) ? p1.x : p1.y;
                    uint32_t ohi = 0u;
                    uint32_t olo = 0u;
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t sh = static_cast<uint32_t>(j * 4);
                        int32_t n_hi = static_cast<int32_t>((hw >> sh) & 0xFu);
                        if (n_hi >= 8) n_hi -= 16;
                        const int32_t n_mid = static_cast<int32_t>((mw >> sh) & 0xFu);
                        const int32_t n_lo  = static_cast<int32_t>((lw >> sh) & 0xFu);
                        const int32_t q12 = (n_hi << 8) + (n_mid << 4) + n_lo;
                        const int32_t q8  = opus_k2_q12_to_q8_round(q12);
                        const int32_t rv  = q12 - q8 * 16;
                        sum_q8 += q8;
                        sum_sq_r += static_cast<uint32_t>(rv * rv);
                        const uint32_t qb8 = static_cast<uint32_t>(q8);
                        ohi |= ((qb8 >> 4) & 0xFu) << sh;
                        olo |= (qb8 & 0xFu) << sh;
                    }
                    q8_hi[wi] = ohi;
                    q8_lo[wi] = olo;
                }
                out_q8 = make_uint4(q8_hi[0], q8_hi[1], q8_lo[0], q8_lo[1]);
            }
            *reinterpret_cast<uint4*>(qb_lds + ((h * kIdxKTiles + k) * kQBlockRows + r) * 16) = out_q8;
        }

        const float e_hg = active ? opus_k2_twostage_group_l2_coeff(sum_sq_r, qhs12) : 0.0f;
        const float wh   = active ? s_w[h * kQBlockRows + r] : 0.0f;
        const float we   = fabsf(wh) * e_hg;
        if (active && (e_hg < 0.0f || (wh != 0.0f && qhs12 != 0.0f && (we < 1e-28f || !isfinite(we))))) {
            row_bad = true;
        } else if (active && e_hg > 0.0f && wh != 0.0f) {
            err_g_pair += we;
        }
        K2QMeta e;
        e.half_sc = (active && e_hg >= 0.0f) ? (16.0f * qhs12) : 0.0f;
        e.bias    = active ? (-15 * sum_q8) : 0;
        s_meta[hg * kQBlockRows + r] = e;
    }

    s_err_tmp[qb_loc * 128 + sub_tid] = err_g_pair;
    __syncthreads();
    if (sub_tid < kIdxNumGroups * kQBlockRows) {
        const float eg_tot = (s_err_tmp[qb_loc * 128 + sub_tid] +
                              s_err_tmp[qb_loc * 128 + sub_tid + kIdxNumGroups * kQBlockRows]) * (1.0f + 1e-4f);
        s_err[sub_tid] = (isfinite(eg_tot) && eg_tot >= 0.0f) ? eg_tot : 0.0f;
        if (active && (!isfinite(eg_tot) || eg_tot < 0.0f)) {
            row_bad = true;
        }
    }
    if (row_bad) {
        atomicOr(&s_bad_q_mask[qb_loc], 1u << static_cast<uint32_t>(r));
    }
    __syncthreads();
}

template <bool W96_MALL_COLOR_OPT = false>
__device__ __forceinline__ void k2_v2_issue_key_strip(
    K2V2PrefetchRegs& regs,
    K2BufRsrc         k_rsrc,
    uint32_t          key_base,
    uint32_t          key_end_abs,
    uint32_t          step,
    uint32_t          n_tiles,
    int               sub,
    int               g,
    int               lane)
{
    const uint32_t tile_idx = step * static_cast<uint32_t>(kV2KeySubtiles) + static_cast<uint32_t>(sub);
    const uint32_t k_abs = key_base + (tile_idx << 4) + static_cast<uint32_t>(lane);
    const bool k_valid = (lane < kKeyTileRows) && (tile_idx < n_tiles) && (k_abs < key_end_abs);
    regs.k_valid = k_valid;
    if (k_valid) {
        const uint32_t k_off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
        regs.kv = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(g * 16));
        regs.sc = k2_buf_ld_b64<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(kIdxKNibbleBytes));
    } else {
        regs.kv = make_uint4(0u, 0u, 0u, 0u);
        regs.sc = make_uint2(0u, 0u);
    }
}

__device__ __forceinline__ void k2_v2_commit_key_strip(
    K2V2SharedKeyStrip&     dst,
    const K2V2PrefetchRegs& regs,
    int                     sub,
    int                     g,
    int                     lane)
{
    const bool lane_sc_bad = regs.k_valid && (
        ((regs.sc.x & 0x7C00u) == 0x7C00u) ||
        (((regs.sc.x >> 16) & 0x7C00u) == 0x7C00u) ||
        ((regs.sc.y & 0x7C00u) == 0x7C00u) ||
        (((regs.sc.y >> 16) & 0x7C00u) == 0x7C00u));
    const uint32_t bad_b = __builtin_amdgcn_ballot_w32(lane_sc_bad);

    if (lane < kKeyTileRows) {
        const uint2 ku0 = make_uint2(regs.kv.x, regs.kv.y);
        const uint2 ku1 = make_uint2(regs.kv.z, regs.kv.w);
        dst.k[sub][g * 2 + 0][lane] = ku0;
        dst.k[sub][g * 2 + 1][lane] = ku1;
        const uint32_t sc_word = (g < 2) ? regs.sc.x : regs.sc.y;
        dst.kl_h[sub][lane][g] = regs.k_valid ? k2_v2_calc_k_l2_bf16_up(ku0, ku1, sc_word, g) : 0u;
        if (g == 0) {
            dst.sc[sub][lane] = regs.sc;
        }
    }
    if (g == 0 && lane == 0) {
        dst.bad_mask[sub] = bad_b;
    }
}

// Scores one 16-query block (in LDS s_q) against one 16-key subtile (in LDS strip[sub])
// using exact balanced Q8 WMMA + BF16-up k_l2 Cauchy-Schwarz bound.
// Zero ds_bpermute (scales and kl01/kl23 broadcast conflict-free from LDS!).
__device__ __forceinline__ void k2_wmma_score_tile_shared_q8_err(
    const uint8_t*            s_q,
    const K2V2SharedKeyStrip& strip,
    int                       sub,
    int                       row,
    int                       hi16,
    float                     (&sum)[8],
    uint32_t&                 out_bad_ballot,
    uint32_t&                 out_nan_mask)
{
    out_bad_ballot = strip.bad_mask[sub];
    #pragma unroll
    for (int v = 0; v < 8; ++v) sum[v] = 0.0f;

    const uint8_t* s_p0   = s_q;
    const K2QMeta* s_meta = reinterpret_cast<const K2QMeta*>(s_q + kQ8BytesPerQBlock);
    const float*   s_w    = reinterpret_cast<const float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes);
    const float*   s_err  = reinterpret_cast<const float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes + kQWBytes);

    uint32_t sp01[8], sp23[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_l = (v << 1) | hi16;
        const uint2 sc = strip.sc[sub][src_l];
        sp01[v] = sc.x;
        sp23[v] = sc.y;
    }

    // W53C L6(b): hoist the eight key uint2 above the h loop. strip.k[sub][k][row]
    // depends only on (sub, k, row) and never on h, so the h-outer form re-issued
    // the very same 8 ds_read_b64 once per head -- 32 key LDS reads per tile where
    // 8 suffice (-75%), which is exactly the traffic the g-outer/h-inner interchange
    // was meant to remove. Keeping them in 16 VGPRs across the (unroll-disabled) h
    // loop leaves every v_wmma, every shift and every fmaf with its exact original
    // operands in its exact original order, so this is 0-ULP by construction rather
    // than by test, and it costs 8 fewer VGPRs than g-outer (which must hold
    // acc[4][8] live, +24, and must fully unroll BOTH loops so acc[h][v] stays a
    // compile-time index -- otherwise the register array spills to scratch).
    uint2 ku[kIdxKTiles];
    #pragma unroll
    for (int k = 0; k < kIdxKTiles; ++k) ku[k] = strip.k[sub][k][row];

    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) acc_h[v] = 0.0f;

        #pragma unroll
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const int k0 = g * 2;
            const uint2 ku0 = ku[k0];
            const uint2 ku1 = ku[k0 + 1];
            const k2_i2 fk0 = {static_cast<int32_t>(ku0.x), static_cast<int32_t>(ku0.y)};
            const k2_i2 fk1 = {static_cast<int32_t>(ku1.x), static_cast<int32_t>(ku1.y)};
            const int lds_p0_0 = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 16;
            const uint4 qv0 = k2_ld_u4(s_p0 + lds_p0_0);
            const uint4 qv1 = k2_ld_u4(s_p0 + lds_p0_0 + kQBlockRows * 16);

            k2_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
            const k2_i2 fqh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
            const k2_i2 fqh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
            c = k2_wmma_iu4<true>(fk0, fqh0, c);
            c = k2_wmma_iu4<true>(fk1, fqh1, c);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
            }
            const k2_i2 fql0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
            const k2_i2 fql1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
            c = k2_wmma_iu4<false>(fk0, fql0, c);
            c = k2_wmma_iu4<false>(fk1, fql1, c);

            const K2QMeta qm = s_meta[(h * kIdxNumGroups + g) * kQBlockRows + row];
            const float qhs = qm.half_sc;
            const int32_t qb_val = qm.bias;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int32_t cv = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 1) + qb_val;
                const uint32_t sp = (g < 2) ? sp01[v] : sp23[v];
                const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
                const float g_sc = k2_f16_bits_to_f32(s_bits);
                const float c_scaled = static_cast<float>(cv) * qhs;
                acc_h[v] = fmaf(c_scaled, g_sc, acc_h[v]);
            }
            #if NEFON_OPUS_K2_RDNA3_WMMA
            __builtin_amdgcn_sched_barrier(0);
            #endif
        }

        const float wh = s_w[h * kQBlockRows + row];
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            sum[v] = fmaf(wh, fmaxf(0.0f, acc_h[v]), sum[v]);
        }
    }

    const float eg0 = s_err[0 * kQBlockRows + row];
    const float eg1 = s_err[1 * kQBlockRows + row];
    const float eg2 = s_err[2 * kQBlockRows + row];
    const float eg3 = s_err[3 * kQBlockRows + row];
    uint32_t nan_m = 0u;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_l = (v << 1) | hi16;
        const uint2 klp = *reinterpret_cast<const uint2*>(&strip.kl_h[sub][src_l][0]);
        float et = fmaf(eg0, __uint_as_float(klp.x << 16), 0.0f);
        et = fmaf(eg1, __uint_as_float(klp.x & 0xFFFF0000u), et);
        et = fmaf(eg2, __uint_as_float(klp.y << 16), et);
        et = fmaf(eg3, __uint_as_float(klp.y & 0xFFFF0000u), et);
        sum[v] += et;
        if (!isfinite(sum[v])) nan_m |= (1u << v);
    }
    out_nan_mask = nan_m;
}

// Sprint-2C: `SPARSE` adds the certified 0-FN SID active-block list path. The
// SPARSE=false instantiation is textually the same kernel as before -- every
// added branch is `if constexpr` or folds on a constexpr condition, and the
// five extra kernel arguments are never loaded -- so a nullptr block list is
// bit-identical at zero cost.
template <bool CAUSAL, bool SPARSE, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(kV2BlockThreads, 1)
void opus_k2_v2_mq64_stage1_kernel(
    const uint8_t*  __restrict__ qn12_base,
    const float*    __restrict__ q_half_sc12_base,
    const float*    __restrict__ w_copy,
    const float*    __restrict__ tau_in,
    const uint32_t* __restrict__ vis_in,
    const uint8_t*  __restrict__ idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    uint32_t        steps_per_wg,
    uint32_t        wgs_per_grp,
    float           tau_margin,
    OpusK2Cand*     __restrict__ out_cands,
    uint32_t*       __restrict__ cand_cnt,
    uint32_t*       __restrict__ overflow_flag,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    const int32_t*  __restrict__ active_blocks, // [n_active_blocks] ascending SID block ids
    uint32_t        n_active_blocks,            // host-side upper bound on the entry count
    const int32_t*  __restrict__ active_count,  // optional device-side exact count (<= n_active_blocks)
    uint32_t        sid_block_size,             // keys per SID block (power of two, >= 64)
    uint32_t        spb_shift,                  // log2(sid_block_size >> 6)
    uint32_t        spb_mask,                   // (sid_block_size >> 6) - 1
    bool            lpt_desc = false)
{
    __shared__ __align__(16) uint8_t            s_q[kV2QBlocksPerGroup][kV2QBlockLdsBytes];
    __shared__ __align__(16) K2V2SharedKeyStrip s_kbuf[2];
    __shared__ OpusK2Cand                       s_stage[kV2BlockThreads * kV2StagePerThread];
    __shared__ uint32_t                         s_bad_q_mask[kV2QBlocksPerGroup];
    __shared__ uint32_t                         s_cta_max_vq;

    const uint32_t gid  = static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;   // 0..7
    const int      lane = tid & 31;   // 0..31
    const int      sub  = wave >> 2;  // 0 or 1 (16-key subtile within 32-key strip)
    const int      qb_l = wave & 3;   // 0..3   (16-query block within MQ=64 group)
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;

    const uint32_t n_groups = static_cast<uint32_t>(gridDim.x) / wgs_per_grp;
    const uint32_t grp     = CAUSAL ? opus_k2_map_lpt_idx(gid / wgs_per_grp, n_groups, lpt_desc) : (gid / wgs_per_grp);
    const uint32_t wg_sl   = gid % wgs_per_grp;
    const uint32_t qb_base = grp * static_cast<uint32_t>(kV2QBlocksPerGroup);
    const uint32_t qb      = qb_base + static_cast<uint32_t>(qb_l);

    // 1. Load all 4 qblocks (64 queries) simultaneously into LDS; s_kbuf[0] serves as err_pair scratch.
    k2_v2_load_mq64_to_lds_512(
        qn12_base, q_half_sc12_base, w_copy, M, qb_base, tid, s_q,
        reinterpret_cast<float*>(&s_kbuf[0]), s_bad_q_mask);

    const uint32_t n_tiles = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                             static_cast<uint32_t>(kKeyTileRows);
    // Sprint-2C: with an active-block list the logical step space is the
    // concatenation of the listed SID blocks instead of the dense key window.
    // One logical step is exactly kV2KeySubtiles * kKeyTileRows = 64 keys, so a
    // 256-key SID block is exactly 4 logical steps and MQ = 64 queries keep
    // sharing one strip -- no partial strips, no re-tiling.
    // `active_count` lets the caller size the grid from a host-side upper bound
    // (e.g. the live block count) while the exact count stays on the device, so
    // no D2H sync is needed between the 0-FN block screen and this scan. A CTA
    // whose whole slice falls past the real count exits at the `s0 >= s1` check.
    uint32_t n_steps;
    if constexpr (SPARSE) {
        uint32_t n_blk = n_active_blocks;
        if (active_count != nullptr) {
            const int32_t c = *active_count;
            const uint32_t cu = (c > 0) ? static_cast<uint32_t>(c) : 0u;
            if (cu < n_blk) n_blk = cu;
        }
        n_steps = n_blk << spb_shift;
    } else {
        n_steps = (n_tiles + static_cast<uint32_t>(kV2KeySubtiles) - 1u) /
                  static_cast<uint32_t>(kV2KeySubtiles);
    }
    const uint32_t s0      = wg_sl * steps_per_wg;
    const uint32_t s1_raw  = s0 + steps_per_wg;
    uint32_t       s1      = (s1_raw < n_steps) ? s1_raw : n_steps;
    if (s0 >= s1) return;

    // Logical step -> physical 64-key step index relative to key_base.
    // Dense: the identity, compiles to nothing. Sparse: one CTA-uniform scalar
    // load from the active-block list plus two shifts, once per 64-key strip.
    auto phys_step = [&](uint32_t s) -> uint32_t {
        if constexpr (!SPARSE) {
            return s;
        } else {
            const uint32_t blk  = static_cast<uint32_t>(active_blocks[s >> spb_shift]);
            const uint32_t kabs = blk * sid_block_size + ((s & spb_mask) << 6);
            // A below-window entry (caller contract violation) degrades to
            // redundant work on step 0; it can never read outside
            // [key_base, key_base + n_keys), which k2_v2_issue_key_strip and the
            // `tile_idx < n_tiles` compute guard already bound from above.
            return (kabs >= key_base) ? ((kabs - key_base) >> 6) : 0u;
        }
    };

    const int      q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool     q_active   = (q_global_i < M);
    const uint32_t q_global   = static_cast<uint32_t>(q_global_i);

    const uint32_t vq = CAUSAL
        ? (q_active
            ? ((vis_in != nullptr) ? vis_in[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : 0u)
        : 0xFFFFFFFFu;

    const float raw_tq = (q_active && tau_in != nullptr) ? tau_in[q_global] : -FLT_MAX;
    const float tq     = (raw_tq == -FLT_MAX || tau_margin == 0.0f) ? raw_tq : (raw_tq - tau_margin);
    const bool row_bad_q = q_active && ((((s_bad_q_mask[qb_l] >> row) & 1u) != 0u) ||
                                        !isfinite(raw_tq) || (raw_tq == -FLT_MAX) || !isfinite(tq));
    bool row_ov = row_bad_q;
    if (sub == 0 && row_bad_q && hi16 == 0) {
        if (cand_cap < 0xFFFFFFFEu) {
            atomicMax(cand_cnt + q_global, cand_cap + 1u);
        } else {
            atomicExch(cand_cnt + q_global, cand_cap);
        }
        atomicExch(overflow_flag, 1u);
    }

    if constexpr (CAUSAL) {
        if (tid == 0) s_cta_max_vq = 0u;
        __syncthreads();
        const uint32_t w_max = k2_wave_max_u32(vq);
        if (lane == 0 && sub == 0) atomicMax(&s_cta_max_vq, w_max);
        __syncthreads();
        const uint32_t cta_max_vq = s_cta_max_vq;
        if (cta_max_vq <= key_base || (key_base + (phys_step(s0) << 6)) >= cta_max_vq) {
            return;
        }
        if constexpr (!SPARSE) {
            const uint32_t max_vis_steps = ((cta_max_vq - key_base) + 63u) >> 6;
            if (s1 > max_vis_steps) s1 = max_vis_steps;
            if (s0 >= s1) return;
        }
        // Sparse logical steps are not contiguous in key space, so s1 has no
        // closed-form clamp. The ascending active_blocks contract instead lets
        // the main loop break on the first strip at or past cta_max_vq, which is
        // the same amount of skipped work one iteration later.
    }

    const uint32_t key_end_abs = key_base + n_keys;
    const uint32_t tie_win_end = key_base + topk_u;
    const K2BufRsrc k_rsrc     = k2_make_buf_rsrc(idx_k_i4);
    const int ld_g             = wave & 3;
    uint32_t staged            = 0u;

    auto flush_stage = [&]() {
        const uint32_t peer_n = static_cast<uint32_t>(__shfl_xor(static_cast<int>(staged), 16, 32));
        const uint32_t pair_n = staged + peer_n;
        uint32_t base_at = 0u;
        uint32_t ov_now  = 0u;
        if (hi16 == 0 && pair_n != 0u) {
            if (!row_ov) {
                base_at = atomicAdd(cand_cnt + q_global, pair_n);
                if (pair_n > cand_cap || base_at > cand_cap - pair_n) {
                    atomicExch(overflow_flag, 1u);
                    ov_now = 1u;
                }
            } else {
                ov_now = 1u;
            }
        }
        const uint32_t peer_base = static_cast<uint32_t>(__shfl_xor(static_cast<int>(base_at), 16, 32));
        const uint32_t peer_ov   = static_cast<uint32_t>(__shfl_xor(static_cast<int>(ov_now), 16, 32));
        if ((ov_now | peer_ov) != 0u) {
            row_ov = true;
        }
        if (!row_ov) {
            const uint32_t at0 = (hi16 == 0) ? base_at : (peer_base + peer_n);
            OpusK2Cand* q_out = out_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);
            for (uint32_t i = 0u; i < staged; ++i) {
                if (at0 + i < cand_cap) {
                    q_out[at0 + i] = s_stage[static_cast<uint32_t>(tid) + i * static_cast<uint32_t>(kV2BlockThreads)];
                }
            }
        }
        staged = 0u;
    };

    auto stage_candidates = [&](uint32_t cur_tile_abs, const float (&sum)[8], uint32_t bad_ballot, uint32_t nan_mask) {
        const bool tile_in_tie_win = cur_tile_abs < tie_win_end;
        uint32_t cand_mask = 0u;
        if (q_active && !row_ov) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t src_l   = static_cast<uint32_t>((v << 1) | hi16);
                const uint32_t key_abs = cur_tile_abs + src_l;
                if (key_abs < key_end_abs && (!CAUSAL || key_abs < vq)) {
                    const float sv = sum[v];
                    const bool sc_bad = ((bad_ballot >> src_l) & 1u) != 0u;
                    if (sc_bad || (((nan_mask >> v) & 1u) != 0u) || sv > tq ||
                        (tile_in_tie_win && key_abs < tie_win_end && sv == tq)) {
                        cand_mask |= (1u << v);
                    }
                }
            }
        }
        while (k2_ballot_nonzero(cand_mask)) {
            if (k2_ballot_nonzero((staged == static_cast<uint32_t>(kV2StagePerThread)) ? 1u : 0u)) {
                flush_stage();
            }
            while (cand_mask != 0u && staged < static_cast<uint32_t>(kV2StagePerThread)) {
                const int v = __ffs(static_cast<int>(cand_mask)) - 1;
                cand_mask &= cand_mask - 1u;
                OpusK2Cand e;
                e.key   = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                e.score = 0.0f;
                s_stage[static_cast<uint32_t>(tid) + staged * static_cast<uint32_t>(kV2BlockThreads)] = e;
                ++staged;
            }
        }
    };

    // Prologue: load strip s0 into s_kbuf[0].
    K2V2PrefetchRegs pf;
    k2_v2_issue_key_strip<W96_MALL_COLOR_OPT>(pf, k_rsrc, key_base, key_end_abs, phys_step(s0), n_tiles, sub, ld_g, lane);
    k2_v2_commit_key_strip(s_kbuf[0], pf, sub, ld_g, lane);
    __syncthreads();

    for (uint32_t st = s0; st < s1; ++st) {
        const uint32_t pst      = phys_step(st);
        if constexpr (CAUSAL && SPARSE) {
            // phys_step(st) and s_cta_max_vq are both CTA-uniform, so this break
            // is uniform and cannot strand anyone on the loop's __syncthreads().
            if (key_base + (pst << 6) >= s_cta_max_vq) break;
        }
        const int      buf_cur  = static_cast<int>((st - s0) & 1u);
        const int      buf_nxt  = buf_cur ^ 1;
        const bool     has_nxt  = (st + 1u < s1);
        if (has_nxt) {
            k2_v2_issue_key_strip<W96_MALL_COLOR_OPT>(pf, k_rsrc, key_base, key_end_abs, phys_step(st + 1u), n_tiles, sub, ld_g, lane);
        }

        const uint32_t tile_idx     = pst * static_cast<uint32_t>(kV2KeySubtiles) + static_cast<uint32_t>(sub);
        const uint32_t cur_tile_abs = key_base + (tile_idx << 4);
        bool do_compute = (tile_idx < n_tiles) && (k2_ballot_nonzero((q_active && !row_ov) ? 1u : 0u) != 0u);
        if constexpr (CAUSAL) {
            if (do_compute) {
                do_compute = (__builtin_amdgcn_ballot_w32(cur_tile_abs < vq) != 0u);
            }
        }
        if (do_compute) {
            float sum[8];
            uint32_t bad_b = 0u;
            uint32_t nan_m = 0u;
            k2_wmma_score_tile_shared_q8_err(
                s_q[qb_l], s_kbuf[buf_cur], sub, row, hi16, sum, bad_b, nan_m);
            stage_candidates(cur_tile_abs, sum, bad_b, nan_m);
        }

        if (has_nxt) {
            k2_v2_commit_key_strip(s_kbuf[buf_nxt], pf, sub, ld_g, lane);
            __syncthreads();
        }
    }

    if (k2_ballot_nonzero(staged)) flush_stage();
}

// Stage 2: 1 Wave32 per query row (4 waves/CTA = 128 threads, 3,648 B LDS).
// Loads qn12 (768 B) + qhs12 (64 B) + qb12 (64 B) + w (16 B) = 912 B per wave ONCE
// into LDS, then reads Stage-1 survivor keys coalesced at 100% lane utilization,
// computes exact 0-ULP Q12 scores matching k2_wmma_score_tile_loaded<12>, and
// compacts keepers in-place into out_cands (dst <= base, strictly hazard-free).
template <bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(kBlockThreads, 4)
void opus_k2_v2_stage2_q12_rescore_kernel(
    const uint8_t*  __restrict__ qn12_base,
    const float*    __restrict__ q_half_sc12_base,
    const int32_t*  __restrict__ q_bias12_base,
    const float*    __restrict__ w_copy,
    const float*    __restrict__ tau_in,
    const uint8_t*  __restrict__ idx_k_i4,
    int             M,
    uint32_t        key_base,
    float           tau_margin,
    OpusK2Cand*     __restrict__ out_cands,
    uint32_t*       __restrict__ cand_cnt,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    bool            lpt_desc = false)
{
    __shared__ __align__(16) uint4   s_p0[kWavesPerWg][kIdxHeads * kIdxKTiles];     // 4 * 512 = 2,048 B
    __shared__ __align__(8)  uint2   s_p1[kWavesPerWg][kIdxHeads * kIdxKTiles];     // 4 * 256 = 1,024 B
    __shared__ __align__(8)  float   s_qhs[kWavesPerWg][kIdxHeads * kIdxNumGroups]; // 4 *  64 =   256 B
    __shared__ __align__(8)  int32_t s_qb[kWavesPerWg][kIdxHeads * kIdxNumGroups];  // 4 *  64 =   256 B
    __shared__ __align__(8)  float   s_w[kWavesPerWg][kIdxHeads];                   // 4 *  16 =    64 B

    const int      tid      = static_cast<int>(threadIdx.x);
    const int      wave     = tid >> 5;
    const int      lane     = tid & 31;
    const uint32_t bid      = opus_k2_map_lpt_idx(static_cast<uint32_t>(blockIdx.x), static_cast<uint32_t>(gridDim.x), lpt_desc);
    const uint32_t q_global = bid * static_cast<uint32_t>(kWavesPerWg) +
                              static_cast<uint32_t>(wave);
    if (q_global >= static_cast<uint32_t>(M)) return;

    // Skip empty rows and rows already flagged for exact overflow rescue by Stage 1.
    const uint32_t s1_cnt = cand_cnt[q_global];
    if (s1_cnt == 0u || s1_cnt > cand_cap) return;

    const uint32_t qb  = q_global / static_cast<uint32_t>(kQBlockRows);
    const int      row = static_cast<int>(q_global % static_cast<uint32_t>(kQBlockRows));

    const K2BufRsrc qn12_rsrc  = k2_make_buf_rsrc(qn12_base);
    const K2BufRsrc qhs12_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc12_base));
    const K2BufRsrc qb12_rsrc  = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_bias12_base));
    const K2BufRsrc w_rsrc     = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(w_copy));
    const K2BufRsrc k_rsrc     = k2_make_buf_rsrc(idx_k_i4);

    // Load this row's entire Q12 descriptor (912 B) once into wave-private LDS.
    {
        const int h = lane >> 3;
        const int k = lane & 7;
        s_p0[wave][lane] = k2_buf_ld_b128(qn12_rsrc, static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k, row)));
        s_p1[wave][lane] = k2_buf_ld_b64 (qn12_rsrc, static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k, row)));
        if (lane < kIdxHeads * kIdxNumGroups) {
            const uint32_t m_off = (q_global * static_cast<uint32_t>(kIdxHeads * kIdxNumGroups) +
                                    static_cast<uint32_t>(lane)) * 4u;
            s_qhs[wave][lane] = __uint_as_float(k2_buf_ld_b32(qhs12_rsrc, m_off));
            s_qb[wave][lane]  = static_cast<int32_t>(k2_buf_ld_b32(qb12_rsrc, m_off));
        }
        if (lane < kIdxHeads) {
            const uint32_t w_off = (q_global * static_cast<uint32_t>(kIdxHeads) +
                                    static_cast<uint32_t>(lane)) * 4u;
            s_w[wave][lane] = __uint_as_float(k2_buf_ld_b32(w_rsrc, w_off));
        }
    }
#if NEFON_OPUS_K2_RDNA3_WMMA
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
#endif
    asm volatile("" ::: "memory");

    const float raw_tq      = (tau_in != nullptr) ? tau_in[q_global] : -FLT_MAX;
    const float tq          = (raw_tq == -FLT_MAX || tau_margin == 0.0f) ? raw_tq : (raw_tq - tau_margin);
    const uint32_t tie_win_end = key_base + topk_u;
    OpusK2Cand* q_cands     = out_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);
    uint32_t dst            = 0u;

    for (uint32_t base = 0u; base < s1_cnt; base += 32u) {
        const uint32_t idx   = base + static_cast<uint32_t>(lane);
        const bool     valid = (idx < s1_cnt);
        uint32_t       k_abs = 0u;
        float          sv12  = 0.0f;
        bool           keep  = false;

        if (valid) {
            k_abs = q_cands[idx].key;
            const uint32_t k_off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
            const uint2 sc_u2 = k2_buf_ld_b64<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(kIdxKNibbleBytes));
            const uint4 k_vecs[4] = {
                k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + 0u),
                k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + 16u),
                k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + 32u),
                k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + 48u),
            };

            float sum = 0.0f;
            #pragma clang loop unroll(disable)
            for (int h = 0; h < kIdxHeads; ++h) {
                float acc_h = 0.0f;
                #pragma unroll
                for (int g = 0; g < kIdxNumGroups; ++g) {
                    const uint4 kv = k_vecs[g];
                    const int idx_q = h * kIdxKTiles + g * 2;
                    const uint4 q0a = s_p0[wave][idx_q];
                    const uint4 q0b = s_p0[wave][idx_q + 1];
                    const uint2 q1a = s_p1[wave][idx_q];
                    const uint2 q1b = s_p1[wave][idx_q + 1];

                    const int32_t c_hi  = k2_iu4_dot16_fast<true> (kv.x, kv.y, q0a.x, q0a.y) +
                                          k2_iu4_dot16_fast<true> (kv.z, kv.w, q0b.x, q0b.y);
                    const int32_t c_mid = k2_iu4_dot16_fast<false>(kv.x, kv.y, q0a.z, q0a.w) +
                                          k2_iu4_dot16_fast<false>(kv.z, kv.w, q0b.z, q0b.w);
                    const int32_t c_lo  = k2_iu4_dot16_fast<false>(kv.x, kv.y, q1a.x, q1a.y) +
                                          k2_iu4_dot16_fast<false>(kv.z, kv.w, q1b.x, q1b.y);

                    int32_t c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_mid;
                    c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4) + c_lo;
                    const int mg = h * kIdxNumGroups + g;
                    const float qhs12 = s_qhs[wave][mg];
                    const int32_t qb_val = s_qb[wave][mg];
                    c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + qb_val;

                    const uint32_t sp = (g < 2) ? sc_u2.x : sc_u2.y;
                    const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
                    const float g_sc = k2_f16_bits_to_f32(s_bits);
                    acc_h = fmaf(static_cast<float>(c) * qhs12, g_sc, acc_h);
                }
                sum = fmaf(s_w[wave][h], fmaxf(0.0f, acc_h), sum);
            }
            sv12 = sum;
            keep = (sv12 > tq) || (k_abs < tie_win_end && sv12 == tq);
        }

        // All 32 lanes have finished reading q_cands[base..base+31] before any write to dst <= base.
#if NEFON_OPUS_K2_RDNA3_WMMA
        __builtin_amdgcn_wave_barrier();
#endif
        asm volatile("" ::: "memory");
        const uint32_t keep_mask = __builtin_amdgcn_ballot_w32(keep);
        if (keep_mask != 0u) {
            const uint32_t my_off = static_cast<uint32_t>(
                __popc(keep_mask & ((1u << static_cast<uint32_t>(lane)) - 1u)));
            if (keep) {
                q_cands[dst + my_off] = OpusK2Cand{k_abs, sv12};
            }
            dst += static_cast<uint32_t>(__popc(keep_mask));
        }
    }

    if (lane == 0) {
        cand_cnt[q_global] = dst;
    }
}


// ============================================================================
// W52 Lever B2 + C2: single-kernel inline-Q12 DSA indexer (MQ=32, 128 keys/strip)
// ============================================================================
// Opt-in (NEFON_DSA_OPUS_K2_V2_INLINE=1). Fuses V2's Stage 1 + Stage 2 into one
// kernel by keeping BOTH Q12 nibble planes resident in LDS, so survivors are
// scored exactly in-place instead of being re-read as scattered 72 B rows.
//
// LDS budget (gfx1100, 64 KiB/CTA, 128 KiB/WGP):
//     s_q      2 * kQBlockLds<12> (= 2 * 14,592)        = 29,184 B
//     s_kbuf   2 * sizeof(K2V2iSharedKeyStrip)          = 18,432 B
//     s_stage  512 * 4 * sizeof(OpusK2Cand)             = 16,384 B   <-- C2
//     s_bad_q_mask[2] + s_cta_max_vq                    =     12 B
//                                                 total = 64,012 B (62.51 KiB)
//  -> fits one CTA (<= 65,536 B) AND 2 CTAs/WGP (128,024 <= 131,072 B).
//
// C2: dropping the Q8 screen's error tables (kl_h / bad_mask / E_g), which the
// exact Q12 score makes unnecessary, is what buys the 4-slot candidate staging
// (kV2iStagePerThread 2 -> 4), halving the per-row atomicAdd(cand_cnt) traffic.
// The per-group __builtin_amdgcn_sched_barrier(0) is NOT removed: it lives
// inside k2_wmma_score_tile_loaded<12>, which is shared verbatim with the legacy
// scan, warm-tau and overflow-rescue kernels, so touching it would perturb their
// codegen for zero gain here (the inline kernel already measures 0 spills).

inline constexpr int kV2iQBlocksPerGroup = 2;                                   // MQ = 32 queries/CTA
inline constexpr int kV2iKeySubtiles     = 8;                                   // 8 x 16 = 128 keys/strip
inline constexpr int kV2iGroupQueries    = kV2iQBlocksPerGroup * kQBlockRows;   // 32
inline constexpr int kV2iBlockThreads    = 512;                                 // 16 waves/CTA
inline constexpr int kV2iQBlockLdsBytes  = kQBlockLds<12>;                      // 14,592 B
inline constexpr int kV2iStagePerThread  = 4;                                   // 16,384 B staging
inline constexpr int kV2iStripKeys       = kV2iKeySubtiles * kKeyTileRows;      // 128
inline constexpr int kV2iStripShift      = 7;                                   // log2(kV2iStripKeys)
static_assert(kV2iStripKeys == (1 << kV2iStripShift), "strip must be a power of two");
static_assert(kV2iGroupQueries == 32 && kV2iBlockThreads == 16 * 32,
              "16 waves must cover 8 key subtiles x 2 query blocks exactly");
static_assert(kV2iQBlockLdsBytes == kQ12Plane0Bytes + kQ12Plane1Bytes + kQMetaBytes + kQWBytes,
              "inline qblock LDS must match k2_wmma_score_tile_loaded<12>'s offsets exactly");

// 128-key strip. Holds exactly the bytes k2_load_key_tile_rsrc() would have put
// in a K2KeyTile, laid out so lane `row` can rebuild its own tile with 9 ds_read
// ops and zero cross-lane traffic.
struct alignas(16) K2V2iSharedKeyStrip {
    uint2 k[kV2iKeySubtiles][kIdxKTiles][kKeyTileRows];   // 8,192 B: [sub][kt][key16]
    uint2 sc[kV2iKeySubtiles][kKeyTileRows];              // 1,024 B: [sub][key16] packed 4x fp16
};
static_assert(sizeof(K2V2iSharedKeyStrip) == 9216, "K2V2iSharedKeyStrip size check");

// One wave issues a (subtile, group-pair) slice: 32 B of nibbles + the 8 B scale
// word, so 16 waves cover all 8 subtiles x 4 scale groups in a single round.
struct K2V2iPrefetchRegs {
    uint4 kv0;
    uint4 kv1;
    uint2 sc;
    bool  k_valid;
};

template <bool W96_MALL_COLOR_OPT = false>
__device__ __forceinline__ void k2_v2i_issue_key_strip(
    K2V2iPrefetchRegs& regs,
    K2BufRsrc          k_rsrc,
    uint32_t           key_base,
    uint32_t           key_end_abs,
    uint32_t           step,
    uint32_t           n_tiles,
    int                sub,
    int                gp,
    int                lane)
{
    const uint32_t tile_idx = step * static_cast<uint32_t>(kV2iKeySubtiles) + static_cast<uint32_t>(sub);
    const uint32_t k_abs = key_base + (tile_idx << 4) + static_cast<uint32_t>(lane);
    const bool k_valid = (lane < kKeyTileRows) && (tile_idx < n_tiles) && (k_abs < key_end_abs);
    regs.k_valid = k_valid;
    if (k_valid) {
        const uint32_t k_off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
        regs.kv0 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(gp * 32));
        regs.kv1 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(gp * 32 + 16));
        regs.sc  = k2_buf_ld_b64<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(kIdxKNibbleBytes));
    } else {
        regs.kv0 = make_uint4(0u, 0u, 0u, 0u);
        regs.kv1 = make_uint4(0u, 0u, 0u, 0u);
        regs.sc  = make_uint2(0u, 0u);
    }
}

__device__ __forceinline__ void k2_v2i_commit_key_strip(
    K2V2iSharedKeyStrip&      dst,
    const K2V2iPrefetchRegs&  regs,
    int                       sub,
    int                       gp,
    int                       lane)
{
    if (lane < kKeyTileRows) {
        // gp selects scale groups {2*gp, 2*gp+1}, i.e. k-tiles 4*gp .. 4*gp+3,
        // matching k2_load_key_tile_rsrc()'s uint4 -> k_u2[] unpacking exactly.
        dst.k[sub][gp * 4 + 0][lane] = make_uint2(regs.kv0.x, regs.kv0.y);
        dst.k[sub][gp * 4 + 1][lane] = make_uint2(regs.kv0.z, regs.kv0.w);
        dst.k[sub][gp * 4 + 2][lane] = make_uint2(regs.kv1.x, regs.kv1.y);
        dst.k[sub][gp * 4 + 3][lane] = make_uint2(regs.kv1.z, regs.kv1.w);
        if (gp == 0) {
            dst.sc[sub][lane] = regs.sc;
        }
    }
}

// Rebuilds lane `row`'s K2KeyTile from the LDS strip. Byte-for-byte the tile
// k2_load_key_tile_rsrc() would have produced for key (tile_base + row), so
// k2_wmma_score_tile_loaded<12>() -- including its ds_bpermute scale gather from
// lane (v<<1)|hi16, which always lands in lanes 0..15 -- is 0-ULP identical.
__device__ __forceinline__ void k2_v2i_tile_from_strip(
    K2KeyTile&                 kt,
    const K2V2iSharedKeyStrip& strip,
    int                        sub,
    int                        row)
{
    kt.sc_u2 = strip.sc[sub][row];
    #pragma unroll
    for (int k = 0; k < kIdxKTiles; ++k) {
        kt.k_u2[k] = strip.k[sub][k][row];
    }
}

// W94-T3: Pure-LDS workgroup barrier for OpusK2 V2_INLINE (Q12/Q8R).
// Every global input is strictly read-only throughout the kernel, and out_cands/cand_cnt/
// overflow_flag are write/atomic-only (never read back). Every barrier synchronizes solely
// __shared__ LDS (s_q, s_kbuf, s_cta_max_vq, s_bad_q_mask), eliminating buffer_gl0_inv and
// barrier-forced vmcnt(0)/vscnt(0) stalls at every 128-key strip on gfx11/gfx12.
static inline bool opus_k2_prefill_w94_opt_enabled() noexcept {
    static const bool en =
        opus_k2_parse_bool_str(std::getenv("NEFON_PREFILL_W94_OPT"), false);
    return en;
}

template <bool LDS_BAR = false>
__device__ __forceinline__ void k2_cta_lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
    if constexpr (LDS_BAR) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
        return;
    }
#endif
    __syncthreads();
}

// Cooperative 512-thread loader: 256 threads per q-block, one (head, group) pair
// and one query row each. Both Q12 planes are copied verbatim from HBM (no
// Q12 -> Q8 projection, no residual accumulation), and the meta table is filled
// with the same (q_half_sc12, q_bias12) pair Stage 2 reads straight from HBM.
template <bool LDS_BAR = false>
__device__ __forceinline__ void k2_v2i_load_mq32_q12_to_lds_512(
    const uint8_t* __restrict__ qn12_base,
    const float*   __restrict__ q_half_sc12_base,
    const int32_t* __restrict__ q_bias12_base,
    const float*   __restrict__ w_copy,
    int                         M,
    uint32_t                    qb_base,
    int                         tid,
    uint8_t                     (&s_q)[kV2iQBlocksPerGroup][kV2iQBlockLdsBytes],
    uint32_t                    (&s_bad_q_mask)[kV2iQBlocksPerGroup])
{
    const K2BufRsrc qn_rsrc  = k2_make_buf_rsrc(qn12_base);
    const K2BufRsrc qhs_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc12_base));
    const K2BufRsrc qb_rsrc  = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_bias12_base));
    const K2BufRsrc w_rsrc   = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(w_copy));

    const int      qb_loc  = tid >> 8;         // 0..1
    const int      sub_tid = tid & 255;        // 0..255
    const int      r       = sub_tid & (kQBlockRows - 1);
    const int      hg      = sub_tid >> 4;     // 0..15 == h * kIdxNumGroups + g
    const int      h       = hg >> 2;
    const int      g       = hg & 3;
    const uint32_t qb      = qb_base + static_cast<uint32_t>(qb_loc);
    const size_t   q       = static_cast<size_t>(qb) * kQBlockRows + static_cast<size_t>(r);
    const bool     active  = (q < static_cast<size_t>(M));
    bool row_bad = false;

    if (tid < kV2iQBlocksPerGroup) s_bad_q_mask[tid] = 0u;
    k2_cta_lds_barrier<LDS_BAR>();

    uint8_t* qb_lds = s_q[qb_loc];
    K2QMeta* s_meta = reinterpret_cast<K2QMeta*>(qb_lds + kQNibbleLds<12>);
    float*   s_w    = reinterpret_cast<float*>(qb_lds + kQNibbleLds<12> + kQMetaBytes);

    #pragma clang loop unroll(disable)
    for (int sub = 0; sub < 2; ++sub) {
        const int k = g * 2 + sub;
        uint4 p0 = make_uint4(0u, 0u, 0u, 0u);
        uint2 p1 = make_uint2(0u, 0u);
        if (active) {
            p0 = k2_buf_ld_b128(qn_rsrc, static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k, r)));
            p1 = k2_buf_ld_b64 (qn_rsrc, static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k, r)));
        }
        const int slot = (h * kIdxKTiles + k) * kQBlockRows + r;
        *reinterpret_cast<uint4*>(qb_lds + slot * 16) = p0;
        *reinterpret_cast<uint2*>(qb_lds + kQ12Plane0Bytes + slot * 8) = p1;
    }

    float   qhs12 = 0.0f;
    int32_t qb12  = 0;
    if (active) {
        const uint32_t m_off = static_cast<uint32_t>(
            q * (kIdxHeads * kIdxNumGroups) + static_cast<size_t>(hg)) * 4u;
        qhs12 = __uint_as_float(k2_buf_ld_b32(qhs_rsrc, m_off));
        qb12  = static_cast<int32_t>(k2_buf_ld_b32(qb_rsrc, m_off));
        // Fail-closed mirror of opus_k2_twostage_group_l2_coeff()'s scale guards.
        // V2 reaches the same decision through its E_g table; without that table
        // the guard has to be explicit, otherwise a denormal/NaN scale would be
        // scored as NaN and silently dropped instead of going to exact rescue.
        const float qhs8 = 16.0f * qhs12;
        if (!(qhs12 >= 0.0f) || !isfinite(qhs8) ||
            (qhs12 != 0.0f && (qhs12 < 1e-28f || qhs12 > 1e18f))) {
            row_bad = true;
        }
    }
    K2QMeta e;
    e.half_sc = qhs12;
    e.bias    = qb12;
    s_meta[hg * kQBlockRows + r] = e;

    if (sub_tid < kIdxHeads * kQBlockRows) {
        const int hw = sub_tid >> 4;
        const uint32_t w_off = static_cast<uint32_t>(
            q * kIdxHeads + static_cast<size_t>(hw)) * 4u;
        const float wh = active ? __uint_as_float(k2_buf_ld_b32(w_rsrc, w_off)) : 0.0f;
        s_w[sub_tid] = wh;
        if (active && (!isfinite(wh) || (wh != 0.0f && (fabsf(wh) < 1e-28f || fabsf(wh) > 1e8f)))) {
            row_bad = true;
        }
    }
    if (row_bad) {
        atomicOr(&s_bad_q_mask[qb_loc], 1u << static_cast<uint32_t>(r));
    }
    k2_cta_lds_barrier<LDS_BAR>();
}

// Single-kernel inline-Q12 scan. Mirrors opus_k2_v2_mq64_stage1_kernel's control
// flow (same slicing, same double-buffered prefetch, same SPARSE contract) but
// scores exactly and applies Stage 2's keeper rule inline, so out_cands /
// cand_cnt are final on return.
template <bool CAUSAL, bool SPARSE, bool LDS_BAR = false, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(kV2iBlockThreads, 1)
void opus_k2_v2_inline_mq32_q12_kernel(
    const uint8_t*  __restrict__ qn12_base,
    const float*    __restrict__ q_half_sc12_base,
    const int32_t*  __restrict__ q_bias12_base,
    const float*    __restrict__ w_copy,
    const float*    __restrict__ tau_in,
    const uint32_t* __restrict__ vis_in,
    const uint8_t*  __restrict__ idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    uint32_t        steps_per_wg,
    uint32_t        wgs_per_grp,
    float           tau_margin,
    OpusK2Cand*     __restrict__ out_cands,
    uint32_t*       __restrict__ cand_cnt,
    uint32_t*       __restrict__ overflow_flag,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    const int32_t*  __restrict__ active_blocks,
    uint32_t        n_active_blocks,
    const int32_t*  __restrict__ active_count,
    uint32_t        sid_block_size,
    uint32_t        spb_shift,
    uint32_t        spb_mask,
    const uint32_t* __restrict__ slab_orig_base,
    uint32_t        num_compact_slabs,
    bool            lpt_desc = false)
{
    __shared__ __align__(16) uint8_t             s_q[kV2iQBlocksPerGroup][kV2iQBlockLdsBytes];
    __shared__ __align__(16) K2V2iSharedKeyStrip s_kbuf[2];
    __shared__ OpusK2Cand                        s_stage[kV2iBlockThreads * kV2iStagePerThread];
    __shared__ uint32_t                          s_bad_q_mask[kV2iQBlocksPerGroup];
    __shared__ uint32_t                          s_cta_max_vq;

    const uint32_t gid  = static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;   // 0..15
    const int      lane = tid & 31;
    const int      sub  = wave >> 1;  // 0..7  16-key subtile inside the 128-key strip
    const int      qb_l = wave & 1;   // 0..1  16-query block inside the MQ=32 group
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;

    const uint32_t n_groups = static_cast<uint32_t>(gridDim.x) / wgs_per_grp;
    const uint32_t grp     = CAUSAL ? opus_k2_map_lpt_idx(gid / wgs_per_grp, n_groups, lpt_desc) : (gid / wgs_per_grp);
    const uint32_t wg_sl   = gid % wgs_per_grp;
    const uint32_t qb_base = grp * static_cast<uint32_t>(kV2iQBlocksPerGroup);
    const uint32_t qb      = qb_base + static_cast<uint32_t>(qb_l);

    k2_v2i_load_mq32_q12_to_lds_512<LDS_BAR>(
        qn12_base, q_half_sc12_base, q_bias12_base, w_copy, M, qb_base, tid, s_q, s_bad_q_mask);

    const uint32_t n_tiles = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                             static_cast<uint32_t>(kKeyTileRows);
    uint32_t n_steps;
    if constexpr (SPARSE) {
        uint32_t n_blk = n_active_blocks;
        if (active_count != nullptr) {
            const int32_t c = *active_count;
            const uint32_t cu = (c > 0) ? static_cast<uint32_t>(c) : 0u;
            if (cu < n_blk) n_blk = cu;
        }
        n_steps = n_blk << spb_shift;
    } else {
        n_steps = (n_tiles + static_cast<uint32_t>(kV2iKeySubtiles) - 1u) /
                  static_cast<uint32_t>(kV2iKeySubtiles);
    }
    const uint32_t s0     = wg_sl * steps_per_wg;
    const uint32_t s1_raw = s0 + steps_per_wg;
    uint32_t       s1     = (s1_raw < n_steps) ? s1_raw : n_steps;
    if (s0 >= s1) return;

    auto phys_step = [&](uint32_t s) -> uint32_t {
        if constexpr (!SPARSE) {
            return s;
        } else {
            const uint32_t blk  = static_cast<uint32_t>(active_blocks[s >> spb_shift]);
            const uint32_t kabs = blk * sid_block_size + ((s & spb_mask) << kV2iStripShift);
            return (kabs >= key_base) ? ((kabs - key_base) >> kV2iStripShift) : 0u;
        }
    };

    const int      q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool     q_active   = (q_global_i < M);
    const uint32_t q_global   = static_cast<uint32_t>(q_global_i);

    const uint32_t vq = CAUSAL
        ? (q_active
            ? ((vis_in != nullptr) ? vis_in[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : 0u)
        : 0xFFFFFFFFu;

    const float raw_tq = (q_active && tau_in != nullptr) ? tau_in[q_global] : -FLT_MAX;
    const float tq     = (raw_tq == -FLT_MAX || tau_margin == 0.0f) ? raw_tq : (raw_tq - tau_margin);
    const bool row_bad_q = q_active && ((((s_bad_q_mask[qb_l] >> row) & 1u) != 0u) ||
                                        !isfinite(raw_tq) || (raw_tq == -FLT_MAX) || !isfinite(tq));
    bool row_ov = row_bad_q;
    if (sub == 0 && row_bad_q && hi16 == 0) {
        if (cand_cap < 0xFFFFFFFEu) {
            atomicMax(cand_cnt + q_global, cand_cap + 1u);
        } else {
            atomicExch(cand_cnt + q_global, cand_cap);
        }
        atomicExch(overflow_flag, 1u);
    }

    if constexpr (CAUSAL) {
        if (tid == 0) s_cta_max_vq = 0u;
        k2_cta_lds_barrier<LDS_BAR>();
        const uint32_t w_max = k2_wave_max_u32(vq);
        if (lane == 0 && sub == 0) atomicMax(&s_cta_max_vq, w_max);
        k2_cta_lds_barrier<LDS_BAR>();
        const uint32_t cta_max_vq = s_cta_max_vq;
        const uint32_t first_key  = key_base + (phys_step(s0) << kV2iStripShift);
        const uint32_t first_orig = k2_remap_compact_key(first_key, slab_orig_base, num_compact_slabs);
        if (cta_max_vq <= key_base || first_orig >= cta_max_vq) {
            return;
        }
        if constexpr (!SPARSE) {
            if (slab_orig_base == nullptr) {
                const uint32_t max_vis_steps =
                    ((cta_max_vq - key_base) + static_cast<uint32_t>(kV2iStripKeys) - 1u) >> kV2iStripShift;
                if (s1 > max_vis_steps) s1 = max_vis_steps;
                if (s0 >= s1) return;
            }
        }
    }

    const uint32_t key_end_abs = key_base + n_keys;
    const uint32_t tie_win_end = key_base + topk_u;
    const K2BufRsrc k_rsrc     = k2_make_buf_rsrc(idx_k_i4);
    const int ld_gp            = wave & 1;
    uint32_t staged            = 0u;

    auto flush_stage = [&]() {
        const uint32_t peer_n = static_cast<uint32_t>(__shfl_xor(static_cast<int>(staged), 16, 32));
        const uint32_t pair_n = staged + peer_n;
        uint32_t base_at = 0u;
        uint32_t ov_now  = 0u;
        if (hi16 == 0 && pair_n != 0u) {
            if (!row_ov) {
                base_at = atomicAdd(cand_cnt + q_global, pair_n);
                if (pair_n > cand_cap || base_at > cand_cap - pair_n) {
                    atomicExch(overflow_flag, 1u);
                    ov_now = 1u;
                }
            } else {
                ov_now = 1u;
            }
        }
        const uint32_t peer_base = static_cast<uint32_t>(__shfl_xor(static_cast<int>(base_at), 16, 32));
        const uint32_t peer_ov   = static_cast<uint32_t>(__shfl_xor(static_cast<int>(ov_now), 16, 32));
        if ((ov_now | peer_ov) != 0u) {
            row_ov = true;
        }
        if (!row_ov) {
            const uint32_t at0 = (hi16 == 0) ? base_at : (peer_base + peer_n);
            OpusK2Cand* q_out = out_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);
            for (uint32_t i = 0u; i < staged; ++i) {
                if (at0 + i < cand_cap) {
                    q_out[at0 + i] = s_stage[static_cast<uint32_t>(tid) + i * static_cast<uint32_t>(kV2iBlockThreads)];
                }
            }
        }
        staged = 0u;
    };

    // Stage 2's keeper rule, applied inline to the exact Q12 score. `v` stays a
    // compile-time index so sum[] never needs dynamic register addressing (which
    // is what would otherwise force a scratch spill of the 8-float accumulator).
    auto stage_candidates = [&](uint32_t cur_tile_abs, const float (&sum)[8]) {
        uint32_t cand_mask = 0u;
        if (q_active && !row_ov) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t src_l    = static_cast<uint32_t>((v << 1) | hi16);
                const uint32_t key_abs  = cur_tile_abs + src_l;
                if (key_abs < key_end_abs) {
                    const uint32_t orig_key = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                    if (!CAUSAL || orig_key < vq) {
                        const float sv = sum[v];
                        if (sv > tq || (orig_key < tie_win_end && sv == tq)) {
                            cand_mask |= (1u << v);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const uint32_t mine = (cand_mask >> v) & 1u;
            if (k2_ballot_nonzero(
                    (mine != 0u && staged >= static_cast<uint32_t>(kV2iStagePerThread)) ? 1u : 0u)) {
                flush_stage();
            }
            if (mine != 0u) {
                const uint32_t key_abs = cur_tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                OpusK2Cand e;
                e.key   = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                e.score = sum[v];
                s_stage[static_cast<uint32_t>(tid) + staged * static_cast<uint32_t>(kV2iBlockThreads)] = e;
                ++staged;
            }
        }
    };

    K2V2iPrefetchRegs pf;
    k2_v2i_issue_key_strip<W96_MALL_COLOR_OPT>(pf, k_rsrc, key_base, key_end_abs, phys_step(s0), n_tiles, sub, ld_gp, lane);
    k2_v2i_commit_key_strip(s_kbuf[0], pf, sub, ld_gp, lane);
    k2_cta_lds_barrier<LDS_BAR>();

    for (uint32_t st = s0; st < s1; ++st) {
        const uint32_t pst = phys_step(st);
        if constexpr (CAUSAL) {
            if constexpr (SPARSE) {
                if (key_base + (pst << kV2iStripShift) >= s_cta_max_vq) break;
            } else if (slab_orig_base != nullptr) {
                const uint32_t strip_k = key_base + (pst << kV2iStripShift);
                if (k2_remap_compact_key(strip_k, slab_orig_base, num_compact_slabs) >= s_cta_max_vq) break;
            }
        }
        const int  buf_cur = static_cast<int>((st - s0) & 1u);
        const int  buf_nxt = buf_cur ^ 1;
        const bool has_nxt = (st + 1u < s1);
        if (has_nxt) {
            k2_v2i_issue_key_strip<W96_MALL_COLOR_OPT>(
                pf, k_rsrc, key_base, key_end_abs, phys_step(st + 1u), n_tiles, sub, ld_gp, lane);
        }

        const uint32_t tile_idx     = pst * static_cast<uint32_t>(kV2iKeySubtiles) + static_cast<uint32_t>(sub);
        const uint32_t cur_tile_abs = key_base + (tile_idx << 4);
        bool do_compute = (tile_idx < n_tiles) && (k2_ballot_nonzero((q_active && !row_ov) ? 1u : 0u) != 0u);
        if constexpr (CAUSAL) {
            if (do_compute) {
                const uint32_t cur_tile_orig =
                    k2_remap_compact_key(cur_tile_abs, slab_orig_base, num_compact_slabs);
                do_compute = (__builtin_amdgcn_ballot_w32(cur_tile_orig < vq) != 0u);
            }
        }
        if (do_compute) {
            K2KeyTile kt;
            k2_v2i_tile_from_strip(kt, s_kbuf[buf_cur], sub, row);
            float sum[8];
            k2_wmma_score_tile_loaded<12>(s_q[qb_l], kt, row, hi16, sum);
            stage_candidates(cur_tile_abs, sum);
        }

        if (has_nxt) {
            k2_v2i_commit_key_strip(s_kbuf[buf_nxt], pf, sub, ld_gp, lane);
            k2_cta_lds_barrier<LDS_BAR>();
        }
    }

    if (k2_ballot_nonzero(staged)) flush_stage();
}

// ============================================================================
// W92-P2: OpusK2 V2_INLINE Q8 upper-bound screen + lazy L1 0-ULP Q12 rescore
// ============================================================================
// Opt-in (NEFON_DSA_OPUS_K2_V2_INLINE_Q8R=1, default 0). Keeps V2_INLINE's
// MQ=32, 512T, 128-key/strip, 4-slot s_stage topology so it stacks directly
// with SPARSE=true (W85-T6 Box64) and Mode-B (slab_orig_base), with zero Stage-2
// launch and zero extra scratch VRAM.
//
// Static LDS budget (gfx1100: 65,536 B/CTA, 131,072 B/WGP):
//     s_q      2 * kV2iQ8rQBlockLdsBytes (2 * 10,752) = 21,504 B  (-7,680 B)
//     s_kbuf   2 * sizeof(K2V2iQ8rSharedKeyStrip)     = 20,480 B  (+2,048 B)
//     s_stage  512 * 4 * sizeof(OpusK2Cand)           = 16,384 B
//     s_bad_q_mask[2] + s_cta_max_vq                  =     12 B
//                                               total = 58,380 B  (57.01 KiB)
//   -> 2 * 58,380 = 116,760 B <= 131,072 B (2 CTAs/WGP!).
inline constexpr int kV2iQ8rQBlockLdsBytes = kV2QBlockLdsBytes; // 10,752 B
static_assert(kV2iQ8rQBlockLdsBytes == kQ8BytesPerQBlock + kQMetaBytes + kQWBytes + kV2ErrFinalBytes,
              "Q8R qblock LDS layout check");

struct alignas(16) K2V2iQ8rSharedKeyStrip {
    uint2    k[kV2iKeySubtiles][kIdxKTiles][kKeyTileRows];                   // 8,192 B: [sub][kt][key16]
    uint2    sc[kV2iKeySubtiles][kKeyTileRows];                              // 1,024 B: [sub][key16] packed 4x fp16
    alignas(8) uint16_t kl_h[kV2iKeySubtiles][kKeyTileRows][kIdxNumGroups];  // 1,024 B: [sub][key16][g] bf16-up
};
static_assert(sizeof(K2V2iQ8rSharedKeyStrip) == 10240, "K2V2iQ8rSharedKeyStrip size check");
static_assert(kV2iQBlocksPerGroup * kV2iQ8rQBlockLdsBytes +
              2 * static_cast<int>(sizeof(K2V2iQ8rSharedKeyStrip)) +
              kV2iBlockThreads * kV2iStagePerThread * static_cast<int>(sizeof(OpusK2Cand)) +
              (kV2iQBlocksPerGroup + 1) * static_cast<int>(sizeof(uint32_t)) == 58380,
              "W92-P2 Q8R static LDS budget must be exactly 58,380 B (57.01 KiB)");
static_assert(sizeof(K2V2iQ8rSharedKeyStrip) >= kV2iQBlocksPerGroup * 256 * sizeof(float),
              "s_kbuf[0] must hold s_err_tmp during Q8R query load (2 * 256 floats = 2,048 B)");

struct K2V2iQ8rPrefetchRegs {
    uint4 kv0;
    uint4 kv1;
    uint2 sc;
    bool  k_valid;
};

__device__ __forceinline__ uint16_t k2_v2i_q8r_calc_k_l2_bf16_up(
    const uint2& ku0, const uint2& ku1, uint32_t sc_word, int g)
{
    const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
    const float g_sc = fabsf(k2_f16_bits_to_f32(s_bits));
    const int32_t u2 = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, ku0.x, ku0.y) +
                       k2_iu4_dot16_fast<false>(ku1.x, ku1.y, ku1.x, ku1.y);
    const int32_t u1 = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, 0x11111111u, 0x11111111u) +
                       k2_iu4_dot16_fast<false>(ku1.x, ku1.y, 0x11111111u, 0x11111111u);
    const int32_t v2i = 4 * u2 - 60 * u1 + 7200;
    return opus_k2_q8r_f32_nonneg_to_bf16_up(g_sc * sqrtf(static_cast<float>(v2i > 32 ? v2i : 32)));
}

// Cooperative 512-thread loader (256 thr/qblock): unpacks Q12 -> balanced Q8 +
// exact per-(query,group) L2 Cauchy-Schwarz coeff E_g into s_q (21,504 B).
// Reuses s_kbuf[0] as temporary err_pair scratch (2,048 B) before key prefetch.
template <bool LDS_BAR = false>
__device__ __forceinline__ void k2_v2i_q8r_load_mq32_to_lds_512(
    const uint8_t* __restrict__ qn12_base,
    const float*   __restrict__ q_half_sc12_base,
    const float*   __restrict__ w_copy,
    int                         M,
    uint32_t                    qb_base,
    int                         tid,
    uint8_t                     (&s_q)[kV2iQBlocksPerGroup][kV2iQ8rQBlockLdsBytes],
    float*                      s_err_tmp,
    uint32_t                    (&s_bad_q_mask)[kV2iQBlocksPerGroup])
{
    const K2BufRsrc qn_rsrc  = k2_make_buf_rsrc(qn12_base);
    const K2BufRsrc qhs_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc12_base));
    const K2BufRsrc w_rsrc   = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(w_copy));

    const int      qb_loc  = tid >> 8;         // 0..1
    const int      sub_tid = tid & 255;        // 0..255
    const int      r       = sub_tid & (kQBlockRows - 1);
    const int      hg      = sub_tid >> 4;     // 0..15 == h * kIdxNumGroups + g
    const int      h       = hg >> 2;
    const int      g       = hg & 3;
    const uint32_t qb      = qb_base + static_cast<uint32_t>(qb_loc);
    const size_t   q       = static_cast<size_t>(qb) * kQBlockRows + static_cast<size_t>(r);
    const bool     active  = (q < static_cast<size_t>(M));
    bool row_bad = false;

    if (tid < kV2iQBlocksPerGroup) s_bad_q_mask[tid] = 0u;
    uint8_t* qb_lds = s_q[qb_loc];
    K2QMeta* s_meta = reinterpret_cast<K2QMeta*>(qb_lds + kQ8BytesPerQBlock);
    float*   s_w    = reinterpret_cast<float*>(qb_lds + kQ8BytesPerQBlock + kQMetaBytes);
    float*   s_err  = reinterpret_cast<float*>(qb_lds + kQ8BytesPerQBlock + kQMetaBytes + kQWBytes);

    if (sub_tid < kIdxHeads * kQBlockRows) {
        const int hw = sub_tid >> 4;
        const uint32_t w_off = static_cast<uint32_t>(q * kIdxHeads + static_cast<size_t>(hw)) * 4u;
        const float wh = active ? __uint_as_float(k2_buf_ld_b32(w_rsrc, w_off)) : 0.0f;
        s_w[sub_tid] = wh;
        if (active && (!isfinite(wh) || (wh != 0.0f && (fabsf(wh) < 1e-28f || fabsf(wh) > 1e8f)))) {
            row_bad = true;
        }
    }
    k2_cta_lds_barrier<LDS_BAR>();

    float qhs12 = 0.0f;
    int32_t sum_q8 = 0;
    uint32_t sum_sq_r = 0u;
    if (active) {
        const uint32_t m_off = static_cast<uint32_t>(
            q * (kIdxHeads * kIdxNumGroups) + static_cast<size_t>(hg)) * 4u;
        qhs12 = __uint_as_float(k2_buf_ld_b32(qhs_rsrc, m_off));
    }

    #pragma clang loop unroll(disable)
    for (int sub = 0; sub < 2; ++sub) {
        const int k = g * 2 + sub;
        uint4 out_q8 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4 p0 = k2_buf_ld_b128(qn_rsrc, static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k, r)));
            const uint2 p1 = k2_buf_ld_b64 (qn_rsrc, static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k, r)));

            uint32_t q8_hi[2] = {0u, 0u};
            uint32_t q8_lo[2] = {0u, 0u};
            #pragma clang loop unroll(disable)
            for (int wi = 0; wi < 2; ++wi) {
                const uint32_t hw = (wi == 0) ? p0.x : p0.y;
                const uint32_t mw = (wi == 0) ? p0.z : p0.w;
                const uint32_t lw = (wi == 0) ? p1.x : p1.y;
                uint32_t ohi = 0u;
                uint32_t olo = 0u;
                #pragma clang loop unroll(disable)
                for (int j = 0; j < 8; ++j) {
                    const uint32_t sh = static_cast<uint32_t>(j * 4);
                    int32_t n_hi = static_cast<int32_t>((hw >> sh) & 0xFu);
                    if (n_hi >= 8) n_hi -= 16;
                    const int32_t n_mid = static_cast<int32_t>((mw >> sh) & 0xFu);
                    const int32_t n_lo  = static_cast<int32_t>((lw >> sh) & 0xFu);
                    const int32_t q12 = (n_hi << 8) + (n_mid << 4) + n_lo;
                    const int32_t q8  = opus_k2_q12_to_q8_round(q12);
                    const int32_t rv  = q12 - q8 * 16;
                    sum_q8 += q8;
                    sum_sq_r += static_cast<uint32_t>(rv * rv);
                    const uint32_t qb8 = static_cast<uint32_t>(q8);
                    ohi |= ((qb8 >> 4) & 0xFu) << sh;
                    olo |= (qb8 & 0xFu) << sh;
                }
                q8_hi[wi] = ohi;
                q8_lo[wi] = olo;
            }
            out_q8 = make_uint4(q8_hi[0], q8_hi[1], q8_lo[0], q8_lo[1]);
        }
        *reinterpret_cast<uint4*>(qb_lds + ((h * kIdxKTiles + k) * kQBlockRows + r) * 16) = out_q8;
    }

    const float e_hg = active ? opus_k2_twostage_group_l2_coeff(sum_sq_r, qhs12) : 0.0f;
    const float wh   = active ? s_w[h * kQBlockRows + r] : 0.0f;
    const float we   = fabsf(wh) * e_hg;
    float err_hg = 0.0f;
    if (active && (e_hg < 0.0f || (wh != 0.0f && qhs12 != 0.0f && (we < 1e-28f || !isfinite(we))))) {
        row_bad = true;
    } else if (active && e_hg > 0.0f && wh != 0.0f) {
        err_hg = we;
    }
    K2QMeta e;
    e.half_sc = (active && e_hg >= 0.0f) ? (16.0f * qhs12) : 0.0f;
    e.bias    = active ? (-15 * sum_q8) : 0;
    s_meta[hg * kQBlockRows + r] = e;

    s_err_tmp[qb_loc * 256 + sub_tid] = err_hg;
    k2_cta_lds_barrier<LDS_BAR>();
    if (sub_tid < kIdxNumGroups * kQBlockRows) {
        const float* et = s_err_tmp + qb_loc * 256;
        const float eg_tot = ((et[sub_tid] + et[sub_tid + 64]) +
                              (et[sub_tid + 128] + et[sub_tid + 192])) * (1.0f + 1e-4f);
        s_err[sub_tid] = (isfinite(eg_tot) && eg_tot >= 0.0f) ? eg_tot : 0.0f;
        if (active && (!isfinite(eg_tot) || eg_tot < 0.0f)) {
            row_bad = true;
        }
    }
    if (row_bad) {
        atomicOr(&s_bad_q_mask[qb_loc], 1u << static_cast<uint32_t>(r));
    }
    k2_cta_lds_barrier<LDS_BAR>();
}

// gp==0 loads full 8 B sc (+64); gp==1 loads only 4 B sc.y (+68), cutting gp=1 sc bytes in half.
template <bool W96_MALL_COLOR_OPT = false>
__device__ __forceinline__ void k2_v2i_q8r_issue_key_strip(
    K2V2iQ8rPrefetchRegs& regs,
    K2BufRsrc             k_rsrc,
    uint32_t              key_base,
    uint32_t              key_end_abs,
    uint32_t              step,
    uint32_t              n_tiles,
    int                   sub,
    int                   gp,
    int                   lane)
{
    const uint32_t tile_idx = step * static_cast<uint32_t>(kV2iKeySubtiles) + static_cast<uint32_t>(sub);
    const uint32_t k_abs = key_base + (tile_idx << 4) + static_cast<uint32_t>(lane);
    const bool k_valid = (lane < kKeyTileRows) && (tile_idx < n_tiles) && (k_abs < key_end_abs);
    regs.k_valid = k_valid;
    if (k_valid) {
        const uint32_t k_off = k_abs * static_cast<uint32_t>(kIdxKRowBytesI4);
        regs.kv0 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(gp * 32));
        regs.kv1 = k2_buf_ld_b128<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(gp * 32 + 16));
        if (gp == 0) {
            regs.sc = k2_buf_ld_b64<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(kIdxKNibbleBytes));
        } else {
            regs.sc = make_uint2(0u, k2_buf_ld_b32<W96_MALL_COLOR_OPT>(k_rsrc, k_off + static_cast<uint32_t>(kIdxKNibbleBytes + 4)));
        }
    } else {
        regs.kv0 = make_uint4(0u, 0u, 0u, 0u);
        regs.kv1 = make_uint4(0u, 0u, 0u, 0u);
        regs.sc  = make_uint2(0u, 0u);
    }
}

// Commits nibbles, sc (gp==0 only), and packed BF16-up kl_h (gp==0 -> [0,1], gp==1 -> [2,3]).
// Inf/NaN FP16 scales encode kl_h == 0x7F80 (+inf), caught fail-closed inside Q8R screen.
__device__ __forceinline__ void k2_v2i_q8r_commit_key_strip(
    K2V2iQ8rSharedKeyStrip&      dst,
    const K2V2iQ8rPrefetchRegs&  regs,
    int                          sub,
    int                          gp,
    int                          lane)
{
    if (lane < kKeyTileRows) {
        const uint2 ku0 = make_uint2(regs.kv0.x, regs.kv0.y);
        const uint2 ku1 = make_uint2(regs.kv0.z, regs.kv0.w);
        const uint2 ku2 = make_uint2(regs.kv1.x, regs.kv1.y);
        const uint2 ku3 = make_uint2(regs.kv1.z, regs.kv1.w);
        dst.k[sub][gp * 4 + 0][lane] = ku0;
        dst.k[sub][gp * 4 + 1][lane] = ku1;
        dst.k[sub][gp * 4 + 2][lane] = ku2;
        dst.k[sub][gp * 4 + 3][lane] = ku3;
        if (gp == 0) {
            dst.sc[sub][lane] = regs.sc;
            const uint32_t kl01 = regs.k_valid
                ? (static_cast<uint32_t>(k2_v2i_q8r_calc_k_l2_bf16_up(ku0, ku1, regs.sc.x, 0)) |
                   (static_cast<uint32_t>(k2_v2i_q8r_calc_k_l2_bf16_up(ku2, ku3, regs.sc.x, 1)) << 16))
                : 0u;
            *reinterpret_cast<uint32_t*>(&dst.kl_h[sub][lane][0]) = kl01;
        } else {
            const uint32_t kl23 = regs.k_valid
                ? (static_cast<uint32_t>(k2_v2i_q8r_calc_k_l2_bf16_up(ku0, ku1, regs.sc.y, 2)) |
                   (static_cast<uint32_t>(k2_v2i_q8r_calc_k_l2_bf16_up(ku2, ku3, regs.sc.y, 3)) << 16))
                : 0u;
            *reinterpret_cast<uint32_t*>(&dst.kl_h[sub][lane][2]) = kl23;
        }
    }
}

// Q8 upper-bound scorer: 64 v_wmma_i32_16x16x16_iu4/tile (16 static inside unroll(disable) h loop),
// 512 B/lane s_q LDS loads, ZERO ds_bpermute, ZERO inner sched_barrier(0).
__device__ __forceinline__ void k2_v2i_q8r_score_tile_loaded(
    const uint8_t*                s_q,
    const K2V2iQ8rSharedKeyStrip& strip,
    int                           sub,
    int                           row,
    int                           hi16,
    float                         (&sum)[8])
{
    #pragma unroll
    for (int v = 0; v < 8; ++v) sum[v] = 0.0f;

    const uint8_t* s_p0   = s_q;
    const K2QMeta* s_meta = reinterpret_cast<const K2QMeta*>(s_q + kQ8BytesPerQBlock);
    const float*   s_w    = reinterpret_cast<const float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes);
    const float*   s_err  = reinterpret_cast<const float*>(s_q + kQ8BytesPerQBlock + kQMetaBytes + kQWBytes);

    uint32_t sp01[8], sp23[8];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_l = (v << 1) | hi16;
        const uint2 sc = strip.sc[sub][src_l];
        sp01[v] = sc.x;
        sp23[v] = sc.y;
    }

    uint2 ku[kIdxKTiles];
    #pragma unroll
    for (int k = 0; k < kIdxKTiles; ++k) ku[k] = strip.k[sub][k][row];

    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) acc_h[v] = 0.0f;

        #pragma unroll
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const int k0 = g * 2;
            const uint2 ku0 = ku[k0];
            const uint2 ku1 = ku[k0 + 1];
            const k2_i2 fk0 = {static_cast<int32_t>(ku0.x), static_cast<int32_t>(ku0.y)};
            const k2_i2 fk1 = {static_cast<int32_t>(ku1.x), static_cast<int32_t>(ku1.y)};
            const int lds_p0_0 = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 16;
            const uint4 qv0 = k2_ld_u4(s_p0 + lds_p0_0);
            const uint4 qv1 = k2_ld_u4(s_p0 + lds_p0_0 + kQBlockRows * 16);

            k2_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
            const k2_i2 fqh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
            const k2_i2 fqh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
            c = k2_wmma_iu4<true>(fk0, fqh0, c);
            c = k2_wmma_iu4<true>(fk1, fqh1, c);
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
            }
            const k2_i2 fql0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
            const k2_i2 fql1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
            c = k2_wmma_iu4<false>(fk0, fql0, c);
            c = k2_wmma_iu4<false>(fk1, fql1, c);

            const K2QMeta qm = s_meta[(h * kIdxNumGroups + g) * kQBlockRows + row];
            const float qhs = qm.half_sc;
            const int32_t qb_val = qm.bias;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int32_t cv = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 1) + qb_val;
                const uint32_t sp = (g < 2) ? sp01[v] : sp23[v];
                const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
                const float g_sc = k2_f16_bits_to_f32(s_bits);
                const float c_scaled = static_cast<float>(cv) * qhs;
                acc_h[v] = fmaf(c_scaled, g_sc, acc_h[v]);
            }
        }

        const float wh = s_w[h * kQBlockRows + row];
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            sum[v] = fmaf(wh, fmaxf(0.0f, acc_h[v]), sum[v]);
        }
    }

    const float eg0 = s_err[0 * kQBlockRows + row];
    const float eg1 = s_err[1 * kQBlockRows + row];
    const float eg2 = s_err[2 * kQBlockRows + row];
    const float eg3 = s_err[3 * kQBlockRows + row];
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_l = (v << 1) | hi16;
        const uint2 klp = *reinterpret_cast<const uint2*>(&strip.kl_h[sub][src_l][0]);
        sum[v] = opus_k2_q8r_screen_ub(sum[v], eg0, eg1, eg2, eg3, klp.x, klp.y);
    }
}

// Lazy exact 0-ULP Q12 rescore for a single survivor (row, src_l).
// Reads key nibbles + scales from LDS strip (0 HBM key re-reads) and Q12 descriptor
// from L1-hot buffers; operation order matches k2_wmma_score_tile_loaded<12> bit-identically.
__device__ __forceinline__ float k2_v2i_q8r_rescore_one_q12_l1(
    K2BufRsrc                     qn12_rsrc,
    K2BufRsrc                     qhs12_rsrc,
    K2BufRsrc                     qb12_rsrc,
    const float*                  s_w,
    const K2V2iQ8rSharedKeyStrip& strip,
    int                           sub,
    uint32_t                      qb,
    uint32_t                      q_global,
    int                           row,
    uint32_t                      src_l)
{
    const uint2 sc_u2 = strip.sc[sub][src_l];
    const uint32_t q_meta_base = q_global * static_cast<uint32_t>(kIdxHeads * kIdxNumGroups);

    float sum = 0.0f;
    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h = 0.0f;
        #pragma clang loop unroll(disable)
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const int k0 = g * 2;
            const uint2 ku0 = strip.k[sub][k0][src_l];
            const uint2 ku1 = strip.k[sub][k0 + 1][src_l];
            const uint4 q0a = k2_buf_ld_b128(qn12_rsrc, static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k0,     row)));
            const uint4 q0b = k2_buf_ld_b128(qn12_rsrc, static_cast<uint32_t>(qn_q12_p0_offset(qb, h, k0 + 1, row)));
            const uint2 q1a = k2_buf_ld_b64 (qn12_rsrc, static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k0,     row)));
            const uint2 q1b = k2_buf_ld_b64 (qn12_rsrc, static_cast<uint32_t>(qn_q12_p1_offset(qb, h, k0 + 1, row)));

            const int32_t c_hi  = k2_iu4_dot16_fast<true> (ku0.x, ku0.y, q0a.x, q0a.y) +
                                  k2_iu4_dot16_fast<true> (ku1.x, ku1.y, q0b.x, q0b.y);
            const int32_t c_mid = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, q0a.z, q0a.w) +
                                  k2_iu4_dot16_fast<false>(ku1.x, ku1.y, q0b.z, q0b.w);
            const int32_t c_lo  = k2_iu4_dot16_fast<false>(ku0.x, ku0.y, q1a.x, q1a.y) +
                                  k2_iu4_dot16_fast<false>(ku1.x, ku1.y, q1b.x, q1b.y);

            int32_t c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_mid;
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4) + c_lo;
            const uint32_t m_off = (q_meta_base + static_cast<uint32_t>(h * kIdxNumGroups + g)) * 4u;
            const float qhs12 = __uint_as_float(k2_buf_ld_b32(qhs12_rsrc, m_off));
            const int32_t qb_val = static_cast<int32_t>(k2_buf_ld_b32(qb12_rsrc, m_off));
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + qb_val;

            const uint32_t sp = (g < 2) ? sc_u2.x : sc_u2.y;
            const uint16_t s_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
            const float g_sc = k2_f16_bits_to_f32(s_bits);
            acc_h = fmaf(static_cast<float>(c) * qhs12, g_sc, acc_h);
        }
        sum = fmaf(s_w[h * kQBlockRows + row], fmaxf(0.0f, acc_h), sum);
    }
    return sum;
}

template <bool CAUSAL, bool SPARSE, bool LDS_BAR = false, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(kV2iBlockThreads, 1)
void opus_k2_v2_inline_mq32_q8r_kernel(
    const uint8_t*  __restrict__ qn12_base,
    const float*    __restrict__ q_half_sc12_base,
    const int32_t*  __restrict__ q_bias12_base,
    const float*    __restrict__ w_copy,
    const float*    __restrict__ tau_in,
    const uint32_t* __restrict__ vis_in,
    const uint8_t*  __restrict__ idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    uint32_t        steps_per_wg,
    uint32_t        wgs_per_grp,
    float           tau_margin,
    OpusK2Cand*     __restrict__ out_cands,
    uint32_t*       __restrict__ cand_cnt,
    uint32_t*       __restrict__ overflow_flag,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    const int32_t*  __restrict__ active_blocks,
    uint32_t        n_active_blocks,
    const int32_t*  __restrict__ active_count,
    uint32_t        sid_block_size,
    uint32_t        spb_shift,
    uint32_t        spb_mask,
    const uint32_t* __restrict__ slab_orig_base,
    uint32_t        num_compact_slabs,
    bool            lpt_desc = false)
{
    __shared__ __align__(16) uint8_t                s_q[kV2iQBlocksPerGroup][kV2iQ8rQBlockLdsBytes];
    __shared__ __align__(16) K2V2iQ8rSharedKeyStrip s_kbuf[2];
    __shared__ OpusK2Cand                           s_stage[kV2iBlockThreads * kV2iStagePerThread];
    __shared__ uint32_t                             s_bad_q_mask[kV2iQBlocksPerGroup];
    __shared__ uint32_t                             s_cta_max_vq;

    const uint32_t gid  = static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;   // 0..15
    const int      lane = tid & 31;
    const int      sub  = wave >> 1;  // 0..7  16-key subtile inside the 128-key strip
    const int      qb_l = wave & 1;   // 0..1  16-query block inside the MQ=32 group
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;

    const uint32_t n_groups = static_cast<uint32_t>(gridDim.x) / wgs_per_grp;
    const uint32_t grp      = CAUSAL ? opus_k2_map_lpt_idx(gid / wgs_per_grp, n_groups, lpt_desc) : (gid / wgs_per_grp);
    const uint32_t wg_sl    = gid % wgs_per_grp;
    const uint32_t qb_base  = grp * static_cast<uint32_t>(kV2iQBlocksPerGroup);
    const uint32_t qb       = qb_base + static_cast<uint32_t>(qb_l);

    k2_v2i_q8r_load_mq32_to_lds_512<LDS_BAR>(
        qn12_base, q_half_sc12_base, w_copy, M, qb_base, tid, s_q,
        reinterpret_cast<float*>(&s_kbuf[0]), s_bad_q_mask);

    const uint32_t n_tiles = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                             static_cast<uint32_t>(kKeyTileRows);
    uint32_t n_steps;
    if constexpr (SPARSE) {
        uint32_t n_blk = n_active_blocks;
        if (active_count != nullptr) {
            const int32_t c = *active_count;
            const uint32_t cu = (c > 0) ? static_cast<uint32_t>(c) : 0u;
            if (cu < n_blk) n_blk = cu;
        }
        n_steps = n_blk << spb_shift;
    } else {
        n_steps = (n_tiles + static_cast<uint32_t>(kV2iKeySubtiles) - 1u) /
                  static_cast<uint32_t>(kV2iKeySubtiles);
    }
    const uint32_t s0     = wg_sl * steps_per_wg;
    const uint32_t s1_raw = s0 + steps_per_wg;
    uint32_t       s1     = (s1_raw < n_steps) ? s1_raw : n_steps;
    if (s0 >= s1) return;

    auto phys_step = [&](uint32_t s) -> uint32_t {
        if constexpr (!SPARSE) {
            return s;
        } else {
            const uint32_t blk  = static_cast<uint32_t>(active_blocks[s >> spb_shift]);
            const uint32_t kabs = blk * sid_block_size + ((s & spb_mask) << kV2iStripShift);
            return (kabs >= key_base) ? ((kabs - key_base) >> kV2iStripShift) : 0u;
        }
    };

    const int      q_global_i = static_cast<int>(qb) * kQBlockRows + row;
    const bool     q_active   = (q_global_i < M);
    const uint32_t q_global   = static_cast<uint32_t>(q_global_i);

    const uint32_t vq = CAUSAL
        ? (q_active
            ? ((vis_in != nullptr) ? vis_in[q_global] : static_cast<uint32_t>(past_len + q_global_i + 1))
            : 0u)
        : 0xFFFFFFFFu;

    const float raw_tq = (q_active && tau_in != nullptr) ? tau_in[q_global] : -FLT_MAX;
    const float tq     = (raw_tq == -FLT_MAX || tau_margin == 0.0f) ? raw_tq : (raw_tq - tau_margin);
    const bool row_bad_q = q_active && ((((s_bad_q_mask[qb_l] >> row) & 1u) != 0u) ||
                                        !isfinite(raw_tq) || (raw_tq == -FLT_MAX) || !isfinite(tq));
    bool row_ov = row_bad_q;
    if (sub == 0 && row_bad_q && hi16 == 0) {
        if (cand_cap < 0xFFFFFFFEu) {
            atomicMax(cand_cnt + q_global, cand_cap + 1u);
        } else {
            atomicExch(cand_cnt + q_global, cand_cap);
        }
        atomicExch(overflow_flag, 1u);
    }

    if constexpr (CAUSAL) {
        if (tid == 0) s_cta_max_vq = 0u;
        k2_cta_lds_barrier<LDS_BAR>();
        const uint32_t w_max = k2_wave_max_u32(vq);
        if (lane == 0 && sub == 0) atomicMax(&s_cta_max_vq, w_max);
        k2_cta_lds_barrier<LDS_BAR>();
        const uint32_t cta_max_vq = s_cta_max_vq;
        const uint32_t first_key  = key_base + (phys_step(s0) << kV2iStripShift);
        const uint32_t first_orig = k2_remap_compact_key(first_key, slab_orig_base, num_compact_slabs);
        if (cta_max_vq <= key_base || first_orig >= cta_max_vq) {
            return;
        }
        if constexpr (!SPARSE) {
            if (slab_orig_base == nullptr) {
                const uint32_t max_vis_steps =
                    ((cta_max_vq - key_base) + static_cast<uint32_t>(kV2iStripKeys) - 1u) >> kV2iStripShift;
                if (s1 > max_vis_steps) s1 = max_vis_steps;
                if (s0 >= s1) return;
            }
        }
    }

    const uint32_t key_end_abs = key_base + n_keys;
    const uint32_t tie_win_end = key_base + topk_u;
    const K2BufRsrc k_rsrc     = k2_make_buf_rsrc(idx_k_i4);
    const K2BufRsrc qn12_rsrc  = k2_make_buf_rsrc(qn12_base);
    const K2BufRsrc qhs12_rsrc = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_half_sc12_base));
    const K2BufRsrc qb12_rsrc  = k2_make_buf_rsrc(reinterpret_cast<const uint8_t*>(q_bias12_base));
    const float* s_w_qb        = reinterpret_cast<const float*>(s_q[qb_l] + kQ8BytesPerQBlock + kQMetaBytes);
    const int ld_gp            = wave & 1;
    uint32_t staged            = 0u;

    auto flush_stage = [&]() {
        const uint32_t peer_n = static_cast<uint32_t>(__shfl_xor(static_cast<int>(staged), 16, 32));
        const uint32_t pair_n = staged + peer_n;
        uint32_t base_at = 0u;
        uint32_t ov_now  = 0u;
        if (hi16 == 0 && pair_n != 0u) {
            if (!row_ov) {
                base_at = atomicAdd(cand_cnt + q_global, pair_n);
                if (pair_n > cand_cap || base_at > cand_cap - pair_n) {
                    atomicExch(overflow_flag, 1u);
                    ov_now = 1u;
                }
            } else {
                ov_now = 1u;
            }
        }
        const uint32_t peer_base = static_cast<uint32_t>(__shfl_xor(static_cast<int>(base_at), 16, 32));
        const uint32_t peer_ov   = static_cast<uint32_t>(__shfl_xor(static_cast<int>(ov_now), 16, 32));
        if ((ov_now | peer_ov) != 0u) {
            row_ov = true;
        }
        if (!row_ov) {
            const uint32_t at0 = (hi16 == 0) ? base_at : (peer_base + peer_n);
            OpusK2Cand* q_out = out_cands + static_cast<size_t>(q_global) * static_cast<size_t>(cand_cap);
            for (uint32_t i = 0u; i < staged; ++i) {
                if (at0 + i < cand_cap) {
                    q_out[at0 + i] = s_stage[static_cast<uint32_t>(tid) + i * static_cast<uint32_t>(kV2iBlockThreads)];
                }
            }
        }
        staged = 0u;
    };

    auto screen_and_rescore = [&](const K2V2iQ8rSharedKeyStrip& strip,
                                  uint32_t cur_tile_abs,
                                  const float (&ub_sum)[8]) {
        uint32_t surv_mask = 0u;
        if (q_active && !row_ov) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t src_l   = static_cast<uint32_t>((v << 1) | hi16);
                const uint32_t key_abs = cur_tile_abs + src_l;
                if (key_abs < key_end_abs) {
                    const uint32_t orig_key = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                    if ((!CAUSAL || orig_key < vq) &&
                        opus_k2_q8r_should_rescore(ub_sum[v], tq, orig_key, tie_win_end)) {
                        surv_mask |= (1u << v);
                    }
                }
            }
        }
        uint32_t m = surv_mask;
        while (k2_ballot_nonzero(m)) {
            if (k2_ballot_nonzero((staged >= static_cast<uint32_t>(kV2iStagePerThread)) ? 1u : 0u)) {
                flush_stage();
            }
            if (m != 0u) {
                const int v = __ffs(static_cast<int>(m)) - 1;
                m &= m - 1u;
                const uint32_t src_l    = static_cast<uint32_t>((v << 1) | hi16);
                const uint32_t key_abs  = cur_tile_abs + src_l;
                const uint32_t orig_key = k2_remap_compact_key(key_abs, slab_orig_base, num_compact_slabs);
                const float s12 = k2_v2i_q8r_rescore_one_q12_l1(
                    qn12_rsrc, qhs12_rsrc, qb12_rsrc, s_w_qb, strip, sub, qb, q_global, row, src_l);
                if (s12 > tq || (orig_key < tie_win_end && s12 == tq)) {
                    OpusK2Cand e;
                    e.key   = orig_key;
                    e.score = s12;
                    s_stage[static_cast<uint32_t>(tid) + staged * static_cast<uint32_t>(kV2iBlockThreads)] = e;
                    ++staged;
                }
            }
        }
    };

    K2V2iQ8rPrefetchRegs pf;
    k2_v2i_q8r_issue_key_strip<W96_MALL_COLOR_OPT>(pf, k_rsrc, key_base, key_end_abs, phys_step(s0), n_tiles, sub, ld_gp, lane);
    k2_v2i_q8r_commit_key_strip(s_kbuf[0], pf, sub, ld_gp, lane);
    k2_cta_lds_barrier<LDS_BAR>();

    for (uint32_t st = s0; st < s1; ++st) {
        const uint32_t pst = phys_step(st);
        if constexpr (CAUSAL) {
            if constexpr (SPARSE) {
                if (key_base + (pst << kV2iStripShift) >= s_cta_max_vq) break;
            } else if (slab_orig_base != nullptr) {
                const uint32_t strip_k = key_base + (pst << kV2iStripShift);
                if (k2_remap_compact_key(strip_k, slab_orig_base, num_compact_slabs) >= s_cta_max_vq) break;
            }
        }
        const int  buf_cur = static_cast<int>((st - s0) & 1u);
        const int  buf_nxt = buf_cur ^ 1;
        const bool has_nxt = (st + 1u < s1);
        if (has_nxt) {
            k2_v2i_q8r_issue_key_strip<W96_MALL_COLOR_OPT>(
                pf, k_rsrc, key_base, key_end_abs, phys_step(st + 1u), n_tiles, sub, ld_gp, lane);
        }

        const uint32_t tile_idx     = pst * static_cast<uint32_t>(kV2iKeySubtiles) + static_cast<uint32_t>(sub);
        const uint32_t cur_tile_abs = key_base + (tile_idx << 4);
        bool do_compute = (tile_idx < n_tiles) && (k2_ballot_nonzero((q_active && !row_ov) ? 1u : 0u) != 0u);
        if constexpr (CAUSAL) {
            if (do_compute) {
                const uint32_t cur_tile_orig =
                    k2_remap_compact_key(cur_tile_abs, slab_orig_base, num_compact_slabs);
                do_compute = (__builtin_amdgcn_ballot_w32(cur_tile_orig < vq) != 0u);
            }
        }
        if (do_compute) {
            float ub_sum[8];
            k2_v2i_q8r_score_tile_loaded(s_q[qb_l], s_kbuf[buf_cur], sub, row, hi16, ub_sum);
            screen_and_rescore(s_kbuf[buf_cur], cur_tile_abs, ub_sum);
        }

        if (has_nxt) {
            k2_v2i_q8r_commit_key_strip(s_kbuf[buf_nxt], pf, sub, ld_gp, lane);
            k2_cta_lds_barrier<LDS_BAR>();
        }
    }

    if (k2_ballot_nonzero(staged)) flush_stage();
}

template <bool CAUSAL>
int launch_opus_k2_v2_inline_impl(
    const uint8_t*  d_qn12,
    const float*    d_q_half_sc12,
    const int32_t*  d_q_bias12,
    const float*    d_w_copy,
    const float*    d_tau,
    const uint32_t* d_vis,
    const uint8_t*  d_idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    float           tau_margin,
    OpusK2Cand*     d_out_cands,
    uint32_t*       d_cand_cnt,
    uint32_t*       d_overflow,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    hipStream_t     stream,
    const int32_t*  d_active_blocks,
    int             n_active_blocks,
    int             sid_block_size,
    const int32_t*  d_active_count,
    const uint32_t* d_slab_orig_base = nullptr,
    uint32_t        num_compact_slabs = 0u)
{
    const uint32_t n_qblocks = static_cast<uint32_t>((M + kQBlockRows - 1) / kQBlockRows);
    const uint32_t n_groups  = (n_qblocks + static_cast<uint32_t>(kV2iQBlocksPerGroup) - 1u) /
                               static_cast<uint32_t>(kV2iQBlocksPerGroup);
    const uint32_t n_tiles   = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                               static_cast<uint32_t>(kKeyTileRows);

    // Same SPARSE admission test as V2, retuned for the 128-key strip: a SID
    // block must still be a whole number of logical steps, so kV2iKeySubtiles
    // staying a power of two is what keeps spb_shift/spb_mask exact.
    const uint32_t steps_per_blk =
        (sid_block_size >= kV2iStripKeys)
            ? (static_cast<uint32_t>(sid_block_size) / static_cast<uint32_t>(kV2iStripKeys))
            : 0u;
    const bool sparse =
        (d_active_blocks != nullptr) && (n_active_blocks > 0) && (steps_per_blk != 0u) &&
        ((static_cast<uint32_t>(sid_block_size) &
          (static_cast<uint32_t>(sid_block_size) - 1u)) == 0u) &&
        ((key_base % static_cast<uint32_t>(sid_block_size)) == 0u);

    uint32_t spb_shift = 0u;
    while ((1u << spb_shift) < steps_per_blk) ++spb_shift;
    const uint32_t spb_mask = (steps_per_blk != 0u) ? (steps_per_blk - 1u) : 0u;

    const uint32_t n_steps = sparse
        ? (static_cast<uint32_t>(n_active_blocks) * steps_per_blk)
        : ((n_tiles + static_cast<uint32_t>(kV2iKeySubtiles) - 1u) /
           static_cast<uint32_t>(kV2iKeySubtiles));
    if (n_groups == 0u || n_steps == 0u) return 0;

    constexpr uint32_t kTargetWgs = 384u; // 4x resident waves across 96 CUs @ 2 CTAs/WGP
    uint32_t wgs_per_grp = (kTargetWgs + n_groups - 1u) / n_groups;
    if (wgs_per_grp > n_steps) wgs_per_grp = n_steps;
    if (wgs_per_grp == 0u) wgs_per_grp = 1u;
    const uint32_t steps_per_wg = (n_steps + wgs_per_grp - 1u) / wgs_per_grp;

    const bool lpt_desc = CAUSAL && opus_k2_lpt_desc_env_cached();
    const bool w94_lds_bar = opus_k2_prefill_w94_opt_enabled();
    const bool w96_mall_color = opus_k2_w96_mall_color_opt_enabled();
    const bool use_q8r =
        opus_k2_v2_inline_q8r_env_enabled() &&
        (d_qn12 != nullptr) && (d_q_half_sc12 != nullptr) && (d_q_bias12 != nullptr) &&
        (d_w_copy != nullptr) && (d_tau != nullptr) && (d_idx_k_i4 != nullptr) &&
        (d_out_cands != nullptr) && (d_cand_cnt != nullptr) && (d_overflow != nullptr);
    auto launch_q8r = [&]<bool SP, bool LB, bool MC>() {
        hipLaunchKernelGGL(
            (opus_k2_v2_inline_mq32_q8r_kernel<CAUSAL, SP, LB, MC>),
            dim3(n_groups * wgs_per_grp),
            dim3(static_cast<unsigned int>(kV2iBlockThreads)),
            0,
            stream,
            d_qn12, d_q_half_sc12, d_q_bias12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
            M, past_len, key_base, n_keys, steps_per_wg, wgs_per_grp, tau_margin,
            d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
            SP ? d_active_blocks : nullptr, SP ? static_cast<uint32_t>(n_active_blocks) : 0u,
            SP ? d_active_count : nullptr, SP ? static_cast<uint32_t>(sid_block_size) : 0u,
            SP ? spb_shift : 0u, SP ? spb_mask : 0u,
            SP ? nullptr : d_slab_orig_base, SP ? 0u : num_compact_slabs, lpt_desc);
    };
    if (use_q8r) {
        if (sparse) {
            if (w94_lds_bar) {
                if (w96_mall_color) launch_q8r.template operator()<true, true, true>();
                else                launch_q8r.template operator()<true, true, false>();
            } else {
                if (w96_mall_color) launch_q8r.template operator()<true, false, true>();
                else                launch_q8r.template operator()<true, false, false>();
            }
        } else {
            if (w94_lds_bar) {
                if (w96_mall_color) launch_q8r.template operator()<false, true, true>();
                else                launch_q8r.template operator()<false, true, false>();
            } else {
                if (w96_mall_color) launch_q8r.template operator()<false, false, true>();
                else                launch_q8r.template operator()<false, false, false>();
            }
        }
        return static_cast<int>(hipGetLastError());
    }
    auto launch_q12 = [&]<bool SP, bool LB, bool MC>() {
        hipLaunchKernelGGL(
            (opus_k2_v2_inline_mq32_q12_kernel<CAUSAL, SP, LB, MC>),
            dim3(n_groups * wgs_per_grp),
            dim3(static_cast<unsigned int>(kV2iBlockThreads)),
            0,
            stream,
            d_qn12, d_q_half_sc12, d_q_bias12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
            M, past_len, key_base, n_keys, steps_per_wg, wgs_per_grp, tau_margin,
            d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
            SP ? d_active_blocks : nullptr, SP ? static_cast<uint32_t>(n_active_blocks) : 0u,
            SP ? d_active_count : nullptr, SP ? static_cast<uint32_t>(sid_block_size) : 0u,
            SP ? spb_shift : 0u, SP ? spb_mask : 0u,
            SP ? nullptr : d_slab_orig_base, SP ? 0u : num_compact_slabs, lpt_desc);
    };
    if (sparse) {
        if (w94_lds_bar) {
            if (w96_mall_color) launch_q12.template operator()<true, true, true>();
            else                launch_q12.template operator()<true, true, false>();
        } else {
            if (w96_mall_color) launch_q12.template operator()<true, false, true>();
            else                launch_q12.template operator()<true, false, false>();
        }
    } else {
        if (w94_lds_bar) {
            if (w96_mall_color) launch_q12.template operator()<false, true, true>();
            else                launch_q12.template operator()<false, true, false>();
        } else {
            if (w96_mall_color) launch_q12.template operator()<false, false, true>();
            else                launch_q12.template operator()<false, false, false>();
        }
    }
    // No Stage 2: cand_cnt / out_cands are already exact and compacted.
    return static_cast<int>(hipGetLastError());
}

template <bool CAUSAL>
int launch_opus_k2_v2_impl(
    const uint8_t*  d_qn12,
    const float*    d_q_half_sc12,
    const int32_t*  d_q_bias12,
    const float*    d_w_copy,
    const float*    d_tau,
    const uint32_t* d_vis,
    const uint8_t*  d_idx_k_i4,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    float           tau_margin,
    OpusK2Cand*     d_out_cands,
    uint32_t*       d_cand_cnt,
    uint32_t*       d_overflow,
    uint32_t        cand_cap,
    uint32_t        topk_u,
    hipStream_t     stream,
    const int32_t*  d_active_blocks,
    int             n_active_blocks,
    int             sid_block_size,
    const int32_t*  d_active_count)
{
    // W52 Lever B2 (opt-in): one exact-Q12 kernel instead of Stage 1 + Stage 2.
    if (opus_k2_v2_inline_env_enabled()) {
        return launch_opus_k2_v2_inline_impl<CAUSAL>(
            d_qn12, d_q_half_sc12, d_q_bias12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
            M, past_len, key_base, n_keys, tau_margin,
            d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u, stream,
            d_active_blocks, n_active_blocks, sid_block_size, d_active_count);
    }

    const uint32_t n_qblocks = static_cast<uint32_t>((M + kQBlockRows - 1) / kQBlockRows);
    const uint32_t n_groups  = (n_qblocks + static_cast<uint32_t>(kV2QBlocksPerGroup) - 1u) /
                               static_cast<uint32_t>(kV2QBlocksPerGroup);
    const uint32_t n_tiles   = (n_keys + static_cast<uint32_t>(kKeyTileRows) - 1u) /
                               static_cast<uint32_t>(kKeyTileRows);

    // Sprint-2C: take the certified 0-FN active-block path only when the list is
    // non-empty AND a SID block is an exact whole number of 64-key Stage-1 strips
    // AND key_base is block aligned, so logical step -> key mapping is exact.
    // Anything else silently keeps the dense scan (never a wrong result, only the
    // old amount of work).
    const uint32_t steps_per_blk =
        (sid_block_size >= kV2KeySubtiles * kKeyTileRows)
            ? (static_cast<uint32_t>(sid_block_size) / static_cast<uint32_t>(kV2KeySubtiles * kKeyTileRows))
            : 0u;
    const bool sparse =
        (d_active_blocks != nullptr) && (n_active_blocks > 0) && (steps_per_blk != 0u) &&
        ((static_cast<uint32_t>(sid_block_size) &
          (static_cast<uint32_t>(sid_block_size) - 1u)) == 0u) &&
        ((key_base % static_cast<uint32_t>(sid_block_size)) == 0u);

    uint32_t spb_shift = 0u;
    while ((1u << spb_shift) < steps_per_blk) ++spb_shift;
    const uint32_t spb_mask = (steps_per_blk != 0u) ? (steps_per_blk - 1u) : 0u;

    const uint32_t n_steps = sparse
        ? (static_cast<uint32_t>(n_active_blocks) * steps_per_blk)
        : ((n_tiles + static_cast<uint32_t>(kV2KeySubtiles) - 1u) /
           static_cast<uint32_t>(kV2KeySubtiles));
    if (n_groups == 0u || n_steps == 0u) return 0;

    constexpr uint32_t kTargetWgs = 384u; // 4x resident waves across 96 CUs @ 2 CTAs/WGP
    uint32_t wgs_per_grp = (kTargetWgs + n_groups - 1u) / n_groups;
    if (wgs_per_grp > n_steps) wgs_per_grp = n_steps;
    if (wgs_per_grp == 0u) wgs_per_grp = 1u;
    const uint32_t steps_per_wg = (n_steps + wgs_per_grp - 1u) / wgs_per_grp;

    const bool lpt_desc = CAUSAL && opus_k2_lpt_desc_env_cached();
    const bool w96_mall_color = opus_k2_w96_mall_color_opt_enabled();
    if (sparse) {
        if (w96_mall_color) {
            hipLaunchKernelGGL(
                (opus_k2_v2_mq64_stage1_kernel<CAUSAL, true, true>),
                dim3(n_groups * wgs_per_grp),
                dim3(static_cast<unsigned int>(kV2BlockThreads)),
                0,
                stream,
                d_qn12, d_q_half_sc12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
                M, past_len, key_base, n_keys, steps_per_wg, wgs_per_grp, tau_margin,
                d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
                d_active_blocks, static_cast<uint32_t>(n_active_blocks), d_active_count,
                static_cast<uint32_t>(sid_block_size), spb_shift, spb_mask, lpt_desc);
        } else {
            hipLaunchKernelGGL(
                (opus_k2_v2_mq64_stage1_kernel<CAUSAL, true, false>),
                dim3(n_groups * wgs_per_grp),
                dim3(static_cast<unsigned int>(kV2BlockThreads)),
                0,
                stream,
                d_qn12, d_q_half_sc12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
                M, past_len, key_base, n_keys, steps_per_wg, wgs_per_grp, tau_margin,
                d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
                d_active_blocks, static_cast<uint32_t>(n_active_blocks), d_active_count,
                static_cast<uint32_t>(sid_block_size), spb_shift, spb_mask, lpt_desc);
        }
    } else {
        if (w96_mall_color) {
            hipLaunchKernelGGL(
                (opus_k2_v2_mq64_stage1_kernel<CAUSAL, false, true>),
                dim3(n_groups * wgs_per_grp),
                dim3(static_cast<unsigned int>(kV2BlockThreads)),
                0,
                stream,
                d_qn12, d_q_half_sc12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
                M, past_len, key_base, n_keys, steps_per_wg, wgs_per_grp, tau_margin,
                d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
                nullptr, 0u, nullptr, 0u, 0u, 0u, lpt_desc);
        } else {
            hipLaunchKernelGGL(
                (opus_k2_v2_mq64_stage1_kernel<CAUSAL, false, false>),
                dim3(n_groups * wgs_per_grp),
                dim3(static_cast<unsigned int>(kV2BlockThreads)),
                0,
                stream,
                d_qn12, d_q_half_sc12, d_w_copy, d_tau, d_vis, d_idx_k_i4,
                M, past_len, key_base, n_keys, steps_per_wg, wgs_per_grp, tau_margin,
                d_out_cands, d_cand_cnt, d_overflow, cand_cap, topk_u,
                nullptr, 0u, nullptr, 0u, 0u, 0u, lpt_desc);
        }
    }
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);

    const uint32_t s2_blocks = (static_cast<uint32_t>(M) + static_cast<uint32_t>(kWavesPerWg) - 1u) /
                               static_cast<uint32_t>(kWavesPerWg);
    if (w96_mall_color) {
        hipLaunchKernelGGL(
            (opus_k2_v2_stage2_q12_rescore_kernel<true>),
            dim3(s2_blocks),
            dim3(static_cast<unsigned int>(kBlockThreads)),
            0,
            stream,
            d_qn12, d_q_half_sc12, d_q_bias12, d_w_copy, d_tau, d_idx_k_i4,
            M, key_base, tau_margin, d_out_cands, d_cand_cnt, cand_cap, topk_u, lpt_desc);
    } else {
        hipLaunchKernelGGL(
            (opus_k2_v2_stage2_q12_rescore_kernel<false>),
            dim3(s2_blocks),
            dim3(static_cast<unsigned int>(kBlockThreads)),
            0,
            stream,
            d_qn12, d_q_half_sc12, d_q_bias12, d_w_copy, d_tau, d_idx_k_i4,
            M, key_base, tau_margin, d_out_cands, d_cand_cnt, cand_cap, topk_u, lpt_desc);
    }
    return static_cast<int>(hipGetLastError());
}

} // namespace

// ============================================================================
// Public Host Launchers
// ============================================================================

int launch_opus_k2_prep_q_i4(
    const float* d_iq,
    const float* d_iw_scaled,
    int          M,
    int          q_bits,
    uint8_t*     d_qn,
    float*       d_q_half_sc,
    int32_t*     d_q_bias,
    float*       d_w_copy,
    StreamHandle stream,
    uint32_t*    d_cand_cnt_zero,
    uint32_t*    d_overflow_zero,
    uint32_t*    d_tie_cnt_zero)
{
    if (!d_iq || !d_iw_scaled || !d_qn || !d_q_half_sc || !d_q_bias || M <= 0) return -1;
    if (!opus_k2_valid_q_bits(q_bits)) return -2;
    return (q_bits == 8)
        ? launch_prep_impl<8>(d_iq, d_iw_scaled, M, d_qn, d_q_half_sc, d_q_bias, d_w_copy,
                              d_cand_cnt_zero, d_overflow_zero, d_tie_cnt_zero, nullptr, stream)
        : launch_prep_impl<12>(d_iq, d_iw_scaled, M, d_qn, d_q_half_sc, d_q_bias, d_w_copy,
                               d_cand_cnt_zero, d_overflow_zero, d_tie_cnt_zero, nullptr, stream);
}

int launch_opus_k2_warm_tau_seeded_strided_wmma(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    bool            use_recent_min,
    int             sample_k,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_sample_scores,
    float*          d_tau_out,
    StreamHandle    stream,
    float           rank_z)
{
    if (!d_qn || !d_q_half_sc || !d_q_bias || !d_w_copy || !d_idx_k_i4 || !d_tau_out || M <= 0) return -1;
    if (!opus_k2_valid_q_bits(q_bits)) return -2;
    if (static_cast<uint64_t>(key_base) + static_cast<uint64_t>(n_keys) >
        static_cast<uint64_t>(kMaxBufRsrcKeys)) {
        return -6;
    }
    hipError_t e = hipMemsetAsync(d_tau_out, 0xFF, static_cast<size_t>(M) * sizeof(uint32_t), stream);
    if (e != hipSuccess) return static_cast<int>(e);
    uint32_t* d_tau_u32 = reinterpret_cast<uint32_t*>(d_tau_out);
    if (q_bits == 8) {
        return causal
            ? launch_warm_tau_sample_wmma_impl<8, true>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
                M, past_len, key_base, n_keys, seed_k, seed_row_stride, use_recent_min,
                sample_k, topk, tau_margin, d_sample_scores, d_tau_u32, d_tau_out, stream, rank_z)
            : launch_warm_tau_sample_wmma_impl<8, false>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
                M, past_len, key_base, n_keys, seed_k, seed_row_stride, use_recent_min,
                sample_k, topk, tau_margin, d_sample_scores, d_tau_u32, d_tau_out, stream, rank_z);
    }
    return causal
        ? launch_warm_tau_sample_wmma_impl<12, true>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
            M, past_len, key_base, n_keys, seed_k, seed_row_stride, use_recent_min,
            sample_k, topk, tau_margin, d_sample_scores, d_tau_u32, d_tau_out, stream, rank_z)
        : launch_warm_tau_sample_wmma_impl<12, false>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
            M, past_len, key_base, n_keys, seed_k, seed_row_stride, use_recent_min,
            sample_k, topk, tau_margin, d_sample_scores, d_tau_u32, d_tau_out, stream, rank_z);
}

int launch_opus_k2_warm_tau_from_indices(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_tau_out,
    StreamHandle    stream)
{
    if (!d_qn || !d_q_half_sc || !d_q_bias || !d_w_copy || !d_idx_k_i4 || !d_tau_out || M <= 0) return -1;
    if (!opus_k2_valid_q_bits(q_bits)) return -2;
    if (q_bits == 8) {
        return causal
            ? launch_warm_tau_impl<8, true>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
                M, past_len, key_base, n_keys, seed_k, topk, tau_margin, d_tau_out, stream)
            : launch_warm_tau_impl<8, false>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
                M, past_len, key_base, n_keys, seed_k, topk, tau_margin, d_tau_out, stream);
    }
    return causal
        ? launch_warm_tau_impl<12, true>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
            M, past_len, key_base, n_keys, seed_k, topk, tau_margin, d_tau_out, stream)
        : launch_warm_tau_impl<12, false>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
            M, past_len, key_base, n_keys, seed_k, topk, tau_margin, d_tau_out, stream);
}

int launch_opus_k2_warm_tau_recent_window(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_tau_out,
    StreamHandle    stream,
    int             window_k)
{
    if (!d_qn || !d_q_half_sc || !d_q_bias || !d_w_copy || !d_idx_k_i4 || !d_tau_out || M <= 0) return -1;
    if (!opus_k2_valid_q_bits(q_bits)) return -2;
    if (static_cast<uint64_t>(key_base) + static_cast<uint64_t>(n_keys) >
        static_cast<uint64_t>(kMaxBufRsrcKeys)) {
        return -6;
    }
    const int eff_win = (window_k > 0) ? window_k : topk;
    if (eff_win > topk && topk > 0) {
        return launch_opus_k2_warm_tau_seeded_union(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, nullptr, d_vis_limit,
            M, past_len, key_base, n_keys, 0, 0, eff_win, topk, q_bits, causal, tau_margin,
            d_tau_out, stream);
    }
    if (q_bits == 8) {
        return causal
            ? launch_warm_tau_recent_wmma_impl<8, true>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_vis_limit, d_idx_k_i4,
                M, past_len, key_base, n_keys, topk, tau_margin, d_tau_out, stream)
            : launch_warm_tau_recent_wmma_impl<8, false>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_vis_limit, d_idx_k_i4,
                M, past_len, key_base, n_keys, topk, tau_margin, d_tau_out, stream);
    }
    return causal
        ? launch_warm_tau_recent_wmma_impl<12, true>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_vis_limit, d_idx_k_i4,
            M, past_len, key_base, n_keys, topk, tau_margin, d_tau_out, stream)
        : launch_warm_tau_recent_wmma_impl<12, false>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_vis_limit, d_idx_k_i4,
            M, past_len, key_base, n_keys, topk, tau_margin, d_tau_out, stream);
}

int launch_opus_k2_warm_tau_seeded_union(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    int             recent_window_k,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_tau_out,
    StreamHandle    stream)
{
    if (!d_qn || !d_q_half_sc || !d_q_bias || !d_w_copy || !d_idx_k_i4 || !d_tau_out || M <= 0) return -1;
    if (!opus_k2_valid_q_bits(q_bits)) return -2;
    const int eff_stride = (seed_row_stride < 0) ? seed_k : seed_row_stride;
    if (q_bits == 8) {
        return causal
            ? launch_warm_tau_hist_impl<8, true>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
                M, past_len, key_base, n_keys, seed_k, eff_stride, recent_window_k, topk, tau_margin,
                d_tau_out, stream)
            : launch_warm_tau_hist_impl<8, false>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
                M, past_len, key_base, n_keys, seed_k, eff_stride, recent_window_k, topk, tau_margin,
                d_tau_out, stream);
    }
    return causal
        ? launch_warm_tau_hist_impl<12, true>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
            M, past_len, key_base, n_keys, seed_k, eff_stride, recent_window_k, topk, tau_margin,
            d_tau_out, stream)
        : launch_warm_tau_hist_impl<12, false>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_seed_keys, d_vis_limit,
            M, past_len, key_base, n_keys, seed_k, eff_stride, recent_window_k, topk, tau_margin,
            d_tau_out, stream);
}

int launch_opus_k2_select_topk_from_cands(
    const OpusK2Cand* d_cands,
    uint32_t*         d_cand_cnt,
    uint32_t*         d_overflow,
    uint32_t          cand_cap,
    int               topk,
    int               past_len,
    int               M,
    int32_t*          d_topk_idx,
    int32_t*          d_topk_counts,
    StreamHandle      stream,
    const uint32_t*   d_vis_limit,
    bool              mark_overflow_rows)
{
    if (!d_cands || !d_cand_cnt || !d_topk_idx || !d_topk_counts || M <= 0 || cand_cap == 0u) return -1;
    const bool sort_topk = opus_k2_sort_topk_env_cached();
    hipLaunchKernelGGL(
        opus_k2_select_topk_from_cands_kernel,
        dim3(static_cast<unsigned int>(M)),
        dim3(256u),
        0,
        stream,
        d_cands, d_cand_cnt, d_overflow, cand_cap, topk, past_len, M,
        d_topk_idx, d_topk_counts, d_vis_limit, mark_overflow_rows, sort_topk);
    return static_cast<int>(hipGetLastError());
}

int launch_opus_k2_overflow_row_fallback(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const uint32_t* d_vis_limit,
    OpusK2Cand*     d_cands,
    const uint32_t* d_cand_cnt,
    const uint32_t* d_overflow,
    uint32_t        cand_cap,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             topk,
    int             q_bits,
    bool            causal,
    int32_t*        d_topk_idx,
    int32_t*        d_topk_counts,
    StreamHandle    stream,
    const uint32_t* d_slab_orig_base,
    uint32_t        num_compact_slabs)
{
    if (!d_qn || !d_q_half_sc || !d_q_bias || !d_w_copy || !d_idx_k_i4 ||
        !d_cands || !d_cand_cnt || !d_overflow || !d_topk_idx || !d_topk_counts ||
        M <= 0 || cand_cap < 1024u) {
        return -1;
    }
    if (!opus_k2_valid_q_bits(q_bits)) return -2;
    if (static_cast<uint64_t>(key_base) + static_cast<uint64_t>(n_keys) >
        static_cast<uint64_t>(kMaxBufRsrcKeys)) {
        return -6;
    }
    if (d_slab_orig_base != nullptr && (q_bits != 12 || num_compact_slabs == 0u)) {
        return -7;
    }
    if (q_bits == 8) {
        return causal
            ? launch_overflow_fallback_impl<8, true>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_vis_limit,
                d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len, key_base, n_keys,
                topk, d_topk_idx, d_topk_counts, stream, d_slab_orig_base, num_compact_slabs)
            : launch_overflow_fallback_impl<8, false>(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_vis_limit,
                d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len, key_base, n_keys,
                topk, d_topk_idx, d_topk_counts, stream, d_slab_orig_base, num_compact_slabs);
    }
    return causal
        ? launch_overflow_fallback_impl<12, true>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_vis_limit,
            d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len, key_base, n_keys,
            topk, d_topk_idx, d_topk_counts, stream, d_slab_orig_base, num_compact_slabs)
        : launch_overflow_fallback_impl<12, false>(
            d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_idx_k_i4, d_vis_limit,
            d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len, key_base, n_keys,
            topk, d_topk_idx, d_topk_counts, stream, d_slab_orig_base, num_compact_slabs);
}

int launch_opus_k2_int4_wmma_dsa_scan(
    const OpusK2ScanParams& params,
    StreamHandle            stream)
{
    if (!params.d_iq || !params.d_iw_scaled || !params.d_idx_k_i4 || !params.d_scratch || params.M <= 0) {
        return -1;
    }
    if (!opus_k2_valid_q_bits(params.q_bits)) return -2;
    if (params.emit_dense_scores && (!params.d_dense_scores || params.score_stride < params.n_keys)) {
        return -3;
    }
    if (!params.emit_dense_scores && params.cand_cap == 0u) return -4;
    if (static_cast<uint64_t>(params.key_base) + static_cast<uint64_t>(params.n_keys) >
        static_cast<uint64_t>(kMaxBufRsrcKeys)) {
        return -6;
    }

    const size_t eff_cand_cap = params.emit_dense_scores ? 0ULL : static_cast<size_t>(params.cand_cap);
    const OpusK2ScratchLayout lay = compute_opus_k2_scratch_layout(
        static_cast<size_t>(params.M), eff_cand_cap, params.q_bits);
    if (!lay.valid || (!params.allow_large_scratch && !lay.fits_8mib) || params.scratch_bytes < lay.total_bytes) {
        return -5;
    }

    uint8_t*  base        = static_cast<uint8_t*>(params.d_scratch);
    uint8_t*  d_qn        = base + lay.qn_offset;
    float*    d_q_half_sc = reinterpret_cast<float*>(base + lay.q_half_sc_offset);
    int32_t*  d_q_bias    = reinterpret_cast<int32_t*>(base + lay.q_bias_offset);
    float*    d_w_copy    = reinterpret_cast<float*>(base + lay.w_offset);
    float*    d_tau_slot  = reinterpret_cast<float*>(base + lay.tau_offset);
    uint32_t* d_tie_cnt   = reinterpret_cast<uint32_t*>(base + lay.tie_cnt_offset);
    OpusK2Cand* d_cands   = params.d_out_cands
        ? params.d_out_cands
        : reinterpret_cast<OpusK2Cand*>(base + lay.cands_offset);

    // W53C L6(b): produce cand_cnt / overflow straight into the caller's output
    // buffers instead of filling a scratch slot and copying it over at the end.
    // launch_prep_impl below already zero-initialises both THROUGH these very
    // pointers, every producer and consumer in this function uses the same two
    // variables, and d_cands directly above sets the identical precedent -- so the
    // same bytes land in the same place and the two trailing D2D hipMemcpyAsync
    // launches disappear (2 per scan call = 1,056 fewer /dev/dxg submissions over a
    // 528-call 138K prefill). Guarded: if the caller's buffer overlaps the scratch
    // arena or the candidate array it is not independent storage, so keep the copy
    // (a D2D memcpy between overlapping ranges would have been UB anyway).
    const uintptr_t sc_lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t sc_hi = sc_lo + static_cast<uintptr_t>(params.scratch_bytes);
    const uintptr_t cd_lo = reinterpret_cast<uintptr_t>(d_cands);
    // Both the caller-supplied and the scratch candidate array are
    // lay.max_queries x lay.cand_cap OpusK2Cand, i.e. exactly lay.cands_bytes.
    const uintptr_t cd_hi = cd_lo + static_cast<uintptr_t>(lay.cands_bytes);
    const auto disjoint = [&](const void* q, size_t bytes) noexcept -> bool {
        if (q == nullptr) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(q);
        const uintptr_t hi = lo + static_cast<uintptr_t>(bytes);
        return (hi <= sc_lo || lo >= sc_hi) && (hi <= cd_lo || lo >= cd_hi);
    };
    const bool direct_cnt = !params.emit_dense_scores &&
        disjoint(params.d_out_cnt, static_cast<size_t>(params.M) * sizeof(uint32_t));
    const bool direct_ovf = !params.emit_dense_scores &&
        disjoint(params.d_out_overflow, sizeof(uint32_t));
    uint32_t* d_cand_cnt  = direct_cnt
        ? params.d_out_cnt
        : reinterpret_cast<uint32_t*>(base + lay.cand_cnt_offset);
    uint32_t* d_overflow  = direct_ovf
        ? params.d_out_overflow
        : reinterpret_cast<uint32_t*>(base + lay.overflow_offset);

    const bool use_strided_wmma = (!params.emit_dense_scores && params.d_warm_tau == nullptr &&
                                   params.strided_sample_k > 0);
    // Fuse cand_cnt, tie_cnt, overflow[0], and tau_u32(0xFFFFFFFF) init into prep_q_i4 (0 extra launches!).
    int rc = (params.q_bits == 8)
        ? launch_prep_impl<8>(
            params.d_iq, params.d_iw_scaled, params.M,
            d_qn, d_q_half_sc, d_q_bias, d_w_copy,
            params.emit_dense_scores ? nullptr : d_cand_cnt,
            params.emit_dense_scores ? nullptr : d_overflow,
            params.emit_dense_scores ? nullptr : d_tie_cnt,
            use_strided_wmma ? reinterpret_cast<uint32_t*>(d_tau_slot) : nullptr,
            stream)
        : launch_prep_impl<12>(
            params.d_iq, params.d_iw_scaled, params.M,
            d_qn, d_q_half_sc, d_q_bias, d_w_copy,
            params.emit_dense_scores ? nullptr : d_cand_cnt,
            params.emit_dense_scores ? nullptr : d_overflow,
            params.emit_dense_scores ? nullptr : d_tie_cnt,
            use_strided_wmma ? reinterpret_cast<uint32_t*>(d_tau_slot) : nullptr,
            stream);
    if (rc != 0) return rc;

    // W28-5 Q-FOLD-EXACT 4->1 fast path (opt-in, default OFF). When enabled and
    // eligible it replaces the legacy warm-tau + dense-4-head candidate scan
    // with: 4->1 fold -> folded-linear sample tau -> Stage-1 1-head screen ->
    // budget guard -> Stage-2 exact 4-head ReLU Q12 gather-rescore. Rows that
    // exceed the Stage-1 budget or fall short of topk are rescued by the
    // existing exact Q12 overflow-row fallback (zero host sync).
    bool qfold_done = false;
    if (opus_k2_qfold_scan_env_enabled() &&
        params.d_slab_orig_base == nullptr &&
        !params.force_v2_inline &&
        params.q_bits == 12 &&
        !params.emit_dense_scores &&
        params.d_warm_tau == nullptr &&
        params.strided_sample_k > 0 &&
        params.d_seed_keys == nullptr &&
        params.recent_window_k <= 0 &&
        params.topk > 0 &&
        kIdxHeads == 4 &&
        static_cast<uint64_t>(params.n_keys) >=
            static_cast<uint64_t>(opus_k2_qfold_min_k_env())) {
        const int qf_rc = launch_qfold_candidate_path(
            params, lay, d_qn, d_q_half_sc, d_q_bias, d_w_copy,
            d_cands, d_cand_cnt, d_overflow, stream);
        if (qf_rc == 0) {
            qfold_done = true;
        } else if (qf_rc > 0) {
            return qf_rc;
        }
        // qf_rc < 0 => ineligible / scratch unavailable: fall through to legacy Q12.
    }

    if (!qfold_done) {
    const float* d_tau_eff = params.d_warm_tau;
    float eff_margin = params.tau_margin;
    if (!params.emit_dense_scores && d_tau_eff == nullptr) {
        if (use_strided_wmma) {
            const int uni_sk = (params.strided_sample_k > kMaxWarmSample) ? kMaxWarmSample : params.strided_sample_k;
            const bool has_seed = (params.d_seed_keys != nullptr && params.seed_k == params.topk &&
                                   params.seed_row_stride == 0);
            const bool use_rec  = (!has_seed && params.recent_window_k > 0);
            // W53C L6(a), opt-in: swap the 4,096-key uniform sample + 4.0-sigma rank
            // estimate for the deterministic 3,072-key pigeonhole set and the EXACT
            // topk-th order statistic inside it (rank_z = 0 makes opus_k2_sample_rank
            // return topk verbatim; tau_margin = 0 removes the last bit of slack).
            // That turns tau from an estimate into a certified 0-FN lower bound on
            // s_(topk)([0, v_q)) -- see the proof above opus_k2_pigeonhole_offset --
            // while scoring 25% fewer keys. Requires topk < 3,072 (the order statistic
            // must exist inside S_0) and that M x 3,072 floats still alias into the
            // candidate array, so the sample buffer is sized from the effective
            // sample_k rather than the uniform one.
            const bool pigeon = opus_k2_pigeonhole_tau_env_enabled() &&
                                params.topk > 0 &&
                                static_cast<uint32_t>(params.topk) < kPigeonSampleK &&
                                static_cast<int>(kPigeonSampleK) <= kMaxWarmSample;
            const int   eff_sk  = pigeon ? static_cast<int>(kPigeonSampleK) : uni_sk;
            const float eff_rz  = pigeon ? 0.0f : params.strided_rank_z;
            const float eff_tm  = pigeon ? 0.0f : params.tau_margin;
            const size_t need_sample_bytes =
                static_cast<size_t>(params.M) * static_cast<size_t>(eff_sk) * sizeof(float);
            float* d_sample_buf = (need_sample_bytes <= lay.cands_bytes)
                ? reinterpret_cast<float*>(d_cands)
                : nullptr;
            uint32_t* d_tau_u32 = reinterpret_cast<uint32_t*>(d_tau_slot);
            auto run_sample = [&]<int QB, bool CAU, bool PIG>() {
                return launch_warm_tau_sample_wmma_impl<QB, CAU, PIG>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, params.d_idx_k_i4,
                    has_seed ? params.d_seed_keys : nullptr, params.d_vis_limit,
                    params.M, params.past_len, params.key_base, params.n_keys,
                    has_seed ? params.seed_k : 0, 0, use_rec,
                    eff_sk, params.topk, eff_tm, d_sample_buf, d_tau_u32, d_tau_slot, stream,
                    eff_rz, params.d_slab_orig_base, params.num_compact_slabs);
            };
            auto run_sample_bits = [&]<int QB>() {
                if (params.causal) {
                    return pigeon ? run_sample.template operator()<QB, true, true>()
                                  : run_sample.template operator()<QB, true, false>();
                }
                return pigeon ? run_sample.template operator()<QB, false, true>()
                              : run_sample.template operator()<QB, false, false>();
            };
            rc = (params.q_bits == 8) ? run_sample_bits.template operator()<8>()
                                      : run_sample_bits.template operator()<12>();
            if (rc != 0) return rc;
            d_tau_eff = d_tau_slot;
            eff_margin = 0.0f;
        } else if (params.d_seed_keys != nullptr && params.seed_k > 0) {
            if (params.seed_union_recent || params.seed_row_stride >= 0 || params.seed_k > params.topk) {
                const int rec_k = params.seed_union_recent
                    ? ((params.recent_window_k > 0) ? params.recent_window_k : params.topk)
                    : 0;
                rc = launch_opus_k2_warm_tau_seeded_union(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, params.d_idx_k_i4,
                    params.d_seed_keys, params.d_vis_limit,
                    params.M, params.past_len, params.key_base, params.n_keys,
                    params.seed_k, params.seed_row_stride, rec_k,
                    params.topk, params.q_bits, params.causal, params.tau_margin,
                    d_tau_slot, stream);
            } else {
                rc = launch_opus_k2_warm_tau_from_indices(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, params.d_idx_k_i4,
                    params.d_seed_keys, params.d_vis_limit,
                    params.M, params.past_len, params.key_base, params.n_keys,
                    params.seed_k, params.topk, params.q_bits, params.causal, params.tau_margin,
                    d_tau_slot, stream);
            }
            if (rc != 0) return rc;
            d_tau_eff = d_tau_slot;
            eff_margin = 0.0f;
        } else if (params.recent_window_k > 0) {
            rc = launch_opus_k2_warm_tau_recent_window(
                d_qn, d_q_half_sc, d_q_bias, d_w_copy, params.d_idx_k_i4,
                params.d_vis_limit, params.M, params.past_len, params.key_base, params.n_keys,
                params.topk, params.q_bits, params.causal, params.tau_margin,
                d_tau_slot, stream, params.recent_window_k);
            if (rc != 0) return rc;
            d_tau_eff = d_tau_slot;
            eff_margin = 0.0f;
        }
    }

    const uint32_t topk_u = (params.topk > 0) ? static_cast<uint32_t>(params.topk) : 0u;
    // (tie_cnt scratch slot stays zero-initialized by prep; the scan kernel no longer needs it.)

    if (params.q_bits == 8) {
        if (params.causal) {
            rc = params.emit_dense_scores
                ? launch_scan_impl<8, true, true>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream)
                : launch_scan_impl<8, true, false>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream);
        } else {
            rc = params.emit_dense_scores
                ? launch_scan_impl<8, false, true>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream)
                : launch_scan_impl<8, false, false>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream);
        }
    } else {
        const bool force_w80_v2i =
            params.force_v2_inline || (params.d_slab_orig_base != nullptr);
        if (params.d_slab_orig_base != nullptr &&
            (params.emit_dense_scores || d_tau_eff == nullptr ||
             params.cand_cap >= 0xFFFFFFFEu || params.num_compact_slabs <= 0 ||
             params.n_keys == 0u || params.key_base != 0u)) {
            return -7;
        }
        const bool use_w80_v2i =
            force_w80_v2i &&
            !params.emit_dense_scores &&
            (d_tau_eff != nullptr) &&
            (params.cand_cap < 0xFFFFFFFEu) &&
            (params.n_keys > 0u);
        const bool use_v2 =
            !use_w80_v2i &&
            !params.emit_dense_scores &&
            (d_tau_eff != nullptr) &&
            (params.M >= kOpusK2V2MinQueries) &&
            (params.n_keys >= kTwoStageMinKeys) &&
            (params.cand_cap < 0xFFFFFFFEu) &&
            opus_k2_v2_env_enabled();
        const bool use_twostage =
            !use_w80_v2i &&
            !use_v2 &&
            !params.emit_dense_scores &&
            (d_tau_eff != nullptr) &&
            (params.n_keys >= kTwoStageMinKeys) &&
            opus_k2_twostage_env_enabled();
        if (use_w80_v2i) {
            const uint32_t n_compact = (params.d_slab_orig_base != nullptr)
                ? static_cast<uint32_t>(std::max(0, params.num_compact_slabs))
                : 0u;
            const bool w80_mode_b = (params.d_slab_orig_base != nullptr);
            rc = params.causal
                ? launch_opus_k2_v2_inline_impl<true>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u, stream,
                    w80_mode_b ? nullptr : params.d_active_blocks,
                    w80_mode_b ? 0 : params.n_active_blocks,
                    w80_mode_b ? 0 : params.sid_block_size,
                    w80_mode_b ? nullptr : params.d_active_count,
                    params.d_slab_orig_base, n_compact)
                : launch_opus_k2_v2_inline_impl<false>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u, stream,
                    w80_mode_b ? nullptr : params.d_active_blocks,
                    w80_mode_b ? 0 : params.n_active_blocks,
                    w80_mode_b ? 0 : params.sid_block_size,
                    w80_mode_b ? nullptr : params.d_active_count,
                    params.d_slab_orig_base, n_compact);
        } else if (use_v2) {
            rc = params.causal
                ? launch_opus_k2_v2_impl<true>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u, stream,
                    params.d_active_blocks, params.n_active_blocks, params.sid_block_size,
                    params.d_active_count)
                : launch_opus_k2_v2_impl<false>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u, stream,
                    params.d_active_blocks, params.n_active_blocks, params.sid_block_size,
                    params.d_active_count);
        } else if (use_twostage) {
            rc = params.causal
                ? launch_twostage_q12_impl<true>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u, stream)
                : launch_twostage_q12_impl<false>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u, stream);
        } else if (params.causal) {
            rc = params.emit_dense_scores
                ? launch_scan_impl<12, true, true>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream)
                : launch_scan_impl<12, true, false>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream);
        } else {
            rc = params.emit_dense_scores
                ? launch_scan_impl<12, false, true>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream)
                : launch_scan_impl<12, false, false>(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_tau_eff, params.d_vis_limit,
                    params.d_idx_k_i4, params.M, params.past_len, params.key_base, params.n_keys,
                    eff_margin, d_cands, d_cand_cnt, d_overflow, params.cand_cap, topk_u,
                    params.d_dense_scores, params.score_stride, stream);
        }
    }
    if (rc != 0) return rc;
    }  // if (!qfold_done)

    if (!params.emit_dense_scores) {
        // Only the guarded-out cases still need a copy: direct_cnt / direct_ovf
        // already wrote the caller's buffer in place (see the pointer setup above).
        if (params.d_out_cnt != nullptr && !direct_cnt) {
            hipError_t e = hipMemcpyAsync(
                params.d_out_cnt, d_cand_cnt, static_cast<size_t>(params.M) * sizeof(uint32_t),
                hipMemcpyDeviceToDevice, stream);
            if (e != hipSuccess) return static_cast<int>(e);
        }
        if (params.d_out_overflow != nullptr && !direct_ovf) {
            hipError_t e = hipMemcpyAsync(
                params.d_out_overflow, d_overflow, sizeof(uint32_t),
                hipMemcpyDeviceToDevice, stream);
            if (e != hipSuccess) return static_cast<int>(e);
        }
    }
    return 0;
}

} // namespace opus_k2
} // namespace nemochonk
} // namespace hf
