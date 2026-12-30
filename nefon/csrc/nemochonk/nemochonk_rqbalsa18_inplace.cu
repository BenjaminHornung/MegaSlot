// ============================================================================
// Wave-96 T2: Zero-New-VRAM In-Place 288 MiB RqBalsa18 2.0M VRAM Index Morph
// ----------------------------------------------------------------------------
// Target: AMD RDNA3 RX 7900 XTX (gfx1100), Wave32, ROCm 10.3.
// Safety & Codegen Guarantees:
//   - Zero hipCUB / cub dependencies.
//   - Strictly width-32 shuffles ONLY (__shfl*(_, _, 32)) -> ROCm #6384 safe.
//   - Unconditional __syncthreads() around LDS reuse -> LLVM #207883 safe.
//   - Zero unaligned pointer casts / strict-aliasing UB (all packed loads use
//     m4_memcpy or aligned uint4 LDS staging).
//   - Non-temporal slc+dlc buffer_load_b128 on 1-touch 18 B RqBalsa18 rows so
//     the 288 MiB scan NEVER pollutes the 96 MiB MALL cache.
//   - Zero FP64 on device, zero host syncs, zero device allocs (100% graph-safe).
// ============================================================================

#include "nemochonk_rqbalsa18_inplace.cuh"
#include "env_compat.hpp"

#include <cstdint>

namespace hf {
namespace nemochonk {
namespace rqbalsa18_inplace {

namespace {

inline bool rq18_w96_mall_color_opt_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* s = hf::env::get("NEFON_W96_MALL_COLOR_OPT");
        return s && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    return enabled;
}

// ----------------------------------------------------------------------------
// Device Helpers (Scalar Early-Exit, Wave32 Shuffles, slc+dlc NT Loads)
// ----------------------------------------------------------------------------

__device__ __forceinline__ bool rq18_early_stopped(const int32_t* d_early_stop) noexcept {
    if (d_early_stop == nullptr) return false;
#if defined(__HIP_PLATFORM_AMD__)
    const int st = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(const_cast<int32_t*>(d_early_stop),
                               __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    return st != 0;
#else
    return *reinterpret_cast<const volatile int32_t*>(d_early_stop) != 0;
#endif
}

__device__ __forceinline__ float rq18_shfl_xor_f32_w32(float v, int mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
#endif
}

__device__ __forceinline__ int32_t rq18_shfl_i32_w32(int32_t v, int src_lane) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane, 32);
#endif
}

__device__ __forceinline__ uint32_t rq18_ballot_w32(int pred) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, pred));
#endif
}

__device__ __forceinline__ float rq18_warp_sum_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = m4_fadd_rn(v, rq18_shfl_xor_f32_w32(v, off));
    }
    return v;
}

__device__ __forceinline__ float rq18_warp_max_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, rq18_shfl_xor_f32_w32(v, off));
    }
    return v;
}

__device__ __forceinline__ uint4 rq18_ld_u4_nt(const uint4* ptr) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    using u32x4_gp = const __attribute__((address_space(1))) u32x4_t*;
    const u32x4_t v = __builtin_nontemporal_load(
        reinterpret_cast<u32x4_gp>(reinterpret_cast<uintptr_t>(ptr)));
    return make_uint4(v.x, v.y, v.z, v.w);
#elif defined(__CUDA_ARCH__)
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

// Guaranteed slc+dlc raw_buffer_load_b128 on wave-uniform base pointer (zero MALL pollution!).
__device__ __forceinline__ uint4 rq18_ld_u4_nt_off(const uint4* base, int elem_off) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b128) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    const uint64_t a = reinterpret_cast<uint64_t>(base);
    using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32))));
    const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_t v = __builtin_amdgcn_raw_buffer_load_b128(
        rsrc, static_cast<int32_t>(elem_off) * 16, 0, 6);
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return rq18_ld_u4_nt(base + elem_off);
#endif
}

// Wave-100 P3: Guaranteed slc+dlc (aux=6) 16-bit load on wave-uniform 72 B exact row base
// so Stage-2 DDR5 exact refinement (6.75-28.1 MiB/step @ 2M) never pollutes the 96 MiB MALL!
__device__ __forceinline__ uint16_t rq18_ld_u16_slc_dlc_off(
    const uint8_t* uniform_row_base, int32_t byte_off) noexcept
{
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b16) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    const uint64_t a = reinterpret_cast<uint64_t>(uniform_row_base);
    using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32))));
    const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
    return __builtin_amdgcn_raw_buffer_load_b16(rsrc, byte_off, 0, 6);
#else
    uint16_t v = 0u;
    m4_memcpy(&v, uniform_row_base + byte_off, sizeof(uint16_t));
    return v;
#endif
}

__device__ __forceinline__ int32_t rq18_ld_ctrl_i32_glc(const int32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<int32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile int32_t*>(p);
#endif
}

__device__ __forceinline__ float rq18_sortable_u32_to_f32(uint32_t k) noexcept {
    if (k == 0u) return -INFINITY;
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return m4_u32_to_f32(u);
}

// Warp-parallel exact 72 B row dot score for one query row m (4 heads x 128 dims).
// Identical semantics to dsa_idx_hot_w90_score_hist11_kernel / i4_fast.
__device__ __forceinline__ float rq18_exact_score_72b_warp(
    const float*   iq_m,    // [4 * 128]
    const float*   iw_m,    // [4]
    const uint8_t* row72,
    int            lane) noexcept
{
    const int d0 = lane * 4;
    const int g_off = 64 + (lane >> 3) * 2;
    uint16_t packed = 0u, h_sc = 0u;
    m4_memcpy(&packed, row72 + lane * 2, sizeof(uint16_t));
    m4_memcpy(&h_sc, row72 + g_off, sizeof(uint16_t));
    const float g_sc = m4_fp16_bits_to_f32(h_sc);
    const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
    const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
    const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
    const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qh = iq_m + h * 128 + d0;
        float partial = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, qh[3] * k3)));
        float dot = rq18_warp_sum_w32(partial);
        if (lane == 0) {
            total = fmaf(iw_m[h], fmaxf(0.0f, dot), total);
        }
    }
    return total;
}

// Compute certified upper bound on ||q_h[16..127]||_2 in one warp (0 LDS needed per reduction).
__device__ __forceinline__ float rq18_q_res_norm_upper_warp(const float* qh, int lane) noexcept {
    float amax = 0.0f;
    for (int d = kPrefixDims + lane; d < kHeadDim; d += 32) {
        amax = fmaxf(amax, m4_abs_f32(qh[d]));
    }
    amax = rq18_warp_max_w32(amax);
    if (!(amax > 0.0f)) return 0.0f;
    if (!m4_is_finite(amax)) return m4_u32_to_f32(0x7F800000u);
    float p2 = 1.0f, inv_p2 = 1.0f;
    m4_native::m4_norm_pow2_rescale(amax, p2, inv_p2);
    float ss = 0.0f;
    for (int d = kPrefixDims + lane; d < kHeadDim; d += 32) {
        const float v = m4_fmul_rn(qh[d], inv_p2);
        ss = m4_fma_rn(v, v, ss);
    }
    ss = rq18_warp_sum_w32(ss);
    return m4_native::m4_finalize_norm_upper_96(ss, p2);
}

// ----------------------------------------------------------------------------
// Kernel 1a/1b: Chunk-Safe In-Place Morph (72 B INT4 -> 18 B RqBalsa18Row)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256)
void rqbalsa18_morph_encode_chunk_kernel(
    const uint8_t* __restrict__ d_src_72,
    uint8_t* __restrict__       d_stage_18,
    int                         rc,
    float                       alpha_m,
    bool                        use_alpha_lut)
{
    const int t = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= rc) return;
    uint8_t row72[kIdxKRowBytesI4];
    m4_memcpy(row72, d_src_72 + static_cast<size_t>(t) * kIdxKRowBytesI4, kIdxKRowBytesI4);
    RqBalsa18Row enc{};
    rqbalsa18_encode_from_i4_72b(row72, alpha_m, &enc, use_alpha_lut, /*force_vault=*/false);
    m4_memcpy(d_stage_18 + static_cast<size_t>(t) * kRq18RowBytes, &enc, kRq18RowBytes);
}

__global__ __launch_bounds__(256)
void rqbalsa18_morph_copy_chunk_kernel(
    const uint8_t* __restrict__ d_stage_18,
    uint8_t* __restrict__       d_dst_18,
    size_t                      n_bytes)
{
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256ULL;
    // W99-Carbon-2 P2-1: guard 16-B alignment before uint4 vectorized copy (byte fallback if unaligned).
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(d_stage_18) | reinterpret_cast<uintptr_t>(d_dst_18)) & 15ULL) == 0ULL);
    if (aligned16) {
        const size_t n_u4 = n_bytes >> 4;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(d_stage_18);
        uint4* dst_u4 = reinterpret_cast<uint4*>(d_dst_18);
        for (size_t i = tid; i < n_u4; i += stride) {
            dst_u4[i] = src_u4[i];
        }
        const size_t tail_start = n_u4 << 4;
        const size_t tail_idx = tail_start + tid;
        if (tail_idx < n_bytes) {
            d_dst_18[tail_idx] = d_stage_18[tail_idx];
        }
    } else {
        for (size_t i = tid; i < n_bytes; i += stride) {
            d_dst_18[i] = d_stage_18[i];
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Append Exact 72 B Rows (DDR5) -> 18 B RqBalsa18Row (VRAM)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256)
void rqbalsa18_append_rows_kernel(
    const uint8_t* __restrict__ d_idx_k_src,
    RqBalsa18Row* __restrict__  d_rq18_layer,
    int                         start_pos,
    const int32_t* __restrict__ d_past_len,
    int                         count,
    int                         rq18_cap,
    float                       alpha_m,
    bool                        use_alpha_lut,
    const int32_t* __restrict__ d_early_stop)
{
    if (rq18_early_stopped(d_early_stop)) return;
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int base_pos = (d_past_len != nullptr) ? *d_past_len : start_pos;
    const int pos = base_pos + i;
    if (pos < 0 || pos >= rq18_cap) return;

    uint8_t row72[kIdxKRowBytesI4];
    m4_memcpy(row72, d_idx_k_src + static_cast<size_t>(pos) * kIdxKRowBytesI4, kIdxKRowBytesI4);
    RqBalsa18Row enc{};
    rqbalsa18_encode_from_i4_72b(row72, alpha_m, &enc, use_alpha_lut, /*force_vault=*/false);
    m4_memcpy(reinterpret_cast<uint8_t*>(d_rq18_layer) + static_cast<size_t>(pos) * kRq18RowBytes,
              &enc, kRq18RowBytes);
}

// ----------------------------------------------------------------------------
// Kernel 3: Certified Exact LB Seed Threshold (Recent Window, 0 Memset Needed)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t rq18_radix_kth_from_keys(
    const uint32_t* keys,
    int             n,
    int             k,
    uint32_t*       s_hist,
    uint32_t*       s_prefix_val,
    int*            s_prefix_bits,
    int*            s_rem_k,
    uint32_t*       s_out_thresh) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        *s_prefix_val = 0u;
        *s_prefix_bits = 0;
        *s_rem_k = k;
        *s_out_thresh = 0u;
    }
    __syncthreads();

    constexpr int kShifts[3] = {21, 10, 0};
    constexpr uint32_t kMasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    constexpr int kBins[3] = {2048, 2048, 1024};

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = kShifts[pass];
        const uint32_t mask = kMasks[pass];
        const int bins = kBins[pass];
        const uint32_t pref = *s_prefix_val;
        const int pbits = *s_prefix_bits;
        const uint32_t pmask = (pbits == 0) ? 0u : (~0u << (32 - pbits));

        for (int b = tid; b < bins; b += 256) {
            s_hist[b] = 0u;
        }
        __syncthreads();

        for (int i = tid; i < n; i += 256) {
            const uint32_t kv = keys[i];
            if (pbits == 0 || ((kv & pmask) == pref)) {
                atomicAdd(&s_hist[(kv >> shift) & mask], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = *s_rem_k;
            int chosen = 0;
            for (int b = bins - 1; b >= 0; --b) {
                const int c = static_cast<int>(s_hist[b]);
                if (rem <= c) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            *s_rem_k = rem;
            *s_prefix_val = pref | (static_cast<uint32_t>(chosen) << shift);
            *s_prefix_bits = 32 - shift;
            if (pass == 2) {
                *s_out_thresh = *s_prefix_val;
            }
        }
        __syncthreads();
    }
    return *s_out_thresh;
}

__global__ __launch_bounds__(256)
void rqbalsa18_stage1_seed_tau_kernel(
    const float* __restrict__   d_iq,
    const float* __restrict__   d_iw_scaled,
    const uint8_t* __restrict__ d_idx_k_exact,
    RqBalsa18Ctrl* __restrict__ ctrl,
    uint32_t* __restrict__      d_cand_keys,
    int                         cand_cap,
    int                         past_len,
    const int32_t* __restrict__ d_past_len,
    int                         max_seq_cap,
    int                         rq18_cap,
    int                         M,
    int                         topk,
    bool                        uniform_prefix_len,
    const int32_t* __restrict__ d_early_stop)
{
    if (rq18_early_stopped(d_early_stop)) return;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int max_seq_raw = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    const int max_seq = min(max_seq_raw, max_seq_cap);
    int seq_len_m = uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1);
    seq_len_m = min(seq_len_m, max_seq_cap);

    if (m == 0 && tid == 0) {
        const int want0 = min(seq_len_m, topk + kSeedRecentExtra);
        const int win0 = min(want0, cand_cap);
        const bool bad_ovf = (max_seq > rq18_cap + kMaxTailForceRows) ||
                             (seq_len_m > topk && win0 < topk);
        ctrl->cand_count = 0;
        ctrl->seq_len_max = max_seq;
        ctrl->overflow_flag = bad_ovf ? 1 : 0;
    }

    if (seq_len_m <= topk || max_seq > rq18_cap + kMaxTailForceRows) {
        if (tid == 0) {
            ctrl->tau_active[m] = 0;
            ctrl->tau[m] = -INFINITY;
        }
        return;
    }

    __shared__ uint32_t s_hist[kStage1HistBins];
    __shared__ uint32_t s_pref_val;
    __shared__ int      s_pref_bits;
    __shared__ int      s_rem_k;
    __shared__ uint32_t s_thresh_k;

    const int want_win = min(seq_len_m, topk + kSeedRecentExtra);
    const int win = min(want_win, cand_cap);
    if (win < topk) {
        if (tid == 0) {
            ctrl->tau_active[m] = 0;
            ctrl->tau[m] = -INFINITY;
        }
        return;
    }
    const int lo = seq_len_m - win;
    const float* iq_m = d_iq + static_cast<size_t>(m) * (4 * kHeadDim);
    const float* iw_m = d_iw_scaled + static_cast<size_t>(m) * 4;
    uint32_t* key_buf = d_cand_keys + static_cast<size_t>(m) * static_cast<size_t>(cand_cap);

    // 8 warps/CTA score contiguous recent exact 72 B rows once.
    for (int i = warp; i < win; i += 8) {
        const uint8_t* row72 = d_idx_k_exact + static_cast<size_t>(lo + i) * kIdxKRowBytesI4;
        const float sc = rq18_exact_score_72b_warp(iq_m, iw_m, row72, lane);
        if (lane == 0) {
            key_buf[i] = m4_f32_to_sortable_u32(sc);
        }
    }
    __syncthreads();

    const uint32_t tk = rq18_radix_kth_from_keys(
        key_buf, win, topk, s_hist, &s_pref_val, &s_pref_bits, &s_rem_k, &s_thresh_k);
    if (tid == 0) {
        const float tv = rq18_sortable_u32_to_f32(tk);
        if (m4_is_finite(tv)) {
            ctrl->tau[m] = tv;
            ctrl->tau_active[m] = 1;
        } else {
            ctrl->tau[m] = -INFINITY;
            ctrl->tau_active[m] = 0;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 4: Stage-1 slc/dlc Non-Temporal 18 B Scan & Union Compaction
// ----------------------------------------------------------------------------

template <int FIXED_M>
__global__ __launch_bounds__(256)
void rqbalsa18_stage1_bound_prune_kernel(
    const float* __restrict__        d_iq,
    const float* __restrict__        d_iw_scaled,
    const RqBalsa18Row* __restrict__ d_rq18_layer,
    RqBalsa18Ctrl* __restrict__      ctrl,
    int32_t* __restrict__            d_cand_idx,
    int                              cand_cap,
    int                              past_len,
    const int32_t* __restrict__      d_past_len,
    int                              max_seq_cap,
    int                              rq18_cap,
    int                              M,
    int                              topk,
    float                            alpha_m,
    bool                             uniform_prefix_len,
    const int32_t* __restrict__      d_early_stop)
{
    if (rq18_early_stopped(d_early_stop)) return;
    if (rq18_ld_ctrl_i32_glc(&ctrl->overflow_flag) != 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int max_seq_raw = uniform_prefix_len ? (eff_past + 1) : (eff_past + M);
    const int max_seq = min(max_seq_raw, max_seq_cap);
    if (max_seq <= 0) return;

    __shared__ alignas(16) uint4 s_r18[288]; // 256 * 18 B = 4,608 B
    __shared__ float s_q_pref[FIXED_M][4][kPrefixDims];
    __shared__ float s_q_sk[FIXED_M][4][kSketchDims];
    __shared__ float s_q_res_norm[FIXED_M][4];
    __shared__ float s_w[FIXED_M][4];
    __shared__ float s_tau[FIXED_M];
    __shared__ int   s_tau_on[FIXED_M];
    __shared__ int   s_seq_len[FIXED_M];

    // Load prefix/sketch queries and weights into LDS (<= 8 KiB @ M=8).
    const int total_pref = M * 4 * kPrefixDims;
    for (int i = tid; i < total_pref; i += 256) {
        const int m = i / (4 * kPrefixDims);
        const int rem = i - m * (4 * kPrefixDims);
        const int h = rem / kPrefixDims;
        const int d = rem - h * kPrefixDims;
        s_q_pref[m][h][d] = d_iq[(m * 4 + h) * kHeadDim + d];
    }
    const int total_sk = M * 4 * kSketchDims;
    for (int i = tid; i < total_sk; i += 256) {
        const int m = i / (4 * kSketchDims);
        const int rem = i - m * (4 * kSketchDims);
        const int h = rem / kSketchDims;
        const int d = rem - h * kSketchDims;
        s_q_sk[m][h][d] = d_iq[(m * 4 + h) * kHeadDim + kPrefixDims + d];
    }
    if (tid < M * 4) {
        const int m = tid >> 2;
        const int h = tid & 3;
        s_w[m][h] = d_iw_scaled[tid];
    }
    if (tid < FIXED_M) {
        if (tid < M) {
            const int sl = min(uniform_prefix_len ? (eff_past + 1) : (eff_past + tid + 1), max_seq_cap);
            s_seq_len[tid] = sl;
            s_tau[tid] = ctrl->tau[tid];
            s_tau_on[tid] = (sl > topk) ? ctrl->tau_active[tid] : 0;
        } else {
            s_seq_len[tid] = 0;
            s_tau[tid] = -INFINITY;
            s_tau_on[tid] = 0;
        }
    }
    // 8 warps compute q_res_norm[m][h] upper bounds (at most 32 pairs -> <= 4 iters/warp).
    const int total_mh = M * 4;
    for (int mh = warp; mh < total_mh; mh += 8) {
        const int m = mh >> 2;
        const int h = mh & 3;
        const float rn = rq18_q_res_norm_upper_warp(d_iq + mh * kHeadDim, lane);
        if (lane == 0) {
            s_q_res_norm[m][h] = rn;
        }
    }
    __syncthreads();

    auto emit_warp = [&](bool survives, int j) noexcept {
        const uint32_t mask = rq18_ballot_w32(survives ? 1 : 0);
        const int n_surv = __popc(mask);
        if (n_surv == 0) return;
        int base = 0;
        if (lane == 0) {
            base = atomicAdd(&ctrl->cand_count, n_surv);
            if (base < 0 || base > cand_cap || n_surv > cand_cap - base) {
                atomicExch(&ctrl->overflow_flag, 1);
                base = -1;
            }
        }
        base = rq18_shfl_i32_w32(base, 0);
        if (base >= 0 && survives) {
            const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
            const int rank = __popc(mask & lower);
            d_cand_idx[base + rank] = j;
        }
    };

    const int scan_end = min(max_seq, rq18_cap);
    const int tot_tiles = (scan_end + kStage1BlockRows - 1) / kStage1BlockRows;
    const int p = static_cast<int>(blockIdx.x);
    const int P = static_cast<int>(gridDim.x);
    const int t_begin = static_cast<int>((static_cast<int64_t>(tot_tiles) * p) / P);
    const int t_end   = static_cast<int>((static_cast<int64_t>(tot_tiles) * (p + 1)) / P);

    const uint8_t* rq18_bytes = reinterpret_cast<const uint8_t*>(d_rq18_layer);
    uint8_t* s_r18_bytes = reinterpret_cast<uint8_t*>(s_r18);

    for (int tile = t_begin; tile < t_end; ++tile) {
        if (__syncthreads_or(rq18_ld_ctrl_i32_glc(&ctrl->overflow_flag) != 0)) return;
        const int tok_lo = tile * kStage1BlockRows;
        const int valid = min(kStage1BlockRows, max(0, scan_end - tok_lo));
        if (valid == kStage1BlockRows) {
            // Guaranteed slc+dlc 128-bit streaming load (256 * 18 B = 288 * uint4, 16 B aligned!).
            const uint4* src_u4 = reinterpret_cast<const uint4*>(
                rq18_bytes + static_cast<size_t>(tok_lo) * kRq18RowBytes);
            s_r18[tid] = rq18_ld_u4_nt_off(src_u4, tid);
            if (tid < 32) {
                s_r18[256 + tid] = rq18_ld_u4_nt_off(src_u4, 256 + tid);
            }
        } else if (tid < valid) {
            m4_memcpy(s_r18_bytes + tid * kRq18RowBytes,
                      rq18_bytes + static_cast<size_t>(tok_lo + tid) * kRq18RowBytes,
                      kRq18RowBytes);
        }
        __syncthreads();

        bool survives = false;
        const int j = tok_lo + tid;
        if (tid < valid) {
            RqBalsa18Row row{};
            m4_memcpy(&row, s_r18_bytes + tid * kRq18RowBytes, kRq18RowBytes);

            const bool force_pass = ((row.flags & (kM4Rq18FlagOodVault | kM4Rq18FlagOverflow)) != 0u);
            if (force_pass) {
                survives = (j < max_seq);
            } else {
                float r_k = 0.0f;
                bool bad = false;
                if ((row.flags & kM4Rq18FlagTailZero) == 0u) {
                    r_k = m4_fp8_e4m3fn_code_to_f32(row.tail_norm_fp8);
                    if (!m4_is_finite(r_k) || r_k < 0.0f) bad = true;
                }
                uint16_t h_sc = 0u;
                m4_memcpy(&h_sc, &row.prefix_sc, sizeof(uint16_t));
                const float eff_sc = m4_fp16_bits_to_f32(h_sc);
                if (!m4_is_finite(eff_sc) || eff_sc < 0.0f) bad = true;

                const uint8_t acode = static_cast<uint8_t>(
                    (row.flags >> kRq18AlphaCodeShift) & kRq18AlphaCodeMask);
                const float alpha_eff = rqbalsa18_alpha_from_code(acode, alpha_m);
                if (!m4_is_finite(alpha_eff) || alpha_eff < 0.0f) bad = true;

                if (bad) {
                    survives = (j < max_seq);
                } else {
                    float k_pref[kPrefixDims];
#pragma unroll
                    for (int b_i = 0; b_i < 8; ++b_i) {
                        const uint8_t b = row.prefix_i4[b_i];
                        k_pref[2 * b_i + 0] = m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, eff_sc);
                        k_pref[2 * b_i + 1] = m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, eff_sc);
                    }

#pragma unroll 1
                    for (int m = 0; m < FIXED_M; ++m) {
                        if (m >= M || survives) continue;
                        if (j >= s_seq_len[m]) continue;
                        if (s_tau_on[m] == 0) {
                            survives = true;
                            continue;
                        }
                        float ub_sum = 0.0f;
                        float ub_abs = 0.0f;
                        bool ub_inf = false;
#pragma unroll 1
                        for (int h = 0; h < 4; ++h) {
                            float z_v = 0.0f;
                            float abs_v = 0.0f;
#pragma unroll
                            for (int d = 0; d < kPrefixDims; ++d) {
                                const float prod = m4_fmul_rn(s_q_pref[m][h][d], k_pref[d]);
                                z_v   = m4_fadd_rn(z_v, prod);
                                abs_v = m4_fadd_rn(abs_v, m4_abs_f32(prod));
                            }
                            if (alpha_eff > 0.0f) {
                                float z_sk = 0.0f;
                                float abs_sk = 0.0f;
#pragma unroll 1
                                for (int d = 0; d < kSketchDims; ++d) {
                                    const bool pos = ((row.sketch_bits[d >> 3] >> (d & 7)) & 1u) != 0u;
                                    const float qv = s_q_sk[m][h][d];
                                    z_sk   = m4_fadd_rn(z_sk, pos ? qv : -qv);
                                    abs_sk = m4_fadd_rn(abs_sk, m4_abs_f32(qv));
                                }
                                z_v   = m4_fma_rn(alpha_eff, z_sk, z_v);
                                abs_v = m4_fma_rn(alpha_eff, abs_sk, abs_v);
                            }
                            const float e_prod = m4_fmul_rn(s_q_res_norm[m][h], r_k);
                            float lh = 0.0f, uh = 0.0f;
                            rqbalsa18_head_bounds_f32(z_v, abs_v, e_prod, s_w[m][h], &lh, &uh);
                            (void)lh;
                            if (!m4_is_finite(uh)) {
                                ub_inf = true;
                            } else {
                                ub_sum = m4_f32_next_up(m4_fadd_rn(ub_sum, uh));
                                ub_abs = m4_f32_next_up_nonneg(m4_fadd_rn(ub_abs, m4_abs_f32(uh)));
                            }
                        }
                        float ub_m = m4_u32_to_f32(0x7F800000u);
                        if (!ub_inf && m4_is_finite(ub_sum) && m4_is_finite(ub_abs)) {
                            const float slack = m4_f32_next_up_nonneg(
                                m4_fma_rn(ub_abs, kHeadSumMinSlack, 4.0f * kFloatMinSubnormal));
                            ub_m = m4_f32_next_up(m4_fadd_rn(ub_sum, slack));
                        }
                        if (m4_is_nan(ub_m) || ub_m >= s_tau[m]) {
                            survives = true;
                        }
                    }
                }
            }
        }
        emit_warp(survives, j);
        __syncthreads();
    }

    // Boundary [rq18_cap, max_seq): unconditionally forward tail rows into Stage-2 (0-FN!).
    if (max_seq > rq18_cap) {
        const int tail_n = max_seq - rq18_cap;
        const int stride = P * 256;
        for (int off = p * 256 + tid; ; off += stride) {
            const int base_off = off - tid;
            if (base_off >= tail_n) break;
            const bool valid_t = (off < tail_n);
            const int j_t = rq18_cap + (valid_t ? off : 0);
            emit_warp(valid_t, j_t);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 5: Stage-2 Coalesced Exact 72 B DDR5 Tail Gather & Re-Score
// ----------------------------------------------------------------------------

template <int FIXED_M, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(256)
void rqbalsa18_stage2_exact_refine_kernel(
    const float* __restrict__   d_iq,
    const float* __restrict__   d_iw_scaled,
    const uint8_t* __restrict__ d_idx_k_exact,
    RqBalsa18Ctrl* __restrict__ ctrl,
    const int32_t* __restrict__ d_cand_idx,
    uint32_t* __restrict__      d_cand_keys,
    int                         cand_cap,
    int                         past_len,
    const int32_t* __restrict__ d_past_len,
    int                         max_seq_cap,
    int                         M,
    int                         topk,
    bool                        uniform_prefix_len,
    const int32_t* __restrict__ d_early_stop)
{
    if (rq18_early_stopped(d_early_stop)) return;
    if (rq18_ld_ctrl_i32_glc(&ctrl->overflow_flag) != 0) return;

    const int n_cand = rq18_ld_ctrl_i32_glc(&ctrl->cand_count);
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int max_seq = min(uniform_prefix_len ? (eff_past + 1) : (eff_past + M), max_seq_cap);

    if (n_cand > cand_cap || (n_cand < topk && max_seq >= topk)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicExch(&ctrl->overflow_flag, 1);
        }
        return;
    }

    const int warp_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0 = lane * 4;
    const int g_off = 64 + (lane >> 3) * 2;

    for (int c = warp_global; c < n_cand; c += total_warps) {
        const int j = d_cand_idx[c];
        if (j < 0 || j >= max_seq) {
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < FIXED_M; ++m) {
                    if (m < M) d_cand_keys[static_cast<size_t>(m) * cand_cap + c] = 0u;
                }
            }
            continue;
        }
        const uint8_t* row72 = d_idx_k_exact + static_cast<size_t>(j) * kIdxKRowBytesI4;
        uint16_t packed = 0u, h_sc = 0u;
        if constexpr (W96_MALL_COLOR_OPT) {
            packed = rq18_ld_u16_slc_dlc_off(row72, lane * 2);
            h_sc   = rq18_ld_u16_slc_dlc_off(row72, g_off);
        } else {
            m4_memcpy(&packed, row72 + lane * 2, sizeof(uint16_t));
            m4_memcpy(&h_sc, row72 + g_off, sizeof(uint16_t));
        }
        const float g_sc = m4_fp16_bits_to_f32(h_sc);
        const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
        const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
        const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
        const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;

#pragma unroll 1
        for (int m = 0; m < FIXED_M; ++m) {
            if (m >= M) break;
            const int seq_len_m = min(uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1), max_seq_cap);
            if (j >= seq_len_m) {
                if (lane == 0) d_cand_keys[static_cast<size_t>(m) * cand_cap + c] = 0u;
                continue;
            }
            const float* iq_m = d_iq + static_cast<size_t>(m) * (4 * kHeadDim);
            const float* iw_m = d_iw_scaled + static_cast<size_t>(m) * 4;
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float* qh = iq_m + h * kHeadDim + d0;
                float partial = fmaf(qh[0], k0, fmaf(qh[1], k1, fmaf(qh[2], k2, qh[3] * k3)));
                float dot = rq18_warp_sum_w32(partial);
                if (lane == 0) {
                    total = fmaf(iw_m[h], fmaxf(0.0f, dot), total);
                }
            }
            if (lane == 0) {
                d_cand_keys[static_cast<size_t>(m) * cand_cap + c] = m4_f32_to_sortable_u32(total);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 6: Stage-2 Bit-Exact Top-K Radix Selection (Smallest-j Tie-Break)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256)
void rqbalsa18_stage2_select_topk_kernel(
    const RqBalsa18Ctrl* __restrict__ ctrl,
    const int32_t* __restrict__       d_cand_idx,
    const uint32_t* __restrict__      d_cand_keys,
    int32_t* __restrict__             d_topk_idx,
    int32_t* __restrict__             d_topk_counts,
    int                               cand_cap,
    int                               past_len,
    const int32_t* __restrict__       d_past_len,
    int                               max_seq_cap,
    int                               M,
    int                               topk,
    bool                              uniform_prefix_len,
    const int32_t* __restrict__       d_early_stop)
{
    if (rq18_early_stopped(d_early_stop)) return;
    if (rq18_ld_ctrl_i32_glc(&ctrl->overflow_flag) != 0) return;

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len_m = min(uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1), max_seq_cap);
    int32_t* out_idx = d_topk_idx + static_cast<size_t>(m) * topk;

    if (seq_len_m <= topk) {
        for (int i = tid; i < seq_len_m; i += 256) out_idx[i] = i;
        if (tid == 0) d_topk_counts[m] = seq_len_m;
        return;
    }

    const int n_cand = rq18_ld_ctrl_i32_glc(&ctrl->cand_count);
    const uint32_t* keys = d_cand_keys + static_cast<size_t>(m) * cand_cap;

    __shared__ uint32_t s_hist[kStage1HistBins];
    __shared__ uint32_t s_pref_val;
    __shared__ int      s_pref_bits;
    __shared__ int      s_rem_k;
    __shared__ uint32_t s_thresh_k;
    __shared__ int      s_out_cnt;
    __shared__ int      s_tie_cnt;
    __shared__ uint32_t s_tie_idx_pref;
    __shared__ int      s_tie_idx_pbits;
    __shared__ int      s_tie_idx_rem;
    __shared__ uint32_t s_tie_idx_max;

    const uint32_t tk = rq18_radix_kth_from_keys(
        keys, n_cand, topk, s_hist, &s_pref_val, &s_pref_bits, &s_rem_k, &s_thresh_k);

    if (tid == 0) {
        s_out_cnt = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    // Emit all strictly greater keys (key > tk) first.
    for (int i = tid; i < n_cand; i += 256) {
        const int j = d_cand_idx[i];
        if (j >= 0 && j < seq_len_m) {
            const uint32_t kv = keys[i];
            if (kv > tk) {
                const int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < topk) out_idx[pos] = j;
            } else if (kv == tk) {
                atomicAdd(&s_tie_cnt, 1);
            }
        }
    }
    __syncthreads();

    const int rem = topk - s_out_cnt;
    if (rem > 0) {
        if (s_tie_cnt <= rem) {
            for (int i = tid; i < n_cand; i += 256) {
                const int j = d_cand_idx[i];
                if (j >= 0 && j < seq_len_m && keys[i] == tk) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < topk) out_idx[pos] = j;
                }
            }
        } else {
            // Exact smallest-j tie-break via 3-pass ascending 11/11/10-bit radix on j.
            if (tid == 0) {
                s_tie_idx_pref = 0u;
                s_tie_idx_pbits = 0;
                s_tie_idx_rem = rem;
                s_tie_idx_max = 0u;
            }
            __syncthreads();
            constexpr int kShifts[3] = {21, 10, 0};
            constexpr uint32_t kMasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
            constexpr int kBins[3] = {2048, 2048, 1024};
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = kShifts[pass];
                const uint32_t mask = kMasks[pass];
                const int bins = kBins[pass];
                const uint32_t pref = s_tie_idx_pref;
                const int pbits = s_tie_idx_pbits;
                const uint32_t pmask = (pbits == 0) ? 0u : (~0u << (32 - pbits));
                for (int b = tid; b < bins; b += 256) s_hist[b] = 0u;
                __syncthreads();
                for (int i = tid; i < n_cand; i += 256) {
                    const int j = d_cand_idx[i];
                    if (j >= 0 && j < seq_len_m && keys[i] == tk) {
                        const uint32_t ju = static_cast<uint32_t>(j);
                        if (pbits == 0 || ((ju & pmask) == pref)) {
                            atomicAdd(&s_hist[(ju >> shift) & mask], 1u);
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int r_left = s_tie_idx_rem;
                    int chosen = 0;
                    for (int b = 0; b < bins; ++b) {
                        const int c = static_cast<int>(s_hist[b]);
                        if (r_left <= c) {
                            chosen = b;
                            break;
                        }
                        r_left -= c;
                    }
                    s_tie_idx_rem = r_left;
                    s_tie_idx_pref = pref | (static_cast<uint32_t>(chosen) << shift);
                    s_tie_idx_pbits = 32 - shift;
                    if (pass == 2) s_tie_idx_max = s_tie_idx_pref;
                }
                __syncthreads();
            }
            const uint32_t j_cut = s_tie_idx_max;
            for (int i = tid; i < n_cand; i += 256) {
                const int j = d_cand_idx[i];
                if (j >= 0 && j < seq_len_m && keys[i] == tk && static_cast<uint32_t>(j) <= j_cut) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < topk) out_idx[pos] = j;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        d_topk_counts[m] = min(s_out_cnt, topk);
    }
}

// ----------------------------------------------------------------------------
// Kernel 7: Zero-Host-Sync Exact Full-Scan Fallback (Only When overflow == 1)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256)
void rqbalsa18_overflow_exact_fallback_kernel(
    const float* __restrict__         d_iq,
    const float* __restrict__         d_iw_scaled,
    const uint8_t* __restrict__       d_idx_k_exact,
    const RqBalsa18Ctrl* __restrict__ ctrl,
    int32_t* __restrict__             d_topk_idx,
    int32_t* __restrict__             d_topk_counts,
    int                               past_len,
    const int32_t* __restrict__       d_past_len,
    int                               max_seq_cap,
    int                               M,
    int                               topk,
    bool                              uniform_prefix_len,
    const int32_t* __restrict__       d_early_stop)
{
    if (rq18_early_stopped(d_early_stop)) return;
    if (rq18_ld_ctrl_i32_glc(&ctrl->overflow_flag) == 0) return;

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len_m = min(uniform_prefix_len ? (eff_past + 1) : (eff_past + m + 1), max_seq_cap);
    int32_t* out_idx = d_topk_idx + static_cast<size_t>(m) * topk;

    if (seq_len_m <= topk) {
        for (int i = tid; i < seq_len_m; i += 256) out_idx[i] = i;
        if (tid == 0) d_topk_counts[m] = seq_len_m;
        return;
    }

    __shared__ uint32_t s_hist[kStage1HistBins];
    __shared__ uint32_t s_pref_val;
    __shared__ int      s_pref_bits;
    __shared__ int      s_rem_k;
    __shared__ uint32_t s_thresh_k;
    __shared__ int      s_out_cnt;

    const float* iq_m = d_iq + static_cast<size_t>(m) * (4 * kHeadDim);
    const float* iw_m = d_iw_scaled + static_cast<size_t>(m) * 4;

    if (tid == 0) {
        s_pref_val = 0u;
        s_pref_bits = 0;
        s_rem_k = topk;
        s_thresh_k = 0u;
        s_out_cnt = 0;
    }
    __syncthreads();

    constexpr int kShifts[3] = {21, 10, 0};
    constexpr uint32_t kMasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    constexpr int kBins[3] = {2048, 2048, 1024};

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = kShifts[pass];
        const uint32_t mask = kMasks[pass];
        const int bins = kBins[pass];
        const uint32_t pref = s_pref_val;
        const int pbits = s_pref_bits;
        const uint32_t pmask = (pbits == 0) ? 0u : (~0u << (32 - pbits));

        for (int b = tid; b < bins; b += 256) s_hist[b] = 0u;
        __syncthreads();

        for (int j = warp; j < seq_len_m; j += 8) {
            const float sc = rq18_exact_score_72b_warp(
                iq_m, iw_m, d_idx_k_exact + static_cast<size_t>(j) * kIdxKRowBytesI4, lane);
            if (lane == 0) {
                const uint32_t kv = m4_f32_to_sortable_u32(sc);
                if (pbits == 0 || ((kv & pmask) == pref)) {
                    atomicAdd(&s_hist[(kv >> shift) & mask], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem_k;
            int chosen = 0;
            for (int b = bins - 1; b >= 0; --b) {
                const int c = static_cast<int>(s_hist[b]);
                if (rem <= c) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            s_rem_k = rem;
            s_pref_val = pref | (static_cast<uint32_t>(chosen) << shift);
            s_pref_bits = 32 - shift;
            if (pass == 2) s_thresh_k = s_pref_val;
        }
        __syncthreads();
    }

    const uint32_t tk = s_thresh_k;
    const int rem_ties = s_rem_k;
    // Emit strictly greater keys in pass 4a (deterministic cap), then smallest-j ties in 4b.
    for (int j = warp; j < seq_len_m; j += 8) {
        const float sc = rq18_exact_score_72b_warp(
            iq_m, iw_m, d_idx_k_exact + static_cast<size_t>(j) * kIdxKRowBytesI4, lane);
        if (lane == 0) {
            if (m4_f32_to_sortable_u32(sc) > tk) {
                const int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < topk) out_idx[pos] = j;
            }
        }
    }
    __syncthreads();

    if (s_out_cnt < topk) {
        // Batched smallest-j tie collection (256 rows per barrier, exact tie-breaking!).
        const int need = min(rem_ties, topk - s_out_cnt);
        int taken = 0;
        for (int j_base = 0; j_base < seq_len_m && taken < need; j_base += 256) {
            for (int r = 0; r < 32; ++r) {
                const int off = r * 8 + warp;
                const int j = j_base + off;
                int is_tie = 0;
                if (j < seq_len_m) {
                    const float sc = rq18_exact_score_72b_warp(
                        iq_m, iw_m, d_idx_k_exact + static_cast<size_t>(j) * kIdxKRowBytesI4, lane);
                    if (lane == 0 && m4_f32_to_sortable_u32(sc) == tk) is_tie = 1;
                }
                if (lane == 0) s_hist[off] = static_cast<uint32_t>(is_tie);
            }
            __syncthreads();
            if (tid == 0) {
                const int batch_n = min(256, seq_len_m - j_base);
                for (int off = 0; off < batch_n && taken < need; ++off) {
                    if (s_hist[off] != 0u && s_out_cnt < topk) {
                        out_idx[s_out_cnt++] = j_base + off;
                        ++taken;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        d_topk_counts[m] = min(s_out_cnt, topk);
    }
}

} // namespace

// ----------------------------------------------------------------------------
// Host Launchers
// ----------------------------------------------------------------------------

void launch_rqbalsa18_morph_hot_to_2m_layer(
    uint8_t*    d_layer_buf,
    uint8_t*    d_stage,
    size_t      layer_bytes,
    size_t      stage_bytes,
    int         n_rows,
    int         chunk_rows,
    float       alpha_m,
    bool        use_alpha_lut,
    RQ18_STREAM stream)
{
    if (d_layer_buf == nullptr || d_stage == nullptr || n_rows <= 0 || chunk_rows <= 0) return;
    if (static_cast<size_t>(chunk_rows) * kRq18RowBytes > stage_bytes) return;
    if (static_cast<size_t>(n_rows) * kIdxKRowBytesI4 > layer_bytes) return;
    // W99-Carbon-2 P2-1: enforce chunk_rows % 8 == 0 on multi-chunk morph so dst_off = r0 * 18 is 16-B aligned.
    const int eff_chunk = (n_rows > chunk_rows) ? (chunk_rows & ~7) : chunk_rows;
    if (eff_chunk <= 0) return;

    for (int r0 = 0; r0 < n_rows; r0 += eff_chunk) {
        const int rc = (n_rows - r0 < eff_chunk) ? (n_rows - r0) : eff_chunk;
        if (!rqbalsa18_chunk_write_is_race_free(r0, rc, n_rows, layer_bytes)) return;
        const size_t src_off = static_cast<size_t>(r0) * kIdxKRowBytesI4;
        const size_t dst_off = static_cast<size_t>(r0) * kRq18RowBytes;
        const size_t copy_bytes = static_cast<size_t>(rc) * kRq18RowBytes;
        const int grid_enc = (rc + 255) / 256;
        rqbalsa18_morph_encode_chunk_kernel<<<grid_enc, 256, 0, stream>>>(
            d_layer_buf + src_off, d_stage, rc, alpha_m, use_alpha_lut);
        const int n_u4 = static_cast<int>((copy_bytes + 15ULL) >> 4);
        int grid_cp = (n_u4 + 255) / 256;
        if (grid_cp < 1) grid_cp = 1;
        if (grid_cp > 512) grid_cp = 512;
        rqbalsa18_morph_copy_chunk_kernel<<<grid_cp, 256, 0, stream>>>(
            d_stage, d_layer_buf + dst_off, copy_bytes);
    }
}

void launch_rqbalsa18_append_rows(
    const uint8_t* d_idx_k_src,
    RqBalsa18Row*  d_rq18_layer,
    int            start_pos,
    int            count,
    int            rq18_cap,
    float          alpha_m,
    bool           use_alpha_lut,
    RQ18_STREAM    stream,
    const int32_t* d_early_stop)
{
    if (d_idx_k_src == nullptr || d_rq18_layer == nullptr || count <= 0 || rq18_cap <= 0) return;
    const int grid = (count + 255) / 256;
    rqbalsa18_append_rows_kernel<<<grid, 256, 0, stream>>>(
        d_idx_k_src, d_rq18_layer, start_pos, nullptr, count, rq18_cap,
        alpha_m, use_alpha_lut, d_early_stop);
}

void launch_rqbalsa18_append_rows_dpos(
    const uint8_t* d_idx_k_src,
    RqBalsa18Row*  d_rq18_layer,
    const int32_t* d_past_len,
    int            fallback_past_len,
    int            M,
    int            rq18_cap,
    float          alpha_m,
    bool           use_alpha_lut,
    RQ18_STREAM    stream,
    const int32_t* d_early_stop)
{
    if (d_idx_k_src == nullptr || d_rq18_layer == nullptr || M <= 0 || rq18_cap <= 0) return;
    const int grid = (M + 255) / 256;
    rqbalsa18_append_rows_kernel<<<grid, 256, 0, stream>>>(
        d_idx_k_src, d_rq18_layer, fallback_past_len, d_past_len, M, rq18_cap,
        alpha_m, use_alpha_lut, d_early_stop);
}

void launch_rqbalsa18_decode_topk(
    const float*        d_iq,
    const float*        d_iw_scaled,
    const RqBalsa18Row* d_rq18_layer,
    const uint8_t*      d_idx_k_exact,
    uint8_t*            d_scratch,
    size_t              scratch_bytes,
    int32_t*            d_topk_idx,
    int32_t*            d_topk_counts,
    int                 past_len,
    const int32_t*      d_past_len,
    int                 max_seq_cap,
    int                 rq18_cap,
    int                 M,
    int                 topk,
    float               alpha_m,
    bool                uniform_prefix_len,
    RQ18_STREAM         stream,
    const int32_t*      d_early_stop)
{
    if (M <= 0 || M > kStage1MaxVerifyM || topk <= 0 || topk > kStage1MaxTopK) return;
    const RqBalsa18ScratchLayout lay = compute_rqbalsa18_scratch_layout(scratch_bytes, M, topk);
    if (!lay.ok) return;

    auto* ctrl = reinterpret_cast<RqBalsa18Ctrl*>(d_scratch + lay.ctrl_off);
    auto* d_cand_idx = reinterpret_cast<int32_t*>(d_scratch + lay.cand_idx_off);
    auto* d_cand_keys = reinterpret_cast<uint32_t*>(d_scratch + lay.cand_keys_off);

    rqbalsa18_stage1_seed_tau_kernel<<<M, 256, 0, stream>>>(
        d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_keys, lay.cand_cap,
        past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, uniform_prefix_len, d_early_stop);

    const int max_grid_s1 = 192;
    const int est_scan = (past_len + M > rq18_cap) ? rq18_cap : (past_len + M);
    int grid_s1 = (est_scan + kStage1BlockRows - 1) / kStage1BlockRows;
    if (grid_s1 < 1) grid_s1 = 1;
    if (grid_s1 > max_grid_s1) grid_s1 = max_grid_s1;

    switch (M) {
        case 1: rqbalsa18_stage1_bound_prune_kernel<1><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
        case 2: rqbalsa18_stage1_bound_prune_kernel<2><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
        case 3: rqbalsa18_stage1_bound_prune_kernel<3><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
        case 4: rqbalsa18_stage1_bound_prune_kernel<4><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
        case 5: rqbalsa18_stage1_bound_prune_kernel<5><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
        case 6: rqbalsa18_stage1_bound_prune_kernel<6><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
        case 7: rqbalsa18_stage1_bound_prune_kernel<7><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
        default: rqbalsa18_stage1_bound_prune_kernel<8><<<grid_s1, 256, 0, stream>>>(d_iq, d_iw_scaled, d_rq18_layer, ctrl, d_cand_idx, lay.cand_cap, past_len, d_past_len, max_seq_cap, rq18_cap, M, topk, alpha_m, uniform_prefix_len, d_early_stop); break;
    }

    const int grid_s2 = 192;
    const bool w96_mall = rq18_w96_mall_color_opt_enabled();
    auto launch_s2 = [&]<bool W96>() {
        switch (M) {
            case 1: rqbalsa18_stage2_exact_refine_kernel<1, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
            case 2: rqbalsa18_stage2_exact_refine_kernel<2, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
            case 3: rqbalsa18_stage2_exact_refine_kernel<3, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
            case 4: rqbalsa18_stage2_exact_refine_kernel<4, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
            case 5: rqbalsa18_stage2_exact_refine_kernel<5, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
            case 6: rqbalsa18_stage2_exact_refine_kernel<6, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
            case 7: rqbalsa18_stage2_exact_refine_kernel<7, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
            default: rqbalsa18_stage2_exact_refine_kernel<8, W96><<<grid_s2, 256, 0, stream>>>(d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_cand_idx, d_cand_keys, lay.cand_cap, past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop); break;
        }
    };
    if (w96_mall) launch_s2.template operator()<true>();
    else          launch_s2.template operator()<false>();

    rqbalsa18_stage2_select_topk_kernel<<<M, 256, 0, stream>>>(
        ctrl, d_cand_idx, d_cand_keys, d_topk_idx, d_topk_counts, lay.cand_cap,
        past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop);

    rqbalsa18_overflow_exact_fallback_kernel<<<M, 256, 0, stream>>>(
        d_iq, d_iw_scaled, d_idx_k_exact, ctrl, d_topk_idx, d_topk_counts,
        past_len, d_past_len, max_seq_cap, M, topk, uniform_prefix_len, d_early_stop);
}

} // namespace rqbalsa18_inplace
} // namespace nemochonk
} // namespace hf
