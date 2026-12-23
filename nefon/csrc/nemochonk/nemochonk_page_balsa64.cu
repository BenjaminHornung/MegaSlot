// ============================================================================
// W3B-PageBALSA-64: Zero-Spill gfx1100 Wave32 HIP Kernels
// ----------------------------------------------------------------------------
// Safety & Codegen Guarantees (AMD RDNA3 gfx1100, Wave32, ROCm 10.3 / HIP):
//   - Strictly width-32 shuffles ONLY (__shfl*(_, _, 32)) -> ROCm #6384 safe.
//   - Unconditional CTA-uniform __syncthreads() only -> LLVM #207883 safe.
//   - Zero cooperative launch -> ROCm #18829 safe.
//   - Zero FP64 instructions on device.
//   - Zero unaligned pointer casts / strict-aliasing UB (pb64_memcpy only).
//   - 100% HIP-graph-safe (d_pos indirect sequence length, zero host syncs).
//   - Target: 0 VGPR/SGPR spills, 0 B scratch on ALL kernels!
// ============================================================================

#include "nemochonk_page_balsa64.cuh"

#include <cstdint>

namespace hf {
namespace nemochonk {
namespace page_balsa64 {

namespace {

#if defined(__HIPCC__) || defined(__CUDACC__)
__device__ unsigned long long g_pb64_stage2_launches_dev = 0ULL;
#endif

__device__ __forceinline__ uint32_t pb64_f32_to_sortable_u32(float f) noexcept {
    uint32_t u = pb64_f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ----------------------------------------------------------------------------
// Scalar-L0 Predicated Early Exit (CTA-uniform)
// ----------------------------------------------------------------------------

__device__ __forceinline__ bool pb64_early_stopped(const int32_t* d_early_stop) noexcept {
    if (d_early_stop == nullptr) {
        return false;
    }
#if defined(__HIP_PLATFORM_AMD__)
    const int st = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(const_cast<int32_t*>(d_early_stop),
                               __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    return st != 0;
#else
    return *reinterpret_cast<const volatile int32_t*>(d_early_stop) != 0;
#endif
}

// ----------------------------------------------------------------------------
// Strictly Wave32 Shuffle Helpers (ROCm #6384 Safe)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float pb64_shfl_xor_w32(float v, int mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
#endif
}

__device__ __forceinline__ int pb64_shfl_i32_w32(int v, int src_lane) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane, 32);
#endif
}

__device__ __forceinline__ uint32_t pb64_ballot_w32(int pred) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, pred));
#endif
}

__device__ __forceinline__ float pb64_allreduce_sum_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = pb64_fadd_rn(v, pb64_shfl_xor_w32(v, off));
    }
    return v;
}

__device__ __forceinline__ float pb64_allreduce_max_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = pb64_shfl_xor_w32(v, off);
        if (o > v) v = o;
    }
    return v;
}

// Compute upper-bounded Euclidean norm of 4x32=128 dims held in registers across Wave32.
__device__ __forceinline__ float pb64_norm_upper_w32(
    float v0, float v1, float v2, float v3) noexcept
{
    const bool bad = !pb64_is_finite(v0) || !pb64_is_finite(v1) ||
                     !pb64_is_finite(v2) || !pb64_is_finite(v3);
    if (pb64_ballot_w32(bad ? 1 : 0) != 0u) {
        return pb64_pos_inf();
    }
    float am = pb64_fmax(
        pb64_fmax(pb64_abs_f32(v0), pb64_abs_f32(v1)),
        pb64_fmax(pb64_abs_f32(v2), pb64_abs_f32(v3)));
    am = pb64_allreduce_max_w32(am);
    if (am == 0.0f) return 0.0f;
    if (am < 1e-18f || am > 1e18f) {
        const float up = pb64_fmul_rn(
            pb64_fmul_rn(am, kSqrt128),
            pb64_fadd_rn(1.0f, kRadiusRelSlack));
        return pb64_f32_next_up_nonneg(up);
    }
    float sq = pb64_fma_rn(v0, v0,
               pb64_fma_rn(v1, v1,
               pb64_fma_rn(v2, v2, pb64_fmul_rn(v3, v3))));
    sq = pb64_allreduce_sum_w32(sq);
    if (!pb64_is_finite(sq)) return pb64_pos_inf();
    const float r = pb64_fmul_rn(
        pb64_fsqrt_rn(pb64_fadd_rn(sq, kSubFloor128)),
        pb64_fadd_rn(1.0f, kRadiusRelSlack));
    return pb64_f32_next_up_nonneg(r);
}

// Load 4 contiguous decoded coordinates [d0..d0+3] for lane in [0..31].
__device__ __forceinline__ void pb64_load_key4(
    const uint8_t* row,
    KeyFormat fmt,
    int lane,
    float& v0, float& v1, float& v2, float& v3) noexcept
{
    const int d0 = lane << 2;
    if (fmt == KeyFormat::kInt4Wht128) {
        uint16_t packed = 0u;
        uint16_t h_sc = 0u;
        pb64_memcpy(&packed, row + (lane << 1), sizeof(uint16_t));
        pb64_memcpy(&h_sc, row + 64 + ((lane >> 3) << 1), sizeof(uint16_t));
        const float sc = fp16_bits_to_f32(h_sc);
        v0 = pb64_fmul_rn(static_cast<float>( packed        & 0xFu) - 7.5f, sc);
        v1 = pb64_fmul_rn(static_cast<float>((packed >>  4) & 0xFu) - 7.5f, sc);
        v2 = pb64_fmul_rn(static_cast<float>((packed >>  8) & 0xFu) - 7.5f, sc);
        v3 = pb64_fmul_rn(static_cast<float>((packed >> 12) & 0xFu) - 7.5f, sc);
    } else if (fmt == KeyFormat::kFp8E4M3Fn) {
        uint32_t packed = 0u;
        float k_scale = 0.0f;
        pb64_memcpy(&packed, row + d0, sizeof(uint32_t));
        pb64_memcpy(&k_scale, row + kHeadDim, sizeof(float));
        v0 = pb64_fmul_rn(fp8_e4m3fn_to_f32(static_cast<uint8_t>( packed        & 0xFFu)), k_scale);
        v1 = pb64_fmul_rn(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >>  8) & 0xFFu)), k_scale);
        v2 = pb64_fmul_rn(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFu)), k_scale);
        v3 = pb64_fmul_rn(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFu)), k_scale);
    } else {
        uint32_t u[4];
        pb64_memcpy(u, row + static_cast<size_t>(d0) * sizeof(float), 4u * sizeof(uint32_t));
        v0 = pb64_u32_to_f32(u[0]);
        v1 = pb64_u32_to_f32(u[1]);
        v2 = pb64_u32_to_f32(u[2]);
        v3 = pb64_u32_to_f32(u[3]);
    }
}

// Load 4 contiguous FP16 centroid coordinates [d0..d0+3] from PageBalsa64Entry.
__device__ __forceinline__ void pb64_load_centroid4(
    const PageBalsa64Entry& e,
    int lane,
    float& c0, float& c1, float& c2, float& c3) noexcept
{
    uint16_t h[4];
    pb64_memcpy(h, e.centroid_f16 + (lane << 2), 4u * sizeof(uint16_t));
    c0 = fp16_bits_to_f32(h[0]);
    c1 = fp16_bits_to_f32(h[1]);
    c2 = fp16_bits_to_f32(h[2]);
    c3 = fp16_bits_to_f32(h[3]);
}

// Evaluate c_norm_up and validate PageBalsa64Entry header metadata across Wave32.
// Returns false if vaulted or invalid (caller treats page as surviving).
__device__ __forceinline__ bool pb64_load_and_check_page_w32(
    const PageBalsa64Entry& e,
    int lane,
    float& c0, float& c1, float& c2, float& c3,
    float& r_p,
    float& c_norm_up,
    float& max_k_norm,
    bool& is_vaulted,
    int& count) noexcept
{
    count = page_balsa64_count(e);
    is_vaulted = page_balsa64_is_vaulted(e);
    const uint16_t rh = e.radius_f16;
    if (is_vaulted || (rh & 0x8000u) != 0u || (rh & 0x7C00u) == 0x7C00u) {
        is_vaulted = true;
        c0 = c1 = c2 = c3 = 0.0f;
        r_p = pb64_pos_inf();
        c_norm_up = 0.0f;
        max_k_norm = pb64_pos_inf();
        return false;
    }
    if (count <= 0) {
        c0 = c1 = c2 = c3 = 0.0f;
        r_p = 0.0f;
        c_norm_up = 0.0f;
        max_k_norm = 0.0f;
        return false;
    }
    r_p = fp16_bits_to_f32(rh);
    pb64_load_centroid4(e, lane, c0, c1, c2, c3);
    const bool c_bad = !pb64_is_finite(c0) || !pb64_is_finite(c1) ||
                       !pb64_is_finite(c2) || !pb64_is_finite(c3) ||
                       !pb64_is_finite(r_p) || r_p < 0.0f;
    if (pb64_ballot_w32(c_bad ? 1 : 0) != 0u) {
        is_vaulted = true;
        r_p = pb64_pos_inf();
        c_norm_up = 0.0f;
        max_k_norm = pb64_pos_inf();
        return false;
    }
    // FP16 coordinates satisfy |c_d| <= 65504, so sum(c_d^2) <= 5.49e11 << FLT_MAX.
    float c_sq = pb64_fma_rn(c0, c0,
                 pb64_fma_rn(c1, c1,
                 pb64_fma_rn(c2, c2, pb64_fmul_rn(c3, c3))));
    c_sq = pb64_allreduce_sum_w32(c_sq);
    c_norm_up = (c_sq == 0.0f) ? 0.0f :
        pb64_f32_next_up_nonneg(pb64_fmul_rn(
            pb64_fsqrt_rn(pb64_fadd_rn(c_sq, kSubFloor128)),
            pb64_fadd_rn(1.0f, kRadiusRelSlack)));
    max_k_norm = pb64_f32_next_up_nonneg(pb64_fadd_rn(c_norm_up, r_p));
    if (!pb64_is_finite(max_k_norm)) {
        is_vaulted = true;
        return false;
    }
    return true;
}

} // namespace

// ============================================================================
// Kernel 1: page_balsa64_build_kernel
// ----------------------------------------------------------------------------
// Rebuilds exact PageBalsa64Entry balls from INT4/FP8/F32 keys for both:
//   - incremental decode append (1 touched tail page)
//   - batch prefill build (all pages in [start_page, start_page + num_pages))
// Zero drift because each touched page is recomputed from its <= 64 exact keys.
// ============================================================================

__global__ __launch_bounds__(256)
void page_balsa64_build_kernel(
    const uint8_t* __restrict__ key_cache,
    int fmt_int,
    PageBalsa64Entry* __restrict__ pages,
    int max_pages,
    int host_seq_len,
    int start_page,
    int seq_add,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_early_stop)
{
    if (pb64_early_stopped(d_early_stop)) return;

    const int page_idx = start_page + static_cast<int>(blockIdx.x);
    if (page_idx < 0 || page_idx >= max_pages) return;

    const int eff_seq = (d_pos != nullptr) ? (*d_pos + seq_add) : host_seq_len;
    const int p_start = page_idx * kPageSize;
    if (eff_seq <= p_start) return;

    const int rem = eff_seq - p_start;
    const int count = (rem < kPageSize) ? rem : kPageSize;
    const KeyFormat fmt = static_cast<KeyFormat>(fmt_int);
    const size_t stride = key_row_bytes(fmt);
    const float inv_n = 1.0f / static_cast<float>(count);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;

    __shared__ float s_sum[8][kHeadDim];
    __shared__ float s_c16[kHeadDim];
    __shared__ float s_max_r[8];
    __shared__ int32_t s_bad[8];
    __shared__ int32_t s_vaulted;

    // Pass 1: accumulate centroid mean across <= 64 keys (8 warps, <= 8 keys/warp).
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int warp_bad = 0;
    for (int i = warp; i < count; i += 8) {
        const uint8_t* row = key_cache + static_cast<size_t>(p_start + i) * stride;
        float v0, v1, v2, v3;
        pb64_load_key4(row, fmt, lane, v0, v1, v2, v3);
        const bool bad = !pb64_is_finite(v0) || !pb64_is_finite(v1) ||
                         !pb64_is_finite(v2) || !pb64_is_finite(v3);
        if (pb64_ballot_w32(bad ? 1 : 0) != 0u) {
            warp_bad = 1;
        } else {
            acc0 = pb64_fma_rn(v0, inv_n, acc0);
            acc1 = pb64_fma_rn(v1, inv_n, acc1);
            acc2 = pb64_fma_rn(v2, inv_n, acc2);
            acc3 = pb64_fma_rn(v3, inv_n, acc3);
        }
    }
    s_sum[warp][d0 + 0] = acc0;
    s_sum[warp][d0 + 1] = acc1;
    s_sum[warp][d0 + 2] = acc2;
    s_sum[warp][d0 + 3] = acc3;
    if (lane == 0) s_bad[warp] = warp_bad;
    __syncthreads();

    // Warp 0 finalizes FP16 centroid and checks finiteness.
    if (warp == 0) {
        int any_bad = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) any_bad |= s_bad[w];

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (!any_bad) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                c0 = pb64_fadd_rn(c0, s_sum[w][d0 + 0]);
                c1 = pb64_fadd_rn(c1, s_sum[w][d0 + 1]);
                c2 = pb64_fadd_rn(c2, s_sum[w][d0 + 2]);
                c3 = pb64_fadd_rn(c3, s_sum[w][d0 + 3]);
            }
        }
        const uint16_t h0 = f32_to_fp16_rn_bits(c0);
        const uint16_t h1 = f32_to_fp16_rn_bits(c1);
        const uint16_t h2 = f32_to_fp16_rn_bits(c2);
        const uint16_t h3 = f32_to_fp16_rn_bits(c3);
        const float cf0 = fp16_bits_to_f32(h0);
        const float cf1 = fp16_bits_to_f32(h1);
        const float cf2 = fp16_bits_to_f32(h2);
        const float cf3 = fp16_bits_to_f32(h3);

        const bool c_bad = !pb64_is_finite(c0) || !pb64_is_finite(c1) ||
                           !pb64_is_finite(c2) || !pb64_is_finite(c3) ||
                           !pb64_is_finite(cf0) || !pb64_is_finite(cf1) ||
                           !pb64_is_finite(cf2) || !pb64_is_finite(cf3);
        if (pb64_ballot_w32(c_bad ? 1 : 0) != 0u) {
            any_bad = 1;
        }
        uint16_t hp[4] = {h0, h1, h2, h3};
        pb64_memcpy(pages[page_idx].centroid_f16 + d0, hp, 4u * sizeof(uint16_t));
        s_c16[d0 + 0] = cf0;
        s_c16[d0 + 1] = cf1;
        s_c16[d0 + 2] = cf2;
        s_c16[d0 + 3] = cf3;
        if (lane == 0) s_vaulted = any_bad;
    }
    __syncthreads();

    // Pass 2: compute exact outward radius max_t ||k_t - c_f16||_2^up across <= 64 keys.
    const bool vaulted_p1 = (s_vaulted != 0);
    float w_max_r = 0.0f;
    if (!vaulted_p1) {
        const float cf0 = s_c16[d0 + 0];
        const float cf1 = s_c16[d0 + 1];
        const float cf2 = s_c16[d0 + 2];
        const float cf3 = s_c16[d0 + 3];
        for (int i = warp; i < count; i += 8) {
            const uint8_t* row = key_cache + static_cast<size_t>(p_start + i) * stride;
            float v0, v1, v2, v3;
            pb64_load_key4(row, fmt, lane, v0, v1, v2, v3);
            const float r = pb64_norm_upper_w32(
                pb64_fsub_rn(v0, cf0),
                pb64_fsub_rn(v1, cf1),
                pb64_fsub_rn(v2, cf2),
                pb64_fsub_rn(v3, cf3));
            if (r > w_max_r) w_max_r = r;
        }
    }
    if (lane == 0) s_max_r[warp] = w_max_r;
    __syncthreads();

    if (tid == 0) {
        bool vaulted = vaulted_p1;
        float max_r = 0.0f;
        if (!vaulted) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_max_r[w] > max_r) max_r = s_max_r[w];
            }
        }
        uint16_t rh = kFp16PosInfBits;
        if (!vaulted && pb64_is_finite(max_r) && max_r <= kFp16MaxFinite) {
            rh = f32_to_fp16_ceil(max_r);
            if (rh == kFp16PosInfBits) vaulted = true;
        } else {
            vaulted = true;
        }
        pages[page_idx].radius_f16 = rh;
        pages[page_idx].flags_and_count = page_balsa64_pack_meta(count, vaulted);
    }
}

// ============================================================================
// Kernel 2: page_balsa64_prune_decode_kernel
// ----------------------------------------------------------------------------
// Evaluates certified 0-FN U_page union across M in {1..11} verify tokens.
// Queries live in LDS (22 KiB max @ M=11) -> tiny VGPR footprint, 0 spills!
// 1 warp processes 1 page at a time; grid-stride handles up to 4M+ (65536+ pages).
// ============================================================================

__global__ __launch_bounds__(256)
void page_balsa64_prune_decode_kernel(
    const PageBalsa64Entry* __restrict__ pages,
    const float* __restrict__ d_q,
    const float* __restrict__ d_w_scaled,
    const float* __restrict__ d_tau_init,
    const int32_t* __restrict__ d_tau_active,
    int32_t* __restrict__ d_surviving_pages,
    int32_t* __restrict__ d_surviving_count,
    int32_t* __restrict__ d_overflow_flag,
    int M,
    int max_pages,
    int host_past_len,
    int topk,
    int max_surviving_pages,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_early_stop)
{
    if (pb64_early_stopped(d_early_stop)) return;
    if (M <= 0 || M > kMaxVerifyM || max_pages <= 0) return;

    const int eff_past = (d_pos != nullptr) ? *d_pos : host_past_len;
    const int max_seq_len = eff_past + M;
    if (max_seq_len <= 0) return;
    const int active_pages_raw = ((max_seq_len - 1) / kPageSize) + 1;
    const int num_pages = (active_pages_raw < max_pages) ? active_pages_raw : max_pages;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;

    __shared__ float   s_q[kMaxVerifyM][kHeads][kHeadDim];
    __shared__ float   s_qnorm[kMaxVerifyM][kHeads];
    __shared__ float   s_w[kMaxVerifyM][kHeads];
    __shared__ float   s_tau[kMaxVerifyM];
    __shared__ int32_t s_m_mode[kMaxVerifyM]; // 0=normal_tau, 1=keep_all_causal, 2=q_vaulted
    // Model #3 Theorem 1.4 Joint-Head Active-Set metadata (~1.4 KiB total LDS @ M=11, 0 B VRAM).
    __shared__ float   s_jnorm[kMaxVerifyM][kMaxJointCombos];
    __shared__ float   s_jabs[kMaxVerifyM][kMaxJointCombos];
    __shared__ float   s_jcsum[kMaxVerifyM][kMaxJointCombos];
    __shared__ uint8_t s_jsmask[kMaxVerifyM][kMaxJointCombos];
    __shared__ uint8_t s_jcode[kMaxVerifyM][kMaxJointCombos];
    __shared__ uint8_t s_jpos[kMaxVerifyM];
    __shared__ uint8_t s_jneg[kMaxVerifyM];
    __shared__ uint8_t s_jvalid[kMaxVerifyM];
    __shared__ int32_t s_jcount[kMaxVerifyM];

    // Cooperatively load queries [M * 4 * 128] and weights/thresholds into LDS.
    const int tot_q = M * kHeads * kHeadDim;
    for (int i = tid; i < tot_q; i += kBlockThreads) {
        const int m = i / (kHeads * kHeadDim);
        const int rem = i - m * (kHeads * kHeadDim);
        const int h = rem >> 7;
        const int d = rem & 127;
        s_q[m][h][d] = d_q[i];
    }
    if (tid < M * kHeads) {
        const int m = tid >> 2;
        const int h = tid & 3;
        s_w[m][h] = d_w_scaled[tid];
    }
    if (tid < M) {
        const int seq_len_m = eff_past + tid + 1;
        const float tm = d_tau_init[tid];
        const int act = d_tau_active[tid];
        s_tau[tid] = tm;
        s_jvalid[tid] = 0u;
        s_jcount[tid] = 0;
        if (seq_len_m <= topk || act == 0 || pb64_is_nan(tm) || tm <= pb64_neg_flt_max()) {
            s_m_mode[tid] = 1; // keep all causally visible pages
        } else {
            s_m_mode[tid] = 0;
        }
    }
    __syncthreads();

    // Precompute upper-bounded ||q_{m,h}||_2^up in Wave32 (8 warps share M*4 vectors).
    const int tot_vecs = M * kHeads;
    for (int v = warp; v < tot_vecs; v += 8) {
        const int m = v >> 2;
        const int h = v & 3;
        const float qn = pb64_norm_upper_w32(
            s_q[m][h][d0 + 0], s_q[m][h][d0 + 1], s_q[m][h][d0 + 2], s_q[m][h][d0 + 3]);
        if (lane == 0) {
            s_qnorm[m][h] = qn;
        }
    }
    __syncthreads();
    if (tid < M) {
        bool non_finite = false;
        uint8_t pmask = 0u, nmask = 0u;
        #pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float wh = s_w[tid][h];
            if (!pb64_is_finite(s_qnorm[tid][h]) || !pb64_is_finite(wh)) {
                non_finite = true;
            } else if (wh > 0.0f) {
                pmask = static_cast<uint8_t>(pmask | static_cast<uint8_t>(1u << h));
            } else if (wh < 0.0f) {
                nmask = static_cast<uint8_t>(nmask | static_cast<uint8_t>(1u << h));
            }
        }
        s_jpos[tid] = pmask;
        s_jneg[tid] = nmask;
        if (non_finite) {
            s_m_mode[tid] = 2; // non-finite q or w => keep all causal pages for safety
        } else if (s_m_mode[tid] == 0) {
            int jcnt = 0;
            build_joint_head_combo_patterns_h4(pmask, nmask, s_w[tid], s_jsmask[tid], s_jcode[tid], &jcnt);
            s_jcount[tid] = jcnt;
            s_jvalid[tid] = 1u;
        }
    }
    __syncthreads();

    // Precompute <= 12 joint-head combo norms ONCE per active query m in Wave32.
    for (int m = warp; m < M; m += 8) {
        if (s_jvalid[m] == 0u) continue;
        const int jcnt = s_jcount[m];
        const float q00 = s_q[m][0][d0 + 0], q01 = s_q[m][0][d0 + 1], q02 = s_q[m][0][d0 + 2], q03 = s_q[m][0][d0 + 3];
        const float q10 = s_q[m][1][d0 + 0], q11 = s_q[m][1][d0 + 1], q12 = s_q[m][1][d0 + 2], q13 = s_q[m][1][d0 + 3];
        const float q20 = s_q[m][2][d0 + 0], q21 = s_q[m][2][d0 + 1], q22 = s_q[m][2][d0 + 2], q23 = s_q[m][2][d0 + 3];
        const float q30 = s_q[m][3][d0 + 0], q31 = s_q[m][3][d0 + 1], q32 = s_q[m][3][d0 + 2], q33 = s_q[m][3][d0 + 3];
        const float w0 = s_w[m][0], w1 = s_w[m][1], w2 = s_w[m][2], w3 = s_w[m][3];
        const float n0 = s_qnorm[m][0], n1 = s_qnorm[m][1], n2 = s_qnorm[m][2], n3 = s_qnorm[m][3];
        bool all_ok = true;
        for (int j = 0; j < jcnt; ++j) {
            const uint8_t lc = s_jcode[m][j];
            const float c0 = pb64_coeff_from_lcode(lc, 0, w0);
            const float c1 = pb64_coeff_from_lcode(lc, 1, w1);
            const float c2 = pb64_coeff_from_lcode(lc, 2, w2);
            const float c3 = pb64_coeff_from_lcode(lc, 3, w3);
            const float e0 = pb64_fma_rn(c3, q30, pb64_fma_rn(c2, q20, pb64_fma_rn(c1, q10, pb64_fmul_rn(c0, q00))));
            const float e1 = pb64_fma_rn(c3, q31, pb64_fma_rn(c2, q21, pb64_fma_rn(c1, q11, pb64_fmul_rn(c0, q01))));
            const float e2 = pb64_fma_rn(c3, q32, pb64_fma_rn(c2, q22, pb64_fma_rn(c1, q12, pb64_fmul_rn(c0, q02))));
            const float e3 = pb64_fma_rn(c3, q33, pb64_fma_rn(c2, q23, pb64_fma_rn(c1, q13, pb64_fmul_rn(c0, q03))));
            const float n_hat = pb64_norm_upper_w32(e0, e1, e2, e3);
            if (lane == 0) {
                const float ac0 = pb64_abs_f32(c0), ac1 = pb64_abs_f32(c1), ac2 = pb64_abs_f32(c2), ac3 = pb64_abs_f32(c3);
                float abs_c = pb64_f32_next_up_nonneg(pb64_fadd_rn(ac0, ac1));
                abs_c = pb64_f32_next_up_nonneg(pb64_fadd_rn(abs_c, ac2));
                abs_c = pb64_f32_next_up_nonneg(pb64_fadd_rn(abs_c, ac3));
                float abs_qn = pb64_f32_next_up_nonneg(pb64_fmul_rn(ac0, n0));
                abs_qn = pb64_f32_next_up_nonneg(pb64_fadd_rn(abs_qn, pb64_f32_next_up_nonneg(pb64_fmul_rn(ac1, n1))));
                abs_qn = pb64_f32_next_up_nonneg(pb64_fadd_rn(abs_qn, pb64_f32_next_up_nonneg(pb64_fmul_rn(ac2, n2))));
                abs_qn = pb64_f32_next_up_nonneg(pb64_fadd_rn(abs_qn, pb64_f32_next_up_nonneg(pb64_fmul_rn(ac3, n3))));
                const float q_err = pb64_f32_next_up_nonneg(pb64_fadd_rn(
                    pb64_fmul_rn(kJointQErrFactor, abs_qn),
                    pb64_fmul_rn(pb64_fmax(1.0f, abs_c), kSubFloor128)));
                const float n_up = pb64_f32_next_up_nonneg(pb64_fadd_rn(n_hat, q_err));
                if (!pb64_is_finite(n_up) || !pb64_is_finite(abs_qn) || !pb64_is_finite(abs_c)) {
                    all_ok = false;
                }
                s_jnorm[m][j] = n_up;
                s_jabs[m][j] = abs_qn;
                s_jcsum[m][j] = abs_c;
            }
        }
        if (lane == 0 && !all_ok) {
            s_jvalid[m] = 0u;
        }
    }
    __syncthreads();

    const int step = static_cast<int>(gridDim.x) * 8;
    const float h_err_factor = head_sum_err_factor(kHeads);
    const int tail_start_page = (eff_past > 0) ? (eff_past >> 6) : 0;

    for (int p = static_cast<int>(blockIdx.x) * 8 + warp; p < num_pages; p += step) {
        const bool mutable_tail = (p >= tail_start_page);
        int survive = 0;

        if (mutable_tail) {
            // P0 guarantee: pages this step may have written or appended into MUST survive
            // regardless of stale/empty page metadata or warm-start threshold.
            survive = 1;
        } else {
            const PageBalsa64Entry& entry = pages[p];
            float c0, c1, c2, c3, r_p, c_norm_up, max_k_norm;
            bool is_vaulted = false;
            int count = 0;
            const bool valid_ball = pb64_load_and_check_page_w32(
                entry, lane, c0, c1, c2, c3, r_p, c_norm_up, max_k_norm, is_vaulted, count);

            const int p_first_tok = p * kPageSize;

            if (!valid_ball) {
                // Empty page (count == 0 && !vaulted) never survives; vaulted page ALWAYS survives.
                survive = is_vaulted ? 1 : 0;
            } else {
            for (int m = 0; m < M; ++m) {
                const int seq_len_m = eff_past + m + 1;
                if (p_first_tok >= seq_len_m) continue; // not causally visible to row m

                const int mode = s_m_mode[m];
                if (mode != 0) {
                    survive = 1;
                    break;
                }

                // Compute 4 head dot products z_h = q_{m,h} . c_f16 across Wave32.
                float z0 = pb64_fma_rn(s_q[m][0][d0 + 0], c0,
                           pb64_fma_rn(s_q[m][0][d0 + 1], c1,
                           pb64_fma_rn(s_q[m][0][d0 + 2], c2,
                                       pb64_fmul_rn(s_q[m][0][d0 + 3], c3))));
                float z1 = pb64_fma_rn(s_q[m][1][d0 + 0], c0,
                           pb64_fma_rn(s_q[m][1][d0 + 1], c1,
                           pb64_fma_rn(s_q[m][1][d0 + 2], c2,
                                       pb64_fmul_rn(s_q[m][1][d0 + 3], c3))));
                float z2 = pb64_fma_rn(s_q[m][2][d0 + 0], c0,
                           pb64_fma_rn(s_q[m][2][d0 + 1], c1,
                           pb64_fma_rn(s_q[m][2][d0 + 2], c2,
                                       pb64_fmul_rn(s_q[m][2][d0 + 3], c3))));
                float z3 = pb64_fma_rn(s_q[m][3][d0 + 0], c0,
                           pb64_fma_rn(s_q[m][3][d0 + 1], c1,
                           pb64_fma_rn(s_q[m][3][d0 + 2], c2,
                                       pb64_fmul_rn(s_q[m][3][d0 + 3], c3))));
                z0 = pb64_allreduce_sum_w32(z0);
                z1 = pb64_allreduce_sum_w32(z1);
                z2 = pb64_allreduce_sum_w32(z2);
                z3 = pb64_allreduce_sum_w32(z3);

                int row_keep = 0;
                if (lane == 0) {
                    const float z[4] = {z0, z1, z2, z3};
                    float acc_hi = 0.0f;
                    float abs_sum_hi = 0.0f;
                    bool ok = true;
#pragma unroll
                    for (int h = 0; h < kHeads; ++h) {
                        const float wh = s_w[m][h];
                        if (wh == 0.0f) continue;
                        const float qn = s_qnorm[m][h];
                        const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(qn, r_p));
                        const float e_fp = pb64_f32_next_up_nonneg(pb64_fadd_rn(
                            pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(qn, max_k_norm)),
                            kSubFloor256));
                        const float e_h = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_rad, e_fp));
                        if (!add_signed_relu_head_bound(z[h], e_h, wh, wh, &acc_hi, &abs_sum_hi)) {
                            ok = false;
                            break;
                        }
                    }
                    float u_page = pb64_pos_inf();
                    if (ok) {
                        if (abs_sum_hi == 0.0f) {
                            u_page = 0.0f;
                        } else {
                            const float h_err = pb64_f32_next_up_nonneg(
                                pb64_fmul_rn(h_err_factor, abs_sum_hi));
                            const float tot = pb64_f32_next_up(pb64_fadd_rn(acc_hi, h_err));
                            u_page = pb64_is_finite(tot) ? tot : pb64_pos_inf();
                        }
                    }
                    // Model #3 Theorem 1.4: tighten via min(bound_sep, bound_joint) when valid.
                    if (pb64_is_finite(u_page) && s_jvalid[m] != 0u) {
                        const uint8_t pmask = s_jpos[m];
                        const uint8_t nmask = s_jneg[m];
                        float u_joint = pb64_pos_inf();
                        if (pmask == 0u) {
                            u_joint = 0.0f;
                        } else {
                            // 0-scratch scalar active-subset scan over s subseteq H+ (1..15).
                            // s == 0: sum_{h in H-} w_h ReLU(z_h - e_h) <= 0.
                            float acc_neg = 0.0f, abs_neg = 0.0f;
                            bool neg_ok = true;
                            #pragma unroll
                            for (int h = 0; h < kHeads; ++h) {
                                if ((nmask & static_cast<uint8_t>(1u << h)) == 0u) continue;
                                const float qn = s_qnorm[m][h];
                                const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(qn, r_p));
                                const float e_fp = pb64_f32_next_up_nonneg(pb64_fadd_rn(
                                    pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(qn, max_k_norm)),
                                    kSubFloor256));
                                const float e_h = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_rad, e_fp));
                                if (!add_signed_relu_head_bound(z[h], e_h, s_w[m][h], s_w[m][h], &acc_neg, &abs_neg)) {
                                    neg_ok = false;
                                    break;
                                }
                            }
                            float best_max = 0.0f;
                            if (neg_ok) {
                                const float h_err = pb64_f32_next_up_nonneg(pb64_fmul_rn(h_err_factor, abs_neg));
                                const float tot = pb64_f32_next_up(pb64_fadd_rn(acc_neg, h_err));
                                best_max = (!pb64_is_finite(tot) || tot > 0.0f) ? 0.0f : tot;
                            }
                            const int jcnt = s_jcount[m];
                            bool j_ok = true;
                            for (uint8_t sm = 1u; sm < 16u; ++sm) {
                                if ((sm & pmask) != sm) continue;
                                float u_cur = pb64_pos_inf();
                                // Singletons |s| == 1 seed exact per-head bound (lambda == 0).
                                if ((sm & static_cast<uint8_t>(sm - 1u)) == 0u) {
                                    const int sh = (sm == 1u) ? 0 : ((sm == 2u) ? 1 : ((sm == 4u) ? 2 : 3));
                                    const float qn = s_qnorm[m][sh];
                                    const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(qn, r_p));
                                    const float e_fp = pb64_f32_next_up_nonneg(pb64_fadd_rn(
                                        pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(qn, max_k_norm)),
                                        kSubFloor256));
                                    const float e_h = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_rad, e_fp));
                                    float acc_s = 0.0f, abs_s = 0.0f;
                                    if (add_signed_relu_head_bound(z[sh], e_h, s_w[m][sh], s_w[m][sh], &acc_s, &abs_s)) {
                                        const float h_err = pb64_f32_next_up_nonneg(pb64_fmul_rn(h_err_factor, abs_s));
                                        const float tot = pb64_f32_next_up(pb64_fadd_rn(acc_s, h_err));
                                        if (pb64_is_finite(tot)) u_cur = tot;
                                    }
                                }
                                // Refine with precomputed joint-head combos matching sm (zero extra dots).
                                for (int j = 0; j < jcnt; ++j) {
                                    if (s_jsmask[m][j] != sm) continue;
                                    const uint8_t lc = s_jcode[m][j];
                                    float z_eff = 0.0f, z_abs = 0.0f;
                                    #pragma unroll
                                    for (int h = 0; h < kHeads; ++h) {
                                        const float ch = pb64_coeff_from_lcode(lc, h, s_w[m][h]);
                                        if (ch == 0.0f) continue;
                                        z_eff = pb64_fma_rn(ch, z[h], z_eff);
                                        z_abs = pb64_fma_rn(pb64_abs_f32(ch), pb64_abs_f32(z[h]), z_abs);
                                    }
                                    if (!pb64_is_finite(z_eff) || !pb64_is_finite(z_abs)) continue;
                                    const float e_rad = pb64_f32_next_up_nonneg(pb64_fmul_rn(s_jnorm[m][j], r_p));
                                    const float e_dot = pb64_f32_next_up_nonneg(pb64_fma_rn(
                                        kDotFpErrFactor128, pb64_fmul_rn(s_jabs[m][j], max_k_norm),
                                        pb64_fmul_rn(pb64_fmax(1.0f, s_jcsum[m][j]), kSubFloor256)));
                                    const float e_comb = pb64_f32_next_up_nonneg(pb64_fmul_rn(h_err_factor, z_abs));
                                    const float e_tot = pb64_f32_next_up_nonneg(pb64_fadd_rn(e_dot, e_comb));
                                    const float ub_j = pb64_f32_next_up(
                                        pb64_fadd_rn(pb64_f32_next_up(pb64_fadd_rn(z_eff, e_rad)), e_tot));
                                    if (pb64_is_finite(ub_j) && ub_j < u_cur) {
                                        u_cur = ub_j;
                                    }
                                }
                                if (!pb64_is_finite(u_cur)) { j_ok = false; break; }
                                if (u_cur > best_max) best_max = u_cur;
                            }
                            if (j_ok) u_joint = best_max;
                        }
                        if (u_joint < u_page) u_page = u_joint;
                    }
                    if (!pb64_is_finite(u_page) || u_page >= s_tau[m]) {
                        row_keep = 1;
                    }
                }
                row_keep = pb64_shfl_i32_w32(row_keep, 0);
                if (row_keep != 0) {
                    survive = 1;
                    break;
                }
            }
            }
        }

        if (survive != 0 && lane == 0) {
            const int slot = atomicAdd(d_surviving_count, 1);
            if (slot < max_surviving_pages) {
                d_surviving_pages[slot] = p;
            } else {
                atomicExch(d_overflow_flag, 1);
            }
        }
    }
}

// ============================================================================
// Kernel 3: page_balsa64_prune_prefill_kernel
// ----------------------------------------------------------------------------
// Dual-Page-BALSA (Q_chunk x K_page) certified pruning for sub-quadratic 1M-4M
// prefill. Grid: (k_tiles, num_q_chunks), Block: 256 (8 warps, 1 warp/K-page).
// ============================================================================

__global__ __launch_bounds__(256)
void page_balsa64_prune_prefill_kernel(
    const PageBalsa64Entry* __restrict__ pages,
    const DualPageBalsaQueryEnvelope* __restrict__ q_envelopes,
    int32_t* __restrict__ d_surviving_pages,
    int32_t* __restrict__ d_surviving_counts,
    int32_t* __restrict__ d_overflow_flags,
    int num_q_chunks,
    int max_pages,
    int host_total_seq,
    int max_surviving_per_chunk,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_early_stop)
{
    if (pb64_early_stopped(d_early_stop)) return;

    const int q_idx = static_cast<int>(blockIdx.y);
    if (q_idx < 0 || q_idx >= num_q_chunks || max_pages <= 0) return;

    const int eff_total_seq = (d_pos != nullptr) ? *d_pos : host_total_seq;
    const DualPageBalsaQueryEnvelope& env = q_envelopes[q_idx];
    const int causal_end = (env.causal_end_pos < eff_total_seq) ? env.causal_end_pos : eff_total_seq;
    if (causal_end <= 0) return;

    const int causal_pages_raw = ((causal_end - 1) / kPageSize) + 1;
    const int num_pages = (causal_pages_raw < max_pages) ? causal_pages_raw : max_pages;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;

    __shared__ float s_cq[kHeads][kHeadDim];
    __shared__ float s_rq[kHeads];
    __shared__ float s_nq[kHeads];
    __shared__ float s_wmin[kHeads];
    __shared__ float s_wmax[kHeads];
    __shared__ float s_tau_min;
    __shared__ int32_t s_env_mode; // 0=prune, 1=keep_all_causal
    __shared__ int32_t s_nh;

    // Load 2 KiB query centroid + metadata into LDS once per CTA.
    for (int i = tid; i < kHeads * kHeadDim; i += kBlockThreads) {
        const int h = i >> 7;
        const int d = i & 127;
        s_cq[h][d] = env.centroid_q[h][d];
    }
    if (tid < kHeads) {
        s_rq[tid] = env.radius_q[tid];
        s_nq[tid] = env.max_q_norm[tid];
        s_wmin[tid] = env.w_min[tid];
        s_wmax[tid] = env.w_max[tid];
    }
    if (tid == 0) {
        const int nh = env.n_heads;
        s_nh = nh;
        s_tau_min = env.tau_min;
        const bool keep_all = (env.q_vaulted != 0) || (env.active == 0) ||
                              (nh <= 0) || (nh > kHeads) ||
                              pb64_is_nan(env.tau_min) ||
                              (!pb64_is_finite(env.tau_min) && env.tau_min < 0.0f);
        s_env_mode = keep_all ? 1 : 0;
    }
    __syncthreads();

    const int env_mode = s_env_mode;
    const int nh = s_nh;
    const float tau_min = s_tau_min;
    const float h_err_factor = head_sum_err_factor(nh);
    const int step = static_cast<int>(gridDim.x) * 8;
    int32_t* out_pages = d_surviving_pages +
                         static_cast<size_t>(q_idx) * static_cast<size_t>(max_surviving_per_chunk);
    int32_t* out_count = d_surviving_counts + q_idx;
    int32_t* out_ovf = d_overflow_flags + q_idx;

    for (int p = static_cast<int>(blockIdx.x) * 8 + warp; p < num_pages; p += step) {
        const PageBalsa64Entry& entry = pages[p];
        float c0, c1, c2, c3, r_p, c_norm_up, max_k_norm;
        bool is_vaulted = false;
        int count = 0;
        const bool valid_ball = pb64_load_and_check_page_w32(
            entry, lane, c0, c1, c2, c3, r_p, c_norm_up, max_k_norm, is_vaulted, count);

        int survive = 0;
        if (!valid_ball) {
            survive = is_vaulted ? 1 : 0;
        } else if (env_mode != 0) {
            survive = 1;
        } else {
            float z[kHeads] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < nh; ++h) {
                float dot = pb64_fma_rn(s_cq[h][d0 + 0], c0,
                            pb64_fma_rn(s_cq[h][d0 + 1], c1,
                            pb64_fma_rn(s_cq[h][d0 + 2], c2,
                                        pb64_fmul_rn(s_cq[h][d0 + 3], c3))));
                z[h] = pb64_allreduce_sum_w32(dot);
            }
            if (lane == 0) {
                float acc_hi = 0.0f;
                float abs_sum_hi = 0.0f;
                bool ok = true;
                for (int h = 0; h < nh; ++h) {
                    const float w_lo = s_wmin[h];
                    const float w_hi = s_wmax[h];
                    const float r_q = s_rq[h];
                    const float n_q = s_nq[h];
                    if (!pb64_is_finite(w_lo) || !pb64_is_finite(w_hi) ||
                        !pb64_is_finite(r_q) || !pb64_is_finite(n_q) ||
                        r_q < 0.0f || n_q < 0.0f || w_lo > w_hi) {
                        ok = false;
                        break;
                    }
                    if (w_lo == 0.0f && w_hi == 0.0f) continue;
                    const float e_kr = pb64_f32_next_up_nonneg(pb64_fmul_rn(n_q, r_p));
                    const float e_qr = pb64_f32_next_up_nonneg(pb64_fmul_rn(r_q, c_norm_up));
                    const float e_fp = pb64_f32_next_up_nonneg(pb64_fadd_rn(
                        pb64_fmul_rn(kDotFpErrFactor128, pb64_fmul_rn(n_q, max_k_norm)),
                        kSubFloor256));
                    const float e_h = pb64_f32_next_up_nonneg(
                        pb64_fadd_rn(pb64_fadd_rn(e_kr, e_qr), e_fp));
                    if (!add_signed_relu_head_bound(z[h], e_h, w_lo, w_hi, &acc_hi, &abs_sum_hi)) {
                        ok = false;
                        break;
                    }
                }
                float u_dual = pb64_pos_inf();
                if (ok) {
                    if (abs_sum_hi == 0.0f) {
                        u_dual = 0.0f;
                    } else {
                        const float h_err = pb64_f32_next_up_nonneg(
                            pb64_fmul_rn(h_err_factor, abs_sum_hi));
                        const float tot = pb64_f32_next_up(pb64_fadd_rn(acc_hi, h_err));
                        u_dual = pb64_is_finite(tot) ? tot : pb64_pos_inf();
                    }
                }
                if (!pb64_is_finite(u_dual) || u_dual >= tau_min) {
                    survive = 1;
                }
            }
        }

        if (survive != 0 && lane == 0) {
            const int slot = atomicAdd(out_count, 1);
            if (slot < max_surviving_per_chunk) {
                out_pages[slot] = p;
            } else {
                atomicExch(out_ovf, 1);
            }
        }
    }
}

// ============================================================================
// Kernel 4a/4b: Stage-2 Active-Page Indexer Scorer (Wave32, Zero Spills)
// ----------------------------------------------------------------------------
// Consumes d_active_pages[0..*d_active_count-1] and *d_overflow_flag.
// - Sparse path (overflow == 0 && 0 < active_count <= max_active_pages):
//   fills causal score slots with -FLT_MAX and writes exact Core v6 scores ONLY
//   for tokens in surviving pages (single key load shared across all M <= 11!).
// - Fallback path (overflow != 0 || active_count <= 0 || null flags):
//   scores ALL causal tokens [0, min(eff_past + m + 1, score_stride)) -> 0-FN!
// ============================================================================

__global__ __launch_bounds__(256)
void pb64_fill_neg_flt_max_kernel(
    const int32_t* __restrict__ d_active_pages,
    const int32_t* __restrict__ d_active_count,
    const int32_t* __restrict__ d_overflow_flag,
    int max_active_pages,
    float* __restrict__ d_scores_out,
    size_t score_stride,
    int host_past_len,
    int M,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_early_stop)
{
    if (pb64_early_stopped(d_early_stop)) return;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const bool have_flags = (d_active_pages != nullptr && d_active_count != nullptr &&
                             d_overflow_flag != nullptr);
    const bool do_sparse = have_flags && (*d_overflow_flag == 0) &&
                           (*d_active_count > 0) && (*d_active_count <= max_active_pages);
    if (!do_sparse) return; // Fallback kernel overwrites every causal token directly.

    const int eff_past = (d_pos != nullptr) ? *d_pos : host_past_len;
    const int seq_len_m = eff_past + m + 1;
    if (seq_len_m <= 0) return;
    const int lim = (static_cast<size_t>(seq_len_m) < score_stride)
        ? seq_len_m : static_cast<int>(score_stride);

    float* dst = d_scores_out + static_cast<size_t>(m) * score_stride;
    const float neg_max = pb64_neg_flt_max();
    const int step = static_cast<int>(gridDim.x) * kBlockThreads;
    for (int t = static_cast<int>(blockIdx.x) * kBlockThreads + static_cast<int>(threadIdx.x);
         t < lim; t += step) {
        dst[t] = neg_max;
    }
}

template <int FMT_INT>
__global__ __launch_bounds__(256)
void pb64_score_active_pages_h4_kernel(
    const float* __restrict__ d_iq,
    const float* __restrict__ d_iw_scaled,
    const uint8_t* __restrict__ d_idx_k_cache,
    const int32_t* __restrict__ d_active_pages,
    const int32_t* __restrict__ d_active_count,
    const int32_t* __restrict__ d_overflow_flag,
    int max_active_pages,
    int max_pages,
    float* __restrict__ d_scores_out,
    size_t score_stride,
    int host_past_len,
    int M,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_early_stop)
{
    if (pb64_early_stopped(d_early_stop)) return;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(&g_pb64_stage2_launches_dev, 1ULL);
    }
#endif
    if (M <= 0 || M > kMaxVerifyM || score_stride == 0u) return;

    const int eff_past = (d_pos != nullptr) ? *d_pos : host_past_len;
    const int max_seq_len = eff_past + M;
    if (max_seq_len <= 0) return;

    const bool have_flags = (d_active_pages != nullptr && d_active_count != nullptr &&
                             d_overflow_flag != nullptr);
    const int act_cnt = have_flags ? *d_active_count : 0;
    const bool do_sparse = have_flags && (*d_overflow_flag == 0) &&
                           (act_cnt > 0) && (act_cnt <= max_active_pages);
    const int total_work = do_sparse ? (act_cnt * kPageSize) : max_seq_len;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;

    __shared__ float s_q[kMaxVerifyM][kHeads][kHeadDim];
    __shared__ float s_w[kMaxVerifyM][kHeads];

    const int tot_q = M * kHeads * kHeadDim;
    for (int i = tid; i < tot_q; i += kBlockThreads) {
        const int m = i / (kHeads * kHeadDim);
        const int rem = i - m * (kHeads * kHeadDim);
        s_q[m][rem >> 7][rem & 127] = d_iq[i];
    }
    if (tid < M * kHeads) {
        s_w[tid >> 2][tid & 3] = d_iw_scaled[tid];
    }
    __syncthreads();

    constexpr KeyFormat FMT = static_cast<KeyFormat>(FMT_INT);
    constexpr size_t ROW_BYTES =
        (FMT_INT == static_cast<int>(KeyFormat::kF32)) ? kKeyRowBytesF32 :
        ((FMT_INT == static_cast<int>(KeyFormat::kFp8E4M3Fn)) ? kKeyRowBytesFp8 : kKeyRowBytesInt4);

    const int step = static_cast<int>(gridDim.x) * 8;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_work; idx += step) {
        int t = idx;
        if (do_sparse) {
            const int p = d_active_pages[idx >> 6];
            if (p < 0 || p >= max_pages) continue;
            t = p * kPageSize + (idx & 63);
        }
        if (t < 0 || t >= max_seq_len || static_cast<size_t>(t) >= score_stride) continue;

        const uint8_t* row = d_idx_k_cache + static_cast<size_t>(t) * ROW_BYTES;
        float k0, k1, k2, k3;
        pb64_load_key4(row, FMT, lane, k0, k1, k2, k3);

        for (int m = 0; m < M; ++m) {
            if (t >= eff_past + m + 1) continue;
            float z0 = pb64_fma_rn(s_q[m][0][d0 + 0], k0,
                       pb64_fma_rn(s_q[m][0][d0 + 1], k1,
                       pb64_fma_rn(s_q[m][0][d0 + 2], k2,
                                   pb64_fmul_rn(s_q[m][0][d0 + 3], k3))));
            float z1 = pb64_fma_rn(s_q[m][1][d0 + 0], k0,
                       pb64_fma_rn(s_q[m][1][d0 + 1], k1,
                       pb64_fma_rn(s_q[m][1][d0 + 2], k2,
                                   pb64_fmul_rn(s_q[m][1][d0 + 3], k3))));
            float z2 = pb64_fma_rn(s_q[m][2][d0 + 0], k0,
                       pb64_fma_rn(s_q[m][2][d0 + 1], k1,
                       pb64_fma_rn(s_q[m][2][d0 + 2], k2,
                                   pb64_fmul_rn(s_q[m][2][d0 + 3], k3))));
            float z3 = pb64_fma_rn(s_q[m][3][d0 + 0], k0,
                       pb64_fma_rn(s_q[m][3][d0 + 1], k1,
                       pb64_fma_rn(s_q[m][3][d0 + 2], k2,
                                   pb64_fmul_rn(s_q[m][3][d0 + 3], k3))));
            z0 = pb64_allreduce_sum_w32(z0);
            z1 = pb64_allreduce_sum_w32(z1);
            z2 = pb64_allreduce_sum_w32(z2);
            z3 = pb64_allreduce_sum_w32(z3);
            if (lane == 0) {
                float total = 0.0f;
                total = pb64_fma_rn(s_w[m][0], pb64_fmax(0.0f, z0), total);
                total = pb64_fma_rn(s_w[m][1], pb64_fmax(0.0f, z1), total);
                total = pb64_fma_rn(s_w[m][2], pb64_fmax(0.0f, z2), total);
                total = pb64_fma_rn(s_w[m][3], pb64_fmax(0.0f, z3), total);
                d_scores_out[static_cast<size_t>(m) * score_stride + static_cast<size_t>(t)] = total;
            }
        }
    }
}

template <int FMT_INT>
__global__ __launch_bounds__(256)
void pb64_score_active_pages_general_kernel(
    const float* __restrict__ d_iq,
    const float* __restrict__ d_iw_scaled,
    const uint8_t* __restrict__ d_idx_k_cache,
    const int32_t* __restrict__ d_active_pages,
    const int32_t* __restrict__ d_active_count,
    const int32_t* __restrict__ d_overflow_flag,
    int max_active_pages,
    int max_pages,
    float* __restrict__ d_scores_out,
    size_t score_stride,
    int host_past_len,
    int M,
    int idx_h,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_early_stop)
{
    if (pb64_early_stopped(d_early_stop)) return;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(&g_pb64_stage2_launches_dev, 1ULL);
    }
#endif
    if (M <= 0 || idx_h <= 0 || score_stride == 0u) return;

    const int eff_past = (d_pos != nullptr) ? *d_pos : host_past_len;
    const int max_seq_len = eff_past + M;
    if (max_seq_len <= 0) return;

    const bool have_flags = (d_active_pages != nullptr && d_active_count != nullptr &&
                             d_overflow_flag != nullptr);
    const int act_cnt = have_flags ? *d_active_count : 0;
    const bool do_sparse = have_flags && (*d_overflow_flag == 0) &&
                           (act_cnt > 0) && (act_cnt <= max_active_pages);
    const int total_work = do_sparse ? (act_cnt * kPageSize) : max_seq_len;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;

    constexpr KeyFormat FMT = static_cast<KeyFormat>(FMT_INT);
    constexpr size_t ROW_BYTES =
        (FMT_INT == static_cast<int>(KeyFormat::kF32)) ? kKeyRowBytesF32 :
        ((FMT_INT == static_cast<int>(KeyFormat::kFp8E4M3Fn)) ? kKeyRowBytesFp8 : kKeyRowBytesInt4);

    const int step = static_cast<int>(gridDim.x) * 8;
    for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_work; idx += step) {
        int t = idx;
        if (do_sparse) {
            const int p = d_active_pages[idx >> 6];
            if (p < 0 || p >= max_pages) continue;
            t = p * kPageSize + (idx & 63);
        }
        if (t < 0 || t >= max_seq_len || static_cast<size_t>(t) >= score_stride) continue;

        const uint8_t* row = d_idx_k_cache + static_cast<size_t>(t) * ROW_BYTES;
        float k0, k1, k2, k3;
        pb64_load_key4(row, FMT, lane, k0, k1, k2, k3);

        for (int m = 0; m < M; ++m) {
            if (t >= eff_past + m + 1) continue;
            const float* qm = d_iq + static_cast<size_t>(m) * static_cast<size_t>(idx_h) * kHeadDim;
            const float* wm = d_iw_scaled + static_cast<size_t>(m) * static_cast<size_t>(idx_h);
            float total = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                const float* qh = qm + static_cast<size_t>(h) * kHeadDim + d0;
                float dot = pb64_fma_rn(qh[0], k0,
                            pb64_fma_rn(qh[1], k1,
                            pb64_fma_rn(qh[2], k2,
                                        pb64_fmul_rn(qh[3], k3))));
                dot = pb64_allreduce_sum_w32(dot);
                if (lane == 0) {
                    total = pb64_fma_rn(wm[h], pb64_fmax(0.0f, dot), total);
                }
            }
            if (lane == 0) {
                d_scores_out[static_cast<size_t>(m) * score_stride + static_cast<size_t>(t)] = total;
            }
        }
    }
}

// ============================================================================
// Kernel 5: pb64_seed_warm_tau_from_prev_topk_kernel (Cross-Layer Warm-Start)
// ----------------------------------------------------------------------------
// Zero-sort O(K) min reduction over layer l-1's top-K indices with 4096-entry
// LDS uniqueness verification, causal bounds check, finiteness guard, and
// downward Higham guard kWarmStartRelGuard. 100% HIP-graph-safe (d_past_len).
// ============================================================================

template <int FMT_INT>
__global__ __launch_bounds__(256)
void pb64_seed_warm_tau_from_prev_topk_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_w_scaled,
    const uint8_t* __restrict__ d_idx_k_cache,
    const int32_t* __restrict__ d_prev_topk_idx,
    const int32_t* __restrict__ d_prev_counts,
    int host_past_len,
    const int32_t* __restrict__ d_past_len,
    int M,
    int topk,
    int n_heads,
    float* __restrict__ d_warm_tau_out,
    int32_t* __restrict__ d_tau_active_out,
    const int32_t* __restrict__ d_early_stop)
{
    if (pb64_early_stopped(d_early_stop)) return;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;
    const float neg_max = pb64_neg_flt_max();

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : host_past_len;
    const int seq_len_m = eff_past + m + 1;
    const int prev_cnt = (d_prev_counts != nullptr) ? d_prev_counts[m] : 0;

    if (d_q == nullptr || d_w_scaled == nullptr || d_idx_k_cache == nullptr ||
        d_prev_topk_idx == nullptr || d_prev_counts == nullptr ||
        topk <= 0 || topk > kDefaultTopK || n_heads != kHeads ||
        seq_len_m <= topk || prev_cnt < topk) {
        if (tid == 0) {
            d_warm_tau_out[m] = neg_max;
            d_tau_active_out[m] = 0;
        }
        return;
    }

    constexpr int kSeenCap = 4096;
    __shared__ int32_t s_seen[kSeenCap];
    __shared__ float   s_q[kHeads][kHeadDim];
    __shared__ float   s_w[kHeads];
    __shared__ float   s_wmin[8];
    __shared__ float   s_wmaxabs[8];
    __shared__ int32_t s_bad[8];
    __shared__ int32_t s_any_bad;

    for (int i = tid; i < kSeenCap; i += kBlockThreads) {
        s_seen[i] = -1;
    }
    const float* qm = d_q + static_cast<size_t>(m) * static_cast<size_t>(kHeads) * kHeadDim;
    const float* wm = d_w_scaled + static_cast<size_t>(m) * static_cast<size_t>(kHeads);
    int load_bad = 0;
    for (int i = tid; i < kHeads * kHeadDim; i += kBlockThreads) {
        const float qv = qm[i];
        s_q[i >> 7][i & 127] = qv;
        if (!pb64_is_finite(qv)) load_bad = 1;
    }
    if (tid < kHeads) {
        const float wv = wm[tid];
        s_w[tid] = wv;
        if (!pb64_is_finite(wv)) load_bad = 1;
    }
    if (tid < 8) {
        s_bad[tid] = 0;
    }
    if (tid == 0) {
        s_any_bad = 0;
    }
    __syncthreads();

    // Phase 1: bounds + uniqueness verification across all topk candidate IDs.
    const int32_t* prev_row = d_prev_topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);
    int t_bad = load_bad;
    for (int i = tid; i < topk; i += kBlockThreads) {
        const int32_t cid = prev_row[i];
        if (cid < 0 || cid >= seq_len_m) {
            t_bad = 1;
            break;
        }
        uint32_t slot = (static_cast<uint32_t>(cid) * 2654435761u) & static_cast<uint32_t>(kSeenCap - 1);
        bool placed = false;
        for (int probe = 0; probe < kSeenCap; ++probe) {
            const int32_t old = atomicCAS(&s_seen[slot], -1, cid);
            if (old == -1) {
                placed = true;
                break;
            }
            if (old == cid) {
                t_bad = 1; // duplicate index
                break;
            }
            slot = (slot + 1u) & static_cast<uint32_t>(kSeenCap - 1);
        }
        if (!placed) {
            t_bad = 1;
            break;
        }
    }
    if (pb64_ballot_w32(t_bad) != 0u && lane == 0) {
        s_bad[warp] = 1;
    }
    __syncthreads();

    if (tid == 0) {
        int any_b = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) any_b |= s_bad[w];
        s_any_bad = any_b;
    }
    __syncthreads();

    if (s_any_bad != 0) {
        if (tid == 0) {
            d_warm_tau_out[m] = neg_max;
            d_tau_active_out[m] = 0;
        }
        return;
    }

    // Phase 2: Wave32 exact rescore + O(K) min reduction (zero sorting needed).
    constexpr KeyFormat FMT = static_cast<KeyFormat>(FMT_INT);
    constexpr size_t ROW_BYTES =
        (FMT_INT == static_cast<int>(KeyFormat::kF32)) ? kKeyRowBytesF32 :
        ((FMT_INT == static_cast<int>(KeyFormat::kFp8E4M3Fn)) ? kKeyRowBytesFp8 : kKeyRowBytesInt4);

    float w_min = pb64_pos_inf();
    float w_maxabs = 0.0f;
    int warp_bad = 0;
    const float q00 = s_q[0][d0 + 0], q01 = s_q[0][d0 + 1], q02 = s_q[0][d0 + 2], q03 = s_q[0][d0 + 3];
    const float q10 = s_q[1][d0 + 0], q11 = s_q[1][d0 + 1], q12 = s_q[1][d0 + 2], q13 = s_q[1][d0 + 3];
    const float q20 = s_q[2][d0 + 0], q21 = s_q[2][d0 + 1], q22 = s_q[2][d0 + 2], q23 = s_q[2][d0 + 3];
    const float q30 = s_q[3][d0 + 0], q31 = s_q[3][d0 + 1], q32 = s_q[3][d0 + 2], q33 = s_q[3][d0 + 3];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    for (int i = warp; i < topk; i += 8) {
        const int32_t cid = prev_row[i];
        const uint8_t* row = d_idx_k_cache + static_cast<size_t>(cid) * ROW_BYTES;
        float k0, k1, k2, k3;
        pb64_load_key4(row, FMT, lane, k0, k1, k2, k3);
        const bool bad_k = !pb64_is_finite(k0) || !pb64_is_finite(k1) ||
                           !pb64_is_finite(k2) || !pb64_is_finite(k3);
        if (pb64_ballot_w32(bad_k ? 1 : 0) != 0u) {
            warp_bad = 1;
            break;
        }
        float z0 = pb64_fma_rn(q00, k0, pb64_fma_rn(q01, k1, pb64_fma_rn(q02, k2, pb64_fmul_rn(q03, k3))));
        float z1 = pb64_fma_rn(q10, k0, pb64_fma_rn(q11, k1, pb64_fma_rn(q12, k2, pb64_fmul_rn(q13, k3))));
        float z2 = pb64_fma_rn(q20, k0, pb64_fma_rn(q21, k1, pb64_fma_rn(q22, k2, pb64_fmul_rn(q23, k3))));
        float z3 = pb64_fma_rn(q30, k0, pb64_fma_rn(q31, k1, pb64_fma_rn(q32, k2, pb64_fmul_rn(q33, k3))));
        z0 = pb64_allreduce_sum_w32(z0);
        z1 = pb64_allreduce_sum_w32(z1);
        z2 = pb64_allreduce_sum_w32(z2);
        z3 = pb64_allreduce_sum_w32(z3);
        if (lane == 0) {
            float total = 0.0f;
            total = pb64_fma_rn(w0, pb64_fmax(0.0f, z0), total);
            total = pb64_fma_rn(w1, pb64_fmax(0.0f, z1), total);
            total = pb64_fma_rn(w2, pb64_fmax(0.0f, z2), total);
            total = pb64_fma_rn(w3, pb64_fmax(0.0f, z3), total);
            if (!pb64_is_finite(total)) {
                warp_bad = 1;
            } else {
                if (total < w_min) w_min = total;
                const float at = pb64_abs_f32(total);
                if (at > w_maxabs) w_maxabs = at;
            }
        }
    }
    if (lane == 0) {
        s_wmin[warp] = w_min;
        s_wmaxabs[warp] = w_maxabs;
        s_bad[warp] = warp_bad;
    }
    __syncthreads();

    if (tid == 0) {
        int any_b = 0;
        float min_s = pb64_pos_inf();
        float max_abs_s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            any_b |= s_bad[w];
            if (s_wmin[w] < min_s) min_s = s_wmin[w];
            if (s_wmaxabs[w] > max_abs_s) max_abs_s = s_wmaxabs[w];
        }
        if (any_b != 0 || !pb64_is_finite(min_s)) {
            d_warm_tau_out[m] = neg_max;
            d_tau_active_out[m] = 0;
        } else {
            const float guard = pb64_f32_next_up_nonneg(
                pb64_fadd_rn(pb64_fmul_rn(kWarmStartRelGuard, max_abs_s), kSubFloor256));
            const float tau_init = pb64_f32_next_down(pb64_fsub_rn(min_s, guard));
            if (pb64_is_finite(tau_init) && tau_init > neg_max) {
                d_warm_tau_out[m] = tau_init;
                d_tau_active_out[m] = 1;
            } else {
                d_warm_tau_out[m] = neg_max;
                d_tau_active_out[m] = 0;
            }
        }
    }
}

// ============================================================================
// Kernel 6: pb64_exact_radix_topk_dpos_kernel
// ----------------------------------------------------------------------------
// HIP-graph-safe exact radix Top-K consumer for Stage-2 Page-BALSA-64 scores
// (zero host sync, Wave32-safe, deterministic ascending-index tie-breaking
// matching dsa_idx_exact_radix_topk_kernel bit-for-bit).
// ============================================================================

__global__ __launch_bounds__(256)
void pb64_exact_radix_topk_dpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ topk_counts,
    int past_len,
    int M,
    int topk,
    size_t score_stride,
    const int32_t* __restrict__ d_past_len)
{
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int raw_seq_len = eff_past + m + 1;
    const int seq_len = (raw_seq_len <= 0)
        ? 0
        : ((static_cast<size_t>(raw_seq_len) > score_stride)
               ? static_cast<int>(score_stride)
               : raw_seq_len);

    if (topk <= 0) {
        if (tid == 0) topk_counts[m] = 0;
        return;
    }
    if (seq_len <= topk) {
        if (tid == 0) topk_counts[m] = seq_len;
        return;
    }

    constexpr int kBins11  = 2048;
    constexpr int kMaxCand = 1024;

    const float* sc = scores + static_cast<size_t>(m) * score_stride;
    int32_t* out_idx = topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk);

    __shared__ uint32_t s_hist[kBins11];
    __shared__ uint32_t s_cand_k[kMaxCand];
    __shared__ int32_t  s_cand_j[kMaxCand];
    __shared__ int s_rem_k;
    __shared__ int s_out_cnt;
    __shared__ int s_cand_cnt;
    __shared__ int s_cut_cnt;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_cut_bin;
    __shared__ int s_warp_cnt[8];

    for (int b = tid; b < kBins11; b += 256) {
        s_hist[b] = 0u;
    }
    if (tid == 0) {
        s_rem_k = topk;
        s_out_cnt = 0;
        s_cand_cnt = 0;
        s_prefix = 0u;
        s_mask = 0u;
    }
    __syncthreads();

    for (int j = tid; j < seq_len; j += 256) {
        atomicAdd(&s_hist[pb64_f32_to_sortable_u32(sc[j]) >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int cut = 0;
        for (int b = kBins11 - 1; b >= 0; --b) {
            if (static_cast<int>(acc + s_hist[b]) >= topk) {
                cut = b;
                break;
            }
            acc += s_hist[b];
        }
        s_cut_bin = cut;
        s_cut_cnt = static_cast<int>(s_hist[cut]);
        s_rem_k   = topk - static_cast<int>(acc);
        s_prefix  = static_cast<uint32_t>(cut) << 21;
        s_mask    = 0xFFE00000u;
    }
    __syncthreads();

    const uint32_t cut_bin0 = static_cast<uint32_t>(s_cut_bin);
    const bool use_lds_cands = (s_cut_cnt <= kMaxCand);
    for (int j = tid; j < seq_len; j += 256) {
        const uint32_t k = pb64_f32_to_sortable_u32(sc[j]);
        const uint32_t b = k >> 21;
        if (b > cut_bin0) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_idx[pos] = j;
        } else if (use_lds_cands && b == cut_bin0) {
            const int cp = atomicAdd(&s_cand_cnt, 1);
            if (cp < kMaxCand) {
                s_cand_k[cp] = k;
                s_cand_j[cp] = j;
            }
        }
    }
    __syncthreads();

    const int cand_n = s_cand_cnt;
    for (int pass = 0; pass < 3; ++pass) {
        if (s_rem_k <= 0) break;
        const int shift = 14 - pass * 7;
        if (tid < 128) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_mask   = s_mask;
        if (use_lds_cands) {
            for (int c = tid; c < cand_n; c += 256) {
                const uint32_t k = s_cand_k[c];
                if ((k & cur_mask) == cur_prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0x7Fu], 1u);
                }
            }
        } else {
            for (int j = tid; j < seq_len; j += 256) {
                const uint32_t k = pb64_f32_to_sortable_u32(sc[j]);
                if ((k & cur_mask) == cur_prefix) {
                    atomicAdd(&s_hist[(k >> shift) & 0x7Fu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            int cut = 0;
            for (int b = 127; b >= 0; --b) {
                if (static_cast<int>(acc + s_hist[b]) >= s_rem_k) {
                    cut = b;
                    break;
                }
                acc += s_hist[b];
            }
            s_cut_bin = cut;
            s_cut_cnt = static_cast<int>(s_hist[cut]);
            s_rem_k  -= static_cast<int>(acc);
        }
        __syncthreads();

        const int cut_bin = s_cut_bin;
        if (cut_bin < 127) {
            if (use_lds_cands) {
                for (int c = tid; c < cand_n; c += 256) {
                    const uint32_t k = s_cand_k[c];
                    if ((k & cur_mask) == cur_prefix &&
                        static_cast<int>((k >> shift) & 0x7Fu) > cut_bin) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = s_cand_j[c];
                    }
                }
            } else {
                for (int j = tid; j < seq_len; j += 256) {
                    const uint32_t k = pb64_f32_to_sortable_u32(sc[j]);
                    if ((k & cur_mask) == cur_prefix &&
                        static_cast<int>((k >> shift) & 0x7Fu) > cut_bin) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < topk) out_idx[pos] = j;
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            s_prefix = cur_prefix | (static_cast<uint32_t>(cut_bin) << shift);
            s_mask   = cur_mask | (0x7Fu << shift);
        }
        __syncthreads();
    }

    const uint32_t target_key = s_prefix;
    // P2-1 fix: snapshot s_out_cnt before any warp can advance it via atomicAdd.
    const int cur_out = s_out_cnt;
    __syncthreads();
    if (cur_out < topk) {
        if (use_lds_cands && s_cut_cnt <= (topk - cur_out)) {
            for (int c = tid; c < cand_n; c += 256) {
                if (s_cand_k[c] == target_key) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < topk) out_idx[pos] = s_cand_j[c];
                }
            }
            __syncthreads();
        } else {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            for (int base = 0; base < seq_len && s_out_cnt < topk; base += 256) {
                const int j = base + tid;
                const bool match = (j < seq_len) && (pb64_f32_to_sortable_u32(sc[j]) == target_key);
                const uint32_t bmask = pb64_ballot_w32(match ? 1 : 0);
                const int w_tot = __popc(bmask);
                const int w_rank = __popc(bmask & ((1u << lane) - 1u));
                if (lane == 0) s_warp_cnt[warp] = w_tot;
                __syncthreads();

                int w_off = 0;
                for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
                const int cur_base = s_out_cnt;
                if (match) {
                    const int pos = cur_base + w_off + w_rank;
                    if (pos < topk) out_idx[pos] = j;
                }
                __syncthreads();
                if (tid == 0) {
                    int tot = 0;
                    for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
                    s_out_cnt = (cur_base + tot < topk) ? (cur_base + tot) : topk;
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        topk_counts[m] = (s_out_cnt < topk) ? s_out_cnt : topk;
    }
}

// ============================================================================
// Launch Wrappers (Zero Cooperative Launch, Zero Host Sync, HIP-Graph-Safe)
// ============================================================================

#if defined(__HIPCC__) || defined(__CUDACC__)

PB64_ERROR launch_page_balsa64_build(
    const uint8_t* d_key_cache,
    KeyFormat fmt,
    PageBalsa64Entry* d_pages,
    int max_pages,
    int host_seq_len,
    int start_page,
    int num_pages,
    int seq_add,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream)
{
    if (d_key_cache == nullptr || d_pages == nullptr || max_pages <= 0 || num_pages <= 0) {
        return static_cast<PB64_ERROR>(0);
    }
    const dim3 grid(static_cast<unsigned>(num_pages), 1u, 1u);
    const dim3 block(kBlockThreads, 1u, 1u);
    page_balsa64_build_kernel<<<grid, block, 0, stream>>>(
        d_key_cache, static_cast<int>(fmt), d_pages, max_pages,
        host_seq_len, start_page, seq_add, d_pos, d_early_stop);
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

PB64_ERROR launch_page_balsa64_prune_decode(
    const PageBalsa64Entry* d_pages,
    const float* d_q,
    const float* d_w_scaled,
    const float* d_tau_init,
    const int32_t* d_tau_active,
    int32_t* d_surviving_pages,
    int32_t* d_surviving_count,
    int32_t* d_overflow_flag,
    int M,
    int max_pages,
    int host_past_len,
    int topk,
    int max_surviving_pages,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream)
{
    if (d_pages == nullptr || d_q == nullptr || d_w_scaled == nullptr ||
        d_tau_init == nullptr || d_tau_active == nullptr ||
        d_surviving_pages == nullptr || d_surviving_count == nullptr ||
        d_overflow_flag == nullptr || M <= 0 || M > kMaxVerifyM || max_pages <= 0) {
        return static_cast<PB64_ERROR>(0);
    }
    const int needed_blocks = (max_pages + 7) / 8;
    const int grid_x = (needed_blocks > 1024) ? 1024 : needed_blocks;
    const dim3 grid(static_cast<unsigned>(grid_x), 1u, 1u);
    const dim3 block(kBlockThreads, 1u, 1u);
    page_balsa64_prune_decode_kernel<<<grid, block, 0, stream>>>(
        d_pages, d_q, d_w_scaled, d_tau_init, d_tau_active,
        d_surviving_pages, d_surviving_count, d_overflow_flag,
        M, max_pages, host_past_len, topk, max_surviving_pages, d_pos, d_early_stop);
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

PB64_ERROR launch_page_balsa64_prune_prefill(
    const PageBalsa64Entry* d_pages,
    const DualPageBalsaQueryEnvelope* d_q_envelopes,
    int32_t* d_surviving_pages,
    int32_t* d_surviving_counts,
    int32_t* d_overflow_flags,
    int num_q_chunks,
    int max_pages,
    int host_total_seq,
    int max_surviving_per_chunk,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream)
{
    if (d_pages == nullptr || d_q_envelopes == nullptr ||
        d_surviving_pages == nullptr || d_surviving_counts == nullptr ||
        d_overflow_flags == nullptr || num_q_chunks <= 0 || max_pages <= 0) {
        return static_cast<PB64_ERROR>(0);
    }
    const int needed_blocks = (max_pages + 7) / 8;
    const int grid_x = (needed_blocks > 512) ? 512 : needed_blocks;
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(num_q_chunks), 1u);
    const dim3 block(kBlockThreads, 1u, 1u);
    page_balsa64_prune_prefill_kernel<<<grid, block, 0, stream>>>(
        d_pages, d_q_envelopes, d_surviving_pages, d_surviving_counts, d_overflow_flags,
        num_q_chunks, max_pages, host_total_seq, max_surviving_per_chunk, d_pos, d_early_stop);
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

PB64_ERROR launch_dsa_idx_score_active_pages_pb64(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_idx_k_cache,
    KeyFormat fmt,
    const int32_t* d_active_pages,
    const int32_t* d_active_count,
    const int32_t* d_overflow_flag,
    int max_active_pages,
    int max_pages,
    float* d_scores_out,
    size_t score_stride,
    int host_past_len,
    int M,
    int idx_h,
    const int32_t* d_pos,
    const int32_t* d_early_stop,
    PB64_STREAM stream)
{
    if (d_iq == nullptr || d_iw_scaled == nullptr || d_idx_k_cache == nullptr ||
        d_scores_out == nullptr || M <= 0 || idx_h <= 0 || score_stride == 0u || max_pages <= 0) {
        return static_cast<PB64_ERROR>(0);
    }

    // 1. Fill causal slots with -FLT_MAX only when sparse active-page list is valid.
    const int fill_blocks_raw = static_cast<int>((score_stride + kBlockThreads - 1u) / kBlockThreads);
    const int fill_grid_x = (fill_blocks_raw > 1024) ? 1024 : (fill_blocks_raw < 1 ? 1 : fill_blocks_raw);
    pb64_fill_neg_flt_max_kernel<<<dim3(static_cast<unsigned>(fill_grid_x), static_cast<unsigned>(M), 1u),
                                   dim3(kBlockThreads, 1u, 1u), 0, stream>>>(
        d_active_pages, d_active_count, d_overflow_flag, max_active_pages,
        d_scores_out, score_stride, host_past_len, M, d_pos, d_early_stop);

    // 2. Score surviving active pages (or full causal fallback when overflow/empty).
    const int total_toks_cap = (static_cast<size_t>(max_pages) * kPageSize < score_stride)
        ? (max_pages * kPageSize) : static_cast<int>(score_stride);
    const int score_blocks_raw = (total_toks_cap + 7) / 8;
    const int score_grid_x = (score_blocks_raw > 1024) ? 1024 : (score_blocks_raw < 1 ? 1 : score_blocks_raw);
    const dim3 grid(static_cast<unsigned>(score_grid_x), 1u, 1u);
    const dim3 block(kBlockThreads, 1u, 1u);

    auto launch_fmt = [&]<int FMT_INT>() {
        if (idx_h == kHeads && M <= kMaxVerifyM) {
            pb64_score_active_pages_h4_kernel<FMT_INT><<<grid, block, 0, stream>>>(
                d_iq, d_iw_scaled, d_idx_k_cache,
                d_active_pages, d_active_count, d_overflow_flag,
                max_active_pages, max_pages, d_scores_out, score_stride,
                host_past_len, M, d_pos, d_early_stop);
        } else {
            pb64_score_active_pages_general_kernel<FMT_INT><<<grid, block, 0, stream>>>(
                d_iq, d_iw_scaled, d_idx_k_cache,
                d_active_pages, d_active_count, d_overflow_flag,
                max_active_pages, max_pages, d_scores_out, score_stride,
                host_past_len, M, idx_h, d_pos, d_early_stop);
        }
    };
    if (fmt == KeyFormat::kF32) {
        launch_fmt.template operator()<static_cast<int>(KeyFormat::kF32)>();
    } else if (fmt == KeyFormat::kFp8E4M3Fn) {
        launch_fmt.template operator()<static_cast<int>(KeyFormat::kFp8E4M3Fn)>();
    } else {
        launch_fmt.template operator()<static_cast<int>(KeyFormat::kInt4Wht128)>();
    }
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

PB64_ERROR launch_page_balsa64_seed_warm_tau_from_prev_topk(
    const float* d_q,
    const float* d_w_scaled,
    const uint8_t* d_idx_k_cache,
    KeyFormat fmt,
    const int32_t* d_prev_topk_idx,
    const int32_t* d_prev_counts,
    int host_past_len,
    const int32_t* d_past_len,
    int M,
    int topk,
    int n_heads,
    float* d_warm_tau_out,
    int32_t* d_tau_active_out,
    const int32_t* d_early_stop,
    PB64_STREAM stream)
{
    if (d_warm_tau_out == nullptr || d_tau_active_out == nullptr || M <= 0) {
        return static_cast<PB64_ERROR>(0);
    }
    const dim3 grid(static_cast<unsigned>(M), 1u, 1u);
    const dim3 block(kBlockThreads, 1u, 1u);
    auto launch_fmt = [&]<int FMT_INT>() {
        pb64_seed_warm_tau_from_prev_topk_kernel<FMT_INT><<<grid, block, 0, stream>>>(
            d_q, d_w_scaled, d_idx_k_cache, d_prev_topk_idx, d_prev_counts,
            host_past_len, d_past_len, M, topk, n_heads,
            d_warm_tau_out, d_tau_active_out, d_early_stop);
    };
    if (fmt == KeyFormat::kF32) {
        launch_fmt.template operator()<static_cast<int>(KeyFormat::kF32)>();
    } else if (fmt == KeyFormat::kFp8E4M3Fn) {
        launch_fmt.template operator()<static_cast<int>(KeyFormat::kFp8E4M3Fn)>();
    } else {
        launch_fmt.template operator()<static_cast<int>(KeyFormat::kInt4Wht128)>();
    }
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

PB64_ERROR launch_pb64_exact_radix_topk_dpos(
    const float* d_scores,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk,
    size_t score_stride,
    const int32_t* d_past_len,
    PB64_STREAM stream)
{
    if (d_scores == nullptr || d_topk_idx == nullptr || d_topk_counts == nullptr ||
        M <= 0 || score_stride == 0u) {
        return static_cast<PB64_ERROR>(0);
    }
    pb64_exact_radix_topk_dpos_kernel<<<static_cast<unsigned>(M), kBlockThreads, 0, stream>>>(
        d_scores, d_topk_idx, d_topk_counts, past_len, M, topk, score_stride, d_past_len);
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

void pb64_reset_stage2_launch_counter(PB64_STREAM stream) {
    const unsigned long long zero = 0ULL;
#if defined(__HIPCC__)
    (void)hipMemcpyToSymbolAsync(
        HIP_SYMBOL(g_pb64_stage2_launches_dev), &zero, sizeof(zero), 0,
        hipMemcpyHostToDevice, stream);
#else
    (void)cudaMemcpyToSymbolAsync(
        g_pb64_stage2_launches_dev, &zero, sizeof(zero), 0,
        cudaMemcpyHostToDevice, stream);
#endif
}

uint64_t pb64_read_stage2_launch_counter(PB64_STREAM stream) {
    unsigned long long val = 0ULL;
#if defined(__HIPCC__)
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpyFromSymbol(
        &val, HIP_SYMBOL(g_pb64_stage2_launches_dev), sizeof(val), 0,
        hipMemcpyDeviceToHost);
#else
    (void)cudaStreamSynchronize(stream);
    (void)cudaMemcpyFromSymbol(
        &val, g_pb64_stage2_launches_dev, sizeof(val), 0,
        cudaMemcpyDeviceToHost);
#endif
    return static_cast<uint64_t>(val);
}

#endif // defined(__HIPCC__) || defined(__CUDACC__)

} // namespace page_balsa64

#if defined(__HIPCC__) || defined(__CUDACC__)
void launch_dsa_idx_score_active_pages_pb64(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    int32_t key_format,
    const int32_t* d_active_pages,
    const int32_t* d_active_count,
    const int32_t* d_overflow_flag,
    int max_active_pages,
    int max_pages,
    float* d_scores_out,
    size_t score_stride,
    int past_len,
    int M,
    int idx_h,
    const int32_t* d_past_len,
    const int32_t* d_early_stop,
    PB64_STREAM stream)
{
    const page_balsa64::KeyFormat fmt =
        (key_format == 0) ? page_balsa64::KeyFormat::kF32 :
        ((key_format == 1) ? page_balsa64::KeyFormat::kFp8E4M3Fn :
                             page_balsa64::KeyFormat::kInt4Wht128);
    (void)page_balsa64::launch_dsa_idx_score_active_pages_pb64(
        iq, iw_scaled, idx_k_cache_bytes, fmt,
        d_active_pages, d_active_count, d_overflow_flag,
        max_active_pages, max_pages, d_scores_out, score_stride,
        past_len, M, idx_h, d_past_len, d_early_stop, stream);
}
#endif

} // namespace nemochonk
} // namespace hf
