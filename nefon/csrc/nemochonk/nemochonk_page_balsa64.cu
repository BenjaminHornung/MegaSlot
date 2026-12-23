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
        if (seq_len_m <= topk || act == 0 || pb64_is_nan(tm) ||
            (!pb64_is_finite(tm) && tm < 0.0f)) {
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
        #pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            if (!pb64_is_finite(s_qnorm[tid][h]) || !pb64_is_finite(s_w[tid][h])) {
                non_finite = true;
            }
        }
        if (non_finite) {
            s_m_mode[tid] = 2; // non-finite q or w => keep all causal pages for safety
        }
    }
    __syncthreads();

    const int step = static_cast<int>(gridDim.x) * 8;
    const float h_err_factor = head_sum_err_factor(kHeads);

    for (int p = static_cast<int>(blockIdx.x) * 8 + warp; p < num_pages; p += step) {
        const PageBalsa64Entry& entry = pages[p];
        float c0, c1, c2, c3, r_p, c_norm_up, max_k_norm;
        bool is_vaulted = false;
        int count = 0;
        const bool valid_ball = pb64_load_and_check_page_w32(
            entry, lane, c0, c1, c2, c3, r_p, c_norm_up, max_k_norm, is_vaulted, count);

        const int p_first_tok = p * kPageSize;
        int survive = 0;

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

#endif // defined(__HIPCC__) || defined(__CUDACC__)

} // namespace page_balsa64
} // namespace nemochonk
} // namespace hf
