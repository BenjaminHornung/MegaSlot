// ============================================================================
// Block 4B: W-BALSA-38 / Page-BALSA / GVR RDNA3 Wave32 HIP Kernels
// ----------------------------------------------------------------------------
// Safety & Codegen Guarantees (AMD RDNA3 gfx1100, Wave32, ROCm / HIP):
//   - Zero hipCUB / cub dependencies.
//   - Strictly width-32 shuffles ONLY (__shfl*(_, _, 32)) -> ROCm #6384 safe.
//   - Explicit unconditional __syncthreads() between LDS write/read phases
//     -> LLVM #207883 safe (zero post-barrier LDS races).
//   - Zero unaligned pointer casts / strict-aliasing UB (all 38B/36B/68B loads
//     and stores go through wb_memcpy).
//   - Zero FP64 instructions on device.
//   - Zero host syncs / allocations; full HIP-graph capture compatibility.
// ============================================================================

#include "nemochonk_wbalsa_kernels.cuh"

#include <algorithm>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace wbalsa_gpu {

namespace {

// ----------------------------------------------------------------------------
// Scalar-L0 Predicated Early Exit (matches MEGA_EARLY_EXIT_IF_STOPPED)
// ----------------------------------------------------------------------------

__device__ __forceinline__ bool wb_early_stopped(const int32_t* d_early_stop) noexcept {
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
// Strictly Width-32 Shuffle Helpers (ROCm #6384 Safe — Never Width 64 / Implicit)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float wb_shfl_xor_w32(float v, int mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
#endif
}

__device__ __forceinline__ int wb_shfl_i32_w32(int v, int src_lane) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane, 32);
#endif
}

__device__ __forceinline__ uint32_t wb_ballot_w32(int pred) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, pred));
#endif
}

// Full-wave32 butterfly sum (all 32 lanes receive exact sum).
__device__ __forceinline__ float wb_allreduce_sum_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = wb_fadd_rn(v, wb_shfl_xor_w32(v, off));
    }
    return v;
}

// Half-wave (16-lane) butterfly sum using explicit width-32 shuffle!
// Mathematically, lane ^ mask for mask in {8,4,2,1} keeps [0..15] and [16..31] isolated.
// All 32 lanes MUST execute unconditionally.
__device__ __forceinline__ float wb_halfwave_sum_w32(float v) noexcept {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = wb_fadd_rn(v, wb_shfl_xor_w32(v, off));
    }
    return v;
}

// Group-8 (8-lane) butterfly max using explicit width-32 shuffle!
// lane ^ mask for mask in {4,2,1} keeps each group-32 ([0..7],[8..15],[16..23],[24..31]) isolated.
__device__ __forceinline__ float wb_group8_max_w32(float v) noexcept {
    v = fmaxf(v, wb_shfl_xor_w32(v, 4));
    v = fmaxf(v, wb_shfl_xor_w32(v, 2));
    v = fmaxf(v, wb_shfl_xor_w32(v, 1));
    return v;
}

// SplitMix64 deterministic +/-1 sign (identical to wbalsa::deterministic_sign).
__device__ __forceinline__ float wb_det_sign_dev(uint64_t seed, int idx) noexcept {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(idx) + 1ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? 1.0f : -1.0f;
}

// Subspace orthogonal R-WHT-64 (+) R-WHT-64 in registers (ZERO LDS, ZERO cross-mixing!).
// Lanes [0..15] hold prefix dims [0..63]; lanes [16..31] hold tail dims [64..127].
// Butterfly stage order matches wbalsa::fwht_64() exactly.
__device__ __forceinline__ void wb_rwht_64x64_wave32(
    float& v0, float& v1, float& v2, float& v3,
    int lane,
    uint64_t seed_p,
    uint64_t seed_t) noexcept
{
    const uint64_t seed     = (lane < 16) ? seed_p : seed_t;
    const int      local_d0 = (lane & 15) * 4;
    v0 *= wb_det_sign_dev(seed, local_d0 + 0);
    v1 *= wb_det_sign_dev(seed, local_d0 + 1);
    v2 *= wb_det_sign_dev(seed, local_d0 + 2);
    v3 *= wb_det_sign_dev(seed, local_d0 + 3);

    // Intra-lane WHT-4 (len = 1, 2)
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

    // Inter-lane WHT-16 (len = 4, 8, 16, 32 -> masks 1, 2, 4, 8; strictly isolated in each 16-lane half!)
#pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const float p0 = wb_shfl_xor_w32(v0, mask);
        const float p1 = wb_shfl_xor_w32(v1, mask);
        const float p2 = wb_shfl_xor_w32(v2, mask);
        const float p3 = wb_shfl_xor_w32(v3, mask);
        const float sgn = ((lane & mask) == 0) ? 1.0f : -1.0f;
        v0 = p0 + sgn * v0;
        v1 = p1 + sgn * v1;
        v2 = p2 + sgn * v2;
        v3 = p3 + sgn * v3;
    }

    // Exact 1 / sqrt(64) = 2^-3 = 0.125f
    v0 *= 0.125f;
    v1 *= 0.125f;
    v2 *= 0.125f;
    v3 *= 0.125f;
}

// Evaluate exact 128-dim INT4 signed-ReLU score using 1 Wave32 (all 32 lanes active!).
// Lanes [0..15] process prefix [0..63] from WBalsa38Row; lanes [16..31] process tail [64..127]
// from WBalsaTail36Row (skipping host-RAM load when kWBalsaFlagTailZero is set!).
__device__ __forceinline__ float wb_eval_exact_128_wave32(
    const float q0x, const float q0y, const float q0z, const float q0w,
    const float q1x, const float q1y, const float q1z, const float q1w,
    const float q2x, const float q2y, const float q2z, const float q2w,
    const float q3x, const float q3y, const float q3z, const float q3w,
    const float w0,  const float w1,  const float w2,  const float w3,
    const WBalsa38Row*     wbalsa_rows,
    const WBalsaTail36Row* tail_rows,
    int32_t                tok_idx,
    int                    lane) noexcept
{
    const WBalsa38Row* p_row = wbalsa_rows + static_cast<size_t>(tok_idx);
    uint8_t flags = 0u;
    wb_memcpy(&flags, &p_row->flags, sizeof(uint8_t));

    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    if (lane < 16) {
        uint16_t packed = 0u;
        uint16_t h_sc   = 0u;
        wb_memcpy(&packed, p_row->prefix_i4 + lane * 2, sizeof(uint16_t));
        wb_memcpy(&h_sc,   &p_row->prefix_sc[lane >> 3], sizeof(uint16_t));
        const float sc_raw = wb_fp16_bits_to_f32(h_sc);
        const float sc     = (sc_raw > 0.0f && wb_is_finite(sc_raw)) ? sc_raw : 0.0f;
        k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * sc;
        k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * sc;
        k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * sc;
        k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * sc;
    } else if (tail_rows != nullptr && (flags & wbalsa::kWBalsaFlagTailZero) == 0u) {
        const WBalsaTail36Row* t_row = tail_rows + static_cast<size_t>(tok_idx);
        const int tl = lane - 16;
        uint16_t packed = 0u;
        uint16_t h_sc   = 0u;
        wb_memcpy(&packed, t_row->tail_i4 + tl * 2, sizeof(uint16_t));
        wb_memcpy(&h_sc,   &t_row->tail_sc[tl >> 3], sizeof(uint16_t));
        const float sc_raw = wb_fp16_bits_to_f32(h_sc);
        const float sc     = (sc_raw > 0.0f && wb_is_finite(sc_raw)) ? sc_raw : 0.0f;
        k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * sc;
        k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * sc;
        k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * sc;
        k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * sc;
    }

    const float p0 = wb_fma_rn(q0x, k0, wb_fma_rn(q0y, k1, wb_fma_rn(q0z, k2, wb_fmul_rn(q0w, k3))));
    const float p1 = wb_fma_rn(q1x, k0, wb_fma_rn(q1y, k1, wb_fma_rn(q1z, k2, wb_fmul_rn(q1w, k3))));
    const float p2 = wb_fma_rn(q2x, k0, wb_fma_rn(q2y, k1, wb_fma_rn(q2z, k2, wb_fmul_rn(q2w, k3))));
    const float p3 = wb_fma_rn(q3x, k0, wb_fma_rn(q3y, k1, wb_fma_rn(q3z, k2, wb_fmul_rn(q3w, k3))));

    const float d0 = wb_allreduce_sum_w32(p0);
    const float d1 = wb_allreduce_sum_w32(p1);
    const float d2 = wb_allreduce_sum_w32(p2);
    const float d3 = wb_allreduce_sum_w32(p3);

    float total = wb_fma_rn(w0, fmaxf(0.0f, d0),
                  wb_fma_rn(w1, fmaxf(0.0f, d1),
                  wb_fma_rn(w2, fmaxf(0.0f, d2),
                            wb_fmul_rn(w3, fmaxf(0.0f, d3)))));
    return total;
}

__device__ __forceinline__ uint32_t wb_q_nibble(float x, float inv_sc) noexcept {
    int u = static_cast<int>(floorf(wb_fma_rn(x, inv_sc, 8.0f)));
    u = max(0, min(15, u));
    return static_cast<uint32_t>(u);
}

// ============================================================================
// Kernel 1: wbalsa38_pack_store_kernel
//   - 256 threads = 8 Wave32 warps; 1 Wave32 per key row k[128].
//   - Zero LDS (even with tk_matrix != nullptr via coalesced row-wise matvec!).
//   - Computes tail FP8-ceil norm STRICTLY from dequantized INT4 tail k_hat_T!
// ============================================================================

__global__ __launch_bounds__(kWBalsaBlockThreads, 4)
void wbalsa38_pack_store_kernel(
    const float* __restrict__     k_raw,
    const float* __restrict__     tk_matrix,
    WBalsa38Row* __restrict__     out_rows,
    WBalsaTail36Row* __restrict__ out_tails,
    uint16_t* __restrict__        out_bucket_ids,
    const float* __restrict__     global_mean_p,
    int                           pos_base,
    const int32_t* __restrict__   d_pos_ptr,
    int                           M,
    float                         tensor_norm_scale,
    uint64_t                      rwht_seed_p,
    uint64_t                      rwht_seed_t,
    uint8_t                       extra_flags,
    const int32_t* __restrict__   d_early_stop)
{
    if (wb_early_stopped(d_early_stop)) return;
    if (M <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0   = lane * 4;
    const int eff_pos_base = (d_pos_ptr != nullptr) ? *d_pos_ptr : pos_base;

    for (int m = blockIdx.x * 8 + warp; m < M; m += gridDim.x * 8) {
        const float* src = k_raw + static_cast<size_t>(m) * 128ULL + static_cast<size_t>(d0);
        float in_v[4];
        wb_memcpy(in_v, src, 4 * sizeof(float));

        float v0 = in_v[0], v1 = in_v[1], v2 = in_v[2], v3 = in_v[3];

        // Optional balanced-basis transform k' = T_k * k (100% coalesced row loads, 0 LDS).
        if (tk_matrix != nullptr) {
            float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
            for (int r = 0; r < 128; ++r) {
                float tk4[4];
                wb_memcpy(tk4, tk_matrix + static_cast<size_t>(r) * 128ULL + static_cast<size_t>(d0),
                          4 * sizeof(float));
                const float part = wb_fma_rn(tk4[0], v0,
                                   wb_fma_rn(tk4[1], v1,
                                   wb_fma_rn(tk4[2], v2, wb_fmul_rn(tk4[3], v3))));
                const float dot = wb_allreduce_sum_w32(part);
                if (lane == (r >> 2)) {
                    const int comp = r & 3;
                    if (comp == 0) out0 = dot;
                    else if (comp == 1) out1 = dot;
                    else if (comp == 2) out2 = dot;
                    else out3 = dot;
                }
            }
            v0 = out0; v1 = out1; v2 = out2; v3 = out3;
        }

        // Subspace orthogonal R-WHT-64 (+) R-WHT-64 (zero cross-subspace mixing, zero LDS).
        wb_rwht_64x64_wave32(v0, v1, v2, v3, lane, rwht_seed_p, rwht_seed_t);

        // 4 groups of 32 = 4 isolated 8-lane sub-warps (masks 4, 2, 1 stay inside each group!).
        float amax = fmaxf(fmaxf(wb_abs_f32(v0), wb_abs_f32(v1)),
                           fmaxf(wb_abs_f32(v2), wb_abs_f32(v3)));
        amax = wb_group8_max_w32(amax);

        const float    raw_sc   = (amax > 0.0f) ? wb_fmul_rn(amax, 1.0f / 7.5f) : 0.0f;
        const uint16_t h_sc     = wb_f32_to_fp16_rn_bits(raw_sc);
        const float    sc_f     = wb_fp16_bits_to_f32(h_sc);
        const bool     valid_sc = (amax > 0.0f && sc_f > 0.0f && wb_is_finite(sc_f));
        const float    inv_sc   = valid_sc ? (1.0f / sc_f) : 0.0f;
        const float    eff_sc   = valid_sc ? sc_f : 0.0f;

        const uint32_t u0 = wb_q_nibble(v0, inv_sc);
        const uint32_t u1 = wb_q_nibble(v1, inv_sc);
        const uint32_t u2 = wb_q_nibble(v2, inv_sc);
        const uint32_t u3 = wb_q_nibble(v3, inv_sc);
        const uint16_t packed = static_cast<uint16_t>(
            u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));

        const int dst_pos = eff_pos_base + m;
        WBalsa38Row* dst_row = out_rows + static_cast<size_t>(dst_pos);

        // Write prefix [0..63] (lanes 0..15) to WBalsa38Row and tail [64..127] (lanes 16..31) to Tail36.
        if (lane < 16) {
            wb_memcpy(dst_row->prefix_i4 + lane * 2, &packed, sizeof(uint16_t));
            if ((lane & 7) == 0) {
                wb_memcpy(&dst_row->prefix_sc[lane >> 3], &h_sc, sizeof(uint16_t));
            }
        } else if (out_tails != nullptr) {
            WBalsaTail36Row* dst_tail = out_tails + static_cast<size_t>(dst_pos);
            const int tl = lane - 16;
            wb_memcpy(dst_tail->tail_i4 + tl * 2, &packed, sizeof(uint16_t));
            if ((tl & 7) == 0) {
                wb_memcpy(&dst_tail->tail_sc[tl >> 3], &h_sc, sizeof(uint16_t));
            }
        }

        // STRICT soundness: compute tail L2 norm exclusively from DEQUANTIZED INT4 k_hat_T!
        const float d_hat0 = (lane >= 16) ? wb_fmul_rn(static_cast<float>(u0) - 7.5f, eff_sc) : 0.0f;
        const float d_hat1 = (lane >= 16) ? wb_fmul_rn(static_cast<float>(u1) - 7.5f, eff_sc) : 0.0f;
        const float d_hat2 = (lane >= 16) ? wb_fmul_rn(static_cast<float>(u2) - 7.5f, eff_sc) : 0.0f;
        const float d_hat3 = (lane >= 16) ? wb_fmul_rn(static_cast<float>(u3) - 7.5f, eff_sc) : 0.0f;

        // Safe power-of-2 scaling across tail [16..31] prevents square overflow/underflow.
        float t_amax = (lane >= 16)
            ? fmaxf(fmaxf(wb_abs_f32(d_hat0), wb_abs_f32(d_hat1)),
                    fmaxf(wb_abs_f32(d_hat2), wb_abs_f32(d_hat3)))
            : 0.0f;
        t_amax = fmaxf(t_amax, wb_shfl_xor_w32(t_amax, 8));
        t_amax = fmaxf(t_amax, wb_shfl_xor_w32(t_amax, 4));
        t_amax = fmaxf(t_amax, wb_shfl_xor_w32(t_amax, 2));
        t_amax = fmaxf(t_amax, wb_shfl_xor_w32(t_amax, 1));

        float pow2_sc = 1.0f, inv_pow2 = 1.0f;
        wb_norm_pow2_rescale(t_amax, pow2_sc, inv_pow2);
        const float s0 = wb_fmul_rn(d_hat0, inv_pow2);
        const float s1 = wb_fmul_rn(d_hat1, inv_pow2);
        const float s2 = wb_fmul_rn(d_hat2, inv_pow2);
        const float s3 = wb_fmul_rn(d_hat3, inv_pow2);
        float ss = wb_fma_rn(s0, s0, wb_fma_rn(s1, s1, wb_fma_rn(s2, s2, wb_fmul_rn(s3, s3))));
        ss = wb_halfwave_sum_w32(ss);

        if (lane == 16) {
            const float tail_norm_upper = wb_finalize_norm_upper_64(ss, pow2_sc);
            bool overflow = false;
            const uint8_t fp8_code = wb_f32_to_fp8_e4m3fn_ceil_scaled(
                tail_norm_upper, tensor_norm_scale, &overflow);
            uint8_t flags = extra_flags;
            if (tail_norm_upper == 0.0f) {
                flags |= wbalsa::kWBalsaFlagTailZero;
            }
            if (overflow) {
                flags |= wbalsa::kWBalsaFlagTailOverflow;
            }
            wb_memcpy(&dst_row->tail_norm_fp8, &fp8_code, sizeof(uint8_t));
            wb_memcpy(&dst_row->flags, &flags, sizeof(uint8_t));
        }

        // Optional 10-bit angular bucket ID from dequantized k_hat_p[0..9] (lanes 0, 1, 2).
        if (out_bucket_ids != nullptr) {
            uint32_t bits = 0u;
            if (lane < 3) {
                const float kp0 = wb_fmul_rn(static_cast<float>(u0) - 7.5f, eff_sc);
                const float kp1 = wb_fmul_rn(static_cast<float>(u1) - 7.5f, eff_sc);
                const float kp2 = wb_fmul_rn(static_cast<float>(u2) - 7.5f, eff_sc);
                const float kp3 = wb_fmul_rn(static_cast<float>(u3) - 7.5f, eff_sc);
                const float base_vals[4] = {kp0, kp1, kp2, kp3};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int dim_i = d0 + c;
                    if (dim_i < wbalsa::kAngularBucketBits) {
                        const float mv = (global_mean_p != nullptr) ? global_mean_p[dim_i] : 0.0f;
                        if (base_vals[c] - mv >= 0.0f) {
                            bits |= (1u << dim_i);
                        }
                    }
                }
            }
            // Combine across lanes 0..2 via unconditional width-32 XOR reduction.
            bits |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), 2, 32));
            bits |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(bits), 1, 32));
            if (lane == 0) {
                const uint16_t bid = static_cast<uint16_t>(bits & 0x3FFu);
                wb_memcpy(out_bucket_ids + static_cast<size_t>(dst_pos), &bid, sizeof(uint16_t));
            }
        }
    }
}

// ============================================================================
// Kernel 2: wbalsa38_gvr_seed_threshold_kernel
//   - Single CTA (256 threads = 8 Wave32 warps), 0 host sync, 0 global scratch.
//   - Exact 4-pass 8-bit MSB radix select over sortable_u32(score) DESC,
//     followed by exact 4-pass 8-bit MSB radix select over idx ASC for ties!
//   - Total LDS: ~3.2 KiB.
// ============================================================================

__global__ __launch_bounds__(kWBalsaBlockThreads, 4)
void wbalsa38_gvr_seed_threshold_kernel(
    const float* __restrict__           q_heads,
    const float* __restrict__           w_heads,
    const WBalsa38Row* __restrict__     wbalsa_rows,
    const WBalsaTail36Row* __restrict__ tail_rows,
    const int32_t* __restrict__         seed_indices,
    int                                 num_seeds,
    int                                 past_len,
    const int32_t* __restrict__         d_past_len,
    int                                 topk,
    WbalsaGvrThreshold* __restrict__    out_thresh,
    const int32_t* __restrict__         d_early_stop)
{
    if (wb_early_stopped(d_early_stop)) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len  = eff_past + 1;

    __shared__ float    s_q[4][128];
    __shared__ float    s_w[4];
    __shared__ uint32_t s_hist[kWBalsaRadixBins];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_tau_key;
    __shared__ int32_t  s_tau_idx;
    __shared__ int32_t  s_rem_k;
    __shared__ int32_t  s_valid_cnt;

    if (num_seeds <= 0 || topk <= 0 || seq_len <= topk) {
        if (tid == 0) {
            out_thresh->tau_score = -wb_u32_to_f32(0x7F800000u);
            out_thresh->tau_key   = 0u;
            out_thresh->tau_idx   = 0x7FFFFFFF;
            out_thresh->active    = 0;
        }
        return;
    }

    for (int i = tid; i < 4 * 128; i += kWBalsaBlockThreads) {
        s_q[i >> 7][i & 127] = q_heads[i];
    }
    if (tid < 4) {
        s_w[tid] = w_heads[tid];
    }
    if (tid == 0) {
        s_prefix    = 0u;
        s_mask      = 0u;
        s_tau_key   = 0u;
        s_tau_idx   = 0x7FFFFFFF;
        s_rem_k     = topk;
        s_valid_cnt = 0;
    }
    __syncthreads();

    // Count valid in-range seed indices (must be deduplicated by caller per contract).
    int local_valid = 0;
    for (int s = tid; s < num_seeds; s += kWBalsaBlockThreads) {
        const int32_t idx = seed_indices[s];
        if (idx >= 0 && idx < seq_len) ++local_valid;
    }
    if (tid == 0) {
        s_valid_cnt = 0;
    }
    __syncthreads();
    if (local_valid > 0) {
        atomicAdd(&s_valid_cnt, local_valid);
    }
    __syncthreads();

    if (s_valid_cnt < topk) {
        if (tid == 0) {
            out_thresh->tau_score = -wb_u32_to_f32(0x7F800000u);
            out_thresh->tau_key   = 0u;
            out_thresh->tau_idx   = 0x7FFFFFFF;
            out_thresh->active    = 0;
        }
        return;
    }

    // Load q[4][4] + w[4] into registers for fast warp-level exact 128-dim dot products.
    const float q0x = s_q[0][d0 + 0], q0y = s_q[0][d0 + 1], q0z = s_q[0][d0 + 2], q0w = s_q[0][d0 + 3];
    const float q1x = s_q[1][d0 + 0], q1y = s_q[1][d0 + 1], q1z = s_q[1][d0 + 2], q1w = s_q[1][d0 + 3];
    const float q2x = s_q[2][d0 + 0], q2y = s_q[2][d0 + 1], q2z = s_q[2][d0 + 2], q2w = s_q[2][d0 + 3];
    const float q3x = s_q[3][d0 + 0], q3y = s_q[3][d0 + 1], q3z = s_q[3][d0 + 2], q3w = s_q[3][d0 + 3];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    // Phase A: 4-pass 8-bit MSB radix select over sortable_u32(score) DESCENDING.
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = (3 - pass) * 8;
        s_hist[tid] = 0u; // blockDim.x == 256 == kWBalsaRadixBins
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;

        for (int s = warp; s < num_seeds; s += 8) {
            const int32_t idx = seed_indices[s];
            if (idx < 0 || idx >= seq_len) continue;
            const float sc = wb_eval_exact_128_wave32(
                q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w,
                q2x, q2y, q2z, q2w, q3x, q3y, q3z, q3w,
                w0, w1, w2, w3, wbalsa_rows, tail_rows, idx, lane);
            if (lane == 0) {
                const uint32_t key = wb_f32_to_sortable_u32(sc);
                if ((key & mask) == pref) {
                    atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t gt = 0u;
            uint32_t chosen = 0u;
            const uint32_t rem = static_cast<uint32_t>(s_rem_k);
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (gt + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                gt += c;
            }
            s_rem_k  = static_cast<int32_t>(rem - gt);
            s_prefix = pref | (chosen << shift);
            s_mask   = mask | (0xFFu << shift);
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_tau_key = s_prefix;
        s_prefix  = 0u;
        s_mask    = 0u;
    }
    __syncthreads();

    // Phase B: 4-pass 8-bit MSB radix select over idx ASCENDING restricted to key == tau_key!
    const uint32_t tau_key = s_tau_key;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = (3 - pass) * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;

        for (int s = warp; s < num_seeds; s += 8) {
            const int32_t idx = seed_indices[s];
            if (idx < 0 || idx >= seq_len) continue;
            const uint32_t uidx = static_cast<uint32_t>(idx);
            if ((uidx & mask) != pref) continue;
            const float sc = wb_eval_exact_128_wave32(
                q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w,
                q2x, q2y, q2z, q2w, q3x, q3y, q3z, q3w,
                w0, w1, w2, w3, wbalsa_rows, tail_rows, idx, lane);
            if (lane == 0) {
                const uint32_t key = wb_f32_to_sortable_u32(sc);
                if (key == tau_key) {
                    atomicAdd(&s_hist[(uidx >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t lt = 0u;
            uint32_t chosen = 0u;
            const uint32_t rem = static_cast<uint32_t>(s_rem_k);
            for (int b = 0; b < 256; ++b) {
                const uint32_t c = s_hist[b];
                if (lt + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                lt += c;
            }
            s_rem_k  = static_cast<int32_t>(rem - lt);
            s_prefix = pref | (chosen << shift);
            s_mask   = mask | (0xFFu << shift);
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_tau_idx = static_cast<int32_t>(s_prefix);
    }
    __syncthreads();

    // Evaluate exact FP32 score of s_tau_idx once for consistent (tau_score, tau_key, tau_idx).
    if (warp == 0) {
        const float sc = wb_eval_exact_128_wave32(
            q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w,
            q2x, q2y, q2z, q2w, q3x, q3y, q3z, q3w,
            w0, w1, w2, w3, wbalsa_rows, tail_rows, s_tau_idx, lane);
        if (lane == 0) {
            out_thresh->tau_score = sc;
            out_thresh->tau_key   = wb_f32_to_sortable_u32(sc);
            out_thresh->tau_idx   = s_tau_idx;
            out_thresh->active    = 1;
        }
    }
}

// ============================================================================
// Kernel 3: page_balsa_bucket_filter_kernel
//   - 256 threads = 8 Wave32 warps; 1 warp packs 1 uint32_t word (32 buckets).
//   - Zero atomics on active_mask_words; 100% coalesced 64 B FP8 centroid loads!
// ============================================================================

__global__ __launch_bounds__(kWBalsaBlockThreads, 4)
void page_balsa_bucket_filter_kernel(
    const float* __restrict__              q_heads,
    const float* __restrict__              q_pref_norms,
    const float* __restrict__              q_tail_norms,
    const float* __restrict__              w_heads,
    const PageBalsaBucket68* __restrict__  buckets,
    int                                    total_buckets,
    int                                    buckets_per_chunk,
    int                                    bucket_chunk_size,
    int                                    past_len,
    const int32_t* __restrict__            d_past_len,
    const WbalsaGvrThreshold* __restrict__ d_thresh,
    uint32_t* __restrict__                 active_mask_words,
    int32_t* __restrict__                  out_active_count,
    const int32_t* __restrict__            d_early_stop)
{
    if (wb_early_stopped(d_early_stop)) return;
    if (total_buckets <= 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 2; // 32 lanes * 2 dims = 64 prefix dims

    __shared__ float    s_q[4][64];
    __shared__ float    s_qp[4];
    __shared__ float    s_qt[4];
    __shared__ float    s_w[4];
    __shared__ uint32_t s_tau_key;
    __shared__ int32_t  s_active;

    for (int i = tid; i < 4 * 64; i += kWBalsaBlockThreads) {
        const int h = i >> 6;
        const int d = i & 63;
        s_q[h][d] = q_heads[h * 128 + d];
    }
    if (tid < 4) {
        s_qp[tid] = q_pref_norms[tid];
        s_qt[tid] = q_tail_norms[tid];
        s_w[tid]  = w_heads[tid];
    }
    if (tid == 0) {
        if (d_thresh != nullptr && d_thresh->active != 0) {
            s_active  = 1;
            s_tau_key = d_thresh->tau_key;
        } else {
            s_active  = 0;
            s_tau_key = 0u;
        }
    }
    __syncthreads();

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len  = eff_past + 1;
    int max_live_buckets = total_buckets;
    if (buckets_per_chunk > 0 && bucket_chunk_size > 0 && seq_len > 0) {
        const int n_chunks = (seq_len + bucket_chunk_size - 1) / bucket_chunk_size;
        const int64_t live = static_cast<int64_t>(n_chunks) * static_cast<int64_t>(buckets_per_chunk);
        if (live < static_cast<int64_t>(max_live_buckets)) {
            max_live_buckets = static_cast<int>(live);
        }
    }

    const int      n_words = (total_buckets + 31) >> 5;
    const bool     thresh_on = (s_active != 0);
    const uint32_t tau_key   = s_tau_key;

    const float q00 = s_q[0][d0], q01 = s_q[0][d0 + 1];
    const float q10 = s_q[1][d0], q11 = s_q[1][d0 + 1];
    const float q20 = s_q[2][d0], q21 = s_q[2][d0 + 1];
    const float q30 = s_q[3][d0], q31 = s_q[3][d0 + 1];
    const float qp0 = s_qp[0], qp1 = s_qp[1], qp2 = s_qp[2], qp3 = s_qp[3];
    const float qt0 = s_qt[0], qt1 = s_qt[1], qt2 = s_qt[2], qt3 = s_qt[3];
    const float w0  = s_w[0],  w1  = s_w[1],  w2  = s_w[2],  w3  = s_w[3];

    for (int word_idx = blockIdx.x * 8 + warp; word_idx < n_words; word_idx += gridDim.x * 8) {
        const int base_b = word_idx << 5;
        uint32_t out_mask = 0u;

        for (int bit = 0; bit < 32; ++bit) {
            const int b = base_b + bit;
            if (b >= max_live_buckets) {
                break;
            }
            if (!thresh_on) {
                if (lane == 0) out_mask |= (1u << bit);
                continue;
            }
            const PageBalsaBucket68* bk = buckets + static_cast<size_t>(b);
            uint8_t pair_fp8[2];
            wb_memcpy(pair_fp8, bk->center_p_fp8 + d0, 2);
            const float mu0 = wb_fp8_e4m3fn_code_to_f32(pair_fp8[0]);
            const float mu1 = wb_fp8_e4m3fn_code_to_f32(pair_fp8[1]);

            const float p00 = wb_fmul_rn(q00, mu0), p01 = wb_fmul_rn(q01, mu1);
            const float p10 = wb_fmul_rn(q10, mu0), p11 = wb_fmul_rn(q11, mu1);
            const float p20 = wb_fmul_rn(q20, mu0), p21 = wb_fmul_rn(q21, mu1);
            const float p30 = wb_fmul_rn(q30, mu0), p31 = wb_fmul_rn(q31, mu1);

            const float z0 = wb_allreduce_sum_w32(wb_fadd_rn(p00, p01));
            const float z1 = wb_allreduce_sum_w32(wb_fadd_rn(p10, p11));
            const float z2 = wb_allreduce_sum_w32(wb_fadd_rn(p20, p21));
            const float z3 = wb_allreduce_sum_w32(wb_fadd_rn(p30, p31));

            const float a0 = wb_allreduce_sum_w32(wb_fadd_rn(wb_abs_f32(p00), wb_abs_f32(p01)));
            const float a1 = wb_allreduce_sum_w32(wb_fadd_rn(wb_abs_f32(p10), wb_abs_f32(p11)));
            const float a2 = wb_allreduce_sum_w32(wb_fadd_rn(wb_abs_f32(p20), wb_abs_f32(p21)));
            const float a3 = wb_allreduce_sum_w32(wb_fadd_rn(wb_abs_f32(p30), wb_abs_f32(p31)));

            if (lane == 0) {
                uint16_t h_rad = 0u, h_tail = 0u;
                wb_memcpy(&h_rad,  &bk->radius_p_fp16, sizeof(uint16_t));
                wb_memcpy(&h_tail, &bk->max_tail_fp16, sizeof(uint16_t));
                const float rad_p  = wb_fp16_bits_to_f32(h_rad);
                const float max_t  = wb_fp16_bits_to_f32(h_tail);
                bool keep = true;
                if (wb_is_finite(rad_p) && wb_is_finite(max_t)) {
                    const float e0 = wb_f32_next_up_nonneg(wb_fadd_rn(
                        wb_f32_next_up_nonneg(wb_fmul_rn(qp0, rad_p)),
                        wb_f32_next_up_nonneg(wb_fmul_rn(qt0, max_t))));
                    const float e1 = wb_f32_next_up_nonneg(wb_fadd_rn(
                        wb_f32_next_up_nonneg(wb_fmul_rn(qp1, rad_p)),
                        wb_f32_next_up_nonneg(wb_fmul_rn(qt1, max_t))));
                    const float e2 = wb_f32_next_up_nonneg(wb_fadd_rn(
                        wb_f32_next_up_nonneg(wb_fmul_rn(qp2, rad_p)),
                        wb_f32_next_up_nonneg(wb_fmul_rn(qt2, max_t))));
                    const float e3 = wb_f32_next_up_nonneg(wb_fadd_rn(
                        wb_f32_next_up_nonneg(wb_fmul_rn(qp3, rad_p)),
                        wb_f32_next_up_nonneg(wb_fmul_rn(qt3, max_t))));
                    const float u_b = wb_combine_4head_upper_f32(
                        wb_head_upper_term_f32(z0, a0, e0, w0),
                        wb_head_upper_term_f32(z1, a1, e1, w1),
                        wb_head_upper_term_f32(z2, a2, e2, w2),
                        wb_head_upper_term_f32(z3, a3, e3, w3));
                    // Lossless bucket pruning: keep on ties (>=)!
                    keep = (wb_f32_to_sortable_u32(u_b) >= tau_key);
                }
                if (keep) {
                    out_mask |= (1u << bit);
                }
            }
        }

        if (lane == 0) {
            active_mask_words[word_idx] = out_mask;
            if (out_active_count != nullptr && out_mask != 0u) {
                atomicAdd(out_active_count, __popc(out_mask));
            }
        }
    }
}

// ============================================================================
// Kernel 4: wbalsa38_certified_filter_kernel
//   - 256 threads = 8 Wave32 warps; 2 half-waves (16 lanes each) per Wave32 ->
//     16 tokens per CTA iteration, 100% coalesced 32 B prefix reads!
//   - All shuffles are unconditional width-32 XOR (masks 8, 4, 2, 1 isolated).
//   - Overflow-safe wave-aggregated atomicAdd compaction.
// ============================================================================

__global__ __launch_bounds__(kWBalsaBlockThreads, 4)
void wbalsa38_certified_filter_kernel(
    const float* __restrict__              q_heads,
    const float* __restrict__              q_tail_norms,
    const float* __restrict__              w_heads,
    const WBalsa38Row* __restrict__        wbalsa_rows,
    const uint32_t* __restrict__           bucket_active_mask,
    const uint16_t* __restrict__           token_bucket_ids,
    const WbalsaGvrThreshold* __restrict__ d_thresh,
    int                                    past_len,
    const int32_t* __restrict__            d_past_len,
    int32_t* __restrict__                  survivor_idx,
    float* __restrict__                    survivor_upper,
    WbalsaFilterState* __restrict__        d_state,
    int                                    max_survivors,
    float                                  tensor_norm_scale,
    int                                    buckets_per_chunk,
    int                                    bucket_chunk_size,
    const int32_t* __restrict__            d_early_stop)
{
    if (wb_early_stopped(d_early_stop)) return;

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int hw_id   = lane >> 4;  // 0 or 1 (2 tokens per Wave32!)
    const int hw_lane = lane & 15;  // 0..15 -> 4 dims/lane = 64 prefix dims
    const int d0      = hw_lane * 4;

    __shared__ float    s_q[4][64];
    __shared__ float    s_qt[4];
    __shared__ float    s_w[4];
    __shared__ uint32_t s_tau_key;
    __shared__ int32_t  s_tau_idx;
    __shared__ int32_t  s_thresh_on;

    for (int i = tid; i < 4 * 64; i += kWBalsaBlockThreads) {
        const int h = i >> 6;
        const int d = i & 63;
        s_q[h][d] = q_heads[h * 128 + d];
    }
    if (tid < 4) {
        s_qt[tid] = q_tail_norms[tid];
        s_w[tid]  = w_heads[tid];
    }
    if (tid == 0) {
        if (d_thresh != nullptr && d_thresh->active != 0) {
            s_thresh_on = 1;
            s_tau_key   = d_thresh->tau_key;
            s_tau_idx   = d_thresh->tau_idx;
        } else {
            s_thresh_on = 0;
            s_tau_key   = 0u;
            s_tau_idx   = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
    const int seq_len  = eff_past + 1;
    if (seq_len <= 0) return;

    if (max_survivors <= 0) {
        if (blockIdx.x == 0 && tid == 0) {
            atomicExch(&d_state->overflow_flag, 1);
        }
        return;
    }

    const bool     thresh_on = (s_thresh_on != 0);
    const uint32_t tau_key   = s_tau_key;
    const int32_t  tau_idx   = s_tau_idx;
    const bool     use_bmask = (bucket_active_mask != nullptr &&
                                token_bucket_ids != nullptr &&
                                buckets_per_chunk > 0 &&
                                bucket_chunk_size > 0);

    // Load prefix query vectors into registers (64 dims = 4 floats per half-wave lane).
    const float q0x = s_q[0][d0 + 0], q0y = s_q[0][d0 + 1], q0z = s_q[0][d0 + 2], q0w = s_q[0][d0 + 3];
    const float q1x = s_q[1][d0 + 0], q1y = s_q[1][d0 + 1], q1z = s_q[1][d0 + 2], q1w = s_q[1][d0 + 3];
    const float q2x = s_q[2][d0 + 0], q2y = s_q[2][d0 + 1], q2z = s_q[2][d0 + 2], q2w = s_q[2][d0 + 3];
    const float q3x = s_q[3][d0 + 0], q3y = s_q[3][d0 + 1], q3z = s_q[3][d0 + 2], q3w = s_q[3][d0 + 3];
    const float qt0 = s_qt[0], qt1 = s_qt[1], qt2 = s_qt[2], qt3 = s_qt[3];
    const float w0  = s_w[0],  w1  = s_w[1],  w2  = s_w[2],  w3  = s_w[3];

    const int stride = gridDim.x * 16;
    const int j_start = blockIdx.x * 16 + warp * 2;
    const int limit_base = ((seq_len + 1) & ~1); // ensures both half-waves iterate uniformly!

    for (int j_base = j_start; j_base < limit_base; j_base += stride) {
        const int j = j_base + hw_id;
        bool active_tok = (j < seq_len);
        bool skip_load  = !active_tok;

        if (active_tok && use_bmask && thresh_on) {
            uint16_t bid = 0u;
            wb_memcpy(&bid, token_bucket_ids + static_cast<size_t>(j), sizeof(uint16_t));
            const int b_global = (j / bucket_chunk_size) * buckets_per_chunk + static_cast<int>(bid);
            const uint32_t word = bucket_active_mask[b_global >> 5];
            if (((word >> (b_global & 31)) & 1u) == 0u) {
                active_tok = false;
                skip_load  = true;
            }
        }

        // Fast bypass when GVR threshold is inactive: emit all valid tokens directly!
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint8_t flags = 0u;
        uint8_t fp8_tail = 0u;

        if (!skip_load && thresh_on) {
            const WBalsa38Row* row = wbalsa_rows + static_cast<size_t>(j);
            uint16_t packed = 0u;
            uint16_t h_sc   = 0u;
            wb_memcpy(&packed,   row->prefix_i4 + hw_lane * 2, sizeof(uint16_t));
            wb_memcpy(&h_sc,     &row->prefix_sc[hw_lane >> 3], sizeof(uint16_t));
            wb_memcpy(&fp8_tail, &row->tail_norm_fp8, sizeof(uint8_t));
            wb_memcpy(&flags,    &row->flags, sizeof(uint8_t));

            const float sc_raw = wb_fp16_bits_to_f32(h_sc);
            const float sc     = (sc_raw > 0.0f && wb_is_finite(sc_raw)) ? sc_raw : 0.0f;
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * sc;

            const float m0x = wb_fmul_rn(q0x, k0), m0y = wb_fmul_rn(q0y, k1), m0z = wb_fmul_rn(q0z, k2), m0w = wb_fmul_rn(q0w, k3);
            const float m1x = wb_fmul_rn(q1x, k0), m1y = wb_fmul_rn(q1y, k1), m1z = wb_fmul_rn(q1z, k2), m1w = wb_fmul_rn(q1w, k3);
            const float m2x = wb_fmul_rn(q2x, k0), m2y = wb_fmul_rn(q2y, k1), m2z = wb_fmul_rn(q2z, k2), m2w = wb_fmul_rn(q2w, k3);
            const float m3x = wb_fmul_rn(q3x, k0), m3y = wb_fmul_rn(q3y, k1), m3z = wb_fmul_rn(q3z, k2), m3w = wb_fmul_rn(q3w, k3);

            p0 = wb_fadd_rn(wb_fadd_rn(m0x, m0y), wb_fadd_rn(m0z, m0w));
            p1 = wb_fadd_rn(wb_fadd_rn(m1x, m1y), wb_fadd_rn(m1z, m1w));
            p2 = wb_fadd_rn(wb_fadd_rn(m2x, m2y), wb_fadd_rn(m2z, m2w));
            p3 = wb_fadd_rn(wb_fadd_rn(m3x, m3y), wb_fadd_rn(m3z, m3w));

            a0 = wb_fadd_rn(wb_fadd_rn(wb_abs_f32(m0x), wb_abs_f32(m0y)),
                            wb_fadd_rn(wb_abs_f32(m0z), wb_abs_f32(m0w)));
            a1 = wb_fadd_rn(wb_fadd_rn(wb_abs_f32(m1x), wb_abs_f32(m1y)),
                            wb_fadd_rn(wb_abs_f32(m1z), wb_abs_f32(m1w)));
            a2 = wb_fadd_rn(wb_fadd_rn(wb_abs_f32(m2x), wb_abs_f32(m2y)),
                            wb_fadd_rn(wb_abs_f32(m2z), wb_abs_f32(m2w)));
            a3 = wb_fadd_rn(wb_fadd_rn(wb_abs_f32(m3x), wb_abs_f32(m3y)),
                            wb_fadd_rn(wb_abs_f32(m3z), wb_abs_f32(m3w)));
        }

        // Unconditional width-32 isolated half-wave reductions (0 divergence hazard!).
        const float z0 = wb_halfwave_sum_w32(p0);
        const float z1 = wb_halfwave_sum_w32(p1);
        const float z2 = wb_halfwave_sum_w32(p2);
        const float z3 = wb_halfwave_sum_w32(p3);
        const float sa0 = wb_halfwave_sum_w32(a0);
        const float sa1 = wb_halfwave_sum_w32(a1);
        const float sa2 = wb_halfwave_sum_w32(a2);
        const float sa3 = wb_halfwave_sum_w32(a3);

        bool  keep  = false;
        float u_val = wb_u32_to_f32(0x7F800000u);
        if (hw_lane == 0 && active_tok) {
            if (!thresh_on) {
                keep = true;
            } else if ((flags & (wbalsa::kWBalsaFlagTailOverflow | wbalsa::kWBalsaFlagOodVault)) != 0u) {
                keep  = true;
                u_val = wb_u32_to_f32(0x7F800000u);
            } else {
                float k_tail_ceil = 0.0f;
                if ((flags & wbalsa::kWBalsaFlagTailZero) == 0u) {
                    k_tail_ceil = wb_fmul_rn(wb_fp8_e4m3fn_code_to_f32(fp8_tail), tensor_norm_scale);
                }
                if (!wb_is_finite(k_tail_ceil)) {
                    keep  = true;
                    u_val = wb_u32_to_f32(0x7F800000u);
                } else {
                    u_val = wb_combine_4head_upper_f32(
                        wb_head_upper_term_f32(z0, sa0, wb_fmul_rn(qt0, k_tail_ceil), w0),
                        wb_head_upper_term_f32(z1, sa1, wb_fmul_rn(qt1, k_tail_ceil), w1),
                        wb_head_upper_term_f32(z2, sa2, wb_fmul_rn(qt2, k_tail_ceil), w2),
                        wb_head_upper_term_f32(z3, sa3, wb_fmul_rn(qt3, k_tail_ceil), w3));
                    const uint32_t u_key = wb_f32_to_sortable_u32(u_val);
                    // Exact strict total order (score DESC, idx ASC) -> 0.000% FN!
                    keep = (u_key > tau_key) || (u_key == tau_key && j <= tau_idx);
                }
            }
        }

        // Wave-coalesced overflow-safe compaction (at most 1 atomicAdd per Wave32!).
        const uint32_t mask = wb_ballot_w32(keep ? 1 : 0);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            const int n_emit = __popc(mask);
            int base_slot = 0;
            if (lane == leader) {
                base_slot = atomicAdd(&d_state->survivor_count, n_emit);
                if (base_slot < 0 || base_slot >= max_survivors ||
                    n_emit > max_survivors - base_slot)
                {
                    atomicExch(&d_state->overflow_flag, 1);
                }
            }
            base_slot = wb_shfl_i32_w32(base_slot, leader);
            if (keep) {
                const uint32_t before = mask & ((1u << lane) - 1u);
                const int slot = base_slot + __popc(before);
                if (slot >= 0 && slot < max_survivors) {
                    survivor_idx[slot] = j;
                    if (survivor_upper != nullptr) {
                        survivor_upper[slot] = u_val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 5: wbalsa38_exact_tail_refine_kernel
//   - 256 threads = 8 Wave32 warps; 1 Wave32 per survivor row (lanes 0..15 load
//     VRAM prefix [0..63], lanes 16..31 load host-RAM tail [64..127]!).
//   - Automatically falls back to exact full scan [0..seq_len) if
//     d_state == nullptr or d_state->overflow_flag != 0!
//   - Emits StreamIndex ScorePair-compatible (sortable_u32 key, int32_t idx).
// ============================================================================

__global__ __launch_bounds__(kWBalsaBlockThreads, 4)
void wbalsa38_exact_tail_refine_kernel(
    const float* __restrict__             q_heads,
    const float* __restrict__             w_heads,
    const WBalsa38Row* __restrict__       wbalsa_rows,
    const WBalsaTail36Row* __restrict__   tail_rows,
    const int32_t* __restrict__           survivor_idx,
    const WbalsaFilterState* __restrict__ d_state,
    int                                   past_len,
    const int32_t* __restrict__           d_past_len,
    int                                   max_survivors,
    uint32_t* __restrict__                out_keys,
    int32_t* __restrict__                 out_idx,
    float* __restrict__                   out_scores,
    int32_t* __restrict__                 out_count,
    int32_t* __restrict__                 out_truncated,
    int                                   out_cap,
    const int32_t* __restrict__           d_early_stop)
{
    if (wb_early_stopped(d_early_stop)) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    __shared__ float   s_q[4][128];
    __shared__ float   s_w[4];
    __shared__ int32_t s_n_eval;
    __shared__ int32_t s_full_scan;

    for (int i = tid; i < 4 * 128; i += kWBalsaBlockThreads) {
        s_q[i >> 7][i & 127] = q_heads[i];
    }
    if (tid < 4) {
        s_w[tid] = w_heads[tid];
    }
    if (tid == 0) {
        const int eff_past = (d_past_len != nullptr) ? *d_past_len : past_len;
        const int seq_len  = eff_past + 1;
        const bool full = (d_state == nullptr) || (d_state->overflow_flag != 0);
        int n_eval = 0;
        if (full) {
            n_eval = (seq_len > 0) ? seq_len : 0;
        } else {
            const int sc = d_state->survivor_count;
            n_eval = (sc < 0) ? 0 : ((sc > max_survivors) ? max_survivors : sc);
        }
        s_full_scan = full ? 1 : 0;
        s_n_eval    = n_eval;
        if (blockIdx.x == 0) {
            if (out_count != nullptr) {
                *out_count = (n_eval < out_cap) ? n_eval : out_cap;
            }
            if (out_truncated != nullptr) {
                *out_truncated = (n_eval > out_cap) ? 1 : 0;
            }
        }
    }
    __syncthreads();

    const int  n_eval    = (s_n_eval < out_cap) ? s_n_eval : out_cap;
    const bool full_scan = (s_full_scan != 0);
    if (n_eval <= 0) return;

    const float q0x = s_q[0][d0 + 0], q0y = s_q[0][d0 + 1], q0z = s_q[0][d0 + 2], q0w = s_q[0][d0 + 3];
    const float q1x = s_q[1][d0 + 0], q1y = s_q[1][d0 + 1], q1z = s_q[1][d0 + 2], q1w = s_q[1][d0 + 3];
    const float q2x = s_q[2][d0 + 0], q2y = s_q[2][d0 + 1], q2z = s_q[2][d0 + 2], q2w = s_q[2][d0 + 3];
    const float q3x = s_q[3][d0 + 0], q3y = s_q[3][d0 + 1], q3z = s_q[3][d0 + 2], q3w = s_q[3][d0 + 3];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    const int step = gridDim.x * 8;
    for (int s = blockIdx.x * 8 + warp; s < n_eval; s += step) {
        const int32_t tok_idx = full_scan ? s : survivor_idx[s];
        const float sc = wb_eval_exact_128_wave32(
            q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w,
            q2x, q2y, q2z, q2w, q3x, q3y, q3z, q3w,
            w0, w1, w2, w3, wbalsa_rows, tail_rows, tok_idx, lane);
        if (lane == 0) {
            out_keys[s] = wb_f32_to_sortable_u32(sc);
            out_idx[s]  = tok_idx;
            if (out_scores != nullptr) {
                out_scores[s] = sc;
            }
        }
    }
}

} // namespace

// ============================================================================
// Host Launch Wrappers (Zero Host Syncs, HIP-Graph-Capture Safe!)
// ============================================================================

static inline int wb_grid_for_warps(int work_items, int max_blocks = 512) noexcept {
    if (work_items <= 0) return 1;
    const int need = (work_items + 7) / 8;
    return (need < max_blocks) ? need : max_blocks;
}

void launch_wbalsa38_pack_store(
    const float*     k_raw,
    const float*     tk_matrix,
    WBalsa38Row*     out_rows,
    WBalsaTail36Row* out_tails,
    uint16_t*        out_bucket_ids,
    const float*     global_mean_p,
    int              pos_base,
    int              M,
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM  stream,
    const int32_t*   d_early_stop,
    uint8_t          extra_flags)
{
    if (M <= 0 || k_raw == nullptr || out_rows == nullptr) return;
    const int grid = wb_grid_for_warps(M, 256);
    wbalsa38_pack_store_kernel<<<grid, kWBalsaBlockThreads, 0, stream>>>(
        k_raw, tk_matrix, out_rows, out_tails, out_bucket_ids, global_mean_p,
        pos_base, nullptr, M, params.tensor_norm_scale,
        params.rwht_seed_p, params.rwht_seed_t, extra_flags, d_early_stop);
}

void launch_wbalsa38_pack_store_dpos(
    const float*     k_raw,
    const float*     tk_matrix,
    WBalsa38Row*     out_rows,
    WBalsaTail36Row* out_tails,
    uint16_t*        out_bucket_ids,
    const float*     global_mean_p,
    const int32_t*   d_pos_ptr,
    int              M,
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM  stream,
    const int32_t*   d_early_stop,
    uint8_t          extra_flags)
{
    if (M <= 0 || k_raw == nullptr || out_rows == nullptr || d_pos_ptr == nullptr) return;
    const int grid = wb_grid_for_warps(M, 256);
    wbalsa38_pack_store_kernel<<<grid, kWBalsaBlockThreads, 0, stream>>>(
        k_raw, tk_matrix, out_rows, out_tails, out_bucket_ids, global_mean_p,
        0, d_pos_ptr, M, params.tensor_norm_scale,
        params.rwht_seed_p, params.rwht_seed_t, extra_flags, d_early_stop);
}

void launch_wbalsa38_gvr_seed_threshold(
    const float*           q_heads,
    const float*           w_heads,
    const WBalsa38Row*     wbalsa_rows,
    const WBalsaTail36Row* tail_rows,
    const int32_t*         seed_indices,
    int                    num_seeds,
    int                    past_len,
    int                    topk,
    WbalsaGvrThreshold*    out_thresh,
    WBALSA_K_STREAM        stream,
    const int32_t*         d_past_len,
    const int32_t*         d_early_stop)
{
    if (q_heads == nullptr || w_heads == nullptr || wbalsa_rows == nullptr ||
        seed_indices == nullptr || out_thresh == nullptr)
    {
        return;
    }
    wbalsa38_gvr_seed_threshold_kernel<<<1, kWBalsaBlockThreads, 0, stream>>>(
        q_heads, w_heads, wbalsa_rows, tail_rows, seed_indices,
        num_seeds, past_len, d_past_len, topk, out_thresh, d_early_stop);
}

void launch_page_balsa_bucket_filter(
    const float*              q_heads,
    const float*              q_pref_norms,
    const float*              q_tail_norms,
    const float*              w_heads,
    const PageBalsaBucket68*  buckets,
    int                       total_buckets,
    int                       past_len,
    const WbalsaGvrThreshold* d_thresh,
    uint32_t*                 active_mask_words,
    int32_t*                  out_active_count,
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM           stream,
    const int32_t*            d_past_len,
    const int32_t*            d_early_stop)
{
    if (total_buckets <= 0 || q_heads == nullptr || q_pref_norms == nullptr ||
        q_tail_norms == nullptr || w_heads == nullptr || buckets == nullptr ||
        active_mask_words == nullptr)
    {
        return;
    }
    const int n_words = (total_buckets + 31) >> 5;
    const int grid = wb_grid_for_warps(n_words, 256);
    page_balsa_bucket_filter_kernel<<<grid, kWBalsaBlockThreads, 0, stream>>>(
        q_heads, q_pref_norms, q_tail_norms, w_heads, buckets,
        total_buckets, params.buckets_per_chunk, params.bucket_chunk_size,
        past_len, d_past_len, d_thresh, active_mask_words, out_active_count, d_early_stop);
}

void launch_wbalsa38_certified_filter(
    const float*              q_heads,
    const float*              q_tail_norms,
    const float*              w_heads,
    const WBalsa38Row*        wbalsa_rows,
    const uint32_t*           bucket_active_mask,
    const uint16_t*           token_bucket_ids,
    const WbalsaGvrThreshold* d_thresh,
    int                       past_len,
    int32_t*                  survivor_idx,
    float*                    survivor_upper,
    WbalsaFilterState*        d_state,
    const WbalsaFilterParams& params,
    WBALSA_K_STREAM           stream,
    const int32_t*            d_past_len,
    const int32_t*            d_early_stop)
{
    if (q_heads == nullptr || q_tail_norms == nullptr || w_heads == nullptr ||
        wbalsa_rows == nullptr || d_state == nullptr)
    {
        return;
    }
    if (params.max_survivors > 0 && survivor_idx == nullptr) {
        return;
    }
    const int grid = wb_grid_for_warps((past_len > 0 ? past_len : 4096) / 2 + 1, 512);
    wbalsa38_certified_filter_kernel<<<grid, kWBalsaBlockThreads, 0, stream>>>(
        q_heads, q_tail_norms, w_heads, wbalsa_rows,
        bucket_active_mask, token_bucket_ids, d_thresh,
        past_len, d_past_len, survivor_idx, survivor_upper, d_state,
        params.max_survivors, params.tensor_norm_scale,
        params.buckets_per_chunk, params.bucket_chunk_size, d_early_stop);
}

void launch_wbalsa38_exact_tail_refine(
    const float*             q_heads,
    const float*             w_heads,
    const WBalsa38Row*       wbalsa_rows,
    const WBalsaTail36Row*   tail_rows,
    const int32_t*           survivor_idx,
    const WbalsaFilterState* d_state,
    int                      past_len,
    int                      max_survivors,
    uint32_t*                out_keys,
    int32_t*                 out_idx,
    float*                   out_scores,
    int32_t*                 out_count,
    int32_t*                 out_truncated,
    int                      out_cap,
    WBALSA_K_STREAM          stream,
    const int32_t*           d_past_len,
    const int32_t*           d_early_stop)
{
    if (q_heads == nullptr || w_heads == nullptr || wbalsa_rows == nullptr ||
        out_keys == nullptr || out_idx == nullptr || out_cap <= 0)
    {
        return;
    }
    const int est_work = (d_state == nullptr)
        ? (past_len > 0 ? past_len + 1 : 4096)
        : (max_survivors > 0 ? max_survivors : 256);
    const int grid = wb_grid_for_warps(est_work, 512);
    wbalsa38_exact_tail_refine_kernel<<<grid, kWBalsaBlockThreads, 0, stream>>>(
        q_heads, w_heads, wbalsa_rows, tail_rows, survivor_idx, d_state,
        past_len, d_past_len, max_survivors,
        out_keys, out_idx, out_scores, out_count, out_truncated, out_cap, d_early_stop);
}

} // namespace wbalsa_gpu
} // namespace nemochonk
} // namespace hf
