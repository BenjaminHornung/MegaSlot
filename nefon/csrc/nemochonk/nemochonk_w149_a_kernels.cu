// ============================================================================
// WAVE-149-A: Standalone gfx1100 Wave32 HIP Kernel TU
//   1. w149a_parseval_wht64_nope_qk_kernel (H180A Parseval WHT-64 Fused
//      NoPE-DSA Q·K^T, 27 B/key = 4.74x compression, 4.5 VGPR/key 2b+scale,
//      STRICT fail-closed on RoPE layers!)
//   2. w149a_valu_remez_exp_silu_kernel    (V24-B Range-Reduced Remez deg 5/7
//      exp(-x) [0 SFU], Even Remez deg 6 SiLU(x) [5 VALU, 0 SFU], and
//      Unreduced Wide-Tail Pade [3/4] exp(-x) on [0, 16])
//
// Targets gfx1100 with STRICTLY 0 VGPR spills, 0 SGPR spills, 0 B private seg,
// 0 B LDS. Pure additive standalone TU — ZERO overlap with nemochonk_kernels.cu
// or nemochonk_engine.cu. All flags default "0" in settings_registry.hpp.
// ============================================================================

#include "nemochonk_w149_a_parseval_wht_and_remez.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w149a {

namespace {

// Portable device binary16 -> binary32 without relying on extra headers
__device__ __forceinline__ float w149a_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

// Register-only Lloyd-Max 2-bit lookup (0 B private/stack memory!)
__device__ __forceinline__ float w149a_code2_level(uint32_t c) noexcept {
    return (c == 0u) ? -1.51041709f
         : (c == 1u) ? -0.45278004f
         : (c == 2u) ?  0.45278004f
                     :  1.51041709f;
}

__device__ __forceinline__ float w149a_wave32_sum_f32(float v) noexcept {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Exact orthonormal Wave32 WHT-64 butterfly (2 elems/lane, 0 B LDS, 0 spills!)
__device__ __forceinline__ void w149a_wave32_wht64(float& v0, float& v1, int lane) noexcept {
    // Stage 0 (stride 1): in-lane pair butterfly
    {
        const float a = v0 + v1;
        const float b = v0 - v1;
        v0 = a;
        v1 = b;
    }
    // Stages 1..5 (strides 2, 4, 8, 16, 32): Wave32 shuffle xor 1, 2, 4, 8, 16
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int mask = 1 << s;
        const float o0 = __shfl_xor(v0, mask, 32);
        const float o1 = __shfl_xor(v1, mask, 32);
        const bool upper = (lane & mask) != 0;
        v0 = upper ? (o0 - v0) : (v0 + o0);
        v1 = upper ? (o1 - v1) : (v1 + o1);
    }
    v0 *= 0.125f;
    v1 *= 0.125f;
}

// Zero-SFU IEEE-754 power-of-two scaling: 2^(-k)
__device__ __forceinline__ float w149a_ldexp_neg_k_f32(float x, int k) noexcept {
    if (k >= 127) return 0.0f;
    const uint32_t pow2_bits = static_cast<uint32_t>(127 - k) << 23;
    return x * __uint_as_float(pow2_bits);
}

// V24-B Range-Reduced Remez deg 5 for exp(-x) on [0, 8], 0 SFU ops
__device__ __forceinline__ float w149a_exp_neg_remez5_f32(float x) noexcept {
    const float kf_raw = floorf(x * 1.44269504088896340736f);
    int k = static_cast<int>(kf_raw);
    float r = fmaf(-kf_raw, 0.693145751953125f, x);
    r = fmaf(-kf_raw, 1.428606765330187045e-06f, r);
    if (r < 0.0f) {
        r += 0.6931471805599453f;
        --k;
    }
    float p = -5.92634115554676945310e-03f;
    p = fmaf(p, r,  3.99097338844335808447e-02f);
    p = fmaf(p, r, -1.66057036670917446310e-01f);
    p = fmaf(p, r,  4.99903238659985038420e-01f);
    p = fmaf(p, r, -9.99994354816524858083e-01f);
    p = fmaf(p, r,  9.99999946555413339818e-01f);
    return w149a_ldexp_neg_k_f32(p, k);
}

// V24-B Range-Reduced Remez deg 7 for exp(-x) on [0, 8], 0 SFU ops
__device__ __forceinline__ float w149a_exp_neg_remez7_f32(float x) noexcept {
    const float kf_raw = floorf(x * 1.44269504088896340736f);
    int k = static_cast<int>(kf_raw);
    float r = fmaf(-kf_raw, 0.693145751953125f, x);
    r = fmaf(-kf_raw, 1.428606765330187045e-06f, r);
    if (r < 0.0f) {
        r += 0.6931471805599453f;
        --k;
    }
    float p = -1.40885168002934553181e-04f;
    p = fmaf(p, r,  1.32810313831060898438e-03f);
    p = fmaf(p, r, -8.29884376752731610638e-03f);
    p = fmaf(p, r,  4.16556913306392131943e-02f);
    p = fmaf(p, r, -1.66664758773022982424e-01f);
    p = fmaf(p, r,  4.99999836626876779993e-01f);
    p = fmaf(p, r, -9.99999994662392132345e-01f);
    p = fmaf(p, r,  9.99999999971376158933e-01f);
    return w149a_ldexp_neg_k_f32(p, k);
}

// V24-B Even-Reduced Remez deg 6 for SiLU(x) on [-6, 6]: 5 VALU ops, 0 SFU ops
__device__ __forceinline__ float w149a_silu_remez6_even_f32(float x) noexcept {
    const float u = x * x;
    float p = fmaf( 7.37518280801993617288e-05f, u, -5.70958677963711694425e-03f);
    p       = fmaf(p, u,  1.92883984348892041470e-01f);
    p       = fmaf(p, u,  3.87240532828264222724e-02f);
    return fmaf(0.5f, x, p);
}

// V24-B Unreduced wide-tail Pade [3/4] for exp(-x) on [0, 16] (0 real poles)
__device__ __forceinline__ float w149a_exp_neg_pade34_f32(float x) noexcept {
    float num = fmaf(-4.76190476190476233e-03f, x,  7.14285714285714246e-02f);
    num       = fmaf(num, x, -4.28571428571428548e-01f);
    num       = fmaf(num, x,  1.0f);

    float den = fmaf( 1.19047619047619058e-03f, x,  1.90476190476190493e-02f);
    den       = fmaf(den, x,  1.42857142857142849e-01f);
    den       = fmaf(den, x,  5.71428571428571397e-01f);
    den       = fmaf(den, x,  1.0f);
    return num / den;
}

}  // namespace

// ----------------------------------------------------------------------------
// Kernel 1: H180A Parseval WHT-64 Fused NoPE-DSA Q·K^T
//
// Launch geometry: <<<num_pages, 32>>> (1 Wave32 per page of 64 keys).
//   - Transforms q ONCE per Wave32 (or skips when q_already_wht != 0).
//   - Dots directly against 27 B/key packed transform-domain keys (16 B 2-bit
//     Lloyd-Max + 2 B FP16 scale + 3 x (1 B idx + 2 B FP16 outlier)).
//   - ZERO inverse key transforms, ZERO LDS, ZERO VGPR/SGPR spills!
//   - STRICT FAIL-CLOSED: if is_rope != 0, writes out_reject_flag = 1 and exits.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 8)
void w149a_parseval_wht64_nope_qk_kernel(
    const float* __restrict__   q_vec,            // [64] FP32 query (spatial or pre-WHT)
    const uint8_t* __restrict__ packed_keys_27b,  // [num_pages * 64 * 27] bytes
    float* __restrict__         out_logits,       // [num_pages * 64] FP32 logits
    int* __restrict__           out_reject_flag,  // optional scalar status (1=RoPE reject)
    int                         num_pages,
    int                         is_rope,
    int                         q_already_wht)
{
    const int lane = static_cast<int>(threadIdx.x);
    if (is_rope != 0) {
        if (blockIdx.x == 0 && lane == 0 && out_reject_flag != nullptr) {
            *out_reject_flag = static_cast<int>(ParsevalRejectReason::RejectRoPEParsevalBreak);
        }
        return;
    }

    const int page = static_cast<int>(blockIdx.x);
    if (page >= num_pages) return;

    if (page == 0 && lane == 0 && out_reject_flag != nullptr) {
        *out_reject_flag = static_cast<int>(ParsevalRejectReason::None);
    }

    // Load 2 query elements per lane covering all 64 dimensions
    float qv0 = q_vec[2 * lane];
    float qv1 = q_vec[2 * lane + 1];
    if (q_already_wht == 0) {
        w149a_wave32_wht64(qv0, qv1, lane);
    }

    const int byte_off = lane >> 1;
    const int bit_shift = (lane & 1) * 4;
    const size_t base_key = static_cast<size_t>(page) * kKeysPerPage;

    for (int k = 0; k < static_cast<int>(kKeysPerPage); ++k) {
        const size_t k_idx = base_key + static_cast<size_t>(k);
        const uint8_t* kp = packed_keys_27b + k_idx * kKey27Bytes;

        const uint32_t packed = static_cast<uint32_t>(kp[byte_off]);
        const uint32_t c0 = (packed >> bit_shift) & 0x3u;
        const uint32_t c1 = (packed >> (bit_shift + 2)) & 0x3u;

        const float partial = qv0 * w149a_code2_level(c0) +
                              qv1 * w149a_code2_level(c1);
        float dot = w149a_wave32_sum_f32(partial);

        const uint16_t scale_h = static_cast<uint16_t>(kp[16]) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(kp[17]) << 8);
        const float scale = w149a_fp16_to_fp32(scale_h);
        dot *= scale;

        // 3 exact FP16 salient outlier corrections (0 B LDS via Wave32 __shfl)
        #pragma unroll
        for (int m = 0; m < static_cast<int>(kNumOutliers); ++m) {
            const uint32_t idx = static_cast<uint32_t>(kp[18 + m]) & 63u;
            const int src_lane = static_cast<int>(idx >> 1);
            const float qo0 = __shfl(qv0, src_lane, 32);
            const float qo1 = __shfl(qv1, src_lane, 32);
            const float q_at = ((idx & 1u) != 0u) ? qo1 : qo0;

            const int off = 21 + 2 * m;
            const uint16_t exc_h = static_cast<uint16_t>(kp[off]) |
                                   static_cast<uint16_t>(static_cast<uint16_t>(kp[off + 1]) << 8);
            const float exc_val = w149a_fp16_to_fp32(exc_h);

            const uint32_t exc_byte = static_cast<uint32_t>(kp[idx >> 2]);
            const uint32_t exc_code = (exc_byte >> ((idx & 3u) * 2u)) & 0x3u;
            const float q_deq = scale * w149a_code2_level(exc_code);
            dot += q_at * (exc_val - q_deq);
        }

        if (lane == 0) {
            out_logits[k_idx] = dot;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: V24-B gfx1100 VALU Minimax Remez exp(-x) / SiLU(x) / Pade [3/4]
//
// mode:
//   0 = Remez deg 5 range-reduced exp(-x) on [0, 8]   (0 SFU)
//   1 = Remez deg 7 range-reduced exp(-x) on [0, 8]   (0 SFU)
//   2 = Even Remez deg 6 SiLU(x) on [-6, 6]           (5 VALU, 0 SFU)
//   3 = Unreduced wide-tail Pade [3/4] exp(-x) [0,16] (0 real poles)
//
// Launch geometry: <<<ceil(n/256), 256>>>. 0 B LDS, 0/0 spills, 0 B priv.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void w149a_valu_remez_exp_silu_kernel(
    const float* __restrict__ x_in,
    float* __restrict__       y_out,
    int                       n,
    int                       mode)
{
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx >= n) return;
    const float x = x_in[idx];
    float y = 0.0f;
    if (mode == 0) {
        y = w149a_exp_neg_remez5_f32(x);
    } else if (mode == 1) {
        y = w149a_exp_neg_remez7_f32(x);
    } else if (mode == 2) {
        y = w149a_silu_remez6_even_f32(x);
    } else {
        y = w149a_exp_neg_pade34_f32(x);
    }
    y_out[idx] = y;
}

}  // namespace w149a
}  // namespace nemochonk
}  // namespace hf
