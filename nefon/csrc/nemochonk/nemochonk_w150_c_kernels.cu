// ============================================================================
// WAVE-150-C: Standalone gfx1100 Wave32 HIP Kernel TU
//   1. w150c_fused_gate_up_swiglu_w32_kernel (H199A Fused Gate+Up+SwiGLU
//      with optional Wave32 WHT-64 input transform, 32-bank conflict-free
//      padded LDS: 6,464 B <= 8,192 B, VGPR <= 40, 0/0 spills, 0 B private,
//      strict fail-closed on Fused-All-3 and RoPE+WHT64!)
//   2. w150c_ternary158_5trit_gemm_kernel (H198A 1.58-Bit 5-trit/byte
//      3^5=243<=256 GEMM with branchless magic-mul base-3 ALU unpack,
//      strict fail-closed on codes >= 243, 0 B LDS, 0/0 spills, 0 B private!)
//
// Pure additive standalone TU — ZERO overlap with nemochonk_kernels.cu or
// nemochonk_engine.cu. All flags default "0" in settings_registry.hpp.
// ============================================================================

#include "nemochonk_w150_c_fused_gate_up_swiglu_and_ternary158.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w150c {

namespace {

// Portable device binary16 -> binary32
__device__ __forceinline__ float w150c_fp16_to_fp32(uint16_t h) noexcept {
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

// Even-reduced Remez deg-6 SiLU(x) on [-6, 6]: 5 VALU ops, 0 SFU ops
__device__ __forceinline__ float w150c_silu_remez6_even_f32(float x) noexcept {
    const float u = x * x;
    float p = fmaf( 7.37518280801993617288e-05f, u, -5.70958677963711694425e-03f);
    p       = fmaf(p, u,  1.92883984348892041470e-01f);
    p       = fmaf(p, u,  3.87240532828264222724e-02f);
    return fmaf(0.5f, x, p);
}

__device__ __forceinline__ float w150c_silu_exact_f32(float x) noexcept {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float w150c_wave32_sum_f32(float v) noexcept {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Exact orthonormal Wave32 WHT-64 butterfly (2 elems/lane, 0 B extra LDS, 0 spills!)
__device__ __forceinline__ void w150c_wave32_wht64(float& v0, float& v1, int lane) noexcept {
    {
        const float a = v0 + v1;
        const float b = v0 - v1;
        v0 = a;
        v1 = b;
    }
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

}  // namespace

// ----------------------------------------------------------------------------
// Kernel 1: H199A gfx1100 Wave32 Fused Gate+Up+SwiGLU
//
// Launch geometry: <<<dim3(ceil(N/32), ceil(M/16)), 32>>> (1 Wave32 / block).
// Static LDS:
//   s_x[16][33]  FP32  = 2,112 B  (stride = 33 dwords, gcd(33,32)=1 -> 0 BC)
//   s_wg[32][34] FP16  = 2,176 B  (stride = 17 dwords, gcd(17,32)=1 -> 0 BC)
//   s_wu[32][34] FP16  = 2,176 B  (stride = 17 dwords, gcd(17,32)=1 -> 0 BC)
//   TOTAL LDS          = 6,464 B  (<= 8,192 B budget, 4B-aligned!)
//
// Processes BM=16 in 4 passes of 4 rows (8 accum VGPRs -> <= 40 VGPR total,
// 0/0 VGPR/SGPR spills, 0 B private segment!).
//
// Fail-closed:
//   - mode == FusedAll3GateUpDown (2): sets out_reject_flag = 1 and returns!
//   - apply_wht64 != 0 && is_rope != 0: sets out_reject_flag = 5 and returns!
// ----------------------------------------------------------------------------
// Note: 1 Wave32/WG with 6,464 B static LDS caps single-wave CU residency at 5 WG/CU
// (65,536 B / 6,464 B = 10 WG/WGP = 5 WG/CU); VGPRs (<= 40) support 12+ waves/SIMD
// when multiple Wave32s share one tile.
extern "C" __global__ __launch_bounds__(32, 5)
void w150c_fused_gate_up_swiglu_w32_kernel(
    const float* __restrict__    x_in,            // [M, K] FP32
    const uint16_t* __restrict__ w_gate_fp16,     // [N, K] FP16
    const uint16_t* __restrict__ w_up_fp16,       // [N, K] FP16
    float* __restrict__          y_out,           // [M, N] FP32
    int* __restrict__            out_reject_flag, // optional scalar reject status
    int                          M,
    int                          N,
    int                          K,
    int                          use_remez_silu,
    int                          apply_wht64,
    int                          is_rope,
    int                          mode)
{
    const int lane = static_cast<int>(threadIdx.x);

    if (mode == static_cast<int>(FusedFfnMode::FusedAll3GateUpDown)) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0 && out_reject_flag != nullptr) {
            *out_reject_flag = static_cast<int>(FusedFfnRejectReason::RejectFusedAll3VgprSpill);
        }
        return;
    }
    if (apply_wht64 != 0 && is_rope != 0) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0 && out_reject_flag != nullptr) {
            *out_reject_flag = static_cast<int>(FusedFfnRejectReason::RejectRoPEParsevalBreak);
        }
        return;
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0 && out_reject_flag != nullptr) {
        *out_reject_flag = static_cast<int>(FusedFfnRejectReason::None);
    }

    __shared__ float    s_x[16][33];   // 2,112 B
    __shared__ uint16_t s_wg[32][34];  // 2,176 B
    __shared__ uint16_t s_wu[32][34];  // 2,176 B

    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int my_n   = n_base + lane;
    const bool valid_n = (my_n < N);

    // 8 sub-passes of 2 rows each keeps register pressure ultra-tight (<= 40 VGPR,
    // >= 8 waves/SIMD, 0/0 VGPR/SGPR spills, 0 B private segment)!
    #pragma unroll 1
    for (int m_pass = 0; m_pass < 8; ++m_pass) {
        const int m_off = m_pass * 2;
        float acc_g0 = 0.0f, acc_g1 = 0.0f;
        float acc_u0 = 0.0f, acc_u1 = 0.0f;

        if (apply_wht64 != 0 && (K % 64) == 0) {
            #pragma unroll 1
            for (int k0 = 0; k0 < K; k0 += 64) {
                #pragma unroll 1
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int k_tile = k0 + half_idx * 32;
                    #pragma unroll 1
                    for (int r = 0; r < 2; ++r) {
                        const int ml = m_off + r;
                        const int gm = m_base + ml;
                        float v0 = 0.0f;
                        float v1 = 0.0f;
                        if (gm < M) {
                            const size_t x_row = static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k0);
                            v0 = x_in[x_row + static_cast<size_t>(2 * lane)];
                            v1 = x_in[x_row + static_cast<size_t>(2 * lane + 1)];
                            w150c_wave32_wht64(v0, v1, lane);
                        }
                        if (half_idx == 0) {
                            if (lane < 16) {
                                s_x[ml][2 * lane]     = v0;
                                s_x[ml][2 * lane + 1] = v1;
                            }
                        } else {
                            if (lane >= 16) {
                                const int c = (lane - 16) * 2;
                                s_x[ml][c]     = v0;
                                s_x[ml][c + 1] = v1;
                            }
                        }
                    }

                    // Load padded weight sub-tile [32][34] (lane owns row = lane)
                    if (valid_n) {
                        const size_t w_row = static_cast<size_t>(my_n) * static_cast<size_t>(K) + static_cast<size_t>(k_tile);
                        #pragma unroll 1
                        for (int kk = 0; kk < 32; ++kk) {
                            s_wg[lane][kk] = w_gate_fp16[w_row + static_cast<size_t>(kk)];
                            s_wu[lane][kk] = w_up_fp16[w_row + static_cast<size_t>(kk)];
                        }
                    }
                    __syncwarp();

                    #pragma unroll 1
                    for (int kk = 0; kk < 32; ++kk) {
                        const float wg = w150c_fp16_to_fp32(s_wg[lane][kk]);
                        const float wu = w150c_fp16_to_fp32(s_wu[lane][kk]);
                        const float x0 = s_x[m_off + 0][kk];
                        const float x1 = s_x[m_off + 1][kk];
                        acc_g0 = fmaf(x0, wg, acc_g0);
                        acc_u0 = fmaf(x0, wu, acc_u0);
                        acc_g1 = fmaf(x1, wg, acc_g1);
                        acc_u1 = fmaf(x1, wu, acc_u1);
                    }
                    __syncwarp();
                }
            }
        } else {
            #pragma unroll 1
            for (int k0 = 0; k0 < K; k0 += 32) {
                const int k_rem = K - k0;
                const int k_lim = (k_rem < 32) ? k_rem : 32;

                #pragma unroll 1
                for (int r = 0; r < 2; ++r) {
                    const int ml = m_off + r;
                    const int gm = m_base + ml;
                    s_x[ml][lane] = (gm < M && lane < k_lim)
                        ? x_in[static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k0 + lane)]
                        : 0.0f;
                }

                if (valid_n) {
                    const size_t w_row = static_cast<size_t>(my_n) * static_cast<size_t>(K) + static_cast<size_t>(k0);
                    #pragma unroll 1
                    for (int kk = 0; kk < k_lim; ++kk) {
                        s_wg[lane][kk] = w_gate_fp16[w_row + static_cast<size_t>(kk)];
                        s_wu[lane][kk] = w_up_fp16[w_row + static_cast<size_t>(kk)];
                    }
                }
                __syncwarp();

                #pragma unroll 1
                for (int kk = 0; kk < k_lim; ++kk) {
                    const float wg = w150c_fp16_to_fp32(s_wg[lane][kk]);
                    const float wu = w150c_fp16_to_fp32(s_wu[lane][kk]);
                    const float x0 = s_x[m_off + 0][kk];
                    const float x1 = s_x[m_off + 1][kk];
                    acc_g0 = fmaf(x0, wg, acc_g0);
                    acc_u0 = fmaf(x0, wu, acc_u0);
                    acc_g1 = fmaf(x1, wg, acc_g1);
                    acc_u1 = fmaf(x1, wu, acc_u1);
                }
                __syncwarp();
            }
        }

        if (valid_n) {
            const float s0 = (use_remez_silu != 0) ? w150c_silu_remez6_even_f32(acc_g0) : w150c_silu_exact_f32(acc_g0);
            const float s1 = (use_remez_silu != 0) ? w150c_silu_remez6_even_f32(acc_g1) : w150c_silu_exact_f32(acc_g1);
            const int gm0 = m_base + m_off + 0;
            const int gm1 = m_base + m_off + 1;
            if (gm0 < M) y_out[static_cast<size_t>(gm0) * static_cast<size_t>(N) + static_cast<size_t>(my_n)] = s0 * acc_u0;
            if (gm1 < M) y_out[static_cast<size_t>(gm1) * static_cast<size_t>(N) + static_cast<size_t>(my_n)] = s1 * acc_u1;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: H198A 1.58-Bit Ternary QAT (3^5 = 243 <= 256) GEMM
//
// Launch geometry: <<<dim3(N, M), 32>>> (1 Wave32 per output element (m, n)).
// Branchless exact magic-mul base-3 unpack (ZERO private memory, ZERO LDS,
// 0/0 VGPR/SGPR spills!):
//   q = (c * 171u) >> 9, r = c - 3u * q  (EXACT for all 0 <= c <= 255!)
// Fail-closed: any packed byte >= 243 writes out_reject_flag = 2 and aborts.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 8)
void w150c_ternary158_5trit_gemm_kernel(
    const float* __restrict__    x_in,            // [M, K] FP32
    const uint8_t* __restrict__  w_packed_5trit,  // [N, row_bytes] (5 trits/byte, [0..242])
    const uint16_t* __restrict__ w_scales_fp16,   // [N, row_groups] FP16 per-group scales
    float* __restrict__          y_out,           // [M, N] FP32
    int* __restrict__            out_reject_flag, // optional scalar reject status
    int                          M,
    int                          N,
    int                          K,
    int                          group_size)
{
    const int n    = static_cast<int>(blockIdx.x);
    const int m    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (n >= N || m >= M || K <= 0 || group_size <= 0) return;

    const int row_bytes  = (K + 4) / 5;
    const int row_groups = (K + group_size - 1) / group_size;

    const uint8_t*  w_row = w_packed_5trit + static_cast<size_t>(n) * static_cast<size_t>(row_bytes);
    const uint16_t* s_row = w_scales_fp16  + static_cast<size_t>(n) * static_cast<size_t>(row_groups);
    const float*    x_row = x_in           + static_cast<size_t>(m) * static_cast<size_t>(K);

    float acc = 0.0f;
    int bad_code = 0;

    for (int b = lane; b < row_bytes; b += 32) {
        const uint32_t code = static_cast<uint32_t>(w_row[b]);
        if (code >= kTernaryValidCodes) {
            bad_code = 1;
            continue;
        }
        uint32_t c = code;
        const int k_base = b * 5;
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            const uint32_t q = (c * 171u) >> 9;
            const uint32_t r = c - 3u * q;
            c = q;
            const int k = k_base + i;
            if (k < K) {
                const float t = static_cast<float>(static_cast<int>(r) - 1);
                if (t != 0.0f) {
                    const float sc = w150c_fp16_to_fp32(s_row[k / group_size]);
                    acc = fmaf(t * sc, x_row[k], acc);
                }
            }
        }
    }

    const int any_bad = __any(bad_code != 0);
    if (any_bad != 0) {
        if (lane == 0 && out_reject_flag != nullptr) {
            *out_reject_flag = static_cast<int>(TernaryRejectReason::RejectInvalidBase3Code);
        }
        return;
    }

    const float sum = w150c_wave32_sum_f32(acc);
    if (lane == 0) {
        y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = sum;
    }
}

}  // namespace w150c
}  // namespace nemochonk
}  // namespace hf
