#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include "model_weights.cuh"
#include "kernel_contract.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hf {
namespace nemochonk {

// ============================================================================
// Portable Bitcast & OCP MX / FP8 E4M3FN / FP4 E2M1 / BF16 / ClampedReLU2
// ============================================================================

__host__ __device__ __forceinline__ float bitcast_u32_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t bitcast_f32_u32(float f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

// Exact OCP MX E8M0 -> float:
//   e == 0   -> 2^(0 - 127) = 2^-127 (IEEE-754 float32 subnormal 0x00400000u)
//   e == 255 -> NaN (0x7FC00000u)
//   1..254   -> 2^(e - 127) (uint32_t(e) << 23)
__host__ __device__ __forceinline__ float nemochonk_ue8m0_to_f32(uint8_t e) noexcept {
    const uint32_t bits = (e == 0u)
        ? 0x00400000u
        : ((e == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(e) << 23));
    return bitcast_u32_f32(bits);
}

// Exact FP4 E2M1 -> float (nibble in 0..15; bit 3 = sign, bits 2:1 = exp, bit 0 = mant, bias = 1).
__host__ __device__ __forceinline__ float nemochonk_fp4_e2m1_to_f32(uint32_t nib) noexcept {
    constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 15u];
}

// Exact FP8 E4M3FN -> float (1 sign, 4 exp bias=7, 3 mant; 0x7F/0xFF = NaN, no Inf).
__host__ __device__ __forceinline__ float nemochonk_fp8_e4m3fn_to_f32(uint8_t b) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(b) >> 7) << 31;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast_u32_f32(sign);
        }
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return bitcast_u32_f32(sign | 0x7FC00000u);
    }
    const uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return bitcast_u32_f32(f32_bits);
}

// Bit-exact float32 -> FP8 E4M3FN with Round-To-Nearest-Ties-to-Even (RTNE).
// Saturates magnitudes >= 448.0f to 0x7E (448.0f); NaN maps to sign | 0x7F.
__host__ __device__ __forceinline__ uint8_t nemochonk_f32_to_fp8_e4m3fn_rtne(float x) noexcept {
    const uint32_t u = bitcast_f32_u32(x);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    // NaN -> E4M3FN NaN
    if (abs_u > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    // Saturate at +/-448.0f (0x43E00000u -> payload 0x7E)
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    // Halfway between 0 and smallest subnormal (2^-9) is 2^-10 (0x3A800000u); ties-to-even -> 0.
    if (abs_u <= 0x3A800000u) {
        return sign;
    }

    const uint32_t f32_exp = abs_u >> 23;
    // Subnormal E4M3FN range: 2^-10 < |x| < 2^-6 (f32_exp in [117, 120])
    if (f32_exp < 121u) {
        const uint32_t m24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 141u - f32_exp; // in [21, 24]
        uint32_t q = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u))) {
            ++q;
        }
        return static_cast<uint8_t>(sign | q);
    }

    // Normal E4M3FN range: f32_exp in [121, 135] -> fp8_exp in [1, 15]
    uint32_t fp8_exp = f32_exp - 120u;
    uint32_t mant = (abs_u & 0x7FFFFFu) >> 20;
    const uint32_t rem = abs_u & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        ++mant;
        if (mant == 8u) {
            mant = 0u;
            ++fp8_exp;
        }
    }
    uint32_t payload = (fp8_exp << 3) | mant;
    if (payload > 0x7Eu) {
        payload = 0x7Eu;
    }
    return static_cast<uint8_t>(sign | payload);
}

// Exact BF16 raw bits <-> float32
__host__ __device__ __forceinline__ float nemochonk_bf16_bits_to_f32(uint16_t b) noexcept {
    return bitcast_u32_f32(static_cast<uint32_t>(b) << 16);
}

__host__ __device__ __forceinline__ uint16_t nemochonk_f32_to_bf16_bits(float f) noexcept {
    uint32_t u = bitcast_f32_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Tanh-clamped squared ReLU: (clamp_scale * tanh(max(0, v) / clamp_scale))^2.
// Falls back to standard ReLU^2 when clamp_scale <= 0.
// W40-C1: on HIP devices tanh(u) is evaluated as 1 - 2 * rcp(exp2(2*log2(e)*u) + 1) (v_exp_f32 +
// v_rcp_f32 only, no v_div_*); max rel error vs tanhf is 1.1e-6. Host and CUDA keep the exact tanh.
__host__ __device__ __forceinline__ float nemochonk_clamped_relu2(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
        // u = v * rcp(clamp_scale): no IEEE division. u > 40 saturates (2^-114.4 rounds away, so tanh is
        // exactly 1.0f); selected rather than fminf so NaN still propagates like tanhf. |u| < 1/16 takes a
        // 3-term series: the cancellation in 1 - 2*rcp(.) would amplify exp2's 1-ULP error to 8.2e-6.
        // Keep token-identical to lora_clamped_relu2_scalar in nemochonk_runtime_lora.cuh.
        const float u  = v * __builtin_amdgcn_rcpf(clamp_scale);
        const float uc = (u > 40.0f) ? 40.0f : u;
        float th;
        if (uc < 0.0625f) {
            const float z = uc * uc;
            th = uc * (1.0f + z * (-0.333333333f + z * 0.133333333f));
        } else {
            th = 1.0f - 2.0f * __builtin_amdgcn_rcpf(__builtin_amdgcn_exp2f(uc * 2.8853900818f) + 1.0f);
        }
        const float t = clamp_scale * th;
#elif defined(__CUDA_ARCH__)
        const float t = clamp_scale * tanhf(v / clamp_scale);
#else
        const float t = clamp_scale * std::tanh(v / clamp_scale);
#endif
        return t * t;
    }
    return v * v;
}

// ============================================================================
// Load-time BF16 -> MXFP8 Quantization (CPU + optional GPU)
// ============================================================================

// Quantize BF16 weight matrix [N, K] (K % 32 == 0) using provided positive power-of-two
// FP32 block-32 qscale [N, K/32] into E4M3FN weights [N, K] and UE8M0 scales [N, K/32].
void quantize_bf16_with_qscale_to_mxfp8_cpu(
    const uint16_t* w_bf16,
    const float* qscale_f32,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K);

// Online BF16 -> MXFP8 quantization [N, K] (K % 32 == 0):
// Per 32-element block, computes amax / 448.0f, rounds UP to power-of-2 UE8M0 (clamped [1, 254]).
void quantize_bf16_online_to_mxfp8_cpu(
    const uint16_t* w_bf16,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K);

void launch_quantize_bf16_with_qscale_to_mxfp8(
    const uint16_t* w_bf16,
    const float* qscale_f32,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K,
    cudaStream_t stream);

void launch_quantize_bf16_online_to_mxfp8(
    const uint16_t* w_bf16,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K,
    cudaStream_t stream);

// ============================================================================
// GPU Linear Kernels (MXFP8 + BF16) & Argmax
// ============================================================================

struct MatrixWeight {
    const void* ptr = nullptr;
    const uint8_t* ue8m0_scales = nullptr;
    int rows = 0;
    int cols = 0;
    bool is_fp8 = false;
    bool is_q4 = false;
    bool is_exl3 = false;
    hf::Exl3Linear exl3{};
};

void launch_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    size_t num_elems,
    cudaStream_t stream);

void launch_f32_to_f16(
    const float* src,
    half* dst,
    size_t num_elems,
    cudaStream_t stream);

// W37-1 (Fusion B): Fused WHT-128 + suh + FP16-round (bit-exact with wht128_in_f32_to_f16)
// + per-row symmetric INT8 quantization (x_q_i8 [M, K], s_x [M] = amax/127, row_sum_xq [M]).
// Eliminates the intermediate FP16 x_rot HBM write + second HBM read for MR-WHT-I8 v2 prefill.
// Returns false without launching if params/alignment are unsupported (K % 128 != 0, unaligned, etc.).
bool launch_nemochonk_wht128_in_f32_to_i8(
    const float* x_f32,
    const half* suh,
    int8_t* x_q_i8,
    float* s_x_out,
    int32_t* row_sum_xq,
    int M,
    int K,
    cudaStream_t stream);

// Portable CUDA+HIP EXL3-v5 mul1 linear: Y[M, N] = (add_to_y ? Y : 0) + X[M, K] @ W_exl3^T.
// d_scratch must be 256-byte aligned and large enough for:
//   align256(M*K*2) + (add_to_y ? align256(M*N*4) : 0) + launch_exl3_linear workspace.
void launch_exl3_matrix_linear(
    const hf::Exl3Linear& w,
    const float* x_f32,
    float* y_f32,
    int M,
    bool add_to_y,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Portable CUDA+HIP fused multi-output EXL3-v5 linear for 2..4 projections sharing x_f32[M, K].
// Optional `y_row_stride[i]` (>0) overrides row stride for projection i (e.g. direct QKV pack on M=2..8!).
void launch_exl3_matrix_linear_multi(
    const hf::Exl3Linear* const* weights,
    float* const* y_f32,
    int count,
    const float* x_f32,
    int M,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override = -1,
    const int* y_row_stride = nullptr,
    const int32_t* d_early_stop = nullptr);

// Portable CUDA+HIP fused EXL3-v5 FFN (SharedExp / Dense):
// w1 -> WHT128 -> *w1.svh -> ClampedReLU2 -> *w2.suh -> WHT128 -> w2 -> y_f32.
// For M > 8 (prefill), optional `d_inter_f32` ([M, w1.out_features]) enables fused
// ClampedReLU2 + w2.suh + WHT-128 -> prerotated W2 prefill GEMM!
void launch_exl3_ffn_clamped_relu2(
    const hf::Exl3Linear& w1,
    const hf::Exl3Linear& w2,
    const float* x_f32,
    float* y_f32,
    int M,
    float clamp_scale,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override = -1,
    float* d_inter_f32 = nullptr,
    size_t scratch_budget_bytes = (64ULL << 20),
    const int32_t* d_early_stop = nullptr);

// Portable CUDA+HIP zero-materialization M=1 EXL3-v5 GEMV + fused argmax (for 262K LM head).
void launch_exl3_matrix_argmax(
    const hf::Exl3Linear& w,
    const float* x_f32,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    void* d_scratch,
    cudaStream_t stream,
    int nt_override = -1,
    int banned_tok = -1,
    bool mask_reserved_992_995 = false,
    int banned_tok2 = -1);

// Portable CUDA+HIP zero-materialization M=1 EXL3-v5 GEMV + fused argmax + exact top-1 prob.
// Optional 128-row WHT block shortlist (`d_block_ids`, `num_blocks`, e.g. 256 blocks = 32,768 rows).
void launch_exl3_matrix_argmax_prob(
    const hf::Exl3Linear& w,
    const float* x_f32,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    float* d_out_prob,
    void* d_scratch,
    cudaStream_t stream,
    const int32_t* d_block_ids = nullptr,
    int num_blocks = 0,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr,
    bool mask_reserved_992_995 = false);

// Dequantizes MXFP8 [N, K] (K % 32 == 0) into row-major BF16 [N, K].
void launch_mxfp8_dequant_bf16(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream);

// Computes Y[M, N] = (add_to_y ? Y : 0) + X[M, K] @ W[N, K]^T for MXFP8 weights.
// For M > 8: uses d_scratch_bf16 (needs >= M*K + min(N, tile_n)*K BF16 elements, up to M*K + 8M)
// and cublasGemmEx(CUDA_R_16BF, CUDA_R_32F). Falls back to direct kernel if cublas/scratch is null.
// `d_early_stop` is honored for M == 1 only (TurboChip v3 draft steps); M > 1 ignores it.
void launch_mxfp8_linear(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    const float* x_f32,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Computes Y[M, N] = (add_to_y ? Y : 0) + X[M, K] @ W_bf16[N, K]^T.
// For M > 8: d_scratch_bf16 needs >= M*K BF16 elements for X conversion.
void launch_bf16_linear(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Fused pair of small BF16 linears sharing x_f32[M, K] (e.g. GDP w_decay [24,3072] + w_beta [72,3072] -> 96 CTAs = 1 full wave!).
void launch_bf16_linear_pair(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Wave-136-C (NEFON_B4_GDP_LAUNCH_COLLAPSE): bit-identical full-occupancy dispatch of the
// launch_bf16_linear_pair M>8 small-N branch (K % 64 == 0, d_early_stop == nullptr, add_to_y == false):
// dim3(ceil((N0+N1)/8), M) x 64 threads instead of ceil(M/4) x 256. Returns false (nothing launched)
// when the shape is ineligible; the caller then takes the legacy dispatcher. 0 B extra VRAM.
bool launch_w136c_bf16_linear_pair_fullocc(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    cudaStream_t stream,
    int nt_override = -1);

// Unified dispatcher over MatrixWeight (Q4Sym32, MXFP8, or BF16).
void launch_linear(
    const MatrixWeight& w,
    const float* x_f32,
    float* y_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Fused M=1 GEMV for 1..kFp8LinearMultiM1Max MXFP8 and/or BF16 projections in one launch:
//   y_i[N_i] = W_i[N_i, K_i] * x_i[K_i]   (overwrites y; no scratch needed)
// Results are designed to match one launch_linear(M = 1) call per projection bit for bit.
// Each projection may read its own x. All inputs must be complete before this launch
// (e.g. run the indexer q_input_norm before fusing idx_wq_b).
// Returns false without launching anything if a weight is EXL3/Q4, misaligned or has an unsupported K,
// or if an output overlaps an input or another output. The caller must then use launch_linear.
inline constexpr int kFp8LinearMultiM1Max = 8;

[[nodiscard]] bool launch_fp8_linear_multi_m1(
    const MatrixWeight* const* weights,
    const float* const* x_f32,
    float* const* y_f32,
    int count,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Overload for projections that all read the same x_f32.
[[nodiscard]] bool launch_fp8_linear_multi_m1(
    const MatrixWeight* const* weights,
    const float* x_f32,
    float* const* y_f32,
    int count,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// M=1 FFN y = w2 * ClampedReLU2(w1 * x) for MXFP8/BF16 weights in 2 launches instead of 3:
// w1 applies the activation before its store. d_inter_f32 needs w1.rows floats.
// Same fallback contract as launch_fp8_linear_multi_m1.
[[nodiscard]] bool launch_fp8_ffn_clamped_relu2_m1(
    const MatrixWeight& w1,
    const MatrixWeight& w2,
    const float* x_f32,
    float* d_inter_f32,
    float* y_f32,
    float clamp_scale,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// M=1 Fused GEMV + Argmax for lm_head.
// d_scratch needs at least ((N + 3) / 4) * 2 floats.
void launch_mxfp8_gemv_argmax_f32(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    int N,
    int K,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false);

void launch_bf16_gemv_argmax_f32(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    int N,
    int K,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false);

// Fused M=1 GEMV + Argmax + Exact Online Softmax Top-1 Prob for MXFP8 & BF16 LM-heads.
// Optional `d_row_ids` + `num_rows` restricts GEMV to a shortlisted row subset with 0 extra VRAM.
// d_scratch needs at least ((num_rows_eff + 3) / 4) * 3 floats.
void launch_mxfp8_gemv_argmax_prob_f32(
    const uint8_t* W_fp8,
    const uint8_t* W_ue8m0,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    float* d_prob_out,
    int N,
    int K,
    cudaStream_t stream,
    const int32_t* d_row_ids = nullptr,
    int num_rows = 0,
    const int32_t* d_early_stop = nullptr,
    bool mask_reserved_992_995 = false);

void launch_bf16_gemv_argmax_prob_f32(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    float* d_prob_out,
    int N,
    int K,
    cudaStream_t stream,
    const int32_t* d_row_ids = nullptr,
    int num_rows = 0,
    const int32_t* d_early_stop = nullptr,
    bool mask_reserved_992_995 = false);

// Update vocab softmax EMA in place on GPU (multi-CTA vectorized):
//   ema[i] = decay^n_rows * ema[i] + sum_r decay^(n_rows-1-r) * softmax(logits_r)[i].
// Optional `d_scratch` (>= 4112 floats, e.g. d_argmax_scratch_) avoids internal scratch lookup.
void launch_vocab_softmax_ema_f32(
    const float* d_logits,
    float* d_ema,
    int n_rows,
    int V,
    float decay,
    cudaStream_t stream,
    float* d_scratch = nullptr);

// ============================================================================
// GPU Native MXFP4 Kernels (Direct E2M1 + UE8M0, Zero Double Quantization)
// ============================================================================

// Per-32 symmetric INT8 activation quantization:
//   scale = max(amax / 127.0f, 1e-12f), x_q = round_clamp(x / scale, -127, 127).
void launch_mxfp4_quant_act_int8(
    const float* x_f32,
    int8_t* x_q,
    float* x_s,
    int M,
    int K,
    cudaStream_t stream);

// Device-predicated variant for HIP/CUDA-Graph MoE M=1 active experts [0 .. *d_num_active).
void launch_mxfp4_quant_act_int8_active(
    const float* x_f32,
    int8_t* x_q,
    float* x_s,
    const int32_t* d_num_active,
    int max_k,
    int K,
    cudaStream_t stream);

// Portable __dp4a W4A8 GEMV/Small-M GEMM (1 <= M <= 8, loops if M > 8).
// Computes y[m, n] = (add_to_y ? y[m, n] : 0) + scale * dot(W[n], x[m]).
void launch_mxfp4_w4a8_gemv(
    const int8_t* x_q,
    const float* x_s,
    const uint8_t* W_q,
    const uint8_t* W_s,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    float scale,
    cudaStream_t stream,
    int nt_override = -1);

// Dequantizes MXFP4 [N, K] (W_q: [N, K/2], W_s: [N, K/32]) -> BF16 [N, K].
void launch_mxfp4_dequant_bf16(
    const uint8_t* W_q,
    const uint8_t* W_s,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream);

// ============================================================================
// Fused MoE M=1 Kernels (HIP/CUDA-Graph Capturable via *d_num_active)
// ============================================================================

struct Mxfp4MoeM1Desc {
    const uint8_t* w1_q[16];
    const uint8_t* w1_s[16];
    const uint8_t* w2_q[16];
    const uint8_t* w2_s[16];
    float w[16];
};

void launch_mxfp4_moe_w1_clamped_relu2_m1(
    const Mxfp4MoeM1Desc* d_desc,
    const int32_t* d_num_active,
    const int8_t* x_q,
    const float* x_s,
    float* inter_out_f32,
    int max_k,
    int L,
    int FF,
    float clamp_scale,
    cudaStream_t stream);

// Cached env threshold for W2 Squared-ReLU group/slice zero-skipping
// (NEFON_NEMOCHONK_W2_ACT_THRESH, default 0.0f).
float nemochonk_w2_act_thresh_env();

void launch_mxfp4_moe_w2_accum_m1(
    const Mxfp4MoeM1Desc* d_desc,
    const int32_t* d_num_active,
    const int8_t* inter_q,
    const float* inter_s,
    float* y_out_f32,
    int max_k,
    int L,
    int FF,
    cudaStream_t stream,
    bool add_to_y = false,
    float act_zero_thresh = 0.0f);

// ============================================================================
// 86%-Sparse Column-Major MXFP4 W2 GPU Kernels (Portable CUDA + AMD Wave32/64)
// ============================================================================
// Column-major layout (exact same byte size as row-major, zero extra VRAM/disk):
//   w2_q_col: [FF, L / 2]  (col j, row-pair rb: lo nibble = row 2*rb, hi nibble = row 2*rb+1)
//   w2_s_col: [FF / 32, L] (group g = j / 32, row r)

void launch_mxfp4_w2_transpose_gpu(
    const uint8_t* w2_q_row,
    const uint8_t* w2_s_row,
    uint8_t* w2_q_col,
    uint8_t* w2_s_col,
    int L,
    int FF,
    cudaStream_t stream);

void launch_mxfp4_w2_col_dequant_bf16(
    const uint8_t* w2_q_col,
    const uint8_t* w2_s_col,
    __nv_bfloat16* dst_bf16,
    int L,
    int FF,
    cudaStream_t stream);

// Required float elements in d_part for launch_mxfp4_moe_w2_sparse_m1:
//   max_k * max(1, FF / 1024) * L
constexpr size_t mxfp4_moe_w2_sparse_part_elems(int max_k, int L, int FF) noexcept {
    return static_cast<size_t>(max_k) * static_cast<size_t>((FF >= 1024) ? (FF / 1024) : 1) * static_cast<size_t>(L);
}

// Sparse column-major W2 GEMV for M=1 (reads FP32 inter_f32 directly, skips all exact 0.0f columns!).
// Optional d_sparsity_counters[4] (uint64_t): {total_elems, zero_elems, total_blk32, zero_blk32}.
void launch_mxfp4_moe_w2_sparse_m1(
    const Mxfp4MoeM1Desc* d_desc,
    const int32_t* d_num_active,
    const float* inter_f32,
    float* d_part_f32,
    float* y_out_f32,
    int max_k,
    int L,
    int FF,
    cudaStream_t stream,
    bool add_to_y = false,
    uint64_t* d_sparsity_counters = nullptr);

struct Mxfp4MoeExpertDesc;

// Sparse column-major W2 GEMV for M > 1 grouped experts (uses sparse kernel for tok_count < 16,
// and launch_mxfp4_w2_col_dequant_bf16 + cuBLAS for tok_count >= 16 when cublas/scratch provided).
void launch_mxfp4_moe_w2_sparse_grouped(
    const Mxfp4MoeExpertDesc* d_experts,
    int num_experts,
    const int32_t* d_sorted_slots,
    const float* d_sorted_weights,
    const float* inter_f32,
    float* y_out_f32,
    int L,
    int FF,
    cudaStream_t stream,
    const Mxfp4MoeExpertDesc* h_experts = nullptr,
    __nv_bfloat16* d_scratch_bf16 = nullptr,
    cublasHandle_t cublas = nullptr);

// ============================================================================
// MoE M > 1 Grouped Kernels
// ============================================================================

struct Mxfp4MoeExpertDesc {
    const uint8_t* w1_q = nullptr; // [FF, L / 2]
    const uint8_t* w1_s = nullptr; // [FF, L / 32]
    const uint8_t* w2_q = nullptr; // [L, FF / 2]
    const uint8_t* w2_s = nullptr; // [L, FF / 32]
    int tok_start = 0;
    int tok_count = 0;
};

// Grouped W1 + ClampedReLU2 for arbitrary M >= 1.
// Reads each expert's W1 weights once per TILE_T=8 token slice (direct W4A8 if x_q/x_s provided,
// else direct W4A32 from x_f32). If h_experts, cublas, and d_scratch_bf16 are provided,
// experts with tok_count >= 16 may use dequant+cuBLAS BF16 Tensor Cores.
void launch_mxfp4_moe_grouped_w1_clamped_relu2(
    const Mxfp4MoeExpertDesc* d_experts,
    int num_experts,
    const int32_t* d_sorted_slots,
    const float* x_f32,
    float* inter_out_f32,
    int L,
    int FF,
    float clamp_scale,
    cudaStream_t stream,
    const int8_t* x_q = nullptr,
    const float* x_s = nullptr,
    const Mxfp4MoeExpertDesc* h_experts = nullptr,
    __nv_bfloat16* d_scratch_bf16 = nullptr,
    cublasHandle_t cublas = nullptr);

// Grouped W2 + weighted scatter-add into y_out_f32[d_sorted_slots[s], :] (must be pre-zeroed/initialized).
void launch_mxfp4_moe_grouped_w2_accum(
    const Mxfp4MoeExpertDesc* d_experts,
    int num_experts,
    const int32_t* d_sorted_slots,
    const float* d_sorted_weights,
    const float* inter_f32,
    float* y_out_f32,
    int L,
    int FF,
    cudaStream_t stream,
    const int8_t* inter_q = nullptr,
    const float* inter_s = nullptr,
    const Mxfp4MoeExpertDesc* h_experts = nullptr,
    __nv_bfloat16* d_scratch_bf16 = nullptr,
    cublasHandle_t cublas = nullptr,
    float act_zero_thresh = 0.0f);

// ============================================================================
// OPT-GEMM-04: MXFP4-Screened LM-Head (2-Stage Exact Top-1 Argmax)
// ============================================================================

struct NemoChonkLmHeadScreen {
    uint8_t* d_w_q = nullptr; // [V, H / 2] packed MXFP4 E2M1
    uint8_t* d_w_s = nullptr; // [V, H / 32] UE8M0 scales
    int V = 0;
    int H = 0;

    NemoChonkLmHeadScreen() = default;
    ~NemoChonkLmHeadScreen() { release(); }
    NemoChonkLmHeadScreen(const NemoChonkLmHeadScreen&) = delete;
    NemoChonkLmHeadScreen& operator=(const NemoChonkLmHeadScreen&) = delete;

    bool valid() const {
        return d_w_q != nullptr && d_w_s != nullptr && V > 0 && H > 0 && (H & 31) == 0;
    }

    size_t gpu_vram_bytes() const {
        if (d_w_q == nullptr || d_w_s == nullptr || V <= 0 || H <= 0) return 0;
        return static_cast<size_t>(V) * static_cast<size_t>(H >> 1)
             + static_cast<size_t>(V) * static_cast<size_t>(H >> 5);
    }

    void release();
};

// Cached env toggle for MXFP4 LM-head screening (NEFON_NEMOCHONK_LM_SCREEN, default false).
bool nemochonk_lm_screen_env_enabled();

// Quantizes host BF16 [V, H] (H % 32 == 0) to compact native MXFP4 [V, H/2] + [V, H/32]
// (~408 MiB for 262144x3072) and uploads to VRAM. Returns false cleanly on invalid args or OOM.
bool build_nemochonk_lm_head_screen(
    const uint16_t* w_bf16_host,
    int V,
    int H,
    NemoChonkLmHeadScreen& out,
    cudaStream_t stream = nullptr);

size_t nemochonk_lm_head_screen_scratch_bytes(int V, int H = 0);

// Phase 1: Quantize x_f32 -> INT8 per-32 + W4A8 MXFP4 score over all V rows -> top-K (<= 256) IDs.
// Phase 2: Exact BF16 or MXFP8 dot-product rescore of ONLY those K candidate rows -> d_out_tok_i32[0].
void launch_nemochonk_lm_head_screen_argmax(
    const NemoChonkLmHeadScreen& screen,
    const MatrixWeight& exact_lm_head,
    const float* x_f32,
    float* d_scratch_f32,
    int32_t* d_out_tok_i32,
    cudaStream_t stream = nullptr,
    int top_k_candidates = 256);

// ============================================================================
// NanoSpec Sub-Vocab INT8 MTP-3 LM-Head (Unrotated Embeddings/Head)
// ============================================================================

bool nemochonk_mtp_nanospec_env_enabled();
int  nemochonk_mtp_nanospec_env_cap();
int  nemochonk_mtp_nanospec_normalize_cap(int raw_cap);

struct NemoChonkMtpNanoSpec {
    static constexpr int    DEFAULT_CAP       = 3072;
    static constexpr int    MIN_CAP           = 512;
    static constexpr int    MAX_CAP           = 8192;
    static constexpr int    DEFAULT_CORE_SIZE = 512;
    static constexpr size_t SCRATCH_BYTES_MIN = 32768;

    // Active GPU sub-vocab buffers:
    int8_t*  d_w_i8             = nullptr; // [cap, hidden_size] symmetric per-row INT8
    float*   d_scales           = nullptr; // [cap] FP32 per-row scale (amax / 127.0f)
    int32_t* d_active_to_global = nullptr; // [cap] global vocab token ID per active slot

    int vocab_size        = 0;
    int hidden_size       = 0;
    int cap               = 0;
    int static_core_count = 0;
    int active_count      = 0;
    int fifo_cursor       = 0;

    // Full-vocab quantized shadow table stored strictly in Host RAM:
    std::vector<int8_t> h_w_i8;   // [vocab_size, hidden_size]
    std::vector<float>  h_scales; // [vocab_size]

    // O(1) host lookup tables for deduplication and FIFO replacement in [static_core_count .. cap):
    std::vector<int32_t> global_to_slot; // [vocab_size], -1 if not currently in active GPU sub-vocab
    std::vector<int32_t> slot_to_global; // [cap], -1 if slot empty

    // Pinned host staging ring for asynchronous H2D row uploads (pageable fallback if needed):
    int8_t*      h_stage_w_i8      = nullptr;
    float*       h_stage_scales    = nullptr;
    int32_t*     h_stage_gids      = nullptr;
    int          stage_cap         = 0;
    int          stage_cursor      = 0;
    bool         stage_pinned      = false;
    cudaEvent_t  ev_stage_done     = nullptr;
    cudaStream_t last_stage_stream = nullptr;
    bool         stage_in_flight   = false;

    NemoChonkMtpNanoSpec() = default;
    ~NemoChonkMtpNanoSpec() { release(); }
    NemoChonkMtpNanoSpec(const NemoChonkMtpNanoSpec&) = delete;
    NemoChonkMtpNanoSpec& operator=(const NemoChonkMtpNanoSpec&) = delete;

    bool valid() const {
        return d_w_i8 != nullptr && d_scales != nullptr && d_active_to_global != nullptr &&
               vocab_size > 0 && hidden_size > 0 && cap > 0 && active_count > 0;
    }

    size_t gpu_vram_bytes() const {
        if (d_w_i8 == nullptr || cap <= 0 || hidden_size <= 0) return 0;
        return static_cast<size_t>(cap) * static_cast<size_t>(hidden_size) * sizeof(int8_t)
             + static_cast<size_t>(cap) * sizeof(float)
             + static_cast<size_t>(cap) * sizeof(int32_t);
    }

    void seed_static_core(cudaStream_t stream = nullptr, int target_core = DEFAULT_CORE_SIZE);
    int  ingest_tokens(const int64_t* ids, int n, cudaStream_t stream = nullptr);
    void release();

private:
    void upload_slot_range(int slot_begin, int count, cudaStream_t stream);
};

bool build_nemochonk_mtp_nanospec(
    const uint16_t* w_bf16_host,
    int V,
    int H,
    NemoChonkMtpNanoSpec& head,
    cudaStream_t stream = nullptr,
    int cap_override = 0,
    bool force_enable = false);

void launch_nemochonk_mtp_nanospec_argmax(
    const float* x_f32,
    const NemoChonkMtpNanoSpec& head,
    float* d_scratch_f32,
    int32_t* d_out_tok_i32,
    cudaStream_t stream = nullptr);

} // namespace nemochonk
} // namespace hf
