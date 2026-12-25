// ============================================================================
// Wave-33-2: Production DFly2.1-Lite INT8 Parallel Block-8 Drafter (Turbo HIP)
// ============================================================================
// Target flags: ROCm 10.3, gfx1100, Wave32.
// Optimizations vs Wave-31B baseline:
//   1. Zero redundant 96 KiB D2D copy in forward() (writes final_norm directly
//      into d_corrected_hiddens_out when d_slot_hiddens_out == nullptr, and
//      fuses out = slot_h + lc_u when d_slot_hiddens_out != nullptr).
//   2. Coalesced raw_buffer_load_b128 (16 INT8 weights/load) + 2-slice residual
//      INT8 activation quant + native RDNA3 v_dot4_i32_iu8 (sudot4) — <1e-4 rel
//      parity vs FP32 reference, 0 extra weight DRAM reads!
//   3. Fused q+k+v (3584 rows, 448 CTAs -> 100% CU) and fused gate+up+SwiGLU
//      (4096 pairs, 1024 CTAs -> 0 up write/readback, -3 launches/layer!).
//   4. Attention: aligned uint32_t/uint16_t __ldg loads (zero std::memcpy),
//      LOG2E prescale + __builtin_amdgcn_exp2f (v_exp_f32), and Split-K=4
//      (144 CTAs @ M=3, 384 CTAs @ M=8) using pre-allocated scratch_.
//   5. 100% HIP-Graph-capturable: 0 syncs, 0 memcpys, 0 heap allocs, and zero
//      host branch on kv.d_past_len (always uses Split-K=4 when d_past_len != null).
// ============================================================================

#include "nemochonk_dfly21_drafter.cuh"

#if NEFON_DFLY21_HAS_HIP

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hf {
namespace nemochonk {
namespace dfly21_rt {

namespace {

constexpr uint32_t kEdenRoleKey = 0x4B455931u;
constexpr uint32_t kEdenRoleValue = 0x56414C31u;
constexpr uint64_t kEdenDefaultSeed = 0x4544454E5F4B5631ULL;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kInv128 = 0.0078125f;
constexpr float kAttnScaleLog2e = 0.0625f * kLog2e; // (1 / sqrt(256)) * log2(e)

using df21_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

__device__ __constant__ float c_eden_lloyd_max_2b[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

__device__ __constant__ float c_eden_lloyd_max_4b[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b128) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define NEFON_DFLY21_HAS_RAW_BUF_LOAD 1
using df21_buf_rsrc_t = __amdgpu_buffer_rsrc_t;

__device__ __forceinline__ df21_buf_rsrc_t df21_make_buf_rsrc(const void* p) noexcept {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
    const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    return __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
}

template <bool NT>
__device__ __forceinline__ df21_u32x4_t df21_buf_load_u32x4(
    df21_buf_rsrc_t rsrc, uint32_t voff_bytes, uint32_t soff_bytes) noexcept {
    return __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff_bytes, soff_bytes, NT ? 6 : 0);
}
#else
#define NEFON_DFLY21_HAS_RAW_BUF_LOAD 0
#endif

__device__ __forceinline__ uint32_t df21_readfirstlane(uint32_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
#else
    return v;
#endif
}

__device__ __forceinline__ float df21_exp2f(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ int32_t df21_sdot4_i8(int32_t a, int32_t b, int32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sudot4) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int32_t a0 = static_cast<int8_t>(a & 0xFF);
    const int32_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int32_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int32_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int32_t b0 = static_cast<int8_t>(b & 0xFF);
    const int32_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int32_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int32_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

__device__ __forceinline__ float df21_wave32_sum(float x) noexcept {
    x += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x041Fu));
    x += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x081Fu));
    x += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x101Fu));
    x += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x201Fu));
    x += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x401Fu));
    return x;
}

__device__ __forceinline__ int32_t df21_wave32_sum_i32(int32_t x) noexcept {
    x += static_cast<int32_t>(__builtin_amdgcn_ds_swizzle(static_cast<uint32_t>(x), 0x041Fu));
    x += static_cast<int32_t>(__builtin_amdgcn_ds_swizzle(static_cast<uint32_t>(x), 0x081Fu));
    x += static_cast<int32_t>(__builtin_amdgcn_ds_swizzle(static_cast<uint32_t>(x), 0x101Fu));
    x += static_cast<int32_t>(__builtin_amdgcn_ds_swizzle(static_cast<uint32_t>(x), 0x201Fu));
    x += static_cast<int32_t>(__builtin_amdgcn_ds_swizzle(static_cast<uint32_t>(x), 0x401Fu));
    return x;
}

__device__ __forceinline__ float df21_wave32_max(float x) noexcept {
    x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x041Fu)));
    x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x081Fu)));
    x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x101Fu)));
    x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x201Fu)));
    x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x401Fu)));
    return x;
}

__device__ __forceinline__ float df21_silu(float x) noexcept {
    return x / (1.0f + df21_exp2f(-x * kLog2e));
}

__device__ __forceinline__ float df21_sigmoid(float x) noexcept {
    return 1.0f / (1.0f + df21_exp2f(-x * kLog2e));
}

__device__ __forceinline__ int32_t df21_unpack_i8(uint32_t packed, int byte_idx) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sbfe(static_cast<int32_t>(packed), static_cast<uint32_t>(byte_idx << 3), 8u);
#else
    return static_cast<int32_t>(static_cast<int8_t>((packed >> (byte_idx << 3)) & 0xFFu));
#endif
}

__device__ __forceinline__ int32_t df21_clamp_i8(float v) noexcept {
    int32_t q = __float2int_rn(v);
    return max(-127, min(127, q));
}

__device__ __forceinline__ void df21_quant_pack4_2slice(
    float4 xv, float inv_hi, uint32_t& qhi_p, uint32_t& qlo_p) noexcept
{
    const float f0 = xv.x * inv_hi;
    const float f1 = xv.y * inv_hi;
    const float f2 = xv.z * inv_hi;
    const float f3 = xv.w * inv_hi;
    const int32_t h0 = df21_clamp_i8(f0);
    const int32_t h1 = df21_clamp_i8(f1);
    const int32_t h2 = df21_clamp_i8(f2);
    const int32_t h3 = df21_clamp_i8(f3);
    const int32_t l0 = df21_clamp_i8((f0 - static_cast<float>(h0)) * 128.0f);
    const int32_t l1 = df21_clamp_i8((f1 - static_cast<float>(h1)) * 128.0f);
    const int32_t l2 = df21_clamp_i8((f2 - static_cast<float>(h2)) * 128.0f);
    const int32_t l3 = df21_clamp_i8((f3 - static_cast<float>(h3)) * 128.0f);
    qhi_p = static_cast<uint32_t>(h0 & 0xFF) |
            (static_cast<uint32_t>(h1 & 0xFF) << 8) |
            (static_cast<uint32_t>(h2 & 0xFF) << 16) |
            (static_cast<uint32_t>(h3 & 0xFF) << 24);
    qlo_p = static_cast<uint32_t>(l0 & 0xFF) |
            (static_cast<uint32_t>(l1 & 0xFF) << 8) |
            (static_cast<uint32_t>(l2 & 0xFF) << 16) |
            (static_cast<uint32_t>(l3 & 0xFF) << 24);
}

__device__ __forceinline__ void df21_dot16_2slice(
    df21_u32x4_t w16,
    df21_u32x4_t qhi,
    df21_u32x4_t qlo,
    int32_t& acc_hi,
    int32_t& acc_lo) noexcept
{
    acc_hi = df21_sdot4_i8(static_cast<int32_t>(w16[0]), static_cast<int32_t>(qhi[0]), acc_hi);
    acc_hi = df21_sdot4_i8(static_cast<int32_t>(w16[1]), static_cast<int32_t>(qhi[1]), acc_hi);
    acc_hi = df21_sdot4_i8(static_cast<int32_t>(w16[2]), static_cast<int32_t>(qhi[2]), acc_hi);
    acc_hi = df21_sdot4_i8(static_cast<int32_t>(w16[3]), static_cast<int32_t>(qhi[3]), acc_hi);
    acc_lo = df21_sdot4_i8(static_cast<int32_t>(w16[0]), static_cast<int32_t>(qlo[0]), acc_lo);
    acc_lo = df21_sdot4_i8(static_cast<int32_t>(w16[1]), static_cast<int32_t>(qlo[1]), acc_lo);
    acc_lo = df21_sdot4_i8(static_cast<int32_t>(w16[2]), static_cast<int32_t>(qlo[2]), acc_lo);
    acc_lo = df21_sdot4_i8(static_cast<int32_t>(w16[3]), static_cast<int32_t>(qlo[3]), acc_lo);
}

__device__ __forceinline__ float df21_f16_bits_to_f32(uint16_t bits) noexcept {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint64_t df21_eden_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint8_t df21_eden_rademacher_byte(
    uint32_t layer_idx, uint32_t role_tag, int lane) noexcept {
    uint64_t state = kEdenDefaultSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const int target_chunk = lane >> 3;
    uint64_t chosen = 0ULL;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = df21_eden_splitmix64(state);
        if (c == target_chunk) chosen = bits;
    }
    return static_cast<uint8_t>((chosen >> ((lane & 7) << 3)) & 0xFFULL);
}

__device__ __forceinline__ void df21_eden_apply_signs_8(float v[8], uint8_t sb) noexcept {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= ((sb >> j) & 1u) ? 1.0f : -1.0f;
    }
}

__device__ __forceinline__ void df21_wht256_warp_inplace(float v[8], int lane) noexcept {
    {
        const float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
        const float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
        const float a2 = v[4], b2 = v[5]; v[4] = a2 + b2; v[5] = a2 - b2;
        const float a3 = v[6], b3 = v[7]; v[6] = a3 + b3; v[7] = a3 - b3;
    }
    {
        const float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
        const float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
        const float a2 = v[4], b2 = v[6]; v[4] = a2 + b2; v[6] = a2 - b2;
        const float a3 = v[5], b3 = v[7]; v[5] = a3 + b3; v[7] = a3 - b3;
    }
    {
        const float a0 = v[0], b0 = v[4]; v[0] = a0 + b0; v[4] = a0 - b0;
        const float a1 = v[1], b1 = v[5]; v[1] = a1 + b1; v[5] = a1 - b1;
        const float a2 = v[2], b2 = v[6]; v[2] = a2 + b2; v[6] = a2 - b2;
        const float a3 = v[3], b3 = v[7]; v[3] = a3 + b3; v[7] = a3 - b3;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = ((lane & mask) == 0) ? 1.0f : -1.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = peer + sign * v[j];
        }
    }
    constexpr float kInv = 0.0625f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= kInv;
}

// Epilogue modes for INT8 Linear kernels
enum Df21EpiMode : int {
    kEpiNone = 0,
    kEpiSilu = 1,
    kEpiAddResid = 2,
    kEpiSigmoid = 3,
    kEpiSlotBiasSilu = 4
};

// ----------------------------------------------------------------------------
// 1. RMSNorm [M, D] (block=256, exact FP32 variance)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
df21_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    uint32_t M,
    uint32_t D,
    float eps)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xm = x + static_cast<size_t>(m) * D;
    float* om = out + static_cast<size_t>(m) * D;

    float ss = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float v = xm[d];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = df21_wave32_sum(ss);
    __shared__ float s_sum[8];
    if (lane == 0u) s_sum[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        om[d] = xm[d] * inv * w[d];
    }
}

// ----------------------------------------------------------------------------
// 1b. Fused RMSNorm + 2-Slice Residual INT8 Activation Quant (D <= 4096, D%4==0)
//     Outputs qhi/qlo/x_scale for sdot4 GEMVs; optionally writes FP32 out too.
// ----------------------------------------------------------------------------
template <bool WRITE_F32>
__global__ void __launch_bounds__(256)
df21_rmsnorm_quant_2slice_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,     // used only when WRITE_F32 == true
    int8_t* __restrict__ out_qhi,    // [M, D]
    int8_t* __restrict__ out_qlo,    // [M, D]
    float* __restrict__ out_scale,   // [M]
    uint32_t M,
    uint32_t D,
    float eps)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t D4 = D >> 2;
    const float4* xm4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * D);
    const float4* wm4 = reinterpret_cast<const float4*>(w);

    __shared__ float s_y[kIntermediateSize]; // max D = 4096 (16 KiB)
    __shared__ float s_red[8];

    float ss = 0.0f;
    for (uint32_t d4 = tid; d4 < D4; d4 += 256u) {
        const float4 xv = xm4[d4];
        ss = __fmaf_rn(xv.x, xv.x, ss);
        ss = __fmaf_rn(xv.y, xv.y, ss);
        ss = __fmaf_rn(xv.z, xv.z, ss);
        ss = __fmaf_rn(xv.w, xv.w, ss);
    }
    ss = df21_wave32_sum(ss);
    if (lane == 0u) s_red[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];

    float4* sy4 = reinterpret_cast<float4*>(s_y);
    float4* om4 = WRITE_F32 ? reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * D) : nullptr;
    float amax = 0.0f;
    for (uint32_t d4 = tid; d4 < D4; d4 += 256u) {
        const float4 xv = xm4[d4];
        const float4 wv = wm4[d4];
        const float4 yv = make_float4(
            xv.x * inv * wv.x, xv.y * inv * wv.y,
            xv.z * inv * wv.z, xv.w * inv * wv.w);
        sy4[d4] = yv;
        if constexpr (WRITE_F32) om4[d4] = yv;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w))));
    }
    amax = df21_wave32_max(amax);
    if (lane == 0u) s_red[wave] = amax;
    __syncthreads();
    if (tid == 0u) {
        float mx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
        const float s_hi = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        const float inv_hi = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        s_red[0] = inv_hi;
        out_scale[m] = s_hi;
    }
    __syncthreads();
    const float inv_hi = s_red[0];

    uint32_t* qhi_u32 = reinterpret_cast<uint32_t*>(out_qhi + static_cast<size_t>(m) * D);
    uint32_t* qlo_u32 = reinterpret_cast<uint32_t*>(out_qlo + static_cast<size_t>(m) * D);
    for (uint32_t d4 = tid; d4 < D4; d4 += 256u) {
        uint32_t ph = 0u, pl = 0u;
        df21_quant_pack4_2slice(sy4[d4], inv_hi, ph, pl);
        qhi_u32[d4] = ph;
        qlo_u32[d4] = pl;
    }
}

// ----------------------------------------------------------------------------
// 1c. Standalone 2-Slice Residual INT8 Quant (attn_out, gate, h0/h1/h2)
// ----------------------------------------------------------------------------
template <bool THREE_SEGS>
__global__ void __launch_bounds__(256)
df21_quant_2slice_kernel(
    const float* __restrict__ x,       // [M, D] when !THREE_SEGS
    const float* __restrict__ h0,      // used when THREE_SEGS
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    int8_t* __restrict__ out_qhi,      // [M, D]
    int8_t* __restrict__ out_qlo,      // [M, D]
    float* __restrict__ out_scale,     // [M]
    uint32_t M,
    uint32_t D)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t D4 = D >> 2;
    const float* row_ptr = THREE_SEGS
        ? ((m == 0u) ? h0 : ((m == 1u) ? h1 : h2))
        : (x + static_cast<size_t>(m) * D);
    const float4* xm4 = reinterpret_cast<const float4*>(row_ptr);

    __shared__ float s_red[8];
    float amax = 0.0f;
    for (uint32_t d4 = tid; d4 < D4; d4 += 256u) {
        const float4 xv = xm4[d4];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
    }
    amax = df21_wave32_max(amax);
    if (lane == 0u) s_red[wave] = amax;
    __syncthreads();
    if (tid == 0u) {
        float mx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
        const float s_hi = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        const float inv_hi = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        s_red[0] = inv_hi;
        out_scale[m] = s_hi;
    }
    __syncthreads();
    const float inv_hi = s_red[0];

    uint32_t* qhi_u32 = reinterpret_cast<uint32_t*>(out_qhi + static_cast<size_t>(m) * D);
    uint32_t* qlo_u32 = reinterpret_cast<uint32_t*>(out_qlo + static_cast<size_t>(m) * D);
    for (uint32_t d4 = tid; d4 < D4; d4 += 256u) {
        uint32_t ph = 0u, pl = 0u;
        df21_quant_pack4_2slice(xm4[d4], inv_hi, ph, pl);
        qhi_u32[d4] = ph;
        qlo_u32[d4] = pl;
    }
}

// ----------------------------------------------------------------------------
// 2. Build Drafter Input: input_norm(tok_emb) + fused + slot_pos_embed
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
df21_build_input_kernel(
    const float* __restrict__ anchor_embed,
    const float* __restrict__ carry_embeds,
    const float* __restrict__ mask_token_embed,
    const float* __restrict__ input_norm_w,
    const float* __restrict__ fused,
    const float* __restrict__ slot_pos_embed,
    float* __restrict__ out_x,
    uint32_t M,
    uint32_t carry_slots,
    uint32_t D,
    float eps)
{
    const uint32_t s = blockIdx.x;
    if (s >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* src = (s == 0u) ? anchor_embed
                     : ((carry_embeds != nullptr && (s - 1u) < carry_slots)
                        ? (carry_embeds + static_cast<size_t>(s - 1u) * D)
                        : mask_token_embed);
    float* dst = out_x + static_cast<size_t>(s) * D;
    const float* pos = slot_pos_embed + static_cast<size_t>(s) * D;

    float ss = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float v = src[d];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = df21_wave32_sum(ss);
    __shared__ float s_sum[8];
    if (lane == 0u) s_sum[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        dst[d] = src[d] * inv * input_norm_w[d] + fused[d] + pos[d];
    }
}

// ----------------------------------------------------------------------------
// 3. Fused fuse012 INT8 Linear (raw_buffer_load_b128 + v_dot4_i32_iu8!)
//    Uses independent per-segment scales x_scale[0..2] for maximal precision.
// ----------------------------------------------------------------------------
template <bool NT>
__global__ void __launch_bounds__(256)
df21_fuse012_sdot4_kernel(
    const int8_t* __restrict__ x_qhi,    // [3 * D]
    const int8_t* __restrict__ x_qlo,    // [3 * D]
    const float* __restrict__ x_scale,   // [3]
    const int8_t* __restrict__ W,        // [N, 3 * D]
    const float* __restrict__ scale,     // [N]
    float* __restrict__ out,             // [N]
    uint32_t N,
    uint32_t D)
{
    const uint32_t wave = df21_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = df21_readfirstlane(blockIdx.x * 8u + wave);
    if (n >= N) return;

    const uint32_t K = 3u * D;
    const uint32_t D16 = D >> 4;
    const df21_u32x4_t* qhi_all = reinterpret_cast<const df21_u32x4_t*>(x_qhi);
    const df21_u32x4_t* qlo_all = reinterpret_cast<const df21_u32x4_t*>(x_qlo);

#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
    const df21_buf_rsrc_t w_rsrc = df21_make_buf_rsrc(W);
    const uint32_t row_soff = df21_readfirstlane(n * K);
#endif

    float tot = 0.0f;
    #pragma unroll
    for (uint32_t seg = 0u; seg < 3u; ++seg) {
        int32_t acc_hi = 0, acc_lo = 0;
        const uint32_t seg_off16 = seg * D16;
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
        const uint32_t seg_soff = row_soff + seg * D;
#else
        const df21_u32x4_t* w16p = reinterpret_cast<const df21_u32x4_t*>(W + static_cast<size_t>(n) * K + seg * D);
#endif
        for (uint32_t k16 = lane; k16 < D16; k16 += 32u) {
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
            const df21_u32x4_t w16 = df21_buf_load_u32x4<NT>(w_rsrc, k16 << 4, seg_soff);
#else
            const df21_u32x4_t w16 = w16p[k16];
#endif
            df21_dot16_2slice(w16, qhi_all[seg_off16 + k16], qlo_all[seg_off16 + k16], acc_hi, acc_lo);
        }
        const int32_t sum_hi = df21_wave32_sum_i32(acc_hi);
        const int32_t sum_lo = df21_wave32_sum_i32(acc_lo);
        if (lane == 0u) {
            const float sx = x_scale[seg];
            tot = __fmaf_rn(static_cast<float>(sum_lo) * kInv128, sx,
                            __fmaf_rn(static_cast<float>(sum_hi), sx, tot));
        }
    }
    if (lane == 0u) {
        out[n] = tot * scale[n];
    }
}

// ----------------------------------------------------------------------------
// 4a. Fast b128 + v_dot4_i32_iu8 Linear (K % 16 == 0, arbitrary THREADS/CTA)
//     Used for o_proj, down_proj (THREADS=256), and conf_in (THREADS=32 -> 128 CTAs!)
// ----------------------------------------------------------------------------
template <int BM, int EPI, bool NT, int THREADS = 256>
__global__ void __launch_bounds__(THREADS)
df21_i8_linear_sdot4_kernel(
    const int8_t* __restrict__ x_qhi,    // [uM, K]
    const int8_t* __restrict__ x_qlo,    // [uM, K]
    const float* __restrict__ x_scale,   // [uM]
    const int8_t* __restrict__ W,        // [N, K]
    const float* __restrict__ scale,     // [N]
    const float* __restrict__ bias,      // [N] (nullable)
    const float* __restrict__ slot_bias, // [slot_stride, N] (for kEpiSlotBiasSilu)
    float* __restrict__ y,               // [uM, N]
    uint32_t uM,
    uint32_t N,
    uint32_t K,
    uint32_t slot_idx_base,
    uint32_t slot_mod)
{
    static_assert(BM >= 1 && BM <= 8, "BM must be in [1, 8]");
    static_assert((THREADS & 31) == 0, "THREADS must be a multiple of 32");
    constexpr uint32_t kRowsPerCta = THREADS >> 5;

    const uint32_t wave = df21_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = df21_readfirstlane(blockIdx.x * kRowsPerCta + wave);
    if (n >= N) return;

    const uint32_t K16 = K >> 4;
    const df21_u32x4_t* qhi16 = reinterpret_cast<const df21_u32x4_t*>(x_qhi);
    const df21_u32x4_t* qlo16 = reinterpret_cast<const df21_u32x4_t*>(x_qlo);

#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
    const df21_buf_rsrc_t w_rsrc = df21_make_buf_rsrc(W);
    const uint32_t row_soff = df21_readfirstlane(n * K);
#else
    const df21_u32x4_t* w16p = reinterpret_cast<const df21_u32x4_t*>(W + static_cast<size_t>(n) * K);
#endif

    int32_t acc_hi[BM], acc_lo[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc_hi[m] = 0;
        acc_lo[m] = 0;
    }

    for (uint32_t k16 = lane; k16 < K16; k16 += 32u) {
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
        const df21_u32x4_t w16 = df21_buf_load_u32x4<NT>(w_rsrc, k16 << 4, row_soff);
#else
        const df21_u32x4_t w16 = w16p[k16];
#endif
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (static_cast<uint32_t>(m) < uM) {
                const size_t x_idx = static_cast<size_t>(m) * K16 + k16;
                df21_dot16_2slice(w16, qhi16[x_idx], qlo16[x_idx], acc_hi[m], acc_lo[m]);
            }
        }
    }

    const float sc = (lane == 0u) ? scale[n] : 0.0f;
    const float bv = (lane == 0u && bias != nullptr) ? bias[n] : 0.0f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (static_cast<uint32_t>(m) < uM) {
            const int32_t sum_hi = df21_wave32_sum_i32(acc_hi[m]);
            const int32_t sum_lo = df21_wave32_sum_i32(acc_lo[m]);
            if (lane == 0u) {
                const float sx = x_scale[m];
                const float dot = __fmaf_rn(static_cast<float>(sum_lo) * kInv128, sx,
                                            static_cast<float>(sum_hi) * sx);
                float v = __fmaf_rn(dot, sc, bv);
                if constexpr (EPI == kEpiSilu) {
                    v = df21_silu(v);
                } else if constexpr (EPI == kEpiSigmoid) {
                    v = df21_sigmoid(v);
                } else if constexpr (EPI == kEpiSlotBiasSilu) {
                    const uint32_t row_id = slot_idx_base + static_cast<uint32_t>(m);
                    const uint32_t sb_slot = (slot_mod > 0u) ? (row_id / slot_mod) : row_id;
                    v = df21_silu(v + slot_bias[static_cast<size_t>(sb_slot) * N + n]);
                }
                float* dst = y + static_cast<size_t>(m) * N + n;
                if constexpr (EPI == kEpiAddResid) {
                    *dst += v;
                } else {
                    *dst = v;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4b. Fused Q + K + V INT8 GEMV (3584 rows -> 448 CTAs -> 100% CU utilization!)
//     Rows [0, 3072) -> q, [3072, 3328) -> k_blk, [3328, 3584) -> v_blk
// ----------------------------------------------------------------------------
template <int BM, bool NT>
__global__ void __launch_bounds__(256)
df21_qkv_fused_sdot4_kernel(
    const int8_t* __restrict__ x_qhi,    // [uM, 3072]
    const int8_t* __restrict__ x_qlo,    // [uM, 3072]
    const float* __restrict__ x_scale,   // [uM]
    const int8_t* __restrict__ W_qkv,    // [3584, 3072]
    const float* __restrict__ scale_qkv, // [3584]
    float* __restrict__ q_out,           // [uM, 3072]
    float* __restrict__ k_out,           // [uM, 256]
    float* __restrict__ v_out,           // [uM, 256]
    uint32_t uM)
{
    const uint32_t wave = df21_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = df21_readfirstlane(blockIdx.x * 8u + wave);
    if (n >= kQkvDim) return;

    constexpr uint32_t K = kHiddenSize;
    constexpr uint32_t K16 = K >> 4;
    const df21_u32x4_t* qhi16 = reinterpret_cast<const df21_u32x4_t*>(x_qhi);
    const df21_u32x4_t* qlo16 = reinterpret_cast<const df21_u32x4_t*>(x_qlo);

#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
    const df21_buf_rsrc_t w_rsrc = df21_make_buf_rsrc(W_qkv);
    const uint32_t row_soff = df21_readfirstlane(n * K);
#else
    const df21_u32x4_t* w16p = reinterpret_cast<const df21_u32x4_t*>(W_qkv + static_cast<size_t>(n) * K);
#endif

    int32_t acc_hi[BM], acc_lo[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc_hi[m] = 0;
        acc_lo[m] = 0;
    }

    for (uint32_t k16 = lane; k16 < K16; k16 += 32u) {
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
        const df21_u32x4_t w16 = df21_buf_load_u32x4<NT>(w_rsrc, k16 << 4, row_soff);
#else
        const df21_u32x4_t w16 = w16p[k16];
#endif
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (static_cast<uint32_t>(m) < uM) {
                const size_t x_idx = static_cast<size_t>(m) * K16 + k16;
                df21_dot16_2slice(w16, qhi16[x_idx], qlo16[x_idx], acc_hi[m], acc_lo[m]);
            }
        }
    }

    const float sc = (lane == 0u) ? scale_qkv[n] : 0.0f;
    float* dst_base = nullptr;
    uint32_t dst_stride = 0u;
    if (lane == 0u) {
        if (n < kHiddenSize) {
            dst_base = q_out + n;
            dst_stride = kHiddenSize;
        } else if (n < kHiddenSize + kKvDim) {
            dst_base = k_out + (n - kHiddenSize);
            dst_stride = kKvDim;
        } else {
            dst_base = v_out + (n - kHiddenSize - kKvDim);
            dst_stride = kKvDim;
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (static_cast<uint32_t>(m) < uM) {
            const int32_t sum_hi = df21_wave32_sum_i32(acc_hi[m]);
            const int32_t sum_lo = df21_wave32_sum_i32(acc_lo[m]);
            if (lane == 0u) {
                const float sx = x_scale[m];
                const float dot = __fmaf_rn(static_cast<float>(sum_lo) * kInv128, sx,
                                            static_cast<float>(sum_hi) * sx);
                dst_base[static_cast<size_t>(m) * dst_stride] = dot * sc;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4c. Fused gate + up + SwiGLU INT8 GEMV (4096 pairs -> 1024 CTAs, 128 B LDS!)
//     Waves 0..3 compute gate[g], waves 4..7 compute up[g], fuse SiLU(gate)*up.
// ----------------------------------------------------------------------------
template <int BM, bool NT>
__global__ void __launch_bounds__(256)
df21_gate_up_swiglu_sdot4_kernel(
    const int8_t* __restrict__ x_qhi,    // [uM, 3072]
    const int8_t* __restrict__ x_qlo,    // [uM, 3072]
    const float* __restrict__ x_scale,   // [uM]
    const int8_t* __restrict__ W_gu,     // [8192, 3072]
    const float* __restrict__ scale_gu,  // [8192]
    float* __restrict__ mid_out,         // [uM, 4096]
    uint32_t uM)
{
    const uint32_t wave = df21_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t is_up = df21_readfirstlane(wave >> 2);
    const uint32_t slot = df21_readfirstlane(wave & 3u);
    const uint32_t g = df21_readfirstlane(blockIdx.x * 4u + slot);
    const uint32_t row = df21_readfirstlane(g + (is_up ? kIntermediateSize : 0u));

    constexpr uint32_t K = kHiddenSize;
    constexpr uint32_t K16 = K >> 4;
    const df21_u32x4_t* qhi16 = reinterpret_cast<const df21_u32x4_t*>(x_qhi);
    const df21_u32x4_t* qlo16 = reinterpret_cast<const df21_u32x4_t*>(x_qlo);

    __shared__ float s_up[4][BM];

    int32_t acc_hi[BM], acc_lo[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc_hi[m] = 0;
        acc_lo[m] = 0;
    }

    if (g < kIntermediateSize) {
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
        const df21_buf_rsrc_t w_rsrc = df21_make_buf_rsrc(W_gu);
        const uint32_t row_soff = df21_readfirstlane(row * K);
#else
        const df21_u32x4_t* w16p = reinterpret_cast<const df21_u32x4_t*>(W_gu + static_cast<size_t>(row) * K);
#endif
        for (uint32_t k16 = lane; k16 < K16; k16 += 32u) {
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
            const df21_u32x4_t w16 = df21_buf_load_u32x4<NT>(w_rsrc, k16 << 4, row_soff);
#else
            const df21_u32x4_t w16 = w16p[k16];
#endif
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (static_cast<uint32_t>(m) < uM) {
                    const size_t x_idx = static_cast<size_t>(m) * K16 + k16;
                    df21_dot16_2slice(w16, qhi16[x_idx], qlo16[x_idx], acc_hi[m], acc_lo[m]);
                }
            }
        }
    }

    float vals[BM];
    const float sc = (lane == 0u && g < kIntermediateSize) ? scale_gu[row] : 0.0f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        vals[m] = 0.0f;
        if (g < kIntermediateSize && static_cast<uint32_t>(m) < uM) {
            const int32_t sum_hi = df21_wave32_sum_i32(acc_hi[m]);
            const int32_t sum_lo = df21_wave32_sum_i32(acc_lo[m]);
            if (lane == 0u) {
                const float sx = x_scale[m];
                const float dot = __fmaf_rn(static_cast<float>(sum_lo) * kInv128, sx,
                                            static_cast<float>(sum_hi) * sx);
                vals[m] = dot * sc;
                if (is_up) s_up[slot][m] = vals[m];
            }
        }
    }
    __syncthreads();

    if (!is_up && lane == 0u && g < kIntermediateSize) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (static_cast<uint32_t>(m) < uM) {
                mid_out[static_cast<size_t>(m) * kIntermediateSize + g] = df21_silu(vals[m]) * s_up[slot][m];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4d. FP32-Input INT8 Linear (used for conf_out K=128 & LiteTree incl. odd K=6145!)
//     Uses coalesced raw_buffer_load_b128 when K % 16 == 0.
// ----------------------------------------------------------------------------
template <int BM, int EPI, bool NT>
__global__ void __launch_bounds__(256)
df21_i8_linear_f32_kernel(
    const float* __restrict__ x,          // [uM, K]
    const int8_t* __restrict__ W,         // [N, K]
    const float* __restrict__ scale,      // [N]
    const float* __restrict__ bias,       // [N] (nullable)
    const float* __restrict__ slot_bias,  // [slot_stride, N]
    float* __restrict__ y,                // [uM, N]
    uint32_t uM,
    uint32_t N,
    uint32_t K,
    uint32_t slot_idx_base,
    uint32_t slot_mod)
{
    static_assert(BM >= 1 && BM <= 8, "BM must be in [1, 8]");
    const uint32_t wave = df21_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = df21_readfirstlane(blockIdx.x * 8u + wave);
    if (n >= N) return;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const bool fast16 = ((K & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    if (fast16) {
        const uint32_t K16 = K >> 4;
        const uint32_t K4 = K >> 2;
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
        const df21_buf_rsrc_t w_rsrc = df21_make_buf_rsrc(W);
        const uint32_t row_soff = df21_readfirstlane(n * K);
#else
        const df21_u32x4_t* w16p = reinterpret_cast<const df21_u32x4_t*>(W + static_cast<size_t>(n) * K);
#endif
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (uint32_t k16 = lane; k16 < K16; k16 += 32u) {
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
            const df21_u32x4_t w16 = df21_buf_load_u32x4<NT>(w_rsrc, k16 << 4, row_soff);
#else
            const df21_u32x4_t w16 = w16p[k16];
#endif
            const uint32_t base_k4 = k16 << 2;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (static_cast<uint32_t>(m) < uM) {
                    const float4* xm4 = x4 + static_cast<size_t>(m) * K4 + base_k4;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint32_t wp = w16[g];
                        const float4 xv = xm4[g];
                        acc[m] = __fmaf_rn(xv.x, static_cast<float>(df21_unpack_i8(wp, 0)), acc[m]);
                        acc[m] = __fmaf_rn(xv.y, static_cast<float>(df21_unpack_i8(wp, 1)), acc[m]);
                        acc[m] = __fmaf_rn(xv.z, static_cast<float>(df21_unpack_i8(wp, 2)), acc[m]);
                        acc[m] = __fmaf_rn(xv.w, static_cast<float>(df21_unpack_i8(wp, 3)), acc[m]);
                    }
                }
            }
        }
    } else {
        const int8_t* wn = W + static_cast<size_t>(n) * K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float wv = static_cast<float>(wn[k]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (static_cast<uint32_t>(m) < uM) {
                    acc[m] = __fmaf_rn(x[static_cast<size_t>(m) * K + k], wv, acc[m]);
                }
            }
        }
    }

    const float sc = (lane == 0u) ? scale[n] : 0.0f;
    const float bv = (lane == 0u && bias != nullptr) ? bias[n] : 0.0f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (static_cast<uint32_t>(m) < uM) {
            const float sum = df21_wave32_sum(acc[m]);
            if (lane == 0u) {
                float v = __fmaf_rn(sum, sc, bv);
                if constexpr (EPI == kEpiSilu) {
                    v = df21_silu(v);
                } else if constexpr (EPI == kEpiSigmoid) {
                    v = df21_sigmoid(v);
                } else if constexpr (EPI == kEpiSlotBiasSilu) {
                    const uint32_t row_id = slot_idx_base + static_cast<uint32_t>(m);
                    const uint32_t sb_slot = (slot_mod > 0u) ? (row_id / slot_mod) : row_id;
                    v = df21_silu(v + slot_bias[static_cast<size_t>(sb_slot) * N + n]);
                }
                float* dst = y + static_cast<size_t>(m) * N + n;
                if constexpr (EPI == kEpiAddResid) {
                    *dst += v;
                } else {
                    *dst = v;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Batched Per-Slot Rank-128 Logit Correction (zero D2D copy!)
//    - lc_v uses pre-quantized x_qhi/x_qlo/x_scale from final_norm + b128 + sdot4
//    - lc_u uses b128 + optional separate resid_src (so slot_h != corr_h also
//      needs ZERO hipMemcpyAsync D2D!)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64)
df21_lc_v_batched_sdot4_kernel(
    const int8_t* __restrict__ x_qhi,    // [n_corr, 3072]
    const int8_t* __restrict__ x_qlo,    // [n_corr, 3072]
    const float* __restrict__ x_scale,   // [n_corr]
    const int8_t* __restrict__ W_all,    // [n_slots, 128, 3072]
    const float* __restrict__ sc_all,    // [n_slots, 128]
    float* __restrict__ y,               // [n_corr, 128]
    uint32_t n_corr)
{
    const uint32_t s = df21_readfirstlane(blockIdx.y);
    const uint32_t wave = df21_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = df21_readfirstlane(blockIdx.x * 2u + wave);
    if (s >= n_corr || n >= kLcRank) return;

    constexpr uint32_t K = kHiddenSize;
    constexpr uint32_t K16 = K >> 4;
    const size_t w_slot_off = static_cast<size_t>(s) * kLcRank * K;
    const int8_t* Ws = W_all + w_slot_off;
    const df21_u32x4_t* qhi16 = reinterpret_cast<const df21_u32x4_t*>(x_qhi + static_cast<size_t>(s) * K);
    const df21_u32x4_t* qlo16 = reinterpret_cast<const df21_u32x4_t*>(x_qlo + static_cast<size_t>(s) * K);

#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
    const df21_buf_rsrc_t w_rsrc = df21_make_buf_rsrc(Ws);
    const uint32_t row_soff = df21_readfirstlane(n * K);
#else
    const df21_u32x4_t* w16p = reinterpret_cast<const df21_u32x4_t*>(Ws + static_cast<size_t>(n) * K);
#endif

    int32_t acc_hi = 0, acc_lo = 0;
    for (uint32_t k16 = lane; k16 < K16; k16 += 32u) {
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
        const df21_u32x4_t w16 = df21_buf_load_u32x4<false>(w_rsrc, k16 << 4, row_soff);
#else
        const df21_u32x4_t w16 = w16p[k16];
#endif
        df21_dot16_2slice(w16, qhi16[k16], qlo16[k16], acc_hi, acc_lo);
    }

    const int32_t sum_hi = df21_wave32_sum_i32(acc_hi);
    const int32_t sum_lo = df21_wave32_sum_i32(acc_lo);
    if (lane == 0u) {
        const float sx = x_scale[s];
        const float dot = __fmaf_rn(static_cast<float>(sum_lo) * kInv128, sx,
                                    static_cast<float>(sum_hi) * sx);
        y[static_cast<size_t>(s) * kLcRank + n] = df21_silu(dot * sc_all[static_cast<size_t>(s) * kLcRank + n]);
    }
}

__global__ void __launch_bounds__(256)
df21_lc_u_batched_b128_kernel(
    const float* __restrict__ x,          // [n_corr, 128]
    const int8_t* __restrict__ W_all,     // [n_slots, 3072, 128]
    const float* __restrict__ sc_all,     // [n_slots, 3072]
    const float* __restrict__ resid_src,  // nullable; when non-null writes dst = resid_src + val
    float* __restrict__ y,                // [n_corr, 3072]
    uint32_t n_corr)
{
    const uint32_t s = df21_readfirstlane(blockIdx.y);
    const uint32_t wave = df21_readfirstlane(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = df21_readfirstlane(blockIdx.x * 8u + wave);
    if (s >= n_corr || n >= kHiddenSize) return;

    constexpr uint32_t K = kLcRank;
    constexpr uint32_t K16 = K >> 4; // 8 active lanes per row!
    float acc = 0.0f;
    if (lane < K16) {
        const int8_t* Ws = W_all + static_cast<size_t>(s) * kHiddenSize * K;
#if NEFON_DFLY21_HAS_RAW_BUF_LOAD
        const df21_buf_rsrc_t w_rsrc = df21_make_buf_rsrc(Ws);
        const df21_u32x4_t w16 = df21_buf_load_u32x4<false>(w_rsrc, lane << 4, df21_readfirstlane(n * K));
#else
        const df21_u32x4_t w16 = reinterpret_cast<const df21_u32x4_t*>(Ws + static_cast<size_t>(n) * K)[lane];
#endif
        const float4* xs4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(s) * K) + (lane << 2);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t wp = w16[g];
            const float4 xv = xs4[g];
            acc = __fmaf_rn(xv.x, static_cast<float>(df21_unpack_i8(wp, 0)), acc);
            acc = __fmaf_rn(xv.y, static_cast<float>(df21_unpack_i8(wp, 1)), acc);
            acc = __fmaf_rn(xv.z, static_cast<float>(df21_unpack_i8(wp, 2)), acc);
            acc = __fmaf_rn(xv.w, static_cast<float>(df21_unpack_i8(wp, 3)), acc);
        }
    }

    acc = df21_wave32_sum(acc);
    if (lane == 0u) {
        const size_t idx = static_cast<size_t>(s) * kHiddenSize + n;
        const float val = acc * sc_all[idx];
        y[idx] = (resid_src != nullptr) ? (resid_src[idx] + val) : (y[idx] + val);
    }
}

// ----------------------------------------------------------------------------
// 6. Fast Target KV Row Load (aligned uint32_t/uint16_t __ldg, zero memcpy!)
// ----------------------------------------------------------------------------
template <TargetKvFormat FMT>
__device__ __forceinline__ void df21_load_target_kv_row(
    const uint8_t* __restrict__ kv_bytes,
    const float* __restrict__ k_tgt_f32,
    const float* __restrict__ v_tgt_f32,
    int p,
    int lane,
    int d0,
    float kv_k[8],
    float kv_v[8]) noexcept
{
    if constexpr (FMT == TargetKvFormat::kFloat32) {
        const float4 ka = *reinterpret_cast<const float4*>(k_tgt_f32 + static_cast<size_t>(p) * kHeadDim + d0);
        const float4 kb = *reinterpret_cast<const float4*>(k_tgt_f32 + static_cast<size_t>(p) * kHeadDim + d0 + 4);
        const float4 va = *reinterpret_cast<const float4*>(v_tgt_f32 + static_cast<size_t>(p) * kHeadDim + d0);
        const float4 vb = *reinterpret_cast<const float4*>(v_tgt_f32 + static_cast<size_t>(p) * kHeadDim + d0 + 4);
        kv_k[0] = ka.x; kv_k[1] = ka.y; kv_k[2] = ka.z; kv_k[3] = ka.w;
        kv_k[4] = kb.x; kv_k[5] = kb.y; kv_k[6] = kb.z; kv_k[7] = kb.w;
        kv_v[0] = va.x; kv_v[1] = va.y; kv_v[2] = va.z; kv_v[3] = va.w;
        kv_v[4] = vb.x; kv_v[5] = vb.y; kv_v[6] = vb.z; kv_v[7] = vb.w;
    } else {
        const uint8_t* row = kv_bytes + static_cast<size_t>(p) * kK4V2RowBytes;
        const uint32_t k_raw = __ldg(reinterpret_cast<const uint32_t*>(row + (lane << 2)));
        const uint16_t v_raw = __ldg(reinterpret_cast<const uint16_t*>(row + 128 + (lane << 1)));
        if constexpr (FMT == TargetKvFormat::kEdenK4V2) {
            const uint16_t ks_bits = __ldg(reinterpret_cast<const uint16_t*>(row + 192));
            const uint16_t vs_bits = __ldg(reinterpret_cast<const uint16_t*>(row + 208));
            float ks = df21_f16_bits_to_f32(ks_bits);
            float vs = df21_f16_bits_to_f32(vs_bits);
            if (!isfinite(ks)) ks = 0.0f;
            if (!isfinite(vs)) vs = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                kv_k[j] = c_eden_lloyd_max_4b[(k_raw >> (j << 2)) & 0xFu] * ks;
                kv_v[j] = c_eden_lloyd_max_2b[(v_raw >> (j << 1)) & 3u] * vs;
            }
        } else {
            const int g = lane >> 2;
            const uint16_t ks_bits = __ldg(reinterpret_cast<const uint16_t*>(row + 192 + (g << 1)));
            const uint16_t vs_bits = __ldg(reinterpret_cast<const uint16_t*>(row + 208 + (g << 1)));
            const uint16_t vz_bits = __ldg(reinterpret_cast<const uint16_t*>(row + 224 + (g << 1)));
            const float ks = df21_f16_bits_to_f32(ks_bits);
            const float vs = df21_f16_bits_to_f32(vs_bits);
            const float vz = df21_f16_bits_to_f32(vz_bits);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                kv_k[j] = static_cast<float>(static_cast<int>((k_raw >> (j << 2)) & 0xFu) - 8) * ks;
                kv_v[j] = vz + static_cast<float>((v_raw >> (j << 1)) & 3u) * vs;
            }
        }
    }
}

__device__ __forceinline__ void df21_merge_self_kv_and_store(
    const float q_raw[8],
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    float m_tgt,
    float l_tgt,
    const float o_tgt[8],
    int M,
    int d0,
    float* __restrict__ oh) noexcept
{
    float m_blk = -FLT_MAX;
    float l_blk = 0.0f;
    float o_blk[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < M; ++t) {
        const float4 ka = *reinterpret_cast<const float4*>(k_blk + static_cast<size_t>(t) * kHeadDim + d0);
        const float4 kb = *reinterpret_cast<const float4*>(k_blk + static_cast<size_t>(t) * kHeadDim + d0 + 4);
        const float4 va = *reinterpret_cast<const float4*>(v_blk + static_cast<size_t>(t) * kHeadDim + d0);
        const float4 vb = *reinterpret_cast<const float4*>(v_blk + static_cast<size_t>(t) * kHeadDim + d0 + 4);
        float dot = __fmaf_rn(q_raw[0], ka.x, __fmaf_rn(q_raw[1], ka.y, __fmaf_rn(q_raw[2], ka.z,
                    __fmaf_rn(q_raw[3], ka.w, __fmaf_rn(q_raw[4], kb.x, __fmaf_rn(q_raw[5], kb.y,
                    __fmaf_rn(q_raw[6], kb.z, q_raw[7] * kb.w)))))));
        dot = df21_wave32_sum(dot);
        const float mn = fmaxf(m_blk, dot);
        const float al = (l_blk > 0.0f) ? df21_exp2f(m_blk - mn) : 0.0f;
        const float pw = df21_exp2f(dot - mn);
        l_blk = l_blk * al + pw;
        o_blk[0] = __fmaf_rn(pw, va.x, o_blk[0] * al); o_blk[1] = __fmaf_rn(pw, va.y, o_blk[1] * al);
        o_blk[2] = __fmaf_rn(pw, va.z, o_blk[2] * al); o_blk[3] = __fmaf_rn(pw, va.w, o_blk[3] * al);
        o_blk[4] = __fmaf_rn(pw, vb.x, o_blk[4] * al); o_blk[5] = __fmaf_rn(pw, vb.y, o_blk[5] * al);
        o_blk[6] = __fmaf_rn(pw, vb.z, o_blk[6] * al); o_blk[7] = __fmaf_rn(pw, vb.w, o_blk[7] * al);
        m_blk = mn;
    }

    const float m_all = fmaxf(m_tgt, m_blk);
    const float al_tgt = (l_tgt > 0.0f) ? df21_exp2f(m_tgt - m_all) : 0.0f;
    const float al_blk = (l_blk > 0.0f) ? df21_exp2f(m_blk - m_all) : 0.0f;
    const float denom = l_tgt * al_tgt + l_blk * al_blk;
    const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    *reinterpret_cast<float4*>(oh) = make_float4(
        (o_tgt[0] * al_tgt + o_blk[0] * al_blk) * inv_l,
        (o_tgt[1] * al_tgt + o_blk[1] * al_blk) * inv_l,
        (o_tgt[2] * al_tgt + o_blk[2] * al_blk) * inv_l,
        (o_tgt[3] * al_tgt + o_blk[3] * al_blk) * inv_l);
    *reinterpret_cast<float4*>(oh + 4) = make_float4(
        (o_tgt[4] * al_tgt + o_blk[4] * al_blk) * inv_l,
        (o_tgt[5] * al_tgt + o_blk[5] * al_blk) * inv_l,
        (o_tgt[6] * al_tgt + o_blk[6] * al_blk) * inv_l,
        (o_tgt[7] * al_tgt + o_blk[7] * al_blk) * inv_l);
}

// ----------------------------------------------------------------------------
// 6a. Single-Launch Joint Target + Block Self-Attention (non-graph past_len < 128)
// ----------------------------------------------------------------------------
template <TargetKvFormat FMT>
__global__ void __launch_bounds__(256)
df21_cross_self_attn_d256_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const uint8_t* __restrict__ kv_bytes,
    const float* __restrict__ k_tgt_f32,
    const float* __restrict__ v_tgt_f32,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_cnt,
    const int32_t* __restrict__ d_past_len,
    float* __restrict__ out_f32,
    int past_len,
    int M,
    int topk_cap,
    int kv_row_cap,
    uint32_t target_layer_idx,
    int per_slot_topk)
{
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (h >= static_cast<int>(kNumAttentionHeads) || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 3;

    __shared__ float s_o[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const size_t qb = (static_cast<size_t>(m) * kNumAttentionHeads + static_cast<size_t>(h)) * kHeadDim + static_cast<size_t>(d0);
    const float4 qa = *reinterpret_cast<const float4*>(q_in + qb);
    const float4 qb4 = *reinterpret_cast<const float4*>(q_in + qb + 4);
    float q_raw[8] = {
        qa.x * kAttnScaleLog2e, qa.y * kAttnScaleLog2e, qa.z * kAttnScaleLog2e, qa.w * kAttnScaleLog2e,
        qb4.x * kAttnScaleLog2e, qb4.y * kAttnScaleLog2e, qb4.z * kAttnScaleLog2e, qb4.w * kAttnScaleLog2e
    };
    float q_tgt[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_tgt[j] = q_raw[j];

    uint8_t k_sign = 0u, v_sign = 0u;
    if constexpr (FMT == TargetKvFormat::kEdenK4V2) {
        k_sign = df21_eden_rademacher_byte(target_layer_idx, kEdenRoleKey, lane);
        v_sign = df21_eden_rademacher_byte(target_layer_idx, kEdenRoleValue, lane);
        df21_eden_apply_signs_8(q_tgt, k_sign);
        df21_wht256_warp_inplace(q_tgt, lane);
    }

    const int seq_len = (d_past_len != nullptr) ? *d_past_len : past_len;
    const bool has_tgt = (seq_len > 0) && (topk_cap > 0) &&
                         ((FMT == TargetKvFormat::kFloat32)
                            ? (k_tgt_f32 != nullptr && v_tgt_f32 != nullptr)
                            : (kv_bytes != nullptr));
    const bool use_sparse = has_tgt && (topk_idx != nullptr);
    const int32_t* idx_row = use_sparse
        ? (topk_idx + (per_slot_topk ? static_cast<size_t>(m) * static_cast<size_t>(topk_cap) : 0ull))
        : nullptr;
    int n_sel = 0;
    int start_p = 0;
    if (has_tgt) {
        if (use_sparse) {
            n_sel = (topk_cnt != nullptr) ? min(topk_cnt[per_slot_topk ? m : 0], topk_cap) : topk_cap;
            if (n_sel < 0) n_sel = 0;
        } else {
            start_p = (seq_len > topk_cap) ? (seq_len - topk_cap) : 0;
            n_sel = seq_len - start_p;
        }
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_w[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int i = warp; i < n_sel; i += 8) {
        const int p = use_sparse ? idx_row[i] : (start_p + i);
        if (p < 0 || p >= seq_len || (kv_row_cap > 0 && p >= kv_row_cap)) continue;

        float kv_k[8], kv_v[8];
        df21_load_target_kv_row<FMT>(kv_bytes, k_tgt_f32, v_tgt_f32, p, lane, d0, kv_k, kv_v);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = __fmaf_rn(q_tgt[j], kv_k[j], dot);
        dot = df21_wave32_sum(dot);

        const float mn = fmaxf(m_w, dot);
        const float al = (l_w > 0.0f) ? df21_exp2f(m_w - mn) : 0.0f;
        const float pw = df21_exp2f(dot - mn);
        l_w = l_w * al + pw;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_w[j] = __fmaf_rn(pw, kv_v[j], o_w[j] * al);
        }
        m_w = mn;
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][d0 + j] = o_w[j];
    }
    __syncthreads();

    if (warp != 0) return;

    float m_tgt = -FLT_MAX;
    float l_tgt = 0.0f;
    float o_tgt[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float lw = s_l[w];
        if (lw > 0.0f) {
            const float mw = s_m[w];
            const float mn = fmaxf(m_tgt, mw);
            const float al_acc = (l_tgt > 0.0f) ? df21_exp2f(m_tgt - mn) : 0.0f;
            const float al_w = df21_exp2f(mw - mn);
            l_tgt = l_tgt * al_acc + lw * al_w;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_tgt[j] = __fmaf_rn(al_w, s_o[w][d0 + j], o_tgt[j] * al_acc);
            }
            m_tgt = mn;
        }
    }
    if constexpr (FMT == TargetKvFormat::kEdenK4V2) {
        if (l_tgt > 0.0f) {
            df21_wht256_warp_inplace(o_tgt, lane);
            df21_eden_apply_signs_8(o_tgt, v_sign);
        }
    }
    df21_merge_self_kv_and_store(q_raw, k_blk, v_blk, m_tgt, l_tgt, o_tgt, M, d0, out_f32 + qb);
}

// ----------------------------------------------------------------------------
// 6b. Split-K=4 Target KV Attention Stage 1 (144 CTAs @ M=3, 384 CTAs @ M=8!)
//     Accumulates 32-way split across n_sel in rotated EDEN space -> sk buffers.
// ----------------------------------------------------------------------------
template <TargetKvFormat FMT>
__global__ void __launch_bounds__(256)
df21_cross_self_attn_splitk_d256_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_bytes,
    const float* __restrict__ k_tgt_f32,
    const float* __restrict__ v_tgt_f32,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ topk_cnt,
    const int32_t* __restrict__ d_past_len,
    float* __restrict__ sk_o,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    int past_len,
    int M,
    int topk_cap,
    int kv_row_cap,
    uint32_t target_layer_idx,
    int per_slot_topk)
{
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int sk = static_cast<int>(blockIdx.z);
    if (h >= static_cast<int>(kNumAttentionHeads) || m >= M || sk >= static_cast<int>(kAttnSplitK)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 3;

    __shared__ float s_o[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const int seq_len = (d_past_len != nullptr) ? *d_past_len : past_len;
    const bool has_tgt = (seq_len > 0) && (topk_cap > 0) &&
                         ((FMT == TargetKvFormat::kFloat32)
                            ? (k_tgt_f32 != nullptr && v_tgt_f32 != nullptr)
                            : (kv_bytes != nullptr));
    const bool use_sparse = has_tgt && (topk_idx != nullptr);
    const int32_t* idx_row = use_sparse
        ? (topk_idx + (per_slot_topk ? static_cast<size_t>(m) * static_cast<size_t>(topk_cap) : 0ull))
        : nullptr;
    int n_sel = 0;
    int start_p = 0;
    if (has_tgt) {
        if (use_sparse) {
            n_sel = (topk_cnt != nullptr) ? min(topk_cnt[per_slot_topk ? m : 0], topk_cap) : topk_cap;
            if (n_sel < 0) n_sel = 0;
        } else {
            start_p = (seq_len > topk_cap) ? (seq_len - topk_cap) : 0;
            n_sel = seq_len - start_p;
        }
    }

    const size_t sk_idx = (static_cast<size_t>(m) * kNumAttentionHeads + static_cast<size_t>(h)) * kAttnSplitK
                        + static_cast<size_t>(sk);
    const int start_i = (sk << 3) + warp;
    if (start_i >= n_sel) {
        if (warp == 0) {
            if (lane == 0) {
                sk_m[sk_idx] = -FLT_MAX;
                sk_l[sk_idx] = 0.0f;
            }
            float* od = sk_o + sk_idx * kHeadDim + d0;
            *reinterpret_cast<float4*>(od) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(od + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        return;
    }

    const size_t qb = (static_cast<size_t>(m) * kNumAttentionHeads + static_cast<size_t>(h)) * kHeadDim + static_cast<size_t>(d0);
    const float4 qa = *reinterpret_cast<const float4*>(q_in + qb);
    const float4 qb4 = *reinterpret_cast<const float4*>(q_in + qb + 4);
    float q_tgt[8] = {
        qa.x * kAttnScaleLog2e, qa.y * kAttnScaleLog2e, qa.z * kAttnScaleLog2e, qa.w * kAttnScaleLog2e,
        qb4.x * kAttnScaleLog2e, qb4.y * kAttnScaleLog2e, qb4.z * kAttnScaleLog2e, qb4.w * kAttnScaleLog2e
    };
    if constexpr (FMT == TargetKvFormat::kEdenK4V2) {
        const uint8_t k_sign = df21_eden_rademacher_byte(target_layer_idx, kEdenRoleKey, lane);
        df21_eden_apply_signs_8(q_tgt, k_sign);
        df21_wht256_warp_inplace(q_tgt, lane);
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_w[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr int kStride = static_cast<int>(kAttnSplitK) * 8; // 32
    for (int i = start_i; i < n_sel; i += kStride) {
        const int p = use_sparse ? idx_row[i] : (start_p + i);
        if (p < 0 || p >= seq_len || (kv_row_cap > 0 && p >= kv_row_cap)) continue;

        float kv_k[8], kv_v[8];
        df21_load_target_kv_row<FMT>(kv_bytes, k_tgt_f32, v_tgt_f32, p, lane, d0, kv_k, kv_v);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = __fmaf_rn(q_tgt[j], kv_k[j], dot);
        dot = df21_wave32_sum(dot);

        const float mn = fmaxf(m_w, dot);
        const float al = (l_w > 0.0f) ? df21_exp2f(m_w - mn) : 0.0f;
        const float pw = df21_exp2f(dot - mn);
        l_w = l_w * al + pw;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_w[j] = __fmaf_rn(pw, kv_v[j], o_w[j] * al);
        }
        m_w = mn;
    }

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][d0 + j] = o_w[j];
    }
    __syncthreads();

    if (warp != 0) return;

    float m_sk = -FLT_MAX;
    float l_sk = 0.0f;
    float o_sk[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float lw = s_l[w];
        if (lw > 0.0f) {
            const float mw = s_m[w];
            const float mn = fmaxf(m_sk, mw);
            const float al_acc = (l_sk > 0.0f) ? df21_exp2f(m_sk - mn) : 0.0f;
            const float al_w = df21_exp2f(mw - mn);
            l_sk = l_sk * al_acc + lw * al_w;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_sk[j] = __fmaf_rn(al_w, s_o[w][d0 + j], o_sk[j] * al_acc);
            }
            m_sk = mn;
        }
    }
    if (lane == 0) {
        sk_m[sk_idx] = m_sk;
        sk_l[sk_idx] = l_sk;
    }
    float* od = sk_o + sk_idx * kHeadDim + d0;
    *reinterpret_cast<float4*>(od) = make_float4(o_sk[0], o_sk[1], o_sk[2], o_sk[3]);
    *reinterpret_cast<float4*>(od + 4) = make_float4(o_sk[4], o_sk[5], o_sk[6], o_sk[7]);
}

// ----------------------------------------------------------------------------
// 6c. Split-K=4 Attention Stage 2 (1 Wave32 per (h, m), 0 B LDS, 1 WHT-256!)
// ----------------------------------------------------------------------------
template <TargetKvFormat FMT>
__global__ void __launch_bounds__(32)
df21_cross_self_attn_reduce_d256_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const float* __restrict__ sk_o,
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    float* __restrict__ out_f32,
    int M,
    uint32_t target_layer_idx)
{
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (h >= static_cast<int>(kNumAttentionHeads) || m >= M) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int d0 = lane << 3;
    const size_t base_sk = (static_cast<size_t>(m) * kNumAttentionHeads + static_cast<size_t>(h)) * kAttnSplitK;

    float m_tgt = -FLT_MAX;
    float l_tgt = 0.0f;
    float o_tgt[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int sk = 0; sk < static_cast<int>(kAttnSplitK); ++sk) {
        const size_t idx = base_sk + static_cast<size_t>(sk);
        const float ls = sk_l[idx];
        if (ls > 0.0f) {
            const float ms = sk_m[idx];
            const float mn = fmaxf(m_tgt, ms);
            const float al_acc = (l_tgt > 0.0f) ? df21_exp2f(m_tgt - mn) : 0.0f;
            const float al_s = df21_exp2f(ms - mn);
            l_tgt = l_tgt * al_acc + ls * al_s;
            const float* op = sk_o + idx * kHeadDim + d0;
            const float4 oa = *reinterpret_cast<const float4*>(op);
            const float4 ob = *reinterpret_cast<const float4*>(op + 4);
            o_tgt[0] = __fmaf_rn(al_s, oa.x, o_tgt[0] * al_acc);
            o_tgt[1] = __fmaf_rn(al_s, oa.y, o_tgt[1] * al_acc);
            o_tgt[2] = __fmaf_rn(al_s, oa.z, o_tgt[2] * al_acc);
            o_tgt[3] = __fmaf_rn(al_s, oa.w, o_tgt[3] * al_acc);
            o_tgt[4] = __fmaf_rn(al_s, ob.x, o_tgt[4] * al_acc);
            o_tgt[5] = __fmaf_rn(al_s, ob.y, o_tgt[5] * al_acc);
            o_tgt[6] = __fmaf_rn(al_s, ob.z, o_tgt[6] * al_acc);
            o_tgt[7] = __fmaf_rn(al_s, ob.w, o_tgt[7] * al_acc);
            m_tgt = mn;
        }
    }
    if constexpr (FMT == TargetKvFormat::kEdenK4V2) {
        if (l_tgt > 0.0f) {
            const uint8_t v_sign = df21_eden_rademacher_byte(target_layer_idx, kEdenRoleValue, lane);
            df21_wht256_warp_inplace(o_tgt, lane);
            df21_eden_apply_signs_8(o_tgt, v_sign);
        }
    }

    const size_t qb = (static_cast<size_t>(m) * kNumAttentionHeads + static_cast<size_t>(h)) * kHeadDim + static_cast<size_t>(d0);
    const float4 qa = *reinterpret_cast<const float4*>(q_in + qb);
    const float4 qb4 = *reinterpret_cast<const float4*>(q_in + qb + 4);
    const float q_raw[8] = {
        qa.x * kAttnScaleLog2e, qa.y * kAttnScaleLog2e, qa.z * kAttnScaleLog2e, qa.w * kAttnScaleLog2e,
        qb4.x * kAttnScaleLog2e, qb4.y * kAttnScaleLog2e, qb4.z * kAttnScaleLog2e, qb4.w * kAttnScaleLog2e
    };
    df21_merge_self_kv_and_store(q_raw, k_blk, v_blk, m_tgt, l_tgt, o_tgt, M, d0, out_f32 + qb);
}

// ----------------------------------------------------------------------------
// 7. Build LiteTree Features [M * C, 6145] = [logprob, hidden_norm(h), embed_norm(e)]
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
df21_litetree_feats_kernel(
    const float* __restrict__ draft_logprob,
    const float* __restrict__ h_norm,
    const float* __restrict__ cand_embeds,
    const float* __restrict__ embed_norm_w,
    float* __restrict__ out_feats,
    uint32_t M,
    uint32_t C,
    uint32_t D,
    float eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= M * C) return;
    const uint32_t s = row / C;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* ce = cand_embeds + static_cast<size_t>(row) * D;
    float* dst = out_feats + static_cast<size_t>(row) * (2u * D + 1u);
    const float* hn = h_norm + static_cast<size_t>(s) * D;

    float ss = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float v = ce[d];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = df21_wave32_sum(ss);
    __shared__ float s_sum[8];
    if (lane == 0u) s_sum[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        dst[0] = draft_logprob[row];
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (uint32_t d = tid; d < D; d += 256u) {
        dst[1u + d] = hn[d];
        dst[1u + D + d] = ce[d] * inv * embed_norm_w[d];
    }
}

inline size_t align256(size_t n) noexcept {
    return (n + 255ull) & ~255ull;
}

template <TargetKvFormat FMT>
inline void launch_df21_attn(
    const DFly21GpuScratch& scratch,
    const DFly21TargetKvView& kv,
    int layer_idx,
    int M,
    bool use_splitk4,
    StreamHandle stream)
{
    const uint32_t uM = static_cast<uint32_t>(M);
    const dim3 blk(256u, 1u, 1u);
    const uint8_t* kv_b = (FMT == TargetKvFormat::kFloat32) ? nullptr : static_cast<const uint8_t*>(kv.kv_bytes[layer_idx]);
    const float* kf = (FMT == TargetKvFormat::kFloat32) ? kv.k_f32[layer_idx] : nullptr;
    const float* vf = (FMT == TargetKvFormat::kFloat32) ? kv.v_f32[layer_idx] : nullptr;
    const int per_slot = kv.per_slot_topk ? 1 : 0;

    if (use_splitk4) {
        const dim3 sk_grid(kNumAttentionHeads, uM, kAttnSplitK);
        hipLaunchKernelGGL(
            (df21_cross_self_attn_splitk_d256_kernel<FMT>), sk_grid, blk, 0, stream,
            scratch.q, kv_b, kf, vf,
            kv.topk_idx[layer_idx], kv.topk_count[layer_idx], kv.d_past_len,
            scratch.attn_sk_o, scratch.attn_sk_m, scratch.attn_sk_l,
            kv.past_len, M, kv.topk_cap, kv.kv_row_cap, kv.target_layer_idx[layer_idx], per_slot);
        hipLaunchKernelGGL(
            (df21_cross_self_attn_reduce_d256_kernel<FMT>), dim3(kNumAttentionHeads, uM, 1u), dim3(32u, 1u, 1u), 0, stream,
            scratch.q, scratch.k_blk, scratch.v_blk,
            scratch.attn_sk_o, scratch.attn_sk_m, scratch.attn_sk_l,
            scratch.attn_out, M, kv.target_layer_idx[layer_idx]);
    } else {
        hipLaunchKernelGGL(
            (df21_cross_self_attn_d256_kernel<FMT>), dim3(kNumAttentionHeads, uM, 1u), blk, 0, stream,
            scratch.q, scratch.k_blk, scratch.v_blk, kv_b, kf, vf,
            kv.topk_idx[layer_idx], kv.topk_count[layer_idx], kv.d_past_len,
            scratch.attn_out, kv.past_len, M, kv.topk_cap, kv.kv_row_cap, kv.target_layer_idx[layer_idx], per_slot);
    }
}

}  // namespace

// ----------------------------------------------------------------------------
// DFly21LiteDrafter Host Implementation (post-arena hipMalloc)
// ----------------------------------------------------------------------------
void DFly21LiteDrafter::release() noexcept {
    if (weights_.slab != nullptr) {
        (void)hipFree(weights_.slab);
    }
    if (scratch_.slab != nullptr) {
        (void)hipFree(scratch_.slab);
    }
    weights_ = {};
    scratch_ = {};
    loaded_ = false;
}

bool DFly21LiteDrafter::load_from_safetensors(
    const std::string& path,
    std::string* err_out,
    bool verify_sha256)
{
    auto fail = [&](const std::string& msg) -> bool {
        release();
        if (err_out) *err_out = msg;
        return false;
    };

    release();
    DFly21CpuWeights cpu;
    std::string load_err;
    if (!load_dfly21_safetensors_cpu(path, cpu, &load_err, verify_sha256)) {
        return fail(load_err);
    }

    // Pass 1: compute single-slab weight bytes (256-B aligned; fused qkv & gate_up!).
    size_t w_off = 0;
    auto plan_bytes = [&](size_t bytes) noexcept { w_off += align256(bytes); };
    auto plan_q = [&](const DFly21QuantTensorCPU& t) noexcept {
        plan_bytes(t.data.size());
        plan_bytes(t.scale.size() * sizeof(float));
    };
    auto plan_f = [&](const DFly21FloatTensorCPU& t) noexcept {
        plan_bytes(t.data.size() * sizeof(float));
    };

    plan_q(cpu.fuse_proj);
    for (uint32_t l = 0; l < kNumHiddenLayers; ++l) {
        const auto& ly = cpu.layers[l];
        plan_bytes(ly.q_proj.data.size() + ly.k_proj.data.size() + ly.v_proj.data.size());
        plan_bytes((ly.q_proj.scale.size() + ly.k_proj.scale.size() + ly.v_proj.scale.size()) * sizeof(float));
        plan_q(ly.o_proj);
        plan_bytes(ly.gate_proj.data.size() + ly.up_proj.data.size());
        plan_bytes((ly.gate_proj.scale.size() + ly.up_proj.scale.size()) * sizeof(float));
        plan_q(ly.down_proj);
        plan_f(ly.attn_norm); plan_f(ly.mlp_norm);
    }
    plan_bytes(size_t(kLcNumSlots) * kLcRank * kHiddenSize);
    plan_bytes(size_t(kLcNumSlots) * kLcRank * sizeof(float));
    plan_bytes(size_t(kLcNumSlots) * kHiddenSize * kLcRank);
    plan_bytes(size_t(kLcNumSlots) * kHiddenSize * sizeof(float));
    plan_q(cpu.conf_in_proj); plan_q(cpu.conf_out_proj);
    plan_q(cpu.lt_in_proj); plan_q(cpu.lt_hidden_proj); plan_q(cpu.lt_out_proj);
    plan_f(cpu.mask_token_embed); plan_f(cpu.slot_pos_embed);
    plan_f(cpu.fuse_norm); plan_f(cpu.input_norm); plan_f(cpu.final_norm);
    plan_f(cpu.conf_norm); plan_f(cpu.conf_slot_bias); plan_f(cpu.conf_in_bias); plan_f(cpu.conf_out_bias);
    plan_f(cpu.lt_hidden_norm); plan_f(cpu.lt_embed_norm); plan_f(cpu.lt_slot_bias);
    plan_f(cpu.lt_in_bias); plan_f(cpu.lt_hidden_bias); plan_f(cpu.lt_out_bias);

    if (hipMalloc(&weights_.slab, w_off) != hipSuccess) {
        return fail("hipMalloc failed for DFly21Lite weights slab");
    }
    weights_.slab_bytes = w_off;

    // Pass 2: upload all tensors into the single slab.
    uint8_t* w_base = static_cast<uint8_t*>(weights_.slab);
    size_t cur = 0;
    auto upload_raw = [&](const void* src, size_t bytes, void*& dst_out) -> bool {
        dst_out = w_base + cur;
        const hipError_t err = hipMemcpy(dst_out, src, bytes, hipMemcpyHostToDevice);
        cur += align256(bytes);
        return err == hipSuccess;
    };
    auto upload_q = [&](const DFly21QuantTensorCPU& src, DFly21GpuI8Weight& dst) -> bool {
        void* wp = nullptr;
        void* sp = nullptr;
        if (!upload_raw(src.data.data(), src.data.size(), wp)) return false;
        if (!upload_raw(src.scale.data(), src.scale.size() * sizeof(float), sp)) return false;
        dst.w = static_cast<const int8_t*>(wp);
        dst.scale = static_cast<const float*>(sp);
        dst.rows = static_cast<int>(src.rows);
        dst.cols = static_cast<int>(src.cols);
        return true;
    };
    auto upload_f = [&](const DFly21FloatTensorCPU& src, const float*& dst) -> bool {
        void* fp = nullptr;
        if (!upload_raw(src.data.data(), src.data.size() * sizeof(float), fp)) return false;
        dst = static_cast<const float*>(fp);
        return true;
    };

    if (!upload_q(cpu.fuse_proj, weights_.fuse_proj)) return fail("upload fuse_proj failed");
    for (uint32_t l = 0; l < kNumHiddenLayers; ++l) {
        const auto& cl = cpu.layers[l];
        auto& gl = weights_.layers[l];

        // Pack q+k+v contiguously (0 extra VRAM, 1 launch!).
        const size_t q_wb = cl.q_proj.data.size(), k_wb = cl.k_proj.data.size(), v_wb = cl.v_proj.data.size();
        const size_t q_sn = cl.q_proj.scale.size(), k_sn = cl.k_proj.scale.size(), v_sn = cl.v_proj.scale.size();
        uint8_t* p_qkv_w = w_base + cur; cur += align256(q_wb + k_wb + v_wb);
        float* p_qkv_s = reinterpret_cast<float*>(w_base + cur); cur += align256((q_sn + k_sn + v_sn) * sizeof(float));
        if (hipMemcpy(p_qkv_w, cl.q_proj.data.data(), q_wb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_qkv_w + q_wb, cl.k_proj.data.data(), k_wb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_qkv_w + q_wb + k_wb, cl.v_proj.data.data(), v_wb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_qkv_s, cl.q_proj.scale.data(), q_sn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_qkv_s + q_sn, cl.k_proj.scale.data(), k_sn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_qkv_s + q_sn + k_sn, cl.v_proj.scale.data(), v_sn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            return fail("upload fused qkv_proj failed");
        }
        gl.qkv_proj = {reinterpret_cast<const int8_t*>(p_qkv_w), p_qkv_s, static_cast<int>(kQkvDim), static_cast<int>(kHiddenSize)};
        gl.q_proj = {gl.qkv_proj.w, gl.qkv_proj.scale, static_cast<int>(kHiddenSize), static_cast<int>(kHiddenSize)};
        gl.k_proj = {gl.qkv_proj.w + q_wb, gl.qkv_proj.scale + q_sn, static_cast<int>(kKvDim), static_cast<int>(kHiddenSize)};
        gl.v_proj = {gl.qkv_proj.w + q_wb + k_wb, gl.qkv_proj.scale + q_sn + k_sn, static_cast<int>(kKvDim), static_cast<int>(kHiddenSize)};

        if (!upload_q(cl.o_proj, gl.o_proj)) return fail("upload o_proj failed");

        // Pack gate+up contiguously (0 extra VRAM, 1 fused SwiGLU launch!).
        const size_t g_wb = cl.gate_proj.data.size(), u_wb = cl.up_proj.data.size();
        const size_t g_sn = cl.gate_proj.scale.size(), u_sn = cl.up_proj.scale.size();
        uint8_t* p_gu_w = w_base + cur; cur += align256(g_wb + u_wb);
        float* p_gu_s = reinterpret_cast<float*>(w_base + cur); cur += align256((g_sn + u_sn) * sizeof(float));
        if (hipMemcpy(p_gu_w, cl.gate_proj.data.data(), g_wb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_gu_w + g_wb, cl.up_proj.data.data(), u_wb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_gu_s, cl.gate_proj.scale.data(), g_sn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(p_gu_s + g_sn, cl.up_proj.scale.data(), u_sn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            return fail("upload fused gate_up_proj failed");
        }
        gl.gate_up_proj = {reinterpret_cast<const int8_t*>(p_gu_w), p_gu_s, static_cast<int>(2u * kIntermediateSize), static_cast<int>(kHiddenSize)};
        gl.gate_proj = {gl.gate_up_proj.w, gl.gate_up_proj.scale, static_cast<int>(kIntermediateSize), static_cast<int>(kHiddenSize)};
        gl.up_proj = {gl.gate_up_proj.w + g_wb, gl.gate_up_proj.scale + g_sn, static_cast<int>(kIntermediateSize), static_cast<int>(kHiddenSize)};

        if (!upload_q(cl.down_proj, gl.down_proj) ||
            !upload_f(cl.attn_norm, gl.attn_norm) ||
            !upload_f(cl.mlp_norm, gl.mlp_norm)) {
            return fail("upload layer tail failed");
        }
    }

    // Contiguous LC v/u arrays.
    {
        const size_t vw_slot = size_t(kLcRank) * kHiddenSize;
        const size_t vs_slot = size_t(kLcRank);
        const size_t uw_slot = size_t(kHiddenSize) * kLcRank;
        const size_t us_slot = size_t(kHiddenSize);
        uint8_t* p_vw = w_base + cur; cur += align256(size_t(kLcNumSlots) * vw_slot);
        uint8_t* p_vs = w_base + cur; cur += align256(size_t(kLcNumSlots) * vs_slot * sizeof(float));
        uint8_t* p_uw = w_base + cur; cur += align256(size_t(kLcNumSlots) * uw_slot);
        uint8_t* p_us = w_base + cur; cur += align256(size_t(kLcNumSlots) * us_slot * sizeof(float));
        for (uint32_t s = 0; s < kLcNumSlots; ++s) {
            if (hipMemcpy(p_vw + s * vw_slot, cpu.lc_v_proj[s].data.data(), vw_slot, hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(p_vs + s * vs_slot * sizeof(float), cpu.lc_v_proj[s].scale.data(), vs_slot * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(p_uw + s * uw_slot, cpu.lc_u_proj[s].data.data(), uw_slot, hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(p_us + s * us_slot * sizeof(float), cpu.lc_u_proj[s].scale.data(), us_slot * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
                return fail("upload logit_correction failed");
            }
        }
        weights_.lc_v_w = reinterpret_cast<const int8_t*>(p_vw);
        weights_.lc_v_scale = reinterpret_cast<const float*>(p_vs);
        weights_.lc_u_w = reinterpret_cast<const int8_t*>(p_uw);
        weights_.lc_u_scale = reinterpret_cast<const float*>(p_us);
    }

    if (!upload_q(cpu.conf_in_proj, weights_.conf_in_proj) ||
        !upload_q(cpu.conf_out_proj, weights_.conf_out_proj) ||
        !upload_q(cpu.lt_in_proj, weights_.lt_in_proj) ||
        !upload_q(cpu.lt_hidden_proj, weights_.lt_hidden_proj) ||
        !upload_q(cpu.lt_out_proj, weights_.lt_out_proj) ||
        !upload_f(cpu.mask_token_embed, weights_.mask_token_embed) ||
        !upload_f(cpu.slot_pos_embed, weights_.slot_pos_embed) ||
        !upload_f(cpu.fuse_norm, weights_.fuse_norm) ||
        !upload_f(cpu.input_norm, weights_.input_norm) ||
        !upload_f(cpu.final_norm, weights_.final_norm) ||
        !upload_f(cpu.conf_norm, weights_.conf_norm) ||
        !upload_f(cpu.conf_slot_bias, weights_.conf_slot_bias) ||
        !upload_f(cpu.conf_in_bias, weights_.conf_in_bias) ||
        !upload_f(cpu.conf_out_bias, weights_.conf_out_bias) ||
        !upload_f(cpu.lt_hidden_norm, weights_.lt_hidden_norm) ||
        !upload_f(cpu.lt_embed_norm, weights_.lt_embed_norm) ||
        !upload_f(cpu.lt_slot_bias, weights_.lt_slot_bias) ||
        !upload_f(cpu.lt_in_bias, weights_.lt_in_bias) ||
        !upload_f(cpu.lt_hidden_bias, weights_.lt_hidden_bias) ||
        !upload_f(cpu.lt_out_bias, weights_.lt_out_bias)) {
        return fail("upload head/float tensors failed");
    }

    // Allocate single contiguous scratch slab (~5.0 MiB incl. Split-K=4 + 2-slice quant).
    const size_t B = kBlockSize;
    const size_t D = kHiddenSize;
    const size_t I = kIntermediateSize;
    const size_t KV = kKvDim;
    const size_t LT_MAX = size_t(kBlockSize) * kLiteTreeMaxCandidates;
    const size_t Q_BYTES = (B * I > 3u * D) ? (B * I) : (3u * D); // 32,768 B
    const size_t SK_SLOTS = B * kNumAttentionHeads * kAttnSplitK; // 384

    size_t s_off = 0;
    auto s_plan_bytes = [&](size_t bytes) noexcept -> size_t {
        const size_t o = s_off;
        s_off += align256(bytes);
        return o;
    };
    auto s_plan = [&](size_t elems) noexcept -> size_t {
        return s_plan_bytes(elems * sizeof(float));
    };
    const size_t o_fused_raw = s_plan(D);
    const size_t o_fused = s_plan(D);
    const size_t o_x = s_plan(B * D);
    const size_t o_h_norm = s_plan(B * D);
    const size_t o_q = s_plan(B * D);
    const size_t o_k_blk = s_plan(B * KV);
    const size_t o_v_blk = s_plan(B * KV);
    const size_t o_attn_out = s_plan(B * D);
    const size_t o_attn_sk_o = s_plan(SK_SLOTS * kHeadDim);
    const size_t o_attn_sk_m = s_plan(SK_SLOTS);
    const size_t o_attn_sk_l = s_plan(SK_SLOTS);
    const size_t o_gate = s_plan(B * I);
    const size_t o_up = s_plan(B * I);
    const size_t o_x_qhi = s_plan_bytes(Q_BYTES);
    const size_t o_x_qlo = s_plan_bytes(Q_BYTES);
    const size_t o_x_scale = s_plan(B);
    const size_t o_slot_h = s_plan(B * D);
    const size_t o_lc_mid = s_plan(B * kLcRank);
    const size_t o_conf_mid = s_plan(B * kConfHiddenSize);
    const size_t o_lt_h_norm = s_plan(B * D);
    const size_t o_lt_feats = s_plan(LT_MAX * kLiteTreeInDim);
    const size_t o_lt_z0 = s_plan(LT_MAX * kLiteTreeHiddenDim);
    const size_t o_lt_z1 = s_plan(LT_MAX * kLiteTreeHiddenDim);

    if (hipMalloc(&scratch_.slab, s_off) != hipSuccess) {
        return fail("hipMalloc failed for DFly21Lite scratch slab");
    }
    scratch_.slab_bytes = s_off;
    uint8_t* sb = static_cast<uint8_t*>(scratch_.slab);
    scratch_.fused_raw = reinterpret_cast<float*>(sb + o_fused_raw);
    scratch_.fused = reinterpret_cast<float*>(sb + o_fused);
    scratch_.x = reinterpret_cast<float*>(sb + o_x);
    scratch_.h_norm = reinterpret_cast<float*>(sb + o_h_norm);
    scratch_.q = reinterpret_cast<float*>(sb + o_q);
    scratch_.k_blk = reinterpret_cast<float*>(sb + o_k_blk);
    scratch_.v_blk = reinterpret_cast<float*>(sb + o_v_blk);
    scratch_.attn_out = reinterpret_cast<float*>(sb + o_attn_out);
    scratch_.attn_sk_o = reinterpret_cast<float*>(sb + o_attn_sk_o);
    scratch_.attn_sk_m = reinterpret_cast<float*>(sb + o_attn_sk_m);
    scratch_.attn_sk_l = reinterpret_cast<float*>(sb + o_attn_sk_l);
    scratch_.gate = reinterpret_cast<float*>(sb + o_gate);
    scratch_.up = reinterpret_cast<float*>(sb + o_up);
    scratch_.x_qhi = reinterpret_cast<int8_t*>(sb + o_x_qhi);
    scratch_.x_qlo = reinterpret_cast<int8_t*>(sb + o_x_qlo);
    scratch_.x_scale = reinterpret_cast<float*>(sb + o_x_scale);
    scratch_.slot_hiddens = reinterpret_cast<float*>(sb + o_slot_h);
    scratch_.lc_mid = reinterpret_cast<float*>(sb + o_lc_mid);
    scratch_.conf_mid = reinterpret_cast<float*>(sb + o_conf_mid);
    scratch_.lt_h_norm = reinterpret_cast<float*>(sb + o_lt_h_norm);
    scratch_.lt_feats = reinterpret_cast<float*>(sb + o_lt_feats);
    scratch_.lt_z0 = reinterpret_cast<float*>(sb + o_lt_z0);
    scratch_.lt_z1 = reinterpret_cast<float*>(sb + o_lt_z1);

    loaded_ = true;
    return true;
}

int DFly21LiteDrafter::forward(
    const float* d_anchor_embed,
    const float* d_h0,
    const float* d_h1,
    const float* d_h2,
    const DFly21TargetKvView& kv,
    int M,
    float* d_corrected_hiddens_out,
    float* d_slot_confidences_out,
    const float* d_carry_embeds,
    int carry_slots,
    StreamHandle stream,
    float* d_slot_hiddens_out,
    const float* d_prefused_hidden) const
{
    if (!loaded_ || !d_anchor_embed || !d_corrected_hiddens_out) return -1;
    if (M < 1 || M > static_cast<int>(kBlockSize)) return -1;
    if (d_prefused_hidden == nullptr && (!d_h0 || !d_h1 || !d_h2)) return -1;

    const uint32_t uM = static_cast<uint32_t>(M);
    const uint32_t uCarry = (carry_slots > 0 && d_carry_embeds != nullptr) ? static_cast<uint32_t>(carry_slots) : 0u;
    const dim3 blk(256u, 1u, 1u);
    auto grid_n = [](uint32_t N) noexcept { return dim3((N + 7u) >> 3, 1u, 1u); };

    // Graph-capture contract: zero host branch on kv.d_past_len!
    // Always use Split-K=4 when kv.d_past_len != nullptr (or non-graph past_len >= 128).
    const bool use_splitk4 = (kv.d_past_len != nullptr) || (kv.past_len >= 128);

    // 1. fuse012 (per-segment 2-slice quant + b128 + v_dot4_i32_iu8!)
    const float* fused_ptr = d_prefused_hidden;
    if (fused_ptr == nullptr) {
        hipLaunchKernelGGL(
            (df21_quant_2slice_kernel<true>), dim3(3u, 1u, 1u), blk, 0, stream,
            nullptr, d_h0, d_h1, d_h2, scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale, 3u, kHiddenSize);
        hipLaunchKernelGGL(
            (df21_fuse012_sdot4_kernel<true>), grid_n(kHiddenSize), blk, 0, stream,
            scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
            weights_.fuse_proj.w, weights_.fuse_proj.scale,
            scratch_.fused_raw, kHiddenSize, kHiddenSize);
        hipLaunchKernelGGL(
            df21_rmsnorm_f32_kernel, dim3(1u, 1u, 1u), blk, 0, stream,
            scratch_.fused_raw, weights_.fuse_norm, scratch_.fused, 1u, kHiddenSize, kRmsNormEps);
        fused_ptr = scratch_.fused;
    }

    // 2. input_norm(tok_embeds) + fused + slot_pos_embed
    hipLaunchKernelGGL(
        df21_build_input_kernel, dim3(uM, 1u, 1u), blk, 0, stream,
        d_anchor_embed, d_carry_embeds, weights_.mask_token_embed, weights_.input_norm,
        fused_ptr, weights_.slot_pos_embed, scratch_.x, uM, uCarry, kHiddenSize, kRmsNormEps);

    // 3. Two transformer layers (fused qkv + fused gate/up/SwiGLU + b128/sdot4 + Split-K=4 attn!)
    auto run_layers = [&]<int BM>() {
        for (uint32_t l = 0; l < kNumHiddenLayers; ++l) {
            const auto& ly = weights_.layers[l];
            hipLaunchKernelGGL(
                (df21_rmsnorm_quant_2slice_kernel<false>), dim3(uM, 1u, 1u), blk, 0, stream,
                scratch_.x, ly.attn_norm, nullptr,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale, uM, kHiddenSize, kRmsNormEps);

            hipLaunchKernelGGL(
                (df21_qkv_fused_sdot4_kernel<BM, true>), grid_n(kQkvDim), blk, 0, stream,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
                ly.qkv_proj.w, ly.qkv_proj.scale,
                scratch_.q, scratch_.k_blk, scratch_.v_blk, uM);

            if (kv.format == TargetKvFormat::kEdenK4V2) {
                launch_df21_attn<TargetKvFormat::kEdenK4V2>(scratch_, kv, static_cast<int>(l), M, use_splitk4, stream);
            } else if (kv.format == TargetKvFormat::kPlainK4V2) {
                launch_df21_attn<TargetKvFormat::kPlainK4V2>(scratch_, kv, static_cast<int>(l), M, use_splitk4, stream);
            } else {
                launch_df21_attn<TargetKvFormat::kFloat32>(scratch_, kv, static_cast<int>(l), M, use_splitk4, stream);
            }

            hipLaunchKernelGGL(
                (df21_quant_2slice_kernel<false>), dim3(uM, 1u, 1u), blk, 0, stream,
                scratch_.attn_out, nullptr, nullptr, nullptr,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale, uM, kHiddenSize);
            hipLaunchKernelGGL(
                (df21_i8_linear_sdot4_kernel<BM, kEpiAddResid, true, 256>), grid_n(kHiddenSize), blk, 0, stream,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
                ly.o_proj.w, ly.o_proj.scale, nullptr, nullptr, scratch_.x,
                uM, kHiddenSize, kHiddenSize, 0u, 0u);

            hipLaunchKernelGGL(
                (df21_rmsnorm_quant_2slice_kernel<false>), dim3(uM, 1u, 1u), blk, 0, stream,
                scratch_.x, ly.mlp_norm, nullptr,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale, uM, kHiddenSize, kRmsNormEps);
            hipLaunchKernelGGL(
                (df21_gate_up_swiglu_sdot4_kernel<BM, true>), dim3(kIntermediateSize >> 2, 1u, 1u), blk, 0, stream,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
                ly.gate_up_proj.w, ly.gate_up_proj.scale, scratch_.gate, uM);

            hipLaunchKernelGGL(
                (df21_quant_2slice_kernel<false>), dim3(uM, 1u, 1u), blk, 0, stream,
                scratch_.gate, nullptr, nullptr, nullptr,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale, uM, kIntermediateSize);
            hipLaunchKernelGGL(
                (df21_i8_linear_sdot4_kernel<BM, kEpiAddResid, true, 256>), grid_n(kHiddenSize), blk, 0, stream,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
                ly.down_proj.w, ly.down_proj.scale, nullptr, nullptr, scratch_.x,
                uM, kHiddenSize, kIntermediateSize, 0u, 0u);
        }
    };
    if (uM <= 4u) run_layers.template operator()<4>();
    else          run_layers.template operator()<8>();

    // 4. final_norm + Rank-128 per-slot logit_correction (ZERO D2D memcpy!)
    //    - When d_slot_hiddens_out == nullptr, writes final_norm directly into d_corrected_hiddens_out.
    //    - When d_slot_hiddens_out != nullptr, writes final_norm there and fuses resid_src + lc_u.
    float* slot_h_ptr = (d_slot_hiddens_out != nullptr) ? d_slot_hiddens_out : d_corrected_hiddens_out;
    const float* resid_src = (slot_h_ptr != d_corrected_hiddens_out) ? slot_h_ptr : nullptr;
    hipLaunchKernelGGL(
        (df21_rmsnorm_quant_2slice_kernel<true>), dim3(uM, 1u, 1u), blk, 0, stream,
        scratch_.x, weights_.final_norm, slot_h_ptr,
        scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale, uM, kHiddenSize, kRmsNormEps);

    const uint32_t n_corr = (uM < kLcNumSlots) ? uM : kLcNumSlots;
    hipLaunchKernelGGL(
        df21_lc_v_batched_sdot4_kernel, dim3((kLcRank + 1u) >> 1, n_corr, 1u), dim3(64u, 1u, 1u), 0, stream,
        scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
        weights_.lc_v_w, weights_.lc_v_scale, scratch_.lc_mid, n_corr);
    hipLaunchKernelGGL(
        df21_lc_u_batched_b128_kernel, dim3((kHiddenSize + 7u) >> 3, n_corr, 1u), blk, 0, stream,
        scratch_.lc_mid, weights_.lc_u_w, weights_.lc_u_scale,
        resid_src, d_corrected_hiddens_out, n_corr);

    // 5. confidence_head (with LC input -> calibrated p_slot[0..M-1], 128 CTAs for conf_in!)
    if (d_slot_confidences_out != nullptr) {
        hipLaunchKernelGGL(
            (df21_rmsnorm_quant_2slice_kernel<false>), dim3(uM, 1u, 1u), blk, 0, stream,
            d_corrected_hiddens_out, weights_.conf_norm, nullptr,
            scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale, uM, kHiddenSize, kRmsNormEps);
        if (uM <= 4u) {
            hipLaunchKernelGGL(
                (df21_i8_linear_sdot4_kernel<4, kEpiSlotBiasSilu, false, 32>), dim3(kConfHiddenSize, 1u, 1u), dim3(32u, 1u, 1u), 0, stream,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
                weights_.conf_in_proj.w, weights_.conf_in_proj.scale,
                weights_.conf_in_bias, weights_.conf_slot_bias, scratch_.conf_mid,
                uM, kConfHiddenSize, kHiddenSize, 0u, 0u);
            hipLaunchKernelGGL(
                (df21_i8_linear_f32_kernel<4, kEpiSigmoid, false>), grid_n(1u), blk, 0, stream,
                scratch_.conf_mid, weights_.conf_out_proj.w, weights_.conf_out_proj.scale,
                weights_.conf_out_bias, nullptr, d_slot_confidences_out,
                uM, 1u, kConfHiddenSize, 0u, 0u);
        } else {
            hipLaunchKernelGGL(
                (df21_i8_linear_sdot4_kernel<8, kEpiSlotBiasSilu, false, 32>), dim3(kConfHiddenSize, 1u, 1u), dim3(32u, 1u, 1u), 0, stream,
                scratch_.x_qhi, scratch_.x_qlo, scratch_.x_scale,
                weights_.conf_in_proj.w, weights_.conf_in_proj.scale,
                weights_.conf_in_bias, weights_.conf_slot_bias, scratch_.conf_mid,
                uM, kConfHiddenSize, kHiddenSize, 0u, 0u);
            hipLaunchKernelGGL(
                (df21_i8_linear_f32_kernel<8, kEpiSigmoid, false>), grid_n(1u), blk, 0, stream,
                scratch_.conf_mid, weights_.conf_out_proj.w, weights_.conf_out_proj.scale,
                weights_.conf_out_bias, nullptr, d_slot_confidences_out,
                uM, 1u, kConfHiddenSize, 0u, 0u);
        }
    }

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int DFly21LiteDrafter::score_litetree(
    const float* d_draft_logprob,
    const float* d_aligned_hiddens,
    const float* d_cand_embeds,
    int M, int C,
    float* d_scores_out,
    StreamHandle stream) const
{
    if (!loaded_ || !d_draft_logprob || !d_aligned_hiddens || !d_cand_embeds || !d_scores_out) return -1;
    if (M < 1 || M > static_cast<int>(kBlockSize) || C < 1 || C > static_cast<int>(kLiteTreeMaxCandidates)) {
        return -1;
    }
    const uint32_t uM = static_cast<uint32_t>(M);
    const uint32_t uC = static_cast<uint32_t>(C);
    const uint32_t total = uM * uC;
    const dim3 blk(256u, 1u, 1u);
    auto grid_n = [](uint32_t N) noexcept { return dim3((N + 7u) >> 3, 1u, 1u); };

    hipLaunchKernelGGL(
        df21_rmsnorm_f32_kernel, dim3(uM, 1u, 1u), blk, 0, stream,
        d_aligned_hiddens, weights_.lt_hidden_norm, scratch_.lt_h_norm, uM, kHiddenSize, kRmsNormEps);
    hipLaunchKernelGGL(
        df21_litetree_feats_kernel, dim3(total, 1u, 1u), blk, 0, stream,
        d_draft_logprob, scratch_.lt_h_norm, d_cand_embeds, weights_.lt_embed_norm,
        scratch_.lt_feats, uM, uC, kHiddenSize, kRmsNormEps);

    for (uint32_t r0 = 0u; r0 < total; r0 += 8u) {
        const uint32_t rc = (total - r0 < 8u) ? (total - r0) : 8u;
        hipLaunchKernelGGL(
            (df21_i8_linear_f32_kernel<8, kEpiSlotBiasSilu, false>), grid_n(kLiteTreeHiddenDim), blk, 0, stream,
            scratch_.lt_feats + static_cast<size_t>(r0) * kLiteTreeInDim,
            weights_.lt_in_proj.w, weights_.lt_in_proj.scale,
            weights_.lt_in_bias, weights_.lt_slot_bias,
            scratch_.lt_z0 + static_cast<size_t>(r0) * kLiteTreeHiddenDim,
            rc, kLiteTreeHiddenDim, kLiteTreeInDim, r0, uC);
        hipLaunchKernelGGL(
            (df21_i8_linear_f32_kernel<8, kEpiSilu, false>), grid_n(kLiteTreeHiddenDim), blk, 0, stream,
            scratch_.lt_z0 + static_cast<size_t>(r0) * kLiteTreeHiddenDim,
            weights_.lt_hidden_proj.w, weights_.lt_hidden_proj.scale,
            weights_.lt_hidden_bias, nullptr,
            scratch_.lt_z1 + static_cast<size_t>(r0) * kLiteTreeHiddenDim,
            rc, kLiteTreeHiddenDim, kLiteTreeHiddenDim, 0u, 0u);
        hipLaunchKernelGGL(
            (df21_i8_linear_f32_kernel<8, kEpiNone, false>), grid_n(1u), blk, 0, stream,
            scratch_.lt_z1 + static_cast<size_t>(r0) * kLiteTreeHiddenDim,
            weights_.lt_out_proj.w, weights_.lt_out_proj.scale,
            weights_.lt_out_bias, nullptr,
            d_scores_out + r0,
            rc, 1u, kLiteTreeHiddenDim, 0u, 0u);
    }

    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

}  // namespace dfly21_rt
}  // namespace nemochonk
}  // namespace hf

#endif  // NEFON_DFLY21_HAS_HIP
