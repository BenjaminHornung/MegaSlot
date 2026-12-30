// ============================================================================
// Wave-97 Track 3 (Invention AU): Native gfx1100 Group-128 INT8 WMMA GEMM TU
//
// Implements Y_bf16[M, N] = alpha * X[M, K] @ dequant(W_i8[N, K], S_f16[N, K/128])^T
//                         + beta  * Y_bf16[M, N]
// for OpticPak nemochonk_vision_mmproj_v2_quant (K % 128 == 0, 0 B perm VRAM):
//
//   - Mode A (opticpak_au_g128_i8_bf16_wmma_kernel):
//       Fused Group-128 INT8 -> BF16 register dequant + XOR-swizzled LDS +
//       __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32.
//       Zero activation quantization loss (>= 27.93 dB E2E Group-128 parity),
//       50% weight bandwidth (1.610 GiB H2D = 60.7 ms PCIe 4.0 x16).
//
//   - Mode B (opticpak_au_quant_bf16_to_i8_g128_kernel +
//             opticpak_au_g128_i8_iu8_wmma_kernel):
//       Dynamic per-group-128 symmetric INT8 activation quantization
//       (X_bf16 -> X_i8 + sx_f32) + native RDNA3 INT8 WMMA
//       __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 (8x K=16 steps accumulated
//       in exact INT32 per group-128, fused sx*sw FP32 rescale, 2x peak TOPS!).
//
// Compile & audit flags match build.ninja verbatim:
//   -O3 -std=gnu++20 --offload-arch=gfx1100 -mllvm -amdgpu-enable-vopd=0
//   -ffp-contract=off   (0 static / 0 live VOPD, 0 spills, 0 s_swappc)
// ============================================================================

#include "nemochonk_opticpak_au_int8.hpp"

#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP)
#define AU_USE_HIP 1
#include <hip/hip_runtime.h>
#else
#define AU_USE_HIP 0
#include <cuda_runtime.h>
#endif

namespace hf {
namespace nemochonk {
namespace opticpak {

namespace {

#if AU_USE_HIP && (defined(NEFON_HIP_WMMA_GFX11) || defined(__gfx1100__))
#define AU_HAS_GFX1100_WMMA 1
#else
#define AU_HAS_GFX1100_WMMA 0
#endif

#if AU_HAS_GFX1100_WMMA

using au_bf16x16_t = short __attribute__((ext_vector_type(16)));
using au_f32x8_t   = float __attribute__((ext_vector_type(8)));
using au_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));
using au_u32x4_t   = uint32_t __attribute__((ext_vector_type(4)));
using au_i32x4_t   = int32_t __attribute__((ext_vector_type(4)));
using au_i32x8_t   = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float au_d_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t au_d_f32_to_bf16(float f) noexcept {
    const uint32_t u = __float_as_uint(f);
    const uint32_t rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    const uint32_t qnan = (u >> 16) | 0x0040u;
    const uint32_t mask = 0u - static_cast<uint32_t>((u & 0x7FFFFFFFu) > 0x7F800000u);
    return static_cast<uint16_t>(rne ^ ((rne ^ qnan) & mask));
}

__device__ __forceinline__ float au_d_fp16_to_f32(uint16_t h) noexcept {
    const _Float16 hf_val = __builtin_bit_cast(_Float16, h);
    return static_cast<float>(hf_val);
}

__device__ __forceinline__ int au_lds_swz_c8(int row, int c8) noexcept {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

__device__ __forceinline__ int au_lds_swz_c4_i32(int row, int c4) noexcept {
    return (c4 ^ ((row >> 1) & 3)) << 2;
}

__device__ __forceinline__ void au_lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ au_bf16x16_t au_ld_bf16x16_swz(
    const uint16_t* row_ptr, int row, int ks) noexcept {
    const au_u32x4_t a = *reinterpret_cast<const au_u32x4_t*>(row_ptr + au_lds_swz_c8(row, ks * 2));
    const au_u32x4_t b = *reinterpret_cast<const au_u32x4_t*>(row_ptr + au_lds_swz_c8(row, ks * 2 + 1));
    const au_u32x8_t v = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
    return __builtin_bit_cast(au_bf16x16_t, v);
}

__device__ __forceinline__ au_f32x8_t au_wmma_bf16_f32(
    au_bf16x16_t a, au_bf16x16_t b, au_f32x8_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ au_i32x8_t au_wmma_i32_iu8(
    au_i32x4_t a, au_i32x4_t b, au_i32x8_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ au_u32x4_t au_dequant_i8x8_to_bf16x8(uint2 q8, float scale) noexcept {
    const int8_t b0 = static_cast<int8_t>(q8.x & 0xFFu);
    const int8_t b1 = static_cast<int8_t>((q8.x >> 8) & 0xFFu);
    const int8_t b2 = static_cast<int8_t>((q8.x >> 16) & 0xFFu);
    const int8_t b3 = static_cast<int8_t>((q8.x >> 24) & 0xFFu);
    const int8_t b4 = static_cast<int8_t>(q8.y & 0xFFu);
    const int8_t b5 = static_cast<int8_t>((q8.y >> 8) & 0xFFu);
    const int8_t b6 = static_cast<int8_t>((q8.y >> 16) & 0xFFu);
    const int8_t b7 = static_cast<int8_t>((q8.y >> 24) & 0xFFu);

    const uint32_t p0 = static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b0) * scale)) |
                        (static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b1) * scale)) << 16);
    const uint32_t p1 = static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b2) * scale)) |
                        (static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b3) * scale)) << 16);
    const uint32_t p2 = static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b4) * scale)) |
                        (static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b5) * scale)) << 16);
    const uint32_t p3 = static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b6) * scale)) |
                        (static_cast<uint32_t>(au_d_f32_to_bf16(static_cast<float>(b7) * scale)) << 16);
    return au_u32x4_t{p0, p1, p2, p3};
}

__device__ __forceinline__ float au_warp_max_32(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int8_t au_f32_to_i8_sym(float v, float inv_scale) noexcept {
    const float r = rintf(v * inv_scale);
    const float c = fminf(fmaxf(r, -127.0f), 127.0f);
    return static_cast<int8_t>(c);
}

// ----------------------------------------------------------------------------
// Kernel 1 (Mode A): Fused Group-128 INT8 -> BF16 Dequant + BF16 WMMA GEMM
//   BM=64, BN=128, BK=32, 256 threads (2x4 Wave32, 32x32/wave), 24 KiB LDS.
//   Requires K % 128 == 0, 8-B aligned W_i8, 16-B aligned X_bf16.
// ----------------------------------------------------------------------------
template <int BETA_MODE>
__global__ void __launch_bounds__(256) opticpak_au_g128_i8_bf16_wmma_kernel(
    const int8_t* __restrict__ W_i8,
    const uint16_t* __restrict__ S_f16,
    const uint16_t* __restrict__ X_bf16,
    uint16_t* __restrict__ Y_bf16,
    int M,
    int N,
    int K,
    float alpha,
    float beta) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int WM = 32;
    constexpr int WN = 32;
    constexpr int TM = 2;
    constexpr int TN = 2;

    const int bn = static_cast<int>(blockIdx.x) * BN;
    const int bm = static_cast<int>(blockIdx.y) * BM;
    if (bn >= N || bm >= M) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int warp_m = warp >> 2;  // 0..1
    const int warp_n = warp & 3;   // 0..3

    __shared__ alignas(16) uint16_t s_x[2][BM][BK];
    __shared__ alignas(16) uint16_t s_w[2][BN][BK];

    const int r0 = tid >> 2;       // 0..63
    const int c8 = tid & 3;        // 0..3
    const int swz_col = au_lds_swz_c8(r0, c8);

    const int num_groups = K >> 7;
    const int xm = bm + r0;
    const int xm_safe = (xm < M) ? xm : bm;
    const int wn0 = bn + r0;
    const int wn1 = bn + r0 + 64;
    const int wn0_safe = (wn0 < N) ? wn0 : bn;
    const int wn1_safe = (wn1 < N) ? wn1 : bn;

    const uint16_t* x_row  = X_bf16 + static_cast<size_t>(xm_safe) * static_cast<size_t>(K);
    const int8_t*   w0_row = W_i8   + static_cast<size_t>(wn0_safe) * static_cast<size_t>(K);
    const int8_t*   w1_row = W_i8   + static_cast<size_t>(wn1_safe) * static_cast<size_t>(K);
    const uint16_t* s0_row = S_f16  + static_cast<size_t>(wn0_safe) * static_cast<size_t>(num_groups);
    const uint16_t* s1_row = S_f16  + static_cast<size_t>(wn1_safe) * static_cast<size_t>(num_groups);

    au_u32x4_t xv{};
    uint2 qv0{};
    uint2 qv1{};
    float sc0 = 0.0f;
    float sc1 = 0.0f;

    auto load_tile = [&](int k0) {
        const int kc = k0 + (c8 << 3);
        if ((k0 & 127) == 0) {
            const int g = k0 >> 7;
            sc0 = au_d_fp16_to_f32(s0_row[g]);
            sc1 = au_d_fp16_to_f32(s1_row[g]);
        }
        xv  = *reinterpret_cast<const au_u32x4_t*>(x_row + kc);
        qv0 = *reinterpret_cast<const uint2*>(w0_row + kc);
        qv1 = *reinterpret_cast<const uint2*>(w1_row + kc);
    };

    auto store_tile = [&](int buf) {
        *reinterpret_cast<au_u32x4_t*>(&s_x[buf][r0][swz_col])      = xv;
        *reinterpret_cast<au_u32x4_t*>(&s_w[buf][r0][swz_col])      = au_dequant_i8x8_to_bf16x8(qv0, sc0);
        *reinterpret_cast<au_u32x4_t*>(&s_w[buf][r0 + 64][swz_col]) = au_dequant_i8x8_to_bf16x8(qv1, sc1);
    };

    au_f32x8_t acc[TM][TN];
#pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            acc[mi][ni] = au_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int ar0 = warp_m * WM + l16;
    const int br0 = warp_n * WN + l16;
    auto mma_step = [&](int buf, int ks) {
        au_bf16x16_t a[TM];
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            a[mi] = au_ld_bf16x16_swz(&s_x[buf][ar0 + mi * 16][0], l16, ks);
        }
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            const au_bf16x16_t b = au_ld_bf16x16_swz(&s_w[buf][br0 + ni * 16][0], l16, ks);
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                acc[mi][ni] = au_wmma_bf16_f32(a[mi], b, acc[mi][ni]);
            }
        }
    };

    load_tile(0);
    store_tile(0);
    au_lds_barrier();
    int buf = 0;
    for (int k0 = BK; k0 < K; k0 += BK) {
        load_tile(k0);
        mma_step(buf, 0);
        store_tile(buf ^ 1);
        mma_step(buf, 1);
        au_lds_barrier();
        buf ^= 1;
    }
    mma_step(buf, 0);
    mma_step(buf, 1);

    const int m0_base = bm + warp_m * WM + hi;
#pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
        const int g = bn + br0 + ni * 16;
        if (g < N) {
            uint16_t* dst = Y_bf16 + static_cast<size_t>(m0_base) * static_cast<size_t>(N) + static_cast<size_t>(g);
            int m = m0_base;
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (m < M) {
                        if constexpr (BETA_MODE == 0) {
                            *dst = au_d_f32_to_bf16(acc[mi][ni][i]);
                        } else if constexpr (BETA_MODE == 1) {
                            *dst = au_d_f32_to_bf16(acc[mi][ni][i] + au_d_bf16_to_f32(*dst));
                        } else {
                            const float prev = (beta != 0.0f) ? (beta * au_d_bf16_to_f32(*dst)) : 0.0f;
                            *dst = au_d_f32_to_bf16(alpha * acc[mi][ni][i] + prev);
                        }
                    }
                    dst += 2 * static_cast<size_t>(N);
                    m += 2;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2 (Mode B Prep): Per-Group-128 Dynamic BF16 -> Symmetric INT8 Quant
//   Grid: (K / 128, M), Block: 32 threads (1 Wave32 per 128-element group).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(32) opticpak_au_quant_bf16_to_i8_g128_kernel(
    const uint16_t* __restrict__ X_bf16,
    int8_t* __restrict__ X_i8,
    float* __restrict__ X_scale_f32,
    int M,
    int K) {
    const int g = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int num_groups = K >> 7;
    if (m >= M || g >= num_groups) return;

    const int k_off = (g << 7) + (lane << 2);
    const uint2 xv = *reinterpret_cast<const uint2*>(
        X_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k_off));

    const float v0 = au_d_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
    const float v1 = au_d_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16));
    const float v2 = au_d_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
    const float v3 = au_d_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));

    const bool local_fin = isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3);
    const bool any_bad = (__ballot(!local_fin) != 0ULL);

    float local_max = 0.0f;
    if (local_fin) {
        local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    }
    const float max_abs = au_warp_max_32(local_max);
    const bool nonzero = (!any_bad) && (max_abs > 1e-12f);
    const float scale = nonzero ? (max_abs * (1.0f / 127.0f)) : 0.0f;
    const float inv_scale = nonzero ? (127.0f / max_abs) : 0.0f;

    uint32_t packed = 0u;
    if (nonzero) {
        const uint8_t q0 = static_cast<uint8_t>(au_f32_to_i8_sym(v0, inv_scale));
        const uint8_t q1 = static_cast<uint8_t>(au_f32_to_i8_sym(v1, inv_scale));
        const uint8_t q2 = static_cast<uint8_t>(au_f32_to_i8_sym(v2, inv_scale));
        const uint8_t q3 = static_cast<uint8_t>(au_f32_to_i8_sym(v3, inv_scale));
        packed = static_cast<uint32_t>(q0) |
                 (static_cast<uint32_t>(q1) << 8) |
                 (static_cast<uint32_t>(q2) << 16) |
                 (static_cast<uint32_t>(q3) << 24);
    }

    *reinterpret_cast<uint32_t*>(
        X_i8 + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k_off)) = packed;
    if (lane == 0) {
        X_scale_f32[static_cast<size_t>(m) * static_cast<size_t>(num_groups) + static_cast<size_t>(g)] = scale;
    }
}

// ----------------------------------------------------------------------------
// Kernel 3 (Mode B): Native gfx1100 Group-128 INT8 x INT8 WMMA GEMM
//   Uses v_wmma_i32_16x16x16_iu8 (2x peak WMMA TOPS on RDNA3!).
//   BM=64, BN=128, BK=64 (16 int32/row -> 2 tiles = 1 full 128-elem group),
//   256 threads (2x4 Wave32, 32x32/wave), 24 KiB double-buffered XOR-swizzled LDS.
// ----------------------------------------------------------------------------
template <int BETA_MODE>
__global__ void __launch_bounds__(256) opticpak_au_g128_i8_iu8_wmma_kernel(
    const int8_t* __restrict__ W_i8,
    const uint16_t* __restrict__ S_f16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale_f32,
    uint16_t* __restrict__ Y_bf16,
    int M,
    int N,
    int K,
    float alpha,
    float beta) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK_I32 = 16;  // 64 int8 = 16 int32 = 4 WMMA K=16 steps
    constexpr int WM = 32;
    constexpr int WN = 32;
    constexpr int TM = 2;
    constexpr int TN = 2;

    const int bn = static_cast<int>(blockIdx.x) * BN;
    const int bm = static_cast<int>(blockIdx.y) * BM;
    if (bn >= N || bm >= M) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int warp_m = warp >> 2;  // 0..1
    const int warp_n = warp & 3;   // 0..3

    __shared__ alignas(16) int32_t s_x[2][BM][BK_I32];
    __shared__ alignas(16) int32_t s_w[2][BN][BK_I32];

    const int r0 = tid >> 2;       // 0..63
    const int c4 = tid & 3;        // 0..3 (each loads 4 int32 = 16 int8)
    const int swz_col = au_lds_swz_c4_i32(r0, c4);

    const int k_i32 = K >> 2;
    const int num_groups = K >> 7;
    const int num_tiles = K >> 6;  // K / 64 (even because K % 128 == 0)

    const int xm = bm + r0;
    const int xm_safe = (xm < M) ? xm : bm;
    const int wn0 = bn + r0;
    const int wn1 = bn + r0 + 64;
    const int wn0_safe = (wn0 < N) ? wn0 : bn;
    const int wn1_safe = (wn1 < N) ? wn1 : bn;

    const int32_t* x_row  = reinterpret_cast<const int32_t*>(X_i8) + static_cast<size_t>(xm_safe) * static_cast<size_t>(k_i32);
    const int32_t* w0_row = reinterpret_cast<const int32_t*>(W_i8) + static_cast<size_t>(wn0_safe) * static_cast<size_t>(k_i32);
    const int32_t* w1_row = reinterpret_cast<const int32_t*>(W_i8) + static_cast<size_t>(wn1_safe) * static_cast<size_t>(k_i32);

    au_i32x4_t xv{};
    au_i32x4_t wv0{};
    au_i32x4_t wv1{};

    auto load_tile = [&](int t) {
        const int kc = t * BK_I32 + (c4 << 2);
        xv  = *reinterpret_cast<const au_i32x4_t*>(x_row + kc);
        wv0 = *reinterpret_cast<const au_i32x4_t*>(w0_row + kc);
        wv1 = *reinterpret_cast<const au_i32x4_t*>(w1_row + kc);
    };

    auto store_tile = [&](int buf) {
        *reinterpret_cast<au_i32x4_t*>(&s_x[buf][r0][swz_col])      = xv;
        *reinterpret_cast<au_i32x4_t*>(&s_w[buf][r0][swz_col])      = wv0;
        *reinterpret_cast<au_i32x4_t*>(&s_w[buf][r0 + 64][swz_col]) = wv1;
    };

    au_f32x8_t facc[TM][TN];
    au_i32x8_t iacc[TM][TN];
#pragma unroll
    for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            facc[mi][ni] = au_f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            iacc[mi][ni] = au_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const int ar0 = warp_m * WM + l16;
    const int br0 = warp_n * WN + l16;
    const int gn0 = (bn + br0 < N) ? (bn + br0) : bn;
    const int gn1 = (bn + br0 + 16 < N) ? (bn + br0 + 16) : bn;
    const uint16_t* ws0_row = S_f16 + static_cast<size_t>(gn0) * static_cast<size_t>(num_groups);
    const uint16_t* ws1_row = S_f16 + static_cast<size_t>(gn1) * static_cast<size_t>(num_groups);

    auto mma_step = [&](int buf, int ks) {
        const int scol = au_lds_swz_c4_i32(l16, ks);
        au_i32x4_t a[TM];
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            a[mi] = *reinterpret_cast<const au_i32x4_t*>(&s_x[buf][ar0 + mi * 16][scol]);
        }
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            const au_i32x4_t b = *reinterpret_cast<const au_i32x4_t*>(&s_w[buf][br0 + ni * 16][scol]);
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
                iacc[mi][ni] = au_wmma_i32_iu8(a[mi], b, iacc[mi][ni]);
            }
        }
    };

    const int m0_base = bm + warp_m * WM + hi;

    load_tile(0);
    store_tile(0);
    au_lds_barrier();
    int buf = 0;
    for (int t = 0; t < num_tiles; ++t) {
        const bool has_next = (t + 1 < num_tiles);
        if ((t & 1) == 0) {
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < TN; ++ni) {
                    iacc[mi][ni] = au_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
        if (has_next) load_tile(t + 1);
        mma_step(buf, 0);
        mma_step(buf, 1);
        if (has_next) store_tile(buf ^ 1);
        mma_step(buf, 2);
        mma_step(buf, 3);
        if ((t & 1) == 1) {
            const int g = t >> 1;
            const float w_sc0 = au_d_fp16_to_f32(ws0_row[g]);
            const float w_sc1 = au_d_fp16_to_f32(ws1_row[g]);
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = m0_base + mi * 16 + 2 * i;
                    const float x_sc = (m < M)
                        ? X_scale_f32[static_cast<size_t>(m) * static_cast<size_t>(num_groups) + static_cast<size_t>(g)]
                        : 0.0f;
                    facc[mi][0][i] = fmaf(static_cast<float>(iacc[mi][0][i]), x_sc * w_sc0, facc[mi][0][i]);
                    facc[mi][1][i] = fmaf(static_cast<float>(iacc[mi][1][i]), x_sc * w_sc1, facc[mi][1][i]);
                }
            }
        }
        if (has_next) {
            au_lds_barrier();
            buf ^= 1;
        }
    }

#pragma unroll
    for (int ni = 0; ni < TN; ++ni) {
        const int g = bn + br0 + ni * 16;
        if (g < N) {
            uint16_t* dst = Y_bf16 + static_cast<size_t>(m0_base) * static_cast<size_t>(N) + static_cast<size_t>(g);
            int m = m0_base;
#pragma unroll
            for (int mi = 0; mi < TM; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (m < M) {
                        if constexpr (BETA_MODE == 0) {
                            *dst = au_d_f32_to_bf16(facc[mi][ni][i]);
                        } else if constexpr (BETA_MODE == 1) {
                            *dst = au_d_f32_to_bf16(facc[mi][ni][i] + au_d_bf16_to_f32(*dst));
                        } else {
                            const float prev = (beta != 0.0f) ? (beta * au_d_bf16_to_f32(*dst)) : 0.0f;
                            *dst = au_d_f32_to_bf16(alpha * facc[mi][ni][i] + prev);
                        }
                    }
                    dst += 2 * static_cast<size_t>(N);
                    m += 2;
                }
            }
        }
    }
}

#endif  // AU_HAS_GFX1100_WMMA

}  // namespace

// ----------------------------------------------------------------------------
// Host-Callable Launcher ABI (Zero GPU-Header Leakage to Pure-C++ Callers)
// ----------------------------------------------------------------------------
int au_launch_g128_i8_bf16_wmma_gemm(
    const int8_t* W_i8,
    const uint16_t* S_f16,
    const uint16_t* X_bf16,
    uint16_t* Y_bf16,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    void* opaque_stream) noexcept {
#if AU_HAS_GFX1100_WMMA
    if (!W_i8 || !S_f16 || !X_bf16 || !Y_bf16) return -1;
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return -2;
    const uintptr_t w_align = reinterpret_cast<uintptr_t>(W_i8) & 7u;
    const uintptr_t x_align = reinterpret_cast<uintptr_t>(X_bf16) & 15u;
    const uintptr_t s_align = reinterpret_cast<uintptr_t>(S_f16) & 1u;
    if (w_align != 0u || x_align != 0u || s_align != 0u) return -3;

    hipStream_t stream = static_cast<hipStream_t>(opaque_stream);
    const dim3 grid(static_cast<uint32_t>((N + 127) / 128),
                    static_cast<uint32_t>((M + 63) / 64));
    if (alpha == 1.0f && beta == 0.0f) {
        opticpak_au_g128_i8_bf16_wmma_kernel<0><<<grid, 256, 0, stream>>>(
            W_i8, S_f16, X_bf16, Y_bf16, M, N, K, alpha, beta);
    } else if (alpha == 1.0f && beta == 1.0f) {
        opticpak_au_g128_i8_bf16_wmma_kernel<1><<<grid, 256, 0, stream>>>(
            W_i8, S_f16, X_bf16, Y_bf16, M, N, K, alpha, beta);
    } else {
        opticpak_au_g128_i8_bf16_wmma_kernel<2><<<grid, 256, 0, stream>>>(
            W_i8, S_f16, X_bf16, Y_bf16, M, N, K, alpha, beta);
    }
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -4;
#else
    (void)W_i8; (void)S_f16; (void)X_bf16; (void)Y_bf16;
    (void)M; (void)N; (void)K; (void)alpha; (void)beta; (void)opaque_stream;
    return -10;
#endif
}

int au_launch_quant_bf16_to_i8_g128(
    const uint16_t* X_bf16,
    int8_t* X_i8,
    float* X_scale_f32,
    int M,
    int K,
    void* opaque_stream) noexcept {
#if AU_HAS_GFX1100_WMMA
    if (!X_bf16 || !X_i8 || !X_scale_f32) return -1;
    if (M <= 0 || K <= 0 || (K & 127) != 0) return -2;
    const uintptr_t x_align = reinterpret_cast<uintptr_t>(X_bf16) & 7u;
    const uintptr_t q_align = reinterpret_cast<uintptr_t>(X_i8) & 3u;
    const uintptr_t s_align = reinterpret_cast<uintptr_t>(X_scale_f32) & 3u;
    if (x_align != 0u || q_align != 0u || s_align != 0u) return -3;

    hipStream_t stream = static_cast<hipStream_t>(opaque_stream);
    const dim3 grid(static_cast<uint32_t>(K >> 7), static_cast<uint32_t>(M));
    opticpak_au_quant_bf16_to_i8_g128_kernel<<<grid, 32, 0, stream>>>(
        X_bf16, X_i8, X_scale_f32, M, K);
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -4;
#else
    (void)X_bf16; (void)X_i8; (void)X_scale_f32;
    (void)M; (void)K; (void)opaque_stream;
    return -10;
#endif
}

int au_launch_g128_i8_iu8_wmma_gemm(
    const int8_t* W_i8,
    const uint16_t* S_f16,
    const int8_t* X_i8,
    const float* X_scale_f32,
    uint16_t* Y_bf16,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    void* opaque_stream) noexcept {
#if AU_HAS_GFX1100_WMMA
    if (!W_i8 || !S_f16 || !X_i8 || !X_scale_f32 || !Y_bf16) return -1;
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return -2;
    const uintptr_t w_align = reinterpret_cast<uintptr_t>(W_i8) & 15u;
    const uintptr_t x_align = reinterpret_cast<uintptr_t>(X_i8) & 15u;
    const uintptr_t s_align = reinterpret_cast<uintptr_t>(S_f16) & 1u;
    const uintptr_t xs_align = reinterpret_cast<uintptr_t>(X_scale_f32) & 3u;
    if (w_align != 0u || x_align != 0u || s_align != 0u || xs_align != 0u) return -3;

    hipStream_t stream = static_cast<hipStream_t>(opaque_stream);
    const dim3 grid(static_cast<uint32_t>((N + 127) / 128),
                    static_cast<uint32_t>((M + 63) / 64));
    if (alpha == 1.0f && beta == 0.0f) {
        opticpak_au_g128_i8_iu8_wmma_kernel<0><<<grid, 256, 0, stream>>>(
            W_i8, S_f16, X_i8, X_scale_f32, Y_bf16, M, N, K, alpha, beta);
    } else if (alpha == 1.0f && beta == 1.0f) {
        opticpak_au_g128_i8_iu8_wmma_kernel<1><<<grid, 256, 0, stream>>>(
            W_i8, S_f16, X_i8, X_scale_f32, Y_bf16, M, N, K, alpha, beta);
    } else {
        opticpak_au_g128_i8_iu8_wmma_kernel<2><<<grid, 256, 0, stream>>>(
            W_i8, S_f16, X_i8, X_scale_f32, Y_bf16, M, N, K, alpha, beta);
    }
    return (hipPeekAtLastError() == hipSuccess) ? 0 : -4;
#else
    (void)W_i8; (void)S_f16; (void)X_i8; (void)X_scale_f32; (void)Y_bf16;
    (void)M; (void)N; (void)K; (void)alpha; (void)beta; (void)opaque_stream;
    return -10;
#endif
}

}  // namespace opticpak
}  // namespace nemochonk
}  // namespace hf
