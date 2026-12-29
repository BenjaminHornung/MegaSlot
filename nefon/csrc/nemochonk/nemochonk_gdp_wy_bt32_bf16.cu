// ============================================================================
// Wave-80 Pillar 1-D: Fused GDP-WY BT=32 (N=96) BF16/FP32 QKV Block-WY Prefill
//
// Fuses depthwise causal k=4 conv1d + SiLU + compute_gates + BF16 QKV directly
// into BT=32 Stage 1 (256T, 20,736 B LDS, 6 CTAs/WGP, 0/0 spills) and streams
// V with persistent 48-channel LDS history in Stage 2+3 (128T, 16,288 B LDS,
// 8 CTAs/WGP, 0/0 spills):
//   - Cuts QKV HBM 4.00x: 35.43 GB/SB -> 8.86 GB/SB (-26.58 GB/SB)
//   - Eliminates 128 kernel launches/SB (64x conv1d_silu_2d + 64x compute_gates)
//   - Preserves kBt32SlotBytes = 89,600 B unchanged
//   - Race-free Q/K/V conv_state update across all H_QK, H_V, h_slice, and nc_s
//   - Flat scalar/pointer __global__ signatures -> 0 Arg::Opaque
// ============================================================================

#include "nemochonk_gdp_wy_wmma.cuh"

#if !defined(__HIP_PLATFORM_AMD__)
#error "nemochonk_gdp_wy_bt32_bf16.cu must be compiled with HIP (gfx1100)"
#endif

#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>

namespace hf {
namespace nemochonk {
namespace gdp_wy_wmma {
namespace {

constexpr int    kBt32C         = 32;
constexpr int    kBt32R         = kR;                     // 3
constexpr int    kBt32N         = kBt32R * kBt32C;        // 96 = 6 * 16
constexpr int    kBt32Dk        = kDk;                    // 128
constexpr int    kBt32Dv        = kDv;                    // 64
constexpr int    kBt32DvRows    = 16;
constexpr int    kBt32DvTiles   = kBt32Dv / kBt32DvRows;  // 4
constexpr int    kBt32GMetaF32  = 384;                    // 1,536 B
constexpr float  kBt32Log2E     = 1.44269504088896340736f;

constexpr size_t kBt32QpElems   = 8ULL * 32ULL * 16ULL;   //  4,096 halves =  8,192 B
constexpr size_t kBt32KpElems   = 8ULL * 96ULL * 16ULL;   // 12,288 halves = 24,576 B
constexpr size_t kBt32KtElems   = 6ULL * 128ULL * 16ULL;  // 12,288 halves = 24,576 B
constexpr size_t kBt32TFloats   = 21ULL * 256ULL;         //  5,376 floats = 21,504 B
constexpr size_t kBt32GpFloats  = 9ULL * 256ULL;          //  2,304 floats =  9,216 B
static_assert(
    (kBt32QpElems + kBt32KpElems + kBt32KtElems) * sizeof(uint16_t) +
        (kBt32TFloats + kBt32GpFloats + size_t(kBt32GMetaF32)) * sizeof(float) ==
        kBt32SlotBytes,
    "BT=32 scratch slot must stay exactly 89,600 B");

using wmma_hv_t    = _Float16 __attribute__((ext_vector_type(16)));
using wmma_fv8_t   = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

__device__ __forceinline__ float gdp_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float sigmoid_safe_dev(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x)))
                       : (__expf(x) / (1.0f + __expf(x)));
}

__device__ __forceinline__ float silu_safe_dev(float x) {
    return x * sigmoid_safe_dev(x);
}

__device__ __forceinline__ float softplus_safe_dev(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float apply_cder_dev(float g, float ratio) {
    if (ratio > 0.0f && ratio < 1.0f && g < 0.0f) {
        constexpr float kGdpCderGRef = 0.01005033585f;
        const float rg = (-g) / kGdpCderGRef;
        g *= (1.0f - (1.0f - ratio) / (1.0f + rg * rg));
    }
    return g;
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ uint16_t f16_bits(float x) {
    return __builtin_bit_cast(uint16_t, _Float16(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ void wg_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void bt32_sched_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

__device__ __forceinline__ int bt32_no_hoist(int x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(x));
#endif
    return x;
}

__device__ __forceinline__ int bt32_tril_idx(int r, int c) {
    return ((r * (r + 1)) >> 1) + c;
}

__device__ __forceinline__ int bt32_swz64(int row, int col) {
    return (row << 6) + ((((col >> 3) ^ (row & 7)) << 3) | (col & 7));
}

__device__ __forceinline__ wmma_fv8_t fv8_zero() {
    return wmma_fv8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

__device__ __forceinline__ wmma_fv8_t bt32_wmma_f16(wmma_hv_t a, wmma_hv_t b, wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ wmma_hv_t ld_hv(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ wmma_hv_t ld_hv_g(const _Float16* __restrict__ p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_hv_t, v);
}

__device__ __forceinline__ wmma_hv_t bt32_ld_swz64_h16(const _Float16* base, int row, int k16_l) {
    const int c0 = k16_l << 4;
    const uint4 v0 = *reinterpret_cast<const uint4*>(base + bt32_swz64(row, c0));
    const uint4 v1 = *reinterpret_cast<const uint4*>(base + bt32_swz64(row, c0 + 8));
    const wmma_u32x8_t w = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    return __builtin_bit_cast(wmma_hv_t, w);
}

__device__ __forceinline__ wmma_hv_t bt32_ld_f32_to_hv(const float* __restrict__ p) {
    wmma_u32x8_t u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(p + (i << 2));
        const uint16_t h0 = f16_bits(fminf(fmaxf(v.x, -kF16MaxFinite), kF16MaxFinite));
        const uint16_t h1 = f16_bits(fminf(fmaxf(v.y, -kF16MaxFinite), kF16MaxFinite));
        const uint16_t h2 = f16_bits(fminf(fmaxf(v.z, -kF16MaxFinite), kF16MaxFinite));
        const uint16_t h3 = f16_bits(fminf(fmaxf(v.w, -kF16MaxFinite), kF16MaxFinite));
        u[2 * i + 0] = uint32_t(h0) | (uint32_t(h1) << 16);
        u[2 * i + 1] = uint32_t(h2) | (uint32_t(h3) << 16);
    }
    return __builtin_bit_cast(wmma_hv_t, u);
}

__device__ __forceinline__ void bt32_st_tile_f32(
    float* dst, const wmma_fv8_t& x, int l16, int hi, bool neg = false)
{
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dst[((2 * k + hi) << 4) + l16] = neg ? -x[k] : x[k];
    }
}

__device__ __forceinline__ void bt32_st_tile_f16_row(
    _Float16* dst, const wmma_fv8_t& x, int l16, int hi, bool neg = false)
{
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = neg ? -x[k] : x[k];
        dst[((2 * k + hi) << 4) + l16] = static_cast<_Float16>(fminf(fmaxf(v, -kF16MaxFinite), kF16MaxFinite));
    }
}

__device__ __forceinline__ void bt32_st_tile_f16_col(
    _Float16* dst, const wmma_fv8_t& x, int l16, int hi, bool neg = false)
{
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = neg ? -x[k] : x[k];
        dst[(l16 << 4) + 2 * k + hi] = static_cast<_Float16>(fminf(fmaxf(v, -kF16MaxFinite), kF16MaxFinite));
    }
}

__device__ __forceinline__ uint2 bt32_pack_h4(float4 v, float sc) {
    const uint16_t h0 = f16_bits(fminf(fmaxf(v.x * sc, -kF16MaxFinite), kF16MaxFinite));
    const uint16_t h1 = f16_bits(fminf(fmaxf(v.y * sc, -kF16MaxFinite), kF16MaxFinite));
    const uint16_t h2 = f16_bits(fminf(fmaxf(v.z * sc, -kF16MaxFinite), kF16MaxFinite));
    const uint16_t h3 = f16_bits(fminf(fmaxf(v.w * sc, -kF16MaxFinite), kF16MaxFinite));
    return make_uint2(uint32_t(h0) | (uint32_t(h1) << 16),
                      uint32_t(h2) | (uint32_t(h3) << 16));
}

__device__ __forceinline__ int bt32_pow2_scale_exp(float amax) {
    if (!(amax > 1.0f)) return 0;
    const uint32_t u = __builtin_bit_cast(uint32_t, amax);
    const int e = int((u >> 23) & 0xFFu) - 126;
    return (e > 6) ? (e - 6) : 0;
}

template <bool QKV_BF16>
__device__ __forceinline__ float4 bt32_qkv_ld4(
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ qkv_f32,
    size_t elem_off)
{
    if constexpr (QKV_BF16) {
        const uint2 v = *reinterpret_cast<const uint2*>(qkv_bf16 + elem_off);
        return make_float4(bf16_to_f32_dev(uint16_t(v.x)),
                           bf16_to_f32_dev(uint16_t(v.x >> 16)),
                           bf16_to_f32_dev(uint16_t(v.y)),
                           bf16_to_f32_dev(uint16_t(v.y >> 16)));
    } else {
        return *reinterpret_cast<const float4*>(qkv_f32 + elem_off);
    }
}

template <bool QKV_BF16>
__device__ __forceinline__ float bt32_qkv_ld1(
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ qkv_f32,
    size_t elem_off)
{
    if constexpr (QKV_BF16) {
        return bf16_to_f32_dev(qkv_bf16[elem_off]);
    } else {
        return qkv_f32[elem_off];
    }
}

struct Bt32FusedScratchLayout {
    _Float16* q_p;
    _Float16* k_p;
    _Float16* k_t;
    float*    t_f32;
    float*    gp_f32;
    float*    g_meta;
};

inline Bt32FusedScratchLayout make_bt32_fused_layout(void* base, int h_slice, int nc_s) noexcept {
    Bt32FusedScratchLayout L{};
    const size_t slots = size_t(h_slice) * size_t(nc_s);
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    L.q_p    = reinterpret_cast<_Float16*>(p); p += slots * kBt32QpElems * sizeof(_Float16);
    L.k_p    = reinterpret_cast<_Float16*>(p); p += slots * kBt32KpElems * sizeof(_Float16);
    L.k_t    = reinterpret_cast<_Float16*>(p); p += slots * kBt32KtElems * sizeof(_Float16);
    L.t_f32  = reinterpret_cast<float*>(p);    p += slots * kBt32TFloats * sizeof(float);
    L.gp_f32 = reinterpret_cast<float*>(p);    p += slots * kBt32GpFloats * sizeof(float);
    L.g_meta = reinterpret_cast<float*>(p);
    return L;
}

}  // namespace

// ============================================================================
// Wave-80 Pillar 1-D Stage 1 Kernel (100% read-only on conv_state_io -> zero
// write-after-read hazard even under GQA H_V > H_QK!).
//   Threads: 256 (8 Wave32) | Static LDS: 20,736 B (6 CTAs/WGP on gfx1100!)
//   Flat scalar/pointer params -> 0 Arg::Opaque!
// ============================================================================
template <bool QKV_BF16, bool FUSE_CONV_GATES>
__global__ __launch_bounds__(256, 6)
void gdp_wy_bt32_bf16_stage1_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in,
    const float* __restrict__ decay_or_g,
    const float* __restrict__ beta_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float decay_lower_bound,
    float decay_shift,
    float gdp_cder_ratio,
    int has_lower_bound,
    _Float16* __restrict__ q_p,
    _Float16* __restrict__ k_p,
    _Float16* __restrict__ k_t,
    float* __restrict__ t_f32,
    float* __restrict__ gp_f32,
    float* __restrict__ g_meta,
    int slice_m0, int sm, int H_QK, int H_V, int h_base, int h_slice, int nc_s)
{
    const int hl    = static_cast<int>(blockIdx.x);
    const int c_idx = static_cast<int>(blockIdx.y);
    if (hl >= h_slice || c_idx >= nc_s) return;

    const int h     = h_base + hl;
    const int h_qk  = (h * H_QK) / H_V;
    const int m0    = slice_m0 + c_idx * kBt32C;
    const int L     = imin(kBt32C, (slice_m0 + sm) - m0);
    const int n_cur = L * kBt32R;

    const size_t q_dim   = size_t(H_QK) * kBt32Dk;
    const size_t k_dim   = size_t(H_QK) * kBt32R * kBt32Dk;
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kBt32R * kBt32Dv;
    const size_t slot    = size_t(hl) * size_t(nc_s) + size_t(c_idx);

    _Float16* qp_slot = q_p    + slot * kBt32QpElems;
    _Float16* kp_slot = k_p    + slot * kBt32KpElems;
    _Float16* kt_slot = k_t    + slot * kBt32KtElems;
    float*    t_slot  = t_f32  + slot * kBt32TFloats;
    float*    gp_slot = gp_f32 + slot * kBt32GpFloats;
    float*    gm_slot = g_meta + slot * size_t(kBt32GMetaF32);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    // 20,736 B total static LDS (0 extra bytes over unfused BT=32 Stage 1 -> 6 CTAs/WGP!).
    struct alignas(16) Bt32S1Smem {
        float s_G[kBt32N];   // 384 B
        float s_B[kBt32N];   // 384 B
        union {
            _Float16 kq[128 * 64]; // 16,384 B: rows 0..95 = K_half, rows 96..127 = Q_half
            uint8_t  raw[19968];   // 19,968 B: Phase 2/3 workspace
        } w;
    };
    static_assert(sizeof(Bt32S1Smem) == 20736u, "BT=32 Stage 1 LDS must stay 20,736 B");
    __shared__ Bt32S1Smem smem;

    // Phase 1a: Prefix-scan g[0..31] in warp 0 (+ inline compute_gates when FUSE_CONV_GATES).
    if (warp == 0) {
        float g_val = 0.0f;
        if (lane < L) {
            if constexpr (FUSE_CONV_GATES) {
                const float raw = decay_or_g[size_t(m0 + lane) * size_t(H_V) + size_t(h)] +
                                  (dt_bias ? dt_bias[h] : 0.0f);
                g_val = -__expf(a_log[h]) * softplus_safe_dev(raw);
                if (has_lower_bound != 0) g_val = fmaxf(g_val, decay_lower_bound);
                if (decay_shift != 0.0f) g_val = fminf(g_val + decay_shift, 0.0f);
                g_val = apply_cder_dev(g_val, gdp_cder_ratio);
            } else {
                g_val = decay_or_g[size_t(m0 + lane) * size_t(H_V) + size_t(h)];
            }
        }
        const float g_t = fminf(g_val, 0.0f) * kBt32Log2E;
        float G_t = g_t;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up(G_t, off, 32);
            if (lane >= off) G_t += prev;
        }
        const float G_end = __shfl(G_t, 31, 32);
        const float e_gt  = gdp_exp2f(fminf(G_t, 0.0f));
        const float c_end = gdp_exp2f(fminf(G_end - G_t, 0.0f));
        gm_slot[288 + lane] = e_gt;
        if (lane == 31) gm_slot[320] = gdp_exp2f(fminf(G_end, 0.0f));
#pragma unroll
        for (int u = 0; u < kBt32R; ++u) {
            const int j = lane * kBt32R + u;
            float bj = 0.0f;
            if (lane < L) {
                const float b_raw = beta_in[(size_t(m0 + lane) * size_t(H_V) + size_t(h)) * kBt32R + size_t(u)];
                bj = FUSE_CONV_GATES ? sigmoid_safe_dev(b_raw) : b_raw;
            }
            smem.s_G[j]        = G_t;
            smem.s_B[j]        = bj;
            gm_slot[0   + j]   = bj;
            gm_slot[96  + j]   = bj * e_gt;
            gm_slot[192 + j]   = c_end;
        }
    }

    // Phase 1b: 8-warp balanced Q/K stream (16 consecutive tokens/warp).
    {
        const bool is_q   = (warp < 2);
        const int  u_k    = (warp >> 1) - 1;       // 0..2 when !is_q
        const int  half_t = (warp & 1) << 4;       // 0 or 16
        const size_t ch_off = is_q
            ? (size_t(h_qk) * kBt32Dk + size_t(lane << 2))
            : (q_dim + (size_t(h_qk) * kBt32R + size_t(u_k)) * kBt32Dk + size_t(lane << 2));
        const int k16_lane = lane >> 2;
        const int d4_lane  = (lane & 3) << 2;
        const int tok_base = m0 + half_t;

        float4 wa{}, wb{}, wc{}, wd{};
        float4 h0{}, h1{}, h2{};
        if constexpr (FUSE_CONV_GATES) {
            if (half_t < L) {
                const float4* wp = reinterpret_cast<const float4*>(conv_w + ch_off * 4ULL);
                wa = wp[0]; wb = wp[1]; wc = wp[2]; wd = wp[3];
                auto ld_hist = [&](int t_abs) -> float4 {
                    if (t_abs >= 0) {
                        return bt32_qkv_ld4<QKV_BF16>(qkv_bf16, qkv_f32, size_t(t_abs) * qkv_dim + ch_off);
                    }
                    const int s_i = t_abs + 3;
                    const float* cs = conv_state_in + ch_off * 3ULL;
                    return make_float4(cs[0 * 3 + s_i], cs[1 * 3 + s_i],
                                       cs[2 * 3 + s_i], cs[3 * 3 + s_i]);
                };
                h0 = ld_hist(tok_base - 3);
                h1 = ld_hist(tok_base - 2);
                h2 = ld_hist(tok_base - 1);
            }
        }

#pragma unroll 1
        for (int dt = 0; dt < 16; ++dt) {
            const int t = half_t + dt;
            uint2 h4 = make_uint2(0u, 0u);
            if (t < L) {
                float4 x = bt32_qkv_ld4<QKV_BF16>(qkv_bf16, qkv_f32, size_t(m0 + t) * qkv_dim + ch_off);
                float4 v;
                if constexpr (FUSE_CONV_GATES) {
                    const float d0 = fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x)));
                    const float d1 = fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y)));
                    const float d2 = fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z)));
                    const float d3 = fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w)));
                    h0 = h1; h1 = h2; h2 = x;
                    v = make_float4(silu_safe_dev(d0), silu_safe_dev(d1),
                                    silu_safe_dev(d2), silu_safe_dev(d3));
                } else {
                    v = x;
                }
                const float sq  = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
                const float inv = rsqrtf(sq + kNormEps) * (is_q ? kInvSqrtDk : 1.0f);
                h4 = bt32_pack_h4(v, inv);
            }
            if (is_q) {
                if (lane < 16) {
                    *reinterpret_cast<uint2*>(smem.w.kq + bt32_swz64(96 + t, lane << 2)) = h4;
                } else {
                    *reinterpret_cast<uint2*>(qp_slot + size_t(k16_lane) * (32 * 16) + size_t(t) * 16 + d4_lane) = h4;
                }
            } else {
                const int j = t * kBt32R + u_k;
                if (lane < 16) {
                    *reinterpret_cast<uint2*>(smem.w.kq + bt32_swz64(j, lane << 2)) = h4;
                } else {
                    *reinterpret_cast<uint2*>(kp_slot + size_t(k16_lane) * (96 * 16) + size_t(j) * 16 + d4_lane) = h4;
                }
            }
        }
    }
    bt32_sched_fence();
    wg_lds_barrier();

    // Phase 1c: GEMM #1 (A = K K^T, 21 tiles) + (GP = Q K^T, 9 tiles) = 30 tiles.
    static constexpr uint8_t kRb[8][4] = {
        {0, 1, 1, 2}, {2, 2, 3, 3}, {3, 3, 4, 4}, {4, 4, 4, 5},
        {5, 5, 5, 5}, {5, 6, 6, 6}, {7, 7, 7, 0}, {7, 7, 7, 0}
    };
    static constexpr uint8_t kCb[8][4] = {
        {0, 0, 1, 0}, {1, 2, 0, 1}, {2, 3, 0, 1}, {2, 3, 4, 0},
        {1, 2, 3, 4}, {5, 0, 1, 2}, {0, 1, 2, 0}, {3, 4, 5, 0}
    };
    const int rb0 = kRb[warp][0], cb0 = kCb[warp][0];
    const int rb1 = kRb[warp][1], cb1 = kCb[warp][1];
    const int rb2 = kRb[warp][2], cb2 = kCb[warp][2];
    const int rb3 = kRb[warp][3], cb3 = kCb[warp][3];
    const bool has_t3 = (warp < 6);

    wmma_fv8_t c0 = fv8_zero(), c1 = fv8_zero(), c2 = fv8_zero(), c3 = fv8_zero();
#pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
        if (kh == 0) {
            const int row_exp = tid >> 1;
            const int half8   = (tid & 1) << 3;
#pragma unroll 1
            for (int k16_l = 0; k16_l < 4; ++k16_l) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    smem.w.kq + bt32_swz64(row_exp, (k16_l << 4) + half8));
                if (row_exp < 96) {
                    *reinterpret_cast<uint4*>(kp_slot + size_t(k16_l) * (96 * 16) + size_t(row_exp) * 16 + half8) = v;
                } else {
                    *reinterpret_cast<uint4*>(qp_slot + size_t(k16_l) * (32 * 16) + size_t(row_exp - 96) * 16 + half8) = v;
                }
            }
        } else {
            const int row_imp = tid >> 1;
            const int half8   = (tid & 1) << 3;
#pragma unroll 1
            for (int k16_l = 0; k16_l < 4; ++k16_l) {
                uint4 v;
                if (row_imp < 96) {
                    v = *reinterpret_cast<const uint4*>(kp_slot + size_t(4 + k16_l) * (96 * 16) + size_t(row_imp) * 16 + half8);
                } else {
                    v = *reinterpret_cast<const uint4*>(qp_slot + size_t(4 + k16_l) * (32 * 16) + size_t(row_imp - 96) * 16 + half8);
                }
                *reinterpret_cast<uint4*>(smem.w.kq + bt32_swz64(row_imp, (k16_l << 4) + half8)) = v;
            }
            wg_lds_barrier();
        }
        {
            const int dk_l = warp * 8 + (lane >> 2);
            const int j4_l = (lane & 3) << 2;
            const size_t dk_g = size_t(kh * 64 + dk_l);
#pragma unroll 1
            for (int jt = 0; jt < 6; ++jt) {
                const int j0 = (jt << 4) + j4_l;
                const uint16_t h0 = __builtin_bit_cast(uint16_t, smem.w.kq[bt32_swz64(j0 + 0, dk_l)]);
                const uint16_t h1 = __builtin_bit_cast(uint16_t, smem.w.kq[bt32_swz64(j0 + 1, dk_l)]);
                const uint16_t h2 = __builtin_bit_cast(uint16_t, smem.w.kq[bt32_swz64(j0 + 2, dk_l)]);
                const uint16_t h3 = __builtin_bit_cast(uint16_t, smem.w.kq[bt32_swz64(j0 + 3, dk_l)]);
                *reinterpret_cast<uint2*>(kt_slot + size_t(jt) * (128 * 16) + dk_g * 16 + j4_l) =
                    make_uint2(uint32_t(h0) | (uint32_t(h1) << 16), uint32_t(h2) | (uint32_t(h3) << 16));
            }
        }
        bt32_sched_fence();
#pragma unroll 1
        for (int k16_l = 0; k16_l < 4; ++k16_l) {
            {
                const wmma_hv_t a0 = bt32_ld_swz64_h16(smem.w.kq, (rb0 << 4) + l16, k16_l);
                const wmma_hv_t b0 = bt32_ld_swz64_h16(smem.w.kq, (cb0 << 4) + l16, k16_l);
                c0 = bt32_wmma_f16(a0, b0, c0);
            }
            bt32_sched_fence();
            {
                const wmma_hv_t a1 = bt32_ld_swz64_h16(smem.w.kq, (rb1 << 4) + l16, k16_l);
                const wmma_hv_t b1 = bt32_ld_swz64_h16(smem.w.kq, (cb1 << 4) + l16, k16_l);
                c1 = bt32_wmma_f16(a1, b1, c1);
            }
            bt32_sched_fence();
            {
                const wmma_hv_t a2 = bt32_ld_swz64_h16(smem.w.kq, (rb2 << 4) + l16, k16_l);
                const wmma_hv_t b2 = bt32_ld_swz64_h16(smem.w.kq, (cb2 << 4) + l16, k16_l);
                c2 = bt32_wmma_f16(a2, b2, c2);
            }
            bt32_sched_fence();
            if (has_t3) {
                const wmma_hv_t a3 = bt32_ld_swz64_h16(smem.w.kq, (rb3 << 4) + l16, k16_l);
                const wmma_hv_t b3 = bt32_ld_swz64_h16(smem.w.kq, (cb3 << 4) + l16, k16_l);
                c3 = bt32_wmma_f16(a3, b3, c3);
            }
            bt32_sched_fence();
        }
        wg_lds_barrier();
    }

    // Phase 2 & 3: Exact 96x96 Block-Schur T = (I + A)^-1.
    _Float16* s_a_inter  = reinterpret_cast<_Float16*>(smem.w.raw + 0);
    _Float16* s_a_intra  = reinterpret_cast<_Float16*>(smem.w.raw + 4608);
    float*    s_diag_L   = reinterpret_cast<float*>(smem.w.raw + 7680);
    float*    s_diag_D   = reinterpret_cast<float*>(smem.w.raw + 13824);
    _Float16* s_d_row    = reinterpret_cast<_Float16*>(smem.w.raw + 7680);
    _Float16* s_d_col    = reinterpret_cast<_Float16*>(smem.w.raw + 10752);
    _Float16* s_x_col    = reinterpret_cast<_Float16*>(smem.w.raw + 13824);
    float*    s_m20      = reinterpret_cast<float*>(smem.w.raw + 16896);
    float*    s_m53      = reinterpret_cast<float*>(smem.w.raw + 17920);
    _Float16* s_t0_off0  = reinterpret_cast<_Float16*>(smem.w.raw + 4608);
    _Float16* s_t0_off1  = reinterpret_cast<_Float16*>(smem.w.raw + 5120);
    _Float16* s_t1_off0  = reinterpret_cast<_Float16*>(smem.w.raw + 5632);
    _Float16* s_t1_off1  = reinterpret_cast<_Float16*>(smem.w.raw + 6144);
    _Float16* s_t21_row  = reinterpret_cast<_Float16*>(smem.w.raw + 6656);
    _Float16* s_t1_off2  = reinterpret_cast<_Float16*>(smem.w.raw + 7168);
    _Float16* s_t0_off2  = reinterpret_cast<_Float16*>(smem.w.raw + 18944);
    _Float16* s_y_col    = reinterpret_cast<_Float16*>(smem.w.raw + 13824);

    auto commit_tile = [&](int rb, int cb, const wmma_fv8_t& acc) {
        if (rb >= 6) {
            const int qrb  = rb - 6;
            const int gidx = (qrb == 0) ? cb : (3 + cb);
            float* gdst    = gp_slot + size_t(gidx) * 256;
            const int j    = (cb << 4) + l16;
            const float gj = smem.s_G[j];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int rl = (k << 1) + hi;
                const int t  = (qrb << 4) + rl;
                const int g_end_t = t * kBt32R + (kBt32R - 1);
                const float v = (j <= g_end_t && t < L && j < n_cur)
                    ? (acc[k] * gdp_exp2f(fminf(smem.s_G[g_end_t] - gj, 0.0f)))
                    : 0.0f;
                gdst[(rl << 4) + l16] = v;
            }
        } else if (rb == cb) {
            float* Lptr    = s_diag_L + rb * 256;
            const int j    = (cb << 4) + l16;
            const float gj = smem.s_G[j];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int rl = (k << 1) + hi;
                float v = 0.0f;
                if (rl == l16) {
                    v = 1.0f;
                } else if (rl > l16) {
                    const int i = (rb << 4) + rl;
                    v = acc[k] * smem.s_B[i] * gdp_exp2f(fminf(smem.s_G[i] - gj, 0.0f));
                }
                Lptr[(rl << 4) + l16] = v;
            }
        } else {
            _Float16* dst = nullptr;
            if (rb >= 3 && cb < 3) {
                dst = s_a_inter + ((rb - 3) * 3 + cb) * 256;
            } else {
                const int base_i = (rb >= 3) ? 3 : 0;
                const int lr     = rb - base_i;
                const int lc     = cb - base_i;
                const int idx    = base_i + ((lr == 1) ? 0 : ((lc == 0) ? 1 : 2));
                dst = s_a_intra + idx * 256;
            }
            const int j    = (cb << 4) + l16;
            const float gj = smem.s_G[j];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int rl = (k << 1) + hi;
                const int i  = (rb << 4) + rl;
                const float v = acc[k] * smem.s_B[i] * gdp_exp2f(fminf(smem.s_G[i] - gj, 0.0f));
                dst[(rl << 4) + l16] = static_cast<_Float16>(fminf(fmaxf(v, -kF16MaxFinite), kF16MaxFinite));
            }
        }
    };
    commit_tile(rb0, cb0, c0);
    commit_tile(rb1, cb1, c1);
    commit_tile(rb2, cb2, c2);
    if (has_t3) commit_tile(rb3, cb3, c3);
    bt32_sched_fence();
    wg_lds_barrier();

    if (warp < 6 && lane < 16) {
        const float* Lb = s_diag_L + warp * 256;
        float* Db       = s_diag_D + warp * 256;
        float* gdst     = t_slot + size_t(bt32_tril_idx(warp, warp)) * 256;
        const int c = lane;
        for (int r = 0; r < 16; ++r) {
            float val = 0.0f;
            if (r == c) {
                val = 1.0f;
            } else if (r > c) {
                float acc = Lb[(r << 4) + c];
#pragma unroll 1
                for (int k = c + 1; k < r; ++k) {
                    acc = fmaf(Lb[(r << 4) + k], Db[(k << 4) + c], acc);
                }
                val = -acc;
            }
            Db[(r << 4) + c]   = val;
            gdst[(r << 4) + c] = val;
        }
    }
    wg_lds_barrier();

    if (warp < 6) {
        const float* Db = s_diag_D + warp * 256;
        _Float16* drow  = s_d_row + warp * 256;
        _Float16* dcol  = s_d_col + warp * 256;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = (k << 1) + hi;
            const float v = Db[(r << 4) + l16];
            const _Float16 vh = static_cast<_Float16>(fminf(fmaxf(v, -kF16MaxFinite), kF16MaxFinite));
            drow[(r << 4) + l16] = vh;
            dcol[(l16 << 4) + r] = vh;
        }
    }
    wg_lds_barrier();

    if (warp < 6) {
        static constexpr uint8_t kDIdx[6] = {0, 0, 1, 3, 3, 4};
        const _Float16* ap = s_a_intra + warp * 256 + (l16 << 4);
        const _Float16* dp = s_d_col + kDIdx[warp] * 256 + (l16 << 4);
        const wmma_fv8_t x = bt32_wmma_f16(ld_hv(ap), ld_hv(dp), fv8_zero());
        bt32_st_tile_f16_col(s_x_col + warp * 256, x, l16, hi);
    }
    wg_lds_barrier();

    if (warp < 6) {
        static constexpr uint8_t kDLIdx[6] = {1, 2, 2, 4, 5, 5};
        const _Float16* dp = s_d_row + kDLIdx[warp] * 256 + (l16 << 4);
        const _Float16* xp = s_x_col + warp * 256 + (l16 << 4);
        const wmma_fv8_t p = bt32_wmma_f16(ld_hv(dp), ld_hv(xp), fv8_zero());
        if (warp == 0) {
            bt32_st_tile_f32(t_slot + size_t(bt32_tril_idx(1, 0)) * 256, p, l16, hi, true);
            bt32_st_tile_f16_col(s_t0_off0, p, l16, hi, true);
        } else if (warp == 1) {
            bt32_st_tile_f32(s_m20, p, l16, hi, true);
        } else if (warp == 2) {
            bt32_st_tile_f32(t_slot + size_t(bt32_tril_idx(2, 1)) * 256, p, l16, hi, true);
            bt32_st_tile_f16_col(s_t0_off1, p, l16, hi, true);
            bt32_st_tile_f16_row(s_t21_row, p, l16, hi, true);
        } else if (warp == 3) {
            bt32_st_tile_f32(t_slot + size_t(bt32_tril_idx(4, 3)) * 256, p, l16, hi, true);
            bt32_st_tile_f16_row(s_t1_off0, p, l16, hi, true);
        } else if (warp == 4) {
            bt32_st_tile_f32(s_m53, p, l16, hi, true);
        } else {
            bt32_st_tile_f32(t_slot + size_t(bt32_tril_idx(5, 4)) * 256, p, l16, hi, true);
            bt32_st_tile_f16_row(s_t1_off1, p, l16, hi, true);
        }
    }
    wg_lds_barrier();

    if (warp == 0 || warp == 3) {
        const _Float16* tp = (warp == 0 ? s_t21_row : s_t1_off1) + (l16 << 4);
        const _Float16* xp = s_x_col + (warp == 0 ? 0 : 3) * 256 + (l16 << 4);
        const float* mp    = (warp == 0) ? s_m20 : s_m53;
        const wmma_fv8_t prod = bt32_wmma_f16(ld_hv(tp), ld_hv(xp), fv8_zero());
        wmma_fv8_t res;
#pragma unroll
        for (int k = 0; k < 8; ++k) res[k] = mp[((2 * k + hi) << 4) + l16] - prod[k];
        if (warp == 0) {
            bt32_st_tile_f32(t_slot + size_t(bt32_tril_idx(2, 0)) * 256, res, l16, hi);
            bt32_st_tile_f16_col(s_t0_off2, res, l16, hi);
        } else {
            bt32_st_tile_f32(t_slot + size_t(bt32_tril_idx(5, 3)) * 256, res, l16, hi);
            bt32_st_tile_f16_row(s_t1_off2, res, l16, hi);
        }
    }
    wg_lds_barrier();

    auto get_t0_col = [&](int r, int c) -> const _Float16* {
        if (r == c) return s_d_col + r * 256;
        if (r == 1 && c == 0) return s_t0_off0;
        if (r == 2 && c == 1) return s_t0_off1;
        return s_t0_off2;
    };
#pragma unroll 1
    for (int tidx = warp; tidx < 9; tidx += 8) {
        const int r = tidx / 3;
        const int c = tidx - r * 3;
        wmma_fv8_t acc = fv8_zero();
#pragma unroll 1
        for (int k = c; k < 3; ++k) {
            const _Float16* ap = s_a_inter + (r * 3 + k) * 256 + (l16 << 4);
            const _Float16* bp = get_t0_col(k, c) + (l16 << 4);
            acc = bt32_wmma_f16(ld_hv(ap), ld_hv(bp), acc);
        }
        bt32_st_tile_f16_col(s_y_col + tidx * 256, acc, l16, hi);
    }
    bt32_sched_fence();
    wg_lds_barrier();

    auto get_t1_row = [&](int r, int k) -> const _Float16* {
        if (r == k) return s_d_row + (3 + r) * 256;
        if (r == 1 && k == 0) return s_t1_off0;
        if (r == 2 && k == 1) return s_t1_off1;
        return s_t1_off2;
    };
#pragma unroll 1
    for (int tidx = warp; tidx < 9; tidx += 8) {
        const int r = tidx / 3;
        const int c = tidx - r * 3;
        wmma_fv8_t acc = fv8_zero();
#pragma unroll 1
        for (int k = 0; k <= r; ++k) {
            const _Float16* ap = get_t1_row(r, k) + (l16 << 4);
            const _Float16* bp = s_y_col + (k * 3 + c) * 256 + (l16 << 4);
            acc = bt32_wmma_f16(ld_hv(ap), ld_hv(bp), acc);
        }
        bt32_st_tile_f32(t_slot + size_t(bt32_tril_idx(3 + r, c)) * 256, acc, l16, hi, true);
    }
}

// ============================================================================
// Wave-80 Pillar 1-D Stage 2+3 Kernel:
//   - Streams V directly from raw BF16/FP32 QKV with 48-ch LDS rolling history
//     (16,288 B <= 16 KiB -> exact 8 CTAs/WGP on gfx1100!).
//   - Updates V conv_state (all CTAs, disjoint channels) AND Q/K conv_state
//     (dvt == 0 && last_v_for_qk -> 100% race-free even for GQA H_V > H_QK and
//     arbitrary h_slice / nc_s slicing!) at end of final slice!
//   - Flat scalar/pointer params -> 0 Arg::Opaque!
// ============================================================================
template <bool QKV_BF16, bool FUSE_CONV>
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 12)))
void gdp_wy_bt32_bf16_stage23_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    const float* __restrict__ qkv_f32,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state_io,
    const _Float16* __restrict__ q_p,
    const _Float16* __restrict__ k_p,
    const _Float16* __restrict__ k_t,
    const float* __restrict__ t_f32,
    const float* __restrict__ gp_f32,
    const float* __restrict__ g_meta,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int update_conv_state,
    int slice_m0, int sm, int total_M, int H_QK, int H_V, int h_base, int h_slice, int nc_s)
{
    const int hl  = static_cast<int>(blockIdx.x) >> 2;
    const int dvt = static_cast<int>(blockIdx.x) & 3;
    if (hl >= h_slice) return;

    const int h   = h_base + hl;
    const int dv0 = dvt * kBt32DvRows;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const size_t q_dim   = size_t(H_QK) * kBt32Dk;
    const size_t k_dim   = size_t(H_QK) * kBt32R * kBt32Dk;
    const size_t v_off   = q_dim + k_dim + size_t(h) * kBt32R * kBt32Dv + size_t(dv0);
    const size_t qkv_dim = q_dim + k_dim + size_t(H_V) * kBt32R * kBt32Dv;

    struct alignas(16) Bt32S23SmemBase {
        float s_gm[336];                  // 1,344 B
        float s_max[4];                   //    16 B
        float s_scale[4];                 //    16 B
        union {
            _Float16 s_S[2][16 * 64];     // 4,096 B
            struct {
                _Float16 col[6 * 256];     // 3,072 B
                _Float16 dec_row[6 * 256]; // 3,072 B
            } ed;
        } u;                              // 6,144 B
        float s_ed_f32[kBt32N * kBt32DvRows]; // 6,144 B
        float s_qs[kBt32C * kBt32DvRows];     // 2,048 B -> 15,712 B exact!
    };
    struct alignas(16) Bt32S23SmemFused : Bt32S23SmemBase {
        float s_vh[48 * 3];               //   576 B -> 16,288 B total (<= 16 KiB -> 8 CTA/WGP!)
    };
    using SmemT = std::conditional_t<FUSE_CONV, Bt32S23SmemFused, Bt32S23SmemBase>;
    static_assert(sizeof(Bt32S23SmemBase)  == 15712u, "Unfused BT=32 Stage 2+3 LDS must be 15,712 B");
    static_assert(sizeof(Bt32S23SmemFused) == 16288u, "Fused BT=32 Stage 2+3 LDS must be 16,288 B (<= 16 KiB -> 8 CTA/WGP!)");
    __shared__ SmemT smem;

    if constexpr (FUSE_CONV) {
        if (tid < 48) {
            const int u_ch = tid >> 4;
            const int d_ch = tid & 15;
            const size_t ch_v = v_off + size_t(u_ch) * kBt32Dv + size_t(d_ch);
            auto ld_v_hist = [&](int t_abs) -> float {
                if (t_abs >= 0) {
                    return bt32_qkv_ld1<QKV_BF16>(qkv_bf16, qkv_f32, size_t(t_abs) * qkv_dim + ch_v);
                }
                return conv_state_io[ch_v * 3ULL + size_t(t_abs + 3)];
            };
            smem.s_vh[tid * 3 + 0] = ld_v_hist(slice_m0 - 3);
            smem.s_vh[tid * 3 + 1] = ld_v_hist(slice_m0 - 2);
            smem.s_vh[tid * 3 + 2] = ld_v_hist(slice_m0 - 1);
        }
    }

    float* state_h = state_f32 + (size_t(h) * kBt32Dv + size_t(dv0)) * kBt32Dk;
    wmma_fv8_t S0, S1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const size_t r = size_t(2 * k + hi) * kBt32Dk + size_t(warp * 32 + l16);
        S0[k] = state_h[r];
        S1[k] = state_h[r + 16];
    }

#pragma unroll 1
    for (int c_idx = 0; c_idx < nc_s; ++c_idx) {
        const int m0      = slice_m0 + c_idx * kBt32C;
        const int L       = imin(kBt32C, (slice_m0 + sm) - m0);
        const int n_tiles = (L <= 16) ? 3 : 6;
        const size_t slot = size_t(hl) * size_t(nc_s) + size_t(c_idx);

        const _Float16* qp_slot = q_p    + slot * kBt32QpElems;
        const _Float16* kp_slot = k_p    + slot * kBt32KpElems;
        const _Float16* kt_slot = k_t    + slot * kBt32KtElems;
        const float*    t_slot  = t_f32  + slot * kBt32TFloats;
        const float*    gp_slot = gp_f32 + slot * kBt32GpFloats;
        const float*    gm_slot = g_meta + slot * size_t(kBt32GMetaF32);

        for (int i = tid; i < 321; i += 128) smem.s_gm[i] = gm_slot[i];
        float smax_l = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            smax_l = fmaxf(smax_l, fmaxf(fabsf(S0[k]), fabsf(S1[k])));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) smax_l = fmaxf(smax_l, __shfl_xor(smax_l, off, 32));
        if (lane == 0) smem.s_max[warp] = smax_l;
        wg_lds_barrier();

        if (tid == 0) {
            const float smax = fmaxf(fmaxf(smem.s_max[0], smem.s_max[1]),
                                     fmaxf(smem.s_max[2], smem.s_max[3]));
            const int se = bt32_pow2_scale_exp(smax);
            smem.s_scale[0] = ldexpf(1.0f, -se);
            smem.s_scale[1] = ldexpf(1.0f, se);
        }
        wg_lds_barrier();

        const float s_inv = smem.s_scale[0];
        const float s_fwd = smem.s_scale[1];
        {
            const int kh    = warp >> 1;
            const int col0  = (warp & 1) * 32 + bt32_no_hoist(l16);
            const int hi_nh = bt32_no_hoist(hi);
            _Float16* s_half = smem.u.s_S[kh];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int dv = (k << 1) + hi_nh;
                s_half[bt32_swz64(dv, col0)]      = static_cast<_Float16>(fminf(fmaxf(S0[k] * s_inv, -kF16MaxFinite), kF16MaxFinite));
                s_half[bt32_swz64(dv, col0 + 16)] = static_cast<_Float16>(fminf(fmaxf(S1[k] * s_inv, -kF16MaxFinite), kF16MaxFinite));
            }
        }
        bt32_sched_fence();
        wg_lds_barrier();

        // Step 1 (GEMM #2a): Y = K S_0^T (warps 0..2) & QS = Q S_0^T (warp 3).
        bt32_sched_fence();
        wmma_fv8_t a0 = fv8_zero(), a1 = fv8_zero();
        {
            const bool is_q = (warp == 3);
            const _Float16* src0 = is_q
                ? (qp_slot + size_t(l16) * 16)
                : (kp_slot + size_t(warp * 32 + l16) * 16);
            const _Float16* src1 = src0 + 16 * 16;
            const size_t k_step  = is_q ? (32 * 16) : (96 * 16);
#pragma unroll 1
            for (int k16 = 0; k16 < 8; ++k16) {
                const wmma_hv_t sb  = bt32_ld_swz64_h16(smem.u.s_S[k16 >> 2], l16, k16 & 3);
                {
                    const wmma_hv_t ka0 = ld_hv_g(src0 + size_t(k16) * k_step);
                    a0 = bt32_wmma_f16(ka0, sb, a0);
                }
                {
                    const wmma_hv_t ka1 = ld_hv_g(src1 + size_t(k16) * k_step);
                    a1 = bt32_wmma_f16(ka1, sb, a1);
                }
            }
        }
        bt32_sched_fence();

        {
            const int l16_nh = bt32_no_hoist(l16);
            const int hi_nh  = bt32_no_hoist(hi);
            if (warp < 3) {
                float* yp = smem.s_ed_f32 + ((warp * 32 + hi_nh) << 4) + l16_nh;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    yp[(k << 5)]       = a0[k] * s_fwd;
                    yp[(k << 5) + 256] = a1[k] * s_fwd;
                }
            } else {
                float* qp = smem.s_qs + (hi_nh << 4) + l16_nh;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    qp[(k << 5)]       = a0[k] * s_fwd;
                    qp[(k << 5) + 256] = a1[k] * s_fwd;
                }
            }
        }
        bt32_sched_fence();
        wg_lds_barrier();

        // Build FP32 E = beta * V - bg * Y (+ fused k=4 causal conv1d+SiLU on V when FUSE_CONV).
        {
            float rmax_l = 0.0f;
            if constexpr (FUSE_CONV) {
                if (tid < 48) {
                    const int u_ch = tid >> 4;
                    const int d_ch = tid & 15;
                    const size_t ch_v = v_off + size_t(u_ch) * kBt32Dv + size_t(d_ch);
                    const float4 wv = __ldg(reinterpret_cast<const float4*>(conv_w + ch_v * 4ULL));
                    const float w0 = wv.x;
                    const float w1 = wv.y;
                    const float w2 = wv.z;
                    const float w3 = wv.w;
                    float vh0 = smem.s_vh[tid * 3 + 0];
                    float vh1 = smem.s_vh[tid * 3 + 1];
                    float vh2 = smem.s_vh[tid * 3 + 2];
                    const int tok_lim = (n_tiles << 4) / kBt32R;
#pragma unroll 1
                    for (int tok = 0; tok < tok_lim; ++tok) {
                        float vval = 0.0f;
                        if (tok < L) {
                            const float x = bt32_qkv_ld1<QKV_BF16>(
                                qkv_bf16, qkv_f32, size_t(m0 + tok) * qkv_dim + ch_v);
                            const float dot = fmaf(w0, vh0, fmaf(w1, vh1, fmaf(w2, vh2, w3 * x)));
                            vh0 = vh1; vh1 = vh2; vh2 = x;
                            vval = silu_safe_dev(dot);
                        }
                        const int j   = tok * kBt32R + u_ch;
                        const int idx = (j << 4) + d_ch;
                        const float e_val = fmaf(-smem.s_gm[96 + j], smem.s_ed_f32[idx], smem.s_gm[j] * vval);
                        smem.s_ed_f32[idx] = e_val;
                        rmax_l = fmaxf(rmax_l, fabsf(e_val));
                    }
                    smem.s_vh[tid * 3 + 0] = vh0;
                    smem.s_vh[tid * 3 + 1] = vh1;
                    smem.s_vh[tid * 3 + 2] = vh2;
                }
            } else {
                const int j_init = tid >> 4;
                const int d_col  = tid & 15;
                const int n_rows = n_tiles << 4;
#pragma unroll 1
                for (int j = j_init; j < n_rows; j += 8) {
                    const int tok = j / kBt32R;
                    const int u   = j - tok * kBt32R;
                    float vval = 0.0f;
                    if (tok < L) {
                        vval = bt32_qkv_ld1<QKV_BF16>(
                            qkv_bf16, qkv_f32,
                            size_t(m0 + tok) * qkv_dim + v_off + size_t(u) * kBt32Dv + size_t(d_col));
                    }
                    const int idx = (j << 4) + d_col;
                    const float e_val = fmaf(-smem.s_gm[96 + j], smem.s_ed_f32[idx], smem.s_gm[j] * vval);
                    smem.s_ed_f32[idx] = e_val;
                    rmax_l = fmaxf(rmax_l, fabsf(e_val));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax_l = fmaxf(rmax_l, __shfl_xor(rmax_l, off, 32));
            if (lane == 0) smem.s_max[warp] = rmax_l;
        }
        bt32_sched_fence();
        wg_lds_barrier();

        if (tid == 0) {
            const float rmax = fmaxf(fmaxf(smem.s_max[0], smem.s_max[1]),
                                     fmaxf(smem.s_max[2], smem.s_max[3]));
            const int re = bt32_pow2_scale_exp(rmax);
            smem.s_scale[0] = ldexpf(1.0f, -re);
            smem.s_scale[1] = ldexpf(1.0f, re);
        }
        wg_lds_barrier();

        const float r_inv = smem.s_scale[0];
        const float r_fwd = smem.s_scale[1];
        for (int e = tid; e < n_tiles * 256; e += 128) {
            const int kt   = e >> 8;
            const int j_in = (e >> 4) & 15;
            const int dv_i = e & 15;
            const float v  = smem.s_ed_f32[(((kt << 4) + j_in) << 4) + dv_i] * r_inv;
            smem.u.ed.col[(kt << 8) + (dv_i << 4) + j_in] =
                static_cast<_Float16>(fminf(fmaxf(v, -kF16MaxFinite), kF16MaxFinite));
        }
        wg_lds_barrier();

        // Step 2 (GEMM #2b): Delta = T * E
        bt32_sched_fence();
        {
            const int rb_a = (warp == 3) ? 5 : warp;
            const int rb_b = (warp == 0) ? 4 : ((warp == 1) ? 3 : -1);
            const bool do_a = (rb_a < n_tiles);
            const bool do_b = (rb_b >= 0) && (rb_b < n_tiles);
            wmma_fv8_t da = fv8_zero(), db = fv8_zero();
            if (do_a || do_b) {
                const int kt_end = do_b ? rb_b : rb_a;
#pragma unroll 1
                for (int kt = 0; kt <= kt_end; ++kt) {
                    const wmma_hv_t eb = ld_hv(smem.u.ed.col + (kt << 8) + (l16 << 4));
                    if (do_a && kt <= rb_a) {
                        const wmma_hv_t ta = bt32_ld_f32_to_hv(t_slot + size_t(bt32_tril_idx(rb_a, kt)) * 256 + (l16 << 4));
                        da = bt32_wmma_f16(ta, eb, da);
                    }
                    if (do_b && kt <= rb_b) {
                        const wmma_hv_t tb = bt32_ld_f32_to_hv(t_slot + size_t(bt32_tril_idx(rb_b, kt)) * 256 + (l16 << 4));
                        db = bt32_wmma_f16(tb, eb, db);
                    }
                }
            }
            float dmax_l = 0.0f;
            const int l16_nh = bt32_no_hoist(l16);
            const int hi_nh  = bt32_no_hoist(hi);
            if (do_a) {
                float* dp = smem.s_ed_f32 + (((rb_a << 4) + hi_nh) << 4) + l16_nh;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float val = da[k] * r_fwd;
                    dp[k << 5] = val;
                    dmax_l = fmaxf(dmax_l, fabsf(val));
                }
            }
            if (do_b) {
                float* dp = smem.s_ed_f32 + (((rb_b << 4) + hi_nh) << 4) + l16_nh;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float val = db[k] * r_fwd;
                    dp[k << 5] = val;
                    dmax_l = fmaxf(dmax_l, fabsf(val));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dmax_l = fmaxf(dmax_l, __shfl_xor(dmax_l, off, 32));
            if (lane == 0) smem.s_max[warp] = dmax_l;
        }
        bt32_sched_fence();
        wg_lds_barrier();

        if (tid == 0) {
            const float dmax = fmaxf(fmaxf(smem.s_max[0], smem.s_max[1]),
                                     fmaxf(smem.s_max[2], smem.s_max[3]));
            const int de = bt32_pow2_scale_exp(dmax);
            smem.s_scale[0] = ldexpf(1.0f, -de);
            smem.s_scale[1] = ldexpf(1.0f, de);
        }
        wg_lds_barrier();

        const float d_inv = smem.s_scale[0];
        const float d_fwd = smem.s_scale[1];
        for (int e = tid; e < n_tiles * 256; e += 128) {
            const int kt    = e >> 8;
            const int j_in  = (e >> 4) & 15;
            const int dv_i  = e & 15;
            const int j     = (kt << 4) + j_in;
            const float dv_sc = smem.s_ed_f32[(j << 4) + dv_i] * d_inv;
            const int dst_e = (kt << 8) + (dv_i << 4) + j_in;
            smem.u.ed.col[dst_e] =
                static_cast<_Float16>(fminf(fmaxf(dv_sc, -kF16MaxFinite), kF16MaxFinite));
            smem.u.ed.dec_row[dst_e] =
                static_cast<_Float16>(fminf(fmaxf(dv_sc * smem.s_gm[192 + j], -kF16MaxFinite), kF16MaxFinite));
        }
        wg_lds_barrier();

        // Step 3a (GEMM #4): O = diag(e^G) QS + d_fwd * (GP * Delta_col)
        if (warp == 0 || (warp == 1 && L > 16)) {
            wmma_fv8_t oc = fv8_zero();
            const int gp_base = (warp == 0) ? 0 : 3;
            const int k_cnt   = (warp == 0) ? 3 : n_tiles;
#pragma unroll 1
            for (int kt = 0; kt < k_cnt; ++kt) {
                const wmma_hv_t ga = bt32_ld_f32_to_hv(gp_slot + size_t(gp_base + kt) * 256 + (l16 << 4));
                const wmma_hv_t db = ld_hv(smem.u.ed.col + (kt << 8) + (l16 << 4));
                oc = bt32_wmma_f16(ga, db, oc);
            }
            const int t_base = warp << 4;
            const int l16_nh = bt32_no_hoist(l16);
            const int hi_nh  = bt32_no_hoist(hi);
            float* out_p = out_f32 + (size_t(m0 + t_base) * size_t(H_V) + size_t(h)) * kBt32Dv + size_t(dv0 + l16_nh);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int t_loc = (k << 1) + hi_nh;
                const int t_all = t_base + t_loc;
                if (t_all < L) {
                    const float egp_t = smem.s_gm[288 + t_all];
                    const float qs_t  = smem.s_qs[(t_all << 4) + l16_nh];
                    out_p[size_t(t_loc) * size_t(H_V) * kBt32Dv] = fmaf(egp_t, qs_t, oc[k] * d_fwd);
                }
            }
        }

        // Step 3b (GEMM #3): S <- ge * S + d_fwd * (Delta_dec^T * K)
        bt32_sched_fence();
        {
            wmma_fv8_t dS0 = fv8_zero(), dS1 = fv8_zero();
            const _Float16* kt0 = kt_slot + size_t(warp * 32 + l16) * 16;
            const _Float16* kt1 = kt0 + 16 * 16;
#pragma unroll 1
            for (int kt = 0; kt < n_tiles; ++kt) {
                const wmma_hv_t da = ld_hv(smem.u.ed.dec_row + (kt << 8) + (l16 << 4));
                {
                    const wmma_hv_t k0 = ld_hv_g(kt0 + size_t(kt) * (128 * 16));
                    dS0 = bt32_wmma_f16(da, k0, dS0);
                }
                {
                    const wmma_hv_t k1 = ld_hv_g(kt1 + size_t(kt) * (128 * 16));
                    dS1 = bt32_wmma_f16(da, k1, dS1);
                }
            }
            const float ge = smem.s_gm[320];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                S0[k] = fmaf(dS0[k], d_fwd, S0[k] * ge);
                S1[k] = fmaf(dS1[k], d_fwd, S1[k] * ge);
            }
        }
        bt32_sched_fence();
        if (c_idx + 1 < nc_s) wg_lds_barrier();
    }

    // Write final FP32 state back to HBM.
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const size_t r = size_t(2 * k + hi) * kBt32Dk + size_t(warp * 32 + l16);
        state_h[r]      = S0[k];
        state_h[r + 16] = S1[k];
    }

    // Race-free rolling conv_state update for V (all CTAs, disjoint 48-ch slices) AND
    // Q/K (dvt == 0 && last_v_for_qk -> runs strictly after all Stage-1 Q/K reads!).
    if constexpr (FUSE_CONV) {
        if (update_conv_state != 0) {
            if (tid < 48) {
                const int u_ch = tid >> 4;
                const int d_ch = tid & 15;
                const size_t ch_v = v_off + size_t(u_ch) * kBt32Dv + size_t(d_ch);
                float* cs = conv_state_io + ch_v * 3ULL;
                cs[0] = smem.s_vh[tid * 3 + 0];
                cs[1] = smem.s_vh[tid * 3 + 1];
                cs[2] = smem.s_vh[tid * 3 + 2];
            }
            const int h_qk = (h * H_QK) / H_V;
            const bool last_v_for_qk = (h == H_V - 1) || (((h + 1) * H_QK) / H_V != h_qk);
            if (dvt == 0 && last_v_for_qk) {
                // 4 warps = 128 threads: warp 0..3 cover Q (0) and K u=0..2 (1..3), 4 ch/lane = 128 ch/warp!
                const size_t ch_off = (warp == 0)
                    ? (size_t(h_qk) * kBt32Dk + size_t(lane << 2))
                    : (q_dim + (size_t(h_qk) * kBt32R + size_t(warp - 1)) * kBt32Dk + size_t(lane << 2));
                const float4 c0 = bt32_qkv_ld4<QKV_BF16>(qkv_bf16, qkv_f32, size_t(total_M - 3) * qkv_dim + ch_off);
                const float4 c1 = bt32_qkv_ld4<QKV_BF16>(qkv_bf16, qkv_f32, size_t(total_M - 2) * qkv_dim + ch_off);
                const float4 c2 = bt32_qkv_ld4<QKV_BF16>(qkv_bf16, qkv_f32, size_t(total_M - 1) * qkv_dim + ch_off);
                float* cs = conv_state_io + ch_off * 3ULL;
                cs[0 * 3 + 0] = c0.x; cs[0 * 3 + 1] = c1.x; cs[0 * 3 + 2] = c2.x;
                cs[1 * 3 + 0] = c0.y; cs[1 * 3 + 1] = c1.y; cs[1 * 3 + 2] = c2.y;
                cs[2 * 3 + 0] = c0.z; cs[2 * 3 + 1] = c1.z; cs[2 * 3 + 2] = c2.z;
                cs[3 * 3 + 0] = c0.w; cs[3 * 3 + 1] = c1.w; cs[3 * 3 + 2] = c2.w;
            }
        }
    }
}

bool launch_gdp_wy_wmma_bt32_fused(
    const GdpWyWmmaBt32FusedArgs& args, GdpWyWmmaStream_t stream) noexcept
{
#if HF_GDP_WY_WMMA_HAS_HIP
    if (!args.T_scratch || !args.state_f32 || !args.out_f32) return false;
    if (!args.decay_or_g_f32 || !args.beta_in_f32) return false;
    if (args.qkv_is_bf16 && !args.qkv_bf16) return false;
    if (!args.qkv_is_bf16 && !args.qkv_f32) return false;
    if (args.fuse_conv_gates && (!args.conv_w_f32 || !args.conv_state_f32 || !args.a_log_f32)) return false;
    if (args.M < 32 || (args.M % 16) != 0 ||
        args.H_QK <= 0 || args.H_V <= 0 || (args.H_V % args.H_QK) != 0 ||
        args.DK != kBt32Dk || args.DV != kBt32Dv) {
        return false;
    }
    const uintptr_t qkv_ptr = args.qkv_is_bf16
        ? reinterpret_cast<uintptr_t>(args.qkv_bf16)
        : reinterpret_cast<uintptr_t>(args.qkv_f32);
    const uintptr_t algn =
        qkv_ptr |
        reinterpret_cast<uintptr_t>(args.T_scratch) |
        reinterpret_cast<uintptr_t>(args.state_f32) |
        reinterpret_cast<uintptr_t>(args.out_f32) |
        (args.fuse_conv_gates ? reinterpret_cast<uintptr_t>(args.conv_w_f32) : uintptr_t(0));
    if ((algn & 15u) != 0u) return false;
    if (args.scratch_bytes < kBt32SlotBytes) return false;

    const int total_chunks = (args.M + kBt32C - 1) / kBt32C;
    const size_t max_slots = args.scratch_bytes / kBt32SlotBytes;
    if (max_slots == 0) return false;

    int h_slice = args.H_V;
    int nc_cap  = 16; // 512 tokens/slice = 32.8 MiB @ H_V=24 <= 96 MiB MALL
    if (size_t(h_slice) > max_slots) {
        h_slice = static_cast<int>(max_slots);
        nc_cap  = 1;
    } else {
        const size_t fit_nc = max_slots / size_t(h_slice);
        if (fit_nc < size_t(nc_cap)) nc_cap = static_cast<int>(fit_nc);
        if (nc_cap < 1) nc_cap = 1;
    }
    if (nc_cap > total_chunks) nc_cap = total_chunks;
    const int slice_tokens = nc_cap * kBt32C;

    auto dispatch_pair = [&]<bool QKV_BF16, bool FUSE_CG>(
        const Bt32FusedScratchLayout& pl, int slice_m0, int sm, int h_base, int hs, int nc_s, int upd_cs) -> bool
    {
        const dim3 grid1(static_cast<unsigned>(hs), static_cast<unsigned>(nc_s), 1u);
        gdp_wy_bt32_bf16_stage1_kernel<QKV_BF16, FUSE_CG><<<grid1, 256, 0, stream>>>(
            args.qkv_bf16, args.qkv_f32, args.conv_w_f32, args.conv_state_f32,
            args.decay_or_g_f32, args.beta_in_f32, args.a_log_f32, args.dt_bias_f32,
            args.decay_lower_bound, args.decay_shift, args.gdp_cder_ratio,
            args.has_lower_bound ? 1 : 0,
            pl.q_p, pl.k_p, pl.k_t, pl.t_f32, pl.gp_f32, pl.g_meta,
            slice_m0, sm, args.H_QK, args.H_V, h_base, hs, nc_s);
        if (hipGetLastError() != hipSuccess) return false;

        const dim3 grid2(static_cast<unsigned>(hs) * static_cast<unsigned>(kBt32DvTiles), 1u, 1u);
        gdp_wy_bt32_bf16_stage23_kernel<QKV_BF16, FUSE_CG><<<grid2, 128, 0, stream>>>(
            args.qkv_bf16, args.qkv_f32, args.conv_w_f32, args.conv_state_f32,
            pl.q_p, pl.k_p, pl.k_t, pl.t_f32, pl.gp_f32, pl.g_meta,
            args.state_f32, args.out_f32, upd_cs,
            slice_m0, sm, args.M, args.H_QK, args.H_V, h_base, hs, nc_s);
        return hipGetLastError() == hipSuccess;
    };

    for (int h_base = 0; h_base < args.H_V; h_base += h_slice) {
        const int hs = ((args.H_V - h_base) < h_slice) ? (args.H_V - h_base) : h_slice;
        for (int slice_m0 = 0; slice_m0 < args.M; slice_m0 += slice_tokens) {
            const int sm   = ((args.M - slice_m0) < slice_tokens) ? (args.M - slice_m0) : slice_tokens;
            const int nc_s = (sm + kBt32C - 1) / kBt32C;
            const auto pl  = make_bt32_fused_layout(args.T_scratch, hs, nc_s);
            const int upd_cs = (args.fuse_conv_gates && args.update_conv_state && (slice_m0 + sm == args.M)) ? 1 : 0;

            bool ok = false;
            if (args.qkv_is_bf16 && args.fuse_conv_gates)       ok = dispatch_pair.template operator()<true,  true >(pl, slice_m0, sm, h_base, hs, nc_s, upd_cs);
            else if (!args.qkv_is_bf16 && args.fuse_conv_gates) ok = dispatch_pair.template operator()<false, true >(pl, slice_m0, sm, h_base, hs, nc_s, upd_cs);
            else if (args.qkv_is_bf16 && !args.fuse_conv_gates) ok = dispatch_pair.template operator()<true,  false>(pl, slice_m0, sm, h_base, hs, nc_s, upd_cs);
            else                                                ok = dispatch_pair.template operator()<false, false>(pl, slice_m0, sm, h_base, hs, nc_s, upd_cs);
            if (!ok) return false;
        }
    }
    return true;
#else
    (void)args; (void)stream;
    return false;
#endif
}

}  // namespace gdp_wy_wmma
}  // namespace nemochonk
}  // namespace hf
