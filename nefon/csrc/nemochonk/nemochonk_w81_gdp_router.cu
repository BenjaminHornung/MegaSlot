// Wave-81 Track 3 Production Kernels:
//   1. w81_gdp_decode_fused_h3_halfdv_kernel<...>   (SplitHalfDV: 48-CTA x 256t, 75/83 VGPR, 2.6 KiB LDS)
//   2. w81_gdp_decode_fused_h3_halfdv48_kernel<...> (FusedHalfDV48: single-launch 48-CTA x 256t, 101/113 VGPR)
//   3. w81_router_topk_and_moe_plan_kernel<...>     (1-CTA x 128t fused Router Top-K + Exl3GroupPlanDev [+ PreRot])
//
// Compiled with `-mllvm -amdgpu-enable-vopd=0 -ffp-contract=off` on HIP (0 VOPD, 0 live VOPD, 0/0 spills).
// Zero mutable __device__ globals; zero Arg::Opaque under hf::any_order::parse_signature().

#include "nemochonk_w81_gdp_router.cuh"
#include "nemochonk_wss_moe.cuh"
#include "env_compat.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace hf {
namespace nemochonk {
namespace w81_gdp_router {

static constexpr float WHT128_RSCALE = 0.08838834764831845f; // 1 / sqrt(128)


// ---------------------------------------------------------------------------
// Device helpers (exact MegaSlot math & wave32 primitives)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x)))
                       : (__expf(x) / (1.0f + __expf(x)));
}

__device__ __forceinline__ float silu_safe(float x) noexcept {
    return x * sigmoid_safe(x);
}

__device__ __forceinline__ float softplus_safe(float x) noexcept {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float apply_gdp_cder_f32(float g, float gdp_cder_ratio) noexcept {
    if (gdp_cder_ratio > 0.0f && gdp_cder_ratio < 1.0f && g < 0.0f) {
        constexpr float kGdpCderGRef = 0.01005033585f;
        const float ratio_g = (-g) / kGdpCderGRef;
        const float r_eff = 1.0f - (1.0f - gdp_cder_ratio) / (1.0f + ratio_g * ratio_g);
        g *= r_eff;
    }
    return g;
}

template <typename T>
__device__ __forceinline__ T shfl_sync_w32(T v, int src_lane) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_sync(0xFFFFFFFFULL, v, src_lane);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_xor_sync_w32(T v, int lane_mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor_sync(0xFFFFFFFFULL, v, lane_mask);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, lane_mask);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync_w32(T v, int delta) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down_sync(0xFFFFFFFFULL, v, delta);
#else
    return __shfl_down_sync(0xFFFFFFFFu, v, delta);
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += shfl_down_sync_w32(v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += shfl_xor_sync_w32(v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, shfl_xor_sync_w32(v, off));
    }
    return v;
}

__device__ __forceinline__ float half_warp_allreduce_sum(float v) noexcept {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += shfl_xor_sync_w32(v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_ballot32(bool pred) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(__ballot(pred) & 0xFFFFFFFFULL);
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

__device__ __forceinline__ uint32_t router_float_order_key(float v) noexcept {
    if (isnan(v) || v < -FLT_MAX) return 0u;
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <typename T>
__device__ __forceinline__ const T* as_global(const T* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    using GlobalPtr = const __attribute__((address_space(1))) T*;
    return (const T*)(GlobalPtr)reinterpret_cast<uintptr_t>(p);
#else
    return p;
#endif
}

__device__ __forceinline__ void w81_dev_release_fence() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}

__device__ __forceinline__ void w81_dev_acquire_fence() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}

__device__ __forceinline__ uint32_t w81_dev_fetch_add_acq_rel(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
#else
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ void w81_dev_store_relaxed(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void w81_dev_store_release(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void wht128_warp_f32(
    float& v0, float& v1, float& v2, float& v3, int lane_id) noexcept {
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t p01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        uint64_t p23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
        uint64_t q01 = shfl_xor_sync_w32(p01, stride);
        uint64_t q23 = shfl_xor_sync_w32(p23, stride);
        float q0 = __uint_as_float(static_cast<uint32_t>(q01 & 0xFFFFFFFFu));
        float q1 = __uint_as_float(static_cast<uint32_t>(q01 >> 32));
        float q2 = __uint_as_float(static_cast<uint32_t>(q23 & 0xFFFFFFFFu));
        float q3 = __uint_as_float(static_cast<uint32_t>(q23 >> 32));
        uint32_t sign_mask = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sign_mask) + q0;
        h1 = __uint_as_float(i1 ^ sign_mask) + q1;
        h2 = __uint_as_float(i2 ^ sign_mask) + q2;
        h3 = __uint_as_float(i3 ^ sign_mask) + q3;
    }
    v0 = h0 * WHT128_RSCALE;
    v1 = h1 * WHT128_RSCALE;
    v2 = h2 * WHT128_RSCALE;
    v3 = h3 * WHT128_RSCALE;
}

static inline bool w96_mall_color_opt_enabled() noexcept {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_W96_MALL_COLOR_OPT");
        return s && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    return enabled;
}

// Wave-108G: gfx1100 raw-buffer slc+dlc (aux=6) non-temporal helpers for 1-touch GDP state /
// conv / DeltaLog traffic (prevents ~48-104 MiB/step from evicting V4 pair & MTP weights out of
// the 96 MiB RX 7900 XTX MALL; mirrors nemochonk_kernels.cu::w96_*_slc_dlc_off, 0 VOPD, 0 spills).
// Precondition: `base` MUST be wave-uniform and `elem_off_f32 * 4` MUST fit in signed int32 (< 2 GiB).
__device__ __forceinline__ float4 w96_ld_f4_slc_dlc_off(const float* base, size_t elem_off_f32) noexcept {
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
        rsrc, static_cast<int32_t>(elem_off_f32 * sizeof(float)), 0, 6);
    return make_float4(
        __uint_as_float(v.x), __uint_as_float(v.y),
        __uint_as_float(v.z), __uint_as_float(v.w));
#else
    return *reinterpret_cast<const float4*>(base + elem_off_f32);
#endif
}

__device__ __forceinline__ void w96_st_f4_slc_dlc_off(float* base, size_t elem_off_f32, float4 val) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_store_b128) && \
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
    const u32x4_t v = {
        __float_as_uint(val.x), __float_as_uint(val.y),
        __float_as_uint(val.z), __float_as_uint(val.w)
    };
    __builtin_amdgcn_raw_buffer_store_b128(
        v, rsrc, static_cast<int32_t>(elem_off_f32 * sizeof(float)), 0, 6);
#else
    *reinterpret_cast<float4*>(base + elem_off_f32) = val;
#endif
}

__device__ __forceinline__ float w96_ld_f32_slc_dlc_off(const float* base, size_t elem_off_f32) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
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
    const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(
        rsrc, static_cast<int32_t>(elem_off_f32 * sizeof(float)), 0, 6);
    return __uint_as_float(v);
#else
    return base[elem_off_f32];
#endif
}

__device__ __forceinline__ void w96_st_f32_slc_dlc_off(float* base, size_t elem_off_f32, float val) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_store_b32) && \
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
    __builtin_amdgcn_raw_buffer_store_b32(
        __float_as_uint(val), rsrc, static_cast<int32_t>(elem_off_f32 * sizeof(float)), 0, 6);
#else
    base[elem_off_f32] = val;
#endif
}

template <bool NT = false>
__device__ __forceinline__ void st_conv_qk_f4_off(
    float* base, size_t elem_off_f32, float4 h0, float4 h1, float4 h2) noexcept {
    const float4 p0 = make_float4(h0.x, h1.x, h2.x, h0.y);
    const float4 p1 = make_float4(h1.y, h2.y, h0.z, h1.z);
    const float4 p2 = make_float4(h2.z, h0.w, h1.w, h2.w);
    if constexpr (NT) {
        w96_st_f4_slc_dlc_off(base, elem_off_f32, p0);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        w96_st_f4_slc_dlc_off(base, elem_off_f32 + 4, p1);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        w96_st_f4_slc_dlc_off(base, elem_off_f32 + 8, p2);
    } else {
        float4* sp = reinterpret_cast<float4*>(base + elem_off_f32);
        sp[0] = p0;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sp[1] = p1;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sp[2] = p2;
    }
}

template <bool NT = false>
__device__ __forceinline__ void ld_conv_qk_f4_off(
    const float* base, size_t elem_off_f32, float4& h0, float4& h1, float4& h2) noexcept {
    float4 sa, sb, sc;
    if constexpr (NT) {
        sa = w96_ld_f4_slc_dlc_off(base, elem_off_f32);
        sb = w96_ld_f4_slc_dlc_off(base, elem_off_f32 + 4);
        sc = w96_ld_f4_slc_dlc_off(base, elem_off_f32 + 8);
    } else {
        const float4* sp = reinterpret_cast<const float4*>(base + elem_off_f32);
        sa = sp[0]; sb = sp[1]; sc = sp[2];
    }
    h0 = make_float4(sa.x, sa.w, sb.z, sc.y);
    h1 = make_float4(sa.y, sb.x, sb.w, sc.z);
    h2 = make_float4(sa.z, sb.y, sc.x, sc.w);
}

__device__ __forceinline__ void st_conv_qk_f4(float* base, float4 h0, float4 h1, float4 h2) noexcept {
    st_conv_qk_f4_off<false>(base, 0ULL, h0, h1, h2);
}

__device__ __forceinline__ void ld_conv_qk_f4(
    const float* base, float4& h0, float4& h1, float4& h2) noexcept {
    ld_conv_qk_f4_off<false>(base, 0ULL, h0, h1, h2);
}

template <bool NT = false>
__device__ __forceinline__ void st_ssm_f4(
    float* dst, size_t off0, size_t off1,
    float4 s0a, float4 s0b, float4 s1a, float4 s1b) noexcept {
    if constexpr (NT) {
        w96_st_f4_slc_dlc_off(dst, off0, s0a);
        w96_st_f4_slc_dlc_off(dst, off0 + 4, s0b);
        w96_st_f4_slc_dlc_off(dst, off1, s1a);
        w96_st_f4_slc_dlc_off(dst, off1 + 4, s1b);
    } else {
        *reinterpret_cast<float4*>(dst + off0) = s0a;
        *reinterpret_cast<float4*>(dst + off0 + 4) = s0b;
        *reinterpret_cast<float4*>(dst + off1) = s1a;
        *reinterpret_cast<float4*>(dst + off1 + 4) = s1b;
    }
}

template <bool NT = false>
__device__ __forceinline__ void ld_ssm_f4(
    const float* src, size_t off0, size_t off1,
    float4& s0a, float4& s0b, float4& s1a, float4& s1b) noexcept {
    if constexpr (NT) {
        s0a = w96_ld_f4_slc_dlc_off(src, off0);
        s0b = w96_ld_f4_slc_dlc_off(src, off0 + 4);
        s1a = w96_ld_f4_slc_dlc_off(src, off1);
        s1b = w96_ld_f4_slc_dlc_off(src, off1 + 4);
    } else {
        s0a = *reinterpret_cast<const float4*>(src + off0);
        s0b = *reinterpret_cast<const float4*>(src + off0 + 4);
        s1a = *reinterpret_cast<const float4*>(src + off1);
        s1b = *reinterpret_cast<const float4*>(src + off1 + 4);
    }
}

template <bool FUSED_QK, int MAX_R>
struct QkHistSmem {
    float data[3][MAX_R + 1][128];
};
template <int MAX_R>
struct QkHistSmem<false, MAX_R> {
    float data[1];
};

// Coherent device-scope load after acquire fence (bypasses stale GL0 cache lines on gfx1100).
__device__ __forceinline__ float ld_coh_f32(const float* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* g = (const __attribute__((address_space(1))) float*)p;
    return __builtin_nontemporal_load(g);
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

#if defined(__HIP_DEVICE_COMPILE__)
using f32x4_vec_t = float __attribute__((ext_vector_type(4)));
#endif

__device__ __forceinline__ float4 ld_coh_f32x4(const float* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* g = (const __attribute__((address_space(1))) f32x4_vec_t*)p;
    const f32x4_vec_t v = __builtin_nontemporal_load(g);
    return make_float4(v.x, v.y, v.z, v.w);
#else
    const volatile float* vp = p;
    return make_float4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

// ===========================================================================
// 1. GDP-H3 48-CTA HalfDV Optimized Prototype (2 * H_V CTAs x 256 threads)
// ===========================================================================
enum class W81H3Mode {
    SplitHalfDV,   // Reads qk_tmp from PrepareQK (drop-in replacement for H3Stage::HalfDV)
    FusedHalfDV48  // Single-launch 48-CTA (NO PrepareQK, NO gate_and_norm launch!)
};

template <bool MULTI_SLOT,
          bool HAS_BATCH_DELTA,
          W81H3Mode Mode,
          int MAX_R = 3,
          bool HAS_DELTALOG = true,
          bool HAS_HIST = true>
__global__ __launch_bounds__(256, 4)
void w81_gdp_decode_fused_h3_halfdv_kernel(
    const float* qkv_raw,
    float* qk_tmp,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* __restrict__ ssm_state,
    float* __restrict__ out_f32,
    int M, int H_V, int num_householder,
    float* __restrict__ conv_state_hist,
    size_t conv_hist_stride,
    float* __restrict__ ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* __restrict__ d_gdp_slot_ids,
    BatchGdpDeltaOut batch_delta,
    const int32_t* __restrict__ d_early_stop,
    float* __restrict__ d_pre_conv,
    float* __restrict__ d_pre_ssm,
    float* __restrict__ dl_rows,
    float* __restrict__ dl_v4_m0,
    int dl_max_draft_rows,
    int dl_commit_m0_only,
    // FusedHalfDV48 z_gate epilogue scratch (ignored when SplitHalfDV or z_gate == nullptr):
    //   gate_sq_tmp:   [M * H_V * 4] floats  (16B stride per (m, h) pair)
    //   gate_done_tmp: [M * H_V * 32] uint32 (128B stride, auto-reset to 0 by 2nd arriving CTA)
    float* __restrict__ gate_sq_tmp,
    uint32_t* __restrict__ gate_done_tmp)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;

    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int HALF_DV = 32;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;
    constexpr bool FUSED_QK = (Mode == W81H3Mode::FusedHalfDV48);

    const int h = static_cast<int>(blockIdx.x) >> 1;
    const int dv_half = static_cast<int>(blockIdx.x) & 1;
    if (h >= H_V) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int hw = tid >> 4;                       // 0..15
    const int ln = tid & 15;                       // 0..15
    const int c0 = ln << 3;                        // 0,8,...,120
    const int r0 = dv_half * HALF_DV + hw;         // 0..15 or 32..47
    const int r1 = r0 + (HALF_DV / 2);             // 16..31 or 48..63

    // Recompute 32-bit strides inside hot sites (saves 6 SGPRs so DeltaLog+hist stays 0/0 spills!).
    const uint32_t q_dim32 = static_cast<uint32_t>(H_V * DK);
    const uint32_t k_dim32 = static_cast<uint32_t>(H_V * num_householder * DK);
    const uint32_t C32 = q_dim32 + k_dim32 + static_cast<uint32_t>(H_V * num_householder * DV);
    const size_t q_dim = q_dim32;
    const size_t k_dim = k_dim32;
    const size_t C = C32;

    GdpDeltaLogLayout dl_lay{};
    if constexpr (HAS_DELTALOG && !MULTI_SLOT && !HAS_BATCH_DELTA) {
        dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, num_householder, static_cast<int>(C));
    }
    const bool dl_commit_m0 =
        (HAS_DELTALOG && !MULTI_SLOT && !HAS_BATCH_DELTA && dl_commit_m0_only != 0);

    const size_t multi_conv_stride = (conv_hist_stride > 0) ? conv_hist_stride : (C * 3ULL);
    const size_t multi_ssm_stride =
        (ssm_hist_stride > 0) ? ssm_hist_stride : (static_cast<size_t>(H_V) * DV * DK);

    const int cur_slot =
        (!MULTI_SLOT && d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool conv_ring_mode = !MULTI_SLOT && (ring_slots > 1 && conv_hist_stride > 0);
    const bool conv_ring_save = conv_ring_mode && (conv_state_hist == conv_state);
    const bool ssm_ring_mode = !MULTI_SLOT && (ring_slots > 1 && ssm_hist_stride > 0);
    const bool ssm_ring_save = ssm_ring_mode && (ssm_state_hist == ssm_state);

    float* conv_cur =
        conv_ring_mode ? (conv_state + static_cast<size_t>(cur_slot) * conv_hist_stride) : conv_state;
    float* ssm_cur =
        ssm_ring_mode ? (ssm_state + static_cast<size_t>(cur_slot) * ssm_hist_stride) : ssm_state;

    // LDS: specialized to MAX_R (default 3 => ~2.9 KB SplitHalfDV, ~9.2 KB FusedHalfDV48).
    // qk_h is stored planar [3][MAX_R+1][DK] in FusedHalfDV48 so warps 0..R avoid holding
    // 28 VGPRs (qk_w[16] + qk_h[12]) across the recurrence!
    __shared__ alignas(16) float s_q[DK];
    __shared__ alignas(16) float s_k[MAX_R][DK];
    __shared__ alignas(16) float s_v[MAX_R][HALF_DV]; // Only this CTA's 32 DV rows (half the LDS!)
    __shared__ alignas(16) float s_out[HALF_DV];
    __shared__ alignas(16) QkHistSmem<FUSED_QK, MAX_R> s_qk_h_box;
    __shared__ float s_b[MAX_R];
    __shared__ float s_g;
    auto& s_qk_h = s_qk_h_box.data;

    const size_t ssm_off0 = (static_cast<size_t>(h) * DV + r0) * DK + c0;
    const size_t ssm_off1 = (static_cast<size_t>(h) * DV + r1) * DK + c0;
    float4 s0a = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s0b = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1a = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1b = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (!MULTI_SLOT) {
        ld_ssm_f4(ssm_cur, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
    }

    // FusedHalfDV48 Q/K addressing (warps 0..R, 1 warp per Q/K vector, 4 floats/lane).
    const bool is_qk_warp = FUSED_QK && (warp <= num_householder);
    int qk_c_base = 0;
    if constexpr (FUSED_QK) {
        if (is_qk_warp) {
            qk_c_base = (warp == 0)
                ? (h * DK + (lane << 2))
                : (static_cast<int>(q_dim) +
                   (h * num_householder + (warp - 1)) * DK + (lane << 2));
            if constexpr (!MULTI_SLOT) {
                float4 h0, h1, h2;
                ld_conv_qk_f4(conv_cur + static_cast<size_t>(qk_c_base) * 3ULL, h0, h1, h2);
                *reinterpret_cast<float4*>(&s_qk_h[0][warp][lane << 2]) = h0;
                *reinterpret_cast<float4*>(&s_qk_h[1][warp][lane << 2]) = h1;
                *reinterpret_cast<float4*>(&s_qk_h[2][warp][lane << 2]) = h2;
            }
        }
    }

    // V conv1d weights & state (1 channel per thread for threads 0..R*32-1).
    const int n_v_ch = num_householder * HALF_DV;
    const bool is_v_thr = (tid < n_v_ch);
    int v_u = 0, v_d_local = 0, v_c = 0;
    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vh0 = 0.f, vh1 = 0.f, vh2 = 0.f;
    if (is_v_thr) {
        v_u = tid >> 5;
        v_d_local = lane;
        const int v_d = dv_half * HALF_DV + v_d_local;
        v_c = static_cast<int>(q_dim + k_dim) + (h * num_householder + v_u) * DV + v_d;
        const float4 vw = *reinterpret_cast<const float4*>(
            as_global(conv_w + static_cast<size_t>(v_c) * 4ULL));
        vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
        if constexpr (!MULTI_SLOT) {
            const float* vs = conv_cur + static_cast<size_t>(v_c) * 3ULL;
            vh0 = vs[0]; vh1 = vs[1]; vh2 = vs[2];
        }
    }

    const float a_log_h = (tid == 0) ? a_log[h] : 0.0f;
    const float dt_bias_h = (tid == 0 && dt_bias != nullptr) ? dt_bias[h] : 0.0f;

    auto flush_state_to = [&](float* c_dst, float* s_dst) {
        if constexpr (FUSED_QK) {
            if (is_qk_warp && dv_half == 0) {
                const float4 h0 = *reinterpret_cast<const float4*>(&s_qk_h[0][warp][lane << 2]);
                const float4 h1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
                const float4 h2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);
                st_conv_qk_f4(c_dst + static_cast<size_t>(qk_c_base) * 3ULL, h0, h1, h2);
            }
        }
        if (is_v_thr) {
            float* vs = c_dst + static_cast<size_t>(v_c) * 3ULL;
            vs[0] = vh0; vs[1] = vh1; vs[2] = vh2;
        }
        st_ssm_f4(s_dst, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
    };

    auto load_state_from = [&](const float* c_src, const float* s_src) {
        ld_ssm_f4(s_src, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
        if constexpr (FUSED_QK) {
            if (is_qk_warp) {
                float4 h0, h1, h2;
                ld_conv_qk_f4(c_src + static_cast<size_t>(qk_c_base) * 3ULL, h0, h1, h2);
                *reinterpret_cast<float4*>(&s_qk_h[0][warp][lane << 2]) = h0;
                *reinterpret_cast<float4*>(&s_qk_h[1][warp][lane << 2]) = h1;
                *reinterpret_cast<float4*>(&s_qk_h[2][warp][lane << 2]) = h2;
            }
        }
        if (is_v_thr) {
            const float* vs = c_src + static_cast<size_t>(v_c) * 3ULL;
            vh0 = vs[0]; vh1 = vs[1]; vh2 = vs[2];
        }
    };

    // Optional pre-batch snapshot (W65B P0 / V4 ghost).
    if constexpr (!MULTI_SLOT && !HAS_BATCH_DELTA && HAS_HIST) {
        if (d_pre_conv != nullptr && d_pre_ssm != nullptr) {
            flush_state_to(d_pre_conv, d_pre_ssm);
        }
    }

    int prev_slot = -1;
    const bool do_fused_gate =
        FUSED_QK && (z_gate != nullptr) && (gate_sq_tmp != nullptr) && (gate_done_tmp != nullptr);

    // Ensure cur_slot loads finish before m=0 ring_save overwrites cur_slot.
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        int slot_m = -1;
        if constexpr (MULTI_SLOT) {
            slot_m = d_gdp_slot_ids[m];
            if (slot_m != prev_slot) {
                if constexpr (!HAS_BATCH_DELTA) {
                    if (prev_slot >= 0) {
                        flush_state_to(
                            conv_state + static_cast<size_t>(prev_slot) * multi_conv_stride,
                            ssm_state + static_cast<size_t>(prev_slot) * multi_ssm_stride);
                    }
                }
                prev_slot = slot_m;
                if (slot_m >= 0) {
                    load_state_from(
                        conv_state + static_cast<size_t>(slot_m) * multi_conv_stride,
                        ssm_state + static_cast<size_t>(slot_m) * multi_ssm_stride);
                }
            }
            if (slot_m < 0) {
                if (m + 1 < M) __syncthreads();
                continue;
            }
        }

        int draft_idx = -1;
        if constexpr (HAS_BATCH_DELTA) {
            draft_idx = batch_delta.d_row_draft_idx[m];
        }
        const bool emit_draft =
            HAS_BATCH_DELTA && (draft_idx >= 0) && (draft_idx < batch_delta.max_draft_rows);
        const float* qkv_m = qkv_raw + static_cast<size_t>(m) * C;
        const int dst_slot = (cur_slot + m) % ring_slots;

        float* dl_w = nullptr;
        if constexpr (HAS_DELTALOG && !MULTI_SLOT && !HAS_BATCH_DELTA) {
            if (m == 0) {
                dl_w = dl_v4_m0;
            } else if (dl_rows != nullptr && (m - 1) < dl_max_draft_rows) {
                dl_w = dl_rows + static_cast<size_t>(m - 1) * dl_lay.row_elems;
            }
        }

        // A. Q/K prepare (either inline conv1d+SiLU+L2norm or load qk_tmp from PrepareQK)
        if constexpr (FUSED_QK) {
            if (is_qk_warp) {
                const float4 x = *reinterpret_cast<const float4*>(qkv_m + qk_c_base);
                if constexpr (HAS_BATCH_DELTA) {
                    if (emit_draft && dv_half == 0 && batch_delta.qkv_raw != nullptr) {
                        *reinterpret_cast<float4*>(
                            batch_delta.qkv_raw + static_cast<size_t>(draft_idx) * C + qk_c_base) = x;
                    }
                } else if constexpr (HAS_DELTALOG && !MULTI_SLOT) {
                    if (dl_w != nullptr && dv_half == 0) {
                        *reinterpret_cast<float4*>(dl_w + dl_lay.qkv_off + qk_c_base) = x;
                    }
                }

                // Reload conv_w from L0/L1 constant cache inside Step A (0 live VGPR in Step D!).
                const float4* wp = reinterpret_cast<const float4*>(
                    as_global(conv_w + static_cast<size_t>(qk_c_base) * 4ULL));
                const float4 wa = wp[0], wb = wp[1], wc = wp[2], wd = wp[3];
                const float4 h0 = *reinterpret_cast<const float4*>(&s_qk_h[0][warp][lane << 2]);
                const float4 h1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
                const float4 h2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);

                const float4 y = make_float4(
                    silu_safe(fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x)))),
                    silu_safe(fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y)))),
                    silu_safe(fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z)))),
                    silu_safe(fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w)))));

                // Shift qk_h in LDS (0 live VGPR across recurrence!).
                *reinterpret_cast<float4*>(&s_qk_h[0][warp][lane << 2]) = h1;
                *reinterpret_cast<float4*>(&s_qk_h[1][warp][lane << 2]) = h2;
                *reinterpret_cast<float4*>(&s_qk_h[2][warp][lane << 2]) = x;

                // Single-owner (dv_half == 0) Q/K conv_state ring/hist save.
                if (dv_half == 0) {
                    float* qk_sh = nullptr;
                    if constexpr (HAS_HIST) {
                        if (conv_ring_save) {
                            qk_sh = conv_state + static_cast<size_t>(dst_slot) * conv_hist_stride +
                                    static_cast<size_t>(qk_c_base) * 3ULL;
                        } else if (conv_state_hist != nullptr && m < M - 1) {
                            qk_sh = conv_state_hist + static_cast<size_t>(m) * conv_hist_stride +
                                    static_cast<size_t>(qk_c_base) * 3ULL;
                        }
                    } else if (conv_ring_save) {
                        qk_sh = conv_state + static_cast<size_t>(dst_slot) * conv_hist_stride +
                                static_cast<size_t>(qk_c_base) * 3ULL;
                    }
                    if (qk_sh != nullptr) {
                        st_conv_qk_f4(qk_sh, h1, h2, x);
                    }
                }

                float sq = warp_allreduce_sum(
                    fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
                float inv = rsqrtf(sq + 1e-6f);
                if (warp == 0) inv *= INV_SQRT_DK;
                const float4 yn = make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
                float* dst = (warp == 0) ? (s_q + (lane << 2)) : (s_k[warp - 1] + (lane << 2));
                *reinterpret_cast<float4*>(dst) = yn;

                if constexpr (HAS_BATCH_DELTA) {
                    if (emit_draft && dv_half == 0 && warp >= 1) {
                        const size_t kn_off =
                            ((static_cast<size_t>(draft_idx) * H_V + h) * num_householder +
                             (warp - 1)) * DK + (lane << 2);
                        *reinterpret_cast<float4*>(batch_delta.kn + kn_off) = yn;
                    }
                } else if constexpr (HAS_DELTALOG && !MULTI_SLOT) {
                    if (dl_w != nullptr && dv_half == 0 && warp >= 1) {
                        const size_t kn_off =
                            (static_cast<size_t>(h) * num_householder + (warp - 1)) * DK +
                            (lane << 2);
                        *reinterpret_cast<float4*>(dl_w + dl_lay.kn_off + kn_off) = yn;
                    }
                }
            }
        } else {
            // SplitHalfDV: load pre-normalized Q/K from qk_tmp (zero-loop when num_householder <= 7).
            if (warp <= num_householder) {
                const size_t ch =
                    (warp == 0) ? (static_cast<size_t>(h) * DK)
                                : (q_dim + (static_cast<size_t>(h) * num_householder + warp - 1) * DK);
                float* dst = (warp == 0) ? s_q : s_k[warp - 1];
                reinterpret_cast<float4*>(dst)[lane] =
                    reinterpret_cast<const float4*>(qk_tmp + static_cast<size_t>(m) * C + ch)[lane];
            }
            if constexpr (MAX_R == 8) {
                if (num_householder == 8 && warp == 0) {
                    const size_t ch =
                        q_dim + (static_cast<size_t>(h) * num_householder + 7) * DK;
                    reinterpret_cast<float4*>(s_k[7])[lane] =
                        reinterpret_cast<const float4*>(qk_tmp + static_cast<size_t>(m) * C + ch)[lane];
                }
            }
        }

        // B. V conv1d + SiLU + unified conv_state snapshot
        if (is_v_thr) {
            const float x = qkv_m[v_c];
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft && batch_delta.qkv_raw != nullptr) {
                    batch_delta.qkv_raw[static_cast<size_t>(draft_idx) * C + v_c] = x;
                }
            } else if constexpr (HAS_DELTALOG && !MULTI_SLOT) {
                if (dl_w != nullptr) {
                    dl_w[dl_lay.qkv_off + v_c] = x;
                }
            }
            s_v[v_u][v_d_local] =
                silu_safe(fmaf(vw0, vh0, fmaf(vw1, vh1, fmaf(vw2, vh2, vw3 * x))));
            vh0 = vh1; vh1 = vh2; vh2 = x;

            float* v_sh = nullptr;
            if (conv_ring_save) {
                v_sh = conv_state + static_cast<size_t>(dst_slot) * conv_hist_stride +
                       static_cast<size_t>(v_c) * 3ULL;
            } else if constexpr (HAS_HIST) {
                if (conv_state_hist != nullptr && m < M - 1) {
                    v_sh = conv_state_hist + static_cast<size_t>(m) * conv_hist_stride +
                           static_cast<size_t>(v_c) * 3ULL;
                }
            }
            if (v_sh != nullptr) {
                v_sh[0] = vh0; v_sh[1] = vh1; v_sh[2] = vh2;
            }
        }

        // C. Compute decay g_exp & beta[0..R-1]
        if (tid == 0) {
            const float raw = decay_raw[static_cast<size_t>(m) * H_V + h] + dt_bias_h;
            float g = -__expf(a_log_h) * softplus_safe(raw);
            if (has_lower_bound) g = fmaxf(g, lower_bound);
            if (decay_shift != 0.0f) g = fminf(g + decay_shift, 0.0f);
            g = apply_gdp_cder_f32(g, gdp_cder_ratio);
            const float ge_out = __expf(g);
            s_g = ge_out;
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft && dv_half == 0) {
                    batch_delta.g_exp[static_cast<size_t>(draft_idx) * H_V + h] = ge_out;
                }
            } else if constexpr (HAS_DELTALOG && !MULTI_SLOT) {
                if (dl_w != nullptr && dv_half == 0) {
                    dl_w[dl_lay.g_off + h] = ge_out;
                }
            }
        }
        if (tid < num_householder) {
            s_b[tid] = sigmoid_safe(
                beta_raw[(static_cast<size_t>(m) * H_V + h) * num_householder + tid]);
        }
        __syncthreads();

        // D. Decay & Householder-R recurrence (2 DV rows per half-warp)
        const float ge = s_g;
        s0a.x *= ge; s0a.y *= ge; s0a.z *= ge; s0a.w *= ge;
        s0b.x *= ge; s0b.y *= ge; s0b.z *= ge; s0b.w *= ge;
        s1a.x *= ge; s1a.y *= ge; s1a.z *= ge; s1a.w *= ge;
        s1b.x *= ge; s1b.y *= ge; s1b.z *= ge; s1b.w *= ge;

        const int local_r0 = hw;
        const int local_r1 = hw + (HALF_DV / 2);
        auto step_u = [&](int u) {
            const float4 k0 = *reinterpret_cast<const float4*>(&s_k[u][c0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&s_k[u][c0 + 4]);
            const float bu = s_b[u];
            const float v0 = s_v[u][local_r0];
            const float v1 = s_v[u][local_r1];

            float p0 = fmaf(s0a.x, k0.x, fmaf(s0a.y, k0.y, fmaf(s0a.z, k0.z, s0a.w * k0.w))) +
                       fmaf(s0b.x, k1.x, fmaf(s0b.y, k1.y, fmaf(s0b.z, k1.z, s0b.w * k1.w)));
            float p1 = fmaf(s1a.x, k0.x, fmaf(s1a.y, k0.y, fmaf(s1a.z, k0.z, s1a.w * k0.w))) +
                       fmaf(s1b.x, k1.x, fmaf(s1b.y, k1.y, fmaf(s1b.z, k1.z, s1b.w * k1.w)));
            p0 = half_warp_allreduce_sum(p0);
            p1 = half_warp_allreduce_sum(p1);
            const float dv0 = bu * (v0 - p0);
            const float dv1 = bu * (v1 - p1);
            if constexpr (HAS_BATCH_DELTA) {
                if (emit_draft && ln == 0) {
                    float* dv_dst = batch_delta.dv +
                        ((static_cast<size_t>(draft_idx) * H_V + h) * num_householder + u) * DV;
                    dv_dst[r0] = dv0;
                    dv_dst[r1] = dv1;
                }
            } else if constexpr (HAS_DELTALOG && !MULTI_SLOT) {
                if (dl_w != nullptr && ln == 0) {
                    float* dv_dst = dl_w + dl_lay.dv_off +
                        (static_cast<size_t>(h) * num_householder + u) * DV;
                    dv_dst[r0] = dv0;
                    dv_dst[r1] = dv1;
                }
            }
            s0a.x = fmaf(dv0, k0.x, s0a.x); s0a.y = fmaf(dv0, k0.y, s0a.y);
            s0a.z = fmaf(dv0, k0.z, s0a.z); s0a.w = fmaf(dv0, k0.w, s0a.w);
            s0b.x = fmaf(dv0, k1.x, s0b.x); s0b.y = fmaf(dv0, k1.y, s0b.y);
            s0b.z = fmaf(dv0, k1.z, s0b.z); s0b.w = fmaf(dv0, k1.w, s0b.w);
            s1a.x = fmaf(dv1, k0.x, s1a.x); s1a.y = fmaf(dv1, k0.y, s1a.y);
            s1a.z = fmaf(dv1, k0.z, s1a.z); s1a.w = fmaf(dv1, k0.w, s1a.w);
            s1b.x = fmaf(dv1, k1.x, s1b.x); s1b.y = fmaf(dv1, k1.y, s1b.y);
            s1b.z = fmaf(dv1, k1.z, s1b.z); s1b.w = fmaf(dv1, k1.w, s1b.w);
        };
        if constexpr (MAX_R == 3) {
            if (num_householder == 3) {
                step_u(0); step_u(1); step_u(2);
            } else {
                for (int u = 0; u < num_householder; ++u) step_u(u);
            }
        } else {
            for (int u = 0; u < num_householder; ++u) step_u(u);
        }

        const float4 qa = *reinterpret_cast<const float4*>(&s_q[c0]);
        const float4 qb = *reinterpret_cast<const float4*>(&s_q[c0 + 4]);
        float op0 = fmaf(s0a.x, qa.x, fmaf(s0a.y, qa.y, fmaf(s0a.z, qa.z, s0a.w * qa.w))) +
                    fmaf(s0b.x, qb.x, fmaf(s0b.y, qb.y, fmaf(s0b.z, qb.z, s0b.w * qb.w)));
        float op1 = fmaf(s1a.x, qa.x, fmaf(s1a.y, qa.y, fmaf(s1a.z, qa.z, s1a.w * qa.w))) +
                    fmaf(s1b.x, qb.x, fmaf(s1b.y, qb.y, fmaf(s1b.z, qb.z, s1b.w * qb.w)));
        op0 = half_warp_allreduce_sum(op0);
        op1 = half_warp_allreduce_sum(op1);

        // Coalesced float4 output store via s_out[32] (cuts scalar gst -> 1x global_store_b128/4 rows)
        // AND optional spin-free last-CTA z_gate + RMSNorm epilogue in FusedHalfDV48.
        const size_t out_base = (static_cast<size_t>(m) * H_V + h) * DV;
        if (ln == 0) {
            s_out[local_r0] = op0;
            s_out[local_r1] = op1;
        }

        // E. Unified SSM rollback snapshot / m==0 commit
        if constexpr (MULTI_SLOT && HAS_BATCH_DELTA) {
            if (draft_idx < 0) {
                flush_state_to(
                    conv_state + static_cast<size_t>(slot_m) * multi_conv_stride,
                    ssm_state + static_cast<size_t>(slot_m) * multi_ssm_stride);
            }
        } else if constexpr (HAS_DELTALOG && !MULTI_SLOT && !HAS_BATCH_DELTA) {
            if (dl_commit_m0 && m == 0) {
                flush_state_to(conv_cur, ssm_cur);
            }
        }
        float* ssm_sh = nullptr;
        if (ssm_ring_save) {
            ssm_sh = ssm_state + static_cast<size_t>(dst_slot) * ssm_hist_stride;
        } else if constexpr (HAS_HIST) {
            if (ssm_state_hist != nullptr && m < M - 1) {
                ssm_sh = ssm_state_hist + static_cast<size_t>(m) * ssm_hist_stride;
            }
        }
        if (ssm_sh != nullptr) {
            st_ssm_f4(ssm_sh, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
        }

        __syncthreads();

        if constexpr (FUSED_QK) {
            if (do_fused_gate) {
                const size_t half_off = out_base + static_cast<size_t>(dv_half) * HALF_DV;
                float zv = 0.0f;
                if (tid < HALF_DV) {
                    zv = s_out[tid] * silu_safe(z_gate[half_off + tid]);
                    s_out[tid] = zv;
                }
                const float half_sq = (tid < HALF_DV) ? warp_reduce_sum(zv * zv) : 0.0f;
                __syncwarp();
                if (tid < 8) {
                    const float4 z4 = *reinterpret_cast<const float4*>(&s_out[tid << 2]);
                    *reinterpret_cast<float4*>(out_f32 + half_off + (tid << 2)) = z4;
                }
                const size_t gate_slot = static_cast<size_t>(m) * H_V + h;
                if (tid == 0) {
                    gate_sq_tmp[gate_slot * 4ULL + static_cast<size_t>(dv_half)] = half_sq;
                    w81_dev_release_fence();
                    const uint32_t old = w81_dev_fetch_add_acq_rel(&gate_done_tmp[gate_slot * 32ULL], 1u);
                    s_g = (old == 1u) ? 1.0f : 0.0f;
                }
                __syncthreads();
                if (s_g != 0.0f) {
                    if (tid < 16) {
                        w81_dev_acquire_fence();
                        const float sq0 = ld_coh_f32(&gate_sq_tmp[gate_slot * 4ULL + 0ULL]);
                        const float sq1 = ld_coh_f32(&gate_sq_tmp[gate_slot * 4ULL + 1ULL]);
                        if (tid == 0) {
                            w81_dev_store_relaxed(&gate_done_tmp[gate_slot * 32ULL], 0u); // Auto-reset (0 memset!)
                        }
                        const float inv_n = rsqrtf((sq0 + sq1) * (1.0f / static_cast<float>(DV)) + norm_eps);
                        const int d4 = tid << 2;
                        const float4 z4 = ld_coh_f32x4(out_f32 + out_base + d4);
                        const float4 w4 = (o_norm_w != nullptr)
                            ? *reinterpret_cast<const float4*>(
                                  as_global(o_norm_w + static_cast<size_t>(h) * DV + d4))
                            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                        *reinterpret_cast<float4*>(out_f32 + out_base + d4) = make_float4(
                            z4.x * inv_n * w4.x,
                            z4.y * inv_n * w4.y,
                            z4.z * inv_n * w4.z,
                            z4.w * inv_n * w4.w);
                    }
                }
            } else {
                if (tid < 8) {
                    const size_t half_off = out_base + static_cast<size_t>(dv_half) * HALF_DV;
                    *reinterpret_cast<float4*>(out_f32 + half_off + (tid << 2)) =
                        *reinterpret_cast<const float4*>(&s_out[tid << 2]);
                }
            }
        } else {
            if (tid < 8) {
                const size_t half_off = out_base + static_cast<size_t>(dv_half) * HALF_DV;
                *reinterpret_cast<float4*>(out_f32 + half_off + (tid << 2)) =
                    *reinterpret_cast<const float4*>(&s_out[tid << 2]);
            }
        }

        if (m + 1 < M) {
            __syncthreads();
        }
    }

    if constexpr (MULTI_SLOT) {
        if constexpr (!HAS_BATCH_DELTA) {
            if (prev_slot >= 0) {
                flush_state_to(
                    conv_state + static_cast<size_t>(prev_slot) * multi_conv_stride,
                    ssm_state + static_cast<size_t>(prev_slot) * multi_ssm_stride);
            }
        }
    } else {
        if (!conv_ring_save && !dl_commit_m0) {
            if constexpr (FUSED_QK) {
                if (is_qk_warp && dv_half == 0) {
                    const float4 h0 = *reinterpret_cast<const float4*>(&s_qk_h[0][warp][lane << 2]);
                    const float4 h1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
                    const float4 h2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);
                    st_conv_qk_f4(conv_cur + static_cast<size_t>(qk_c_base) * 3ULL, h0, h1, h2);
                }
            }
            if (is_v_thr) {
                float* vs = conv_cur + static_cast<size_t>(v_c) * 3ULL;
                vs[0] = vh0; vs[1] = vh1; vs[2] = vh2;
            }
        }
        if (!ssm_ring_save && !dl_commit_m0) {
            st_ssm_f4(ssm_cur, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
        }
    }
}

// Note: Separate single-slot FusedHalfDV48 signature drops dead qk_tmp / d_gdp_slot_ids /
// batch_delta args (-16 SGPR -> 0/0 spills even with full DeltaLog+hist!).
template <int MAX_R = 3, bool HAS_DELTALOG = true, bool HAS_HIST = true, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(256, 4)
__attribute__((amdgpu_waves_per_eu(12, 16)))
void w81_gdp_decode_fused_h3_halfdv48_kernel(
    const float* qkv_raw,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* __restrict__ ssm_state,
    float* __restrict__ out_f32,
    int M, int H_V, int num_householder,
    float* __restrict__ conv_state_hist,
    size_t conv_hist_stride,
    float* __restrict__ ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* __restrict__ d_ring_slot,
    int ring_slots,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* __restrict__ d_early_stop,
    float* __restrict__ d_pre_conv,
    float* __restrict__ d_pre_ssm,
    float* __restrict__ dl_rows,
    float* __restrict__ dl_v4_m0,
    int dl_max_draft_rows,
    int dl_commit_m0_only,
    float* __restrict__ gate_sq_tmp,
    uint32_t* __restrict__ gate_done_tmp)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;

    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int HALF_DV = 32;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    const int h = static_cast<int>(blockIdx.x) >> 1;
    const int dv_half = static_cast<int>(blockIdx.x) & 1;
    if (h >= H_V) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int ln = tid & 15;
    const int c0 = ln << 3;
    const int r0 = dv_half * HALF_DV + hw;
    const int r1 = r0 + (HALF_DV / 2);

    // Recompute 32-bit strides inside hot sites (saves 6 SGPRs so DeltaLog+hist stays 0/0 spills!).
    const uint32_t q_dim32 = static_cast<uint32_t>(H_V * DK);
    const uint32_t k_dim32 = static_cast<uint32_t>(H_V * num_householder * DK);
    const uint32_t C32 = q_dim32 + k_dim32 + static_cast<uint32_t>(H_V * num_householder * DV);
    const size_t q_dim = q_dim32;
    const size_t k_dim = k_dim32;
    const size_t C = C32;

    const int cur_slot = (d_ring_slot != nullptr && ring_slots > 1) ? (*d_ring_slot % ring_slots) : 0;
    const bool conv_ring_mode = (ring_slots > 1 && conv_hist_stride > 0);
    const bool conv_ring_save = conv_ring_mode && (conv_state_hist == conv_state);
    const bool ssm_ring_mode = (ring_slots > 1 && ssm_hist_stride > 0);
    const bool ssm_ring_save = ssm_ring_mode && (ssm_state_hist == ssm_state);

    float* conv_cur =
        conv_ring_mode ? (conv_state + static_cast<size_t>(cur_slot) * conv_hist_stride) : conv_state;
    float* ssm_cur =
        ssm_ring_mode ? (ssm_state + static_cast<size_t>(cur_slot) * ssm_hist_stride) : ssm_state;

    // Only ~9.1 KB LDS (14% of 64 KB LDS/WGP); qk_h kept in LDS so Q/K history costs 0 VGPR!
    __shared__ alignas(16) float s_q[DK];
    __shared__ alignas(16) float s_k[MAX_R][DK];
    __shared__ alignas(16) float s_v[MAX_R][HALF_DV];
    __shared__ alignas(16) float s_out[HALF_DV];
    __shared__ alignas(16) float s_qk_h[3][MAX_R + 1][DK];
    __shared__ float s_b[MAX_R];
    __shared__ float s_g;

    const size_t ssm_off0 = (static_cast<size_t>(h) * DV + r0) * DK + c0;
    const size_t ssm_off1 = (static_cast<size_t>(h) * DV + r1) * DK + c0;
    float4 s0a, s0b, s1a, s1b;
    ld_ssm_f4<W96_MALL_COLOR_OPT>(ssm_cur, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);

    const bool is_qk_warp = (warp <= num_householder);
    const int qk_c_base = is_qk_warp
        ? ((warp == 0)
               ? (h * DK + (lane << 2))
               : (static_cast<int>(q_dim) + (h * num_householder + (warp - 1)) * DK + (lane << 2)))
        : 0;
    if (is_qk_warp) {
        float4 h0, h1, h2;
        ld_conv_qk_f4_off<W96_MALL_COLOR_OPT>(conv_cur, static_cast<size_t>(qk_c_base) * 3ULL, h0, h1, h2);
        *reinterpret_cast<float4*>(&s_qk_h[0][warp][lane << 2]) = h0;
        *reinterpret_cast<float4*>(&s_qk_h[1][warp][lane << 2]) = h1;
        *reinterpret_cast<float4*>(&s_qk_h[2][warp][lane << 2]) = h2;
    }

    const int n_v_ch = num_householder * HALF_DV;
    const bool is_v_thr = (tid < n_v_ch);
    int v_u = 0, v_d_local = 0, v_c = 0;
    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vh0 = 0.f, vh1 = 0.f, vh2 = 0.f;
    if (is_v_thr) {
        v_u = tid >> 5;
        v_d_local = lane;
        const int v_d = dv_half * HALF_DV + v_d_local;
        v_c = static_cast<int>(q_dim + k_dim) + (h * num_householder + v_u) * DV + v_d;
        const float4 vw = *reinterpret_cast<const float4*>(
            as_global(conv_w + static_cast<size_t>(v_c) * 4ULL));
        vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
        const size_t v_conv_off = static_cast<size_t>(v_c) * 3ULL;
        if constexpr (W96_MALL_COLOR_OPT) {
            vh0 = w96_ld_f32_slc_dlc_off(conv_cur, v_conv_off);
            vh1 = w96_ld_f32_slc_dlc_off(conv_cur, v_conv_off + 1);
            vh2 = w96_ld_f32_slc_dlc_off(conv_cur, v_conv_off + 2);
        } else {
            const float* vs = conv_cur + v_conv_off;
            vh0 = vs[0]; vh1 = vs[1]; vh2 = vs[2];
        }
    }

    const float a_log_h = (tid == 0) ? a_log[h] : 0.0f;
    const float dt_bias_h = (tid == 0 && dt_bias != nullptr) ? dt_bias[h] : 0.0f;

    auto flush_qk_conv_to = [&](float* c_dst) {
        if (is_qk_warp) {
            const float4 h0 = *reinterpret_cast<const float4*>(&s_qk_h[0][warp][lane << 2]);
            const float4 h1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
            const float4 h2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);
            st_conv_qk_f4_off<W96_MALL_COLOR_OPT>(c_dst, static_cast<size_t>(qk_c_base) * 3ULL, h0, h1, h2);
        }
    };

    auto flush_state_to = [&](float* c_dst, float* s_dst, bool write_qk_conv) {
        if (write_qk_conv) {
            flush_qk_conv_to(c_dst);
        }
        if (is_v_thr) {
            const size_t v_conv_off = static_cast<size_t>(v_c) * 3ULL;
            if constexpr (W96_MALL_COLOR_OPT) {
                w96_st_f32_slc_dlc_off(c_dst, v_conv_off, vh0);
                w96_st_f32_slc_dlc_off(c_dst, v_conv_off + 1, vh1);
                w96_st_f32_slc_dlc_off(c_dst, v_conv_off + 2, vh2);
            } else {
                float* vs = c_dst + v_conv_off;
                vs[0] = vh0; vs[1] = vh1; vs[2] = vh2;
            }
        }
        st_ssm_f4<W96_MALL_COLOR_OPT>(s_dst, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
    };

    if constexpr (HAS_HIST) {
        if (d_pre_conv != nullptr && d_pre_ssm != nullptr) {
            // d_pre_conv is disjoint from conv_cur, so dv_half == 0 owns Q/K snapshot safely.
            flush_state_to(d_pre_conv, d_pre_ssm, dv_half == 0);
        }
    }

    const bool dl_commit_m0 = HAS_DELTALOG && (dl_commit_m0_only != 0);
    const bool do_fused_gate =
        (z_gate != nullptr) && (gate_sq_tmp != nullptr) && (gate_done_tmp != nullptr);
    const bool has_done_sync = (gate_done_tmp != nullptr);

    // Ensure cur_slot loads finish locally before any subsequent LDS/global writes.
    // Inter-CTA race on conv_cur[Q/K] (when m==0 ring_save, dl_commit_m0, or final in-place
    // flush overwrites conv_cur) is completely eliminated by deferring the conv_cur[Q/K] write
    // to the 2nd arriving CTA (old == 1u) of gate_done_tmp — 0 spin-wait, 0 deadlock!
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        const float* qkv_m = qkv_raw + static_cast<size_t>(m) * C;
        const int dst_slot = (cur_slot + m) % ring_slots;

        float* dl_w = nullptr;
        uint32_t dl_kn_off = 0, dl_dv_off = 0, dl_g_off = 0, dl_qkv_off = 0;
        if constexpr (HAS_DELTALOG) {
            const GdpDeltaLogLayout dl_lay =
                compute_gdp_deltalog_layout(H_V, DK, DV, num_householder, static_cast<int>(C));
            dl_kn_off = static_cast<uint32_t>(dl_lay.kn_off);
            dl_dv_off = static_cast<uint32_t>(dl_lay.dv_off);
            dl_g_off = static_cast<uint32_t>(dl_lay.g_off);
            dl_qkv_off = static_cast<uint32_t>(dl_lay.qkv_off);
            if (m == 0) {
                dl_w = dl_v4_m0;
            } else if (dl_rows != nullptr && (m - 1) < dl_max_draft_rows) {
                dl_w = dl_rows + static_cast<size_t>(m - 1) * dl_lay.row_elems;
            }
        }

        // A. Q/K conv1d + SiLU + L2-norm in warps 0..R, streaming wp[0..3] one at a time
        //    so conv_w consumes 4 VGPR instead of 16, and 0 VGPR after sched_barrier(0)!
        if (is_qk_warp) {
            const float4 x = *reinterpret_cast<const float4*>(qkv_m + qk_c_base);
            if constexpr (HAS_DELTALOG) {
                if (dl_w != nullptr && dv_half == 0) {
                    *reinterpret_cast<float4*>(dl_w + dl_qkv_off + qk_c_base) = x;
                }
            }
            const float4 h0 = *reinterpret_cast<const float4*>(&s_qk_h[0][warp][lane << 2]);
            const float4 h1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
            const float4 h2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);

            const float4* wp = reinterpret_cast<const float4*>(
                as_global(conv_w + static_cast<size_t>(qk_c_base) * 4ULL));
            float4 y;
            if constexpr (HAS_DELTALOG) {
                // Pair-stream wp[0..1] then wp[2..3]: overlaps 2x float4 loads in flight
                // while staying strictly <= 120 VGPR (110 VGPR -> 12 w/SIMD on <3,true,true>).
                const float4 wa = wp[0];
                const float4 wb = wp[1];
                y.x = silu_safe(fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x))));
                y.y = silu_safe(fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y))));
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                const float4 wc = wp[2];
                const float4 wd = wp[3];
                y.z = silu_safe(fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z))));
                y.w = silu_safe(fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w))));
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            } else {
                // Single-stream wp[0..3]: keeps <3,false,false> <= 96 VGPR (91 VGPR -> 16 w/SIMD!).
                {
                    const float4 wa = wp[0];
                    y.x = silu_safe(fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x))));
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                {
                    const float4 wb = wp[1];
                    y.y = silu_safe(fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y))));
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                {
                    const float4 wc = wp[2];
                    y.z = silu_safe(fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z))));
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                {
                    const float4 wd = wp[3];
                    y.w = silu_safe(fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w))));
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            // Shift qk_h in LDS first so h1/h2/x die immediately after y & LDS write (saves ~12 VGPR!).
            *reinterpret_cast<float4*>(&s_qk_h[0][warp][lane << 2]) = h1;
            *reinterpret_cast<float4*>(&s_qk_h[1][warp][lane << 2]) = h2;
            *reinterpret_cast<float4*>(&s_qk_h[2][warp][lane << 2]) = x;
            __builtin_amdgcn_sched_barrier(0);

            float sq = warp_allreduce_sum(
                fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
            float inv = rsqrtf(sq + 1e-6f);
            if (warp == 0) inv *= INV_SQRT_DK;
            const float4 yn = make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
            float* dst = (warp == 0) ? (s_q + (lane << 2)) : (s_k[warp - 1] + (lane << 2));
            *reinterpret_cast<float4*>(dst) = yn;

            if constexpr (HAS_DELTALOG) {
                if (dl_w != nullptr && dv_half == 0 && warp >= 1) {
                    const size_t kn_off =
                        (static_cast<size_t>(h) * num_householder + (warp - 1)) * DK + (lane << 2);
                    *reinterpret_cast<float4*>(dl_w + dl_kn_off + kn_off) = yn;
                }
            }
            __builtin_amdgcn_sched_barrier(0);

            if (dv_half == 0) {
                float* qk_sh_base = nullptr;
                // Only write non-cur_slot snapshots immediately; m==0 cur_slot (dst_slot==cur_slot)
                // is deferred to the 2nd arriving CTA (old == 1u) so sibling CTA cannot read
                // clobbered init Q/K conv_cur!
                if (conv_ring_save) {
                    if (m > 0) {
                        qk_sh_base = conv_state + static_cast<size_t>(dst_slot) * conv_hist_stride;
                    }
                } else if constexpr (HAS_HIST) {
                    if (conv_state_hist != nullptr && m < M - 1) {
                        qk_sh_base = conv_state_hist + static_cast<size_t>(m) * conv_hist_stride;
                    }
                }
                if (qk_sh_base != nullptr) {
                    const float4 nh0 = *reinterpret_cast<const float4*>(&s_qk_h[0][warp][lane << 2]);
                    const float4 nh1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
                    const float4 nh2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);
                    st_conv_qk_f4_off<W96_MALL_COLOR_OPT>(qk_sh_base, static_cast<size_t>(qk_c_base) * 3ULL, nh0, nh1, nh2);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        // B. V conv1d + SiLU + conv_state snapshot
        if (is_v_thr) {
            const float x = qkv_m[v_c];
            if constexpr (HAS_DELTALOG) {
                if (dl_w != nullptr) {
                    dl_w[dl_qkv_off + v_c] = x;
                }
            }
            s_v[v_u][v_d_local] =
                silu_safe(fmaf(vw0, vh0, fmaf(vw1, vh1, fmaf(vw2, vh2, vw3 * x))));
            vh0 = vh1; vh1 = vh2; vh2 = x;

            float* v_sh_base = nullptr;
            if (conv_ring_save) {
                v_sh_base = conv_state + static_cast<size_t>(dst_slot) * conv_hist_stride;
            } else if constexpr (HAS_HIST) {
                if (conv_state_hist != nullptr && m < M - 1) {
                    v_sh_base = conv_state_hist + static_cast<size_t>(m) * conv_hist_stride;
                }
            }
            if (v_sh_base != nullptr) {
                const size_t v_conv_off = static_cast<size_t>(v_c) * 3ULL;
                if constexpr (W96_MALL_COLOR_OPT) {
                    w96_st_f32_slc_dlc_off(v_sh_base, v_conv_off, vh0);
                    w96_st_f32_slc_dlc_off(v_sh_base, v_conv_off + 1, vh1);
                    w96_st_f32_slc_dlc_off(v_sh_base, v_conv_off + 2, vh2);
                } else {
                    float* v_sh = v_sh_base + v_conv_off;
                    v_sh[0] = vh0; v_sh[1] = vh1; v_sh[2] = vh2;
                }
            }
        }

        // C. Decay & beta
        if (tid == 0) {
            const float raw = decay_raw[static_cast<size_t>(m) * H_V + h] + dt_bias_h;
            float g = -__expf(a_log_h) * softplus_safe(raw);
            if (has_lower_bound) g = fmaxf(g, lower_bound);
            if (decay_shift != 0.0f) g = fminf(g + decay_shift, 0.0f);
            g = apply_gdp_cder_f32(g, gdp_cder_ratio);
            const float ge_out = __expf(g);
            s_g = ge_out;
            if constexpr (HAS_DELTALOG) {
                if (dl_w != nullptr && dv_half == 0) {
                    dl_w[dl_g_off + h] = ge_out;
                }
            }
        }
        if (tid < num_householder) {
            s_b[tid] = sigmoid_safe(
                beta_raw[(static_cast<size_t>(m) * H_V + h) * num_householder + tid]);
        }
        __syncthreads();
        __builtin_amdgcn_sched_barrier(0);

        // D. Householder-R recurrence (keep loop rolled to prevent 3x live k0/k1 overlap -> <= 92 VGPR!)
        const float ge = s_g;
        s0a.x *= ge; s0a.y *= ge; s0a.z *= ge; s0a.w *= ge;
        s0b.x *= ge; s0b.y *= ge; s0b.z *= ge; s0b.w *= ge;
        s1a.x *= ge; s1a.y *= ge; s1a.z *= ge; s1a.w *= ge;
        s1b.x *= ge; s1b.y *= ge; s1b.z *= ge; s1b.w *= ge;

        const int local_r0 = hw;
        const int local_r1 = hw + (HALF_DV / 2);
#pragma unroll 1
        for (int u = 0; u < num_householder; ++u) {
            const float4 k0 = *reinterpret_cast<const float4*>(&s_k[u][c0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&s_k[u][c0 + 4]);
            const float bu = s_b[u];
            const float v0 = s_v[u][local_r0];
            const float v1 = s_v[u][local_r1];

            float p0 = fmaf(s0a.x, k0.x, fmaf(s0a.y, k0.y, fmaf(s0a.z, k0.z, s0a.w * k0.w))) +
                       fmaf(s0b.x, k1.x, fmaf(s0b.y, k1.y, fmaf(s0b.z, k1.z, s0b.w * k1.w)));
            float p1 = fmaf(s1a.x, k0.x, fmaf(s1a.y, k0.y, fmaf(s1a.z, k0.z, s1a.w * k0.w))) +
                       fmaf(s1b.x, k1.x, fmaf(s1b.y, k1.y, fmaf(s1b.z, k1.z, s1b.w * k1.w)));
            p0 = half_warp_allreduce_sum(p0);
            p1 = half_warp_allreduce_sum(p1);
            const float dv0 = bu * (v0 - p0);
            const float dv1 = bu * (v1 - p1);
            if constexpr (HAS_DELTALOG) {
                if (dl_w != nullptr && ln == 0) {
                    float* dv_dst = dl_w + dl_dv_off +
                        (static_cast<size_t>(h) * num_householder + u) * DV;
                    dv_dst[r0] = dv0;
                    dv_dst[r1] = dv1;
                }
            }
            s0a.x = fmaf(dv0, k0.x, s0a.x); s0a.y = fmaf(dv0, k0.y, s0a.y);
            s0a.z = fmaf(dv0, k0.z, s0a.z); s0a.w = fmaf(dv0, k0.w, s0a.w);
            s0b.x = fmaf(dv0, k1.x, s0b.x); s0b.y = fmaf(dv0, k1.y, s0b.y);
            s0b.z = fmaf(dv0, k1.z, s0b.z); s0b.w = fmaf(dv0, k1.w, s0b.w);
            s1a.x = fmaf(dv1, k0.x, s1a.x); s1a.y = fmaf(dv1, k0.y, s1a.y);
            s1a.z = fmaf(dv1, k0.z, s1a.z); s1a.w = fmaf(dv1, k0.w, s1a.w);
            s1b.x = fmaf(dv1, k1.x, s1b.x); s1b.y = fmaf(dv1, k1.y, s1b.y);
            s1b.z = fmaf(dv1, k1.z, s1b.z); s1b.w = fmaf(dv1, k1.w, s1b.w);
        }

        const float4 qa = *reinterpret_cast<const float4*>(&s_q[c0]);
        const float4 qb = *reinterpret_cast<const float4*>(&s_q[c0 + 4]);
        float op0 = fmaf(s0a.x, qa.x, fmaf(s0a.y, qa.y, fmaf(s0a.z, qa.z, s0a.w * qa.w))) +
                    fmaf(s0b.x, qb.x, fmaf(s0b.y, qb.y, fmaf(s0b.z, qb.z, s0b.w * qb.w)));
        float op1 = fmaf(s1a.x, qa.x, fmaf(s1a.y, qa.y, fmaf(s1a.z, qa.z, s1a.w * qa.w))) +
                    fmaf(s1b.x, qb.x, fmaf(s1b.y, qb.y, fmaf(s1b.z, qb.z, s1b.w * qb.w)));
        op0 = half_warp_allreduce_sum(op0);
        op1 = half_warp_allreduce_sum(op1);

        const size_t out_base = (static_cast<size_t>(m) * H_V + h) * DV;
        if (ln == 0) {
            s_out[local_r0] = op0;
            s_out[local_r1] = op1;
        }

        // E. Unified SSM flush / m==0 commit (defer conv_cur[Q/K] overwrite to 2nd CTA below!)
        if constexpr (HAS_DELTALOG) {
            if (dl_commit_m0 && m == 0) {
                flush_state_to(conv_cur, ssm_cur, /*write_qk_conv=*/false);
            }
        }
        float* ssm_sh = nullptr;
        if (ssm_ring_save) {
            ssm_sh = ssm_state + static_cast<size_t>(dst_slot) * ssm_hist_stride;
        } else if constexpr (HAS_HIST) {
            if (ssm_state_hist != nullptr && m < M - 1) {
                ssm_sh = ssm_state_hist + static_cast<size_t>(m) * ssm_hist_stride;
            }
        }
        if (ssm_sh != nullptr) {
            st_ssm_f4<W96_MALL_COLOR_OPT>(ssm_sh, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
        }

        __syncthreads();

        // Check whether this step needs an inter-CTA arrival sync (for z_gate RMSNorm AND/OR
        // race-free deferred overwrite of conv_cur[Q/K]).
        const bool defer_qk_cur_now =
            ((conv_ring_save || dl_commit_m0) && (m == 0)) ||
            ((!conv_ring_save && !dl_commit_m0) && (m == M - 1));
        const bool need_cta_pair = do_fused_gate || (has_done_sync && defer_qk_cur_now);
        const size_t gate_slot = static_cast<size_t>(m) * H_V + h;

        if (do_fused_gate) {
            const size_t half_off = out_base + static_cast<size_t>(dv_half) * HALF_DV;
            float zv = 0.0f;
            if (tid < HALF_DV) {
                zv = s_out[tid] * silu_safe(z_gate[half_off + tid]);
                s_out[tid] = zv;
            }
            const float half_sq = (tid < HALF_DV) ? warp_reduce_sum(zv * zv) : 0.0f;
            __syncwarp();
            if (tid < 8) {
                *reinterpret_cast<float4*>(out_f32 + half_off + (tid << 2)) =
                    *reinterpret_cast<const float4*>(&s_out[tid << 2]);
            }
            if (tid == 0) {
                gate_sq_tmp[gate_slot * 4ULL + static_cast<size_t>(dv_half)] = half_sq;
            }
        } else if (tid < 8) {
            const size_t half_off = out_base + static_cast<size_t>(dv_half) * HALF_DV;
            *reinterpret_cast<float4*>(out_f32 + half_off + (tid << 2)) =
                *reinterpret_cast<const float4*>(&s_out[tid << 2]);
        }

        if (need_cta_pair) {
            // Ensure lanes 1..7's out_f32 float4 stores are sequenced-before lane 0's release fence.
            if (warp == 0) {
                __syncwarp();
            }
            if (tid == 0) {
                w81_dev_release_fence();
                const uint32_t old = w81_dev_fetch_add_acq_rel(&gate_done_tmp[gate_slot * 32ULL], 1u);
                s_g = (old == 1u) ? 1.0f : 0.0f;
            }
            __syncthreads();
            if (s_g != 0.0f) {
                // 2nd arriving CTA: BOTH sibling CTAs have already read init conv_cur[Q/K]!
                if (defer_qk_cur_now) {
                    flush_qk_conv_to(conv_cur);
                }
                if (tid == 0) {
                    w81_dev_store_relaxed(&gate_done_tmp[gate_slot * 32ULL], 0u);
                }
                if (do_fused_gate && tid < 16) {
                    // No redundant 2nd acquire fence: fetch_add_acq_rel + s_barrier already ran,
                    // and ld_coh_* emits slc dlc (GL2 direct) for sibling half & gate_sq_tmp.
                    const float sq0 = ld_coh_f32(&gate_sq_tmp[gate_slot * 4ULL + 0ULL]);
                    const float sq1 = ld_coh_f32(&gate_sq_tmp[gate_slot * 4ULL + 1ULL]);
                    const float inv_n =
                        rsqrtf((sq0 + sq1) * (1.0f / static_cast<float>(DV)) + norm_eps);
                    const int d4 = tid << 2;
                    const int my_half = tid >> 3;
                    // Reuse owning half directly from LDS s_out[0..31] (cuts slc dlc reads by 50%!).
                    const float4 z4 = (my_half == dv_half)
                        ? *reinterpret_cast<const float4*>(&s_out[(tid & 7) << 2])
                        : ld_coh_f32x4(out_f32 + out_base + d4);
                    const float4 w4 = (o_norm_w != nullptr)
                        ? *reinterpret_cast<const float4*>(
                              as_global(o_norm_w + static_cast<size_t>(h) * DV + d4))
                        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                    *reinterpret_cast<float4*>(out_f32 + out_base + d4) = make_float4(
                        z4.x * inv_n * w4.x,
                        z4.y * inv_n * w4.y,
                        z4.z * inv_n * w4.z,
                        z4.w * inv_n * w4.w);
                }
            }
        }

        if (m + 1 < M) {
            __syncthreads();
        }
    }

    if (!conv_ring_save && !dl_commit_m0) {
        // conv_cur[Q/K] was already flushed race-free by the 2nd CTA at m == M - 1!
        if (is_v_thr) {
            const size_t v_conv_off = static_cast<size_t>(v_c) * 3ULL;
            if constexpr (W96_MALL_COLOR_OPT) {
                w96_st_f32_slc_dlc_off(conv_cur, v_conv_off, vh0);
                w96_st_f32_slc_dlc_off(conv_cur, v_conv_off + 1, vh1);
                w96_st_f32_slc_dlc_off(conv_cur, v_conv_off + 2, vh2);
            } else {
                float* vs = conv_cur + v_conv_off;
                vs[0] = vh0; vs[1] = vh1; vs[2] = vh2;
            }
        }
    }
    if (!ssm_ring_save && !dl_commit_m0) {
        st_ssm_f4<W96_MALL_COLOR_OPT>(ssm_cur, ssm_off0, ssm_off1, s0a, s0b, s1a, s1b);
    }
}

// ===========================================================================
// 2. Fused Router Top-K + MoE Group Plan (+ optional WHT-128 PreRot overlap)
//    ONE 1-CTA / 4-warp (128t) kernel for M = 1..8, E <= 512, top_k <= 16 (M*top_k <= 128).
//    Eliminates 28 launches & 28 barriers/round and 100% of intermediate topk_ids roundtrip.
// ===========================================================================
template <bool KDOWN, bool VEC4, bool USE_SOFTMAX, bool FUSE_PREROT>
__global__ __launch_bounds__(128, 4)
void w81_router_topk_and_moe_plan_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    Exl3GroupPlanDev* __restrict__ plan,
    int M,
    int num_experts,
    int top_k,
    int max_group_m,
    const int32_t* __restrict__ d_early_stop,
    float topk_tau,
    int topk_min_k,
    float topk_tau_draft,
    int topk_min_k_draft,
    bool topk_renorm_full,
    // Only read when FUSE_PREROT == true (pass nullptr, nullptr, nullptr, 0 otherwise):
    const float* __restrict__ x_f32,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ x_rot_pairs,
    int L,
    uint32_t root_row_mask = 1u)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;                     // 0..31

    constexpr int kFusedMaxPairs = 256;
    const int eff_k = (top_k < num_experts) ? top_k : num_experts;
    const int total_pairs = M * top_k;
    const int safe_pairs = (total_pairs < kFusedMaxPairs) ? total_pairs : kFusedMaxPairs;

    // LDS working set (<= 11.0 KiB total; 17% of 64 KiB LDS/WGP, covers M=16 * top_k=10 = 160 <= 256):
    __shared__ alignas(16) int32_t s_ids[kFusedMaxPairs];
    __shared__ alignas(16) int32_t s_uniq_e[kFusedMaxPairs];
    __shared__ alignas(16) int32_t s_uniq_cnt[kFusedMaxPairs];
    __shared__ alignas(16) int32_t s_uniq_pairs[kFusedMaxPairs][EXL3_GRP_MAX_M];
    __shared__ int32_t s_num_u;

    // -----------------------------------------------------------------------
    // Stage 1: Parallel top-K selection across 4 warps (1 token/warp for M<=4,
    // 2 tokens/warp for M=5..8). Zero global intermediate readback.
    // -----------------------------------------------------------------------
    auto e_at = [lane](int j) noexcept -> int {
        return VEC4 ? ((j >> 2) * 128 + (lane << 2) + (j & 3)) : (lane + j * 32);
    };

    for (int m = warp; m < M; m += 4) {
        const float* row =
            router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);

        float sc[16];
        uint32_t sel_key[16];

        if constexpr (USE_SOFTMAX) {
            float lraw[16];
            float bval[16];
            float lmax = -FLT_MAX;
            if constexpr (VEC4) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int base_e = g * 128 + (lane << 2);
                    const float4 lv = *reinterpret_cast<const float4*>(row + base_e);
                    const float4 bv = router_biases
                        ? *reinterpret_cast<const float4*>(router_biases + base_e)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float larr[4] = {lv.x, lv.y, lv.z, lv.w};
                    const float barr[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int j = g * 4 + c;
                        const float v = bias_on_logits ? (larr[c] + barr[c]) : larr[c];
                        lraw[j] = v;
                        bval[j] = barr[c];
                        lmax = fmaxf(lmax, v);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int e = lane + j * 32;
                    if (e < num_experts) {
                        const float b = router_biases ? router_biases[e] : 0.0f;
                        const float v = bias_on_logits ? (row[e] + b) : row[e];
                        lraw[j] = v;
                        bval[j] = b;
                        lmax = fmaxf(lmax, v);
                    } else {
                        lraw[j] = -FLT_MAX;
                        bval[j] = 0.0f;
                    }
                }
            }
            const float gmax = warp_allreduce_max(lmax);
            float lsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = e_at(j);
                if (e < num_experts) {
                    const float ex = __expf(lraw[j] - gmax);
                    sc[j] = ex;
                    lsum += ex;
                } else {
                    sc[j] = 0.0f;
                }
            }
            const float gsum = warp_allreduce_sum(lsum);
            const float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = e_at(j);
                if (e < num_experts) {
                    const float s = sc[j] * inv_sum;
                    sc[j] = s;
                    sel_key[j] = router_float_order_key(bias_on_logits ? s : (s + bval[j]));
                } else {
                    sc[j] = 0.0f;
                    sel_key[j] = 0u;
                }
            }
        } else if constexpr (VEC4) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int base_e = g * 128 + (lane << 2);
                const float4 lv = *reinterpret_cast<const float4*>(row + base_e);
                const float4 bv = router_biases
                    ? *reinterpret_cast<const float4*>(router_biases + base_e)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float larr[4] = {lv.x, lv.y, lv.z, lv.w};
                const float barr[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int j = g * 4 + c;
                    if (bias_on_logits) {
                        const float s = sigmoid_safe(larr[c] + barr[c]);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s);
                    } else {
                        const float s = sigmoid_safe(larr[c]);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s + barr[c]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + j * 32;
                if (e < num_experts) {
                    const float b = router_biases ? router_biases[e] : 0.0f;
                    if (bias_on_logits) {
                        const float s = sigmoid_safe(row[e] + b);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s);
                    } else {
                        const float s = sigmoid_safe(row[e]);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s + b);
                    }
                } else {
                    sc[j] = 0.0f;
                    sel_key[j] = 0u;
                }
            }
        }

        // 2-group-of-8 lane-local tournament cache (halves refill scan 16->8 while saving
        // ~10 VGPR vs 4-group-of-4 so the entire fused kernel fits <= 92 VGPR = 16 w/SIMD!).
        uint64_t gpack[2];
        float gsc[2];
        uint32_t gidx_packed = 0u;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint64_t np = 0ULL;
            float ns = 0.0f;
            int nj = -1;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int j = g * 8 + c;
                const uint32_t kj = sel_key[j];
                if (kj != 0u) {
                    const uint32_t inv_e = 0xFFFFFFFFu - static_cast<uint32_t>(e_at(j));
                    const uint64_t pj = (static_cast<uint64_t>(kj) << 32) | inv_e;
                    if (pj > np) {
                        np = pj;
                        ns = sc[j];
                        nj = j;
                    }
                }
            }
            gpack[g] = np;
            gsc[g] = ns;
            gidx_packed |= (static_cast<uint32_t>(nj & 0xFF) << (g * 8));
        }

        int bg = (gpack[1] > gpack[0]) ? 1 : 0;
        uint64_t lpack = gpack[bg];
        float lbs = gsc[bg];

        int32_t my_e = 0;
        float my_s = 0.0f;
        float sum_sel_w = 0.0f;

        for (int k = 0; k < eff_k; ++k) {
            uint32_t b_hi = static_cast<uint32_t>(lpack >> 32);
            uint32_t b_lo = static_cast<uint32_t>(lpack);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t o_hi = shfl_xor_sync_w32(b_hi, off);
                const uint32_t o_lo = shfl_xor_sync_w32(b_lo, off);
                if (o_hi > b_hi || (o_hi == b_hi && o_lo > b_lo)) {
                    b_hi = o_hi;
                    b_lo = o_lo;
                }
            }
            const uint64_t best_pack = (static_cast<uint64_t>(b_hi) << 32) | b_lo;
            const int win_lane = (best_pack != 0ULL)
                ? (__ffs(static_cast<int>(warp_ballot32(lpack == best_pack))) - 1)
                : -1;
            const float bs = (win_lane >= 0) ? shfl_sync_w32(lbs, win_lane) : 0.0f;
            const int32_t be = (win_lane >= 0)
                ? static_cast<int32_t>(0xFFFFFFFFu - b_lo)
                : num_experts;
            if (lane == k) {
                my_e = be;
                my_s = bs;
            }
            sum_sel_w += bs;
            if (k + 1 < eff_k && lane == win_lane) {
                const int lbj = static_cast<int>((gidx_packed >> (bg * 8)) & 0xFFu);
                const int base_j = bg * 8;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int j = base_j + c;
                    if (j == lbj) sel_key[j] = 0u;
                }
                uint64_t np = 0ULL;
                float ns = 0.0f;
                int nj = 0xFF;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int j = base_j + c;
                    const uint32_t kj = sel_key[j];
                    if (kj != 0u) {
                        const uint32_t inv_e = 0xFFFFFFFFu - static_cast<uint32_t>(e_at(j));
                        const uint64_t pj = (static_cast<uint64_t>(kj) << 32) | inv_e;
                        if (pj > np) {
                            np = pj;
                            ns = sc[j];
                            nj = j;
                        }
                    }
                }
                gpack[bg] = np;
                gsc[bg] = ns;
                const uint32_t clear_mask = ~(0xFFu << (bg * 8));
                gidx_packed = (gidx_packed & clear_mask) |
                              (static_cast<uint32_t>(nj & 0xFF) << (bg * 8));
                bg = (gpack[1] > gpack[0]) ? 1 : 0;
                lpack = gpack[bg];
                lbs = gsc[bg];
            }
        }

        int32_t out_e = 0;
        float out_w = 0.0f;
        bool kdown_applied = false;

        if constexpr (KDOWN) {
            const bool is_draft_row = (m < 32 ? (((root_row_mask >> m) & 1u) == 0u) : true) && (topk_tau_draft < 0.9999f);
            const float eff_tau = is_draft_row ? topk_tau_draft : topk_tau;
            const int eff_min_k = is_draft_row ? topk_min_k_draft : topk_min_k;
            if (eff_tau < 0.9999f) {
                kdown_applied = true;
                int rank = (lane < eff_k) ? 0 : -1;
                for (int i = 0; i < eff_k; ++i) {
                    const float oi = shfl_sync_w32(my_s, i);
                    const int32_t oe = shfl_sync_w32(my_e, i);
                    if (lane < eff_k &&
                        (oi > my_s ||
                         (oi == my_s && (oe < my_e || (oe == my_e && i < lane))))) {
                        ++rank;
                    }
                }
                float ord_s = 0.0f;
                int32_t ord_e = -1;
                for (int i = 0; i < eff_k; ++i) {
                    const float ws = shfl_sync_w32(my_s, i);
                    const int32_t we = shfl_sync_w32(my_e, i);
                    const int rk = shfl_sync_w32(rank, i);
                    if (lane == rk) {
                        ord_s = ws;
                        ord_e = we;
                    }
                }
                float sum_w_seq = 0.0f;
                for (int r = 0; r < eff_k; ++r) {
                    sum_w_seq += shfl_sync_w32(ord_s, r);
                }
                const int min_k = (eff_min_k < 1) ? 1 : ((eff_min_k > eff_k) ? eff_k : eff_min_k);
                int k_keep = eff_k;
                float kept_sum = sum_w_seq;
                if (sum_w_seq > 0.0f) {
                    float cum = 0.0f;
                    for (int r = 0; r < eff_k; ++r) {
                        cum += shfl_sync_w32(ord_s, r);
                        if (r + 1 >= min_k && (cum / sum_w_seq) >= eff_tau) {
                            k_keep = r + 1;
                            kept_sum = cum;
                            break;
                        }
                    }
                }
                const float renorm_den = topk_renorm_full ? sum_w_seq : kept_sum;
                const float norm = routed_scale / fmaxf(renorm_den, 1e-20f);
                if (lane < k_keep) {
                    out_e = ord_e;
                    out_w = ord_s * norm;
                } else {
                    out_e = -1;
                    out_w = 0.0f;
                }
            }
        }
        if (!kdown_applied) {
            const float norm = routed_scale / fmaxf(sum_sel_w, 1e-20f);
            if (lane < eff_k) {
                out_e = my_e;
                out_w = my_s * norm;
            } else {
                out_e = 0;
                out_w = 0.0f;
            }
        }

        if (lane < top_k) {
            const int pidx = m * top_k + lane;
            if (pidx < kFusedMaxPairs) s_ids[pidx] = out_e;
            topk_ids[pidx] = out_e;
            topk_weights[pidx] = out_w;
        }
    }

    __syncthreads();

    // -----------------------------------------------------------------------
    // Stage 2: Warp 0 builds exact Exl3GroupPlanDev in LDS (0 global reads of
    // topk_ids, 0 scattered global stores inside loop!).
    // When FUSE_PREROT==true, Warps 1..3 simultaneously pre-rotate (pair, 128-col)
    // chunks via WHT-128 directly from s_ids[] in LDS!
    // -----------------------------------------------------------------------
    if (warp == 0) {
        const uint32_t lower = (1u << lane) - 1u;
        const int c_hi = (max_group_m < EXL3_GRP_MAX_M) ? max_group_m : EXL3_GRP_MAX_M;
        int num_u = 0;
        int n1 = 0, nm = 0, ns = 0;

        if (safe_pairs <= 128) {
            int32_t my_e0 = -1, my_e1 = -1, my_e2 = -1, my_e3 = -1;
            int32_t my_c0 = 0, my_c1 = 0, my_c2 = 0, my_c3 = 0;
            int32_t my_p0 = -1, my_p1 = -1, my_p2 = -1, my_p3 = -1;

            if (safe_pairs <= 64) {
                for (int p = 0; p < safe_pairs; ++p) {
                    const int e = s_ids[p];
                    if (e < 0 || e >= num_experts) continue;

                    int found_u = -1;
                    const uint32_t m0 = warp_ballot32(my_e0 == e && my_c0 < max_group_m);
                    if (m0 != 0u) {
                        const int l = __ffs(static_cast<int>(m0)) - 1;
                        found_u = l;
                        if (lane == l) {
                            s_uniq_pairs[found_u][my_c0] = p;
                            ++my_c0;
                        }
                    } else if (num_u > 32) {
                        const uint32_t m1 = warp_ballot32(my_e1 == e && my_c1 < max_group_m);
                        if (m1 != 0u) {
                            const int l = __ffs(static_cast<int>(m1)) - 1;
                            found_u = 32 + l;
                            if (lane == l) {
                                s_uniq_pairs[found_u][my_c1] = p;
                                ++my_c1;
                            }
                        }
                    }

                    if (found_u < 0 && num_u < kFusedMaxPairs) {
                        const int l = num_u & 31;
                        if (lane == l) {
                            if (num_u < 32) { my_e0 = e; my_c0 = 1; my_p0 = p; }
                            else            { my_e1 = e; my_c1 = 1; my_p1 = p; }
                            s_uniq_pairs[num_u][0] = p;
                        }
                        ++num_u;
                    }
                }
            } else {
                for (int p = 0; p < safe_pairs; ++p) {
                    const int e = s_ids[p];
                    if (e < 0 || e >= num_experts) continue;

                    int found_u = -1;
                    const uint32_t m0 = warp_ballot32(my_e0 == e && my_c0 < max_group_m);
                    if (m0 != 0u) {
                        const int l = __ffs(static_cast<int>(m0)) - 1;
                        found_u = l;
                        if (lane == l) {
                            s_uniq_pairs[found_u][my_c0] = p;
                            ++my_c0;
                        }
                    } else if (num_u > 32) {
                        const uint32_t m1 = warp_ballot32(my_e1 == e && my_c1 < max_group_m);
                        if (m1 != 0u) {
                            const int l = __ffs(static_cast<int>(m1)) - 1;
                            found_u = 32 + l;
                            if (lane == l) {
                                s_uniq_pairs[found_u][my_c1] = p;
                                ++my_c1;
                            }
                        } else if (num_u > 64) {
                            const uint32_t m2 = warp_ballot32(my_e2 == e && my_c2 < max_group_m);
                            if (m2 != 0u) {
                                const int l = __ffs(static_cast<int>(m2)) - 1;
                                found_u = 64 + l;
                                if (lane == l) {
                                    s_uniq_pairs[found_u][my_c2] = p;
                                    ++my_c2;
                                }
                            } else if (num_u > 96) {
                                const uint32_t m3 = warp_ballot32(my_e3 == e && my_c3 < max_group_m);
                                if (m3 != 0u) {
                                    const int l = __ffs(static_cast<int>(m3)) - 1;
                                    found_u = 96 + l;
                                    if (lane == l) {
                                        s_uniq_pairs[found_u][my_c3] = p;
                                        ++my_c3;
                                    }
                                }
                            }
                        }
                    }

                    if (found_u < 0 && num_u < kFusedMaxPairs) {
                        const int bank = num_u >> 5;
                        const int l = num_u & 31;
                        if (lane == l) {
                            if (bank == 0)      { my_e0 = e; my_c0 = 1; my_p0 = p; }
                            else if (bank == 1) { my_e1 = e; my_c1 = 1; my_p1 = p; }
                            else if (bank == 2) { my_e2 = e; my_c2 = 1; my_p2 = p; }
                            else                { my_e3 = e; my_c3 = 1; my_p3 = p; }
                            s_uniq_pairs[num_u][0] = p;
                        }
                        ++num_u;
                    }
                }
            }

            // Flush uniq_e / uniq_cnt to LDS for 4-warp coalesced copy, and emit buckets directly.
            if (lane < num_u) {
                s_uniq_e[lane] = my_e0;
                s_uniq_cnt[lane] = my_c0;
            }
            if (32 + lane < num_u) {
                s_uniq_e[32 + lane] = my_e1;
                s_uniq_cnt[32 + lane] = my_c1;
            }
            if (safe_pairs > 64) {
                if (64 + lane < num_u) {
                    s_uniq_e[64 + lane] = my_e2;
                    s_uniq_cnt[64 + lane] = my_c2;
                }
                if (96 + lane < num_u) {
                    s_uniq_e[96 + lane] = my_e3;
                    s_uniq_cnt[96 + lane] = my_c3;
                }
            }

            auto emit_u1 = [&](int base_u, int32_t my_e, int32_t my_c, int32_t my_p) {
                const int u = base_u + lane;
                const bool valid = (u < num_u);
                const uint32_t m1 = warp_ballot32(valid && my_c == 1);
                if (valid && my_c == 1) {
                    const int o1 = n1 + __popc(m1 & lower);
                    plan->uniq1_e[o1] = my_e;
                    plan->uniq1_pair[o1] = my_p;
                }
                n1 += __popc(m1);
            };
            emit_u1(0, my_e0, my_c0, my_p0);
            if (num_u > 32) emit_u1(32, my_e1, my_c1, my_p1);
            if (safe_pairs > 64) {
                if (num_u > 64) emit_u1(64, my_e2, my_c2, my_p2);
                if (num_u > 96) emit_u1(96, my_e3, my_c3, my_p3);
            }

            for (int c = c_hi; c >= 1; --c) {
                auto emit_c = [&](int base_u, int32_t my_c) {
                    const int u = base_u + lane;
                    const bool valid = (u < num_u);
                    const uint32_t mc = warp_ballot32(valid && my_c == c);
                    if (valid && my_c == c) {
                        const int rank = __popc(mc & lower);
                        plan->uniq_sorted_idx[ns + rank] = u;
                        if (c >= 2 && (nm + rank) < (EXL3_GRP_MAX_PAIRS / 2)) {
                            plan->uniq_m_idx[nm + rank] = u;
                        }
                    }
                    const int pop = __popc(mc);
                    ns += pop;
                    if (c >= 2) nm += pop;
                };
                emit_c(0, my_c0);
                if (num_u > 32) emit_c(32, my_c1);
                if (safe_pairs > 64) {
                    if (num_u > 64) emit_c(64, my_c2);
                    if (num_u > 96) emit_c(96, my_c3);
                }
            }
        } else {
            // Wave-126A (N48 Limit B): safe_pairs in (128, 256] (e.g. B=4 K=3 M=16 * top_k=10 = 160).
            // LDS-backed warp-ballot grouping keeps 0 extra VGPRs (0/0 spills on gfx1100).
            for (int p = 0; p < safe_pairs; ++p) {
                const int e = s_ids[p];
                if (e < 0 || e >= num_experts) continue;

                int found_u = -1;
                for (int base_u = 0; base_u < num_u; base_u += 32) {
                    const int u = base_u + lane;
                    const bool hit = (u < num_u) && (s_uniq_e[u] == e) && (s_uniq_cnt[u] < max_group_m);
                    const uint32_t mb = warp_ballot32(hit);
                    if (mb != 0u) {
                        const int l = __ffs(static_cast<int>(mb)) - 1;
                        found_u = base_u + l;
                        if (lane == l) {
                            const int c = s_uniq_cnt[found_u];
                            s_uniq_pairs[found_u][c] = p;
                            s_uniq_cnt[found_u] = c + 1;
                        }
                        break;
                    }
                }
                if (found_u < 0 && num_u < kFusedMaxPairs) {
                    if (lane == 0) {
                        s_uniq_e[num_u] = e;
                        s_uniq_cnt[num_u] = 1;
                        s_uniq_pairs[num_u][0] = p;
                    }
                    ++num_u;
                }
                __syncwarp();
            }

            for (int base_u = 0; base_u < num_u; base_u += 32) {
                const int u = base_u + lane;
                const bool valid = (u < num_u);
                const int32_t uc = valid ? s_uniq_cnt[u] : 0;
                const uint32_t m1 = warp_ballot32(valid && uc == 1);
                if (valid && uc == 1) {
                    const int o1 = n1 + __popc(m1 & lower);
                    plan->uniq1_e[o1] = s_uniq_e[u];
                    plan->uniq1_pair[o1] = s_uniq_pairs[u][0];
                }
                n1 += __popc(m1);
            }

            for (int c = c_hi; c >= 1; --c) {
                for (int base_u = 0; base_u < num_u; base_u += 32) {
                    const int u = base_u + lane;
                    const bool valid = (u < num_u);
                    const int32_t uc = valid ? s_uniq_cnt[u] : 0;
                    const uint32_t mc = warp_ballot32(valid && uc == c);
                    if (valid && uc == c) {
                        const int rank = __popc(mc & lower);
                        plan->uniq_sorted_idx[ns + rank] = u;
                        if (c >= 2 && (nm + rank) < (EXL3_GRP_MAX_PAIRS / 2)) {
                            plan->uniq_m_idx[nm + rank] = u;
                        }
                    }
                    const int pop = __popc(mc);
                    ns += pop;
                    if (c >= 2) nm += pop;
                }
            }
        }

        if (lane == 0) {
            plan->num_uniq = num_u;
            plan->num_uniq1 = n1;
            plan->num_uniq_m = nm;
            s_num_u = num_u;
        }
        if constexpr (FUSE_PREROT) {
            for (int u = lane; u < num_u; u += 32) {
                plan->uniq_e[u] = s_uniq_e[u];
                plan->uniq_cnt[u] = s_uniq_cnt[u];
            }
            const int n_i4 = num_u * 2;
            const int4* src_i4 = reinterpret_cast<const int4*>(s_uniq_pairs);
            int4* dst_i4 = reinterpret_cast<int4*>(plan->uniq_pairs);
            for (int i = lane; i < n_i4; i += 32) {
                dst_i4[i] = src_i4[i];
            }
        }
    }

    if constexpr (FUSE_PREROT) {
        // Warps 1..3 run WHT-128 pre-rotation IN PARALLEL with Warp 0 building plan!
        if (warp >= 1 && x_f32 != nullptr && experts != nullptr && x_rot_pairs != nullptr && L > 0) {
            const int k_blks = L >> 7;
            const int total_blks = safe_pairs * k_blks;
            for (int idx = warp - 1; idx < total_blks; idx += 3) {
                const int pair = idx / k_blks;
                const int kb = idx - pair * k_blks;
                const int e = s_ids[pair];
                if (e < 0 || e >= num_experts) continue;
                const Exl3MoeExpertDev& ex = experts[e];
                if (ex.w1_trellis == nullptr || ex.w1_suh == nullptr) continue;

                const int tok = pair / top_k;
                const int col = (kb << 7) + (lane << 2);
                const float4 xf = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
                const uint2 sv = *reinterpret_cast<const uint2*>(as_global(ex.w1_suh + col));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

                float v0 = xf.x * __low2float(s0);
                float v1 = xf.y * __high2float(s0);
                float v2 = xf.z * __low2float(s1);
                float v3 = xf.w * __high2float(s1);
                wht128_warp_f32(v0, v1, v2, v3, lane);

                uint2 ov;
                const half2 o0 = __floats2half2_rn(v0, v1);
                const half2 o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(
                    x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L) + col) = ov;
            }
        }
    } else {
        // 4-warp coalesced flush of uniq_e, uniq_cnt, and int4 uniq_pairs (100% coalesced,
        // reads s_num_u from LDS with zero global readback!).
        __syncthreads();
        const int num_u = s_num_u;
        for (int u = tid; u < num_u; u += 128) {
            plan->uniq_e[u] = s_uniq_e[u];
            plan->uniq_cnt[u] = s_uniq_cnt[u];
        }
        const int n_i4 = num_u * 2; // 2 int4s = 8 int32s per unique expert row
        const int4* src_i4 = reinterpret_cast<const int4*>(s_uniq_pairs);
        int4* dst_i4 = reinterpret_cast<int4*>(plan->uniq_pairs);
        for (int i = tid; i < n_i4; i += 128) {
            dst_i4[i] = src_i4[i];
        }
    }
}


// ---------------------------------------------------------------------------
// Production Host Launchers
// ---------------------------------------------------------------------------
void launch_w81_gdp_h3_split_halfdv(
    const float* qkv_raw,
    float* qkv_tmp,
    const float* conv_w,
    float* conv_state,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state,
    float* out_f32,
    int M,
    int H_V,
    int R,
    float* conv_state_hist,
    size_t conv_hist_stride,
    float* ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* d_early_stop,
    float* d_pre_conv_out,
    float* d_pre_ssm_out,
    float* dl_rows,
    float* dl_v4_m0,
    int dl_max_draft_rows,
    int dl_commit_m0_only,
    cudaStream_t stream)
{
    if (M <= 0 || H_V <= 0 || R <= 0 || R > 3) return;
    const bool has_dl_or_hist =
        (dl_rows != nullptr || dl_v4_m0 != nullptr || dl_commit_m0_only != 0 ||
         d_pre_conv_out != nullptr || d_pre_ssm_out != nullptr ||
         conv_state_hist != nullptr || ssm_state_hist != nullptr);
    const BatchGdpDeltaOut empty_delta{};
    if (!has_dl_or_hist) {
        w81_gdp_decode_fused_h3_halfdv_kernel<false, false, W81H3Mode::SplitHalfDV, 3, false, false>
            <<<2 * H_V, 256, 0, stream>>>(
                qkv_raw, qkv_tmp, conv_w, conv_state,
                decay_raw, beta_raw, a_log, dt_bias,
                has_lower_bound, lower_bound, decay_shift,
                ssm_state, out_f32, M, H_V, R,
                conv_state_hist, conv_hist_stride, ssm_state_hist, ssm_hist_stride,
                d_ring_slot, ring_slots, z_gate, o_norm_w, norm_eps, gdp_cder_ratio,
                nullptr, empty_delta, d_early_stop,
                d_pre_conv_out, d_pre_ssm_out, dl_rows, dl_v4_m0,
                dl_max_draft_rows, dl_commit_m0_only, nullptr, nullptr);
    } else {
        w81_gdp_decode_fused_h3_halfdv_kernel<false, false, W81H3Mode::SplitHalfDV, 3, true, true>
            <<<2 * H_V, 256, 0, stream>>>(
                qkv_raw, qkv_tmp, conv_w, conv_state,
                decay_raw, beta_raw, a_log, dt_bias,
                has_lower_bound, lower_bound, decay_shift,
                ssm_state, out_f32, M, H_V, R,
                conv_state_hist, conv_hist_stride, ssm_state_hist, ssm_hist_stride,
                d_ring_slot, ring_slots, z_gate, o_norm_w, norm_eps, gdp_cder_ratio,
                nullptr, empty_delta, d_early_stop,
                d_pre_conv_out, d_pre_ssm_out, dl_rows, dl_v4_m0,
                dl_max_draft_rows, dl_commit_m0_only, nullptr, nullptr);
    }
}

void launch_w81_gdp_h3_fused_halfdv48(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state,
    float* out_f32,
    int M,
    int H_V,
    int R,
    float* conv_state_hist,
    size_t conv_hist_stride,
    float* ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* d_early_stop,
    float* d_pre_conv_out,
    float* d_pre_ssm_out,
    float* dl_rows,
    float* dl_v4_m0,
    int dl_max_draft_rows,
    int dl_commit_m0_only,
    float* gate_sq_tmp,
    uint32_t* gate_done_tmp,
    cudaStream_t stream)
{
    if (M <= 0 || M > kGdpGateMaxM || H_V <= 0 || R <= 0 || R > 3 ||
        gate_sq_tmp == nullptr || gate_done_tmp == nullptr) return;
    const bool has_dl_or_hist =
        (dl_rows != nullptr || dl_v4_m0 != nullptr || dl_commit_m0_only != 0 ||
         d_pre_conv_out != nullptr || d_pre_ssm_out != nullptr ||
         conv_state_hist != nullptr || ssm_state_hist != nullptr);
    const bool w96_mall = w96_mall_color_opt_enabled();
    auto launch_f48 = [&]<bool DL, bool HIST, bool MALL>() {
        w81_gdp_decode_fused_h3_halfdv48_kernel<3, DL, HIST, MALL><<<2 * H_V, 256, 0, stream>>>(
            qkv_raw, conv_w, conv_state,
            decay_raw, beta_raw, a_log, dt_bias,
            has_lower_bound, lower_bound, decay_shift,
            ssm_state, out_f32, M, H_V, R,
            conv_state_hist, conv_hist_stride, ssm_state_hist, ssm_hist_stride,
            d_ring_slot, ring_slots, z_gate, o_norm_w, norm_eps, gdp_cder_ratio,
            d_early_stop, d_pre_conv_out, d_pre_ssm_out, dl_rows, dl_v4_m0,
            dl_max_draft_rows, dl_commit_m0_only, gate_sq_tmp, gate_done_tmp);
    };
    if (!has_dl_or_hist) {
        if (w96_mall) launch_f48.template operator()<false, false, true>();
        else          launch_f48.template operator()<false, false, false>();
    } else {
        if (w96_mall) launch_f48.template operator()<true, true, true>();
        else          launch_f48.template operator()<true, true, false>();
    }
}

void launch_w81_router_topk_and_moe_plan(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    Exl3GroupPlanDev* plan,
    int M,
    int num_experts,
    int top_k,
    int grp_max_m,
    const int32_t* d_early_stop,
    bool fuse_prerot,
    const float* x_f32,
    const Exl3MoeExpertDev* experts,
    half* x_rot_pairs,
    int L,
    cudaStream_t stream,
    uint32_t root_row_mask)
{
    if (M <= 0 || num_experts <= 0 || top_k <= 0 || plan == nullptr) return;
    static const float moe_topk_tau = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_TAU");
        if (!s || !s[0]) return 1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 1.0f;
        return std::clamp(v, 0.5f, 1.0f);
    }();
    static const int moe_topk_min_k = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_MIN_K");
        if (!s || !s[0]) return 6;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) return 6;
        return static_cast<int>(std::clamp<long>(v, 4L, 10L));
    }();
    static const float moe_topk_tau_draft = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_TAU_DRAFT");
        if (!s || !s[0]) return 1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 1.0f;
        return std::clamp(v, 0.5f, 1.0f);
    }();
    static const int moe_topk_min_k_draft = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_MIN_K_DRAFT");
        if (!s || !s[0]) return 6;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) return 6;
        return static_cast<int>(std::clamp<long>(v, 3L, 10L));
    }();
    static const bool moe_topk_renorm_full = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_RENORM_MODE");
        return s && std::strtol(s, nullptr, 10) == 1;
    }();

    const int eff_k = std::min(top_k, num_experts);
    const bool any_draft_row = (M < 32) ? (((root_row_mask & ((1u << M) - 1u)) != ((1u << M) - 1u))) : true;
    const bool apply_kdown = ((moe_topk_tau < 0.9999f) ||
                              (moe_topk_tau_draft < 0.9999f && any_draft_row)) &&
                             (M <= 17) && (eff_k >= 8);
    const bool vec4_ok = (num_experts == 512) &&
        (((reinterpret_cast<uintptr_t>(router_logits) |
           reinterpret_cast<uintptr_t>(router_biases)) & 15u) == 0u);
    const bool do_prerot =
        fuse_prerot && x_f32 != nullptr && experts != nullptr && x_rot_pairs != nullptr &&
        L > 0 && ((L & 127) == 0);

    auto dispatch = [&]<bool KDOWN, bool VEC4, bool PREROT>() {
        w81_router_topk_and_moe_plan_kernel<KDOWN, VEC4, false, PREROT><<<1, 128, 0, stream>>>(
            router_logits, router_biases, bias_on_logits, routed_scale,
            topk_ids, topk_weights, plan,
            M, num_experts, top_k, grp_max_m, d_early_stop,
            moe_topk_tau, moe_topk_min_k, moe_topk_tau_draft, moe_topk_min_k_draft,
            moe_topk_renorm_full,
            PREROT ? x_f32 : nullptr,
            PREROT ? experts : nullptr,
            PREROT ? x_rot_pairs : nullptr,
            PREROT ? L : 0,
            root_row_mask);
    };

    if (do_prerot) {
        if (vec4_ok) {
            if (apply_kdown) dispatch.template operator()<true, true, true>();
            else             dispatch.template operator()<false, true, true>();
        } else {
            if (apply_kdown) dispatch.template operator()<true, false, true>();
            else             dispatch.template operator()<false, false, true>();
        }
    } else {
        if (vec4_ok) {
            if (apply_kdown) dispatch.template operator()<true, true, false>();
            else             dispatch.template operator()<false, true, false>();
        } else {
            if (apply_kdown) dispatch.template operator()<true, false, false>();
            else             dispatch.template operator()<false, false, false>();
        }
    }
}

// ===========================================================================
// 3. Wave-85: 96-CTA QuarterDV VOPD-free DeltaLog READ_ONLY_GHOST kernel
//    Grid: (4 * H_V = 96 CTAs), Block: 256 threads (16 DV rows/CTA, 1 row/half-warp).
//    - 4x CTA parallelism vs legacy 24-CTA H3Stage::Full ghost (drives all 48 WGPs / 96 CUs).
//    - Half the SSM state VGPRs per thread (float4 s0a, s0b only = 8 VGPR vs 16).
//    - Single-pass DeltaLog advance in registers (0 state writes, 0 ring reloads).
//    - Fused cached z_gate + o_norm_w epilogue (NO slc dlc on o_norm_w, LDS reuse of own quarter,
//      reuses existing kGdpGateSqFloatsPerHead=4 & gate_done_tmp with 0 B extra VRAM!).
// ===========================================================================
template <int MAX_R = 3, bool HAS_Z_GATE = true, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(256, 4)
void w85_gdp_ghost_readonly_dv96_kernel(
    const float* __restrict__ qkv_raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* __restrict__ out_f32,
    int M, int H_V, int num_householder,
    const float* __restrict__ z_gate,
    const float* __restrict__ o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* __restrict__ d_early_stop,
    const float* __restrict__ d_pre_conv_in,
    const float* __restrict__ d_pre_ssm_in,
    const float* __restrict__ dl_rows_in,
    const float* __restrict__ dl_v4_m0_in,
    int dl_max_draft_rows,
    float* __restrict__ gate_sq_tmp,
    uint32_t* __restrict__ gate_done_tmp)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;

    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int Q_DV = 16; // 4 CTAs per head (96 CTAs for H_V=24)
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int dv_q = static_cast<int>(blockIdx.x) & 3;
    if (h >= H_V) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int hw = tid >> 4;                       // 0..15 (1 DV row per half-warp!)
    const int ln = tid & 15;                       // 0..15
    const int c0 = ln << 3;                        // 0,8,...,120
    const int r0 = dv_q * Q_DV + hw;

    const uint32_t q_dim32 = static_cast<uint32_t>(H_V * DK);
    const uint32_t k_dim32 = static_cast<uint32_t>(H_V * num_householder * DK);
    const uint32_t C32 = q_dim32 + k_dim32 + static_cast<uint32_t>(H_V * num_householder * DV);
    const size_t q_dim = q_dim32;
    const size_t k_dim = k_dim32;
    const size_t C = C32;

    __shared__ alignas(16) float s_q[DK];
    __shared__ alignas(16) float s_k[MAX_R][DK];
    __shared__ alignas(16) float s_v[MAX_R][Q_DV];
    __shared__ alignas(16) float s_out[Q_DV];
    __shared__ alignas(16) float s_qk_h[3][MAX_R + 1][DK];
    __shared__ float s_b[MAX_R];
    __shared__ float s_g;

    // 1. Load pre-batch SSM state (1 DV row = 8 floats/thread) ONCE.
    const size_t ssm_off0 = (static_cast<size_t>(h) * DV + r0) * DK + c0;
    float4 s0a, s0b;
    if constexpr (W96_MALL_COLOR_OPT) {
        s0a = w96_ld_f4_slc_dlc_off(d_pre_ssm_in, ssm_off0);
        s0b = w96_ld_f4_slc_dlc_off(d_pre_ssm_in, ssm_off0 + 4);
    } else {
        s0a = *reinterpret_cast<const float4*>(d_pre_ssm_in + ssm_off0);
        s0b = *reinterpret_cast<const float4*>(d_pre_ssm_in + ssm_off0 + 4);
    }

    // 2. Load pre-batch Q/K conv history into LDS (0 VGPR across recurrence!).
    const bool is_qk_warp = (warp <= num_householder);
    const int qk_c_base = is_qk_warp
        ? ((warp == 0)
               ? (h * DK + (lane << 2))
               : (static_cast<int>(q_dim) + (h * num_householder + (warp - 1)) * DK + (lane << 2)))
        : 0;
    if (is_qk_warp) {
        float4 h0, h1, h2;
        ld_conv_qk_f4_off<W96_MALL_COLOR_OPT>(d_pre_conv_in, static_cast<size_t>(qk_c_base) * 3ULL, h0, h1, h2);
        *reinterpret_cast<float4*>(&s_qk_h[0][warp][lane << 2]) = h0;
        *reinterpret_cast<float4*>(&s_qk_h[1][warp][lane << 2]) = h1;
        *reinterpret_cast<float4*>(&s_qk_h[2][warp][lane << 2]) = h2;
    }

    // 3. Load V conv weights & pre-batch history (num_householder * 16 = 48 threads for R=3).
    const int n_v_ch = num_householder * Q_DV;
    const bool is_v_thr = (tid < n_v_ch);
    int v_u = 0, v_d_local = 0, v_c = 0;
    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vh0 = 0.f, vh1 = 0.f, vh2 = 0.f;
    if (is_v_thr) {
        v_u = tid >> 4;
        v_d_local = tid & 15;
        const int v_d = dv_q * Q_DV + v_d_local;
        v_c = static_cast<int>(q_dim + k_dim) + (h * num_householder + v_u) * DV + v_d;
        const float4 vw = *reinterpret_cast<const float4*>(
            as_global(conv_w + static_cast<size_t>(v_c) * 4ULL));
        vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
        const size_t v_conv_off = static_cast<size_t>(v_c) * 3ULL;
        if constexpr (W96_MALL_COLOR_OPT) {
            vh0 = w96_ld_f32_slc_dlc_off(d_pre_conv_in, v_conv_off);
            vh1 = w96_ld_f32_slc_dlc_off(d_pre_conv_in, v_conv_off + 1);
            vh2 = w96_ld_f32_slc_dlc_off(d_pre_conv_in, v_conv_off + 2);
        } else {
            const float* vs = d_pre_conv_in + v_conv_off;
            vh0 = vs[0]; vh1 = vs[1]; vh2 = vs[2];
        }
    }

    const float a_log_h = (tid == 0) ? a_log[h] : 0.0f;
    const float dt_bias_h = (tid == 0 && dt_bias != nullptr) ? dt_bias[h] : 0.0f;
    const GdpDeltaLogLayout dl_lay =
        compute_gdp_deltalog_layout(H_V, DK, DV, num_householder, static_cast<int>(C));

    for (int m = 0; m < M; ++m) {
        const float* qkv_m = qkv_raw + static_cast<size_t>(m) * C;

        // A. Q/K conv1d + SiLU + L2-norm (read-only: do NOT mutate s_qk_h with Pass-2 x!)
        if (is_qk_warp) {
            const float4 x = *reinterpret_cast<const float4*>(qkv_m + qk_c_base);
            const float4 h0 = *reinterpret_cast<const float4*>(&s_qk_h[0][warp][lane << 2]);
            const float4 h1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
            const float4 h2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);
            const float4* wp = reinterpret_cast<const float4*>(
                as_global(conv_w + static_cast<size_t>(qk_c_base) * 4ULL));
            // Issue all 4 conv_w float4 loads together (single s_clause, plenty of VGPR headroom < 96!).
            const float4 wa = wp[0];
            const float4 wb = wp[1];
            const float4 wc = wp[2];
            const float4 wd = wp[3];
            const float4 y = make_float4(
                silu_safe(fmaf(wa.x, h0.x, fmaf(wa.y, h1.x, fmaf(wa.z, h2.x, wa.w * x.x)))),
                silu_safe(fmaf(wb.x, h0.y, fmaf(wb.y, h1.y, fmaf(wb.z, h2.y, wb.w * x.y)))),
                silu_safe(fmaf(wc.x, h0.z, fmaf(wc.y, h1.z, fmaf(wc.z, h2.z, wc.w * x.z)))),
                silu_safe(fmaf(wd.x, h0.w, fmaf(wd.y, h1.w, fmaf(wd.z, h2.w, wd.w * x.w)))));
            const float sq = warp_allreduce_sum(
                fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
            float inv = rsqrtf(sq + 1e-6f);
            if (warp == 0) inv *= INV_SQRT_DK;
            float* dst = (warp == 0) ? (s_q + (lane << 2)) : (s_k[warp - 1] + (lane << 2));
            *reinterpret_cast<float4*>(dst) =
                make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
        }

        // B. V conv1d + SiLU (read-only: do NOT mutate vh with Pass-2 x!)
        if (is_v_thr) {
            const float x = qkv_m[v_c];
            s_v[v_u][v_d_local] =
                silu_safe(fmaf(vw0, vh0, fmaf(vw1, vh1, fmaf(vw2, vh2, vw3 * x))));
        }

        // C. Decay & beta
        if (tid == 0) {
            const float raw = decay_raw[static_cast<size_t>(m) * H_V + h] + dt_bias_h;
            float g = -__expf(a_log_h) * softplus_safe(raw);
            if (has_lower_bound) g = fmaxf(g, lower_bound);
            if (decay_shift != 0.0f) g = fminf(g + decay_shift, 0.0f);
            g = apply_gdp_cder_f32(g, gdp_cder_ratio);
            s_g = __expf(g);
        }
        if (tid < num_householder) {
            s_b[tid] = sigmoid_safe(
                beta_raw[(static_cast<size_t>(m) * H_V + h) * num_householder + tid]);
        }
        __syncthreads();

        // D. Backward-adjoint lazy readout (exact Opus #16/#17/#18, zero state mutation).
        if (warp == 0) {
            const int c4 = lane << 2;
            float4 qc = *reinterpret_cast<const float4*>(&s_q[c4]);
            if constexpr (MAX_R == 3) {
                if (num_householder == 3) {
#pragma unroll
                    for (int u = 2; u >= 0; --u) {
                        const float4 ku = *reinterpret_cast<const float4*>(&s_k[u][c4]);
                        const float dot = warp_allreduce_sum(
                            fmaf(ku.x, qc.x, fmaf(ku.y, qc.y, fmaf(ku.z, qc.z, ku.w * qc.w))));
                        const float cu = s_b[u] * dot;
                        qc.x = fmaf(-cu, ku.x, qc.x);
                        qc.y = fmaf(-cu, ku.y, qc.y);
                        qc.z = fmaf(-cu, ku.z, qc.z);
                        qc.w = fmaf(-cu, ku.w, qc.w);
                        if (lane == 0) s_b[u] = cu;
                    }
                } else {
                    for (int u = num_householder - 1; u >= 0; --u) {
                        const float4 ku = *reinterpret_cast<const float4*>(&s_k[u][c4]);
                        const float dot = warp_allreduce_sum(
                            fmaf(ku.x, qc.x, fmaf(ku.y, qc.y, fmaf(ku.z, qc.z, ku.w * qc.w))));
                        const float cu = s_b[u] * dot;
                        qc.x = fmaf(-cu, ku.x, qc.x);
                        qc.y = fmaf(-cu, ku.y, qc.y);
                        qc.z = fmaf(-cu, ku.z, qc.z);
                        qc.w = fmaf(-cu, ku.w, qc.w);
                        if (lane == 0) s_b[u] = cu;
                    }
                }
            } else {
                for (int u = num_householder - 1; u >= 0; --u) {
                    const float4 ku = *reinterpret_cast<const float4*>(&s_k[u][c4]);
                    const float dot = warp_allreduce_sum(
                        fmaf(ku.x, qc.x, fmaf(ku.y, qc.y, fmaf(ku.z, qc.z, ku.w * qc.w))));
                    const float cu = s_b[u] * dot;
                    qc.x = fmaf(-cu, ku.x, qc.x);
                    qc.y = fmaf(-cu, ku.y, qc.y);
                    qc.z = fmaf(-cu, ku.z, qc.z);
                    qc.w = fmaf(-cu, ku.w, qc.w);
                    if (lane == 0) s_b[u] = cu;
                }
            }
            *reinterpret_cast<float4*>(&s_q[c4]) = qc;
        }
        __syncthreads();

        const float ge = s_g;
        const float4 qa = *reinterpret_cast<const float4*>(&s_q[c0]);
        const float4 qb = *reinterpret_cast<const float4*>(&s_q[c0 + 4]);
        float op0 = fmaf(s0a.x, qa.x, fmaf(s0a.y, qa.y, fmaf(s0a.z, qa.z, s0a.w * qa.w))) +
                    fmaf(s0b.x, qb.x, fmaf(s0b.y, qb.y, fmaf(s0b.z, qb.z, s0b.w * qb.w)));
        op0 = ge * half_warp_allreduce_sum(op0);
        if (ln == 0) {
#pragma unroll 1
            for (int u = 0; u < num_householder; ++u) {
                op0 = fmaf(s_b[u], s_v[u][hw], op0);
            }
            s_out[hw] = op0;
        }
        __syncthreads();

        // E. Coalesced output write + optional fused cached z_gate / o_norm_w epilogue (4-CTA handshake).
        const size_t out_base = (static_cast<size_t>(m) * H_V + h) * DV;
        const size_t q_off = out_base + static_cast<size_t>(dv_q) * Q_DV;
        if constexpr (HAS_Z_GATE) {
            float zv = 0.0f;
            if (tid < Q_DV) {
                zv = s_out[tid] * silu_safe(z_gate[q_off + tid]);
                s_out[tid] = zv;
            }
            const float q_sq = (tid < Q_DV) ? half_warp_allreduce_sum(zv * zv) : 0.0f;
            if (warp == 0) __syncwarp();
            if (tid < 4) {
                *reinterpret_cast<float4*>(out_f32 + q_off + (tid << 2)) =
                    *reinterpret_cast<const float4*>(&s_out[tid << 2]);
            }
            const size_t gate_slot = static_cast<size_t>(m) * H_V + h;
            if (tid == 0) {
                gate_sq_tmp[gate_slot * 4ULL + static_cast<size_t>(dv_q)] = q_sq;
            }
            if (warp == 0) __syncwarp();
            if (tid == 0) {
                w81_dev_release_fence();
                const uint32_t old = w81_dev_fetch_add_acq_rel(&gate_done_tmp[gate_slot * 32ULL], 1u);
                s_g = (old == 3u) ? 1.0f : 0.0f;
            }
            __syncthreads();
            if (s_g != 0.0f) {
                if (tid == 0) {
                    w81_dev_store_relaxed(&gate_done_tmp[gate_slot * 32ULL], 0u);
                }
                if (tid < 16) {
                    const float4 sqv = ld_coh_f32x4(&gate_sq_tmp[gate_slot * 4ULL]);
                    const float inv_n =
                        rsqrtf((sqv.x + sqv.y + sqv.z + sqv.w) * (1.0f / static_cast<float>(DV)) + norm_eps);
                    const int d4 = tid << 2;
                    const int q_owner = tid >> 2;
                    const float4 z4 = (q_owner == dv_q)
                        ? *reinterpret_cast<const float4*>(&s_out[(tid & 3) << 2])
                        : ld_coh_f32x4(out_f32 + out_base + d4);
                    // Cached load (NO slc dlc!) for tiny read-only o_norm_w (6 KiB total).
                    const float4 w4 = (o_norm_w != nullptr)
                        ? *reinterpret_cast<const float4*>(
                              as_global(o_norm_w + static_cast<size_t>(h) * DV + d4))
                        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                    *reinterpret_cast<float4*>(out_f32 + out_base + d4) = make_float4(
                        z4.x * inv_n * w4.x,
                        z4.y * inv_n * w4.y,
                        z4.z * inv_n * w4.z,
                        z4.w * inv_n * w4.w);
                }
            }
        } else if (tid < 4) {
            *reinterpret_cast<float4*>(out_f32 + q_off + (tid << 2)) =
                *reinterpret_cast<const float4*>(&s_out[tid << 2]);
        }

        // F. DeltaLog-GDP3 in-register advance from Pass-1's compact DeltaLog (0-ULP bit-exact!).
        if (m + 1 < M) {
            const float* p1_row = (m == 0)
                ? dl_v4_m0_in
                : (dl_rows_in + static_cast<size_t>(m - 1) * dl_lay.row_elems);
            const float* p1_kn  = p1_row + dl_lay.kn_off;
            const float* p1_dv  = p1_row + dl_lay.dv_off;
            const float  p1_ge  = p1_row[dl_lay.g_off + h];
            const float* p1_qkv = p1_row + dl_lay.qkv_off;

            s0a.x *= p1_ge; s0a.y *= p1_ge; s0a.z *= p1_ge; s0a.w *= p1_ge;
            s0b.x *= p1_ge; s0b.y *= p1_ge; s0b.z *= p1_ge; s0b.w *= p1_ge;
            const size_t h_off = static_cast<size_t>(h) * num_householder;
#pragma unroll 1
            for (int u = 0; u < num_householder; ++u) {
                const size_t k_off = (h_off + u) * DK + c0;
                const float4 k0 = *reinterpret_cast<const float4*>(p1_kn + k_off);
                const float4 k1 = *reinterpret_cast<const float4*>(p1_kn + k_off + 4);
                const float dv0 = p1_dv[(h_off + u) * DV + r0];
                s0a.x = fmaf(dv0, k0.x, s0a.x); s0a.y = fmaf(dv0, k0.y, s0a.y);
                s0a.z = fmaf(dv0, k0.z, s0a.z); s0a.w = fmaf(dv0, k0.w, s0a.w);
                s0b.x = fmaf(dv0, k1.x, s0b.x); s0b.y = fmaf(dv0, k1.y, s0b.y);
                s0b.z = fmaf(dv0, k1.z, s0b.z); s0b.w = fmaf(dv0, k1.w, s0b.w);
            }
            if (is_qk_warp) {
                const float4 p1_x = *reinterpret_cast<const float4*>(p1_qkv + qk_c_base);
                const float4 h1 = *reinterpret_cast<const float4*>(&s_qk_h[1][warp][lane << 2]);
                const float4 h2 = *reinterpret_cast<const float4*>(&s_qk_h[2][warp][lane << 2]);
                *reinterpret_cast<float4*>(&s_qk_h[0][warp][lane << 2]) = h1;
                *reinterpret_cast<float4*>(&s_qk_h[1][warp][lane << 2]) = h2;
                *reinterpret_cast<float4*>(&s_qk_h[2][warp][lane << 2]) = p1_x;
            }
            if (is_v_thr) {
                const float p1_vx = p1_qkv[v_c];
                vh0 = vh1; vh1 = vh2; vh2 = p1_vx;
            }
            __syncthreads();
        }
    }
}

// ===========================================================================
// 4. Wave-85: VOPD-free DeltaLog-GDP3 commit_all32 (R==3, conv_k==4, 16B aligned)
//    - Skips dead conv_state_slot0 reads when eff_acc >= 3 (saves 198 KiB x 32 = 6.19 MiB!).
//    - Early-exits conv block for bx >= ((C + 255) >> 8) (31% of CTAs!).
//    - Compiled with -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off (0 VOPD, 0 spills).
// ===========================================================================
template <bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(256, 4)
void w85_gdp_deltalog_commit_all32_kernel(
    float* __restrict__ ssm_state_slot0,
    float* __restrict__ conv_state_slot0,
    const float* __restrict__ dl_base,
    int num_layers,
    int n_acc,
    int max_draft_rows,
    int H_V,
    int C,
    int ssm_layer_elems,
    int conv_layer_elems,
    int dl_row_elems,
    int dl_layer_elems)
{
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R = 3;
    constexpr int ROWS_PER_CTA = DV / 4; // 16 DV rows/CTA

    if (n_acc <= 0) return;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= num_layers) return;
    const int bx = static_cast<int>(blockIdx.x);
    const int n_ssm_blocks = H_V * 4;
    if (bx >= n_ssm_blocks) return;

    const GdpDeltaLogLayout dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);
    const int eff_acc = (n_acc < max_draft_rows) ? n_acc : max_draft_rows;
    if (eff_acc <= 0) return;

    const float* dl_layer = dl_base + static_cast<size_t>(g) * static_cast<size_t>(dl_layer_elems);
    const int tid = static_cast<int>(threadIdx.x);
    const int h = bx >> 2;
    const int s = bx & 3;
    const int row_local = tid >> 4;
    const int ln = tid & 15;
    const int c0 = ln << 3;
    const int dv_row = s * ROWS_PER_CTA + row_local;

    float* s_layer = ssm_state_slot0 + static_cast<size_t>(g) * static_cast<size_t>(ssm_layer_elems);
    const size_t ssm_in_layer_off = (static_cast<size_t>(h) * DV + dv_row) * DK + c0;

    float4 s0, s1;
    if constexpr (W96_MALL_COLOR_OPT) {
        s0 = w96_ld_f4_slc_dlc_off(s_layer, ssm_in_layer_off);
        s1 = w96_ld_f4_slc_dlc_off(s_layer, ssm_in_layer_off + 4);
    } else {
        float* s_ptr = s_layer + ssm_in_layer_off;
        s0 = *reinterpret_cast<const float4*>(s_ptr);
        s1 = *reinterpret_cast<const float4*>(s_ptr + 4);
    }
    const size_t kn_h_off = dl_lay.kn_off + static_cast<size_t>(h) * R * DK + c0;
    const size_t dv_h_off = dl_lay.dv_off + static_cast<size_t>(h) * R * DV + dv_row;
    const size_t g_h_off = dl_lay.g_off + static_cast<size_t>(h);

    for (int j = 0; j < eff_acc; ++j) {
        const float* row_p = dl_layer + static_cast<size_t>(j) * static_cast<size_t>(dl_row_elems);
        const float ge = W96_MALL_COLOR_OPT ? w96_ld_f32_slc_dlc_off(row_p, g_h_off) : row_p[g_h_off];
        s0.x *= ge; s0.y *= ge; s0.z *= ge; s0.w *= ge;
        s1.x *= ge; s1.y *= ge; s1.z *= ge; s1.w *= ge;
#pragma unroll
        for (int u = 0; u < R; ++u) {
            float4 k0, k1;
            float dvu;
            if constexpr (W96_MALL_COLOR_OPT) {
                k0 = w96_ld_f4_slc_dlc_off(row_p, kn_h_off + static_cast<size_t>(u) * DK);
                k1 = w96_ld_f4_slc_dlc_off(row_p, kn_h_off + static_cast<size_t>(u) * DK + 4);
                dvu = w96_ld_f32_slc_dlc_off(row_p, dv_h_off + static_cast<size_t>(u) * DV);
            } else {
                const float* kn_base = row_p + kn_h_off;
                const float* dv_base = row_p + dv_h_off;
                k0 = *reinterpret_cast<const float4*>(kn_base + u * DK);
                k1 = *reinterpret_cast<const float4*>(kn_base + u * DK + 4);
                dvu = dv_base[u * DV];
            }
            s0.x = fmaf(dvu, k0.x, s0.x); s0.y = fmaf(dvu, k0.y, s0.y);
            s0.z = fmaf(dvu, k0.z, s0.z); s0.w = fmaf(dvu, k0.w, s0.w);
            s1.x = fmaf(dvu, k1.x, s1.x); s1.y = fmaf(dvu, k1.y, s1.y);
            s1.z = fmaf(dvu, k1.z, s1.z); s1.w = fmaf(dvu, k1.w, s1.w);
        }
    }
    if constexpr (W96_MALL_COLOR_OPT) {
        w96_st_f4_slc_dlc_off(s_layer, ssm_in_layer_off, s0);
        w96_st_f4_slc_dlc_off(s_layer, ssm_in_layer_off + 4, s1);
    } else {
        float* s_ptr = s_layer + ssm_in_layer_off;
        *reinterpret_cast<float4*>(s_ptr)     = s0;
        *reinterpret_cast<float4*>(s_ptr + 4) = s1;
    }

    if (conv_state_slot0 != nullptr) {
        float* c_layer = conv_state_slot0 + static_cast<size_t>(g) * static_cast<size_t>(conv_layer_elems);
        auto commit_conv_ch = [&](int ch) {
            const size_t st_off = static_cast<size_t>(ch) * 3ULL;
            if (eff_acc >= 3) {
                // Full 3-tap overwrite: zero dead reads from conv_state_slot0!
                const float* p0 = dl_layer + static_cast<size_t>(eff_acc - 3) * static_cast<size_t>(dl_row_elems) + dl_lay.qkv_off;
                const float* p1 = p0 + static_cast<size_t>(dl_row_elems);
                const float* p2 = p1 + static_cast<size_t>(dl_row_elems);
                if constexpr (W96_MALL_COLOR_OPT) {
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 0, w96_ld_f32_slc_dlc_off(p0, static_cast<size_t>(ch)));
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 1, w96_ld_f32_slc_dlc_off(p1, static_cast<size_t>(ch)));
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 2, w96_ld_f32_slc_dlc_off(p2, static_cast<size_t>(ch)));
                } else {
                    float* st = c_layer + st_off;
                    st[0] = p0[ch];
                    st[1] = p1[ch];
                    st[2] = p2[ch];
                }
            } else if (eff_acc == 2) {
                const float* p0 = dl_layer + dl_lay.qkv_off;
                const float* p1 = p0 + static_cast<size_t>(dl_row_elems);
                if constexpr (W96_MALL_COLOR_OPT) {
                    const float h2_old = w96_ld_f32_slc_dlc_off(c_layer, st_off + 2);
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 0, h2_old);
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 1, w96_ld_f32_slc_dlc_off(p0, static_cast<size_t>(ch)));
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 2, w96_ld_f32_slc_dlc_off(p1, static_cast<size_t>(ch)));
                } else {
                    float* st = c_layer + st_off;
                    const float h2_old = st[2];
                    st[0] = h2_old;
                    st[1] = p0[ch];
                    st[2] = p1[ch];
                }
            } else {
                const float* p0 = dl_layer + dl_lay.qkv_off;
                if constexpr (W96_MALL_COLOR_OPT) {
                    const float h1_old = w96_ld_f32_slc_dlc_off(c_layer, st_off + 1);
                    const float h2_old = w96_ld_f32_slc_dlc_off(c_layer, st_off + 2);
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 0, h1_old);
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 1, h2_old);
                    w96_st_f32_slc_dlc_off(c_layer, st_off + 2, w96_ld_f32_slc_dlc_off(p0, static_cast<size_t>(ch)));
                } else {
                    float* st = c_layer + st_off;
                    const float h1_old = st[1];
                    const float h2_old = st[2];
                    st[0] = h1_old;
                    st[1] = h2_old;
                    st[2] = p0[ch];
                }
            }
        };
        const int c = bx * 256 + tid;
        if (c < C) {
            commit_conv_ch(c);
        }
        // Handle hypothetical C > n_ssm_blocks * 256 (Core v7 has C=16896 <= 24576).
        const int c_stride = n_ssm_blocks * 256;
        for (int c2 = bx * 256 + tid + c_stride; c2 < C; c2 += c_stride) {
            commit_conv_ch(c2);
        }
    }
}

bool launch_w85_gdp_h3_ghost_readonly(
    const float* qkv_raw,
    const float* conv_w,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* out_f32,
    int M,
    int H_V,
    int R,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* d_early_stop,
    const float* d_pre_conv_in,
    const float* d_pre_ssm_in,
    const float* dl_rows_in,
    const float* dl_v4_m0_in,
    int dl_max_draft_rows,
    float* gate_sq_tmp,
    uint32_t* gate_done_tmp,
    cudaStream_t stream)
{
    if (M <= 0 || M > kGdpGateMaxM || H_V <= 0 || R <= 0 || R > 3 ||
        qkv_raw == nullptr || conv_w == nullptr || decay_raw == nullptr ||
        beta_raw == nullptr || a_log == nullptr || out_f32 == nullptr ||
        d_pre_conv_in == nullptr || d_pre_ssm_in == nullptr || dl_v4_m0_in == nullptr) {
        return false;
    }
    if (M > 1 && (dl_rows_in == nullptr || dl_max_draft_rows < M - 1)) {
        return false;
    }
    if (z_gate != nullptr && (gate_sq_tmp == nullptr || gate_done_tmp == nullptr)) {
        return false;
    }
    const bool w96_mall = w96_mall_color_opt_enabled();
    auto launch_g96 = [&]<bool ZG, bool MALL>() {
        w85_gdp_ghost_readonly_dv96_kernel<3, ZG, MALL><<<4 * H_V, 256, 0, stream>>>(
            qkv_raw, conv_w, decay_raw, beta_raw, a_log, dt_bias,
            has_lower_bound, lower_bound, decay_shift, out_f32,
            M, H_V, R, z_gate, o_norm_w, norm_eps, gdp_cder_ratio,
            d_early_stop, d_pre_conv_in, d_pre_ssm_in,
            dl_rows_in, dl_v4_m0_in, dl_max_draft_rows,
            gate_sq_tmp, gate_done_tmp);
    };
    if (z_gate != nullptr) {
        if (w96_mall) launch_g96.template operator()<true, true>();
        else          launch_g96.template operator()<true, false>();
    } else {
        if (w96_mall) launch_g96.template operator()<false, true>();
        else          launch_g96.template operator()<false, false>();
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_w85_gdp_deltalog_commit_all32(
    float* ssm_state_slot0,
    float* conv_state_slot0,
    const float* dl_base,
    int num_layers,
    int n_acc,
    int max_draft_rows,
    int H_V,
    int C,
    int conv_k,
    cudaStream_t stream)
{
    if (n_acc <= 0) return true;
    if (num_layers <= 0 || H_V <= 0 || C <= 0 || conv_k != 4 || max_draft_rows < n_acc ||
        ssm_state_slot0 == nullptr || dl_base == nullptr) {
        return false;
    }
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R = 3;
    const GdpDeltaLogLayout dl_lay = compute_gdp_deltalog_layout(H_V, DK, DV, R, C);
    const size_t ssm_layer_elems = static_cast<size_t>(H_V) * static_cast<size_t>(DV) * static_cast<size_t>(DK);
    const size_t conv_layer_elems = static_cast<size_t>(C) * 3ULL;
    const size_t dl_layer_elems = static_cast<size_t>(max_draft_rows) * dl_lay.row_elems;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(ssm_state_slot0) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dl_base) & 15u) == 0u) &&
        ((ssm_layer_elems & 3u) == 0u) &&
        ((dl_lay.row_elems & 3u) == 0u);
    if (!aligned16) return false;
    const dim3 grid(static_cast<unsigned int>(H_V * 4), static_cast<unsigned int>(num_layers));
    if (w96_mall_color_opt_enabled()) {
        w85_gdp_deltalog_commit_all32_kernel<true><<<grid, 256, 0, stream>>>(
            ssm_state_slot0, conv_state_slot0, dl_base,
            num_layers, n_acc, max_draft_rows, H_V, C,
            static_cast<int>(ssm_layer_elems), static_cast<int>(conv_layer_elems),
            static_cast<int>(dl_lay.row_elems), static_cast<int>(dl_layer_elems));
    } else {
        w85_gdp_deltalog_commit_all32_kernel<false><<<grid, 256, 0, stream>>>(
            ssm_state_slot0, conv_state_slot0, dl_base,
            num_layers, n_acc, max_draft_rows, H_V, C,
            static_cast<int>(ssm_layer_elems), static_cast<int>(conv_layer_elems),
            static_cast<int>(dl_lay.row_elems), static_cast<int>(dl_layer_elems));
    }
    return cudaGetLastError() == cudaSuccess;
}

// ---------------------------------------------------------------------------
// Wave-87 Track 1: WSS-MoE Device Kernels & Host Launchers (0 VOPD, 0 spills)
//   - Part 1: Wiener-Sphere shrinkage phi[moe_idx, eid] applied inline inside
//             router_topk (0 extra kernel launches; RMSNorm(768) cancels scale).
//   - Part 2: Batch-aware singleton-only L1/tangent-sphere pruning (M >= 2)
//             via wss_moe::wss_moe_singleton_prune_lds_w32.
//   - Zero mutable __device__ globals; zero Arg::Opaque; 100% graph/AQL-safe.
// ---------------------------------------------------------------------------
template <bool KDOWN, bool VEC4>
__global__ __launch_bounds__(256)
void nemochonk_router_topk_w32_e512_wss_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    float routed_scale,
    const half* __restrict__ wss_phi_row,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int num_experts, int top_k,
    const int32_t* __restrict__ d_early_stop,
    float topk_tau,
    int topk_min_k,
    float topk_tau_draft,
    int topk_min_k_draft,
    bool topk_renorm_full,
    uint32_t root_row_mask = 1u)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int m = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
    if (m >= M) return;

    const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);
    auto e_at = [lane](int j) noexcept -> int {
        return VEC4 ? ((j >> 2) * 128 + (lane << 2) + (j & 3)) : (lane + j * 32);
    };

    float sc[16];
    uint32_t sel_key[16];
    if constexpr (VEC4) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int base_e = g * 128 + (lane << 2);
            const float4 lv = *reinterpret_cast<const float4*>(row + base_e);
            const float4 bv = router_biases
                ? *reinterpret_cast<const float4*>(router_biases + base_e)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float larr[4] = {lv.x, lv.y, lv.z, lv.w};
            const float barr[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int j = g * 4 + c;
                if (bias_on_logits) {
                    const float s = sigmoid_safe(larr[c] + barr[c]);
                    sc[j] = s;
                    sel_key[j] = router_float_order_key(s);
                } else {
                    const float s = sigmoid_safe(larr[c]);
                    sc[j] = s;
                    sel_key[j] = router_float_order_key(s + barr[c]);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + j * 32;
            if (e < num_experts) {
                const float b = router_biases ? router_biases[e] : 0.0f;
                if (bias_on_logits) {
                    const float s = sigmoid_safe(row[e] + b);
                    sc[j] = s;
                    sel_key[j] = router_float_order_key(s);
                } else {
                    const float s = sigmoid_safe(row[e]);
                    sc[j] = s;
                    sel_key[j] = router_float_order_key(s + b);
                }
            } else {
                sc[j] = 0.0f;
                sel_key[j] = 0u;
            }
        }
    }

    uint64_t lpack = 0ULL;
    float lbs = 0.0f;
    int lbj = -1;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t kj = sel_key[j];
        if (kj != 0u) {
            const uint32_t inv_e = 0xFFFFFFFFu - static_cast<uint32_t>(e_at(j));
            const uint64_t pj = (static_cast<uint64_t>(kj) << 32) | inv_e;
            if (pj > lpack) {
                lpack = pj;
                lbs = sc[j];
                lbj = j;
            }
        }
    }

    const int eff_k = (top_k < num_experts) ? top_k : num_experts;
    int32_t my_e = 0;
    float my_s = 0.0f;
    float sum_sel_w = 0.0f;

    for (int k = 0; k < eff_k; ++k) {
        uint32_t b_hi = static_cast<uint32_t>(lpack >> 32);
        uint32_t b_lo = static_cast<uint32_t>(lpack);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t o_hi = shfl_xor_sync_w32(b_hi, off);
            const uint32_t o_lo = shfl_xor_sync_w32(b_lo, off);
            if (o_hi > b_hi || (o_hi == b_hi && o_lo > b_lo)) {
                b_hi = o_hi;
                b_lo = o_lo;
            }
        }
        const uint64_t best_pack = (static_cast<uint64_t>(b_hi) << 32) | b_lo;
        const int win_lane = (best_pack != 0ULL)
            ? (__ffs(static_cast<int>(warp_ballot32(lpack == best_pack))) - 1)
            : -1;
        const float bs = (win_lane >= 0) ? shfl_sync_w32(lbs, win_lane) : 0.0f;
        const int32_t be = (win_lane >= 0)
            ? static_cast<int32_t>(0xFFFFFFFFu - b_lo)
            : num_experts;
        if (lane == k) {
            my_e = be;
            my_s = bs;
        }
        sum_sel_w += bs;
        if (k + 1 < eff_k && lane == win_lane) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j == lbj) sel_key[j] = 0u;
            }
            uint64_t np = 0ULL;
            float ns = 0.0f;
            int nj = -1;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t kj = sel_key[j];
                if (kj != 0u) {
                    const uint32_t inv_e = 0xFFFFFFFFu - static_cast<uint32_t>(e_at(j));
                    const uint64_t pj = (static_cast<uint64_t>(kj) << 32) | inv_e;
                    if (pj > np) {
                        np = pj;
                        ns = sc[j];
                        nj = j;
                    }
                }
            }
            lpack = np;
            lbs = ns;
            lbj = nj;
        }
    }

    int32_t* ids_dst = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    float* w_dst = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);

    if constexpr (KDOWN) {
        const bool is_draft_row = (m < 32 ? (((root_row_mask >> m) & 1u) == 0u) : true) && (topk_tau_draft < 0.9999f);
        const float eff_tau = is_draft_row ? topk_tau_draft : topk_tau;
        const int eff_min_k = is_draft_row ? topk_min_k_draft : topk_min_k;
        if (eff_tau < 0.9999f) {
            int rank = (lane < eff_k) ? 0 : -1;
            for (int i = 0; i < eff_k; ++i) {
                const float oi = shfl_sync_w32(my_s, i);
                const int32_t oe = shfl_sync_w32(my_e, i);
                if (lane < eff_k &&
                    (oi > my_s || (oi == my_s && (oe < my_e || (oe == my_e && i < lane))))) {
                    ++rank;
                }
            }
            float ord_s = 0.0f;
            int32_t ord_e = -1;
            for (int i = 0; i < eff_k; ++i) {
                const float ws = shfl_sync_w32(my_s, i);
                const int32_t we = shfl_sync_w32(my_e, i);
                const int rk = shfl_sync_w32(rank, i);
                if (lane == rk) {
                    ord_s = ws;
                    ord_e = we;
                }
            }
            float sum_w_seq = 0.0f;
            for (int r = 0; r < eff_k; ++r) {
                sum_w_seq += shfl_sync_w32(ord_s, r);
            }
            const int min_k = (eff_min_k < 1) ? 1 : ((eff_min_k > eff_k) ? eff_k : eff_min_k);
            int k_keep = eff_k;
            float kept_sum = sum_w_seq;
            if (sum_w_seq > 0.0f) {
                float cum = 0.0f;
                for (int r = 0; r < eff_k; ++r) {
                    cum += shfl_sync_w32(ord_s, r);
                    if (r + 1 >= min_k && (cum / sum_w_seq) >= eff_tau) {
                        k_keep = r + 1;
                        kept_sum = cum;
                        break;
                    }
                }
            }
            const float renorm_den = topk_renorm_full ? sum_w_seq : kept_sum;
            const float norm = routed_scale / fmaxf(renorm_den, 1e-20f);
            if (lane < k_keep) {
                ids_dst[lane] = ord_e;
                w_dst[lane] = wss_moe::wss_apply_phi(wss_phi_row, ord_e, ord_s * norm, num_experts);
            } else if (lane < top_k) {
                ids_dst[lane] = -1;
                w_dst[lane] = 0.0f;
            }
            return;
        }
    }

    const float norm = routed_scale / fmaxf(sum_sel_w, 1e-20f);
    if (lane < eff_k) {
        ids_dst[lane] = my_e;
        w_dst[lane] = wss_moe::wss_apply_phi(wss_phi_row, my_e, my_s * norm, num_experts);
    } else if (lane < top_k) {
        ids_dst[lane] = 0;
        w_dst[lane] = 0.0f;
    }
}

// Standalone 1-warp (32t) batch-aware singleton-only L1/tangent-sphere pruner
// for M in [2, 17], K <= 16 (total_pairs <= 272). Runs immediately before
// exl3_moe_group_experts so pruned slots (-1 / 0.0f) are omitted from active_experts.
__global__ __launch_bounds__(32)
void nemochonk_wss_moe_singleton_prune_kernel(
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    const half* __restrict__ wss_nu_row,
    int M,
    int num_experts,
    int top_k,
    int k_min,
    int d_lat,
    float z_sigma,
    float eps,
    const int32_t* __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;
    if (M < 2 || M > 17 || num_experts <= 0 || top_k <= 0 || top_k > 16 || eps <= 0.0f) {
        return;
    }
    const int total_pairs = M * top_k;
    if (total_pairs > EXL3_GRP_MAX_PAIRS) return;

    __shared__ int32_t s_ids[EXL3_GRP_MAX_PAIRS];
    __shared__ float   s_w[EXL3_GRP_MAX_PAIRS];
    __shared__ float   s_amp[EXL3_GRP_MAX_PAIRS];
    __shared__ uint8_t s_flags[EXL3_GRP_MAX_PAIRS];

    const int lane = threadIdx.x & 31;
    for (int p = lane; p < total_pairs; p += 32) {
        s_ids[p] = topk_ids[p];
        s_w[p] = topk_weights[p];
    }
    __syncwarp();

    wss_moe::wss_moe_singleton_prune_lds_w32(
        s_ids, s_w, s_amp, s_flags, wss_nu_row,
        M, num_experts, top_k, k_min, d_lat, z_sigma, eps, lane);

    for (int p = lane; p < total_pairs; p += 32) {
        topk_ids[p] = s_ids[p];
        topk_weights[p] = s_w[p];
    }
}

// Fused 1-CTA (128t) Router Top-K + Part 1 Wiener phi + Part 2 Singleton Prune +
// Exl3GroupPlanDev (+ optional overlapped WHT-128 PreRot).
// Keeps original w81_router_topk_and_moe_plan_kernel 100% untouched when WSS is off.
template <bool KDOWN, bool VEC4, bool FUSE_PREROT>
__global__ __launch_bounds__(128)
void w81_router_topk_and_moe_plan_wss_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    Exl3GroupPlanDev* __restrict__ plan,
    int M,
    int num_experts,
    int top_k,
    int max_group_m,
    const int32_t* __restrict__ d_early_stop,
    float topk_tau,
    int topk_min_k,
    float topk_tau_draft,
    int topk_min_k_draft,
    bool topk_renorm_full,
    const float* __restrict__ x_f32,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ x_rot_pairs,
    int L,
    const half* __restrict__ wss_phi_row,
    const half* __restrict__ wss_nu_row,
    float wss_singleton_eps,
    int wss_k_min,
    int wss_d_lat,
    float wss_z_sigma,
    uint32_t root_row_mask = 1u)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) return;
    if (M <= 0 || num_experts <= 0 || top_k <= 0 || plan == nullptr) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kFusedMaxPairs = 256;
    const int eff_k = (top_k < num_experts) ? top_k : num_experts;
    const int total_pairs = M * top_k;
    const int safe_pairs = (total_pairs < kFusedMaxPairs) ? total_pairs : kFusedMaxPairs;

    __shared__ alignas(16) int32_t s_ids[kFusedMaxPairs];
    __shared__ alignas(16) float   s_w[kFusedMaxPairs];
    __shared__ alignas(16) float   s_amp[kFusedMaxPairs];
    __shared__ alignas(16) uint8_t s_flags[kFusedMaxPairs];
    __shared__ alignas(16) int32_t s_uniq_e[kFusedMaxPairs];
    __shared__ alignas(16) int32_t s_uniq_cnt[kFusedMaxPairs];
    __shared__ alignas(16) int32_t s_uniq_pairs[kFusedMaxPairs][EXL3_GRP_MAX_M];
    __shared__ int32_t s_num_u;

    auto e_at = [lane](int j) noexcept -> int {
        return VEC4 ? ((j >> 2) * 128 + (lane << 2) + (j & 3)) : (lane + j * 32);
    };

    // Stage 1: top-K selection + inline Wiener-Sphere shrinkage phi[moe_idx, eid].
    for (int m = warp; m < M; m += 4) {
        const float* row =
            router_logits + static_cast<size_t>(m) * static_cast<size_t>(num_experts);
        float sc[16];
        uint32_t sel_key[16];
        if constexpr (VEC4) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int base_e = g * 128 + (lane << 2);
                const float4 lv = *reinterpret_cast<const float4*>(row + base_e);
                const float4 bv = router_biases
                    ? *reinterpret_cast<const float4*>(router_biases + base_e)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float larr[4] = {lv.x, lv.y, lv.z, lv.w};
                const float barr[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int j = g * 4 + c;
                    if (bias_on_logits) {
                        const float s = sigmoid_safe(larr[c] + barr[c]);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s);
                    } else {
                        const float s = sigmoid_safe(larr[c]);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s + barr[c]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + j * 32;
                if (e < num_experts) {
                    const float b = router_biases ? router_biases[e] : 0.0f;
                    if (bias_on_logits) {
                        const float s = sigmoid_safe(row[e] + b);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s);
                    } else {
                        const float s = sigmoid_safe(row[e]);
                        sc[j] = s;
                        sel_key[j] = router_float_order_key(s + b);
                    }
                } else {
                    sc[j] = 0.0f;
                    sel_key[j] = 0u;
                }
            }
        }

        uint64_t gpack[2];
        float gsc[2];
        uint32_t gidx_packed = 0u;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint64_t np = 0ULL;
            float ns = 0.0f;
            int nj = -1;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int j = g * 8 + c;
                const uint32_t kj = sel_key[j];
                if (kj != 0u) {
                    const uint32_t inv_e = 0xFFFFFFFFu - static_cast<uint32_t>(e_at(j));
                    const uint64_t pj = (static_cast<uint64_t>(kj) << 32) | inv_e;
                    if (pj > np) {
                        np = pj;
                        ns = sc[j];
                        nj = j;
                    }
                }
            }
            gpack[g] = np;
            gsc[g] = ns;
            gidx_packed |= (static_cast<uint32_t>(nj & 0xFF) << (g * 8));
        }

        int bg = (gpack[1] > gpack[0]) ? 1 : 0;
        uint64_t lpack = gpack[bg];
        float lbs = gsc[bg];
        int32_t my_e = 0;
        float my_s = 0.0f;
        float sum_sel_w = 0.0f;

        for (int k = 0; k < eff_k; ++k) {
            uint32_t b_hi = static_cast<uint32_t>(lpack >> 32);
            uint32_t b_lo = static_cast<uint32_t>(lpack);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t o_hi = shfl_xor_sync_w32(b_hi, off);
                const uint32_t o_lo = shfl_xor_sync_w32(b_lo, off);
                if (o_hi > b_hi || (o_hi == b_hi && o_lo > b_lo)) {
                    b_hi = o_hi;
                    b_lo = o_lo;
                }
            }
            const uint64_t best_pack = (static_cast<uint64_t>(b_hi) << 32) | b_lo;
            const int win_lane = (best_pack != 0ULL)
                ? (__ffs(static_cast<int>(warp_ballot32(lpack == best_pack))) - 1)
                : -1;
            const float bs = (win_lane >= 0) ? shfl_sync_w32(lbs, win_lane) : 0.0f;
            const int32_t be = (win_lane >= 0)
                ? static_cast<int32_t>(0xFFFFFFFFu - b_lo)
                : num_experts;
            if (lane == k) {
                my_e = be;
                my_s = bs;
            }
            sum_sel_w += bs;
            if (k + 1 < eff_k && lane == win_lane) {
                const int lbj = static_cast<int>((gidx_packed >> (bg * 8)) & 0xFFu);
                const int base_j = bg * 8;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int j = base_j + c;
                    if (j == lbj) sel_key[j] = 0u;
                }
                uint64_t np = 0ULL;
                float ns = 0.0f;
                int nj = 0xFF;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int j = base_j + c;
                    const uint32_t kj = sel_key[j];
                    if (kj != 0u) {
                        const uint32_t inv_e = 0xFFFFFFFFu - static_cast<uint32_t>(e_at(j));
                        const uint64_t pj = (static_cast<uint64_t>(kj) << 32) | inv_e;
                        if (pj > np) {
                            np = pj;
                            ns = sc[j];
                            nj = j;
                        }
                    }
                }
                gpack[bg] = np;
                gsc[bg] = ns;
                const uint32_t clear_mask = ~(0xFFu << (bg * 8));
                gidx_packed = (gidx_packed & clear_mask) |
                              (static_cast<uint32_t>(nj & 0xFF) << (bg * 8));
                bg = (gpack[1] > gpack[0]) ? 1 : 0;
                lpack = gpack[bg];
                lbs = gsc[bg];
            }
        }

        int32_t out_e = 0;
        float out_w = 0.0f;
        bool kdown_applied = false;
        if constexpr (KDOWN) {
            const bool is_draft_row = (m < 32 ? (((root_row_mask >> m) & 1u) == 0u) : true) && (topk_tau_draft < 0.9999f);
            const float eff_tau = is_draft_row ? topk_tau_draft : topk_tau;
            const int eff_min_k = is_draft_row ? topk_min_k_draft : topk_min_k;
            if (eff_tau < 0.9999f) {
                kdown_applied = true;
                int rank = (lane < eff_k) ? 0 : -1;
                for (int i = 0; i < eff_k; ++i) {
                    const float oi = shfl_sync_w32(my_s, i);
                    const int32_t oe = shfl_sync_w32(my_e, i);
                    if (lane < eff_k &&
                        (oi > my_s ||
                         (oi == my_s && (oe < my_e || (oe == my_e && i < lane))))) {
                        ++rank;
                    }
                }
                float ord_s = 0.0f;
                int32_t ord_e = -1;
                for (int i = 0; i < eff_k; ++i) {
                    const float ws = shfl_sync_w32(my_s, i);
                    const int32_t we = shfl_sync_w32(my_e, i);
                    const int rk = shfl_sync_w32(rank, i);
                    if (lane == rk) {
                        ord_s = ws;
                        ord_e = we;
                    }
                }
                float sum_w_seq = 0.0f;
                for (int r = 0; r < eff_k; ++r) {
                    sum_w_seq += shfl_sync_w32(ord_s, r);
                }
                const int min_k = (eff_min_k < 1) ? 1 : ((eff_min_k > eff_k) ? eff_k : eff_min_k);
                int k_keep = eff_k;
                float kept_sum = sum_w_seq;
                if (sum_w_seq > 0.0f) {
                    float cum = 0.0f;
                    for (int r = 0; r < eff_k; ++r) {
                        cum += shfl_sync_w32(ord_s, r);
                        if (r + 1 >= min_k && (cum / sum_w_seq) >= eff_tau) {
                            k_keep = r + 1;
                            kept_sum = cum;
                            break;
                        }
                    }
                }
                const float renorm_den = topk_renorm_full ? sum_w_seq : kept_sum;
                const float norm = routed_scale / fmaxf(renorm_den, 1e-20f);
                if (lane < k_keep) {
                    out_e = ord_e;
                    out_w = wss_moe::wss_apply_phi(wss_phi_row, ord_e, ord_s * norm, num_experts);
                } else {
                    out_e = -1;
                    out_w = 0.0f;
                }
            }
        }
        if (!kdown_applied) {
            const float norm = routed_scale / fmaxf(sum_sel_w, 1e-20f);
            if (lane < eff_k) {
                out_e = my_e;
                out_w = wss_moe::wss_apply_phi(wss_phi_row, my_e, my_s * norm, num_experts);
            } else {
                out_e = 0;
                out_w = 0.0f;
            }
        }

        if (lane < top_k) {
            const int pidx = m * top_k + lane;
            if (pidx < kFusedMaxPairs) {
                s_ids[pidx] = out_e;
                s_w[pidx] = out_w;
            }
        }
    }
    __syncthreads();

    // Stage 1.5: Optional batch-aware singleton-only pruning before building plan & PreRot.
    if (wss_singleton_eps > 0.0f && M >= 2 && total_pairs <= kFusedMaxPairs && top_k <= 16) {
        if (warp == 0) {
            wss_moe::wss_moe_singleton_prune_lds_w32(
                s_ids, s_w, s_amp, s_flags, wss_nu_row,
                M, num_experts, top_k, wss_k_min, wss_d_lat, wss_z_sigma, wss_singleton_eps, lane);
        }
        __syncthreads();
    }

    // Flush final (possibly Wiener-shrunk & singleton-pruned) topk_ids/topk_weights.
    for (int p = tid; p < safe_pairs; p += 128) {
        topk_ids[p] = s_ids[p];
        topk_weights[p] = s_w[p];
    }

    // Stage 2: Warp 0 builds compacted Exl3GroupPlanDev skipping every pruned (-1) entry.
    if (warp == 0) {
        const uint32_t lower = (1u << lane) - 1u;
        const int c_hi = (max_group_m < EXL3_GRP_MAX_M) ? max_group_m : EXL3_GRP_MAX_M;
        int num_u = 0;
        int n1 = 0, nm = 0, ns = 0;

        if (safe_pairs <= 128) {
            int32_t my_e0 = -1, my_e1 = -1, my_e2 = -1, my_e3 = -1;
            int32_t my_c0 = 0, my_c1 = 0, my_c2 = 0, my_c3 = 0;
            int32_t my_p0 = -1, my_p1 = -1, my_p2 = -1, my_p3 = -1;

            if (safe_pairs <= 64) {
                for (int p = 0; p < safe_pairs; ++p) {
                    const int e = s_ids[p];
                    if (e < 0 || e >= num_experts) continue;
                    int found_u = -1;
                    const uint32_t m0 = warp_ballot32(my_e0 == e && my_c0 < max_group_m);
                    if (m0 != 0u) {
                        const int l = __ffs(static_cast<int>(m0)) - 1;
                        found_u = l;
                        if (lane == l) { s_uniq_pairs[found_u][my_c0] = p; ++my_c0; }
                    } else if (num_u > 32) {
                        const uint32_t m1 = warp_ballot32(my_e1 == e && my_c1 < max_group_m);
                        if (m1 != 0u) {
                            const int l = __ffs(static_cast<int>(m1)) - 1;
                            found_u = 32 + l;
                            if (lane == l) { s_uniq_pairs[found_u][my_c1] = p; ++my_c1; }
                        }
                    }
                    if (found_u < 0 && num_u < kFusedMaxPairs) {
                        const int l = num_u & 31;
                        if (lane == l) {
                            if (num_u < 32) { my_e0 = e; my_c0 = 1; my_p0 = p; }
                            else            { my_e1 = e; my_c1 = 1; my_p1 = p; }
                            s_uniq_pairs[num_u][0] = p;
                        }
                        ++num_u;
                    }
                }
            } else {
                for (int p = 0; p < safe_pairs; ++p) {
                    const int e = s_ids[p];
                    if (e < 0 || e >= num_experts) continue;
                    int found_u = -1;
                    const uint32_t m0 = warp_ballot32(my_e0 == e && my_c0 < max_group_m);
                    if (m0 != 0u) {
                        const int l = __ffs(static_cast<int>(m0)) - 1;
                        found_u = l;
                        if (lane == l) { s_uniq_pairs[found_u][my_c0] = p; ++my_c0; }
                    } else if (num_u > 32) {
                        const uint32_t m1 = warp_ballot32(my_e1 == e && my_c1 < max_group_m);
                        if (m1 != 0u) {
                            const int l = __ffs(static_cast<int>(m1)) - 1;
                            found_u = 32 + l;
                            if (lane == l) { s_uniq_pairs[found_u][my_c1] = p; ++my_c1; }
                        } else if (num_u > 64) {
                            const uint32_t m2 = warp_ballot32(my_e2 == e && my_c2 < max_group_m);
                            if (m2 != 0u) {
                                const int l = __ffs(static_cast<int>(m2)) - 1;
                                found_u = 64 + l;
                                if (lane == l) { s_uniq_pairs[found_u][my_c2] = p; ++my_c2; }
                            } else if (num_u > 96) {
                                const uint32_t m3 = warp_ballot32(my_e3 == e && my_c3 < max_group_m);
                                if (m3 != 0u) {
                                    const int l = __ffs(static_cast<int>(m3)) - 1;
                                    found_u = 96 + l;
                                    if (lane == l) { s_uniq_pairs[found_u][my_c3] = p; ++my_c3; }
                                }
                            }
                        }
                    }
                    if (found_u < 0 && num_u < kFusedMaxPairs) {
                        const int bank = num_u >> 5;
                        const int l = num_u & 31;
                        if (lane == l) {
                            if (bank == 0)      { my_e0 = e; my_c0 = 1; my_p0 = p; }
                            else if (bank == 1) { my_e1 = e; my_c1 = 1; my_p1 = p; }
                            else if (bank == 2) { my_e2 = e; my_c2 = 1; my_p2 = p; }
                            else                { my_e3 = e; my_c3 = 1; my_p3 = p; }
                            s_uniq_pairs[num_u][0] = p;
                        }
                        ++num_u;
                    }
                }
            }

            if (lane < num_u) { s_uniq_e[lane] = my_e0; s_uniq_cnt[lane] = my_c0; }
            if (32 + lane < num_u) { s_uniq_e[32 + lane] = my_e1; s_uniq_cnt[32 + lane] = my_c1; }
            if (safe_pairs > 64) {
                if (64 + lane < num_u) { s_uniq_e[64 + lane] = my_e2; s_uniq_cnt[64 + lane] = my_c2; }
                if (96 + lane < num_u) { s_uniq_e[96 + lane] = my_e3; s_uniq_cnt[96 + lane] = my_c3; }
            }

            auto emit_u1 = [&](int base_u, int32_t my_e, int32_t my_c, int32_t my_p) {
                const int u = base_u + lane;
                const bool valid = (u < num_u);
                const uint32_t m1 = warp_ballot32(valid && my_c == 1);
                if (valid && my_c == 1) {
                    const int o1 = n1 + __popc(m1 & lower);
                    plan->uniq1_e[o1] = my_e;
                    plan->uniq1_pair[o1] = my_p;
                }
                n1 += __popc(m1);
            };
            emit_u1(0, my_e0, my_c0, my_p0);
            if (num_u > 32) emit_u1(32, my_e1, my_c1, my_p1);
            if (safe_pairs > 64) {
                if (num_u > 64) emit_u1(64, my_e2, my_c2, my_p2);
                if (num_u > 96) emit_u1(96, my_e3, my_c3, my_p3);
            }

            for (int c = c_hi; c >= 1; --c) {
                auto emit_c = [&](int base_u, int32_t my_c) {
                    const int u = base_u + lane;
                    const bool valid = (u < num_u);
                    const uint32_t mc = warp_ballot32(valid && my_c == c);
                    if (valid && my_c == c) {
                        const int rank = __popc(mc & lower);
                        plan->uniq_sorted_idx[ns + rank] = u;
                        if (c >= 2 && (nm + rank) < (EXL3_GRP_MAX_PAIRS / 2)) {
                            plan->uniq_m_idx[nm + rank] = u;
                        }
                    }
                    const int pop = __popc(mc);
                    ns += pop;
                    if (c >= 2) nm += pop;
                };
                emit_c(0, my_c0);
                if (num_u > 32) emit_c(32, my_c1);
                if (safe_pairs > 64) {
                    if (num_u > 64) emit_c(64, my_c2);
                    if (num_u > 96) emit_c(96, my_c3);
                }
            }
        } else {
            for (int p = 0; p < safe_pairs; ++p) {
                const int e = s_ids[p];
                if (e < 0 || e >= num_experts) continue;
                int found_u = -1;
                for (int base_u = 0; base_u < num_u; base_u += 32) {
                    const int u = base_u + lane;
                    const bool hit = (u < num_u) && (s_uniq_e[u] == e) && (s_uniq_cnt[u] < max_group_m);
                    const uint32_t mb = warp_ballot32(hit);
                    if (mb != 0u) {
                        const int l = __ffs(static_cast<int>(mb)) - 1;
                        found_u = base_u + l;
                        if (lane == l) {
                            const int c = s_uniq_cnt[found_u];
                            s_uniq_pairs[found_u][c] = p;
                            s_uniq_cnt[found_u] = c + 1;
                        }
                        break;
                    }
                }
                if (found_u < 0 && num_u < kFusedMaxPairs) {
                    if (lane == 0) {
                        s_uniq_e[num_u] = e;
                        s_uniq_cnt[num_u] = 1;
                        s_uniq_pairs[num_u][0] = p;
                    }
                    ++num_u;
                }
                __syncwarp();
            }

            for (int base_u = 0; base_u < num_u; base_u += 32) {
                const int u = base_u + lane;
                const bool valid = (u < num_u);
                const int32_t uc = valid ? s_uniq_cnt[u] : 0;
                const uint32_t m1 = warp_ballot32(valid && uc == 1);
                if (valid && uc == 1) {
                    const int o1 = n1 + __popc(m1 & lower);
                    plan->uniq1_e[o1] = s_uniq_e[u];
                    plan->uniq1_pair[o1] = s_uniq_pairs[u][0];
                }
                n1 += __popc(m1);
            }

            for (int c = c_hi; c >= 1; --c) {
                for (int base_u = 0; base_u < num_u; base_u += 32) {
                    const int u = base_u + lane;
                    const bool valid = (u < num_u);
                    const int32_t uc = valid ? s_uniq_cnt[u] : 0;
                    const uint32_t mc = warp_ballot32(valid && uc == c);
                    if (valid && uc == c) {
                        const int rank = __popc(mc & lower);
                        plan->uniq_sorted_idx[ns + rank] = u;
                        if (c >= 2 && (nm + rank) < (EXL3_GRP_MAX_PAIRS / 2)) {
                            plan->uniq_m_idx[nm + rank] = u;
                        }
                    }
                    const int pop = __popc(mc);
                    ns += pop;
                    if (c >= 2) nm += pop;
                }
            }
        }

        if (lane == 0) {
            plan->num_uniq = num_u;
            plan->num_uniq1 = n1;
            plan->num_uniq_m = nm;
            s_num_u = num_u;
        }
        if constexpr (FUSE_PREROT) {
            for (int u = lane; u < num_u; u += 32) {
                plan->uniq_e[u] = s_uniq_e[u];
                plan->uniq_cnt[u] = s_uniq_cnt[u];
            }
            const int n_i4 = num_u * 2;
            const int4* src_i4 = reinterpret_cast<const int4*>(s_uniq_pairs);
            int4* dst_i4 = reinterpret_cast<int4*>(plan->uniq_pairs);
            for (int i = lane; i < n_i4; i += 32) {
                dst_i4[i] = src_i4[i];
            }
        }
    }

    if constexpr (FUSE_PREROT) {
        if (warp >= 1 && x_f32 != nullptr && experts != nullptr && x_rot_pairs != nullptr && L > 0) {
            const int k_blks = L >> 7;
            const int total_blks = safe_pairs * k_blks;
            for (int idx = warp - 1; idx < total_blks; idx += 3) {
                const int pair = idx / k_blks;
                const int kb = idx - pair * k_blks;
                const int e = s_ids[pair];
                if (e < 0 || e >= num_experts) continue;
                const Exl3MoeExpertDev& ex = experts[e];
                if (ex.w1_trellis == nullptr || ex.w1_suh == nullptr) continue;

                const int tok = pair / top_k;
                const int col = (kb << 7) + (lane << 2);
                const float4 xf = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
                const uint2 sv = *reinterpret_cast<const uint2*>(as_global(ex.w1_suh + col));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

                float v0 = xf.x * __low2float(s0);
                float v1 = xf.y * __high2float(s0);
                float v2 = xf.z * __low2float(s1);
                float v3 = xf.w * __high2float(s1);
                wht128_warp_f32(v0, v1, v2, v3, lane);

                uint2 ov;
                const half2 o0 = __floats2half2_rn(v0, v1);
                const half2 o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(
                    x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L) + col) = ov;
            }
        }
    } else {
        __syncthreads();
        const int num_u = s_num_u;
        for (int u = tid; u < num_u; u += 128) {
            plan->uniq_e[u] = s_uniq_e[u];
            plan->uniq_cnt[u] = s_uniq_cnt[u];
        }
        const int n_i4 = num_u * 2;
        const int4* src_i4 = reinterpret_cast<const int4*>(s_uniq_pairs);
        int4* dst_i4 = reinterpret_cast<int4*>(plan->uniq_pairs);
        for (int i = tid; i < n_i4; i += 128) {
            dst_i4[i] = src_i4[i];
        }
    }
}

void launch_wss_router_topk(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    const half* wss_phi_row,
    int32_t* topk_ids,
    float* topk_weights,
    int M,
    int num_experts,
    int top_k,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    uint32_t root_row_mask)
{
    if (M <= 0 || num_experts <= 0 || top_k <= 0) return;
    if (num_experts > 512 || top_k > 16) {
        throw std::runtime_error(
            "WSS-MoE launch_wss_router_topk requires num_experts <= 512 and top_k <= 16");
    }
    static const float moe_topk_tau = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_TAU");
        if (!s || !s[0]) return 1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 1.0f;
        return std::clamp(v, 0.5f, 1.0f);
    }();
    static const int moe_topk_min_k = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_MIN_K");
        if (!s || !s[0]) return 6;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) return 6;
        return static_cast<int>(std::clamp<long>(v, 4L, 10L));
    }();
    static const float moe_topk_tau_draft = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_TAU_DRAFT");
        if (!s || !s[0]) return 1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 1.0f;
        return std::clamp(v, 0.5f, 1.0f);
    }();
    static const int moe_topk_min_k_draft = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_MIN_K_DRAFT");
        if (!s || !s[0]) return 6;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) return 6;
        return static_cast<int>(std::clamp<long>(v, 3L, 10L));
    }();
    static const bool moe_topk_renorm_full = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_RENORM_MODE");
        return s && std::strtol(s, nullptr, 10) == 1;
    }();

    const int eff_k = std::min(top_k, num_experts);
    const bool any_draft_row = (M < 32) ? (((root_row_mask & ((1u << M) - 1u)) != ((1u << M) - 1u))) : true;
    const bool apply_kdown = ((moe_topk_tau < 0.9999f) ||
                              (moe_topk_tau_draft < 0.9999f && any_draft_row)) &&
                             (M <= 17) && (eff_k >= 8);
    const int blocks = (M <= 8) ? M : ((M + 7) / 8);
    const int threads = (M <= 8) ? 32 : 256;
    const bool vec4_ok = (num_experts == 512) &&
        (((reinterpret_cast<uintptr_t>(router_logits) |
           reinterpret_cast<uintptr_t>(router_biases)) & 15u) == 0u);

    if (apply_kdown) {
        if (vec4_ok) {
            nemochonk_router_topk_w32_e512_wss_kernel<true, true><<<blocks, threads, 0, stream>>>(
                router_logits, router_biases, bias_on_logits, routed_scale, wss_phi_row,
                topk_ids, topk_weights, M, num_experts, top_k, d_early_stop,
                moe_topk_tau, moe_topk_min_k, moe_topk_tau_draft, moe_topk_min_k_draft,
                moe_topk_renorm_full, root_row_mask);
        } else {
            nemochonk_router_topk_w32_e512_wss_kernel<true, false><<<blocks, threads, 0, stream>>>(
                router_logits, router_biases, bias_on_logits, routed_scale, wss_phi_row,
                topk_ids, topk_weights, M, num_experts, top_k, d_early_stop,
                moe_topk_tau, moe_topk_min_k, moe_topk_tau_draft, moe_topk_min_k_draft,
                moe_topk_renorm_full, root_row_mask);
        }
    } else if (vec4_ok) {
        nemochonk_router_topk_w32_e512_wss_kernel<false, true><<<blocks, threads, 0, stream>>>(
            router_logits, router_biases, bias_on_logits, routed_scale, wss_phi_row,
            topk_ids, topk_weights, M, num_experts, top_k, d_early_stop,
            moe_topk_tau, moe_topk_min_k, moe_topk_tau_draft, moe_topk_min_k_draft,
            moe_topk_renorm_full, root_row_mask);
    } else {
        nemochonk_router_topk_w32_e512_wss_kernel<false, false><<<blocks, threads, 0, stream>>>(
            router_logits, router_biases, bias_on_logits, routed_scale, wss_phi_row,
            topk_ids, topk_weights, M, num_experts, top_k, d_early_stop,
            moe_topk_tau, moe_topk_min_k, moe_topk_tau_draft, moe_topk_min_k_draft,
            moe_topk_renorm_full, root_row_mask);
    }
}

void launch_wss_moe_singleton_prune(
    int32_t* topk_ids,
    float* topk_weights,
    const half* wss_nu_row,
    int M,
    int num_experts,
    int top_k,
    int k_min,
    int d_lat,
    float z_sigma,
    float eps,
    const int32_t* d_early_stop,
    cudaStream_t stream)
{
    if (!topk_ids || !topk_weights || M < 2 || M > 17 ||
        num_experts <= 0 || top_k <= 0 || top_k > 16 ||
        (M * top_k) > EXL3_GRP_MAX_PAIRS || !std::isfinite(eps) || eps <= 0.0f) {
        return;
    }
    const float clamped_eps = std::clamp(eps, 0.0f, wss_moe::kWssMoeMaxSingletonEps);
    nemochonk_wss_moe_singleton_prune_kernel<<<1, 32, 0, stream>>>(
        topk_ids, topk_weights, wss_nu_row, M, num_experts, top_k,
        std::max(1, k_min), d_lat, z_sigma, clamped_eps, d_early_stop);
}

void launch_w81_router_topk_and_moe_plan_wss(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    Exl3GroupPlanDev* plan,
    int M,
    int num_experts,
    int top_k,
    int grp_max_m,
    const int32_t* d_early_stop,
    bool fuse_prerot,
    const float* x_f32,
    const Exl3MoeExpertDev* experts,
    half* x_rot_pairs,
    int L,
    const half* wss_phi_row,
    const half* wss_nu_row,
    float wss_singleton_eps,
    int wss_k_min,
    int wss_d_lat,
    float wss_z_sigma,
    cudaStream_t stream,
    uint32_t root_row_mask)
{
    if (M <= 0 || num_experts <= 0 || top_k <= 0 || plan == nullptr) return;
    static const float moe_topk_tau = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_TAU");
        if (!s || !s[0]) return 1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 1.0f;
        return std::clamp(v, 0.5f, 1.0f);
    }();
    static const int moe_topk_min_k = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_MIN_K");
        if (!s || !s[0]) return 6;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) return 6;
        return static_cast<int>(std::clamp<long>(v, 4L, 10L));
    }();
    static const float moe_topk_tau_draft = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_TAU_DRAFT");
        if (!s || !s[0]) return 1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 1.0f;
        return std::clamp(v, 0.5f, 1.0f);
    }();
    static const int moe_topk_min_k_draft = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_MIN_K_DRAFT");
        if (!s || !s[0]) return 6;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) return 6;
        return static_cast<int>(std::clamp<long>(v, 3L, 10L));
    }();
    static const bool moe_topk_renorm_full = []() {
        const char* s = hf::env::get("NEFON_MOE_TOPK_RENORM_MODE");
        return s && std::strtol(s, nullptr, 10) == 1;
    }();

    const int eff_k = std::min(top_k, num_experts);
    const bool any_draft_row = (M < 32) ? (((root_row_mask & ((1u << M) - 1u)) != ((1u << M) - 1u))) : true;
    const bool apply_kdown = ((moe_topk_tau < 0.9999f) ||
                              (moe_topk_tau_draft < 0.9999f && any_draft_row)) &&
                             (M <= 17) && (eff_k >= 8);
    const bool vec4_ok = (num_experts == 512) &&
        (((reinterpret_cast<uintptr_t>(router_logits) |
           reinterpret_cast<uintptr_t>(router_biases)) & 15u) == 0u);
    const bool do_prerot =
        fuse_prerot && x_f32 != nullptr && experts != nullptr && x_rot_pairs != nullptr &&
        L > 0 && ((L & 127) == 0);
    const float clamped_eps = (std::isfinite(wss_singleton_eps) && wss_singleton_eps > 0.0f)
        ? std::clamp(wss_singleton_eps, 0.0f, wss_moe::kWssMoeMaxSingletonEps) : 0.0f;

    auto dispatch = [&]<bool KDOWN, bool VEC4, bool PREROT>() {
        w81_router_topk_and_moe_plan_wss_kernel<KDOWN, VEC4, PREROT><<<1, 128, 0, stream>>>(
            router_logits, router_biases, bias_on_logits, routed_scale,
            topk_ids, topk_weights, plan,
            M, num_experts, top_k, grp_max_m, d_early_stop,
            moe_topk_tau, moe_topk_min_k, moe_topk_tau_draft, moe_topk_min_k_draft,
            moe_topk_renorm_full,
            PREROT ? x_f32 : nullptr,
            PREROT ? experts : nullptr,
            PREROT ? x_rot_pairs : nullptr,
            PREROT ? L : 0,
            wss_phi_row, wss_nu_row, clamped_eps, std::max(1, wss_k_min), wss_d_lat, wss_z_sigma,
            root_row_mask);
    };

    if (do_prerot) {
        if (vec4_ok) {
            if (apply_kdown) dispatch.template operator()<true, true, true>();
            else             dispatch.template operator()<false, true, true>();
        } else {
            if (apply_kdown) dispatch.template operator()<true, false, true>();
            else             dispatch.template operator()<false, false, true>();
        }
    } else {
        if (vec4_ok) {
            if (apply_kdown) dispatch.template operator()<true, true, false>();
            else             dispatch.template operator()<false, true, false>();
        } else {
            if (apply_kdown) dispatch.template operator()<true, false, false>();
            else             dispatch.template operator()<false, false, false>();
        }
    }
}

} // namespace w81_gdp_router
} // namespace nemochonk
} // namespace hf
