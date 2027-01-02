// ============================================================================
// Pure-HIP gfx906 (Radeon Pro VII, Vega20, 60 CUs, Wave64, 16 GiB HBM2)
// Standalone Day-1 DSA-KV Remote-Attention Sidecar Kernels.
//
// ZERO rocBLAS / hipBLAS / hipBLASLt / gfx1100 dependencies.
// ZERO buffer_wbl2 / buffer_invl2 (not supported on gfx906!).
// Verified Vega20 coherency: global_load_* ... glc + s_waitcnt + buffer_wbinvl1_vol
// over hipHostMallocCoherent (fine-grain PCIe).
// ============================================================================

#include "pro7_dsa_kernels_gfx906.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

namespace hf {
namespace pro7_sidecar {
namespace {

// ---------------------------------------------------------------------------
// gfx906 Vega20 Device Primitives (No CDNA2/3-only instructions!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t pro7_memrealtime() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void pro7_sleep_2() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_sleep 2" ::: "memory");
#endif
}

__device__ __forceinline__ void pro7_sleep_1() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_sleep 1" ::: "memory");
#endif
}

__device__ __forceinline__ void pro7_sleep_32() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_sleep 32" ::: "memory");
#endif
}

__device__ __forceinline__ void pro7_sleep_127() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_sleep 127" ::: "memory");
#endif
}

__device__ __forceinline__ uint64_t pro7_sys_load_u64_acq(const uint64_t* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<uint64_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile uint64_t*>(p);
#endif
}

__device__ __forceinline__ uint32_t pro7_sys_load_u32_acq(const uint32_t* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void pro7_sys_store_u64_rel(uint64_t* p, uint64_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence_system();
#else
    *reinterpret_cast<volatile uint64_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint64_t pro7_agent_load_u64_acq(const uint64_t* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // gfx906 (Vega20) fix: ROCm 10.3 lowers AGENT-scope flat_load without glc/buffer_wbinvl1_vol,
    // causing WGs 1..59 to spin forever in per-CU L1 TCP cache! SYSTEM-scope forces glc +
    // s_waitcnt + buffer_wbinvl1_vol (hits HBM2 L2 for device addresses -> zero PCIe traffic).
    return __scoped_atomic_load_n(const_cast<uint64_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile uint64_t*>(p);
#endif
}

__device__ __forceinline__ void pro7_agent_store_u64_rel(uint64_t* p, uint64_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __threadfence();
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence();
#else
    *reinterpret_cast<volatile uint64_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t pro7_agent_load_u32_acq(const uint32_t* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // gfx906 (Vega20) fix: force glc + buffer_wbinvl1_vol so grid barrier reads fresh L2 d_bar_cnt.
    return __scoped_atomic_load_n(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ uint32_t pro7_agent_add_u32_acq_rel(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return atomicAdd(p, v);
#endif
}

// Signed 4xINT8 dot product -> v_dot4_i32_i8 on gfx906
__device__ __forceinline__ int32_t pro7_sdot4(int32_t a, int32_t b, int32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (i * 8)) & 0xFF);
        const int8_t sb = static_cast<int8_t>((b >> (i * 8)) & 0xFF);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
#endif
}

// Unsigned 8xUINT4 dot product -> v_dot8_u32_u4 on gfx906
__device__ __forceinline__ uint32_t pro7_udot8(uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_udot8(static_cast<int>(a), static_cast<int>(b), static_cast<int>(c), false);
#else
    uint32_t acc = c;
    for (int i = 0; i < 8; ++i) {
        const uint32_t ua = (a >> (i * 4)) & 0xFu;
        const uint32_t ub = (b >> (i * 4)) & 0xFu;
        acc += ua * ub;
    }
    return acc;
#endif
}

// Pack 4 raw unsigned nibbles (from uint16_t = 2 bytes) into 4 signed int8 values (2*u - 15).
__device__ __forceinline__ int32_t pro7_unpack_4nib_to_i8x4(uint32_t u16) noexcept {
    const int32_t b0 = static_cast<int32_t>((u16 & 0x000Fu) * 2u) - 15;
    const int32_t b1 = static_cast<int32_t>(((u16 >> 4) & 0x000Fu) * 2u) - 15;
    const int32_t b2 = static_cast<int32_t>(((u16 >> 8) & 0x000Fu) * 2u) - 15;
    const int32_t b3 = static_cast<int32_t>(((u16 >> 12) & 0x000Fu) * 2u) - 15;
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24);
}

__device__ __forceinline__ uint32_t pro7_pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0))
         | (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

// Single-instruction hardware 2^x (v_exp_f32 on gfx906, ~1 ULP accuracy, 0 branch!).
__device__ __forceinline__ float pro7_exp2_fast(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// Wave64 XOR butterfly reduction helpers.
__device__ __forceinline__ float pro7_wave64_sum(float v) noexcept {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

__device__ __forceinline__ float pro7_wave64_max(float v) noexcept {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 64));
    }
    return v;
}

// Interleaved 4-way Wave64 sum: batches 4 ds_bpermute / ds_swizzle per wait (3 waits vs 12)
// and interleaves DPP stages to eliminate s_nop stalls on gfx906!
__device__ __forceinline__ void pro7_wave64_sum4(float& a, float& b, float& c, float& d) noexcept {
    float pa = __shfl_xor(a, 32, 64);
    float pb = __shfl_xor(b, 32, 64);
    float pc = __shfl_xor(c, 32, 64);
    float pd = __shfl_xor(d, 32, 64);
    a += pa; b += pb; c += pc; d += pd;

    pa = __shfl_xor(a, 16, 64);
    pb = __shfl_xor(b, 16, 64);
    pc = __shfl_xor(c, 16, 64);
    pd = __shfl_xor(d, 16, 64);
    a += pa; b += pb; c += pc; d += pd;

    a += __shfl_xor(a, 8, 64);
    b += __shfl_xor(b, 8, 64);
    c += __shfl_xor(c, 8, 64);
    d += __shfl_xor(d, 8, 64);

    pa = __shfl_xor(a, 4, 64);
    pb = __shfl_xor(b, 4, 64);
    pc = __shfl_xor(c, 4, 64);
    pd = __shfl_xor(d, 4, 64);
    a += pa; b += pb; c += pc; d += pd;

    a += __shfl_xor(a, 2, 64);
    b += __shfl_xor(b, 2, 64);
    c += __shfl_xor(c, 2, 64);
    d += __shfl_xor(d, 2, 64);

    a += __shfl_xor(a, 1, 64);
    b += __shfl_xor(b, 1, 64);
    c += __shfl_xor(c, 1, 64);
    d += __shfl_xor(d, 1, 64);
}

__device__ __forceinline__ void pro7_wave64_sum16(
    float d0[4], float d1[4], float d2[4], float d3[4]) noexcept {
#pragma unroll
    for (int stage = 0; stage < 6; ++stage) {
        const int off = 32 >> stage;
        float p0[4], p1[4], p2[4], p3[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) p0[u] = __shfl_xor(d0[u], off, 64);
#pragma unroll
        for (int u = 0; u < 4; ++u) p1[u] = __shfl_xor(d1[u], off, 64);
#pragma unroll
        for (int u = 0; u < 4; ++u) p2[u] = __shfl_xor(d2[u], off, 64);
#pragma unroll
        for (int u = 0; u < 4; ++u) p3[u] = __shfl_xor(d3[u], off, 64);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            d0[u] += p0[u];
            d1[u] += p1[u];
            d2[u] += p2[u];
            d3[u] += p3[u];
        }
    }
}


// In-register normalized Wave64 FWHT_256 (64 lanes x 4 dims/lane, zero LDS!).
// Dim index for lane `l`, slot `i in [0..3]` is `d = l * 4 + i`.
__device__ __forceinline__ void pro7_wave64_fwht256_inplace(float v[4], int lane) noexcept {
    // Stage 1: stride 1 (intra-lane pairs: (0,1), (2,3))
    {
        const float a0 = v[0], b0 = v[1];
        const float a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    // Stage 2: stride 2 (intra-lane pairs: (0,2), (1,3))
    {
        const float a0 = v[0], b0 = v[2];
        const float a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    // Stages 3..8: cross-lane butterfly via Wave64 __shfl_xor (strides 4,8,16,32,64,128 -> lane off 1,2,4,8,16,32)
#pragma unroll
    for (int off = 1; off <= 32; off <<= 1) {
        const bool upper = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor(v[i], off, 64);
            v[i] = upper ? (partner - v[i]) : (v[i] + partner);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= (1.0f / 16.0f);
    }
}

__device__ __forceinline__ float pro7_step_f32_ulps_up2(float x) noexcept {
    if (!isfinite(x)) return x;
    uint32_t u = __float_as_uint(x);
    const bool neg = (u & 0x80000000u) != 0u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if ((u & 0x7FFFFFFFu) == 0u) u = 1u;
        else if (!neg) {
            ++u;
            if ((u & 0x7FFFFFFFu) == 0x7F800000u) break;
        } else {
            --u;
        }
    }
    return __uint_as_float(u);
}

// Fail-closed Box64 cold-block 0-FN upper bound (matches nemochonk_prefill_box64.cuh 1:1).
__device__ __forceinline__ bool pro7_box64_is_valid_full(const Box64Meta8& m) noexcept {
    if ((m.g_scale_flags[3] & kBoxFlagBuilt) == 0u) return false;
    if ((m.g_scale_flags[0] & kBoxFlagVaultedInf) != 0u) return false;
    if ((m.g_scale_flags[1] & kBoxFlagMutable) != 0u) return false;
    if ((m.g_scale_flags[2] & kBoxFlagSinkPin) != 0u) return false;
    return true;
}

__device__ __forceinline__ float pro7_box64_block_ub_0fn(
    const uint16_t* q_idx_row_fp16, // [4, 128]
    const float*    w_row,          // [4]
    const Box64Meta8& meta,
    const uint8_t*  minmax_128,
    float           extra_q_rel_err) noexcept
{
    constexpr float kInf = __builtin_huge_valf();
    constexpr float kMinNormal = 1.17549435e-38f;
    constexpr float kUnitRtz   = 1.19209290e-7f;
    constexpr float kGamma128  = (128.0f * kUnitRtz) / (1.0f - 128.0f * kUnitRtz);
    constexpr float kRelGuard  = 1.6e-5f;
    constexpr float kMaxDot    = 1.0e35f;
    constexpr float kMaxScore  = 3.0e38f;

    if (!pro7_box64_is_valid_full(meta)) return kInf;
    float mg[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        mg[g] = pro7_fp16_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
        if (!isfinite(mg[g]) || mg[g] < 0.0f) return kInf;
    }

    float kn2 = 0.0f;
    for (uint32_t d = 0; d < kIdxDim; ++d) {
        const uint8_t p = minmax_128[d];
        const uint32_t lo_n = p & 0xFu;
        const uint32_t hi_n = (p >> 4) & 0xFu;
        if (lo_n > hi_n) return kInf;
        const float sc = mg[d >> 5];
        const float kl = (static_cast<float>(lo_n) - 7.5f) * sc;
        const float kh = (static_cast<float>(hi_n) - 7.5f) * sc;
        const float mx = fmaxf(fabsf(kl), fabsf(kh));
        kn2 = fmaf(mx, mx, kn2);
    }
    if (!isfinite(kn2)) return kInf;
    const float k_norm = sqrtf(kn2) * (1.0f + kRelGuard);
    const float k_ne = k_norm * (1.0f + 1.0e-5f);

    float ub = 0.0f;
    float sum_abs_w = 0.0f;
    float extra_err = 0.0f;
    float awqn_sum = 0.0f;

    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const float wh = w_row[h];
        if (!isfinite(wh)) return kInf;
        if (wh == 0.0f) continue;
        const float aw = fabsf(wh);
        const uint32_t base = h * kIdxDim;

        float dot_ub = 0.0f, dot_lb = 0.0f, sum_abs = 0.0f, qn2 = 0.0f;
        for (uint32_t d = 0; d < kIdxDim; ++d) {
            const float qv = pro7_fp16_to_f32(q_idx_row_fp16[base + d]);
            if (!isfinite(qv)) return kInf;
            const uint8_t p = minmax_128[d];
            const float sc = mg[d >> 5];
            const float kl = (static_cast<float>(p & 0xFu) - 7.5f) * sc;
            const float kh = (static_cast<float>((p >> 4) & 0xFu) - 7.5f) * sc;
            const float t0 = qv * kl;
            const float t1 = qv * kh;
            dot_ub += fmaxf(t0, t1);
            dot_lb += fminf(t0, t1);
            sum_abs += fmaxf(fabsf(t0), fabsf(t1));
            qn2 = fmaf(qv, qv, qn2);
        }
        const float q_norm = sqrtf(qn2) * (1.0f + kRelGuard);
        const float s1 = q_norm * k_ne;
        const float s1_e = s1 * (1.0f + extra_q_rel_err);
        if (!isfinite(dot_ub) || !isfinite(dot_lb) || !isfinite(sum_abs) ||
            !isfinite(s1_e) || s1_e > kMaxDot || aw * s1_e > kMaxDot) {
            return kInf;
        }
        const float dot_e = fmaf(kGamma128, sum_abs, 128.0f * kMinNormal);
        const float vh = (wh > 0.0f) ? fmaxf(0.0f, dot_ub + dot_e)
                                     : fmaxf(0.0f, dot_lb - dot_e);
        ub = fmaf(wh, vh, ub);
        sum_abs_w = fmaf(aw, vh, sum_abs_w);
        awqn_sum = fmaf(aw, q_norm, awqn_sum);
        extra_err += aw * (extra_q_rel_err * s1 + fmaf(kGamma128, s1_e, 128.0f * kMinNormal));
    }

    ub += kRelGuard * (sum_abs_w + awqn_sum * k_norm) + extra_err * (1.0f + 1.0e-5f) + 16.0f * kMinNormal + 1.0e-6f;
    if (!isfinite(ub) || fabsf(ub) > kMaxScore) return kInf;
    return pro7_step_f32_ulps_up2(ub);
}

// W110-A: Cooperative Wave64 Box64 0-FN block pruner.
// All 64 lanes load 2 bytes each (1 single 128 B coalesced cache line!) of box64_minmax[blk],
// share k_norm across all M rows, reuse precomputed q_norm[m, h] from LDS, and use batched
// pro7_wave64_sum4. Returns true ONLY when EVERY row m in [0..M-1] is provably < thresh[m].
__device__ __forceinline__ bool pro7_box64_can_prune_wave64(
    uint32_t           M,
    const uint16_t*    q_idx_lds,     // [M, 4, 128] in LDS
    const float*       w_lds,         // [M, 4] in LDS
    const float*       q_norm_lds,    // [M, 4] precomputed ||q||_2 * (1 + kRelGuard), or +inf if non-finite
    const uint32_t*    thresh_m,      // [M] ordered score keys
    const Box64Meta8&  meta,
    const uint8_t*     minmax_128,
    float              extra_q_rel_err,
    uint32_t           lane) noexcept
{
    constexpr float kMinNormal = 1.17549435e-38f;
    constexpr float kUnitRtz   = 1.19209290e-7f;
    constexpr float kGamma128  = (128.0f * kUnitRtz) / (1.0f - 128.0f * kUnitRtz);
    constexpr float kRelGuard  = 1.6e-5f;
    constexpr float kMaxDot    = 1.0e35f;
    constexpr float kMaxScore  = 3.0e38f;

    if (!pro7_box64_is_valid_full(meta)) return false;
    float mg[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        mg[g] = pro7_fp16_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
        if (!isfinite(mg[g]) || mg[g] < 0.0f) return false;
    }

    // 1 single 128 B coalesced load across 64 lanes (2 dims/lane: d0 = 2*lane, d1 = 2*lane + 1).
    const uint16_t mm2 = reinterpret_cast<const uint16_t*>(minmax_128)[lane];
    const uint32_t p0 = mm2 & 0xFFu;
    const uint32_t p1 = (mm2 >> 8) & 0xFFu;
    const uint32_t lo0 = p0 & 0xFu, hi0 = (p0 >> 4) & 0xFu;
    const uint32_t lo1 = p1 & 0xFu, hi1 = (p1 >> 4) & 0xFu;
    if (__any(lo0 > hi0 || lo1 > hi1)) return false;

    const float sc = mg[lane >> 4]; // (2*lane) >> 5 == lane >> 4
    const float kl0 = (static_cast<float>(lo0) - 7.5f) * sc;
    const float kh0 = (static_cast<float>(hi0) - 7.5f) * sc;
    const float kl1 = (static_cast<float>(lo1) - 7.5f) * sc;
    const float kh1 = (static_cast<float>(hi1) - 7.5f) * sc;
    const float mx0 = fmaxf(fabsf(kl0), fabsf(kh0));
    const float mx1 = fmaxf(fabsf(kl1), fabsf(kh1));
    const float kn2 = pro7_wave64_sum(fmaf(mx0, mx0, mx1 * mx1));
    if (!isfinite(kn2)) return false;
    const float k_norm = sqrtf(kn2) * (1.0f + kRelGuard);
    const float k_ne = k_norm * (1.0f + 1.0e-5f);

    const uint32_t d0 = lane * 2u;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* wm = w_lds + m * kIdxHeads;
        const float* qnm = q_norm_lds + m * kIdxHeads;
        const uint16_t* qm = q_idx_lds + m * kIdxHeads * kIdxDim;

        float dub0 = 0.0f, dub1 = 0.0f, dub2 = 0.0f, dub3 = 0.0f;
        float dlb0 = 0.0f, dlb1 = 0.0f, dlb2 = 0.0f, dlb3 = 0.0f;
        float sab0 = 0.0f, sab1 = 0.0f, sab2 = 0.0f, sab3 = 0.0f;

        auto accum_head = [&](uint32_t h, float& dub, float& dlb, float& sab) {
            const uint32_t qpair = *reinterpret_cast<const uint32_t*>(qm + h * kIdxDim + d0);
            const float q0 = pro7_fp16_to_f32(static_cast<uint16_t>(qpair & 0xFFFFu));
            const float q1 = pro7_fp16_to_f32(static_cast<uint16_t>(qpair >> 16));
            const float a0 = q0 * kl0, b0 = q0 * kh0;
            const float a1 = q1 * kl1, b1 = q1 * kh1;
            dub = fmaxf(a0, b0) + fmaxf(a1, b1);
            dlb = fminf(a0, b0) + fminf(a1, b1);
            sab = fmaxf(fabsf(a0), fabsf(b0)) + fmaxf(fabsf(a1), fabsf(b1));
        };
        accum_head(0u, dub0, dlb0, sab0);
        accum_head(1u, dub1, dlb1, sab1);
        accum_head(2u, dub2, dlb2, sab2);
        accum_head(3u, dub3, dlb3, sab3);

        pro7_wave64_sum4(dub0, dub1, dub2, dub3);
        pro7_wave64_sum4(dlb0, dlb1, dlb2, dlb3);
        pro7_wave64_sum4(sab0, sab1, sab2, sab3);

        const float dubs[4] = {dub0, dub1, dub2, dub3};
        const float dlbs[4] = {dlb0, dlb1, dlb2, dlb3};
        const float sabs[4] = {sab0, sab1, sab2, sab3};

        float ub = 0.0f, sum_abs_w = 0.0f, extra_err = 0.0f, awqn_sum = 0.0f;
        bool bad = false;
#pragma unroll
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            const float wh = wm[h];
            if (!isfinite(wh)) { bad = true; break; }
            if (wh == 0.0f) continue;
            const float q_norm = qnm[h];
            if (!isfinite(q_norm)) { bad = true; break; }
            const float aw = fabsf(wh);
            const float s1 = q_norm * k_ne;
            const float s1_e = s1 * (1.0f + extra_q_rel_err);
            if (!isfinite(dubs[h]) || !isfinite(dlbs[h]) || !isfinite(sabs[h]) ||
                !isfinite(s1_e) || s1_e > kMaxDot || aw * s1_e > kMaxDot) {
                bad = true;
                break;
            }
            const float dot_e = fmaf(kGamma128, sabs[h], 128.0f * kMinNormal);
            const float vh = (wh > 0.0f) ? fmaxf(0.0f, dubs[h] + dot_e)
                                         : fmaxf(0.0f, dlbs[h] - dot_e);
            ub = fmaf(wh, vh, ub);
            sum_abs_w = fmaf(aw, vh, sum_abs_w);
            awqn_sum = fmaf(aw, q_norm, awqn_sum);
            extra_err += aw * (extra_q_rel_err * s1 + fmaf(kGamma128, s1_e, 128.0f * kMinNormal));
        }
        if (bad) return false;
        ub += kRelGuard * (sum_abs_w + awqn_sum * k_norm) + extra_err * (1.0f + 1.0e-5f)
            + 16.0f * kMinNormal + 1.0e-6f;
        if (!isfinite(ub) || fabsf(ub) > kMaxScore) return false;
        const float ub_up = pro7_step_f32_ulps_up2(ub);
        if (!isfinite(ub_up) || pro7_score_key(ub_up) >= thresh_m[m]) return false;
    }
    return true;
}

// Compute one token's INT4 DSA score using streaming single-head Q8 sdot4 (keeps VGPR <= 64!).
__device__ __forceinline__ float pro7_score_tok_i4_sdot4_fp16q(
    const uint8_t*  row72,
    const uint16_t* q_idx_fp16, // [4, 128]
    const float*    w_row) noexcept
{
    const uint32_t s01 = *reinterpret_cast<const uint32_t*>(row72 + 64);
    const uint32_t s23 = *reinterpret_cast<const uint32_t*>(row72 + 68);
    const float g_sc[4] = {
        pro7_fp16_to_f32(static_cast<uint16_t>(s01 & 0xFFFFu)),
        pro7_fp16_to_f32(static_cast<uint16_t>(s01 >> 16)),
        pro7_fp16_to_f32(static_cast<uint16_t>(s23 & 0xFFFFu)),
        pro7_fp16_to_f32(static_cast<uint16_t>(s23 >> 16)),
    };

    float total = 0.0f;
    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const uint16_t* qh = q_idx_fp16 + h * kIdxDim;
        float hdot = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int gbase = g * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = fmaxf(amax, fabsf(pro7_fp16_to_f32(qh[gbase + i])));
            }
            const float q_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            int32_t acc = 0;
            for (int j = 0; j < 8; ++j) {
                const uint16_t k_u16 = *reinterpret_cast<const uint16_t*>(row72 + g * 16 + j * 2);
                const int32_t k4 = pro7_unpack_4nib_to_i8x4(k_u16);
                const int d = gbase + j * 4;
                const int8_t q0 = static_cast<int8_t>(rintf(pro7_fp16_to_f32(qh[d + 0]) * inv_sc));
                const int8_t q1 = static_cast<int8_t>(rintf(pro7_fp16_to_f32(qh[d + 1]) * inv_sc));
                const int8_t q2 = static_cast<int8_t>(rintf(pro7_fp16_to_f32(qh[d + 2]) * inv_sc));
                const int8_t q3 = static_cast<int8_t>(rintf(pro7_fp16_to_f32(qh[d + 3]) * inv_sc));
                acc = pro7_sdot4(static_cast<int32_t>(pro7_pack_i8x4(q0, q1, q2, q3)), k4, acc);
            }
            hdot = fmaf(static_cast<float>(acc), g_sc[g] * (0.5f * q_sc), hdot);
        }
        total = fmaf(w_row[h], fmaxf(0.0f, hdot), total);
    }
    return total;
}

// Compute one token's INT4 DSA score using Q12 3-slice Horner v_dot8_u32_u4 (zero K unpacking!).
// q_i12 in [-2047..2047] -> q_u12 = q_i12 + 2048 = 256*q_hi + 16*q_mid + q_lo.
// sum q_i12*(u - 7.5) = (256*I_hi + 16*I_mid + I_lo) - 2048*sum(u) - 7.5*sum(q_i12).
__device__ __forceinline__ float pro7_score_tok_i4_q12_udot8_fp16q(
    const uint8_t*  row72,
    const uint16_t* q_idx_fp16,
    const float*    w_row) noexcept
{
    const uint32_t s01 = *reinterpret_cast<const uint32_t*>(row72 + 64);
    const uint32_t s23 = *reinterpret_cast<const uint32_t*>(row72 + 68);
    const float g_sc[4] = {
        pro7_fp16_to_f32(static_cast<uint16_t>(s01 & 0xFFFFu)),
        pro7_fp16_to_f32(static_cast<uint16_t>(s01 >> 16)),
        pro7_fp16_to_f32(static_cast<uint16_t>(s23 & 0xFFFFu)),
        pro7_fp16_to_f32(static_cast<uint16_t>(s23 >> 16)),
    };

    // Precompute unsigned key nibble sums per group once across all 4 heads!
    uint32_t k_sum[4] = {0u, 0u, 0u, 0u};
    for (int g = 0; g < 4; ++g) {
        const uint2 k0 = *reinterpret_cast<const uint2*>(row72 + g * 16 + 0);
        const uint2 k1 = *reinterpret_cast<const uint2*>(row72 + g * 16 + 8);
        uint32_t us = 0u;
        us = pro7_udot8(0x11111111u, k0.x, us);
        us = pro7_udot8(0x11111111u, k0.y, us);
        us = pro7_udot8(0x11111111u, k1.x, us);
        us = pro7_udot8(0x11111111u, k1.y, us);
        k_sum[g] = us;
    }

    float total = 0.0f;
    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const uint16_t* qh = q_idx_fp16 + h * kIdxDim;
        float hdot = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int gbase = g * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = fmaxf(amax, fabsf(pro7_fp16_to_f32(qh[gbase + i])));
            }
            const float q_sc = (amax > 0.0f) ? (amax * (1.0f / 2047.0f)) : 0.0f;
            const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            uint32_t i_hi = 0u, i_mid = 0u, i_lo = 0u;
            int32_t q_sum = 0;
            for (int w = 0; w < 4; ++w) {
                const uint32_t k_u4 = *reinterpret_cast<const uint32_t*>(row72 + g * 16 + w * 4);
                uint32_t q_hi = 0u, q_mid = 0u, q_lo = 0u;
                for (int n = 0; n < 8; ++n) {
                    int32_t qi = static_cast<int32_t>(rintf(pro7_fp16_to_f32(qh[gbase + w * 8 + n]) * inv_sc));
                    qi = (qi > 2047) ? 2047 : ((qi < -2047) ? -2047 : qi);
                    q_sum += qi;
                    const uint32_t qu = static_cast<uint32_t>(qi + 2048);
                    q_lo  |= (qu & 0xFu) << (n * 4);
                    q_mid |= ((qu >> 4) & 0xFu) << (n * 4);
                    q_hi  |= ((qu >> 8) & 0xFu) << (n * 4);
                }
                i_hi  = pro7_udot8(q_hi,  k_u4, i_hi);
                i_mid = pro7_udot8(q_mid, k_u4, i_mid);
                i_lo  = pro7_udot8(q_lo,  k_u4, i_lo);
            }
            const int32_t raw = static_cast<int32_t>((i_hi << 8) + (i_mid << 4) + i_lo)
                              - static_cast<int32_t>(k_sum[g] << 11);
            const int32_t exact2 = (raw << 1) - 15 * q_sum;
            hdot = fmaf(static_cast<float>(exact2), g_sc[g] * (0.5f * q_sc), hdot);
        }
        total = fmaf(w_row[h], fmaxf(0.0f, hdot), total);
    }
    return total;
}

// Fast-path Surprise-KV lookup (0 extra reads when pin_bitmap == 0).
__device__ __forceinline__ int32_t pro7_skv_lookup_slot(
    uint32_t        tok,
    const uint32_t* pin_bitmap,
    const uint32_t* sp_index,
    const uint8_t*  skv_pool,
    uint32_t        sp_table_cap,
    uint32_t        skv_slots,
    bool            dual_k8v8) noexcept
{
    if (!pin_bitmap || !sp_index || !skv_pool || sp_table_cap == 0u || skv_slots == 0u) return -1;
    if (((pin_bitmap[tok >> 5] >> (tok & 31u)) & 1u) == 0u) return -1;
    const uint32_t start = side_pool_bucket(tok, sp_table_cap);
    const uint32_t max_p = (sp_table_cap < kSkvMaxProbe) ? sp_table_cap : kSkvMaxProbe;
    for (uint32_t p = 0; p < max_p; ++p) {
        uint32_t idx = start + p;
        if (idx >= sp_table_cap) idx -= sp_table_cap;
        const uint32_t slot = sp_index[idx];
        if (slot == kSidePoolEmptySlot) return -1;
        if (slot >= skv_slots) continue;
        if (dual_k8v8) {
            const auto* rec = reinterpret_cast<const SkvDualK8v8*>(skv_pool + static_cast<uint64_t>(slot) * kSkvDualRowBytes);
            if ((rec->flags & kSkvFlagValid) != 0u && rec->tok_id == tok) return static_cast<int32_t>(slot);
        } else {
            const auto* rec = reinterpret_cast<const SkvResidualY1*>(skv_pool + static_cast<uint64_t>(slot) * kSkvResY1RowBytes);
            if ((rec->flags & kSkvFlagValid) != 0u && rec->tok_id == tok) return static_cast<int32_t>(slot);
        }
    }
    return -1;
}

// Branchless bit-exact 4-VALU EDEN Lloyd-Max 2-bit dequant (0 ds_bpermute, 0 LDS traffic).
__device__ __forceinline__ float pro7_lloyd2_fast(uint32_t code) noexcept {
    // 0 -> -1.5104176, 1 -> -0.4527800, 2 -> +0.4527800, 3 -> +1.5104176
    const uint32_t mag = (((code ^ (code >> 1)) & 1u) != 0u)
        ? 0x3ee7d2c8u   // __float_as_uint(0.4527800f)
        : 0x3fc1555du;  // __float_as_uint(1.5104176f)
    const uint32_t sgn = ((code & 2u) ^ 2u) << 30;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(mag | sgn);
#else
    return pro7_u32_to_f32(mag | sgn);
#endif
}

// Per-lane (4 contiguous dims = lane*4 + [0..3]) KV dequant from EDEN-K4V2 or Surprise-KV K8V8.
// lloyd4_lane holds pro7_lloyd4(lane) in lanes 0..15 for zero-load Wave64 register-file lookup!
__device__ __forceinline__ void pro7_load_kv4_lane(
    uint32_t        tok,
    int             lane,
    float           lloyd4_lane,
    const uint8_t*  k4v2,
    const uint32_t* pin_bitmap,
    const uint32_t* sp_index,
    const uint8_t*  skv_pool,
    uint32_t        sp_table_cap,
    uint32_t        skv_slots,
    uint32_t        flags,
    float           k_out[4],
    float           v_out[4],
    uint32_t&       hit_inc) noexcept
{
    const bool use_skv = (flags & kPro7FlagSurpriseKv) != 0u;
    const bool dual_k8v8 = (flags & kPro7FlagDualK8v8) != 0u;
    const bool use_eden = (flags & kPro7FlagEden) != 0u;
    const uint8_t* base = k4v2 + uint64_t{tok} * kK4V2RowBytes;

    const int32_t slot = use_skv
        ? pro7_skv_lookup_slot(tok, pin_bitmap, sp_index, skv_pool, sp_table_cap, skv_slots, dual_k8v8)
        : -1;

    if (slot >= 0) {
        if (lane == 0) ++hit_inc;
        if (dual_k8v8) {
            const auto* rec = reinterpret_cast<const SkvDualK8v8*>(skv_pool + static_cast<uint64_t>(slot) * kSkvDualRowBytes);
            const float ks = pro7_fp16_to_f32(rec->k8_scale_eff_fp16);
            const float vs = pro7_fp16_to_f32(rec->v8_scale_eff_fp16);
            const int d0 = lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k_out[i] = static_cast<float>(rec->k8[d0 + i]) * ks;
                v_out[i] = static_cast<float>(rec->v8[d0 + i]) * vs;
            }
        } else {
            const auto* rec = reinterpret_cast<const SkvResidualY1*>(skv_pool + static_cast<uint64_t>(slot) * kSkvResY1RowBytes);
            const float ks = pro7_fp16_to_f32(rec->k8_scale_eff_fp16);
            const float vs = pro7_fp16_to_f32(rec->v8_scale_eff_fp16);
            const uint16_t k_hi_w = *reinterpret_cast<const uint16_t*>(base + lane * 2);
            const uint16_t k_lo_w = *reinterpret_cast<const uint16_t*>(rec->k4_lo + lane * 2);
            const uint8_t  v_hi_b = base[128 + lane];
            const int d0 = lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t khi = static_cast<uint8_t>((k_hi_w >> (i * 4)) & 0xFu);
                const uint8_t klo = static_cast<uint8_t>((k_lo_w >> (i * 4)) & 0xFu);
                k_out[i] = static_cast<float>(y1_merge_k8(khi, klo)) * ks;
                const uint8_t vhi = static_cast<uint8_t>((v_hi_b >> (i * 2)) & 0x3u);
                const uint8_t vlo = unpack_u6(rec->v6_lo, static_cast<uint32_t>(d0 + i));
                v_out[i] = static_cast<float>(y1_merge_v8(vhi, vlo)) * vs;
            }
        }
        return;
    }

    // Fast path (98% of reads): direct EDEN-K4V2 (or uniform K4V2) load.
    const uint16_t k_word = *reinterpret_cast<const uint16_t*>(base + lane * 2);
    const uint8_t  v_byte = base[128 + lane];
    if (use_eden) {
        float ks = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(base + 192));
        float vs = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(base + 208));
        if (!isfinite(ks)) ks = 0.0f;
        if (!isfinite(vs)) vs = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int code4 = static_cast<int>((k_word >> (i * 4)) & 0xFu);
            k_out[i] = __shfl(lloyd4_lane, code4, 64) * ks;
            v_out[i] = pro7_lloyd2_fast((v_byte >> (i * 2)) & 0x3u) * vs;
        }
    } else {
        const int g = lane >> 3; // 8 groups of 32 dims -> 8 lanes per group
        float ks = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(base + 192 + g * 2));
        float vs = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(base + 208 + g * 2));
        float vz = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(base + 224 + g * 2));
        if (!isfinite(ks)) ks = 0.0f;
        if (!isfinite(vs)) vs = 0.0f;
        if (!isfinite(vz)) vz = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            k_out[i] = (static_cast<float>((k_word >> (i * 4)) & 0xFu) - 8.0f) * ks;
            v_out[i] = fmaf(static_cast<float>((v_byte >> (i * 2)) & 0x3u), vs, vz);
        }
    }
}

// Deadlock-free monotonic sense-counting cooperative grid barrier (gridDim.x <= 60).
// Zero counter clearing -> zero late-wakeup overwrite race; signed delta handles 2^32 wrap.
__device__ __forceinline__ void pro7_inv_l1_and_scache() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // Vega20 (gfx906): buffer_wbinvl1 invalidates ALL vector L1 (TCP) lines;
    // s_dcache_inv invalidates ALL scalar L1 (sL1D / SMEM K$) lines so uniform
    // scalar loads of d_cur_cmd, cmd_slots, d_num_slots, d_slot_stride never go stale!
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\tbuffer_wbinvl1\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void pro7_inv_vl1_only() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // Internal HBM2-only barrier invalidation: flushes all vector L1 (TCP) lines for
    // d_scores/d_hist/d_topk_ids/d_split_* without thrashing uniform sL1D (SMEM K$).
    asm volatile("s_waitcnt vmcnt(0)\n\tbuffer_wbinvl1" ::: "memory");
#endif
}

__device__ __forceinline__ void pro7_grid_barrier(uint32_t* d_bar_cnt, uint32_t& local_gen) noexcept {
    __syncthreads();
    __threadfence_system();
    ++local_gen;
    if (threadIdx.x == 0) {
        const uint32_t target = local_gen * gridDim.x;
        pro7_agent_add_u32_acq_rel(d_bar_cnt, 1u);
        uint32_t spins = 0u;
        while (static_cast<int32_t>(pro7_agent_load_u32_acq(d_bar_cnt) - target) < 0) {
            if (++spins > 16u) pro7_sleep_1();
#if defined(PRO7_CPU_TEST)
            ::pro7_emu_yield(); // CPU fiber emulator: cooperative spin (device ISA unchanged)
#endif
        }
    }
    __syncthreads();
    pro7_inv_l1_and_scache();
    __syncthreads();
}

__device__ __forceinline__ void pro7_grid_barrier_l2(uint32_t* d_bar_cnt, uint32_t& local_gen) noexcept {
    __syncthreads();
    __threadfence();
    ++local_gen;
    if (threadIdx.x == 0) {
        const uint32_t target = local_gen * gridDim.x;
        pro7_agent_add_u32_acq_rel(d_bar_cnt, 1u);
        uint32_t spins = 0u;
        while (static_cast<int32_t>(pro7_agent_load_u32_acq(d_bar_cnt) - target) < 0) {
            if (++spins > 16u) pro7_sleep_1();
#if defined(PRO7_CPU_TEST)
            ::pro7_emu_yield(); // CPU fiber emulator: cooperative spin (device ISA unchanged)
#endif
        }
    }
    __syncthreads();
    pro7_inv_vl1_only();
    __syncthreads();
}

// W110-A: Phase-disjoint LDS scratch for cooperative 16-token uint4 MQA split loader (5,120 B).
struct Pro7MqaTileScratch {
    alignas(16) uint4 kv[16][15]; // 3,840 B: 16 tokens x 240 B (15 x uint4/tok)
    int32_t           toks[256];  // 1,024 B: 256-token window (-1 if invalid/filtered)
    uint8_t           pinned[256];//   256 B: pre-checked Surprise-KV pin_bitmap flag
};

// Template-specialized sparse MQA split worker (4-token FlashAttention online softmax tile,
// register-file Lloyd-Max 4b+2b ds_bpermute lookups, and zero Surprise-KV overhead when UseSkv=false).
template <bool UseEden, bool UseSkv>
__device__ __forceinline__ void pro7_sparse_mqa_split_work_impl(
    uint32_t        m_row,
    uint32_t        split_id,
    uint32_t        n_splits,
    uint32_t        layer_idx,
    uint32_t        topk,
    const uint16_t* __restrict__ q_row_fp16,     // [16, 256]
    const int32_t*  __restrict__ topk_ids_row,   // [topk]
    const uint8_t*  __restrict__ k4v2,
    const uint32_t* __restrict__ pin_bitmap,
    const uint32_t* __restrict__ sp_index,
    const uint8_t*  __restrict__ skv_pool,
    uint32_t        sp_table_cap,
    uint32_t        skv_slots,
    uint32_t        flags,
    float*          __restrict__ split_m,        // [kPro7GridCtas, 16]
    float*          __restrict__ split_l,        // [kPro7GridCtas, 16]
    float*          __restrict__ split_o,        // [kPro7GridCtas, 16, 256]
    uint32_t*       __restrict__ skv_hits_out,
    uint32_t        global_split_idx,
    Pro7MqaTileScratch& mqa_sh,
    uint32_t        max_tok_excl) noexcept
{
    const uint32_t tid = threadIdx.x;
    const int wave = static_cast<int>(tid >> 6); // 0..3
    const int lane = static_cast<int>(tid & 63); // 0..63
    const uint32_t chunk = (topk + n_splits - 1u) / n_splits;
    const uint32_t beg = split_id * chunk;
    const uint32_t end = (beg + chunk < topk) ? (beg + chunk) : topk;

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    constexpr float kInvSqrtDLog2E = (1.0f / 16.0f) * kLog2E;
    uint32_t local_hits = 0u;

    // All four heads of a wave share the selected KV and token order.
    float queries[4][4], maxima[4], sums[4] = {}, outputs[4][4] = {};
#pragma unroll
    for (uint32_t h_off = 0u; h_off < 4u; ++h_off) {
        const uint32_t h = static_cast<uint32_t>(wave) + h_off * 4u;
        const uint16_t* qh = q_row_fp16 + h * kHeadDim;
        auto& qv = queries[h_off];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = pro7_fp16_to_f32(qh[lane * 4 + i]) * kInvSqrtDLog2E;
        }
        // P0 EDEN parity: q . (D_k * H_norm * k_hat_rot) == (H_norm * D_k * q) . k_hat_rot
        // (matches XTX dsa_sparse_mqa_k4v2_eden_d256_* kernels 1:1).
        if constexpr (UseEden) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] *= pro7_rademacher_sign(layer_idx, kEdenRoleKey, static_cast<uint32_t>(lane * 4 + i));
            }
            pro7_wave64_fwht256_inplace(qv, lane);
        }

        maxima[h_off] = -3.402823466e+38f;
    }

    const float lloyd4_lane = (UseEden && lane < 16) ? pro7_lloyd4(static_cast<uint32_t>(lane)) : 0.0f;
    const float lloyd2_lane = (UseEden && lane < 4) ? pro7_lloyd2_fast(static_cast<uint32_t>(lane)) : 0.0f;
    const uint4* __restrict__ k4v2_u4 = reinterpret_cast<const uint4*>(k4v2);
    const uint32_t load_s = tid / 15u;
    const uint32_t load_v = tid - load_s * 15u;
    const bool is_loader = (tid < 240u);

    auto dequant_lds_eden = [&](uint32_t s_idx, float kv[4], float vv[4]) noexcept {
        const uint8_t* lds_row = reinterpret_cast<const uint8_t*>(mqa_sh.kv[s_idx]);
        const uint16_t k_word = *reinterpret_cast<const uint16_t*>(lds_row + lane * 2);
        const uint8_t  v_byte = lds_row[128 + lane];
        float ks = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(lds_row + 192));
        float vs = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(lds_row + 208));
        if (!isfinite(ks)) ks = 0.0f;
        if (!isfinite(vs)) vs = 0.0f;
        // Batch all 8 ds_bpermute lookups together (replaces 44-VALU lloyd2_fast with 4 1-insn lookups!).
        const float k0 = __shfl(lloyd4_lane, static_cast<int>(k_word & 0xFu), 64);
        const float k1 = __shfl(lloyd4_lane, static_cast<int>((k_word >> 4) & 0xFu), 64);
        const float k2 = __shfl(lloyd4_lane, static_cast<int>((k_word >> 8) & 0xFu), 64);
        const float k3 = __shfl(lloyd4_lane, static_cast<int>((k_word >> 12) & 0xFu), 64);
        const float v0 = __shfl(lloyd2_lane, static_cast<int>(v_byte & 0x3u), 64);
        const float v1 = __shfl(lloyd2_lane, static_cast<int>((v_byte >> 2) & 0x3u), 64);
        const float v2 = __shfl(lloyd2_lane, static_cast<int>((v_byte >> 4) & 0x3u), 64);
        const float v3 = __shfl(lloyd2_lane, static_cast<int>((v_byte >> 6) & 0x3u), 64);
        kv[0] = k0 * ks; kv[1] = k1 * ks; kv[2] = k2 * ks; kv[3] = k3 * ks;
        vv[0] = v0 * vs; vv[1] = v1 * vs; vv[2] = v2 * vs; vv[3] = v3 * vs;
    };

    auto update_single_tok = [&](const float kv[4], const float vv[4]) noexcept {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d0 = fmaf(queries[0][i], kv[i], d0);
            d1 = fmaf(queries[1][i], kv[i], d1);
            d2 = fmaf(queries[2][i], kv[i], d2);
            d3 = fmaf(queries[3][i], kv[i], d3);
        }
        pro7_wave64_sum4(d0, d1, d2, d3);
        const float dots[4] = {d0, d1, d2, d3};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto& m_loc = maxima[j];
            auto& l_loc = sums[j];
            auto& o_loc = outputs[j];
            const float dot = dots[j];
            const float mn = fmaxf(m_loc, dot);
            const float corr = (l_loc > 0.0f) ? pro7_exp2_fast(m_loc - mn) : 0.0f;
            const float pw = pro7_exp2_fast(dot - mn);
            l_loc = fmaf(l_loc, corr, pw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_loc[i] = fmaf(pw, vv[i], o_loc[i] * corr);
            }
            m_loc = mn;
        }
    };

    // Process split in 256-token windows so all 256 threads load topk_ids (& optional pin_bitmap) in parallel!
    for (uint32_t w_beg = beg; w_beg < end; w_beg += 256u) {
        const uint32_t w_len = (w_beg + 256u < end) ? 256u : (end - w_beg);
        if (tid < w_len) {
            const int32_t tok_i = topk_ids_row[w_beg + tid];
            const bool ok = (tok_i >= 0) && (static_cast<uint32_t>(tok_i) < max_tok_excl);
            mqa_sh.toks[tid] = ok ? tok_i : -1;
            if constexpr (UseSkv) {
                uint8_t pin = 0u;
                if (ok) {
                    const uint32_t utok = static_cast<uint32_t>(tok_i);
                    pin = static_cast<uint8_t>((pin_bitmap[utok >> 5] >> (utok & 31u)) & 1u);
                }
                mqa_sh.pinned[tid] = pin;
            }
        } else {
            mqa_sh.toks[tid] = -1;
            if constexpr (UseSkv) mqa_sh.pinned[tid] = 0u;
        }
        __syncthreads();

        // Prologue: issue tile 0 (16 tokens x 15 uint4 = 240 threads) into reg_kv!
        uint4 reg_kv = make_uint4(0u, 0u, 0u, 0u);
        if (is_loader && load_s < w_len) {
            const int32_t t0_tok = mqa_sh.toks[load_s];
            if (t0_tok >= 0) {
                reg_kv = k4v2_u4[static_cast<uint64_t>(t0_tok) * 15ull + load_v];
            }
        }

        for (uint32_t t0 = 0u; t0 < w_len; t0 += 16u) {
            if (is_loader) mqa_sh.kv[load_s][load_v] = reg_kv;
            __syncthreads();

            // Software pipeline: immediately launch next tile's 3,840 B coalesced burst into reg_kv
            // overlapped with all 4 waves computing the current 16 tokens from LDS!
            const uint32_t t_next = t0 + 16u;
            if (is_loader && t_next + load_s < w_len) {
                const int32_t nt = mqa_sh.toks[t_next + load_s];
                if (nt >= 0) {
                    reg_kv = k4v2_u4[static_cast<uint64_t>(nt) * 15ull + load_v];
                }
            }

            const uint32_t tile_n = (t0 + 16u < w_len) ? 16u : (w_len - t0);
            uint32_t s = 0u;
            if constexpr (UseEden && !UseSkv) {
                // Fast path: 4-token FlashAttention-2 tile softmax (4x fewer o_loc rescales,
                // 4x batched ds_bpermute lookups, 1 ds_read_b128 for 4 token IDs, 0 pin_bitmap checks!).
                for (; s + 4u <= tile_n; s += 4u) {
                    const int4 tv = *reinterpret_cast<const int4*>(mqa_sh.toks + t0 + s);
                    if ((tv.x | tv.y | tv.z | tv.w) >= 0) {
                        uint16_t kw[4], ks16[4], vs16[4];
                        uint8_t  vb[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint8_t* lds_row = reinterpret_cast<const uint8_t*>(mqa_sh.kv[s + u]);
                            kw[u]   = *reinterpret_cast<const uint16_t*>(lds_row + lane * 2);
                            vb[u]   = lds_row[128 + lane];
                            ks16[u] = *reinterpret_cast<const uint16_t*>(lds_row + 192);
                            vs16[u] = *reinterpret_cast<const uint16_t*>(lds_row + 208);
                        }
                        float vv[4][4];
                        // Scale before the dot. Factoring ks out of the butterfly changes FP32 rounding.
                        float ks_arr[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float ks = pro7_fp16_to_f32(ks16[u]);
                            ks_arr[u] = isfinite(ks) ? ks : 0.0f;
                        }
                        float d0[4], d1[4], d2[4], d3[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            float vs = pro7_fp16_to_f32(vs16[u]);
                            if (!isfinite(vs)) vs = 0.0f;
                            const float k0 = __shfl(lloyd4_lane, static_cast<int>(kw[u] & 0xFu), 64) * ks_arr[u];
                            const float k1 = __shfl(lloyd4_lane, static_cast<int>((kw[u] >> 4) & 0xFu), 64) * ks_arr[u];
                            const float k2 = __shfl(lloyd4_lane, static_cast<int>((kw[u] >> 8) & 0xFu), 64) * ks_arr[u];
                            const float k3 = __shfl(lloyd4_lane, static_cast<int>((kw[u] >> 12) & 0xFu), 64) * ks_arr[u];
                            vv[u][0] = pro7_lloyd2_fast(vb[u] & 0x3u) * vs;
                            vv[u][1] = pro7_lloyd2_fast((vb[u] >> 2) & 0x3u) * vs;
                            vv[u][2] = pro7_lloyd2_fast((vb[u] >> 4) & 0x3u) * vs;
                            vv[u][3] = pro7_lloyd2_fast((vb[u] >> 6) & 0x3u) * vs;
                            d0[u] = fmaf(queries[0][3], k3, fmaf(queries[0][2], k2, fmaf(queries[0][1], k1, queries[0][0] * k0)));
                            d1[u] = fmaf(queries[1][3], k3, fmaf(queries[1][2], k2, fmaf(queries[1][1], k1, queries[1][0] * k0)));
                            d2[u] = fmaf(queries[2][3], k3, fmaf(queries[2][2], k2, fmaf(queries[2][1], k1, queries[2][0] * k0)));
                            d3[u] = fmaf(queries[3][3], k3, fmaf(queries[3][2], k2, fmaf(queries[3][1], k1, queries[3][0] * k0)));
                        }
                        pro7_wave64_sum16(d0, d1, d2, d3);
                        const float* d_rows[4] = {d0, d1, d2, d3};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            auto& m_loc = maxima[j];
                            auto& l_loc = sums[j];
                            auto& o_loc = outputs[j];
                            const float* dj = d_rows[j];
                            const float mn = fmaxf(m_loc, fmaxf(fmaxf(dj[0], dj[1]), fmaxf(dj[2], dj[3])));
                            const float corr = (l_loc > 0.0f) ? pro7_exp2_fast(m_loc - mn) : 0.0f;
                            const float p0 = pro7_exp2_fast(dj[0] - mn);
                            const float p1 = pro7_exp2_fast(dj[1] - mn);
                            const float p2 = pro7_exp2_fast(dj[2] - mn);
                            const float p3 = pro7_exp2_fast(dj[3] - mn);
                            l_loc = fmaf(l_loc, corr, (p0 + p1) + (p2 + p3));
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                o_loc[i] = fmaf(p3, vv[3][i], fmaf(p2, vv[2][i],
                                           fmaf(p1, vv[1][i], fmaf(p0, vv[0][i], o_loc[i] * corr))));
                            }
                            m_loc = mn;
                        }
                    } else {
                        const int32_t tids[4] = {tv.x, tv.y, tv.z, tv.w};
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if (tids[u] < 0) continue;
                            float kv[4], vv[4];
                            dequant_lds_eden(s + u, kv, vv);
                            update_single_tok(kv, vv);
                        }
                    }
                }
            }
            for (; s < tile_n; ++s) {
                const int32_t tok_i = mqa_sh.toks[t0 + s];
                if (tok_i < 0) continue;

                float kv[4], vv[4];
                if constexpr (UseSkv) {
                    if (mqa_sh.pinned[t0 + s] != 0u) {
                        uint32_t hinc = 0u;
                        pro7_load_kv4_lane(
                            static_cast<uint32_t>(tok_i), lane, lloyd4_lane, k4v2, pin_bitmap, sp_index,
                            skv_pool, sp_table_cap, skv_slots, flags, kv, vv, hinc);
                        local_hits += hinc;
                        update_single_tok(kv, vv);
                        continue;
                    }
                }
                if constexpr (UseEden) {
                    dequant_lds_eden(s, kv, vv);
                } else {
                    const uint8_t* lds_row = reinterpret_cast<const uint8_t*>(mqa_sh.kv[s]);
                    const uint16_t k_word = *reinterpret_cast<const uint16_t*>(lds_row + lane * 2);
                    const uint8_t  v_byte = lds_row[128 + lane];
                    const int g = lane >> 3;
                    float ks = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(lds_row + 192 + g * 2));
                    float vs = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(lds_row + 208 + g * 2));
                    float vz = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(lds_row + 224 + g * 2));
                    if (!isfinite(ks)) ks = 0.0f;
                    if (!isfinite(vs)) vs = 0.0f;
                    if (!isfinite(vz)) vz = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kv[i] = (static_cast<float>((k_word >> (i * 4)) & 0xFu) - 8.0f) * ks;
                        vv[i] = fmaf(static_cast<float>((v_byte >> (i * 2)) & 0x3u), vs, vz);
                    }
                }
                update_single_tok(kv, vv);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t h = static_cast<uint32_t>(wave) + j * 4u;
        const uint32_t out_slot = global_split_idx * kQHeads + h;
        if (lane == 0) {
            split_m[out_slot] = (sums[j] > 0.0f) ? (maxima[j] * kLn2) : -3.402823466e+38f;
            split_l[out_slot] = sums[j];
        }
        *reinterpret_cast<float4*>(split_o + static_cast<uint64_t>(out_slot) * kHeadDim + lane * 4) =
            make_float4(outputs[j][0], outputs[j][1], outputs[j][2], outputs[j][3]);
    }

    (void)m_row;
    if constexpr (UseSkv) {
        if (skv_hits_out && lane == 0 && wave == 0 && local_hits > 0u) {
            atomicAdd(skv_hits_out, local_hits);
        }
    }
}

__device__ __forceinline__ void pro7_sparse_mqa_split_work(
    uint32_t        m_row,
    uint32_t        split_id,
    uint32_t        n_splits,
    uint32_t        layer_idx,
    uint32_t        topk,
    const uint16_t* __restrict__ q_row_fp16,     // [16, 256]
    const int32_t*  __restrict__ topk_ids_row,   // [topk]
    const uint8_t*  __restrict__ k4v2,
    const uint32_t* __restrict__ pin_bitmap,
    const uint32_t* __restrict__ sp_index,
    const uint8_t*  __restrict__ skv_pool,
    uint32_t        sp_table_cap,
    uint32_t        skv_slots,
    uint32_t        flags,
    float*          __restrict__ split_m,        // [kPro7GridCtas, 16]
    float*          __restrict__ split_l,        // [kPro7GridCtas, 16]
    float*          __restrict__ split_o,        // [kPro7GridCtas, 16, 256]
    uint32_t*       __restrict__ skv_hits_out,
    uint32_t        global_split_idx,
    Pro7MqaTileScratch& mqa_sh,
    uint32_t        max_tok_excl = 0xFFFFFFFFu) noexcept
{
    const bool use_eden = (flags & kPro7FlagEden) != 0u;
    const bool skv_ready = ((flags & kPro7FlagSurpriseKv) != 0u) && pin_bitmap && sp_index &&
                           skv_pool && sp_table_cap > 0u && skv_slots > 0u;
    if (use_eden) {
        if (skv_ready) {
            pro7_sparse_mqa_split_work_impl<true, true>(
                m_row, split_id, n_splits, layer_idx, topk, q_row_fp16, topk_ids_row, k4v2,
                pin_bitmap, sp_index, skv_pool, sp_table_cap, skv_slots, flags,
                split_m, split_l, split_o, skv_hits_out, global_split_idx, mqa_sh, max_tok_excl);
        } else {
            pro7_sparse_mqa_split_work_impl<true, false>(
                m_row, split_id, n_splits, layer_idx, topk, q_row_fp16, topk_ids_row, k4v2,
                pin_bitmap, sp_index, skv_pool, sp_table_cap, skv_slots, flags,
                split_m, split_l, split_o, skv_hits_out, global_split_idx, mqa_sh, max_tok_excl);
        }
    } else {
        if (skv_ready) {
            pro7_sparse_mqa_split_work_impl<false, true>(
                m_row, split_id, n_splits, layer_idx, topk, q_row_fp16, topk_ids_row, k4v2,
                pin_bitmap, sp_index, skv_pool, sp_table_cap, skv_slots, flags,
                split_m, split_l, split_o, skv_hits_out, global_split_idx, mqa_sh, max_tok_excl);
        } else {
            pro7_sparse_mqa_split_work_impl<false, false>(
                m_row, split_id, n_splits, layer_idx, topk, q_row_fp16, topk_ids_row, k4v2,
                pin_bitmap, sp_index, skv_pool, sp_table_cap, skv_slots, flags,
                split_m, split_l, split_o, skv_hits_out, global_split_idx, mqa_sh, max_tok_excl);
        }
    }
}

// W121-B: Fp32Out stores the unrounded FP32 row to attn_out (really float[16, 256]), adds lse_shift and
// reports an empty selection as lse = -inf. The default instantiation is the unchanged FP16 path.
template <bool Fp32Out = false>
__device__ __forceinline__ void pro7_sparse_mqa_combine_row(
    uint32_t        global_split_base,
    uint32_t        n_splits,
    uint32_t        layer_idx,
    uint32_t        flags,
    const float*    __restrict__ split_m,
    const float*    __restrict__ split_l,
    const float*    __restrict__ split_o,
    uint16_t*       __restrict__ attn_out_fp16, // [16, 256]
    float*          __restrict__ lse_out, // [16]
    uint32_t        first_head_group = 0u,
    uint32_t        head_groups = 4u,
    float           lse_shift = 0.0f) noexcept
{
    const int wave = static_cast<int>(threadIdx.x >> 6);
    const int lane = static_cast<int>(threadIdx.x & 63);
    const uint32_t ulane = static_cast<uint32_t>(lane);
    const bool use_eden = (flags & kPro7FlagEden) != 0u;
    constexpr float kLog2E = 1.4426950408889634f;

    for (uint32_t h_off = first_head_group; h_off < first_head_group + head_groups; ++h_off) {
        const uint32_t h = static_cast<uint32_t>(wave) + h_off * 4u;
        float go[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gm = -3.402823466e+38f;
        float gl = 0.0f;

        if (n_splits <= 64u) {
            // W110-A fast path (100% of persistent & standalone calls, n_splits <= 60):
            // Parallel Wave64 load of split_m/l + 1-cycle parallel v_exp_f32 + float4 split_o loads!
            float my_sm = -3.402823466e+38f;
            float my_sl = 0.0f;
            if (ulane < n_splits) {
                const uint32_t slot = (global_split_base + ulane) * kQHeads + h;
                const float sl = split_l[slot];
                const float sm = split_m[slot];
                my_sl = sl;
                my_sm = (sl > 0.0f) ? sm : -3.402823466e+38f;
            }
            gm = pro7_wave64_max(my_sm);
            const float my_w = (my_sl > 0.0f) ? pro7_exp2_fast((my_sm - gm) * kLog2E) : 0.0f;
            gl = pro7_wave64_sum(my_sl * my_w);

            uint32_t s = 0u;
            for (; s + 4u <= n_splits; s += 4u) {
                const float w0 = __shfl(my_w, static_cast<int>(s + 0u), 64);
                const float w1 = __shfl(my_w, static_cast<int>(s + 1u), 64);
                const float w2 = __shfl(my_w, static_cast<int>(s + 2u), 64);
                const float w3 = __shfl(my_w, static_cast<int>(s + 3u), 64);
                const uint64_t b0 = static_cast<uint64_t>((global_split_base + s + 0u) * kQHeads + h) * kHeadDim + lane * 4;
                const uint64_t b1 = static_cast<uint64_t>((global_split_base + s + 1u) * kQHeads + h) * kHeadDim + lane * 4;
                const uint64_t b2 = static_cast<uint64_t>((global_split_base + s + 2u) * kQHeads + h) * kHeadDim + lane * 4;
                const uint64_t b3 = static_cast<uint64_t>((global_split_base + s + 3u) * kQHeads + h) * kHeadDim + lane * 4;
                const float4 o0 = *reinterpret_cast<const float4*>(split_o + b0);
                const float4 o1 = *reinterpret_cast<const float4*>(split_o + b1);
                const float4 o2 = *reinterpret_cast<const float4*>(split_o + b2);
                const float4 o3 = *reinterpret_cast<const float4*>(split_o + b3);
                go[0] = fmaf(o0.x, w0, fmaf(o1.x, w1, fmaf(o2.x, w2, fmaf(o3.x, w3, go[0]))));
                go[1] = fmaf(o0.y, w0, fmaf(o1.y, w1, fmaf(o2.y, w2, fmaf(o3.y, w3, go[1]))));
                go[2] = fmaf(o0.z, w0, fmaf(o1.z, w1, fmaf(o2.z, w2, fmaf(o3.z, w3, go[2]))));
                go[3] = fmaf(o0.w, w0, fmaf(o1.w, w1, fmaf(o2.w, w2, fmaf(o3.w, w3, go[3]))));
            }
            for (; s < n_splits; ++s) {
                const float ws = __shfl(my_w, static_cast<int>(s), 64);
                if (ws == 0.0f) continue;
                const uint64_t bs = static_cast<uint64_t>((global_split_base + s) * kQHeads + h) * kHeadDim + lane * 4;
                const float4 os = *reinterpret_cast<const float4*>(split_o + bs);
                go[0] = fmaf(os.x, ws, go[0]);
                go[1] = fmaf(os.y, ws, go[1]);
                go[2] = fmaf(os.z, ws, go[2]);
                go[3] = fmaf(os.w, ws, go[3]);
            }
        } else {
            for (uint32_t s = ulane; s < n_splits; s += 64u) {
                const uint32_t slot = (global_split_base + s) * kQHeads + h;
                if (split_l[slot] > 0.0f) gm = fmaxf(gm, split_m[slot]);
            }
            gm = pro7_wave64_max(gm);
            for (uint32_t s = 0u; s < n_splits; ++s) {
                const uint32_t slot = (global_split_base + s) * kQHeads + h;
                const float sl = split_l[slot];
                if (sl <= 0.0f) continue;
                const float w = pro7_exp2_fast((split_m[slot] - gm) * kLog2E);
                gl = fmaf(sl, w, gl);
                const float4 os = *reinterpret_cast<const float4*>(
                    split_o + static_cast<uint64_t>(slot) * kHeadDim + lane * 4);
                go[0] = fmaf(os.x, w, go[0]);
                go[1] = fmaf(os.y, w, go[1]);
                go[2] = fmaf(os.z, w, go[2]);
                go[3] = fmaf(os.w, w, go[3]);
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) go[i] *= inv_l;

        if (use_eden) {
            pro7_wave64_fwht256_inplace(go, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                go[i] *= pro7_rademacher_sign(layer_idx, kEdenRoleValue, static_cast<uint32_t>(lane * 4 + i));
            }
        }

        if constexpr (Fp32Out) {
            reinterpret_cast<float4*>(attn_out_fp16)[h * (kHeadDim / 4u) + ulane] =
                make_float4(go[0], go[1], go[2], go[3]);
            if (lane == 0) lse_out[h] = (gl > 0.0f) ? (gm + logf(gl) + lse_shift) : -__builtin_huge_valf();
            continue;
        }
        // Vectorized 64-bit coalesced store (flat_store_dwordx2 -> contiguous 512 B burst over PCIe)
        // instead of 4x non-contiguous 2-byte flat_store_short to hipHostMallocCoherent!
        const uint32_t h0 = static_cast<uint32_t>(pro7_f32_to_fp16(go[0]));
        const uint32_t h1 = static_cast<uint32_t>(pro7_f32_to_fp16(go[1]));
        const uint32_t h2 = static_cast<uint32_t>(pro7_f32_to_fp16(go[2]));
        const uint32_t h3 = static_cast<uint32_t>(pro7_f32_to_fp16(go[3]));
        *reinterpret_cast<uint2*>(attn_out_fp16 + h * kHeadDim + lane * 4) =
            make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        if (lane == 0) lse_out[h] = (gl > 0.0f) ? (gm + logf(gl)) : -3.402823466e+38f;
    }
}

// Each wave owns a contiguous interval. Inclusive scan in descending bin order.
__device__ __forceinline__ uint32_t pro7_wave_prefix(uint32_t x, uint32_t lane) {
    for (int d = 1; d < 64; d <<= 1) {
        const uint32_t y = __shfl_up(x, d, 64);
        if (lane >= static_cast<uint32_t>(d)) x += y;
    }
    return x;
}

// Phase-disjoint LDS arena: scan/Q8, radix selection, and MQA split tiles never overlap in time,
// keeping total Pro7SharedScratch strictly <= 32 KiB on Vega20!
union Pro7PhaseScratch {
    struct {
        // W143-D: alias q_idx_fp16 (Q12 path only) with {q8, q_sc} (Q8 path only)
        // so Pro7SharedScratch stays <= 32,768 B at kMaxDecodeM = 12 (0 B LDS growth).
        union {
            alignas(16) uint16_t q_idx_fp16[kMaxDecodeM * kIdxHeads * kIdxDim];
            struct {
                alignas(16) int8_t q8[kMaxDecodeM * kIdxHeads * kIdxDim];
                float              q_sc[kMaxDecodeM * kIdxHeads * 4u];
            };
        };
        float                w[kMaxDecodeM * kIdxHeads];
        float                q_norm[kMaxDecodeM * kIdxHeads];
        uint32_t             thresh[kMaxDecodeM];
        union {
            alignas(16) uint4 rows4[4][288]; // 18,432 B: 4 waves x 64 tok x 72 B
            uint2             rows[4][64 * 9];
            uint32_t          sample[256];
        };
    } scan;
    struct {
        uint32_t indices[4][960];     // 15,360 B: Pass-1 surviving token indices
        union {                       // Phase-disjoint: bins[2048] is live only during Pass 0,
            uint32_t keys_cache[4][960];  // keys_cache only from Pass 1 on (0 HBM2 reads in P2 & scatter!)
            uint32_t bins[kPro7RadixMaxBins]; // 8,192 B: 6d0bb2f Pass-0 LDS histogram (cap stays 960!)
        };
        uint32_t sums[4];
        uint32_t chosen[3];           // [0]=prefix, [1]=rank, [2]=bucket_freq (diagnostic)
    } sel;
    Pro7MqaTileScratch mqa;           // 5,120 B: cooperative 16-token uint4 MQA split loader
    struct {
        uint32_t bad;
        float    gm[4];
    } b64;
    // Wave-109 Track C phase-disjoint scratch (0 B LDS growth vs rows[256][9] = 18,432 B!)
    struct {
        Pro7ShadowHeadReqHdr req;
        Pro7ShadowHeadRspHdr rsp;
        float                wave_red[4];
    } sh_head;
    struct {
        Pro7FouB4ReqHdr req_hdr;
        Pro7FouB4Rsp    rsp;
        float           wave_red[4];
        float           dots10[10];
        uint32_t        csum_ok;
    } fou;
    struct {
        Pro7LiveMemProbeReqHdr   probe_hdr;
        Pro7LiveMemProbeRsp      probe_rsp;
        Pro7LiveMemAttnReqHdr    attn_hdr;
        Pro7LiveMemCardSpan      spans[kLiveMemMaxTopKCards];
        Pro7BcbdTombstoneOverlay tomb;
        uint16_t                 q_key_fp16[256];
        float                    q_norm_inv;
    } lmem;
    // W121-B: the overlay must survive the whole slab scan, so it lives beside the scan tile.
    struct {
        Pro7LiveMemAttnReqHdr    hdr;
        Pro7LiveMemCardSpan      window;
        Pro7BcbdTombstoneOverlay tomb;
        alignas(16) int8_t       q8[kMaxDecodeM * kIdxHeads * kIdxDim];
        float                    q_sc[kMaxDecodeM * kIdxHeads * 4u];
        float                    w[kMaxDecodeM * kIdxHeads];
        alignas(16) uint2        rows[4][64 * 9];
    } repo;
    struct {
        Pro7Ttt20StepReq  ttt_req;
        Pro7MultimodalReq mm_req;
    } bres;
};

// Per-command uniform scalar context held in LDS so every __noinline__ phase helper takes
// ONLY 1 argument (Pro7SharedScratch&), eliminating AMDGPU SGPR call-boundary spills -> 0 spills!
struct Pro7PollCtx {
    Pro7GpuMailbox*        d_mailbox;
    const Pro7DeviceState* st;
    uint8_t*               d_qo_cmd_slab;
    uint8_t*               d_qo_rsp_slab;
    uint8_t*               d_append_slab;
    uint64_t               qo_slab_bytes;
    uint64_t               append_slab_bytes;
    uint64_t               idle_backoff_ticks;
    uint64_t               deep_idle_ticks;
    uint64_t               my_epoch;
    uint64_t               cmd_head;
    uint64_t               rsp_tail;
    uint64_t               t_start;
    Pro7DecodeTicks        ticks;
    uint32_t               dual_k8v8;
    uint32_t               cur_num_slots;
    uint32_t               cur_slot_stride;
    uint32_t               local_gen;
    // Per-command outputs
    uint32_t               status;
    uint32_t               rsp_bytes;
    uint32_t               rsp_aux;
    uint64_t               rsp_reserved;
    // Per-command DSA dispatch base pointers (reloaded per iteration to avoid LICM SGPR pressure)
    uint32_t               dsa_layer;
    uint32_t               it_slot;
    uint32_t               it_tok_base;
    uint32_t               it_m;
    uint32_t               it_past;
    uint32_t               it_topk;
    uint32_t               it_flags;
    uint32_t               it_aux;
    uint32_t               it_use_stash;
    uint32_t               it_act_blks;
    uint32_t               it_eff_topk;
    uint32_t               app_n_tok;
    uint32_t               app_n_skv;
    const uint16_t*        it_q_attn;
    const uint16_t*        it_q_idx;
    const float*           it_w_proj;
    uint16_t*              it_a_out;
    float*                 it_l_out;
};

// Unified LDS arena shared across persistent-poller phases (< 32 KiB).
struct Pro7SharedScratch {
    Pro7PhaseScratch     tile;
    union {
        Pro7BatchSlotsHdr bhdr;
        Pro7SlotwiseHdr   swhdr;
    };
    Pro7PollCtx          ctx;
};
static_assert(sizeof(Pro7SharedScratch) <= 32768u, "gfx906 LDS must remain <= 32,768 B");

inline constexpr uint32_t kPro7CountsOff  = 3u * kMaxDecodeM * kPro7RadixMaxBins; // 73,728 at M=12
static_assert(kPro7CountsOff + 2u * kMaxDecodeM <= 2u * kPro7GridCtas * kPro7RadixMaxBins - kMaxDecodeM,
              "d_hist ghist+counts must not collide with thresh_buf/active_blocks");

// Return-less fire-and-forget global L2 atomicAdd on gfx906 (no glc, no v_mbcnt optimizer bloat!).
__device__ __forceinline__ void pro7_l2_add_nortn(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("global_atomic_add %0, %1, off" :: "v"(p), "v"(v) : "memory");
#else
    atomicAdd(p, v);
#endif
}

// W112-B: Bloat-free 2-peel Wave64 ballot-coalesced L2 histogram increment.
// Collapses ReLU zeros (bin=1024 in Pass 0, bin=0 in Pass 1/2!) AND dominant exponent buckets
// into 1-2 scalar fire-and-forget global_atomic_add ops (zero v_mbcnt, zero s_mul, zero LDS conflicts!).
template <bool AlwaysActive = false>
__device__ __forceinline__ void pro7_l2_hist_add_wave64(
    uint32_t* __restrict__ ghist, bool active, uint32_t bin, uint32_t lane) noexcept
{
    uint64_t rem = AlwaysActive ? ~0ull : __ballot(active);
    if constexpr (!AlwaysActive) {
        if (!rem) return;
    }
    const uint32_t l0 = AlwaysActive ? 0u : static_cast<uint32_t>(__ffsll(static_cast<long long>(rem)) - 1);
    const uint32_t b0 = __shfl(bin, static_cast<int>(l0), 64);
    const uint64_t m0 = AlwaysActive ? __ballot(bin == b0) : __ballot(active && bin == b0);
    if (lane == l0) pro7_l2_add_nortn(&ghist[b0], static_cast<uint32_t>(__popcll(m0)));
    rem &= ~m0;
    if (!rem) return;
    const uint32_t l1 = static_cast<uint32_t>(__ffsll(static_cast<long long>(rem)) - 1);
    const uint32_t b1 = __shfl(bin, static_cast<int>(l1), 64);
    const uint64_t m1 = AlwaysActive ? __ballot(bin != b0 && bin == b1)
                                     : __ballot(active && bin != b0 && bin == b1);
    if (lane == l1) pro7_l2_add_nortn(&ghist[b1], static_cast<uint32_t>(__popcll(m1)));
    const bool left = AlwaysActive ? (bin != b0 && bin != b1)
                                   : (active && bin != b0 && bin != b1);
    if (left) pro7_l2_add_nortn(&ghist[bin], 1u);
}

// W111-B: Fast bin-0 collapse + 1-peel Wave64 ballot-aggregated LDS histogram increment.
// Collapses ReLU 0.0f scores in 3 insns (0 shuffles) and any non-zero plateau in 1 peel,
// while halving serialized ballot/ffsll/branch overhead on dispersed bins.
__device__ __forceinline__ void pro7_hist_add_wave64(
    uint32_t* bins, bool active, uint32_t bin, uint32_t lane) noexcept
{
    uint64_t rem = __ballot(active);
    if (!rem) return;
    const uint64_t m0z = __ballot(active && bin == 0u);
    if (m0z) {
        if (lane == static_cast<uint32_t>(__ffsll(static_cast<long long>(m0z)) - 1)) {
            atomicAdd(&bins[0], static_cast<uint32_t>(__popcll(m0z)));
        }
        rem &= ~m0z;
        if (!rem) return;
    }
    const uint32_t l0 = static_cast<uint32_t>(__ffsll(static_cast<long long>(rem)) - 1);
    const uint32_t b0 = __shfl(bin, static_cast<int>(l0), 64);
    const uint64_t m0 = __ballot(active && bin != 0u && bin == b0);
    if (lane == l0) atomicAdd(&bins[b0], static_cast<uint32_t>(__popcll(m0)));
    if (active && bin != 0u && bin != b0) atomicAdd(&bins[bin], 1u);
}

// Fast 256-thread descending prefix select reading directly from L2 ghist[p][m][0..nbins-1]
// via 1-2 coalesced 128-bit uint4 loads/thread (zero LDS bins[2048] array, zero extra sync!).
template <uint32_t NBins>
__device__ __forceinline__ void pro7_select_ghist_prefix(
    const uint32_t* __restrict__ ghist,
    uint32_t t, uint32_t lane, uint32_t w,
    uint32_t prefix_in, uint32_t shift, uint32_t rank_in,
    uint32_t sums[4], uint32_t chosen[3]) noexcept
{
    static_assert(NBins == 2048u || NBins == 1024u, "NBins must be 2048 or 1024");
    constexpr uint32_t kN4 = NBins >> 2;
    const uint4* __restrict__ g4 = reinterpret_cast<const uint4*>(ghist);
    uint32_t local_f[8];
    uint32_t thr_sum = 0u;
    if constexpr (NBins == 2048u) {
        const uint4 hi = g4[kN4 - 1u - t * 2u];
        const uint4 lo = g4[kN4 - 2u - t * 2u];
        local_f[0] = hi.w; local_f[1] = hi.z; local_f[2] = hi.y; local_f[3] = hi.x;
        local_f[4] = lo.w; local_f[5] = lo.z; local_f[6] = lo.y; local_f[7] = lo.x;
        thr_sum = (hi.w + hi.z + hi.y + hi.x) + (lo.w + lo.z + lo.y + lo.x);
    } else {
        const uint4 hi = g4[kN4 - 1u - t];
        local_f[0] = hi.w; local_f[1] = hi.z; local_f[2] = hi.y; local_f[3] = hi.x;
        thr_sum = hi.w + hi.z + hi.y + hi.x;
    }
    constexpr uint32_t kChunk = NBins >> 8;
    uint32_t thr_end = pro7_wave_prefix(thr_sum, lane);
    if (lane == 63u) sums[w] = thr_end;
    __syncthreads();
    for (uint32_t a = 0u; a < w; ++a) thr_end += sums[a];
    const uint32_t thr_beg = thr_end - thr_sum;
    if (thr_end >= rank_in && thr_beg < rank_in) {
        uint32_t running = thr_beg;
#pragma unroll
        for (uint32_t c = 0u; c < kChunk; ++c) {
            const uint32_t freq = local_f[c];
            if (running + freq >= rank_in) {
                const uint32_t bin = (NBins - 1u) - (t * kChunk + c);
                chosen[0] = prefix_in | (bin << shift);
                chosen[1] = rank_in - running;
                chosen[2] = freq;
                break;
            }
            running += freq;
        }
    }
    __syncthreads();
}

// 3-pass high-radix selection: 11-bit [31:21] -> 11-bit [20:10] -> 10-bit [9:0].
// W114-A: 100.0% bit-identical Top-K set AND exact ascending token order vs 6d0bb2f on every
// distribution, while keeping the W112 select speed-ups that are provably exact:
//   1. Pass 0 is rebuilt INSIDE select from d_scores with 6d0bb2f's proven LDS bins[2048]
//      histogram. The W112 "fused ghist[0]" moved this histogram into the scan hot loop as
//      25+21 fire-and-forget global_atomic_add per 64-token block (ISA-verified) = the 1.8x
//      scan regression (258->467 us M=4, 157->270 us M=2). The scan is byte-identical to
//      6d0bb2f again; ghist[0] is zeroed by the scan before its final barrier (0 extra barrier).
//   2. bins[2048] (8,192 B) is only live during Pass 0 and keys_cache[4][960] only from Pass 1
//      on, so they alias one phase-disjoint LDS union: cap stays 960 with 0 B LDS growth
//      (tile.sel = 30,748 B, identical to W112/W113).
//   3. Pass-1 compaction and Pass-2 histogram keep W112's direct L2 atomics (only on the few
//      survivors, never on the full key stream) + coalesced uint4 ghist readback.
//   4. W112 alignment fix on (keys + begin): rows m=1,2,3 stay 128-bit vectorized at odd
//      max_tokens = 6,201,031 (6d0bb2f ran them scalar).
//   5. NO unique_cut / fast_cnt early-exit (W112): its atomicAdd scatter order was arbitrary
//      (not ascending) and each row executed a different number of grid-barrier generations.
//      Every row now runs exactly 5 generations (P0 flush, P1, P2, count, scatter): always
//      symmetric across all 60 CTAs for every M and every distribution.
//   6. Scatter is 6d0bb2f's exact 2-pass count + ascending-order scatter (ids[] == 6d0bb2f).
__device__ __forceinline__ void pro7_select(
    const Pro7DeviceState* st, uint32_t M, uint32_t past, uint32_t hot, bool causal,
    uint32_t stride, uint32_t k, Pro7PhaseScratch& tile, uint32_t& gen) {
    const uint32_t t = threadIdx.x, lane = t & 63u, w = t >> 6;
    const uint32_t m = blockIdx.x % M;
    const uint32_t waves = 4u * ((gridDim.x + M - 1u - m) / M);
    const uint32_t wave = 4u * (blockIdx.x / M) + w;
    const uint32_t n = pro7_visible(past, hot, m, causal);
    const uint32_t span = (n + waves - 1u) / waves;
    const uint32_t begin = min(n, wave * span);
    const uint32_t len = min(span, n - begin);
    const uint32_t* __restrict__ keys = st->d_scores + uint64_t{m} * stride;
    int32_t* __restrict__ ids = st->d_topk_ids + uint64_t{m} * kMaxTopK;
    uint32_t* __restrict__ d_hist_base = st->d_hist;
    constexpr uint32_t cap = 960u;
    auto& indices    = tile.sel.indices;
    auto& keys_cache = tile.sel.keys_cache;
    auto& bins       = tile.sel.bins;
    auto& sums       = tile.sel.sums;
    auto& chosen     = tile.sel.chosen;
    const uint32_t k_eff = min(n, k);
    uint32_t rank = k_eff, prefix = 0u, mask = 0u;
    uint32_t kept = 0u;
    if (!k_eff) return; // No rank to resolve. Caller joins all 5 generations.
    const uint64_t lower = (1ull << lane) - 1ull;
    // Check alignment of (keys + begin), NOT keys: on live Pro VII (max_tokens = 6,201,031)
    // rows m=1,2,3 sit 4/8/12-byte off the 16-byte boundary.
    const bool keys_u4_ok = (reinterpret_cast<uintptr_t>(keys) & 3u) == 0u;
    const uint32_t ptr_mis = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(keys + begin) & 15u) >> 2);
    const uint32_t peel_n = keys_u4_ok ? min(len, (4u - ptr_mis) & 3u) : len;

    // --- Pass 0 (11-bit [31:21]): 6d0bb2f LDS histogram over this CTA's span -> ghist[0] ---
    {
        uint32_t* __restrict__ ghist0 = d_hist_base + m * kPro7RadixMaxBins;
        uint4* bins4 = reinterpret_cast<uint4*>(bins);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t idx = t; idx < (kPro7RadixMaxBins >> 2); idx += 256u) bins4[idx] = z4;
        __syncthreads();
        constexpr uint32_t shift = 21u;
        uint32_t i = 0u;
        if (keys_u4_ok && peel_n > 0u) {
            const bool valid = lane < peel_n;
            const uint32_t key = valid ? keys[begin + lane] : 0u;
            pro7_hist_add_wave64(bins, valid, key >> shift, lane);
            i = peel_n;
        }
        if (keys_u4_ok) {
            const uint4* __restrict__ k4_ptr = reinterpret_cast<const uint4*>(keys + begin + i);
            for (; i + 512u <= len; i += 512u, k4_ptr += 128u) {
                const uint4 a = k4_ptr[lane];
                const uint4 b = k4_ptr[lane + 64u];
                pro7_hist_add_wave64(bins, true, a.x >> shift, lane);
                pro7_hist_add_wave64(bins, true, a.y >> shift, lane);
                pro7_hist_add_wave64(bins, true, a.z >> shift, lane);
                pro7_hist_add_wave64(bins, true, a.w >> shift, lane);
                pro7_hist_add_wave64(bins, true, b.x >> shift, lane);
                pro7_hist_add_wave64(bins, true, b.y >> shift, lane);
                pro7_hist_add_wave64(bins, true, b.z >> shift, lane);
                pro7_hist_add_wave64(bins, true, b.w >> shift, lane);
            }
            if (i + 256u <= len) {
                const uint4 a = k4_ptr[lane];
                pro7_hist_add_wave64(bins, true, a.x >> shift, lane);
                pro7_hist_add_wave64(bins, true, a.y >> shift, lane);
                pro7_hist_add_wave64(bins, true, a.z >> shift, lane);
                pro7_hist_add_wave64(bins, true, a.w >> shift, lane);
                i += 256u;
            }
        }
        for (; i < len; i += 64u) {
            const bool valid = (i + lane) < len;
            const uint32_t key = valid ? keys[begin + i + lane] : 0u;
            pro7_hist_add_wave64(bins, valid, key >> shift, lane);
        }
        __syncthreads();
        // One atomicAdd per non-zero bin (not per key!): d_hist[0..3*kMaxDecodeM*2048) was zeroed by scan.
        for (uint32_t idx = t; idx < kPro7RadixMaxBins; idx += 256u) {
            const uint32_t v = bins[idx];
            if (v) atomicAdd(&ghist0[idx], v);
        }
        pro7_grid_barrier_l2(st->d_bar_cnt, gen);
        pro7_select_ghist_prefix<2048u>(ghist0, t, lane, w, 0u, shift, rank, sums, chosen);
        prefix = chosen[0];
        rank = chosen[1];
        mask = 0xFFE00000u;
    }

    // --- Pass 1 (11-bit [20:10]): compact survivors into LDS (cap=960) + L2 ghist[1] ---
    {
        uint32_t* __restrict__ ghist1 = d_hist_base + kMaxDecodeM * kPro7RadixMaxBins
                                      + m * kPro7RadixMaxBins;
        constexpr uint32_t shift = 10u, bmask = 2047u;
        auto compact_u4 = [&](const uint4& v, uint32_t j0) noexcept {
            const uint32_t vmax = max(max(v.x, v.y), max(v.z, v.w));
            if (!__any(vmax >= prefix)) return;
            if (kept <= cap) {
                const bool s0 = (v.x >= prefix), s1 = (v.y >= prefix);
                const bool s2 = (v.z >= prefix), s3 = (v.w >= prefix);
                const uint32_t sc = uint32_t(s0) + uint32_t(s1) + uint32_t(s2) + uint32_t(s3);
                if (__any(sc != 0u)) {
                    const uint32_t se = pro7_wave_prefix(sc, lane);
                    const uint32_t tot = __shfl(se, 63, 64);
                    if (kept + tot <= cap) {
                        uint32_t pos = kept + (se - sc);
                        if (s0) { indices[w][pos] = j0 + 0u; keys_cache[w][pos] = v.x; ++pos; }
                        if (s1) { indices[w][pos] = j0 + 1u; keys_cache[w][pos] = v.y; ++pos; }
                        if (s2) { indices[w][pos] = j0 + 2u; keys_cache[w][pos] = v.z; ++pos; }
                        if (s3) { indices[w][pos] = j0 + 3u; keys_cache[w][pos] = v.w; ++pos; }
                        kept += tot;
                    } else {
                        kept = cap + 1u; // Overflow -> stop compacting immediately!
                    }
                }
            }
            const bool m0 = (v.x & mask) == prefix;
            const bool m1 = (v.y & mask) == prefix;
            const bool m2 = (v.z & mask) == prefix;
            const bool m3 = (v.w & mask) == prefix;
            if (__any(m0 || m1 || m2 || m3)) {
                pro7_l2_hist_add_wave64<false>(ghist1, m0, (v.x >> shift) & bmask, lane);
                pro7_l2_hist_add_wave64<false>(ghist1, m1, (v.y >> shift) & bmask, lane);
                pro7_l2_hist_add_wave64<false>(ghist1, m2, (v.z >> shift) & bmask, lane);
                pro7_l2_hist_add_wave64<false>(ghist1, m3, (v.w >> shift) & bmask, lane);
            }
        };

        uint32_t i = 0u;
        if (keys_u4_ok && peel_n > 0u) {
            const bool valid = lane < peel_n;
            const uint32_t j = begin + lane;
            const uint32_t key = valid ? keys[j] : 0u;
            const bool surv = valid && (key >= prefix);
            const uint64_t votes = __ballot(surv);
            if (votes) {
                const uint32_t tot = static_cast<uint32_t>(__popcll(votes));
                if (kept + tot <= cap) {
                    const uint32_t pos = kept + static_cast<uint32_t>(__popcll(votes & lower));
                    if (surv) { indices[w][pos] = j; keys_cache[w][pos] = key; }
                    kept += tot;
                } else {
                    kept = cap + 1u;
                }
            }
            pro7_l2_hist_add_wave64<false>(ghist1, valid && ((key & mask) == prefix), (key >> shift) & bmask, lane);
            i = peel_n;
        }
        if (keys_u4_ok) {
            const uint4* __restrict__ k4_ptr = reinterpret_cast<const uint4*>(keys + begin + i);
            for (; i + 512u <= len; i += 512u, k4_ptr += 128u) {
                const uint4 a = k4_ptr[lane];
                const uint4 b = k4_ptr[lane + 64u];
                compact_u4(a, begin + i + lane * 4u);
                compact_u4(b, begin + i + 256u + lane * 4u);
            }
            if (i + 256u <= len) {
                const uint4 a = k4_ptr[lane];
                compact_u4(a, begin + i + lane * 4u);
                i += 256u;
            }
        }
        for (; i < len; i += 64u) {
            const bool valid = (i + lane) < len;
            const uint32_t j = begin + i + lane;
            const uint32_t key = valid ? keys[j] : 0u;
            if (kept <= cap) {
                const bool surv = valid && (key >= prefix);
                const uint64_t votes = __ballot(surv);
                if (votes) {
                    const uint32_t tot = static_cast<uint32_t>(__popcll(votes));
                    if (kept + tot <= cap) {
                        const uint32_t pos = kept + static_cast<uint32_t>(__popcll(votes & lower));
                        if (surv) { indices[w][pos] = j; keys_cache[w][pos] = key; }
                        kept += tot;
                    } else {
                        kept = cap + 1u;
                    }
                }
            }
            pro7_l2_hist_add_wave64<false>(ghist1, valid && ((key & mask) == prefix), (key >> shift) & bmask, lane);
        }
        pro7_grid_barrier_l2(st->d_bar_cnt, gen);
        pro7_select_ghist_prefix<2048u>(ghist1, t, lane, w, prefix, shift, rank, sums, chosen);
        prefix = chosen[0];
        rank = chosen[1];
        mask |= bmask << shift;
    }

    // --- Pass 2 (10-bit [9:0]): 100% LDS keys_cache when kept <= 960, else coalesced uint4 ---
    {
        uint32_t* __restrict__ ghist2 = d_hist_base + 2u * kMaxDecodeM * kPro7RadixMaxBins
                                      + m * kPro7RadixMaxBins;
        constexpr uint32_t bmask = 1023u;
        if (kept <= cap) {
            for (uint32_t i = 0u; i < kept; i += 64u) {
                const bool valid = (i + lane) < kept;
                const uint32_t key = valid ? keys_cache[w][i + lane] : 0u;
                pro7_l2_hist_add_wave64<false>(ghist2, valid && ((key & mask) == prefix), key & bmask, lane);
            }
        } else {
            auto hist_u4 = [&](const uint4& v) noexcept {
                const uint32_t vmax = max(max(v.x, v.y), max(v.z, v.w));
                if (!__any(vmax >= prefix)) return;
                const bool m0 = (v.x & mask) == prefix;
                const bool m1 = (v.y & mask) == prefix;
                const bool m2 = (v.z & mask) == prefix;
                const bool m3 = (v.w & mask) == prefix;
                if (__any(m0 || m1 || m2 || m3)) {
                    pro7_l2_hist_add_wave64<false>(ghist2, m0, v.x & bmask, lane);
                    pro7_l2_hist_add_wave64<false>(ghist2, m1, v.y & bmask, lane);
                    pro7_l2_hist_add_wave64<false>(ghist2, m2, v.z & bmask, lane);
                    pro7_l2_hist_add_wave64<false>(ghist2, m3, v.w & bmask, lane);
                }
            };
            uint32_t i = 0u;
            if (keys_u4_ok && peel_n > 0u) {
                const bool valid = lane < peel_n;
                const uint32_t key = valid ? keys[begin + lane] : 0u;
                pro7_l2_hist_add_wave64<false>(ghist2, valid && ((key & mask) == prefix), key & bmask, lane);
                i = peel_n;
            }
            if (keys_u4_ok) {
                const uint4* __restrict__ k4_ptr = reinterpret_cast<const uint4*>(keys + begin + i);
                for (; i + 512u <= len; i += 512u, k4_ptr += 128u) {
                    const uint4 a = k4_ptr[lane];
                    const uint4 b = k4_ptr[lane + 64u];
                    hist_u4(a);
                    hist_u4(b);
                }
                if (i + 256u <= len) {
                    const uint4 a = k4_ptr[lane];
                    hist_u4(a);
                    i += 256u;
                }
            }
            for (; i < len; i += 64u) {
                const bool valid = (i + lane) < len;
                const uint32_t key = valid ? keys[begin + i + lane] : 0u;
                pro7_l2_hist_add_wave64<false>(ghist2, valid && ((key & mask) == prefix), key & bmask, lane);
            }
        }
        pro7_grid_barrier_l2(st->d_bar_cnt, gen);
        pro7_select_ghist_prefix<1024u>(ghist2, t, lane, w, prefix, 0u, rank, sums, chosen);
        prefix = chosen[0];
        rank = chosen[1];
        mask = 0xFFFFFFFFu;
    }

    const bool use_cache = (kept <= cap);
    const uint32_t count = use_cache ? kept : len;

    // --- Exact 2-pass count + scatter in ascending token order (ties at cutoff!) ---
    uint32_t* __restrict__ counts = d_hist_base + kPro7CountsOff + m * 2u;
    uint32_t above = 0u, same = 0u;
    for (int pass = 0; pass < 2; ++pass) {
        if (use_cache) {
            // Fast path: 4x unrolled batched LDS reads (0 HBM2 reads, hides ds_read latency!).
            uint32_t i = 0u;
            for (; i + 256u <= count; i += 256u) {
                const uint32_t k0 = keys_cache[w][i + lane];
                const uint32_t k1 = keys_cache[w][i + 64u + lane];
                const uint32_t k2 = keys_cache[w][i + 128u + lane];
                const uint32_t k3 = keys_cache[w][i + 192u + lane];
                const uint32_t j0 = indices[w][i + lane];
                const uint32_t j1 = indices[w][i + 64u + lane];
                const uint32_t j2 = indices[w][i + 128u + lane];
                const uint32_t j3 = indices[w][i + 192u + lane];
                const uint32_t ks[4] = {k0, k1, k2, k3};
                const uint32_t js[4] = {j0, j1, j2, j3};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t ku = ks[u];
                    const uint64_t gt = __ballot(ku > prefix);
                    const uint64_t eq = __ballot(ku == prefix);
                    if (pass) {
                        if (ku > prefix) ids[above + __popcll(gt & lower)] = static_cast<int32_t>(hot + js[u]);
                        const uint32_t tie = same + static_cast<uint32_t>(__popcll(eq & lower));
                        if (ku == prefix && tie < rank) ids[k_eff - rank + tie] = static_cast<int32_t>(hot + js[u]);
                    }
                    above += static_cast<uint32_t>(__popcll(gt));
                    same += static_cast<uint32_t>(__popcll(eq));
                }
            }
            for (; i < count; i += 64u) {
                const bool valid = (i + lane) < count;
                const uint32_t key = valid ? keys_cache[w][i + lane] : 0u;
                const uint64_t gt = __ballot(valid && key > prefix);
                const uint64_t eq = __ballot(valid && key == prefix);
                if (pass && valid) {
                    const uint32_t j = indices[w][i + lane];
                    if (key > prefix) ids[above + __popcll(gt & lower)] = static_cast<int32_t>(hot + j);
                    const uint32_t tie = same + static_cast<uint32_t>(__popcll(eq & lower));
                    if (key == prefix && tie < rank) ids[k_eff - rank + tie] = static_cast<int32_t>(hot + j);
                }
                above += static_cast<uint32_t>(__popcll(gt));
                same += static_cast<uint32_t>(__popcll(eq));
            }
        } else {
            // Dense fallback (kept > 960): 1-cycle __popcll on pass 0 (0 ds_bpermute!),
            // and __any-guarded pro7_wave_prefix on pass 1 (exact ascending tie order!).
            uint32_t i = 0u;
            if (keys_u4_ok && peel_n > 0u) {
                const bool valid = lane < peel_n;
                const uint32_t j = begin + lane;
                const uint32_t key = valid ? keys[j] : 0u;
                const uint64_t gt = __ballot(valid && key > prefix);
                const uint64_t eq = __ballot(valid && key == prefix);
                if (pass && valid) {
                    if (key > prefix) ids[above + __popcll(gt & lower)] = static_cast<int32_t>(hot + j);
                    const uint32_t tie = same + static_cast<uint32_t>(__popcll(eq & lower));
                    if (key == prefix && tie < rank) ids[k_eff - rank + tie] = static_cast<int32_t>(hot + j);
                }
                above += static_cast<uint32_t>(__popcll(gt));
                same += static_cast<uint32_t>(__popcll(eq));
                i = peel_n;
            }
            if (keys_u4_ok) {
                const uint4* __restrict__ k4_ptr = reinterpret_cast<const uint4*>(keys + begin + i);
                if (!pass) {
                    auto count_u4 = [&](const uint4& v) noexcept {
                        const uint32_t vmax = max(max(v.x, v.y), max(v.z, v.w));
                        if (!__any(vmax >= prefix)) return;
                        above += static_cast<uint32_t>(__popcll(__ballot(v.x > prefix)))
                               + static_cast<uint32_t>(__popcll(__ballot(v.y > prefix)))
                               + static_cast<uint32_t>(__popcll(__ballot(v.z > prefix)))
                               + static_cast<uint32_t>(__popcll(__ballot(v.w > prefix)));
                        same  += static_cast<uint32_t>(__popcll(__ballot(v.x == prefix)))
                               + static_cast<uint32_t>(__popcll(__ballot(v.y == prefix)))
                               + static_cast<uint32_t>(__popcll(__ballot(v.z == prefix)))
                               + static_cast<uint32_t>(__popcll(__ballot(v.w == prefix)));
                    };
                    for (; i + 512u <= count; i += 512u, k4_ptr += 128u) {
                        const uint4 a = k4_ptr[lane];
                        const uint4 b = k4_ptr[lane + 64u];
                        count_u4(a);
                        count_u4(b);
                    }
                    if (i + 256u <= count) {
                        const uint4 a = k4_ptr[lane];
                        count_u4(a);
                        i += 256u;
                    }
                } else {
                    auto scatter_u4 = [&](const uint4& v, uint32_t j0) noexcept {
                        const uint32_t vmax = max(max(v.x, v.y), max(v.z, v.w));
                        if (!__any(vmax >= prefix)) return;
                        const bool g0 = (v.x > prefix), g1 = (v.y > prefix);
                        const bool g2 = (v.z > prefix), g3 = (v.w > prefix);
                        const bool e0 = (v.x == prefix), e1 = (v.y == prefix);
                        const bool e2 = (v.z == prefix), e3 = (v.w == prefix);
                        const uint32_t gc = uint32_t(g0) + uint32_t(g1) + uint32_t(g2) + uint32_t(g3);
                        const uint32_t ec = uint32_t(e0) + uint32_t(e1) + uint32_t(e2) + uint32_t(e3);
                        if (__any(gc != 0u)) {
                            const uint32_t ge = pro7_wave_prefix(gc, lane);
                            uint32_t gp = above + (ge - gc);
                            if (g0) ids[gp++] = static_cast<int32_t>(hot + j0 + 0u);
                            if (g1) ids[gp++] = static_cast<int32_t>(hot + j0 + 1u);
                            if (g2) ids[gp++] = static_cast<int32_t>(hot + j0 + 2u);
                            if (g3) ids[gp++] = static_cast<int32_t>(hot + j0 + 3u);
                            above += __shfl(ge, 63, 64);
                        }
                        if (__any(ec != 0u)) {
                            const uint32_t ee = pro7_wave_prefix(ec, lane);
                            uint32_t ep = same + (ee - ec);
                            if (e0) { if (ep < rank) ids[k_eff - rank + ep] = static_cast<int32_t>(hot + j0 + 0u); ++ep; }
                            if (e1) { if (ep < rank) ids[k_eff - rank + ep] = static_cast<int32_t>(hot + j0 + 1u); ++ep; }
                            if (e2) { if (ep < rank) ids[k_eff - rank + ep] = static_cast<int32_t>(hot + j0 + 2u); ++ep; }
                            if (e3) { if (ep < rank) ids[k_eff - rank + ep] = static_cast<int32_t>(hot + j0 + 3u); ++ep; }
                            same += __shfl(ee, 63, 64);
                        }
                    };
                    for (; i + 512u <= count; i += 512u, k4_ptr += 128u) {
                        const uint4 a = k4_ptr[lane];
                        const uint4 b = k4_ptr[lane + 64u];
                        scatter_u4(a, begin + i + lane * 4u);
                        scatter_u4(b, begin + i + 256u + lane * 4u);
                    }
                    if (i + 256u <= count) {
                        const uint4 a = k4_ptr[lane];
                        scatter_u4(a, begin + i + lane * 4u);
                        i += 256u;
                    }
                }
            }
            for (; i < count; i += 64u) {
                const bool valid = (i + lane) < count;
                const uint32_t j = begin + i + lane;
                const uint32_t key = valid ? keys[j] : 0u;
                const uint64_t gt = __ballot(valid && key > prefix);
                const uint64_t eq = __ballot(valid && key == prefix);
                if (pass && valid) {
                    if (key > prefix) ids[above + __popcll(gt & lower)] = static_cast<int32_t>(hot + j);
                    const uint32_t tie = same + static_cast<uint32_t>(__popcll(eq & lower));
                    if (key == prefix && tie < rank) ids[k_eff - rank + tie] = static_cast<int32_t>(hot + j);
                }
                above += static_cast<uint32_t>(__popcll(gt));
                same += static_cast<uint32_t>(__popcll(eq));
            }
        }
        if (!pass) {
            if (!lane) {
                counts[wave * 2u * M] = above;
                counts[wave * 2u * M + 1u] = same;
            }
            pro7_grid_barrier_l2(st->d_bar_cnt, gen);
            above = same = 0u;
            for (uint32_t a = lane; a < wave; a += 64u) {
                above += counts[a * 2u * M];
                same += counts[a * 2u * M + 1u];
            }
            for (int d = 32; d; d >>= 1) {
                above += __shfl_xor(above, d, 64);
                same += __shfl_xor(same, d, 64);
            }
        }
    }
    pro7_grid_barrier_l2(st->d_bar_cnt, gen);
}
// Wave-level LDS tile write -> cross-lane read rendezvous. On gfx906 every lane of the wave
// issues its ds_write in the same instruction, so s_waitcnt lgkmcnt(0) (per-wave LDS counter)
// retires only once ALL 64 lanes' stores landed. The CPU fiber emulator (PRO7_CPU_TEST) models
// this as a 64-lane rendezvous point; the device ISA is byte-identical to 6d0bb2f.
__device__ __forceinline__ void pro7_wait_lgkm() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#elif defined(PRO7_CPU_TEST)
    ::pro7_emu_wave_sync();
#endif
}

// W110-A: Score a 64-token block from LDS tile across up to 4 query rows (m_base..m_base+m_cnt-1)
// with g-outer loop so row_u32 LDS reads & even/odd nibble expansions happen ONCE instead of M times!
// Uses explicit scalar accumulators (hdot0..3) -> 100% VGPR-resident, ZERO stack scratch alloca!
// kMinKey (W121-B) is a floor for emitted keys; 0 leaves every key as is.
template <uint32_t kMinKey = 0u>
__device__ __forceinline__ void pro7_scan_score_block_q8_m4(
    const uint8_t*  row72,
    const int8_t*   q8_lds,
    const float*    q_sc_lds,   // pre-multiplied by 0.5f!
    const float*    w_lds,
    uint32_t        m_base,
    uint32_t        m_cnt,      // 1..4
    uint32_t        tok,
    uint32_t        phys_hot_end,
    uint32_t        phys_past_len,
    bool            causal,
    uint32_t*       __restrict__ d_scores,
    uint32_t        score_stride) noexcept
{
    const uint2* row_u2 = reinterpret_cast<const uint2*>(row72);
    const uint2 sc_u2 = row_u2[8]; // bytes 64..71: 4 x FP16 scales in 1 ds_read_b64!
    const float gs0 = pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.x & 0xFFFFu));
    const float gs1 = pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.x >> 16));
    const float gs2 = pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.y & 0xFFFFu));
    const float gs3 = pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.y >> 16));

    float h0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float h1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float h2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float h3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto accum_m = [&](uint32_t m, uint32_t g, float gs,
                       int32_t ke0, int32_t ko0, int32_t ke1, int32_t ko1,
                       int32_t ke2, int32_t ko2, int32_t ke3, int32_t ko3,
                       float hd[4]) {
        const int8_t* qm = q8_lds + m * (kIdxHeads * kIdxDim) + g * 32u;
        const float* qscm = q_sc_lds + m * (kIdxHeads * 4u) + g;
#pragma unroll
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            const int4* qh4 = reinterpret_cast<const int4*>(qm + h * kIdxDim);
            const int4 qa = qh4[0];
            const int4 qb = qh4[1];
            int32_t acc = pro7_sdot4(qa.x, ke0, 0);
            acc = pro7_sdot4(qa.y, ko0, acc);
            acc = pro7_sdot4(qa.z, ke1, acc);
            acc = pro7_sdot4(qa.w, ko1, acc);
            acc = pro7_sdot4(qb.x, ke2, acc);
            acc = pro7_sdot4(qb.y, ko2, acc);
            acc = pro7_sdot4(qb.z, ke3, acc);
            acc = pro7_sdot4(qb.w, ko3, acc);
            hd[h] = fmaf(static_cast<float>(acc), gs * qscm[h * 4u], hd[h]);
        }
    };

#pragma unroll 1
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint2 k01 = row_u2[g * 2u + 0u];
        const uint2 k23 = row_u2[g * 2u + 1u];
        const int32_t ke0 = pro7_expand_i4_even(k01.x);
        const int32_t ko0 = pro7_expand_i4_odd(k01.x);
        const int32_t ke1 = pro7_expand_i4_even(k01.y);
        const int32_t ko1 = pro7_expand_i4_odd(k01.y);
        const int32_t ke2 = pro7_expand_i4_even(k23.x);
        const int32_t ko2 = pro7_expand_i4_odd(k23.x);
        const int32_t ke3 = pro7_expand_i4_even(k23.y);
        const int32_t ko3 = pro7_expand_i4_odd(k23.y);
        const float gs = (g == 0u) ? gs0 : ((g == 1u) ? gs1 : ((g == 2u) ? gs2 : gs3));

        accum_m(m_base + 0u, g, gs, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, h0);
        if (m_cnt > 1u) accum_m(m_base + 1u, g, gs, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, h1);
        if (m_cnt > 2u) accum_m(m_base + 2u, g, gs, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, h2);
        if (m_cnt > 3u) accum_m(m_base + 3u, g, gs, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, h3);
    }

    const uint32_t col = tok - phys_hot_end;
    auto emit_m = [&](uint32_t m, const float hd[4]) {
        if (causal && tok > phys_past_len + m) return;
        const float* wm = w_lds + m * kIdxHeads;
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            total = fmaf(wm[h], fmaxf(0.0f, hd[h]), total);
        }
        uint32_t key = pro7_score_key(total);
        if constexpr (kMinKey != 0u) key = max(key, kMinKey);
        d_scores[uint64_t{m} * score_stride + col] = key;
    };
    emit_m(m_base + 0u, h0);
    if (m_cnt > 1u) emit_m(m_base + 1u, h1);
    if (m_cnt > 2u) emit_m(m_base + 2u, h2);
    if (m_cnt > 3u) emit_m(m_base + 3u, h3);
}

// Force scalar constant-cache (sL1D K$) 128-bit load on gfx906 (s_load_dwordx4 into SGPRs!).
__device__ __forceinline__ int4 pro7_sload_i4(const int4* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto sp = reinterpret_cast<const __attribute__((address_space(4))) int4*>(
        reinterpret_cast<uintptr_t>(p));
    return *sp;
#else
    return *p;
#endif
}
__device__ __forceinline__ float4 pro7_sload_f4(const float* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto sp = reinterpret_cast<const __attribute__((address_space(4))) float4*>(
        reinterpret_cast<uintptr_t>(p));
    return *sp;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}
__device__ __forceinline__ const void* pro7_scalarize_ptr(const void* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    return reinterpret_cast<const void*>(static_cast<uintptr_t>((static_cast<uint64_t>(hi) << 32) | lo));
#else
    return p;
#endif
}

// sum(q * (2*n - 15)) = 2*sum(q*n) - 15*sum(q).
__device__ __forceinline__ int32_t pro7_mask_i4_even(uint32_t x) noexcept {
    return static_cast<int32_t>(x & 0x0f0f0f0fu);
}
__device__ __forceinline__ int32_t pro7_mask_i4_odd(uint32_t x) noexcept {
    return static_cast<int32_t>((x >> 4) & 0x0f0f0f0fu);
}

__device__ __forceinline__ void pro7_scan_accum_g_m(
    uint32_t g, uint32_t m, float gsg,
    int32_t ke0, int32_t ko0, int32_t ke1, int32_t ko1,
    int32_t ke2, int32_t ko2, int32_t ke3, int32_t ko3,
    const int4* __restrict__ q8_cta,
    const float* __restrict__ q_sc_cta,
    const int4* __restrict__ qsum15_cta,
    float hd[4]) noexcept
{
    const uint32_t mg = m * 4u + g;
    const int4* qg = q8_cta + mg * 8u;
    const int4 q0a = pro7_sload_i4(qg + 0);
    const int4 q1a = pro7_sload_i4(qg + 2);
    const int4 q2a = pro7_sload_i4(qg + 4);
    const int4 q3a = pro7_sload_i4(qg + 6);
    // 4 independent accumulators interleaved across heads -> 0 RAW stalls on v_dot4_i32_i8!
    int32_t a0 = pro7_sdot4(q0a.x, ke0, 0);
    int32_t a1 = pro7_sdot4(q1a.x, ke0, 0);
    int32_t a2 = pro7_sdot4(q2a.x, ke0, 0);
    int32_t a3 = pro7_sdot4(q3a.x, ke0, 0);
    const int4 q0b = pro7_sload_i4(qg + 1);
    const int4 q1b = pro7_sload_i4(qg + 3);
    const int4 q2b = pro7_sload_i4(qg + 5);
    const int4 q3b = pro7_sload_i4(qg + 7);
    a0 = pro7_sdot4(q0a.y, ko0, a0);
    a1 = pro7_sdot4(q1a.y, ko0, a1);
    a2 = pro7_sdot4(q2a.y, ko0, a2);
    a3 = pro7_sdot4(q3a.y, ko0, a3);
    a0 = pro7_sdot4(q0a.z, ke1, a0);
    a1 = pro7_sdot4(q1a.z, ke1, a1);
    a2 = pro7_sdot4(q2a.z, ke1, a2);
    a3 = pro7_sdot4(q3a.z, ke1, a3);
    a0 = pro7_sdot4(q0a.w, ko1, a0);
    a1 = pro7_sdot4(q1a.w, ko1, a1);
    a2 = pro7_sdot4(q2a.w, ko1, a2);
    a3 = pro7_sdot4(q3a.w, ko1, a3);
    a0 = pro7_sdot4(q0b.x, ke2, a0);
    a1 = pro7_sdot4(q1b.x, ke2, a1);
    a2 = pro7_sdot4(q2b.x, ke2, a2);
    a3 = pro7_sdot4(q3b.x, ke2, a3);
    a0 = pro7_sdot4(q0b.y, ko2, a0);
    a1 = pro7_sdot4(q1b.y, ko2, a1);
    a2 = pro7_sdot4(q2b.y, ko2, a2);
    a3 = pro7_sdot4(q3b.y, ko2, a3);
    a0 = pro7_sdot4(q0b.z, ke3, a0);
    a1 = pro7_sdot4(q1b.z, ke3, a1);
    a2 = pro7_sdot4(q2b.z, ke3, a2);
    a3 = pro7_sdot4(q3b.z, ke3, a3);
    a0 = pro7_sdot4(q0b.w, ko3, a0);
    a1 = pro7_sdot4(q1b.w, ko3, a1);
    a2 = pro7_sdot4(q2b.w, ko3, a2);
    a3 = pro7_sdot4(q3b.w, ko3, a3);
#if defined(__HIP_DEVICE_COMPILE__)
    // Keep SGPR lifetimes tight to one (g, m) slice so LLVM never spills s_load_dwordx16 via v_writelane!
    asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3) :: "memory");
#endif
    const float4 qsc = pro7_sload_f4(q_sc_cta + mg * 4u);
    const int4 qb15 = pro7_sload_i4(qsum15_cta + mg);
    hd[0] = fmaf(static_cast<float>((a0 * 2) + qb15.x), gsg * qsc.x, hd[0]);
    hd[1] = fmaf(static_cast<float>((a1 * 2) + qb15.y), gsg * qsc.y, hd[1]);
    hd[2] = fmaf(static_cast<float>((a2 * 2) + qb15.z), gsg * qsc.z, hd[2]);
    hd[3] = fmaf(static_cast<float>((a3 * 2) + qb15.w), gsg * qsc.w, hd[3]);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(hd[0]), "+v"(hd[1]), "+v"(hd[2]), "+v"(hd[3]) :: "memory");
#endif
}

__device__ __forceinline__ void pro7_scan_score_block_q8_sgpr_interior4(
    const uint2*    tile2_row,
    const int4*     __restrict__ q8_cta,
    const float*    __restrict__ q_sc_cta,
    const int4*     __restrict__ qsum15_cta,
    const float*    __restrict__ w_cta,
    uint32_t        col,
    uint32_t*       __restrict__ d_scores,
    uint32_t        score_stride, uint32_t M) noexcept
{
    const uint2 sc_u2 = tile2_row[8];
    uint2 cur_01 = tile2_row[0];
    uint2 cur_23 = tile2_row[1];
    const float gs[4] = {
        pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.x & 0xFFFFu)),
        pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.x >> 16)),
        pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.y & 0xFFFFu)),
        pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.y >> 16)),
    };
    float h0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float h1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float h2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float h3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        uint2 nxt_01 = make_uint2(0u, 0u);
        uint2 nxt_23 = make_uint2(0u, 0u);
        if (g < 3u) {
            nxt_01 = tile2_row[(g + 1u) * 2u + 0u];
            nxt_23 = tile2_row[(g + 1u) * 2u + 1u];
        }
        const int32_t ke0 = pro7_mask_i4_even(cur_01.x);
        const int32_t ko0 = pro7_mask_i4_odd(cur_01.x);
        const int32_t ke1 = pro7_mask_i4_even(cur_01.y);
        const int32_t ko1 = pro7_mask_i4_odd(cur_01.y);
        const int32_t ke2 = pro7_mask_i4_even(cur_23.x);
        const int32_t ko2 = pro7_mask_i4_odd(cur_23.x);
        const int32_t ke3 = pro7_mask_i4_even(cur_23.y);
        const int32_t ko3 = pro7_mask_i4_odd(cur_23.y);
        const float gsg = gs[g];
        pro7_scan_accum_g_m(g, 0u, gsg, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, q8_cta, q_sc_cta, qsum15_cta, h0);
        if (M > 1u) pro7_scan_accum_g_m(g, 1u, gsg, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, q8_cta, q_sc_cta, qsum15_cta, h1);
        if (M > 2u) pro7_scan_accum_g_m(g, 2u, gsg, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, q8_cta, q_sc_cta, qsum15_cta, h2);
        if (M > 3u) pro7_scan_accum_g_m(g, 3u, gsg, ke0, ko0, ke1, ko1, ke2, ko2, ke3, ko3, q8_cta, q_sc_cta, qsum15_cta, h3);
        cur_01 = nxt_01;
        cur_23 = nxt_23;
    }
    auto emit_one = [&](uint32_t m, const float hd[4]) noexcept {
        const float4 wm = pro7_sload_f4(w_cta + m * 4u);
        float total = fmaf(wm.x, fmaxf(0.0f, hd[0]), 0.0f);
        total = fmaf(wm.y, fmaxf(0.0f, hd[1]), total);
        total = fmaf(wm.z, fmaxf(0.0f, hd[2]), total);
        total = fmaf(wm.w, fmaxf(0.0f, hd[3]), total);
        const uint32_t key = pro7_score_key(total);
        d_scores[uint64_t{m} * score_stride + col] = key;
    };
    emit_one(0u, h0);
    if (M > 1u) emit_one(1u, h1);
    if (M > 2u) emit_one(2u, h2);
    if (M > 3u) emit_one(3u, h3);
}

// __noinline__ 1-arg phase helpers keep peak live SGPRs & VGPRs well under Vega20 limits -> 0 spills!
__device__ __attribute__((noinline)) void pro7_op_dsa_scan(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const uint32_t L = vctx.dsa_layer;
    const uint32_t slot_id = vctx.it_slot;
    const uint32_t tok_base = vctx.it_tok_base;
    const uint32_t M = vctx.it_m;
    const uint32_t past_len = vctx.it_past;
    const uint32_t req_topk = vctx.it_topk;
    const uint32_t cmd_flags = vctx.it_flags;
    const uint32_t cmd_aux = vctx.it_aux;
    const uint32_t dual_k8v8 = vctx.dual_k8v8;
    uint32_t local_gen = vctx.local_gen;

    const Pro7LayerDevicePtrs* lp = &st->layers[L];
    const uint32_t eff_flags = dual_k8v8 ? (cmd_flags | kPro7FlagDualK8v8) : (cmd_flags & ~kPro7FlagDualK8v8);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t step = gridDim.x * blockDim.x;
    const uint32_t sl_idx = slot_id * kDsaLayers + L;
    const bool causal = (cmd_flags & kPro7FlagCausal) != 0u;
    const uint32_t eff_past = past_len + (causal ? M : 0u);
    const uint32_t hot_end_raw = ((cmd_flags & kPro7FlagHotPrefix) != 0u) ? cmd_aux : 0u;
    const uint32_t hot_end = (hot_end_raw < eff_past) ? hot_end_raw : eff_past;
    const uint32_t phys_hot_end = tok_base + hot_end;
    const uint32_t phys_past_len = tok_base + past_len;
    const uint32_t phys_eff_past = tok_base + eff_past;
    const uint32_t avail = eff_past - hot_end;
    const uint32_t topk = (req_topk < avail) ? req_topk : avail;

    if (threadIdx.x == 0u) {
        sh.ctx.it_eff_topk = topk;
        sh.ctx.it_act_blks = 0u;
        sh.ctx.rsp_reserved = 0ull;
    }

    if (topk == 0u) {
        if (blockIdx.x < M) {
            const uint32_t m = blockIdx.x;
            uint4* dst_a4 = reinterpret_cast<uint4*>(sh.ctx.it_a_out + uint64_t{m} * kQHeads * kHeadDim);
            float* dst_l = sh.ctx.it_l_out + uint64_t{m} * kQHeads;
            constexpr uint32_t kZeroU4 = (kQHeads * kHeadDim * sizeof(uint16_t)) >> 4;
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t i = threadIdx.x; i < kZeroU4; i += blockDim.x) dst_a4[i] = z4;
            if (threadIdx.x < kQHeads) dst_l[threadIdx.x] = -3.402823466e+38f;
        }
        if ((cmd_flags & kPro7FlagStashTopk) != 0u && tid == 0u && st->d_topk_stash_gen && st->d_topk_stash_m) {
            for (uint32_t m = 0; m < M; ++m) st->d_topk_stash_count[sl_idx * kMaxDecodeM + m] = 0u;
            st->d_topk_stash_m[sl_idx] = M;
            uint32_t ng = st->d_topk_stash_gen[sl_idx] + 1u;
            if (ng == 0u) ng = 1u;
            st->d_topk_stash_gen[sl_idx] = ng;
        }
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) {
            sh.ctx.local_gen = local_gen;
            if ((cmd_flags & kPro7FlagStashTopk) != 0u && st->d_topk_stash_gen) {
                sh.ctx.rsp_reserved = st->d_topk_stash_gen[sl_idx];
            }
        }
        __syncthreads();
        return;
    }

    const uint16_t* q_idx = sh.ctx.it_q_idx;
    const float* w_proj = sh.ctx.it_w_proj;
    const uint32_t q_idx_elems = M * kIdxHeads * kIdxDim;
    const bool use_q12 = (eff_flags & kPro7FlagQ12Udot8) != 0u;
    if (use_q12) {
        for (uint32_t i = threadIdx.x; i < q_idx_elems; i += blockDim.x) sh.tile.scan.q_idx_fp16[i] = q_idx[i];
    }
    if (threadIdx.x < M * kIdxHeads) sh.tile.scan.w[threadIdx.x] = w_proj[threadIdx.x];
    __syncthreads();

    const bool box = (eff_flags & kPro7FlagBox64) && lp->box64_meta && lp->box64_minmax &&
                     (past_len > hot_end) && (past_len - hot_end >= 16384u);

    const bool fast_q8 = !use_q12 && !box && M <= 4u && avail > topk;
    // The final scan barrier retires these CTA-private reads before MQA reuses split_o.
    static_assert(672u <= kQHeads * kHeadDim);
    float* cta_buf = st->d_split_o + uint64_t{blockIdx.x} * 672u;
    if (!use_q12) {
        const uint32_t total_groups = M * kIdxHeads * 4u;
        for (uint32_t grp = threadIdx.x; grp < total_groups; grp += blockDim.x) {
            const uint32_t base = grp * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                amax = fmaxf(amax, fabsf(pro7_fp16_to_f32(q_idx[base + i])));
            }
            const float q_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            int32_t qsum = 0;
            sh.tile.scan.q_sc[grp] = q_sc * 0.5f;
            // Store Q8 in even/odd de-interleaved order ([q0,q2,q4,q6], [q1,q3,q5,q7]) to pair
            // with pro7_expand_i4_even/odd (bit-exact int32 sdot4 sum, 2.25x fewer unpack VALUs!).
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t d0 = base + p * 8u;
                int8_t qe[4], qo[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    int32_t qi0 = static_cast<int32_t>(rintf(pro7_fp16_to_f32(q_idx[d0 + j * 2u + 0u]) * inv_sc));
                    int32_t qi1 = static_cast<int32_t>(rintf(pro7_fp16_to_f32(q_idx[d0 + j * 2u + 1u]) * inv_sc));
                    qi0 = (qi0 > 127) ? 127 : ((qi0 < -127) ? -127 : qi0);
                    qi1 = (qi1 > 127) ? 127 : ((qi1 < -127) ? -127 : qi1);
                    qsum += qi0 + qi1;
                    qe[j] = static_cast<int8_t>(qi0);
                    qo[j] = static_cast<int8_t>(qi1);
                }
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    sh.tile.scan.q8[d0 + j]      = qe[j];
                    sh.tile.scan.q8[d0 + 4u + j] = qo[j];
                }
            }
            if (fast_q8) {
                // Transpose (m,h,g) to (m,g,h) for contiguous scalar head loads.
                const uint32_t dst = (grp & ~15u) + (grp % 4u) * 4u + (grp / 4u) % 4u;
                const int4* src = reinterpret_cast<const int4*>(sh.tile.scan.q8 + base);
                reinterpret_cast<int4*>(cta_buf)[2u * dst] = src[0];
                reinterpret_cast<int4*>(cta_buf)[2u * dst + 1u] = src[1];
                cta_buf[512u + dst] = q_sc * 0.5f;
                reinterpret_cast<int32_t*>(cta_buf + 592u)[dst] = -15 * qsum;
            }
        }
    }
    if (fast_q8) {
        if (threadIdx.x < M * kIdxHeads) cta_buf[576u + threadIdx.x] = sh.tile.scan.w[threadIdx.x];
        __threadfence();
        __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\tbuffer_wbinvl1\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    }
    if (box) {
        // Precompute ||q_{m,h}||_2 * (1 + kRelGuard) ONCE for cooperative Wave64 Box64!
        const uint32_t total_heads = M * kIdxHeads;
        if (threadIdx.x < total_heads) {
            const uint16_t* qh = (use_q12 ? sh.tile.scan.q_idx_fp16 : q_idx) + threadIdx.x * kIdxDim;
            float qn2 = 0.0f;
            bool nonfin = false;
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                const float qv = pro7_fp16_to_f32(qh[d]);
                if (!isfinite(qv)) { nonfin = true; break; }
                qn2 = fmaf(qv, qv, qn2);
            }
            sh.tile.scan.q_norm[threadIdx.x] = nonfin ? __builtin_huge_valf() : (sqrtf(qn2) * (1.0f + 1.6e-5f));
        }
    }
    __syncthreads();

    const uint32_t first = phys_hot_end >> 6;
    const uint32_t last = (phys_eff_past + 63u) >> 6;
    uint32_t* __restrict__ active_blocks = st->d_hist + 2u * gridDim.x * kPro7RadixMaxBins;
    uint32_t* __restrict__ thresh_buf    = active_blocks - kMaxDecodeM;
    if (!tid) *active_blocks = last - first;
    const uint32_t seed = box ? first + 256u : last;

    // Publish the hit reset with the first scan barrier, before any split adds.
    if (!tid) *st->d_skv_hits = 0u;

    const uint8_t* __restrict__ idx_i4_ptr = lp->idx_i4;
    uint32_t* __restrict__ d_scores_ptr = st->d_scores;
    const uint32_t score_stride = lp->max_tokens;

    if (avail <= topk) {
        for (uint32_t i = tid; i < M * avail; i += step) {
            st->d_topk_ids[(i / avail) * kMaxTopK + i % avail] =
                static_cast<int32_t>(phys_hot_end + (i % avail));
        }
        pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
    } else {
        const uint32_t lane = threadIdx.x & 63u;
        const uint32_t wave_local = threadIdx.x >> 6;
        const uint32_t waves = step >> 6;
        uint4* tile4 = sh.tile.scan.rows4[wave_local];
        uint2* tile2 = sh.tile.scan.rows[wave_local];
        const uint8_t* row72 = reinterpret_cast<const uint8_t*>(tile2 + lane * 9u);

        const float* scalar_buf = static_cast<const float*>(pro7_scalarize_ptr(cta_buf));
        auto pro7_scan_q8_fast_loop = [&](uint32_t blk) {
            pro7_scan_score_block_q8_sgpr_interior4(
                tile2 + lane * 9u, reinterpret_cast<const int4*>(scalar_buf), scalar_buf + 512u,
                reinterpret_cast<const int4*>(scalar_buf + 592u), scalar_buf + 576u,
                blk * 64u + lane - phys_hot_end, d_scores_ptr, score_stride, M);
        };

        auto score_loaded_block = [&](uint32_t blk) {
            const uint32_t tok = blk * 64u + lane;
            if (tok < phys_hot_end || tok >= phys_eff_past) return;
            if (!use_q12) {
                for (uint32_t mb = 0u; mb < M; mb += 4u) {
                    const uint32_t mc = (mb + 4u < M) ? 4u : (M - mb);
                    pro7_scan_score_block_q8_m4(
                        row72, sh.tile.scan.q8, sh.tile.scan.q_sc, sh.tile.scan.w,
                        mb, mc, tok, phys_hot_end, phys_past_len, causal,
                        d_scores_ptr, score_stride);
                }
            } else {
                const uint32_t col = tok - phys_hot_end;
                for (uint32_t m = 0u; m < M; ++m) {
                    if (causal && tok > phys_past_len + m) continue;
                    const float sc = pro7_score_tok_i4_q12_udot8_fp16q(
                        row72, sh.tile.scan.q_idx_fp16 + m * kIdxHeads * kIdxDim,
                        sh.tile.scan.w + m * kIdxHeads);
                    d_scores_ptr[uint64_t{m} * score_stride + col] = pro7_score_key(sc);
                }
            }
        };

        auto load_partial_block = [&](uint32_t blk) {
            const uint2* __restrict__ src2 = reinterpret_cast<const uint2*>(
                idx_i4_ptr + uint64_t{blk * 64u} * kIdxI4RowBytes);
            const uint32_t limit = min(64u, phys_eff_past - blk * 64u) * 9u;
            for (uint32_t i = lane; i < limit; i += 64u) tile2[i] = src2[i];
            pro7_wait_lgkm();
        };

        for (uint32_t phase = 0u; phase <= uint32_t(box); ++phase) {
            const uint32_t lo = phase ? seed : first;
            const uint32_t hi = phase ? last : seed;

            if (phase) {
                if (blockIdx.x < M) {
                    const uint32_t m = blockIdx.x;
                    auto& sample = sh.tile.scan.sample;
                    sample[threadIdx.x] = 0u;
                    __syncthreads();
                    const uint32_t sample_n = seed * 64u - phys_hot_end;
                    for (uint32_t i = threadIdx.x; i < sample_n; i += 256u) {
                        atomicAdd(&sample[d_scores_ptr[uint64_t{m} * score_stride + i] >> 24], 1u);
                    }
                    __syncthreads();
                    if (!threadIdx.x) {
                        uint32_t r = topk;
                        uint32_t bin = 255u;
                        while (bin && sample[bin] < r) r -= sample[bin--];
                        thresh_buf[m] = bin << 24;
                    }
                }
                pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
                if (threadIdx.x < M) sh.tile.scan.thresh[threadIdx.x] = thresh_buf[threadIdx.x];
                __syncthreads();
            }

            if (phase == 0u) {
                // Software-pipelined 5 x uint4 (4,608 B) unbranched coalesced block loader!
                const uint32_t full_hi = phys_eff_past >> 6;
                const uint32_t pipe_hi = (hi < full_hi) ? hi : full_hi;
                uint32_t b = lo + (tid >> 6);
                if (b < pipe_hi) {
                    const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(
                        idx_i4_ptr + uint64_t{b * 64u} * kIdxI4RowBytes);
                    uint4 r0 = s0[lane + 0u];
                    uint4 r1 = s0[lane + 64u];
                    uint4 r2 = s0[lane + 128u];
                    uint4 r3 = s0[lane + 192u];
                    uint4 r4 = (lane < 32u) ? s0[lane + 256u] : make_uint4(0u, 0u, 0u, 0u);

                    for (; b < pipe_hi; b += waves) {
                        tile4[lane + 0u]   = r0;
                        tile4[lane + 64u]  = r1;
                        tile4[lane + 128u] = r2;
                        tile4[lane + 192u] = r3;
                        if (lane < 32u) tile4[lane + 256u] = r4;
                        pro7_wait_lgkm();

                        const uint32_t bn = b + waves;
                        if (bn < pipe_hi) {
                            const uint4* __restrict__ sn = reinterpret_cast<const uint4*>(
                                idx_i4_ptr + uint64_t{bn * 64u} * kIdxI4RowBytes);
                            r0 = sn[lane + 0u];
                            r1 = sn[lane + 64u];
                            r2 = sn[lane + 128u];
                            r3 = sn[lane + 192u];
                            if (lane < 32u) r4 = sn[lane + 256u];
                        }
                        if (fast_q8 && b * 64u >= phys_hot_end && b < (phys_past_len >> 6))
                            pro7_scan_q8_fast_loop(b);
                        else
                            score_loaded_block(b);
#if defined(PRO7_CPU_TEST)
                        ::pro7_emu_wave_sync();
#endif
                    }
                }
                // Handle single final partial block (if any)
                for (; b < hi; b += waves) {
                    load_partial_block(b);
                    score_loaded_block(b);
#if defined(PRO7_CPU_TEST)
                        ::pro7_emu_wave_sync();
#endif
                }
            } else {
                // Phase 1 (Box64 enabled): cooperative Wave64 128B coalesced block pruner!
                const float extra_rel = use_q12 ? (1.0f / 2047.0f) : (1.0f / 127.0f);
                const uint32_t full_hi = phys_eff_past >> 6;
                uint32_t skipped_cnt = 0u;
                for (uint32_t b = lo + (tid >> 6); b < hi; b += waves) {
                    const Box64Meta8 meta = lp->box64_meta[b];
                    const bool skip = pro7_box64_can_prune_wave64(
                        M, use_q12 ? sh.tile.scan.q_idx_fp16 : q_idx, sh.tile.scan.w, sh.tile.scan.q_norm,
                        sh.tile.scan.thresh, meta, lp->box64_minmax + uint64_t{b} * kBox64MinMaxBytes,
                        extra_rel, lane);
                    if (skip) {
                        ++skipped_cnt;
                        const uint32_t tok = b * 64u + lane;
                        if (tok >= phys_hot_end && tok < phys_eff_past) {
                            const uint32_t col = tok - phys_hot_end;
                            for (uint32_t m = 0u; m < M; ++m) {
                                if (causal && tok > phys_past_len + m) continue;
                                d_scores_ptr[uint64_t{m} * score_stride + col] = 0u;
                            }
                        }
                        continue;
                    }
                    if (b < full_hi) {
                        const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(
                            idx_i4_ptr + uint64_t{b * 64u} * kIdxI4RowBytes);
                        const uint4 r0 = s0[lane + 0u];
                        const uint4 r1 = s0[lane + 64u];
                        const uint4 r2 = s0[lane + 128u];
                        const uint4 r3 = s0[lane + 192u];
                        const uint4 r4 = (lane < 32u) ? s0[lane + 256u] : make_uint4(0u, 0u, 0u, 0u);
                        tile4[lane + 0u]   = r0;
                        tile4[lane + 64u]  = r1;
                        tile4[lane + 128u] = r2;
                        tile4[lane + 192u] = r3;
                        if (lane < 32u) tile4[lane + 256u] = r4;
                        pro7_wait_lgkm();
                    } else {
                        load_partial_block(b);
                    }
                    score_loaded_block(b);
#if defined(PRO7_CPU_TEST)
                        ::pro7_emu_wave_sync();
#endif
                }
                if (lane == 0u && skipped_cnt > 0u) atomicSub(active_blocks, skipped_cnt);
            }

            // Before the final scan->select barrier, cooperatively zero the 3 global radix
            // histogram buffers d_hist[0 .. 3*kMaxDecodeM*2048 - 1] at zero extra barrier cost!
            if (phase == uint32_t(box)) {
                uint4* __restrict__ h4 = reinterpret_cast<uint4*>(st->d_hist);
                const uint32_t zero_u4 = (3u * kMaxDecodeM * kPro7RadixMaxBins) >> 2;
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t i = tid; i < zero_u4; i += step) h4[i] = z4;
            }
            pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
        }
    }

    if (threadIdx.x == 0u) {
        sh.ctx.it_act_blks = *active_blocks;
        sh.ctx.local_gen = local_gen;
    }
    if (!tid && st->profile_decode) sh.ctx.ticks.scanned = pro7_memrealtime();
    __syncthreads();
}

__device__ __attribute__((noinline)) void pro7_op_dsa_select(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const uint32_t L = vctx.dsa_layer;
    const uint32_t slot_id = vctx.it_slot;
    const uint32_t tok_base = vctx.it_tok_base;
    const uint32_t M = vctx.it_m;
    const uint32_t past_len = vctx.it_past;
    const uint32_t topk = vctx.it_eff_topk;
    const uint32_t cmd_flags = vctx.it_flags;
    const uint32_t cmd_aux = vctx.it_aux;
    uint32_t local_gen = vctx.local_gen;

    const Pro7LayerDevicePtrs* lp = &st->layers[L];
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t step = gridDim.x * blockDim.x;
    const uint32_t sl_idx = slot_id * kDsaLayers + L;
    const bool causal = (cmd_flags & kPro7FlagCausal) != 0u;
    const uint32_t eff_past = past_len + (causal ? M : 0u);
    const uint32_t hot_end_raw = ((cmd_flags & kPro7FlagHotPrefix) != 0u) ? cmd_aux : 0u;
    const uint32_t hot_end = (hot_end_raw < eff_past) ? hot_end_raw : eff_past;
    const uint32_t phys_hot_end = tok_base + hot_end;
    const uint32_t phys_past_len = tok_base + past_len;
    const uint32_t avail = eff_past - hot_end;

    if (avail > topk) {
        const uint32_t start_gen = local_gen;
        pro7_select(st, M, phys_past_len, phys_hot_end, causal, lp->max_tokens, topk, sh.tile, local_gen);
        // Rows have disjoint histograms and IDs. Every row runs exactly the same five
        // grid-barrier generations (P0 flush, P1, P2, count, scatter) except a row with
        // k_eff == 0 (returns before any barrier); join so that no CTA reads another
        // row's IDs or starts MQA early, and so the generation count stays symmetric.
        if (M > 1u) {
            while (local_gen - start_gen < 5u) pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
        }
    }

    if (!tid && st->profile_decode) sh.ctx.ticks.selected = pro7_memrealtime();

    if ((cmd_flags & kPro7FlagStashTopk) != 0u && st->d_topk_stash &&
        st->d_topk_stash_count && st->d_topk_stash_gen && st->d_topk_stash_m) {
        int32_t* stash_dst = st->d_topk_stash + uint64_t{sl_idx} * kMaxDecodeM * kMaxTopK;
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t vis_k = min(topk, pro7_visible(phys_past_len, phys_hot_end, m, causal));
            const int32_t* src_row = st->d_topk_ids + uint64_t{m} * kMaxTopK;
            int32_t* dst_row = stash_dst + uint64_t{m} * kMaxTopK;
            for (uint32_t j = tid; j < vis_k; j += step) dst_row[j] = src_row[j];
            if (tid == 0u) st->d_topk_stash_count[sl_idx * kMaxDecodeM + m] = vis_k;
        }
        if (tid == 0u) {
            st->d_topk_stash_m[sl_idx] = M;
            uint32_t ng = st->d_topk_stash_gen[sl_idx] + 1u;
            if (ng == 0u) ng = 1u;
            // Only CTA 0 publishes the response. MQA reads d_topk_ids,
            // so the split barrier can also publish the stash for the next RPC.
            st->d_topk_stash_gen[sl_idx] = ng;
            sh.ctx.rsp_reserved = ng;
        }
    }
    if (threadIdx.x == 0u) sh.ctx.local_gen = local_gen;
    __syncthreads();
}

__device__ __attribute__((noinline)) void pro7_op_dsa_mqa_combine(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const uint32_t L = vctx.dsa_layer;
    const uint32_t slot_id = vctx.it_slot;
    const uint32_t tok_base = vctx.it_tok_base;
    const uint32_t M = vctx.it_m;
    const uint32_t past_len = vctx.it_past;
    const uint32_t topk = vctx.it_eff_topk;
    const uint32_t cmd_flags = vctx.it_flags;
    const uint32_t cmd_aux = vctx.it_aux;
    const bool use_stash = (vctx.it_use_stash != 0u);
    const uint32_t dual_k8v8 = vctx.dual_k8v8;
    uint32_t local_gen = vctx.local_gen;

    const Pro7LayerDevicePtrs* lp = &st->layers[L];
    const uint32_t eff_flags = dual_k8v8 ? (cmd_flags | kPro7FlagDualK8v8) : (cmd_flags & ~kPro7FlagDualK8v8);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n_splits = gridDim.x / M;
    const uint32_t sl_idx = slot_id * kDsaLayers + L;
    const bool is_lend = use_stash && ((cmd_flags & kPro7FlagLendDonor) != 0u);
    const bool causal = (!use_stash) && ((cmd_flags & kPro7FlagCausal) != 0u);
    const uint32_t eff_past = past_len + (causal ? M : 0u);
    const uint32_t hot_end_raw = (!use_stash && (cmd_flags & kPro7FlagHotPrefix) != 0u) ? cmd_aux : 0u;
    const uint32_t hot_end = (hot_end_raw < eff_past) ? hot_end_raw : eff_past;

    if (use_stash && tid == 0u) *st->d_skv_hits = 0u;
    uint32_t stash_m_rows = M;
    uint32_t max_tok_excl = 0xFFFFFFFFu;
    const int32_t* mqa_topk_base = st->d_topk_ids;

    if (use_stash) {
        const uint32_t gen = (st->d_topk_stash && st->d_topk_stash_gen) ? st->d_topk_stash_gen[sl_idx] : 0u;
        const uint32_t st_m = (st->d_topk_stash_m) ? st->d_topk_stash_m[sl_idx] : 0u;
        const bool gen_miss = (gen == 0u) || (!is_lend && cmd_aux != 0u && gen != cmd_aux);
        const bool m_miss   = (st_m == 0u) || (!is_lend && M > st_m);
        if (gen_miss || m_miss) {
            pro7_grid_barrier(st->d_bar_cnt, local_gen);
            if (threadIdx.x == 0u) {
                sh.ctx.local_gen = local_gen;
                sh.ctx.status = static_cast<uint32_t>(Pro7Status::OverflowFallback);
                sh.ctx.rsp_aux = 0u;
                sh.ctx.rsp_reserved = gen;
            }
            __syncthreads();
            return;
        }
        stash_m_rows = st_m;
        mqa_topk_base = st->d_topk_stash + uint64_t{sl_idx} * kMaxDecodeM * kMaxTopK;
        if (is_lend) max_tok_excl = tok_base + cmd_aux;
        if (threadIdx.x == 0u) sh.ctx.rsp_reserved = gen;
    }
    if (use_stash) pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);

    const uint32_t active_ctas = n_splits * M;
    if (blockIdx.x < active_ctas && topk > 0u) {
        const uint32_t m = blockIdx.x / n_splits;
        const uint32_t s = blockIdx.x % n_splits;
        const uint32_t stash_row = (use_stash && is_lend)
            ? ((M == 1u) ? (stash_m_rows - 1u) : min(m, stash_m_rows - 1u))
            : m;
        const uint32_t row_k = use_stash
            ? min(topk, st->d_topk_stash_count[sl_idx * kMaxDecodeM + stash_row])
            : min(topk, pro7_visible(tok_base + past_len, tok_base + hot_end, m, causal));
        pro7_sparse_mqa_split_work(
            m, s, n_splits, L, row_k,
            st->d_query + uint64_t{m} * kQHeads * kHeadDim,
            mqa_topk_base + uint64_t{stash_row} * kMaxTopK,
            lp->k4v2, lp->pin_bitmap, lp->sp_index, lp->skv_pool,
            lp->sp_table_cap, lp->skv_slots, eff_flags,
            st->d_split_m, st->d_split_l, st->d_split_o, st->d_skv_hits, blockIdx.x,
            sh.tile.mqa, max_tok_excl);
    }
    pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
    if (!tid && st->profile_decode) sh.ctx.ticks.split = pro7_memrealtime();

    if (blockIdx.x < 4u * M) {
        const uint32_t m = blockIdx.x / 4u;
        pro7_sparse_mqa_combine_row(
            m * n_splits, n_splits, L, eff_flags,
            st->d_split_m, st->d_split_l, st->d_split_o,
            sh.ctx.it_a_out + uint64_t{m} * kQHeads * kHeadDim,
            sh.ctx.it_l_out + uint64_t{m} * kQHeads, blockIdx.x % 4u, 1u);
    }
    pro7_grid_barrier(st->d_bar_cnt, local_gen);

    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = static_cast<uint32_t>(Pro7Status::Ok);
        sh.ctx.rsp_aux = (sh.ctx.it_act_blks << 16) | (*st->d_skv_hits & 0xFFFFu);
    }
    __syncthreads();
}

__device__ __attribute__((noinline)) void pro7_op_append_kv(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const uint32_t cur_num_slots = vctx.cur_num_slots;
    const uint32_t cur_slot_stride = vctx.cur_slot_stride;
    const uint32_t dual_k8v8 = vctx.dual_k8v8;

    const uint32_t tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride_g = gridDim.x * blockDim.x;
    const bool cmd_multi = (cptr->flags & kPro7FlagMultiSlot) != 0u;
    const uint32_t cmd_layer = cmd_multi ? unpack_layer(cptr->layer) : cptr->layer;
    const uint32_t cmd_slot_id = unpack_slot(cptr->layer, cptr->flags);
    const uint32_t cmd_past = cptr->past_len;
    const uint32_t tok_base = cmd_slot_id * cur_slot_stride;
    const uint32_t phys_past = tok_base + cmd_past;
    const bool cmd_dual = (cptr->flags & kPro7FlagDualK8v8) != 0u;
    const bool sidecar_dual = (dual_k8v8 != 0u);
    const uint32_t expect_skv = ((cptr->flags & kPro7FlagHasSkvRes) != 0u) ? cptr->aux : 0u;
    const Pro7LayerDevicePtrs* lp = &st->layers[cmd_layer];

    uint32_t status = static_cast<uint32_t>(Pro7Status::Ok);
    uint32_t rsp_aux = 0u;

    if (cmd_dual != sidecar_dual || cptr->payload_bytes < sizeof(AppendChunkHdr) || cmd_slot_id >= cur_num_slots) {
        status = static_cast<uint32_t>(Pro7Status::BadDesc);
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = status; }
        __syncthreads();
        return;
    }
    const bool coherent = (cptr->flags & kPro7FlagCoherentAppend) != 0u;
    const uint8_t* pay = coherent
        ? st->d_append_slab_host + append_host_offset(vctx.cmd_head, cptr->payload_offset,
                                                      vctx.d_append_slab != nullptr)
        : vctx.d_append_slab + cptr->payload_offset;
    const auto* hdr = reinterpret_cast<const AppendChunkHdr*>(pay);
    // W112-B: Read coherent PCIe header ONCE per CTA (60 reads vs 30,720 redundant PCIe reads!).
    if (threadIdx.x == 0u) {
        sh.ctx.app_n_tok = pro7_sys_load_u32_acq(&hdr->n_tok);
        sh.ctx.app_n_skv = pro7_sys_load_u32_acq(&hdr->n_skv);
    }
    __syncthreads();
    const uint32_t n_tok = sh.ctx.app_n_tok;
    const uint32_t n_skv = sh.ctx.app_n_skv;
    if (n_tok != cptr->n_tokens || n_skv != expect_skv ||
        append_payload_bytes(n_tok, n_skv, sidecar_dual) > cptr->payload_bytes) {
        status = static_cast<uint32_t>(Pro7Status::BadDesc);
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = status; }
        __syncthreads();
        return;
    }
    if (uint64_t{cmd_past} + uint64_t{n_tok} > cur_slot_stride ||
        uint64_t{phys_past} + uint64_t{n_tok} > lp->max_tokens) {
        status = static_cast<uint32_t>(Pro7Status::OobSeq);
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = status; }
        __syncthreads();
        return;
    }

    const uint64_t k4v2_sz = align_up_u64(uint64_t{n_tok} * kK4V2RowBytes, 64ull);
    const uint64_t idx_sz  = align_up_u64(uint64_t{n_tok} * kIdxI4RowBytes, 64ull);
    const uint64_t pin_sz  = align_up_u64((uint64_t{n_tok} + 7ull) / 8ull, 64ull);
    const uint8_t* src_k4v2 = pay + sizeof(AppendChunkHdr);
    const uint8_t* src_idx  = src_k4v2 + k4v2_sz;
    const uint8_t* src_skv  = src_idx + idx_sz + pin_sz;

    const uint64_t total_k4v2_u4 = (uint64_t{n_tok} * kK4V2RowBytes) >> 4;
    const uint4* sk_u4 = reinterpret_cast<const uint4*>(src_k4v2);
    uint4* dk_u4 = reinterpret_cast<uint4*>(lp->k4v2 + uint64_t{phys_past} * kK4V2RowBytes);
    for (uint64_t i = tid_g; i < total_k4v2_u4; i += stride_g) dk_u4[i] = sk_u4[i];

    const uint64_t total_idx_u2 = (uint64_t{n_tok} * kIdxI4RowBytes) >> 3;
    const uint2* si_u2 = reinterpret_cast<const uint2*>(src_idx);
    uint2* di_u2 = reinterpret_cast<uint2*>(lp->idx_i4 + uint64_t{phys_past} * kIdxI4RowBytes);
    for (uint64_t i = tid_g; i < total_idx_u2; i += stride_g) di_u2[i] = si_u2[i];

    if (lp->box64_meta && n_tok > 0u) {
        const uint32_t b0 = phys_past >> 6;
        const uint32_t b1 = (phys_past + n_tok - 1u) >> 6;
        const uint32_t slot_blk0 = tok_base >> 6;
        for (uint32_t b = b0 + tid_g; b <= b1 && b < lp->n_blocks; b += stride_g) {
            lp->box64_meta[b].g_scale_flags[1] |= kBoxFlagMutable;
        }
        const uint32_t b_full_end = (phys_past + n_tok) >> 6;
        if (lp->box64_minmax && b_full_end > b0) {
            pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
            const uint32_t d = threadIdx.x;
            const uint32_t g = d >> 5;
            for (uint32_t blk = b0 + blockIdx.x; blk < b_full_end && blk < lp->n_blocks; blk += gridDim.x) {
                if (d == 0u) sh.tile.b64.bad = 0u;
                if (d < 4u) sh.tile.b64.gm[d] = 0.0f;
                __syncthreads();
                const uint32_t tok_lo = blk * kBoxBlockSize;
                float lo = 3.402823466e+38f, hi = -3.402823466e+38f, gm_loc = 0.0f;
                uint32_t bad_loc = 0u;
                if (d < kIdxDim) {
                    for (uint32_t t = tok_lo; t < tok_lo + kBoxBlockSize; ++t) {
                        const uint8_t* kr = lp->idx_i4 + uint64_t{t} * kIdxI4RowBytes;
                        const float gs = pro7_fp16_to_f32(*reinterpret_cast<const uint16_t*>(kr + 64 + g * 2));
                        if (!isfinite(gs) || gs < 0.0f || gs > 65504.0f) { bad_loc = 1u; break; }
                        gm_loc = fmaxf(gm_loc, gs);
                        const uint8_t byte = kr[d >> 1];
                        const uint32_t nib = (d & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                        const float kv = (static_cast<float>(nib) - 7.5f) * gs;
                        lo = fminf(lo, kv);
                        hi = fmaxf(hi, kv);
                    }
                    if (bad_loc) atomicOr(&sh.tile.b64.bad, 1u);
                    if ((d & 31u) == 0u) sh.tile.b64.gm[g] = gm_loc;
                }
                __syncthreads();
                const uint16_t sfl = (blk == slot_blk0) ? kBoxFlagSinkPin : 0u;
                if (d < kIdxDim) {
                    if (sh.tile.b64.bad) {
                        lp->box64_minmax[uint64_t{blk} * kBox64MinMaxBytes + d] = 0xF0u;
                    } else {
                        uint16_t mg_bits = pro7_f32_to_fp16(sh.tile.b64.gm[g]);
                        if (pro7_fp16_to_f32(mg_bits) < sh.tile.b64.gm[g]) mg_bits = static_cast<uint16_t>(mg_bits + 1u);
                        const float mg = pro7_fp16_to_f32(mg_bits);
                        uint8_t pk = 0xF0u;
                        if (mg == 0.0f) {
                            pk = (lo == 0.0f && hi == 0.0f) ? 0x77u : 0xF0u;
                            if (pk == 0xF0u) atomicOr(&sh.tile.b64.bad, 1u);
                        } else if (isfinite(mg) && mg > 0.0f) {
                            const float inv = 1.0f / mg;
                            int l_n = static_cast<int>(floorf(lo * inv + 7.5f));
                            int h_n = static_cast<int>(ceilf(hi * inv + 7.5f));
                            l_n = (l_n < 0) ? 0 : ((l_n > 15) ? 15 : l_n);
                            h_n = (h_n < 0) ? 0 : ((h_n > 15) ? 15 : h_n);
                            while (l_n > 0 && (static_cast<float>(l_n) - 7.5f) * mg > lo) --l_n;
                            while (h_n < 15 && (static_cast<float>(h_n) - 7.5f) * mg < hi) ++h_n;
                            if (l_n <= h_n && (static_cast<float>(l_n) - 7.5f) * mg <= lo &&
                                (static_cast<float>(h_n) - 7.5f) * mg >= hi) {
                                pk = static_cast<uint8_t>((l_n & 0xFu) | ((h_n & 0xFu) << 4));
                            } else {
                                atomicOr(&sh.tile.b64.bad, 1u);
                            }
                        } else {
                            atomicOr(&sh.tile.b64.bad, 1u);
                        }
                        lp->box64_minmax[uint64_t{blk} * kBox64MinMaxBytes + d] = pk;
                    }
                }
                __syncthreads();
                if (d == 0u) {
                    uint16_t mb[4];
                    for (int i = 0; i < 4; ++i) {
                        uint16_t h = pro7_f32_to_fp16(sh.tile.b64.gm[i]);
                        if (pro7_fp16_to_f32(h) < sh.tile.b64.gm[i]) h = static_cast<uint16_t>(h + 1u);
                        mb[i] = static_cast<uint16_t>(h & kBoxScaleMask);
                    }
                    lp->box64_meta[blk] = Box64Meta8{{
                        static_cast<uint16_t>(mb[0] | (sh.tile.b64.bad ? kBoxFlagVaultedInf : 0u)),
                        mb[1],
                        static_cast<uint16_t>(mb[2] | sfl),
                        static_cast<uint16_t>(mb[3] | kBoxFlagBuilt)
                    }};
                }
                __syncthreads();
            }
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0 && n_skv > 0u &&
        lp->skv_pool && lp->sp_index && lp->pin_bitmap && lp->sp_table_cap > 0u) {
        const uint64_t rec_pay = sidecar_dual ? kSkvDualRowBytes : kSkvResY1RowBytes;
        const uint64_t rec_stride = sizeof(SkvRecordHdr) + rec_pay;
        const uint32_t max_p = (lp->sp_table_cap < kSkvMaxProbe) ? lp->sp_table_cap : kSkvMaxProbe;
        for (uint32_t r = 0; r < n_skv; ++r) {
            const auto* rh = reinterpret_cast<const SkvRecordHdr*>(src_skv + uint64_t{r} * rec_stride);
            if (rh->tok >= cur_slot_stride) { status = static_cast<uint32_t>(Pro7Status::OobSeq); break; }
            const uint32_t phys_tok = tok_base + rh->tok;
            if (phys_tok >= lp->max_tokens) { status = static_cast<uint32_t>(Pro7Status::OobSeq); break; }
            const uint8_t* rp = src_skv + uint64_t{r} * rec_stride + sizeof(SkvRecordHdr);
            const uint32_t start_b = side_pool_bucket(phys_tok, lp->sp_table_cap);
            uint32_t existing_slot = kSidePoolEmptySlot;
            uint32_t empty_idx = kSidePoolEmptySlot;
            for (uint32_t p = 0; p < max_p; ++p) {
                uint32_t idx = start_b + p;
                if (idx >= lp->sp_table_cap) idx -= lp->sp_table_cap;
                const uint32_t cur_slot = lp->sp_index[idx];
                if (cur_slot == kSidePoolEmptySlot) { empty_idx = idx; break; }
                if (cur_slot < lp->skv_slots) {
                    const uint32_t cur_tok = sidecar_dual
                        ? reinterpret_cast<const SkvDualK8v8*>(lp->skv_pool + uint64_t{cur_slot} * kSkvDualRowBytes)->tok_id
                        : reinterpret_cast<const SkvResidualY1*>(lp->skv_pool + uint64_t{cur_slot} * kSkvResY1RowBytes)->tok_id;
                    if (cur_tok == phys_tok) { existing_slot = cur_slot; break; }
                }
            }
            if (existing_slot != kSidePoolEmptySlot) {
                uint8_t* dp = lp->skv_pool + uint64_t{existing_slot} * rec_pay;
                for (uint64_t b = 0; b < rec_pay; ++b) dp[b] = rp[b];
                if (sidecar_dual) reinterpret_cast<SkvDualK8v8*>(dp)->tok_id = phys_tok;
                else reinterpret_cast<SkvResidualY1*>(dp)->tok_id = phys_tok;
                lp->pin_bitmap[phys_tok >> 5] |= (1u << (phys_tok & 31u));
            } else if (empty_idx != kSidePoolEmptySlot) {
                const uint32_t slot = st->d_skv_alloc[cmd_layer];
                if (slot >= lp->skv_slots) { status = static_cast<uint32_t>(Pro7Status::SkvFull); break; }
                uint8_t* dp = lp->skv_pool + uint64_t{slot} * rec_pay;
                for (uint64_t b = 0; b < rec_pay; ++b) dp[b] = rp[b];
                if (sidecar_dual) reinterpret_cast<SkvDualK8v8*>(dp)->tok_id = phys_tok;
                else reinterpret_cast<SkvResidualY1*>(dp)->tok_id = phys_tok;
                lp->sp_index[empty_idx] = slot;
                lp->pin_bitmap[phys_tok >> 5] |= (1u << (phys_tok & 31u));
                st->d_skv_alloc[cmd_layer] = slot + 1u;
            } else {
                status = static_cast<uint32_t>(Pro7Status::SkvFull);
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t end_pos = cmd_past + n_tok;
        const uint32_t sl_idx = cmd_slot_id * kDsaLayers + cmd_layer;
        if (st->d_slot_past_len && end_pos > st->d_slot_past_len[sl_idx]) st->d_slot_past_len[sl_idx] = end_pos;
        if (cmd_slot_id == 0u && end_pos > st->d_layer_past_len[cmd_layer]) st->d_layer_past_len[cmd_layer] = end_pos;
        rsp_aux = st->d_slot_past_len ? st->d_slot_past_len[sl_idx] : end_pos;
    }
    pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = status;
        sh.ctx.rsp_aux = rsp_aux;
    }
    __syncthreads();
}

__device__ __attribute__((noinline)) void pro7_op_configure_or_reset(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const uint32_t cur_num_slots = vctx.cur_num_slots;
    const uint32_t cur_slot_stride = vctx.cur_slot_stride;
    const uint32_t tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride_g = gridDim.x * blockDim.x;
    const auto op = static_cast<Pro7Opcode>(cptr->opcode);

    uint32_t status = static_cast<uint32_t>(Pro7Status::Ok);
    uint32_t rsp_aux = 0u;

    if (op == Pro7Opcode::ConfigureSlots) {
        const Pro7SlotPartitionPlan plan = Pro7SlotPartitionPlan::build(st->layers[0].max_tokens, cptr->n_tokens);
        if (cptr->layer != kLayerAll || !plan.verify_disjoint()) {
            status = static_cast<uint32_t>(Pro7Status::BadDesc);
        } else {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                if (st->d_num_slots) *st->d_num_slots = plan.num_slots;
                if (st->d_slot_stride) *st->d_slot_stride = static_cast<uint32_t>(plan.slot_stride);
                for (uint32_t l = 0u; l < kDsaLayers; ++l) {
                    st->d_layer_past_len[l] = 0u;
                    st->d_skv_alloc[l] = 0u;
                }
                for (uint32_t i = 0u; i < kMaxPro7Slots * kDsaLayers; ++i) {
                    if (st->d_slot_past_len) st->d_slot_past_len[i] = 0u;
                    if (st->d_topk_stash_gen) st->d_topk_stash_gen[i] = 0u;
                    if (st->d_topk_stash_m) st->d_topk_stash_m[i] = 0u;
                }
                rsp_aux = static_cast<uint32_t>(plan.slot_stride);
            }
            for (uint32_t l = 0u; l < kDsaLayers; ++l) {
                const Pro7LayerDevicePtrs* lp = &st->layers[l];
                if (lp->box64_meta && lp->n_blocks > 0u) {
                    const Box64Meta8 zero_meta{{0u, 0u, 0u, 0u}};
                    for (uint32_t b = tid_g; b < lp->n_blocks; b += stride_g) lp->box64_meta[b] = zero_meta;
                }
                const uint32_t pw = (lp->max_tokens + 31u) / 32u;
                if (lp->pin_bitmap) {
                    for (uint32_t i = tid_g; i < pw; i += stride_g) lp->pin_bitmap[i] = 0u;
                }
                if (lp->sp_index) {
                    for (uint32_t i = tid_g; i < lp->sp_table_cap; i += stride_g) lp->sp_index[i] = kSidePoolEmptySlot;
                }
            }
        }
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = status; sh.ctx.rsp_aux = rsp_aux; }
        __syncthreads();
        return;
    }

    const bool cmd_multi = (cptr->flags & kPro7FlagMultiSlot) != 0u;
    const uint32_t cmd_layer = cmd_multi ? unpack_layer(cptr->layer) : cptr->layer;
    const uint32_t cmd_slot_id = unpack_slot(cptr->layer, cptr->flags);
    const uint32_t cmd_past = cptr->past_len;
    const uint32_t reset_slot = cmd_multi ? cmd_slot_id : ((cur_num_slots == 1u) ? 0u : kSlotAll);
    if ((cmd_layer >= kDsaLayers && cmd_layer != kLayerAll) ||
        (reset_slot >= cur_num_slots && reset_slot != kSlotAll) ||
        cmd_past > cur_slot_stride) {
        status = static_cast<uint32_t>(Pro7Status::BadDesc);
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = status; }
        __syncthreads();
        return;
    }
    const uint32_t l_beg = (cmd_layer == kLayerAll) ? 0u : cmd_layer;
    const uint32_t l_end = (cmd_layer == kLayerAll) ? kDsaLayers : (cmd_layer + 1u);
    const uint32_t s_beg = (reset_slot == kSlotAll) ? 0u : reset_slot;
    const uint32_t s_end = (reset_slot == kSlotAll) ? cur_num_slots : (reset_slot + 1u);
    const bool full_reset = (reset_slot == kSlotAll) || (cur_num_slots == 1u);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (uint32_t s = s_beg; s < s_end; ++s) {
            for (uint32_t l = l_beg; l < l_end; ++l) {
                if (st->d_slot_past_len) st->d_slot_past_len[s * kDsaLayers + l] = cmd_past;
                if (st->d_topk_stash_gen) st->d_topk_stash_gen[s * kDsaLayers + l] = 0u;
                if (st->d_topk_stash_m) st->d_topk_stash_m[s * kDsaLayers + l] = 0u;
                if (s == 0u) st->d_layer_past_len[l] = cmd_past;
                if (full_reset && cmd_past == 0u) st->d_skv_alloc[l] = 0u;
            }
        }
        rsp_aux = cmd_past;
    }
    for (uint32_t l = l_beg; l < l_end; ++l) {
        const Pro7LayerDevicePtrs* lp = &st->layers[l];
        const Box64Meta8 zero_meta{{0u, 0u, 0u, 0u}};
        for (uint32_t s = s_beg; s < s_end; ++s) {
            const uint32_t tok_base = s * cur_slot_stride;
            if (lp->box64_meta && lp->n_blocks > 0u) {
                const uint32_t b_start = (tok_base + cmd_past) >> 6;
                const uint32_t b_end = (cur_num_slots == 1u)
                    ? lp->n_blocks
                    : min(lp->n_blocks, (tok_base + cur_slot_stride) >> 6);
                for (uint32_t b = b_start + tid_g; b < b_end; b += stride_g) lp->box64_meta[b] = zero_meta;
            }
            if (cmd_past == 0u && lp->pin_bitmap) {
                const uint32_t w_start = tok_base >> 5;
                const uint32_t w_end = (cur_num_slots == 1u)
                    ? ((lp->max_tokens + 31u) / 32u)
                    : ((tok_base + cur_slot_stride) >> 5);
                for (uint32_t i = w_start + tid_g; i < w_end; i += stride_g) lp->pin_bitmap[i] = 0u;
            }
        }
        if (full_reset && cmd_past == 0u && lp->sp_index) {
            for (uint32_t i = tid_g; i < lp->sp_table_cap; i += stride_g) lp->sp_index[i] = kSidePoolEmptySlot;
        }
    }
    pro7_grid_barrier(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = status; sh.ctx.rsp_aux = rsp_aux; }
    __syncthreads();
}

__device__ __attribute__((noinline)) void pro7_op_dsa_dispatch(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    const uint64_t qo_slab_bytes = vctx.qo_slab_bytes;
    const uint32_t cur_num_slots = vctx.cur_num_slots;
    const uint32_t cur_slot_stride = vctx.cur_slot_stride;
    const auto op = static_cast<Pro7Opcode>(cptr->opcode);
    const bool is_batch_slots = (op == Pro7Opcode::DsaDecodeBatchSlots);
    const bool is_slotwise    = (op == Pro7Opcode::DsaDecodeSlotwise);
    const bool is_multi_hdr   = is_batch_slots || is_slotwise;
    const bool is_prefill     = (op == Pro7Opcode::DsaPrefillChunk);
    const bool is_rolm        = (op == Pro7Opcode::DsaDecodeRolmR2);
    const bool cmd_multi      = (cptr->flags & kPro7FlagMultiSlot) != 0u;
    const uint32_t dsa_layer  = is_multi_hdr ? cptr->layer : (cmd_multi ? unpack_layer(cptr->layer) : cptr->layer);
    const uint32_t cmd_slot_id = unpack_slot(cptr->layer, cptr->flags);
    const uint32_t total_m    = cptr->n_tokens;
    const bool causal         = (!is_multi_hdr && !is_rolm) && ((cptr->flags & kPro7FlagCausal) != 0u);
    const uint64_t req_need   = is_batch_slots ? batch_slots_req_bytes(total_m)
                              : (is_slotwise ? slotwise_req_bytes(total_m)
                              : (is_rolm ? decode_q_attn_bytes(total_m) : decode_req_bytes(total_m)));
    const uint64_t rsp_need   = is_batch_slots ? batch_slots_rsp_bytes(total_m)
                              : (is_slotwise ? slotwise_rsp_bytes(total_m)
                                             : decode_rsp_bytes(total_m));

    bool desc_ok = (dsa_layer < kDsaLayers) && (total_m >= 1u) &&
                   (cptr->payload_offset <= qo_slab_bytes) &&
                   (req_need <= qo_slab_bytes - cptr->payload_offset) &&
                   (rsp_need <= qo_slab_bytes - cptr->payload_offset);
    if (is_batch_slots) {
        desc_ok = desc_ok && (total_m <= kMaxPro7Slots) && (total_m <= cur_num_slots);
        if (desc_ok) {
            const uint32_t* hsrc = reinterpret_cast<const uint32_t*>(sh.ctx.d_qo_cmd_slab + cptr->payload_offset);
            uint32_t* hdst = reinterpret_cast<uint32_t*>(&sh.bhdr);
            if (threadIdx.x < (sizeof(Pro7BatchSlotsHdr) / sizeof(uint32_t))) hdst[threadIdx.x] = hsrc[threadIdx.x];
            __syncthreads();
            if (sh.bhdr.n_slots != total_m) desc_ok = false;
            for (uint32_t si = 0u; desc_ok && si < total_m; ++si) {
                const auto& e = sh.bhdr.entries[si];
                if (e.slot_id >= cur_num_slots || e.past_len > cur_slot_stride ||
                    e.hot_prefix_end > e.past_len || e.topk == 0u || e.topk > kMaxTopK) {
                    desc_ok = false;
                }
            }
        }
    } else if (is_slotwise) {
        desc_ok = desc_ok && (total_m <= kMaxDecodeM);
        if (desc_ok) {
            const uint32_t* hsrc = reinterpret_cast<const uint32_t*>(sh.ctx.d_qo_cmd_slab + cptr->payload_offset);
            uint32_t* hdst = reinterpret_cast<uint32_t*>(&sh.swhdr);
            for (uint32_t i = threadIdx.x; i < (sizeof(Pro7SlotwiseHdr) / sizeof(uint32_t)); i += blockDim.x) {
                hdst[i] = hsrc[i];
            }
            __syncthreads();
            if (sh.swhdr.n_rows != total_m ||
                sh.swhdr.reserved[0] != 0u || sh.swhdr.reserved[1] != 0u || sh.swhdr.reserved[2] != 0u) {
                desc_ok = false;
            }
            for (uint32_t r = 0u; desc_ok && r < total_m; ++r) {
                const auto& e = sh.swhdr.entries[r];
                if (e.slot_id >= cur_num_slots || e.past_len > cur_slot_stride ||
                    e.hot_prefix_end > e.past_len || e.topk == 0u || e.topk > kMaxTopK) {
                    desc_ok = false;
                }
            }
        }
    } else {
        desc_ok = desc_ok && (cmd_slot_id < cur_num_slots) &&
                  (cptr->topk >= 1u && cptr->topk <= kMaxTopK) &&
                  (is_prefill || total_m <= kMaxDecodeM);
    }

    if (!desc_ok) {
        uint32_t gen = sh.ctx.local_gen;
        pro7_grid_barrier(st->d_bar_cnt, gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }
    if (!is_multi_hdr && !is_rolm &&
        ((is_prefill || causal) ? (uint64_t{cptr->past_len} + uint64_t{total_m}) : uint64_t{cptr->past_len}) > cur_slot_stride) {
        uint32_t gen = sh.ctx.local_gen;
        pro7_grid_barrier(st->d_bar_cnt, gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::OobSeq); }
        __syncthreads();
        return;
    }

    const uint8_t* req_base = sh.ctx.d_qo_cmd_slab + cptr->payload_offset +
                              (is_batch_slots ? sizeof(Pro7BatchSlotsHdr)
                               : (is_slotwise ? sizeof(Pro7SlotwiseHdr) : 0ull));
    uint8_t* rsp_base = sh.ctx.d_qo_rsp_slab + cptr->payload_offset;
    const uint16_t* base_qa = reinterpret_cast<const uint16_t*>(req_base);
    const uint16_t* base_qi = is_rolm ? nullptr
        : reinterpret_cast<const uint16_t*>(req_base + decode_q_attn_bytes(total_m));
    const float* base_wp = is_rolm ? nullptr
        : reinterpret_cast<const float*>(req_base + decode_q_attn_bytes(total_m) + decode_q_idx_bytes(total_m));
    uint16_t* base_ao = reinterpret_cast<uint16_t*>(rsp_base);
    float*    base_lo = reinterpret_cast<float*>(rsp_base + decode_attn_out_bytes(total_m));

    const uint32_t n_iters = is_multi_hdr ? total_m : ((total_m + kMaxDecodeM - 1u) / kMaxDecodeM);
    for (uint32_t it = 0u; it < n_iters; ++it) {
        if (threadIdx.x == 0u) {
            const uint32_t q_off = is_multi_hdr ? it : (it * kMaxDecodeM);
            const uint32_t rem = total_m - q_off;
            const uint32_t sub_m = is_multi_hdr ? 1u : ((rem > kMaxDecodeM) ? kMaxDecodeM : rem);
            const Pro7BatchSlotEntry e = is_slotwise ? sh.swhdr.entries[it] : sh.bhdr.entries[it];
            const uint32_t it_slot = is_multi_hdr ? e.slot_id : cmd_slot_id;
            const uint32_t it_topk = is_multi_hdr ? e.topk : cptr->topk;
            sh.ctx.dsa_layer    = dsa_layer;
            sh.ctx.it_slot      = it_slot;
            sh.ctx.it_tok_base  = it_slot * cur_slot_stride;
            sh.ctx.it_m         = sub_m;
            sh.ctx.it_past      = is_multi_hdr ? e.past_len : (cptr->past_len + (causal ? q_off : 0u));
            sh.ctx.it_topk      = it_topk;
            sh.ctx.it_eff_topk  = it_topk;
            sh.ctx.it_act_blks  = 0u;
            sh.ctx.it_use_stash = is_rolm ? 1u : 0u;
            sh.ctx.it_flags     = is_multi_hdr
                ? ((cptr->flags & ~(kPro7FlagCausal | kPro7FlagHotPrefix)) |
                   (e.hot_prefix_end > 0u ? kPro7FlagHotPrefix : 0u))
                : ((is_prefill && ((cptr->flags & kPro7FlagPrefillOffload) == 0u))
                       ? (cptr->flags & ~kPro7FlagHotPrefix) : cptr->flags);
            sh.ctx.it_aux       = is_multi_hdr
                ? e.hot_prefix_end
                : ((is_prefill && ((cptr->flags & kPro7FlagPrefillOffload) == 0u)) ? 0u : cptr->aux);
            sh.ctx.it_q_attn    = base_qa + uint64_t{q_off} * kQHeads * kHeadDim;
            sh.ctx.it_q_idx     = is_rolm ? nullptr : (base_qi + uint64_t{q_off} * kIdxHeads * kIdxDim);
            sh.ctx.it_w_proj    = is_rolm ? nullptr : (base_wp + uint64_t{q_off} * kIdxHeads);
            sh.ctx.it_a_out     = base_ao + uint64_t{q_off} * kQHeads * kHeadDim;
            sh.ctx.it_l_out     = base_lo + uint64_t{q_off} * kQHeads;
            sh.ctx.status       = static_cast<uint32_t>(Pro7Status::Ok);
        }
        __syncthreads();
        // Op 2 is a single contiguous request. Stage it once instead of
        // fetching each index query 60 times and each Q row once per split.
        const bool decode = op == Pro7Opcode::DsaDecodeStep;
        const auto* src = reinterpret_cast<const uint4*>(sh.ctx.it_q_attn);
        auto* dst = reinterpret_cast<uint4*>(st->d_query);
        const uint32_t vectors = decode ? req_need / sizeof(uint4) : sh.ctx.it_m * kQHeads * kHeadDim / 8u;
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
             i += gridDim.x * blockDim.x) dst[i] = src[i];
        if (decode) {
            uint32_t gen = sh.ctx.local_gen;
            pro7_grid_barrier_l2(st->d_bar_cnt, gen);
            if (!threadIdx.x) {
                sh.ctx.local_gen = gen;
                sh.ctx.it_q_idx = st->d_query + total_m * kQHeads * kHeadDim;
                sh.ctx.it_w_proj = reinterpret_cast<const float*>(
                    sh.ctx.it_q_idx + total_m * kIdxHeads * kIdxDim);
                if (!blockIdx.x && st->profile_decode) {
                    const auto now = pro7_memrealtime();
                    sh.ctx.ticks = {now, now, now, now, sh.ctx.ticks.poll_tier};
                }
            }
            __syncthreads();
        }
        if (!is_rolm) {
            pro7_op_dsa_scan(sh);
            if (sh.ctx.it_eff_topk == 0u) {
                continue;
            }
            pro7_op_dsa_select(sh);
        }
        pro7_op_dsa_mqa_combine(sh);
        if (sh.ctx.status != static_cast<uint32_t>(Pro7Status::Ok)) break;
    }
    if (threadIdx.x == 0u) {
        sh.ctx.rsp_bytes = (sh.ctx.status == static_cast<uint32_t>(Pro7Status::Ok))
            ? static_cast<uint32_t>(rsp_need)
            : 0u;
    }
    __syncthreads();
}

// ============================================================================
// Wave-109 Track C: Pro7Opcode 12..18 gfx906 Device Handlers (1-arg __noinline__ -> 0/0 spills!)
// ============================================================================

// Op 12 (ShadowHeadSparse512) & Op 13 (ShadowHeadAsyncAlarm):
// Sparse Top-K (K <= 512) FP16 LM-Head verification (d in [64..4096], multiple of 64)
// with Wave64 reduction + exact FP32 logit return + Shannon entropy / KL(p_fp16 || p_exl3) alarm.
__device__ __attribute__((noinline)) void pro7_op_shadowhead(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const uint64_t qo_slab_bytes = vctx.qo_slab_bytes;
    const uint64_t cmd_off = cptr->payload_offset;
    const uint32_t cmd_bytes = cptr->payload_bytes;
    const auto op = static_cast<Pro7Opcode>(cptr->opcode);

    if ((st->brain_caps_mask & kPro7CapShadowHead) == 0u ||
        cmd_off > qo_slab_bytes || cmd_bytes < sizeof(Pro7ShadowHeadReqHdr) ||
        cmd_bytes > qo_slab_bytes - cmd_off) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }

    const uint8_t* req_ptr = vctx.d_qo_cmd_slab + cmd_off;
    uint8_t* rsp_ptr = vctx.d_qo_rsp_slab + cmd_off;
    if (threadIdx.x < (sizeof(Pro7ShadowHeadReqHdr) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(&sh.tile.sh_head.req)[threadIdx.x] =
            reinterpret_cast<const uint32_t*>(req_ptr)[threadIdx.x];
    }
    __syncthreads();

    const Pro7ShadowHeadReqHdr hdr = sh.tile.sh_head.req;
    const uint64_t need_req = shadowhead_req_bytes(hdr.n_rows, hdr.hidden_dim, hdr.candidate_k, hdr.flags);
    const uint32_t eff_rsp_flags = (op == Pro7Opcode::ShadowHeadSparse512)
        ? (hdr.flags | kShFlagReturnLogits) : hdr.flags;
    const uint64_t need_rsp = shadowhead_rsp_bytes(hdr.n_rows, hdr.candidate_k, eff_rsp_flags);
    if (!validate_shadowhead_req_hdr(hdr) ||
        hdr.n_rows != cptr->n_tokens || hdr.candidate_k != cptr->topk ||
        cmd_bytes < need_req || need_rsp > qo_slab_bytes - cmd_off) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }

    if (!st->d_shadowhead_fp16 || hdr.vocab_size > st->sh_vocab_size || hdr.hidden_dim > st->sh_hidden_dim) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::OverflowFallback); }
        __syncthreads();
        return;
    }

    const uint64_t h_bytes = align_up_u64(uint64_t{hdr.n_rows} * hdr.hidden_dim * sizeof(uint16_t), 64ull);
    const uint64_t id_bytes = align_up_u64(uint64_t{hdr.n_rows} * hdr.candidate_k * sizeof(uint32_t), 64ull);
    const uint16_t* hidden_fp16 = reinterpret_cast<const uint16_t*>(req_ptr + sizeof(Pro7ShadowHeadReqHdr));
    const uint32_t* cand_ids    = reinterpret_cast<const uint32_t*>(req_ptr + sizeof(Pro7ShadowHeadReqHdr) + h_bytes);
    const float*    exl3_logits = ((hdr.flags & kShFlagHasExl3Logits) != 0u)
        ? reinterpret_cast<const float*>(req_ptr + sizeof(Pro7ShadowHeadReqHdr) + h_bytes + id_bytes)
        : nullptr;

    const bool return_logits = (eff_rsp_flags & kShFlagReturnLogits) != 0u;
    float* logits_dst = return_logits
        ? reinterpret_cast<float*>(rsp_ptr + sizeof(Pro7ShadowHeadRspHdr))
        : st->d_split_o;

    // 60 CTAs x 4 Wave64 waves = 240 waves -> ~2-3 candidates/wave for K=512!
    const uint32_t total_items = hdr.n_rows * hdr.candidate_k;
    const uint32_t wave_global = blockIdx.x * 4u + (threadIdx.x >> 6);
    const uint32_t total_waves = gridDim.x * 4u;
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t D = hdr.hidden_dim;
    const uint32_t w_stride = st->sh_hidden_dim;

    for (uint32_t item = wave_global; item < total_items; item += total_waves) {
        const uint32_t row = item / hdr.candidate_k;
        const uint32_t cid = cand_ids[item];
        float acc = 0.0f;
        if (cid < hdr.vocab_size) {
            const uint16_t* hp = hidden_fp16 + uint64_t{row} * D;
            const uint16_t* wp = st->d_shadowhead_fp16 + uint64_t{cid} * w_stride;
            for (uint32_t d = lane; d < D; d += 64u) {
                acc = fmaf(pro7_fp16_to_f32(hp[d]), pro7_fp16_to_f32(wp[d]), acc);
            }
            acc = pro7_wave64_sum(acc);
        } else {
            acc = -3.402823466e+38f;
        }
        if (lane == 0u) logits_dst[item] = acc;
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);

    // Row-0 exact argmax, margin, Shannon entropy H(p_fp16), and KL(p_fp16 || p_exl3) alarm.
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t K = hdr.candidate_k;
        float top1_v = -3.402823466e+38f;
        float top2_v = -3.402823466e+38f;
        uint32_t top1_id = 0u;
        float exl3_top1_v = -3.402823466e+38f;
        uint32_t exl3_top1_id = 0u;

        for (uint32_t k = 0u; k < K; ++k) {
            const float z = logits_dst[k];
            const uint32_t cid = cand_ids[k];
            if (z > top1_v) {
                top2_v = top1_v;
                top1_v = z;
                top1_id = cid;
            } else if (z > top2_v) {
                top2_v = z;
            }
            if (exl3_logits) {
                const float ze = exl3_logits[k];
                if (ze > exl3_top1_v) {
                    exl3_top1_v = ze;
                    exl3_top1_id = cid;
                }
            }
        }
        if (!exl3_logits) exl3_top1_id = top1_id;

        float sum_fp = 0.0f;
        float sum_ex = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            sum_fp += expf(logits_dst[k] - top1_v);
            if (exl3_logits) sum_ex += expf(exl3_logits[k] - exl3_top1_v);
        }
        const float lse_fp = top1_v + ((sum_fp > 0.0f) ? logf(sum_fp) : 0.0f);
        const float lse_ex = exl3_logits ? (exl3_top1_v + ((sum_ex > 0.0f) ? logf(sum_ex) : 0.0f)) : lse_fp;

        float entropy = 0.0f;
        float kl = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const float lp_fp = logits_dst[k] - lse_fp;
            const float p_fp = expf(lp_fp);
            entropy -= p_fp * lp_fp;
            if (exl3_logits) {
                const float lp_ex = exl3_logits[k] - lse_ex;
                kl += p_fp * (lp_fp - lp_ex);
            }
        }
        if (entropy < 0.0f) entropy = 0.0f;
        if (kl < 0.0f) kl = 0.0f;
        const float margin = (K >= 2u) ? (top1_v - top2_v) : 1.0e6f;
        const float combined = fmaf(hdr.kl_weight, kl, entropy);

        uint32_t alarm_flags = 0u;
        if (top1_id != exl3_top1_id) alarm_flags |= kShAlarmTop1Flip;
        if (entropy < hdr.min_entropy_loop && K >= 2u) alarm_flags |= kShAlarmLoopCollapse;
        if (entropy > hdr.entropy_threshold || kl > hdr.kl_threshold || combined > hdr.combined_threshold) {
            alarm_flags |= kShAlarmTriggered;
        }

        Pro7ShadowHeadRspHdr& rsp = sh.tile.sh_head.rsp;
        rsp = Pro7ShadowHeadRspHdr{};
        rsp.seq = cptr->seq;
        rsp.n_rows = hdr.n_rows;
        rsp.candidate_k = hdr.candidate_k;
        rsp.top1_token_id = top1_id;
        rsp.exl3_top1_id = exl3_top1_id;
        rsp.alarm_flags = alarm_flags;
        rsp.status = static_cast<uint32_t>(Pro7Status::Ok);
        rsp.margin_diff = margin;
        rsp.entropy_fp16 = entropy;
        rsp.kl_fp16_exl3 = kl;
        rsp.combined_score = combined;
        rsp.reserved = 0ull;
        rsp.checksum = splitmix64_hash_56b(&rsp);
        *reinterpret_cast<Pro7ShadowHeadRspHdr*>(rsp_ptr) = rsp;
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = static_cast<uint32_t>(Pro7Status::Ok);
        sh.ctx.rsp_bytes = static_cast<uint32_t>(need_rsp);
        sh.ctx.rsp_aux = hdr.candidate_k;
    }
    __syncthreads();
}

// Op 14 (Ttt20GroundedStep) & Op 15 (MultimodalDispatch):
// Strict fail-closed validation per engine_contract_pro7_brain_v1.json.
__device__ __attribute__((noinline)) void pro7_op_brain_reserved(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const uint64_t qo_slab_bytes = vctx.qo_slab_bytes;
    const uint64_t cmd_off = cptr->payload_offset;
    const uint32_t cmd_bytes = cptr->payload_bytes;
    const auto op = static_cast<Pro7Opcode>(cptr->opcode);

    uint32_t status = static_cast<uint32_t>(Pro7Status::BadDesc);
    if (cmd_off <= qo_slab_bytes && cmd_bytes <= qo_slab_bytes - cmd_off) {
        const uint8_t* req_ptr = vctx.d_qo_cmd_slab + cmd_off;
        if (op == Pro7Opcode::Ttt20GroundedStep && cmd_bytes >= sizeof(Pro7Ttt20StepReq)) {
            if (threadIdx.x < (sizeof(Pro7Ttt20StepReq) / sizeof(uint32_t))) {
                reinterpret_cast<uint32_t*>(&sh.tile.bres.ttt_req)[threadIdx.x] =
                    reinterpret_cast<const uint32_t*>(req_ptr)[threadIdx.x];
            }
            __syncthreads();
            if (validate_ttt20_req(sh.tile.bres.ttt_req)) {
                status = ((st->brain_caps_mask & kPro7CapTtt20) != 0u)
                    ? static_cast<uint32_t>(Pro7Status::OverflowFallback)
                    : static_cast<uint32_t>(Pro7Status::BadDesc);
            }
        } else if (op == Pro7Opcode::MultimodalDispatch && cmd_bytes >= sizeof(Pro7MultimodalReq)) {
            if (threadIdx.x < (sizeof(Pro7MultimodalReq) / sizeof(uint32_t))) {
                reinterpret_cast<uint32_t*>(&sh.tile.bres.mm_req)[threadIdx.x] =
                    reinterpret_cast<const uint32_t*>(req_ptr)[threadIdx.x];
            }
            __syncthreads();
            if (validate_multimodal_req(sh.tile.bres.mm_req)) {
                status = ((st->brain_caps_mask & kPro7CapMultimodal) != 0u)
                    ? static_cast<uint32_t>(Pro7Status::OverflowFallback)
                    : static_cast<uint32_t>(Pro7Status::BadDesc);
            }
        }
    }
    pro7_grid_barrier(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = status;
        sh.ctx.rsp_bytes = 0u;
    }
    __syncthreads();
}

// Op 16 (FouB4BranchScoreAndDecide):
// Exact 74,048 B req / 256 B rsp, SplitMix64 header+payload verification,
// HARD_SELECT-only enforcement (KILL #7), parallel WideRes cosine dup[4][4], +0 B HBM2!
__device__ __attribute__((noinline)) void pro7_op_fou_b4_decide(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const uint64_t qo_slab_bytes = vctx.qo_slab_bytes;
    const uint64_t cmd_off = cptr->payload_offset;
    const uint32_t cmd_bytes = cptr->payload_bytes;

    if ((st->brain_caps_mask & kPro7CapFouB4) == 0u ||
        cmd_bytes != kFouB4ReqBytes ||
        cmd_off > qo_slab_bytes || kFouB4ReqBytes > qo_slab_bytes - cmd_off ||
        kFouB4RspBytes > qo_slab_bytes - cmd_off) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }

    const auto* req = reinterpret_cast<const Pro7FouB4Req*>(vctx.d_qo_cmd_slab + cmd_off);
    auto* rsp_out   = reinterpret_cast<Pro7FouB4Rsp*>(vctx.d_qo_rsp_slab + cmd_off);

    if (threadIdx.x < (sizeof(Pro7FouB4ReqHdr) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(&sh.tile.fou.req_hdr)[threadIdx.x] =
            reinterpret_cast<const uint32_t*>(&req->hdr)[threadIdx.x];
    }
    __syncthreads();

    const bool hdr_ok = validate_fou_b4_req_hdr(sh.tile.fou.req_hdr);
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t ok = 0u;
        if (hdr_ok) {
            const uint64_t got_pcsum = splitmix64_hash_bytes(req->branches, kFouB4ReqPayloadBytes);
            ok = (got_pcsum == sh.tile.fou.req_hdr.payload_checksum) ? 1u : 0u;
        }
        *st->d_skv_hits = ok;
    }

    // In parallel across CTAs 0..9, compute the 10 pairwise FP32 WideRes dot products (9,216 elems each).
    if (hdr_ok && blockIdx.x < 10u) {
        static constexpr uint8_t kPairI[10] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3};
        static constexpr uint8_t kPairJ[10] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
        const uint32_t bi = kPairI[blockIdx.x];
        const uint32_t bj = kPairJ[blockIdx.x];
        const uint16_t* vi = req->branches[bi].wideres_fp16;
        const uint16_t* vj = req->branches[bj].wideres_fp16;
        float acc = 0.0f;
        for (uint32_t k = threadIdx.x; k < kFouB4WideResElems; k += blockDim.x) {
            acc = fmaf(pro7_fp16_to_f32(vi[k]), pro7_fp16_to_f32(vj[k]), acc);
        }
        acc = pro7_wave64_sum(acc);
        if ((threadIdx.x & 63u) == 0u) sh.tile.fou.wave_red[threadIdx.x >> 6] = acc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            st->d_split_o[blockIdx.x] = sh.tile.fou.wave_red[0] + sh.tile.fou.wave_red[1]
                                      + sh.tile.fou.wave_red[2] + sh.tile.fou.wave_red[3];
        }
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);

    const bool payload_ok = (*st->d_skv_hits != 0u);
    if (!payload_ok) {
        if (threadIdx.x == 0u) {
            sh.ctx.local_gen = local_gen;
            sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc);
            sh.ctx.rsp_bytes = 0u;
        }
        __syncthreads();
        return;
    }

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        for (uint32_t p = 0u; p < 10u; ++p) sh.tile.fou.dots10[p] = st->d_split_o[p];
        (void)fou_b4_decide_from_dots(*req, sh.tile.fou.dots10, 130.3f, sh.tile.fou.rsp);
        *rsp_out = sh.tile.fou.rsp;
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = static_cast<uint32_t>(Pro7Status::Ok);
        sh.ctx.rsp_bytes = static_cast<uint32_t>(kFouB4RspBytes);
        sh.ctx.rsp_aux = rsp_out->winner_branch | (rsp_out->action << 8);
    }
    __syncthreads();
}

// Op 17 (LiveMemKeyScan):
// Dense FP16 Top-K card probe (d_key in {128, 256}, rejects 3072, BOS-strip enforced).
__device__ __attribute__((noinline)) void pro7_op_livemem_probe(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const uint64_t qo_slab_bytes = vctx.qo_slab_bytes;
    const uint64_t cmd_off = cptr->payload_offset;
    const uint32_t cmd_bytes = cptr->payload_bytes;

    if ((st->brain_caps_mask & kPro7CapLiveMem) == 0u ||
        cmd_off > qo_slab_bytes || cmd_bytes < sizeof(Pro7LiveMemProbeReqHdr) ||
        cmd_bytes > qo_slab_bytes - cmd_off ||
        sizeof(Pro7LiveMemProbeRsp) > qo_slab_bytes - cmd_off) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }

    const uint8_t* req_ptr = vctx.d_qo_cmd_slab + cmd_off;
    uint8_t* rsp_ptr = vctx.d_qo_rsp_slab + cmd_off;
    if (threadIdx.x < (sizeof(Pro7LiveMemProbeReqHdr) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(&sh.tile.lmem.probe_hdr)[threadIdx.x] =
            reinterpret_cast<const uint32_t*>(req_ptr)[threadIdx.x];
    }
    __syncthreads();

    const Pro7LiveMemProbeReqHdr hdr = sh.tile.lmem.probe_hdr;
    if (!validate_livemem_probe_req_hdr(hdr) ||
        cmd_bytes < livemem_probe_req_bytes(hdr.d_key)) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }
    if (!st->d_livemem_keys_fp16 || st->livemem_num_cards == 0u || st->livemem_d_key != hdr.d_key) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::OverflowFallback); }
        __syncthreads();
        return;
    }

    const uint32_t d_key = hdr.d_key;
    const uint32_t n_scan = (hdr.n_cards < st->livemem_num_cards) ? hdr.n_cards : st->livemem_num_cards;
    const bool use_cos = (hdr.flags & kLiveMemFlagCosine) != 0u;
    const uint16_t* q_src = reinterpret_cast<const uint16_t*>(req_ptr + sizeof(Pro7LiveMemProbeReqHdr));
    for (uint32_t i = threadIdx.x; i < d_key; i += blockDim.x) sh.tile.lmem.q_key_fp16[i] = q_src[i];
    __syncthreads();

    if (threadIdx.x == 0u) {
        float qn2 = 0.0f;
        for (uint32_t i = 0u; i < d_key; ++i) {
            const float qv = pro7_fp16_to_f32(sh.tile.lmem.q_key_fp16[i]);
            qn2 = fmaf(qv, qv, qn2);
        }
        sh.tile.lmem.q_norm_inv = (qn2 > 1.0e-12f) ? rsqrtf(qn2) : 0.0f;
    }
    __syncthreads();

    const float q_inv = sh.tile.lmem.q_norm_inv;
    const uint32_t wave_global = blockIdx.x * 4u + (threadIdx.x >> 6);
    const uint32_t total_waves = gridDim.x * 4u;
    const uint32_t lane = threadIdx.x & 63u;

    for (uint32_t c = wave_global; c < n_scan; c += total_waves) {
        const uint16_t* kp = st->d_livemem_keys_fp16 + uint64_t{c} * d_key;
        float dot = 0.0f;
        float kn2 = 0.0f;
        for (uint32_t d = lane; d < d_key; d += 64u) {
            const float qv = pro7_fp16_to_f32(sh.tile.lmem.q_key_fp16[d]);
            const float kv = pro7_fp16_to_f32(kp[d]);
            dot = fmaf(qv, kv, dot);
            if (use_cos) kn2 = fmaf(kv, kv, kn2);
        }
        dot = pro7_wave64_sum(dot);
        if (use_cos) kn2 = pro7_wave64_sum(kn2);
        if (lane == 0u) {
            const float sc = use_cos
                ? ((kn2 > 1.0e-12f && q_inv > 0.0f) ? (dot * q_inv * rsqrtf(kn2)) : 0.0f)
                : dot;
            st->d_scores[c] = pro7_f32_to_u32(sc);
        }
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t k_ret = (hdr.topk_cards < n_scan) ? hdr.topk_cards : n_scan;
        Pro7LiveMemProbeRsp& rsp = sh.tile.lmem.probe_rsp;
        rsp = Pro7LiveMemProbeRsp{};
        rsp.seq = cptr->seq;
        rsp.n_scanned = n_scan;
        rsp.topk_returned = k_ret;
        rsp.d_key = d_key;
        rsp.status = static_cast<uint32_t>(Pro7Status::Ok);
        rsp.flags = hdr.flags;
        for (uint32_t i = 0u; i < kLiveMemMaxTopKCards; ++i) {
            rsp.card_ids[i] = -1;
            rsp.card_scores[i] = -3.402823466e+38f;
        }
        for (uint32_t c = 0u; c < n_scan; ++c) {
            const float sc = pro7_u32_to_f32(st->d_scores[c]);
            if (k_ret == 0u || sc < rsp.card_scores[k_ret - 1u]) continue;
            if (sc == rsp.card_scores[k_ret - 1u] && rsp.card_ids[k_ret - 1u] >= 0 &&
                static_cast<int32_t>(c) >= rsp.card_ids[k_ret - 1u]) continue;
            uint32_t pos = k_ret - 1u;
            while (pos > 0u && (sc > rsp.card_scores[pos - 1u] ||
                                (sc == rsp.card_scores[pos - 1u] &&
                                 (rsp.card_ids[pos - 1u] < 0 || static_cast<int32_t>(c) < rsp.card_ids[pos - 1u])))) {
                rsp.card_scores[pos] = rsp.card_scores[pos - 1u];
                rsp.card_ids[pos] = rsp.card_ids[pos - 1u];
                --pos;
            }
            rsp.card_scores[pos] = sc;
            rsp.card_ids[pos] = static_cast<int32_t>(c);
        }
        sign_livemem_probe_rsp(rsp);
        *reinterpret_cast<Pro7LiveMemProbeRsp*>(rsp_ptr) = rsp;
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = static_cast<uint32_t>(Pro7Status::Ok);
        sh.ctx.rsp_bytes = static_cast<uint32_t>(sizeof(Pro7LiveMemProbeRsp));
        sh.ctx.rsp_aux = n_scan;
    }
    __syncthreads();
}

// Op 18 (LiveMemSidebandLse):
// NoPE-DSA position-invariant side-band Online-LSE attention over MemCards 3.0 (450 cards,
// 82.95 MiB) AND 5L Repo-KV Slab (L30..L64) with mandatory BOS-strip + BC/BD Age-0 Tombstone!
__device__ __attribute__((noinline)) void pro7_op_livemem_attn(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const uint64_t qo_slab_bytes = vctx.qo_slab_bytes;
    const uint64_t cmd_off = cptr->payload_offset;
    const uint32_t cmd_bytes = cptr->payload_bytes;

    if ((st->brain_caps_mask & kPro7CapLiveMem) == 0u ||
        cmd_off > qo_slab_bytes || cmd_bytes < sizeof(Pro7LiveMemAttnReqHdr) ||
        cmd_bytes > qo_slab_bytes - cmd_off) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }

    const uint8_t* req_ptr = vctx.d_qo_cmd_slab + cmd_off;
    uint8_t* rsp_ptr = vctx.d_qo_rsp_slab + cmd_off;
    if (threadIdx.x < (sizeof(Pro7LiveMemAttnReqHdr) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(&sh.tile.lmem.attn_hdr)[threadIdx.x] =
            reinterpret_cast<const uint32_t*>(req_ptr)[threadIdx.x];
    }
    __syncthreads();

    const Pro7LiveMemAttnReqHdr hdr = sh.tile.lmem.attn_hdr;
    const bool has_tomb = (hdr.flags & kLiveMemFlagBcbdTombstone) != 0u;
    const uint64_t need_req = livemem_attn_req_bytes(hdr.n_tokens, has_tomb);
    const uint64_t need_rsp = decode_rsp_bytes(hdr.n_tokens);
    if (!validate_livemem_attn_req_hdr(hdr) ||
        hdr.n_tokens != cptr->n_tokens ||
        cmd_bytes < need_req || need_rsp > qo_slab_bytes - cmd_off) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc); }
        __syncthreads();
        return;
    }

    // Load 16 x 16 B card spans (64 u32) and optional 512 B BC/BD Age-0 Tombstone overlay (128 u32).
    const uint8_t* spans_ptr = req_ptr + sizeof(Pro7LiveMemAttnReqHdr);
    if (threadIdx.x < (kLiveMemMaxTopKCards * sizeof(Pro7LiveMemCardSpan) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(sh.tile.lmem.spans)[threadIdx.x] =
            reinterpret_cast<const uint32_t*>(spans_ptr)[threadIdx.x];
    }
    const uint8_t* next_ptr = spans_ptr + kLiveMemMaxTopKCards * sizeof(Pro7LiveMemCardSpan);
    if (has_tomb) {
        if (threadIdx.x < (sizeof(Pro7BcbdTombstoneOverlay) / sizeof(uint32_t))) {
            reinterpret_cast<uint32_t*>(&sh.tile.lmem.tomb)[threadIdx.x] =
                reinterpret_cast<const uint32_t*>(next_ptr)[threadIdx.x];
        }
        next_ptr += sizeof(Pro7BcbdTombstoneOverlay);
    }
    __syncthreads();

    const uint32_t L = hdr.layer_qo;
    const bool is_repo_slab = (hdr.flags & kLiveMemFlagRepoKvSlab5L) != 0u;
    const uint8_t* k4v2_bank = st->d_livemem_k4v2[L];
    uint32_t bank_cap = st->livemem_total_tokens;
    if (is_repo_slab && st->repo_slab_tokens != 0u) {
        // W121-B: with a carved slab, card spans address the slab and never the session KV.
        const bool resident = is_repo_slab_qo(L) && ((st->d_repo_meta->valid_layers_mask >> L) & 1u) != 0u;
        k4v2_bank = resident ? st->d_repo_kv[L - kRepoSlabFirstQo] : nullptr;
        bank_cap = st->d_repo_meta->num_tokens;
    } else if (!k4v2_bank && is_repo_slab && st->layers[L].k4v2) {
        k4v2_bank = st->layers[L].k4v2;
        bank_cap = st->layers[L].max_tokens;
    }
    if (!k4v2_bank || bank_cap == 0u) {
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = local_gen; sh.ctx.status = static_cast<uint32_t>(Pro7Status::OverflowFallback); }
        __syncthreads();
        return;
    }

    // Collect valid BOS-stripped, non-tombstoned token IDs into st->d_topk_ids.
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t bad_span = 0u;
        uint32_t count = 0u;
        const uint32_t cap_tok = (hdr.total_card_tokens < kMaxTopK) ? hdr.total_card_tokens : kMaxTopK;
        for (uint32_t ci = 0u; ci < hdr.n_cards; ++ci) {
            const Pro7LiveMemCardSpan& sp = sh.tile.lmem.spans[ci];
            if ((sp.flags & kLiveMemFlagBosStripped) == 0u) {
                bad_span = 1u;
                break;
            }
            if (uint64_t{sp.tok_offset} + uint64_t{sp.tok_len} > uint64_t{bank_cap}) {
                bad_span = 1u;
                break;
            }
            for (uint32_t k = 0u; k < sp.tok_len && count < cap_tok; ++k) {
                const uint32_t tok = sp.tok_offset + k;
                if (has_tomb && hdr.n_tombstone_spans > 0u &&
                    bcbd_is_tombstoned(sh.tile.lmem.tomb, hdr.n_tombstone_spans, tok)) {
                    continue;
                }
                st->d_topk_ids[count++] = static_cast<int32_t>(tok);
            }
        }
        *st->d_skv_hits = bad_span ? 0xFFFFFFFFu : count;
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);

    const uint32_t n_tok_collected = *st->d_skv_hits;
    if (n_tok_collected == 0xFFFFFFFFu) {
        if (threadIdx.x == 0u) {
            sh.ctx.local_gen = local_gen;
            sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc);
            sh.ctx.rsp_bytes = 0u;
        }
        __syncthreads();
        return;
    }

    const uint32_t M = hdr.n_tokens;
    const uint16_t* q_attn = reinterpret_cast<const uint16_t*>(next_ptr);
    uint16_t* a_out = reinterpret_cast<uint16_t*>(rsp_ptr);
    float*    l_out = reinterpret_cast<float*>(rsp_ptr + decode_attn_out_bytes(M));

    if (n_tok_collected == 0u) {
        if (blockIdx.x < M) {
            const uint32_t m = blockIdx.x;
            uint16_t* da = a_out + uint64_t{m} * kQHeads * kHeadDim;
            float*    dl = l_out + uint64_t{m} * kQHeads;
            for (uint32_t i = threadIdx.x; i < kQHeads * kHeadDim; i += blockDim.x) da[i] = 0u;
            if (threadIdx.x < kQHeads) dl[threadIdx.x] = -3.402823466e+38f;
        }
    } else {
        const uint32_t n_splits = gridDim.x / M;
        const uint32_t active_ctas = n_splits * M;
        const uint32_t mqa_flags = hdr.kv_flags & kPro7FlagEden;
        if (blockIdx.x < active_ctas) {
            const uint32_t m = blockIdx.x / n_splits;
            const uint32_t s = blockIdx.x % n_splits;
            pro7_sparse_mqa_split_work(
                m, s, n_splits, L, n_tok_collected,
                q_attn + uint64_t{m} * kQHeads * kHeadDim,
                st->d_topk_ids,
                k4v2_bank, nullptr, nullptr, nullptr,
                0u, 0u, mqa_flags,
                st->d_split_m, st->d_split_l, st->d_split_o, nullptr, blockIdx.x,
                sh.tile.mqa);
        }
        pro7_grid_barrier(st->d_bar_cnt, local_gen);
        if (blockIdx.x < M) {
            const uint32_t m = blockIdx.x;
            pro7_sparse_mqa_combine_row(
                m * n_splits, n_splits, L, mqa_flags,
                st->d_split_m, st->d_split_l, st->d_split_o,
                a_out + uint64_t{m} * kQHeads * kHeadDim,
                l_out + uint64_t{m} * kQHeads);
            __syncthreads();
            const float lse_shift = hdr.beta_bias - hdr.eta;
            if (threadIdx.x < kQHeads && lse_shift != 0.0f) {
                float& lv = l_out[uint64_t{m} * kQHeads + threadIdx.x];
                if (lv > -1.7e38f) lv += lse_shift;
            }
        }
    }

    pro7_grid_barrier(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = static_cast<uint32_t>(Pro7Status::Ok);
        sh.ctx.rsp_bytes = static_cast<uint32_t>(need_rsp);
        sh.ctx.rsp_aux = n_tok_collected;
    }
    __syncthreads();
}

// ============================================================================
// W121-B: dedicated HBM2 5L Repo-KV slab (Op 17 control + Op 18 scan sub-modes)
//
// Barrier rule for everything below: every branch that skips or adds a grid barrier depends only on
// command-uniform data (descriptor, request body, slab metadata from earlier commands). Nothing a CTA
// learns from its own rows, in particular tombstone density, may change its barrier count.
// ============================================================================

__device__ __forceinline__ void pro7_repo_slab_finish(
    Pro7SharedScratch& sh, const Pro7DeviceState* st, uint32_t local_gen, Pro7Status status) noexcept
{
    pro7_grid_barrier(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) {
        sh.ctx.local_gen = local_gen;
        sh.ctx.status = static_cast<uint32_t>(status);
    }
    __syncthreads();
}

// Op 17 control. Response aux = slab capacity (mount), resident rows of the layer (append), 0 (clear);
// reserved = generation.
__device__ __attribute__((noinline)) void pro7_op_repo_slab_ctl(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    Pro7RepoSlabMeta* meta = st->d_repo_meta;

    if ((st->brain_caps_mask & kPro7CapRepoSlab5L) == 0u || !meta ||
        !validate_repo_slab_ctl(*cptr, vctx.append_slab_bytes, st->repo_slab_tokens)) {
        pro7_repo_slab_finish(sh, st, local_gen, Pro7Status::BadDesc);
        return;
    }
    const bool leader = blockIdx.x == 0u && threadIdx.x == 0u;

    if (!is_repo_slab_append(*cptr)) {
        if (leader) {
            const bool mount = cptr->aux == static_cast<uint32_t>(Pro7RepoSlabOp::Mount);
            uint32_t gen = meta->generation + 1u;
            if (gen == 0u) gen = 1u;
            meta->slab_id = mount ? cptr->step : 0u;
            meta->num_tokens = mount ? cptr->n_tokens : 0u;
            meta->valid_layers_mask = 0u;
            meta->generation = gen;
            for (uint32_t i = 0u; i < kRepoSlabLayers; ++i) meta->layer_tokens[i] = 0u;
            sh.ctx.rsp_aux = mount ? st->repo_slab_tokens : 0u;
            sh.ctx.rsp_reserved = gen;
        }
        pro7_repo_slab_finish(sh, st, local_gen, Pro7Status::Ok);
        return;
    }

    const uint32_t li = cptr->layer - kRepoSlabFirstQo;
    const uint32_t dst = cptr->past_len;
    const uint32_t n_tok = cptr->n_tokens;
    const uint8_t* pay = (cptr->flags & kPro7FlagCoherentAppend) != 0u
        ? st->d_append_slab_host + append_host_offset(vctx.cmd_head, cptr->payload_offset,
                                                      vctx.d_append_slab != nullptr)
        : vctx.d_append_slab + cptr->payload_offset;
    if (threadIdx.x == 0u) {
        const auto* hdr = reinterpret_cast<const AppendChunkHdr*>(pay);
        sh.ctx.app_n_tok = pro7_sys_load_u32_acq(&hdr->n_tok);
        sh.ctx.app_n_skv = pro7_sys_load_u32_acq(&hdr->n_skv);
    }
    __syncthreads();
    if (sh.ctx.app_n_tok != n_tok || sh.ctx.app_n_skv != 0u || meta->slab_id != cptr->step) {
        pro7_repo_slab_finish(sh, st, local_gen, Pro7Status::BadDesc);
        return;
    }
    // A gap would expose rows of the previous slab once the layer is marked valid.
    if (dst > meta->layer_tokens[li] || uint64_t{dst} + n_tok > meta->num_tokens) {
        pro7_repo_slab_finish(sh, st, local_gen, Pro7Status::OobSeq);
        return;
    }

    const uint32_t tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride_g = gridDim.x * blockDim.x;
    const uint8_t* src_kv = pay + sizeof(AppendChunkHdr);
    const uint8_t* src_idx = src_kv + align_up_u64(uint64_t{n_tok} * kK4V2RowBytes, 64ull);
    const uint4* skv = reinterpret_cast<const uint4*>(src_kv);
    uint4* dkv = reinterpret_cast<uint4*>(st->d_repo_kv[li] + uint64_t{dst} * kK4V2RowBytes);
    const uint64_t n_u4 = (uint64_t{n_tok} * kK4V2RowBytes) >> 4;
    for (uint64_t i = tid_g; i < n_u4; i += stride_g) dkv[i] = skv[i];
    const uint2* six = reinterpret_cast<const uint2*>(src_idx);
    uint2* dix = reinterpret_cast<uint2*>(st->d_repo_idx[li] + uint64_t{dst} * kIdxI4RowBytes);
    const uint64_t n_u2 = (uint64_t{n_tok} * kIdxI4RowBytes) >> 3;
    for (uint64_t i = tid_g; i < n_u2; i += stride_g) dix[i] = six[i];

    // Every CTA has read the metadata and stored its rows before the leader publishes the new length.
    pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
    if (leader) {
        const uint32_t end = max(meta->layer_tokens[li], dst + n_tok);
        meta->layer_tokens[li] = end;
        if (end == meta->num_tokens) meta->valid_layers_mask |= 1u << cptr->layer;
        sh.ctx.rsp_aux = end;
        sh.ctx.rsp_reserved = meta->generation;
    }
    pro7_repo_slab_finish(sh, st, local_gen, Pro7Status::Ok);
}

// Validates the request, resolves the live top-K and stages the query in HBM2. On success the DSA
// iteration context describes the window the way pro7_op_dsa_select expects it: tok_base = window
// start, past = window length, no hot prefix, not causal. it_eff_topk == 0 means nothing is live.
__device__ __attribute__((noinline)) void pro7_op_repo_slab_prepare(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const Pro7CmdDesc* cptr = st->d_cur_cmd;
    uint32_t local_gen = vctx.local_gen;
    const Pro7RepoSlabMeta* meta = st->d_repo_meta;
    auto& tile = sh.tile.repo;

    if ((st->brain_caps_mask & kPro7CapRepoSlab5L) == 0u || !meta ||
        !validate_repo_slab_scan(*cptr, vctx.qo_slab_bytes, st->repo_slab_tokens)) {
        pro7_repo_slab_finish(sh, st, local_gen, Pro7Status::BadDesc);
        return;
    }
    const uint32_t M = cptr->n_tokens;
    const bool has_tomb = (cptr->flags & kLiveMemFlagBcbdTombstone) != 0u;
    const uint8_t* req = vctx.d_qo_cmd_slab + cptr->payload_offset;
    const uint8_t* spans = req + sizeof(Pro7LiveMemAttnReqHdr);
    const uint8_t* tomb = spans + kLiveMemMaxTopKCards * sizeof(Pro7LiveMemCardSpan);
    const uint32_t t = threadIdx.x;
    if (t < sizeof(tile.hdr) / 4u) {
        reinterpret_cast<uint32_t*>(&tile.hdr)[t] = reinterpret_cast<const uint32_t*>(req)[t];
    }
    if (t < sizeof(tile.window) / 4u) {
        reinterpret_cast<uint32_t*>(&tile.window)[t] = reinterpret_cast<const uint32_t*>(spans)[t];
    }
    if (t < sizeof(tile.tomb) / 4u) {
        reinterpret_cast<uint32_t*>(&tile.tomb)[t] = has_tomb ? reinterpret_cast<const uint32_t*>(tomb)[t] : 0u;
    }
    __syncthreads();

    // One thread per CTA validates; all CTAs see the same bytes, so all reach the same verdict.
    if (t == 0u) {
        const uint32_t lo = tile.window.tok_offset, len = tile.window.tok_len;
        Pro7Status status = Pro7Status::Ok;
        uint32_t k = 0u;
        if (!validate_repo_slab_scan_body(*cptr, tile.hdr, tile.window, tile.tomb)) {
            status = Pro7Status::BadDesc;
        } else if (((meta->valid_layers_mask >> cptr->layer) & 1u) == 0u ||
                   (cptr->aux != 0u && cptr->aux != meta->generation)) {
            status = Pro7Status::OverflowFallback;
        } else if (uint64_t{lo} + len > meta->num_tokens) {
            status = Pro7Status::OobSeq;
        } else {
            k = min(static_cast<uint32_t>(cptr->topk),
                    len - bcbd_dead_in_window(tile.tomb, tile.hdr.n_tombstone_spans, lo, lo + len));
        }
        uint8_t* rsp = sh.ctx.d_qo_rsp_slab + cptr->payload_offset;
        sh.ctx.status       = static_cast<uint32_t>(status);
        sh.ctx.rsp_reserved = meta->generation;
        sh.ctx.dsa_layer    = cptr->layer;
        sh.ctx.it_slot      = 0u;
        sh.ctx.it_tok_base  = lo;
        sh.ctx.it_m         = M;
        sh.ctx.it_past      = len;
        sh.ctx.it_topk      = k;
        sh.ctx.it_eff_topk  = k;
        sh.ctx.it_flags     = tile.hdr.kv_flags & kPro7FlagEden;
        sh.ctx.it_aux       = pro7_f32_to_u32(tile.hdr.beta_bias - tile.hdr.eta + tile.window.beta_bias);
        sh.ctx.it_use_stash = 0u;
        sh.ctx.it_a_out     = reinterpret_cast<uint16_t*>(rsp);
        sh.ctx.it_l_out     = reinterpret_cast<float*>(rsp + repo_slab_scan_attn_bytes(M));
    }
    __syncthreads();

    if (sh.ctx.status == static_cast<uint32_t>(Pro7Status::Ok) && sh.ctx.it_eff_topk != 0u) {
        const uint4* src = reinterpret_cast<const uint4*>(has_tomb ? tomb + sizeof(Pro7BcbdTombstoneOverlay) : tomb);
        uint4* dst = reinterpret_cast<uint4*>(st->d_query);
        const uint32_t n_u4 = static_cast<uint32_t>(decode_req_bytes(M) / sizeof(uint4));
        for (uint32_t i = blockIdx.x * blockDim.x + t; i < n_u4; i += gridDim.x * blockDim.x) dst[i] = src[i];
    }
    pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
    if (t == 0u) sh.ctx.local_gen = local_gen;
    __syncthreads();
}

// Scores the live rows of the window. Dead rows get key 0, which ranks below -inf; live keys are
// floored at 1 (a NaN score would otherwise tie with dead rows). Top-K is already capped at the live
// count, so select can never return a dead row.
__device__ __attribute__((noinline)) void pro7_op_repo_slab_scan(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const uint32_t L = vctx.dsa_layer;
    const uint32_t M = vctx.it_m;
    const uint32_t lo = vctx.it_tok_base;
    const uint32_t len = vctx.it_past;
    const uint32_t topk = vctx.it_eff_topk;
    uint32_t local_gen = vctx.local_gen;
    const uint32_t hi = lo + len;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t step = gridDim.x * blockDim.x;
    auto& tile = sh.tile.repo;

    if (len <= topk) {
        // All rows are live and selected (select is skipped for this shape).
        for (uint32_t i = tid; i < M * len; i += step) {
            st->d_topk_ids[(i / len) * kMaxTopK + i % len] = static_cast<int32_t>(lo + i % len);
        }
    } else {
        // Same Q8 quantization and even/odd byte order as pro7_op_dsa_scan.
        const uint16_t* q_idx = st->d_query + M * kQHeads * kHeadDim;
        const float* w_proj = reinterpret_cast<const float*>(q_idx + M * kIdxHeads * kIdxDim);
        if (threadIdx.x < M * kIdxHeads) tile.w[threadIdx.x] = w_proj[threadIdx.x];
        if (threadIdx.x < M * kIdxHeads * 4u) {
            const uint32_t base = threadIdx.x * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) amax = fmaxf(amax, fabsf(pro7_fp16_to_f32(q_idx[base + i])));
            const float q_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            tile.q_sc[threadIdx.x] = q_sc * 0.5f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                int32_t qi = static_cast<int32_t>(rintf(pro7_fp16_to_f32(q_idx[base + i]) * inv_sc));
                qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
                tile.q8[base + (i & ~7u) + ((i & 1u) << 2) + ((i & 7u) >> 1)] = static_cast<int8_t>(qi);
            }
        }
        __syncthreads();

        const uint32_t lane = threadIdx.x & 63u;
        const uint32_t n_tomb = tile.hdr.n_tombstone_spans;
        const uint32_t stride = st->layers[L].max_tokens; // score stride pro7_op_dsa_select reads with
        uint32_t* __restrict__ scores = st->d_scores;
        const uint8_t* idx = st->d_repo_idx[L - kRepoSlabFirstQo];
        uint2* rows = tile.rows[threadIdx.x >> 6];
        uint32_t cur = 0u; // first span that ends behind the current block (blocks ascend)
        for (uint32_t b = (lo >> 6) + (tid >> 6); b < ((hi + 63u) >> 6); b += step >> 6) {
            const uint32_t blk = b * 64u;
            const uint32_t tok = blk + lane;
            const bool visible = tok >= lo && tok < hi;
            while (cur < n_tomb && tile.tomb.spans[cur].end_tok <= blk) ++cur;
            bool live = visible;
            for (uint32_t s = cur; s < n_tomb && tile.tomb.spans[s].start_tok < blk + 64u; ++s) {
                if (tok >= tile.tomb.spans[s].start_tok && tok < tile.tomb.spans[s].end_tok) live = false;
            }
            if (visible && !live) {
                for (uint32_t m = 0u; m < M; ++m) scores[uint64_t{m} * stride + (tok - lo)] = 0u;
            }
            if (!__any(live)) continue; // fully dead block: no index read at all

            const uint2* src = reinterpret_cast<const uint2*>(idx + uint64_t{blk} * kIdxI4RowBytes);
            const uint32_t limit = min(64u, hi - blk) * 9u;
            for (uint32_t i = lane; i < limit; i += 64u) rows[i] = src[i];
            pro7_wait_lgkm();
            if (live) {
                for (uint32_t mb = 0u; mb < M; mb += 4u) {
                    pro7_scan_score_block_q8_m4<1u>(
                        reinterpret_cast<const uint8_t*>(rows + lane * 9u), tile.q8, tile.q_sc, tile.w,
                        mb, min(4u, M - mb), tok, lo, hi, false, scores, stride);
                }
            }
#if defined(PRO7_CPU_TEST)
            ::pro7_emu_wave_sync();
#endif
        }
        // pro7_select expects its three histograms zeroed before the scan barrier.
        uint4* h4 = reinterpret_cast<uint4*>(st->d_hist);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (uint32_t i = tid; i < ((3u * kMaxDecodeM * kPro7RadixMaxBins) >> 2); i += step) h4[i] = z4;
    }
    pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
    if (threadIdx.x == 0u) sh.ctx.local_gen = local_gen;
    __syncthreads();
}

__device__ __attribute__((noinline)) void pro7_op_repo_slab_mqa(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* st = vctx.st;
    const uint32_t L = vctx.dsa_layer;
    const uint32_t M = vctx.it_m;
    const uint32_t topk = vctx.it_eff_topk;
    const uint32_t flags = vctx.it_flags;
    uint32_t local_gen = vctx.local_gen;
    const uint32_t n_splits = gridDim.x / M;

    if (topk == 0u) {
        if (blockIdx.x < M) {
            uint4* a = reinterpret_cast<uint4*>(sh.ctx.it_a_out) + blockIdx.x * (kQHeads * kHeadDim / 4u);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t i = threadIdx.x; i < kQHeads * kHeadDim / 4u; i += blockDim.x) a[i] = z4;
            if (threadIdx.x < kQHeads) sh.ctx.it_l_out[blockIdx.x * kQHeads + threadIdx.x] = -__builtin_huge_valf();
        }
    } else {
        if (blockIdx.x < n_splits * M) {
            const uint32_t m = blockIdx.x / n_splits;
            pro7_sparse_mqa_split_work(
                m, blockIdx.x % n_splits, n_splits, L, topk,
                st->d_query + uint64_t{m} * kQHeads * kHeadDim,
                st->d_topk_ids + uint64_t{m} * kMaxTopK,
                st->d_repo_kv[L - kRepoSlabFirstQo], nullptr, nullptr, nullptr, 0u, 0u, flags,
                st->d_split_m, st->d_split_l, st->d_split_o, nullptr, blockIdx.x, sh.tile.mqa);
        }
        pro7_grid_barrier_l2(st->d_bar_cnt, local_gen);
        if (blockIdx.x < 4u * M) {
            const uint32_t m = blockIdx.x / 4u;
            pro7_sparse_mqa_combine_row<true>(
                m * n_splits, n_splits, L, flags, st->d_split_m, st->d_split_l, st->d_split_o,
                sh.ctx.it_a_out + uint64_t{m} * kQHeads * kHeadDim * 2u, // FP32 rows through a u16 pointer
                sh.ctx.it_l_out + uint64_t{m} * kQHeads, blockIdx.x % 4u, 1u,
                pro7_u32_to_f32(sh.ctx.it_aux));
        }
    }
    if (threadIdx.x == 0u) {
        sh.ctx.rsp_bytes = static_cast<uint32_t>(repo_slab_scan_rsp_bytes(M));
        sh.ctx.rsp_aux = topk;
    }
    pro7_repo_slab_finish(sh, st, local_gen, Pro7Status::Ok);
}

// Op 18 scan sub-mode. Response aux = live rows selected per query row, reserved = generation.
__device__ __attribute__((noinline)) void pro7_op_repo_slab_query(Pro7SharedScratch& sh) noexcept {
    pro7_op_repo_slab_prepare(sh);
    if (sh.ctx.status != static_cast<uint32_t>(Pro7Status::Ok)) return;
    if (sh.ctx.it_eff_topk != 0u) {
        pro7_op_repo_slab_scan(sh);
        pro7_op_dsa_select(sh);
    }
    pro7_op_repo_slab_mqa(sh);
}

__device__ __attribute__((noinline)) void pro7_exec_cmd(Pro7SharedScratch& sh) noexcept {
    const volatile Pro7PollCtx& vctx = sh.ctx;
    const Pro7DeviceState* vst = vctx.st;
    const Pro7CmdDesc* cptr = vst->d_cur_cmd;
    const auto op = static_cast<Pro7Opcode>(cptr->opcode);

    if (op == Pro7Opcode::PingRttBench) {
        const uint32_t tid_g = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t stride_g = gridDim.x * blockDim.x;
        const uint64_t cmd_off = cptr->payload_offset;
        const uint32_t cmd_bytes = cptr->payload_bytes;
        const uint64_t qsb = vctx.qo_slab_bytes;
        uint8_t* qc = vctx.d_qo_cmd_slab;
        uint8_t* qr = vctx.d_qo_rsp_slab;
        if ((cptr->flags & kPro7FlagEchoBytes) != 0u && cmd_bytes > 0u &&
            cmd_off <= qsb && cmd_bytes <= qsb - cmd_off) {
            const uint4* src = reinterpret_cast<const uint4*>(qc + cmd_off);
            uint4* dst = reinterpret_cast<uint4*>(qr + cmd_off);
            const uint32_t n_u4 = cmd_bytes >> 4;
            for (uint32_t i = tid_g; i < n_u4; i += stride_g) dst[i] = src[i];
            const uint32_t tail_off = n_u4 << 4;
            for (uint32_t i = tail_off + tid_g; i < cmd_bytes; i += stride_g) {
                qr[cmd_off + i] = qc[cmd_off + i];
            }
            if (threadIdx.x == 0u) sh.ctx.rsp_bytes = cmd_bytes;
        }
        uint32_t gen = vctx.local_gen;
        pro7_grid_barrier(vst->d_bar_cnt, gen);
        if (threadIdx.x == 0u) { sh.ctx.local_gen = gen; sh.ctx.rsp_aux = cptr->aux; }
        __syncthreads();
    } else if (op == Pro7Opcode::ConfigureSlots || op == Pro7Opcode::ResetSeq) {
        pro7_op_configure_or_reset(sh);
    } else if (op == Pro7Opcode::AppendKvChunk &&
               (((cptr->flags & kPro7FlagMultiSlot) != 0u) ? unpack_layer(cptr->layer) : cptr->layer) < kDsaLayers &&
               cptr->payload_offset <= vctx.append_slab_bytes &&
               cptr->payload_bytes <= vctx.append_slab_bytes - cptr->payload_offset) {
        pro7_op_append_kv(sh);
    } else if (op == Pro7Opcode::DsaDecodeStep || op == Pro7Opcode::DsaPrefillChunk ||
               op == Pro7Opcode::DsaDecodeRolmR2 || op == Pro7Opcode::DsaDecodeBatchSlots ||
               op == Pro7Opcode::DsaDecodeSlotwise) {
        pro7_op_dsa_dispatch(sh);
    } else if (op == Pro7Opcode::ShadowHeadSparse512 || op == Pro7Opcode::ShadowHeadAsyncAlarm) {
        pro7_op_shadowhead(sh);
    } else if (op == Pro7Opcode::Ttt20GroundedStep || op == Pro7Opcode::MultimodalDispatch) {
        pro7_op_brain_reserved(sh);
    } else if (op == Pro7Opcode::FouB4BranchScoreAndDecide) {
        pro7_op_fou_b4_decide(sh);
    } else if (is_repo_slab_ctl(*cptr)) {
        pro7_op_repo_slab_ctl(sh);
    } else if (is_repo_slab_scan(*cptr)) {
        pro7_op_repo_slab_query(sh);
    } else if (op == Pro7Opcode::LiveMemKeyScan) {
        pro7_op_livemem_probe(sh);
    } else if (op == Pro7Opcode::LiveMemSidebandLse) {
        pro7_op_livemem_attn(sh);
    } else {
        uint32_t gen = vctx.local_gen;
        if (op != Pro7Opcode::Noop && threadIdx.x == 0u) {
            sh.ctx.status = static_cast<uint32_t>(Pro7Status::BadDesc);
        }
        pro7_grid_barrier(vst->d_bar_cnt, gen);
        if (threadIdx.x == 0u) sh.ctx.local_gen = gen;
        __syncthreads();
    }
}

__device__ __attribute__((noinline)) uint32_t pro7_poll_one_step(Pro7SharedScratch& sh) noexcept {
    {
        const volatile Pro7PollCtx& vctx = sh.ctx;
        Pro7GpuMailbox* mb = vctx.d_mailbox;
        const Pro7DeviceState* vst = vctx.st;
        const uint64_t my_epoch = vctx.my_epoch;
        const uint64_t cmd_head = vctx.cmd_head;
        const uint64_t ibt = vctx.idle_backoff_ticks;
        const uint64_t dit = vctx.deep_idle_ticks;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            uint32_t spins = 0u;
            const uint64_t idle_t0 = (ibt > 0ull) ? pro7_memrealtime() : 0ull;
            bool stopped = false;
            uint32_t poll_tier = 0u;
            while (pro7_sys_load_u64_acq(&mb->gpu_cmd_tail) == cmd_head) {
                if (pro7_sys_load_u32_acq(&mb->stop_flag) != 0u) {
                    vst->d_cur_cmd->opcode = static_cast<uint16_t>(Pro7Opcode::Shutdown);
                    vst->d_cur_cmd->seq = 0ull;
                    pro7_agent_store_u64_rel(vst->d_epoch, my_epoch + 1ull);
                    stopped = true;
                    break;
                }
                if (ibt > 0ull && spins == 0u) {
                    const uint64_t idle_dt = pro7_memrealtime() - idle_t0;
                    if (idle_dt >= dit) {
                        poll_tier = 50u;
#pragma unroll
                        for (int s = 0; s < 4; ++s) pro7_sleep_127();
                        continue;
                    } else if (idle_dt >= ibt) {
                        poll_tier = 5u;
                        pro7_sleep_32();
                        continue;
                    }
                }
                if (++spins >= 64u) { pro7_sleep_2(); spins = 0u; }
            }
            if (!stopped && pro7_sys_load_u64_acq(&mb->gpu_cmd_tail) != cmd_head) {
                sh.ctx.ticks.poll_tier = poll_tier;
                pro7_inv_l1_and_scache();
                const uint64_t slot = cmd_head & 63ull;
                const Pro7CmdDesc* src = &mb->cmd_slots[slot];
                uint64_t* dst64 = reinterpret_cast<uint64_t*>(vst->d_cur_cmd);
                const uint64_t* src64 = reinterpret_cast<const uint64_t*>(src);
#pragma unroll
                for (int i = 0; i < 8; ++i) dst64[i] = src64[i];
                pro7_agent_store_u64_rel(vst->d_epoch, my_epoch + 1ull);
            }
        } else if (threadIdx.x == 0) {
            uint32_t spins = 0u;
            const uint64_t idle_t0 = (ibt > 0ull) ? pro7_memrealtime() : 0ull;
            while (pro7_agent_load_u64_acq(vst->d_epoch) == my_epoch) {
                if (ibt > 0ull && spins == 0u) {
                    const uint64_t idle_dt = pro7_memrealtime() - idle_t0;
                    if (idle_dt >= dit) { pro7_sleep_127(); continue; }
                    else if (idle_dt >= ibt) { pro7_sleep_32(); continue; }
                }
                if (++spins >= 64u) { pro7_sleep_1(); spins = 0u; }
            }
        }
        // Ensure waves 1..3 wait for wave 0's d_epoch wake-up BEFORE invalidating vL1D + sL1D!
        __syncthreads();
        pro7_inv_l1_and_scache();
        if (threadIdx.x == 0u) {
            sh.ctx.my_epoch = my_epoch + 1ull;
            sh.ctx.status = static_cast<uint32_t>(Pro7Status::Ok);
            sh.ctx.rsp_bytes = 0u;
            sh.ctx.rsp_aux = 0u;
            sh.ctx.rsp_reserved = 0ull;
            sh.ctx.cur_num_slots =
                (vst->d_num_slots && *vst->d_num_slots >= 1u && *vst->d_num_slots <= kMaxPro7Slots)
                    ? *vst->d_num_slots : 1u;
            sh.ctx.cur_slot_stride =
                (vst->d_slot_stride && *vst->d_slot_stride > 0u)
                    ? *vst->d_slot_stride : vst->layers[0].max_tokens;
            if (blockIdx.x == 0) sh.ctx.t_start = pro7_memrealtime();
        }
    }
    __syncthreads();

    if (static_cast<Pro7Opcode>(static_cast<const volatile Pro7PollCtx&>(sh.ctx).st->d_cur_cmd->opcode) == Pro7Opcode::Shutdown) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            const volatile Pro7PollCtx& vctx = sh.ctx;
            const Pro7CmdDesc* fc = vctx.st->d_cur_cmd;
            if (fc->seq != 0ull) {
                Pro7GpuMailbox* mb = vctx.d_mailbox;
                const uint64_t rsp_tail = vctx.rsp_tail;
                const uint64_t cmd_head = vctx.cmd_head;
                Pro7RspDesc rsp{};
                rsp.seq = fc->seq;
                rsp.layer = fc->layer;
                rsp.status = static_cast<uint32_t>(Pro7Status::Ok);
                rsp.t_gpu_start = vctx.t_start;
                rsp.t_gpu_end = pro7_memrealtime();
                sign_rsp(rsp);
                mb->rsp_slots[rsp_tail & 63ull] = rsp;
                pro7_sys_store_u64_rel(&mb->gpu_rsp_tail, rsp_tail + 1ull);
                pro7_sys_store_u64_rel(&mb->gpu_cmd_head, cmd_head + 1ull);
            }
        }
        return 0u;
    }

    pro7_exec_cmd(sh);

    if (threadIdx.x == 0u) {
        const volatile Pro7PollCtx& vctx = sh.ctx;
        const uint64_t ch = vctx.cmd_head;
        const uint64_t rt = vctx.rsp_tail;
        if (blockIdx.x == 0) {
            Pro7GpuMailbox* mb = vctx.d_mailbox;
            const Pro7CmdDesc* fc = vctx.st->d_cur_cmd;
            Pro7RspDesc rsp{};
            rsp.seq = fc->seq;
            rsp.payload_offset = fc->payload_offset;
            rsp.payload_bytes = vctx.rsp_bytes;
            rsp.layer = fc->layer;
            rsp.status = vctx.status;
            rsp.aux = vctx.rsp_aux;
            rsp.t_gpu_start = vctx.t_start;
            rsp.t_gpu_end = pro7_memrealtime();
            rsp.reserved = vctx.rsp_reserved;
            if (vctx.st->profile_decode && rsp.status == static_cast<uint32_t>(Pro7Status::Ok) &&
                fc->opcode == static_cast<uint16_t>(Pro7Opcode::DsaDecodeStep)) {
                if (!vctx.it_eff_topk) {
                    sh.ctx.ticks.scanned = sh.ctx.ticks.selected = sh.ctx.ticks.split = rsp.t_gpu_end;
                }
                mb->decode_ticks[rt & 63ull] = sh.ctx.ticks;
            }
            sign_rsp(rsp);
            mb->rsp_slots[rt & 63ull] = rsp;
#if defined(__HIP_DEVICE_COMPILE__)
            // W112-B: Single __threadfence_system() orders rsp_slots + qo_rsp_slab before release
            // publication of gpu_rsp_tail; cmd_slots was already copied before execution (cuts 4 -> 1 fences!).
            __threadfence_system();
            __scoped_atomic_store_n(&mb->gpu_rsp_tail, rt + 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_store_n(&mb->gpu_cmd_head, ch + 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            pro7_sys_store_u64_rel(&mb->gpu_rsp_tail, rt + 1ull);
            pro7_sys_store_u64_rel(&mb->gpu_cmd_head, ch + 1ull);
#endif
        }
        sh.ctx.cmd_head = ch + 1ull;
        sh.ctx.rsp_tail = rt + 1ull;
    }
    __syncthreads();
    return 1u;
}

__device__ __attribute__((noinline)) void pro7_poll_loop(Pro7SharedScratch& sh) noexcept {
    while (pro7_poll_one_step(sh) != 0u) {}
}

} // namespace

// ============================================================================
// Kernel 1: Vega20 (gfx906) Wave64 Cooperative Persistent Poller
//   60 CTAs x 256 threads (1 CTA/CU -> deadlock-free L2 barrier).
//   WG 0 lane 0 polls hipHostMallocCoherent mailbox (glc + buffer_wbinvl1_vol).
//   WGs 1..59 poll HBM2 d_epoch (AGENT scope -> zero PCIe read storm).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void pro7_persistent_poll_kernel(
    Pro7GpuMailbox*        d_mailbox,
    uint8_t*               d_qo_cmd_slab,
    uint8_t*               d_qo_rsp_slab,
    uint8_t*               d_append_slab,
    const Pro7DeviceState* st,
    uint64_t               qo_slab_bytes,
    uint64_t               append_slab_bytes,
    uint32_t               dual_k8v8,
    uint64_t               idle_backoff_ticks)
{
    __shared__ Pro7SharedScratch sh;
    if (threadIdx.x == 0u) {
        sh.ctx.d_mailbox = d_mailbox;
        sh.ctx.st = st;
        sh.ctx.d_qo_cmd_slab = d_qo_cmd_slab;
        sh.ctx.d_qo_rsp_slab = d_qo_rsp_slab;
        sh.ctx.d_append_slab = d_append_slab;
        sh.ctx.qo_slab_bytes = qo_slab_bytes;
        sh.ctx.append_slab_bytes = append_slab_bytes;
        sh.ctx.idle_backoff_ticks = idle_backoff_ticks;
        sh.ctx.deep_idle_ticks = idle_backoff_ticks * 10ull;
        sh.ctx.my_epoch = 0ull;
        sh.ctx.cmd_head = 0ull;
        sh.ctx.rsp_tail = 0ull;
        sh.ctx.t_start = 0ull;
        sh.ctx.dual_k8v8 = dual_k8v8;
        sh.ctx.local_gen = 0u;
    }
    __syncthreads();
    pro7_poll_loop(sh);
}

// ============================================================================
// Kernel 2a: Standalone INT4 DSA Indexer Scan (v_dot4_i32_i8 + Box64 0-FN)
//   1 Wave64 = 1 64-token block = 1 token/lane (4,608 B coalesced burst!).
// ============================================================================
extern "C" __global__ void pro7_dsa_idx_i4_scan_gfx906(
    const uint16_t*   q_idx_fp16,        // [M, 4, 128]
    const float*      w_proj,            // [M, 4]
    const uint8_t*    idx_i4,            // [past_len, 72]
    const Box64Meta8* box64_meta,        // [n_blocks] (optional)
    const uint8_t*    box64_minmax,      // [n_blocks, 128] (optional)
    float*            scores_out,        // [M, past_len]
    uint32_t*         active_block_count,// optional [1]
    uint32_t          m_rows,
    uint32_t          past_len,
    uint32_t          hot_prefix_end,
    uint32_t          use_box64,
    uint32_t          use_q12_udot8)
{
    const uint32_t wave_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 6;
    const uint32_t lane    = threadIdx.x & 63u;
    const uint32_t n_blocks = (past_len + kBoxBlockSize - 1u) / kBoxBlockSize;
    const uint32_t start_blk = hot_prefix_end >> 6;
    const uint32_t blk = start_blk + wave_id;
    if (blk >= n_blocks) return;

    // Optional Box64 0-FN pruning (lane 0 checks outward box, broadcasts via __shfl).
    int keep_blk = 1;
    if (use_box64 && box64_meta && box64_minmax) {
        if (lane == 0u) {
            const Box64Meta8 meta = box64_meta[blk];
            if (!pro7_box64_is_valid_full(meta)) {
                keep_blk = 1;
            } else {
                const uint8_t* mm = box64_minmax + uint64_t{blk} * kBox64MinMaxBytes;
                const float extra_rel = use_q12_udot8 ? (1.0f / 2047.0f) : (1.0f / 127.0f);
                keep_blk = 0;
                for (uint32_t m = 0; m < m_rows; ++m) {
                    const float ub = pro7_box64_block_ub_0fn(
                        q_idx_fp16 + uint64_t{m} * kIdxHeads * kIdxDim,
                        w_proj + uint64_t{m} * kIdxHeads,
                        meta, mm, extra_rel);
                    if (ub >= -3.0e38f) { keep_blk = 1; break; }
                }
            }
            if (keep_blk && active_block_count) atomicAdd(active_block_count, 1u);
        }
        keep_blk = __shfl(keep_blk, 0, 64);
    } else if (lane == 0u && active_block_count) {
        atomicAdd(active_block_count, 1u);
    }

    if (!keep_blk) return;

    const uint32_t tok = blk * kBoxBlockSize + lane;
    if (tok >= past_len || tok < hot_prefix_end) return;

    const uint8_t* row72 = idx_i4 + uint64_t{tok} * kIdxI4RowBytes;
    for (uint32_t m = 0; m < m_rows; ++m) {
        const float sc = use_q12_udot8
            ? pro7_score_tok_i4_q12_udot8_fp16q(
                  row72, q_idx_fp16 + uint64_t{m} * kIdxHeads * kIdxDim, w_proj + uint64_t{m} * kIdxHeads)
            : pro7_score_tok_i4_sdot4_fp16q(
                  row72, q_idx_fp16 + uint64_t{m} * kIdxHeads * kIdxDim, w_proj + uint64_t{m} * kIdxHeads);
        scores_out[uint64_t{m} * past_len + tok] = sc;
    }
}

// ============================================================================
// Kernel 2b: Dedicated Q12 v_dot8_u32_u4 Helper Scan (exposes exact udot8 ISA)
// ============================================================================
extern "C" __global__ void pro7_dsa_idx_i4_udot8_q12_gfx906(
    const uint16_t* q_idx_fp16,
    const float*    w_proj,
    const uint8_t*  idx_i4,
    float*          scores_out,
    uint32_t        past_len)
{
    const uint32_t tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= past_len) return;
    scores_out[tok] = pro7_score_tok_i4_q12_udot8_fp16q(
        idx_i4 + uint64_t{tok} * kIdxI4RowBytes, q_idx_fp16, w_proj);
}

// ============================================================================
// Kernel 3a: Standalone Sparse MQA Gather (EDEN-K4V2 + Surprise-KV K8V8)
//   16 Q heads x 256 head_dim x top-2048 split-KV across 60 CUs.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void pro7_dsa_sparse_mqa_eden_k4v2_gfx906(
    const uint16_t* q_attn_fp16,
    const int32_t*  topk_ids,
    const uint8_t*  k4v2,
    const uint32_t* pin_bitmap,
    const uint32_t* sp_index,
    const uint8_t*  skv_pool,
    float*          split_m,
    float*          split_l,
    float*          split_o,
    uint32_t        m_rows,
    uint32_t        n_splits,
    uint32_t        topk,
    uint32_t        layer_idx,
    uint32_t        sp_table_cap,
    uint32_t        skv_slots,
    uint32_t        flags,
    uint32_t*       skv_hits_out)
{
    __shared__ Pro7MqaTileScratch s_mqa;
    const uint32_t m = blockIdx.x / n_splits;
    const uint32_t s = blockIdx.x % n_splits;
    if (m >= m_rows) return;
    pro7_sparse_mqa_split_work(
        m, s, n_splits, layer_idx, topk,
        q_attn_fp16 + uint64_t{m} * kQHeads * kHeadDim,
        topk_ids + uint64_t{m} * topk,
        k4v2, pin_bitmap, sp_index, skv_pool,
        sp_table_cap, skv_slots, flags,
        split_m, split_l, split_o, skv_hits_out, blockIdx.x, s_mqa);
}

// ============================================================================
// Kernel 3b: Split-KV Online-Softmax Combine + Wave64 Inverse FWHT_256
// ============================================================================
extern "C" __global__ void pro7_dsa_sparse_mqa_combine_gfx906(
    const float* split_m,
    const float* split_l,
    const float* split_o,
    uint16_t*    attn_out_fp16,
    float*       lse_out,
    uint32_t     m_rows,
    uint32_t     n_splits,
    uint32_t     layer_idx,
    uint32_t     flags)
{
    const uint32_t m = blockIdx.x;
    if (m >= m_rows) return;
    pro7_sparse_mqa_combine_row(
        m * n_splits, n_splits, layer_idx, flags,
        split_m, split_l, split_o,
        attn_out_fp16 + uint64_t{m} * kQHeads * kHeadDim,
        lse_out + uint64_t{m} * kQHeads);
}

// ============================================================================
// Kernel 4: Box64 Cold-Block Metadata Builder (136 B/64-tok block)
//   1 CTA = 1 block, 128 threads = 1 dim/thread.
// ============================================================================
extern "C" __global__ void pro7_box64_build_kernel_gfx906(
    const uint8_t* idx_i4,
    Box64Meta8*    box64_meta,
    uint8_t*       box64_minmax,
    uint32_t       total_tokens,
    uint32_t       blk_start)
{
    const uint32_t blk = blk_start + blockIdx.x;
    const uint32_t d = threadIdx.x; // 0..127
    if (d >= kIdxDim) return;

    const uint32_t tok_lo = blk * kBoxBlockSize;
    const uint32_t tok_hi = (tok_lo + kBoxBlockSize < total_tokens) ? (tok_lo + kBoxBlockSize) : total_tokens;
    const uint16_t sfl = (blk == 0u) ? kBoxFlagSinkPin : 0u;
    if (tok_hi <= tok_lo || (tok_hi - tok_lo) < kBoxBlockSize) {
        box64_minmax[uint64_t{blk} * kBox64MinMaxBytes + d] = 0xF0u;
        if (d == 0u) box64_meta[blk] = Box64Meta8{{0u, kBoxFlagMutable, sfl, 0u}};
        return;
    }

    __shared__ uint32_t s_bad;
    __shared__ float s_gm[4];
    if (d == 0u) s_bad = 0u;
    if (d < 4u) s_gm[d] = 0.0f;
    __syncthreads();

    float lo = 3.402823466e+38f;
    float hi = -3.402823466e+38f;
    const uint32_t g = d >> 5;
    float gm_loc = 0.0f;
    uint32_t bad_loc = 0u;

    for (uint32_t t = tok_lo; t < tok_hi; ++t) {
        const uint8_t* kr = idx_i4 + uint64_t{t} * kIdxI4RowBytes;
        const uint16_t hs = *reinterpret_cast<const uint16_t*>(kr + 64 + g * 2);
        const float gs = pro7_fp16_to_f32(hs);
        if (!isfinite(gs) || gs < 0.0f || gs > 65504.0f) {
            bad_loc = 1u;
            break;
        }
        gm_loc = fmaxf(gm_loc, gs);
        const uint8_t byte = kr[d >> 1];
        const uint32_t nib = (d & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
        const float kv = (static_cast<float>(nib) - 7.5f) * gs;
        lo = fminf(lo, kv);
        hi = fmaxf(hi, kv);
    }

    if (bad_loc) atomicOr(&s_bad, 1u);
    if ((d & 31u) == 0u) s_gm[g] = gm_loc;
    __syncthreads();

    if (s_bad) {
        box64_minmax[uint64_t{blk} * kBox64MinMaxBytes + d] = 0xF0u;
        if (d == 0u) {
            box64_meta[blk] = Box64Meta8{{kBoxFlagVaultedInf, 0u, sfl, kBoxFlagBuilt}};
        }
        return;
    }

    // Round group max scale UP to binary16 (ceil).
    uint16_t mg_bits = pro7_f32_to_fp16(s_gm[g]);
    if (pro7_fp16_to_f32(mg_bits) < s_gm[g]) mg_bits = static_cast<uint16_t>(mg_bits + 1u);
    const float mg = pro7_fp16_to_f32(mg_bits);

    uint8_t pk = 0xF0u;
    if (mg == 0.0f) {
        pk = (lo == 0.0f && hi == 0.0f) ? 0x77u : 0xF0u;
        if (pk == 0xF0u) atomicOr(&s_bad, 1u);
    } else if (isfinite(mg) && mg > 0.0f) {
        const float inv = 1.0f / mg;
        int l_n = static_cast<int>(floorf(lo * inv + 7.5f));
        int h_n = static_cast<int>(ceilf(hi * inv + 7.5f));
        l_n = (l_n < 0) ? 0 : ((l_n > 15) ? 15 : l_n);
        h_n = (h_n < 0) ? 0 : ((h_n > 15) ? 15 : h_n);
        while (l_n > 0 && (static_cast<float>(l_n) - 7.5f) * mg > lo) --l_n;
        while (h_n < 15 && (static_cast<float>(h_n) - 7.5f) * mg < hi) ++h_n;
        if (l_n <= h_n && (static_cast<float>(l_n) - 7.5f) * mg <= lo &&
            (static_cast<float>(h_n) - 7.5f) * mg >= hi) {
            pk = static_cast<uint8_t>((l_n & 0xFu) | ((h_n & 0xFu) << 4));
        } else {
            atomicOr(&s_bad, 1u);
        }
    } else {
        atomicOr(&s_bad, 1u);
    }
    box64_minmax[uint64_t{blk} * kBox64MinMaxBytes + d] = pk;
    __syncthreads();

    if (d == 0u) {
        uint16_t mb[4];
        for (int i = 0; i < 4; ++i) {
            uint16_t h = pro7_f32_to_fp16(s_gm[i]);
            if (pro7_fp16_to_f32(h) < s_gm[i]) h = static_cast<uint16_t>(h + 1u);
            mb[i] = static_cast<uint16_t>(h & kBoxScaleMask);
        }
        box64_meta[blk] = Box64Meta8{{
            static_cast<uint16_t>(mb[0] | (s_bad ? kBoxFlagVaultedInf : 0u)),
            mb[1],
            static_cast<uint16_t>(mb[2] | sfl),
            static_cast<uint16_t>(mb[3] | kBoxFlagBuilt)
        }};
    }
}

// ============================================================================
// Kernel 5: Standalone Ping Echo (used by S4 non-persistent RTT comparison)
// ============================================================================
extern "C" __global__ void pro7_ping_echo_kernel_gfx906(
    const uint8_t* src,
    uint8_t*       dst,
    uint32_t       nbytes,
    uint64_t*      t_start_out,
    uint64_t*      t_end_out)
{
    if (blockIdx.x == 0 && threadIdx.x == 0 && t_start_out) *t_start_out = pro7_memrealtime();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n_u4 = nbytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = tid; i < n_u4; i += stride) d4[i] = s4[i];
    const uint32_t tail = n_u4 << 4;
    for (uint32_t i = tail + tid; i < nbytes; i += stride) dst[i] = src[i];
    __threadfence_system();
    if (blockIdx.x == 0 && threadIdx.x == 0 && t_end_out) *t_end_out = pro7_memrealtime();
}

// ============================================================================
// Host Launchers
// ============================================================================
#ifndef PRO7_CPU_TEST

hipError_t launch_pro7_persistent_poll(
    Pro7GpuMailbox*        d_mailbox,
    uint8_t*               d_qo_cmd_slab,
    uint8_t*               d_qo_rsp_slab,
    uint8_t*               d_append_slab,
    const Pro7DeviceState* d_state,
    uint64_t               qo_slab_bytes,
    uint64_t               append_slab_bytes,
    uint32_t               dual_k8v8,
    hipStream_t            stream,
    uint64_t               idle_backoff_ticks)
{
    void* args[] = {
        &d_mailbox, &d_qo_cmd_slab, &d_qo_rsp_slab, &d_append_slab,
        &d_state, &qo_slab_bytes, &append_slab_bytes, &dual_k8v8, &idle_backoff_ticks
    };
    return hipLaunchCooperativeKernel(
        reinterpret_cast<void*>(&pro7_persistent_poll_kernel),
        dim3(kPro7GridCtas),
        dim3(kPro7BlockThreads),
        args,
        0u,
        stream);
}

hipError_t launch_pro7_ping_echo(
    const uint8_t* src,
    uint8_t*       dst,
    uint32_t       nbytes,
    uint64_t*      t_start_out,
    uint64_t*      t_end_out,
    hipStream_t    stream)
{
    pro7_ping_echo_kernel_gfx906<<<dim3(4), dim3(256), 0, stream>>>(
        src, dst, nbytes, t_start_out, t_end_out);
    return hipGetLastError();
}

hipError_t launch_pro7_idx_i4_scan(
    const uint16_t*   q_idx_fp16,
    const float*      w_proj,
    const uint8_t*    idx_i4,
    const Box64Meta8* box64_meta,
    const uint8_t*    box64_minmax,
    float*            scores_out,
    uint32_t*         active_block_count,
    uint32_t          m_rows,
    uint32_t          past_len,
    uint32_t          hot_prefix_end,
    uint32_t          use_box64,
    uint32_t          use_q12_udot8,
    hipStream_t       stream)
{
    const uint32_t n_blocks = (past_len + kBoxBlockSize - 1u) / kBoxBlockSize;
    const uint32_t start_blk = hot_prefix_end >> 6;
    if (n_blocks <= start_blk) return hipSuccess;
    const uint32_t todo = n_blocks - start_blk;
    const uint32_t waves_per_cta = kPro7BlockThreads / 64u;
    const uint32_t grid = (todo + waves_per_cta - 1u) / waves_per_cta;
    pro7_dsa_idx_i4_scan_gfx906<<<dim3(grid), dim3(kPro7BlockThreads), 0, stream>>>(
        q_idx_fp16, w_proj, idx_i4, box64_meta, box64_minmax, scores_out,
        active_block_count, m_rows, past_len, hot_prefix_end, use_box64, use_q12_udot8);
    return hipGetLastError();
}

hipError_t launch_pro7_sparse_mqa_eden_k4v2(
    const uint16_t* q_attn_fp16,
    const int32_t*  topk_ids,
    const uint8_t*  k4v2,
    const uint32_t* pin_bitmap,
    const uint32_t* sp_index,
    const uint8_t*  skv_pool,
    float*          split_m,
    float*          split_l,
    float*          split_o,
    uint16_t*       attn_out_fp16,
    float*          lse_out,
    uint32_t        m_rows,
    uint32_t        topk,
    uint32_t        layer_idx,
    uint32_t        sp_table_cap,
    uint32_t        skv_slots,
    uint32_t        flags,
    uint32_t*       skv_hits_out,
    hipStream_t     stream)
{
    if (m_rows == 0u || topk == 0u) return hipSuccess;
    const uint32_t n_splits = kPro7GridCtas / m_rows;
    const uint32_t eff_splits = (n_splits == 0u) ? 1u : n_splits;
    pro7_dsa_sparse_mqa_eden_k4v2_gfx906<<<dim3(m_rows * eff_splits), dim3(kPro7BlockThreads), 0, stream>>>(
        q_attn_fp16, topk_ids, k4v2, pin_bitmap, sp_index, skv_pool,
        split_m, split_l, split_o, m_rows, eff_splits, topk, layer_idx,
        sp_table_cap, skv_slots, flags, skv_hits_out);
    pro7_dsa_sparse_mqa_combine_gfx906<<<dim3(m_rows), dim3(kPro7BlockThreads), 0, stream>>>(
        split_m, split_l, split_o, attn_out_fp16, lse_out,
        m_rows, eff_splits, layer_idx, flags);
    return hipGetLastError();
}

hipError_t launch_pro7_box64_build(
    const uint8_t* idx_i4,
    Box64Meta8*    box64_meta,
    uint8_t*       box64_minmax,
    uint32_t       total_tokens,
    uint32_t       blk_start,
    uint32_t       blk_count,
    hipStream_t    stream)
{
    if (blk_count == 0u) return hipSuccess;
    pro7_box64_build_kernel_gfx906<<<dim3(blk_count), dim3(128), 0, stream>>>(
        idx_i4, box64_meta, box64_minmax, total_tokens, blk_start);
    return hipGetLastError();
}

#endif // PRO7_CPU_TEST
} // namespace pro7_sidecar
} // namespace hf

// ============================================================================
// WAVE-144-D: Strictly Additive gfx906 Mean+Top1-Outlier Page-Summary Kernels
// Zero edits to any existing kernel or signature above.
// ============================================================================

namespace hf {
namespace nemochonk {
namespace w144d {

static __device__ __forceinline__ float w144d_wave64_sum(float v) noexcept {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

static __device__ __forceinline__ float w144d_wave64_max(float v) noexcept {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 64));
    }
    return v;
}

static __device__ __forceinline__ void w144d_wave64_sum4(
    float& a, float& b, float& c, float& d) noexcept
{
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        const float pa = __shfl_xor(a, off, 64);
        const float pb = __shfl_xor(b, off, 64);
        const float pc = __shfl_xor(c, off, 64);
        const float pd = __shfl_xor(d, off, 64);
        a += pa;
        b += pb;
        c += pc;
        d += pd;
    }
}

static __device__ __forceinline__ void w144d_wave64_sum2(float& a, float& b) noexcept {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        const float pa = __shfl_xor(a, off, 64);
        const float pb = __shfl_xor(b, off, 64);
        a += pa;
        b += pb;
    }
}

// 1 CTA = 64 threads = 1 Wave64 on Vega20 (gfx906).
// Each thread owns one token in the 64-token page during Pass 1/2, then 2 dims
// during Pass 3 (coalesced INT8 packing & writeback). LDS = 512 B total.
extern "C" __global__ void w144d_pro7_build_page_summary_kernel(
    const float* __restrict__ keys,
    PageSummaryMeanOutlier* __restrict__ out_summaries,
    uint32_t total_tokens)
{
    __shared__ float lds_mean[kIdxDim]; // 512 B

    const uint32_t page_idx  = blockIdx.x;
    const uint32_t lane      = threadIdx.x;
    const uint32_t page_base = page_idx * kPageTokens;
    if (page_base >= total_tokens) return;

    const uint32_t rem = total_tokens - page_base;
    const uint32_t n   = (rem < kPageTokens) ? rem : kPageTokens;
    const bool active  = (lane < n);
    const float inv_n  = 1.0f / static_cast<float>(n);

    const float* my_row = active
        ? (keys + static_cast<size_t>(page_base + lane) * kIdxDim)
        : nullptr;

    // Pass 1: exact page mean across active tokens + finiteness check.
    uint32_t bad_lane = 0u;
#pragma unroll 1
    for (uint32_t d = 0; d < kIdxDim; d += 4u) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            v0 = my_row[d + 0u];
            v1 = my_row[d + 1u];
            v2 = my_row[d + 2u];
            v3 = my_row[d + 3u];
            if (!hf::pro7_sidecar::pro7_f32_isfinite(v0) ||
                !hf::pro7_sidecar::pro7_f32_isfinite(v1) ||
                !hf::pro7_sidecar::pro7_f32_isfinite(v2) ||
                !hf::pro7_sidecar::pro7_f32_isfinite(v3)) {
                bad_lane = 1u;
                v0 = v1 = v2 = v3 = 0.0f;
            }
        }
        w144d_wave64_sum4(v0, v1, v2, v3);
        if (lane == 0u) {
            const float m0 = v0 * inv_n;
            const float m1 = v1 * inv_n;
            const float m2 = v2 * inv_n;
            const float m3 = v3 * inv_n;
            if (!hf::pro7_sidecar::pro7_f32_isfinite(m0) ||
                !hf::pro7_sidecar::pro7_f32_isfinite(m1) ||
                !hf::pro7_sidecar::pro7_f32_isfinite(m2) ||
                !hf::pro7_sidecar::pro7_f32_isfinite(m3)) {
                bad_lane = 1u;
            }
            lds_mean[d + 0u] = m0;
            lds_mean[d + 1u] = m1;
            lds_mean[d + 2u] = m2;
            lds_mean[d + 3u] = m3;
        }
    }

    __syncthreads();
    const uint64_t bad_mask = __ballot(bad_lane != 0u);
    PageSummaryMeanOutlier& dst = out_summaries[page_idx];
    if (bad_mask != 0ull) {
        const uint32_t d0 = lane;
        const uint32_t d1 = lane + 64u;
        dst.mean_q[d0] = 0;
        dst.mean_q[d1] = 0;
        dst.k_out_q[d0] = 0;
        dst.k_out_q[d1] = 0;
        if (lane == 0u) {
            dst.mean_scale = 0.0f;
            dst.k_out_scale = 0.0f;
            dst.mean_norm = 0.0f;
            dst.outlier_offset_in_page = 0u;
            dst.valid_tokens = 0u;
            dst.flags = kPageSummaryFlagBad;
        }
        return;
    }

    // Pass 2: ||k_i - mean||^2 per lane, deterministic lowest-index argmax.
    float dist2 = active ? 0.0f : -1.0f;
    if (active) {
#pragma unroll 4
        for (uint32_t d = 0; d < kIdxDim; ++d) {
            const float diff = my_row[d] - lds_mean[d];
            dist2 += diff * diff;
        }
        if (!hf::pro7_sidecar::pro7_f32_isfinite(dist2)) {
            bad_lane = 1u;
        }
    }
    if (__ballot(bad_lane != 0u) != 0ull) {
        const uint32_t d0 = lane;
        const uint32_t d1 = lane + 64u;
        dst.mean_q[d0] = 0;
        dst.mean_q[d1] = 0;
        dst.k_out_q[d0] = 0;
        dst.k_out_q[d1] = 0;
        if (lane == 0u) {
            dst.mean_scale = 0.0f;
            dst.k_out_scale = 0.0f;
            dst.mean_norm = 0.0f;
            dst.outlier_offset_in_page = 0u;
            dst.valid_tokens = 0u;
            dst.flags = kPageSummaryFlagBad;
        }
        return;
    }

    float best_d = dist2;
    uint32_t best_lane = lane;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        const float od    = __shfl_xor(best_d, off, 64);
        const uint32_t ol = __shfl_xor(best_lane, off, 64);
        if (od > best_d || (od == best_d && ol < best_lane)) {
            best_d = od;
            best_lane = ol;
        }
    }

    // Pass 3: coalesced INT8 quantization & writeback (2 dims per lane).
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 64u;
    const float m0 = lds_mean[d0];
    const float m1 = lds_mean[d1];
    const float* out_row = keys + static_cast<size_t>(page_base + best_lane) * kIdxDim;
    const float o0 = out_row[d0];
    const float o1 = out_row[d1];

    const float mean_absmax = w144d_wave64_max(fmaxf(fabsf(m0), fabsf(m1)));
    const float out_absmax  = w144d_wave64_max(fmaxf(fabsf(o0), fabsf(o1)));
    const float mean_norm2  = w144d_wave64_sum(m0 * m0 + m1 * m1);

    const float m_scale = (mean_absmax > 0.0f) ? (mean_absmax / 127.0f) : 0.0f;
    const float m_inv   = (mean_absmax > 0.0f) ? (127.0f / mean_absmax) : 0.0f;
    const float o_scale = (out_absmax  > 0.0f) ? (out_absmax  / 127.0f) : 0.0f;
    const float o_inv   = (out_absmax  > 0.0f) ? (127.0f / out_absmax)  : 0.0f;

    dst.mean_q[d0]  = (m_inv > 0.0f) ? w144d_quantize_sym_i8(m0, m_inv) : static_cast<int8_t>(0);
    dst.mean_q[d1]  = (m_inv > 0.0f) ? w144d_quantize_sym_i8(m1, m_inv) : static_cast<int8_t>(0);
    dst.k_out_q[d0] = (o_inv > 0.0f) ? w144d_quantize_sym_i8(o0, o_inv) : static_cast<int8_t>(0);
    dst.k_out_q[d1] = (o_inv > 0.0f) ? w144d_quantize_sym_i8(o1, o_inv) : static_cast<int8_t>(0);

    if (lane == 0u) {
        dst.mean_scale = m_scale;
        dst.k_out_scale = o_scale;
        dst.mean_norm = sqrtf(mean_norm2);
        dst.outlier_offset_in_page = static_cast<uint16_t>(best_lane);
        dst.valid_tokens = static_cast<uint8_t>(n);
        dst.flags = kPageSummaryFlagValid;
    }
}

// Scores N_pages Mean+k_out summaries against M <= 12 query rows.
// 4 Wave64s per CTA (256 threads); each wave scores 1 page across 2 dims/lane.
extern "C" __global__ void w144d_pro7_score_page_summaries_kernel(
    const float* __restrict__ queries,
    const PageSummaryMeanOutlier* __restrict__ summaries,
    float* __restrict__ scores_out,
    uint32_t m_rows,
    uint32_t n_pages)
{
    const uint32_t wave_id  = threadIdx.x >> 6;
    const uint32_t lane     = threadIdx.x & 63u;
    const uint32_t page_idx = blockIdx.x * 4u + wave_id;
    const uint32_t m_idx    = blockIdx.y;
    if (m_idx >= m_rows || page_idx >= n_pages) return;

    const PageSummaryMeanOutlier& s = summaries[page_idx];
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 64u;
    const float* qrow = queries + static_cast<size_t>(m_idx) * kIdxDim;
    const float q0 = qrow[d0];
    const float q1 = qrow[d1];

    const uint32_t bad_q = (!hf::pro7_sidecar::pro7_f32_isfinite(q0) ||
                            !hf::pro7_sidecar::pro7_f32_isfinite(q1)) ? 1u : 0u;
    const uint64_t bad_mask = __ballot(bad_q != 0u);
    if (bad_mask != 0ull || !is_valid_page_summary(s)) {
        if (lane == 0u) {
            scores_out[static_cast<size_t>(m_idx) * n_pages + page_idx] = w144d_qnan();
        }
        return;
    }

    float dot_mean = q0 * static_cast<float>(s.mean_q[d0]) +
                     q1 * static_cast<float>(s.mean_q[d1]);
    float dot_out  = q0 * static_cast<float>(s.k_out_q[d0]) +
                     q1 * static_cast<float>(s.k_out_q[d1]);
    w144d_wave64_sum2(dot_mean, dot_out);

    if (lane == 0u) {
        const float sm = dot_mean * s.mean_scale;
        const float so = dot_out  * s.k_out_scale;
        float out_score = w144d_qnan();
        if (hf::pro7_sidecar::pro7_f32_isfinite(sm) &&
            hf::pro7_sidecar::pro7_f32_isfinite(so)) {
            out_score = (sm >= so) ? sm : so;
        }
        scores_out[static_cast<size_t>(m_idx) * n_pages + page_idx] = out_score;
    }
}

#ifndef PRO7_CPU_TEST

hipError_t launch_w144d_pro7_build_page_summary(
    const float* keys,
    PageSummaryMeanOutlier* out_summaries,
    uint32_t total_tokens,
    hipStream_t stream)
{
    if (total_tokens == 0u) return hipSuccess;
    if (keys == nullptr || out_summaries == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t n_pages = (total_tokens + kPageTokens - 1u) / kPageTokens;
    w144d_pro7_build_page_summary_kernel<<<dim3(n_pages), dim3(kPageTokens), 0, stream>>>(
        keys, out_summaries, total_tokens);
    return hipGetLastError();
}

hipError_t launch_w144d_pro7_score_page_summaries(
    const float* queries,
    const PageSummaryMeanOutlier* summaries,
    float* scores_out,
    uint32_t m_rows,
    uint32_t n_pages,
    hipStream_t stream)
{
    if (m_rows == 0u || n_pages == 0u) return hipSuccess;
    if (m_rows > hf::pro7_sidecar::kMaxDecodeM ||
        queries == nullptr || summaries == nullptr || scores_out == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t grid_x = (n_pages + 3u) / 4u;
    w144d_pro7_score_page_summaries_kernel<<<dim3(grid_x, m_rows), dim3(256), 0, stream>>>(
        queries, summaries, scores_out, m_rows, n_pages);
    return hipGetLastError();
}

#endif // PRO7_CPU_TEST

} // namespace w144d
} // namespace nemochonk
} // namespace hf

// ============================================================================
// WAVE-145-D: Strictly additive N97-H52B Box2048 outward INT8 coarse prune
//             kernel (1 Wave64 = 64 threads per super-block, M <= 12 queries).
//             Outputs a 1-bit keep mask; fails closed (conservatively keeps)
//             on any invalid box metadata, non-finite query, or non-finite
//             threshold so false-prune rate is strictly 0.
// ============================================================================
namespace hf {
namespace nemochonk {
namespace w145d {

static __device__ __forceinline__ void w145d_wave64_sum2(float& a, float& b) noexcept {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        const float pa = __shfl_xor(a, off, 64);
        const float pb = __shfl_xor(b, off, 64);
        a += pa;
        b += pb;
    }
}

extern "C" __global__ __launch_bounds__(64, 4)
void w145d_pro7_box2048_prune_kernel(
    const float* __restrict__ queries,
    const Box2048Int8* __restrict__ boxes,
    const float* __restrict__ thresholds,
    uint32_t* __restrict__ keep_mask_out,
    uint32_t m_rows,
    uint32_t n_boxes)
{
    const uint32_t box_idx = blockIdx.x;
    const uint32_t lane    = threadIdx.x;
    if (box_idx >= n_boxes || lane >= 64u) return;

    const uint32_t mask_words = (n_boxes + 31u) >> 5;
    const uint32_t word_idx   = box_idx >> 5;
    const uint32_t bit_mask   = 1u << (box_idx & 31u);

    const Box2048Int8& b = boxes[box_idx];
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 64u;

    const int8_t min0_i = b.min_q[d0];
    const int8_t max0_i = b.max_q[d0];
    const int8_t min1_i = b.min_q[d1];
    const int8_t max1_i = b.max_q[d1];
    const float scale   = b.scale;

    const bool bad_hdr =
        ((b.flags & static_cast<uint8_t>(kBox2048FlagValid)) == 0u) ||
        ((b.flags & static_cast<uint8_t>(kBox2048FlagBad)) != 0u) ||
        (b.valid_tokens == 0u) ||
        (b.valid_tokens > kBox2048Tokens) ||
        !hf::pro7_sidecar::pro7_f32_isfinite(scale) ||
        (scale < 0.0f);
    const bool bad_bounds = (min0_i > max0_i) || (min1_i > max1_i);
    const bool any_bad = bad_hdr || (__ballot(bad_bounds) != 0ull);

    if (any_bad) {
        // Fail-closed conservative keep: guaranteed 0 false prunes on corrupted metadata.
        if (lane == 0u) {
            for (uint32_t m = 0u; m < m_rows; ++m) {
                atomicOr(&keep_mask_out[static_cast<size_t>(m) * mask_words + word_idx], bit_mask);
            }
        }
        return;
    }

    const float min0 = static_cast<float>(min0_i);
    const float max0 = static_cast<float>(max0_i);
    const float min1 = static_cast<float>(min1_i);
    const float max1 = static_cast<float>(max1_i);

    for (uint32_t m = 0u; m < m_rows; ++m) {
        const float* qrow = queries + static_cast<size_t>(m) * kIdxDim;
        const float q0 = qrow[d0];
        const float q1 = qrow[d1];
        const float thr = thresholds[m];

        const bool bad_q =
            !hf::pro7_sidecar::pro7_f32_isfinite(q0) ||
            !hf::pro7_sidecar::pro7_f32_isfinite(q1);
        const bool any_bad_q = (__ballot(bad_q) != 0ull);

        if (any_bad_q || !hf::pro7_sidecar::pro7_f32_isfinite(thr)) {
            if (lane == 0u) {
                atomicOr(&keep_mask_out[static_cast<size_t>(m) * mask_words + word_idx], bit_mask);
            }
            continue;
        }

        const float t0 = q0 * ((q0 >= 0.0f) ? max0 : min0);
        const float t1 = q1 * ((q1 >= 0.0f) ? max1 : min1);
        float ub    = t0 + t1;
        float abs_s = fabsf(t0) + fabsf(t1);
        w145d_wave64_sum2(ub, abs_s);

        if (lane == 0u) {
            const float ub_safe = (ub + abs_s * kUpperBoundRelEps) * scale;
            const bool keep = !hf::pro7_sidecar::pro7_f32_isfinite(ub_safe) || (ub_safe >= thr);
            if (keep) {
                atomicOr(&keep_mask_out[static_cast<size_t>(m) * mask_words + word_idx], bit_mask);
            }
        }
    }
}

#ifndef PRO7_CPU_TEST

hipError_t launch_w145d_pro7_box2048_prune(
    const float* queries,
    const Box2048Int8* boxes,
    const float* thresholds,
    uint32_t* keep_mask_out,
    uint32_t m_rows,
    uint32_t n_boxes,
    hipStream_t stream)
{
    if (m_rows == 0u || n_boxes == 0u) return hipSuccess;
    if (m_rows > hf::pro7_sidecar::kMaxDecodeM ||
        queries == nullptr || boxes == nullptr ||
        thresholds == nullptr || keep_mask_out == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t mask_words = (n_boxes + 31u) >> 5;
    const size_t mask_bytes = static_cast<size_t>(m_rows) * mask_words * sizeof(uint32_t);
    const hipError_t zero_err = hipMemsetAsync(keep_mask_out, 0, mask_bytes, stream);
    if (zero_err != hipSuccess) return zero_err;

    w145d_pro7_box2048_prune_kernel<<<dim3(n_boxes), dim3(64u), 0, stream>>>(
        queries, boxes, thresholds, keep_mask_out, m_rows, n_boxes);
    return hipGetLastError();
}

#endif // PRO7_CPU_TEST

} // namespace w145d
} // namespace nemochonk
} // namespace hf
