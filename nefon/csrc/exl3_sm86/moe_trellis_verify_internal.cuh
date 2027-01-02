#pragma once

#include "kernel_contract.cuh"
#include "env_compat.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include "exl3_splitk_pipe_policy.hpp"
#include "m56_fast_path.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "graph_any_order.hpp"
#include "lora_rows.cuh"
#include "wide_res_rows.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace hf {

// One private device bank pair per image. All images share V0 stream registration.
// ============================================================================
// 1b. Portable CUDA+HIP Split-K Barrier & Pipelined Decode Helpers
// ============================================================================
static constexpr int EXL3_SPLITK_MAX_BLK128 = 4096;
// W38-1: 2-bank split-K completion counters (bank 0 = main stream, bank 1 = registered aux stream
// such as shexp_stream_ under NEFON_MOE_SHEXP_PARALLEL_DAG=1). Static .bss, 32 KiB total, zero arena impact.
// Native-Linux pack / A: banks 2..7 go to kernels that overlap inside a graph (graph_any_order.hpp, kBankUsers).
// Wave-81 P0: explicit 128-byte alignment guarantees bank 0 starts on a gfx1100 128B GL2 sector boundary.
static __device__ unsigned int g_exl3_splitk_done[8][EXL3_SPLITK_MAX_BLK128] __attribute__((aligned(128)));
static_assert(__alignof__(g_exl3_splitk_done) == 128, "g_exl3_splitk_done must be 128-byte aligned");
static_assert(sizeof(g_exl3_splitk_done) / sizeof(g_exl3_splitk_done[0]) == hf::any_order::kCounterBanks);
static __device__ __forceinline__ float exl3_ld_coh_f32(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __scoped_atomic_load_n(const_cast<float*>(p), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

static __device__ __forceinline__ void exl3_epilogue_acquire_fence() {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}

static __device__ __forceinline__ float4 exl3_ld_coh_f32x4(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
    // Safe after exl3_epilogue_acquire_fence() (L0 invalidated on gfx1100; vectorized 128-bit load from L2!)
    return *reinterpret_cast<const float4*>(p);
#elif defined(__CUDA_ARCH__)
    float4 r;
    r.x = __ldcg(p + 0);
    r.y = __ldcg(p + 1);
    r.z = __ldcg(p + 2);
    r.w = __ldcg(p + 3);
    return r;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

static __device__ __forceinline__ void exl3_lds_sync() {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    // Pure LDS workgroup barrier: drains ds_write (lgkmcnt) WITHOUT waiting on global
    // weight prefetches (vmcnt) and WITHOUT invalidating GL0!
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ int exl3_splitk_arrive_last(int blk, int k_grid, int done_bank = 0) {
    if (blk < 0 || blk >= EXL3_SPLITK_MAX_BLK128 || k_grid <= 0) return 0;
    unsigned int* slot = &g_exl3_splitk_done[done_bank & 7][blk];
#if defined(__HIP_PLATFORM_AMD__)
    // __ATOMIC_ACQ_REL at __MEMORY_SCOPE_DEVICE already ensures prior stores in this CTA are
    // drained to GL2 before the atomic and acquires prior CTAs' stores on return (no redundant __threadfence!).
    const unsigned int old = __scoped_atomic_fetch_add(
        slot, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    const int is_last = (old == static_cast<unsigned int>(k_grid - 1)) ? 1 : 0;
    if (is_last) {
        __scoped_atomic_store_n(slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    return is_last;
#else
    __threadfence();
    const unsigned int old = atomicAdd(slot, 1u);
    const int is_last = (old == static_cast<unsigned int>(k_grid - 1)) ? 1 : 0;
    if (is_last) {
        *slot = 0u;
    }
    return is_last;
#endif
}

// Wave-86 T1: Release-only split-K arrival for callers that execute
// exl3_epilogue_acquire_fence() on ALL waves strictly after `if (!s_is_last) return;`.
// By C++20 [atomics.fences] §3, the winning CTA's release-RMW participates in the
// atomic release sequence and synchronizes-with the post-barrier acquire fence on
// every wave of the winning CTA, while non-winning CTAs (75% @ k_grid=4, 87.5% @ k_grid=8)
// skip device-scope GL1/GL0 cache invalidations completely.
static __device__ __forceinline__ int exl3_splitk_arrive_last_rel(int blk, int k_grid, int done_bank = 0) {
    unsigned int* slot = &g_exl3_splitk_done[done_bank & 7][blk];
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned int old = __scoped_atomic_fetch_add(
        slot, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    const int is_last = (old == static_cast<unsigned int>(k_grid - 1)) ? 1 : 0;
    if (is_last) {
        __scoped_atomic_store_n(slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    return is_last;
#else
    return exl3_splitk_arrive_last(blk, k_grid, done_bank);
#endif
}

static __device__ __forceinline__ float exl3_clamped_relu2_f32(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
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
#else
        const float t = clamp_scale * tanhf(v / clamp_scale);
#endif
        return t * t;
    }
    return v * v;
}

#if defined(__HIP_PLATFORM_AMD__)
// Warp-uniform global pointer + coalesced bit-exact 5b/8b decode helpers (W27-4).
#if defined(__HIP_DEVICE_COMPILE__)
using exl3_dec_sgpr_u32 = const uint32_t __attribute__((address_space(1)))*;
using exl3_dec_sgpr_u64 = const uint64_t __attribute__((address_space(1)))*;
typedef uint64_t __attribute__((aligned(4))) exl3_dec_u64_a4;
using exl3_dec_sgpr_u64_a4 = const exl3_dec_u64_a4 __attribute__((address_space(1)))*;
#else
using exl3_dec_sgpr_u32 = const uint32_t*;
using exl3_dec_sgpr_u64 = const uint64_t*;
typedef uint64_t __attribute__((aligned(4))) exl3_dec_u64_a4;
using exl3_dec_sgpr_u64_a4 = const exl3_dec_u64_a4*;
#endif

static __device__ __forceinline__ exl3_dec_sgpr_u32 exl3_dec_to_sgpr_u32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    return reinterpret_cast<exl3_dec_sgpr_u32>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
#else
    return p;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__) || \
     defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
#define EXL3_DEC_HAS_RAW_BUF 1
using exl3_dec_buf_rsrc_t = __amdgpu_buffer_rsrc_t;
static __device__ __forceinline__ exl3_dec_buf_rsrc_t exl3_dec_make_rsrc(const uint32_t* p) {
    const exl3_dec_sgpr_u32 gp = exl3_dec_to_sgpr_u32(p);
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint32_t __attribute__((address_space(1)))*>(gp), 0, 0xFFFFFFFFu, 0x31004000u);
}
template <bool NT>
static __device__ __forceinline__ uint32_t exl3_dec_buf_load_u32(exl3_dec_buf_rsrc_t rsrc, uint32_t voff_b, uint32_t soff_b) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff_b, soff_b, NT ? 6 : 0);
}
template <bool NT>
static __device__ __forceinline__ uint2 exl3_dec_buf_load_u2(exl3_dec_buf_rsrc_t rsrc, uint32_t voff_b, uint32_t soff_b) {
    typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
    const u32x2_t v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff_b, soff_b, NT ? 6 : 0);
    return make_uint2(v[0], v[1]);
}
#if __has_builtin(__builtin_amdgcn_raw_buffer_load_b128)
#define EXL3_DEC_HAS_RAW_BUF_F4 1
static __device__ __forceinline__ float4 exl3_dec_buf_load_f4(exl3_dec_buf_rsrc_t rsrc, uint32_t voff_b, uint32_t soff_b) {
    typedef float f32x4_t __attribute__((ext_vector_type(4)));
    const f32x4_t v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff_b, soff_b, 0);
    return make_float4(v[0], v[1], v[2], v[3]);
}
#else
#define EXL3_DEC_HAS_RAW_BUF_F4 0
#endif
#else
#define EXL3_DEC_HAS_RAW_BUF 0
#define EXL3_DEC_HAS_RAW_BUF_F4 0
#endif

template <bool NT>
static __device__ __forceinline__ uint2 exl3_dec5_load_u2(exl3_dec_sgpr_u32 tpg, int lane_id) {
    const uint32_t off = static_cast<uint32_t>(lane_id) + (static_cast<uint32_t>(lane_id) >> 2);
#if defined(__HIP_DEVICE_COMPILE__)
    const auto p = reinterpret_cast<exl3_dec_sgpr_u64_a4>(tpg + off);
    const uint64_t v = NT ? __builtin_nontemporal_load(p) : *p;
    return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
#else
    const uint64_t v = *reinterpret_cast<exl3_dec_sgpr_u64_a4>(tpg + off);
    return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
#endif
}

static __device__ __forceinline__ void exl3_dec5_decode_u2(
    uint2 p, int lane_id, const Dq5LaneMeta& m5,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t send = ((lane_id & 3) == 3) ? p.y : p.x;
    const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, send, (lane_id + 31) & 31);
    const bool lo_half = ((lane_id & 2) == 0);
    const uint32_t lo0 = lo_half ? u0 : p.x;
    const uint32_t hi0 = lo_half ? p.x : p.y;
    dq8_mul1_5bit_from_regs(lo0, hi0, p.x, p.y, m5, a0, a1, a2, a3);
}

template <bool NT>
static __device__ __forceinline__ uint2 exl3_dec8_load_u2(exl3_dec_sgpr_u32 tpg, int lane_id) {
    const uint64_t v = ld_weight<NT>(reinterpret_cast<exl3_dec_sgpr_u64>(tpg) + static_cast<uint32_t>(lane_id));
    return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
}

static __device__ __forceinline__ void exl3_dec8_decode_u2(
    uint2 v, int lane_id,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t u1 = v.x;
    const uint32_t u2 = v.y;
    const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u2, (lane_id + 31) & 31);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
    const half2 f00 = decode_mul1_2_u16_hi<false, true>(__funnelshift_r(u1, u0, 24u), u1);
    const half2 f01 = decode_mul1_2_u16_hi<false, false>(u1 >> 8, u1);
    const half2 f10 = decode_mul1_2_u16_hi<false, true>(__funnelshift_r(u2, u1, 24u), u2);
    const half2 f11 = decode_mul1_2_u16_hi<false, false>(u2 >> 8, u2);
#else
    const uint32_t w0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
    const uint32_t w1 = u1 >> 16;
    const uint32_t w2 = (u1 >> 8) & 0xFFFFu;
    const uint32_t w3 = u1 & 0xFFFFu;
    const uint32_t w4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
    const uint32_t w5 = u2 >> 16;
    const uint32_t w6 = (u2 >> 8) & 0xFFFFu;
    const uint32_t w7 = u2 & 0xFFFFu;
    const half2 f00 = decode_mul1_2_u16(w0, w1);
    const half2 f01 = decode_mul1_2_u16(w2, w3);
    const half2 f10 = decode_mul1_2_u16(w4, w5);
    const half2 f11 = decode_mul1_2_u16(w6, w7);
#endif
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Preloaded first-tile state so split-K kernels can issue tile-0 DRAM loads BEFORE exl3_lds_sync()!
template <int K_BITS>
struct Exl3HipPrefetch0 {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
};

template <int K_BITS, bool NT>
static __device__ __forceinline__ Exl3HipPrefetch0<K_BITS> exl3_hip_prefetch_tile0(
    const uint32_t* tile_ptr,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6
) {
    (void)m5;
    Exl3HipPrefetch0<K_BITS> s{};
    if constexpr (K_BITS == 6) {
        s.w0 = ld_weight<NT>(tile_ptr + m6.idx0);
        s.w1 = ld_weight<NT>(tile_ptr + m6.idx1);
        s.w2 = ld_weight<NT>(tile_ptr + m6.idx2);
    } else if constexpr (K_BITS == 5) {
        const uint2 v = exl3_dec5_load_u2<NT>(exl3_dec_to_sgpr_u32(tile_ptr), lane_id);
        s.w0 = v.x; s.w1 = v.y;
    } else if constexpr (K_BITS == 8) {
        const uint2 v = exl3_dec8_load_u2<NT>(exl3_dec_to_sgpr_u32(tile_ptr), lane_id);
        s.w0 = v.x; s.w1 = v.y;
    } else if constexpr (K_BITS == 4) {
        s.w0 = ld_weight<NT>(exl3_dec_to_sgpr_u32(tile_ptr) + static_cast<uint32_t>(lane_id));
    }
    return s;
}

// Static members keep lambda types stable across HIP images. TU-local free
// functions here inflate register use in the pipelined 4/5/8-bit loops.
struct Exl3HipLoops {
// Zero-copy alternating ping-pong for K_BITS == 5 or 8 (1x raw_buffer_load_b64 per tile):
//   BATCH2=true  (M<=4): 2-tile-batch (kt += 4, s_clause 0x1, 16 B/lane in flight, 16 w/S!)
//   BATCH2=false (M>=5): 1-tile alternating (kt += 2, 4 VGPRs -> keeps M=5..8 at 16 w/S!)
// Holds separate a/b registers with NO c = n register moves, eliminating LLVM's loop-end
// s_waitcnt vmcnt(1)/vmcnt(0) drain and v_dual_mov_b32 copies.
template <int K_BITS, bool NT, bool BATCH2, typename ConsumeFn>
static __device__ __forceinline__ void exl3_hip_run_u2_pp(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Exl3HipPrefetch0<K_BITS>& p0,
    ConsumeFn&& consume_step
) {
    static_assert(K_BITS == 5 || K_BITS == 8, "exl3_hip_run_u2_pp expects K_BITS 5 or 8");
#if EXL3_DEC_HAS_RAW_BUF
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
    const uint32_t voff_b = (K_BITS == 5)
        ? ((static_cast<uint32_t>(lane_id) + (static_cast<uint32_t>(lane_id) >> 2)) << 2)
        : (static_cast<uint32_t>(lane_id) << 3);
    const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    uint32_t soff = 0u;
    auto load_next = [&]() -> uint2 {
        soff += step_b;
        return exl3_dec_buf_load_u2<NT>(rsrc, voff_b, soff);
    };
#else
    exl3_dec_sgpr_u32 tpg = exl3_dec_to_sgpr_u32(tile_ptr);
    auto load_next = [&]() -> uint2 {
        tpg += kt_stride_u32;
        if constexpr (K_BITS == 5) return exl3_dec5_load_u2<NT>(tpg, lane_id);
        else                       return exl3_dec8_load_u2<NT>(tpg, lane_id);
    };
#endif
    // Without the attribute clang keeps this a real function for K_BITS=8 when the inputs come from global memory: one call per tile, flat
    // instead of global loads, 128 bytes of stack.
    auto dec_and_step = [&](uint2 v) __attribute__((always_inline)) {
        uint32_t a0, a1, a2, a3;
        if constexpr (K_BITS == 5) exl3_dec5_decode_u2(v, lane_id, m5, a0, a1, a2, a3);
        else                       exl3_dec8_decode_u2(v, lane_id, a0, a1, a2, a3);
        consume_step(a0, a1, a2, a3);
    };
    uint2 a0 = make_uint2(p0.w0, p0.w1);
    const int n_kt = k_end - k_start;
    if constexpr (!BATCH2) {
        int kt = k_start;
        for (; kt + 2 < k_end; kt += 2) {
            const uint2 b0 = load_next();
            dec_and_step(a0);
            a0 = load_next();
            dec_and_step(b0);
        }
        if (kt + 1 < k_end) {
            const uint2 b0 = load_next();
            dec_and_step(a0);
            dec_and_step(b0);
        } else {
            dec_and_step(a0);
        }
        return;
    }
    if (n_kt >= 4) {
        uint2 a1 = load_next();
        int kt = k_start;
        for (; kt + 5 < k_end; kt += 4) {
            const uint2 b0 = load_next();
            const uint2 b1 = load_next();
            dec_and_step(a0);
            dec_and_step(a1);
            a0 = load_next();
            a1 = load_next();
            dec_and_step(b0);
            dec_and_step(b1);
        }
        const int rem = k_end - kt; // guaranteed in {2, 3, 4, 5}
        if (rem >= 4) {
            const uint2 b0 = load_next();
            const uint2 b1 = load_next();
            dec_and_step(a0);
            dec_and_step(a1);
            if (rem == 5) {
                const uint2 t = load_next();
                dec_and_step(b0);
                dec_and_step(b1);
                dec_and_step(t);
            } else {
                dec_and_step(b0);
                dec_and_step(b1);
            }
        } else if (rem == 3) {
            const uint2 b0 = load_next();
            dec_and_step(a0);
            dec_and_step(a1);
            dec_and_step(b0);
        } else {
            dec_and_step(a0);
            dec_and_step(a1);
        }
    } else if (n_kt == 3) {
        const uint2 a1 = load_next();
        const uint2 b0 = load_next();
        dec_and_step(a0);
        dec_and_step(a1);
        dec_and_step(b0);
    } else if (n_kt == 2) {
        const uint2 a1 = load_next();
        dec_and_step(a0);
        dec_and_step(a1);
    } else {
        dec_and_step(a0);
    }
}

// Zero-copy alternating ping-pong for K_BITS == 4 (raw_buffer_load_b32 + SGPR soff):
//   BATCH_TILES=4 (M<=3): 4-tile-batch (kt += 8, s_clause 0x3, 16 B/lane in flight, 16 w/S!)
//   BATCH_TILES=2 (M<=6): 2-tile-batch (kt += 4, s_clause 0x1, 4 VGPRs -> keeps M=4..6 at 16 w/S!)
//   BATCH_TILES=1 (M>=7): 1-tile alternating (kt += 2, 2 VGPRs -> keeps M=7..8 at 16 w/S!)
// Zero v_dual_mov, zero v_add_co_, zero s_waitcnt vmcnt(0) on M<=6!
template <bool NT, int BATCH_TILES, typename ConsumeFn>
static __device__ __forceinline__ void exl3_hip_run_k4_pp(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    int k_start,
    int k_end,
    int lane_id,
    const Exl3HipPrefetch0<4>& p0,
    ConsumeFn&& consume_step
) {
#if EXL3_DEC_HAS_RAW_BUF
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
    const uint32_t voff_b = static_cast<uint32_t>(lane_id) << 2;
    const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    uint32_t soff = 0u;
    auto load_next4 = [&]() -> uint32_t {
        soff += step_b;
        return exl3_dec_buf_load_u32<NT>(rsrc, voff_b, soff);
    };
#else
    exl3_dec_sgpr_u32 tpg = exl3_dec_to_sgpr_u32(tile_ptr);
    const uint32_t lane_off = static_cast<uint32_t>(lane_id);
    auto load_next4 = [&]() -> uint32_t {
        tpg += kt_stride_u32;
        return ld_weight<NT>(tpg + lane_off);
    };
#endif
    // The same as in exl3_hip_run_u2_pp: a real function for M >= 2 otherwise.
    auto dec_and_step = [&](uint32_t w) __attribute__((always_inline)) {
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(w, lane_id, a0, a1, a2, a3);
        consume_step(a0, a1, a2, a3);
    };
    const int n_kt = k_end - k_start;
    if constexpr (BATCH_TILES == 1) {
        uint32_t w0 = p0.w0;
        int kt = k_start;
        for (; kt + 2 < k_end; kt += 2) {
            const uint32_t v0 = load_next4();
            dec_and_step(w0);
            w0 = load_next4();
            dec_and_step(v0);
        }
        if (kt + 1 < k_end) {
            const uint32_t v0 = load_next4();
            dec_and_step(w0);
            dec_and_step(v0);
        } else {
            dec_and_step(w0);
        }
        return;
    }
    if constexpr (BATCH_TILES == 2) {
        if (n_kt >= 4) {
            uint32_t w0 = p0.w0;
            uint32_t w1 = load_next4();
            int kt = k_start;
            for (; kt + 5 < k_end; kt += 4) {
                const uint32_t v0 = load_next4();
                const uint32_t v1 = load_next4();
                dec_and_step(w0); dec_and_step(w1);
                w0 = load_next4();
                w1 = load_next4();
                dec_and_step(v0); dec_and_step(v1);
            }
            const int rem = k_end - kt; // guaranteed in {2, 3, 4, 5}
            if (rem >= 4) {
                const uint32_t v0 = load_next4();
                const uint32_t v1 = load_next4();
                dec_and_step(w0); dec_and_step(w1);
                if (rem == 5) {
                    const uint32_t t = load_next4();
                    dec_and_step(v0); dec_and_step(v1); dec_and_step(t);
                } else {
                    dec_and_step(v0); dec_and_step(v1);
                }
            } else if (rem == 3) {
                const uint32_t v0 = load_next4();
                dec_and_step(w0); dec_and_step(w1); dec_and_step(v0);
            } else {
                dec_and_step(w0); dec_and_step(w1);
            }
        } else if (n_kt == 3) {
            const uint32_t w0 = p0.w0, w1 = load_next4(), w2 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2);
        } else if (n_kt == 2) {
            const uint32_t w0 = p0.w0, w1 = load_next4();
            dec_and_step(w0); dec_and_step(w1);
        } else {
            dec_and_step(p0.w0);
        }
        return;
    }
    if (n_kt >= 8) {
        uint32_t w0 = p0.w0;
        uint32_t w1 = load_next4();
        uint32_t w2 = load_next4();
        uint32_t w3 = load_next4();
        int kt = k_start;
        for (; kt + 11 < k_end; kt += 8) {
            const uint32_t v0 = load_next4();
            const uint32_t v1 = load_next4();
            const uint32_t v2 = load_next4();
            const uint32_t v3 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
            w0 = load_next4();
            w1 = load_next4();
            w2 = load_next4();
            w3 = load_next4();
            dec_and_step(v0); dec_and_step(v1); dec_and_step(v2); dec_and_step(v3);
        }
        if (kt + 7 < k_end) {
            const uint32_t v0 = load_next4();
            const uint32_t v1 = load_next4();
            const uint32_t v2 = load_next4();
            const uint32_t v3 = load_next4();
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
            dec_and_step(v0); dec_and_step(v1); dec_and_step(v2); dec_and_step(v3);
            kt += 8;
            for (; kt < k_end; ++kt) {
                dec_and_step(load_next4());
            }
        } else {
            dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
            for (int r = kt + 4; r < k_end; ++r) {
                dec_and_step(load_next4());
            }
        }
    } else if (n_kt >= 4) {
        uint32_t w0 = p0.w0;
        uint32_t w1 = load_next4();
        uint32_t w2 = load_next4();
        uint32_t w3 = load_next4();
        dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
        for (int r = k_start + 4; r < k_end; ++r) {
            dec_and_step(load_next4());
        }
    } else if (n_kt == 3) {
        const uint32_t w0 = p0.w0;
        const uint32_t w1 = load_next4();
        const uint32_t w2 = load_next4();
        dec_and_step(w0); dec_and_step(w1); dec_and_step(w2);
    } else if (n_kt == 2) {
        const uint32_t w0 = p0.w0;
        const uint32_t w1 = load_next4();
        dec_and_step(w0); dec_and_step(w1);
    } else {
        dec_and_step(p0.w0);
    }
}

// Software-pipelined M=1 dot2 tile loop for HIP:
// Branchless main loop (kt < k_end - 1) + peeled final tile so AMDGPU WaitcntInsertion
// NEVER stalls with s_waitcnt vmcnt(0) on the prefetched next tile!
template <int K_BITS, bool NT, bool LDS_X = false>
static __device__ __forceinline__ void exl3_hip_dot2_m1_loop_pre(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    const uint32_t* __restrict__ x_ptr0,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    const Exl3HipPrefetch0<K_BITS>& p0,
    float& d0,
    float& d2
) {
    if (k_start >= k_end) return;
    auto dot_step = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        const uint32_t b0 = LDS_X ? x_ptr0[0] : __ldg(x_ptr0);
        const uint32_t b1 = LDS_X ? x_ptr0[4] : __ldg(x_ptr0 + 4);
        d0 = dot2_f16_acc(a0, b0, dot2_f16_acc(a2, b1, d0));
        d2 = dot2_f16_acc(a1, b0, dot2_f16_acc(a3, b1, d2));
        x_ptr0 += 8;
    };

    if constexpr (K_BITS == 6) {
        uint32_t c0 = p0.w0, c1 = p0.w1, c2 = p0.w2;
        int kt = k_start;
        for (; kt + 2 < k_end; kt += 2) {
            const uint32_t* tpn = tile_ptr + kt_stride_u32;
            const uint32_t n0 = ld_weight<NT>(tpn + m6.idx0);
            const uint32_t n1 = ld_weight<NT>(tpn + m6.idx1);
            const uint32_t n2 = ld_weight<NT>(tpn + m6.idx2);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
            dot_step(a0, a1, a2, a3);

            const uint32_t* tpnn = tpn + kt_stride_u32;
            c0 = ld_weight<NT>(tpnn + m6.idx0);
            c1 = ld_weight<NT>(tpnn + m6.idx1);
            c2 = ld_weight<NT>(tpnn + m6.idx2);
            dq8_mul1_6bit_from_regs(n0, n1, n2, m6, a0, a1, a2, a3);
            dot_step(a0, a1, a2, a3);
            tile_ptr = tpnn;
        }
        if (kt + 1 < k_end) {
            const uint32_t* tpn = tile_ptr + kt_stride_u32;
            const uint32_t n0 = ld_weight<NT>(tpn + m6.idx0);
            const uint32_t n1 = ld_weight<NT>(tpn + m6.idx1);
            const uint32_t n2 = ld_weight<NT>(tpn + m6.idx2);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
            dot_step(a0, a1, a2, a3);
            dq8_mul1_6bit_from_regs(n0, n1, n2, m6, a0, a1, a2, a3);
            dot_step(a0, a1, a2, a3);
        } else {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
            dot_step(a0, a1, a2, a3);
        }
    } else if constexpr (K_BITS == 5 || K_BITS == 8) {
        // W31-1: 1x raw_buffer_load_b64 per tile (4x fewer LSU ops on K_BITS=5!) with
        // zero-copy alternating 2-tile-batch ping-pong (0 v_dual_mov, 0 vmcnt(0), 16 w/S).
        exl3_hip_run_u2_pp<K_BITS, NT, true>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, m5, p0, dot_step);
    } else if constexpr (K_BITS == 4) {
        // W31-1: zero-copy alternating 4-tile-batch ping-pong (s_clause 0x3, 0 v_dual_mov,
        // 0 vmcnt(0), 16 B/lane continuously in flight, 16 w/S).
        exl3_hip_run_k4_pp<NT, 4>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, p0, dot_step);
    } else {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            dot_step(a0, a1, a2, a3);
            tile_ptr += kt_stride_u32;
        }
    }
    d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
    d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
}

template <int K_BITS, bool NT, bool LDS_X = false>
static __device__ __forceinline__ void exl3_hip_dot2_m1_loop(
    const uint32_t* tile_ptr,
    size_t kt_stride_u32,
    const uint32_t* x_ptr0,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    float& d0,
    float& d2
) {
    if (k_start >= k_end) return;
    const Exl3HipPrefetch0<K_BITS> p0 = exl3_hip_prefetch_tile0<K_BITS, NT>(tile_ptr, lane_id, m5, m6);
    exl3_hip_dot2_m1_loop_pre<K_BITS, NT, LDS_X>(
        tile_ptr, kt_stride_u32, x_ptr0, k_start, k_end, lane_id, m5, m6, p0, d0, d2);
}

// Software-pipelined M<=M_CAP register-tiled fdot2 loop for HIP:
// - ZERO s_w LDS array (full occupancy!)
// - Branchless main loop + peeled final tile (true overlap of weight prefetch with decode+fdot2!)
// - Branchless M_CAP burst activation loads (clamped SGPR row offsets -> 1 s_clause + 16 back-to-back fdot2!)
template <int K_BITS, bool NT, bool LDS_X, int M_CAP>
static __device__ __forceinline__ void exl3_hip_dot2_mcap_loop_pre(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    const uint32_t* __restrict__ x_base_u32,
    size_t x_row_stride_u32,
    int M,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    const Exl3HipPrefetch0<K_BITS>& p0,
    float d0[M_CAP],
    float d2[M_CAP]
) {
    if (k_start >= k_end) return;
    const uint32_t* x_cur = x_base_u32;
    const uint32_t row_stride_u32 = static_cast<uint32_t>(x_row_stride_u32);
    uint32_t row_off[M_CAP];
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        row_off[r] = (r < M) ? (static_cast<uint32_t>(r) * row_stride_u32) : 0u;
    }

    auto acc_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) __attribute__((always_inline)) {
        if constexpr (M_CAP <= 4) {
            uint32_t b0[M_CAP], b1[M_CAP];
            #pragma unroll
            for (int r = 0; r < M_CAP; ++r) {
                const uint32_t* xr = x_cur + row_off[r];
                b0[r] = LDS_X ? xr[0] : __ldg(xr);
                b1[r] = LDS_X ? xr[4] : __ldg(xr + 4);
            }
            x_cur += 8;
            #pragma unroll
            for (int r = 0; r < M_CAP; ++r) {
                d0[r] = dot2_f16_acc(a0, b0[r], dot2_f16_acc(a2, b1[r], d0[r]));
                d2[r] = dot2_f16_acc(a1, b0[r], dot2_f16_acc(a3, b1[r], d2[r]));
            }
        } else {
            // W64-CliffB: 4-row chunked activation burst for M_CAP >= 5 bounds live b0/b1 VGPRs
            // to 8 (matching M_CAP=4) so 2-tile weight prefetch stays <= 96 VGPRs (16 w/S, 0 spills)
            // with bit-identical per-row dot2_f16_acc accumulation order.
            #pragma unroll
            for (int r0 = 0; r0 < M_CAP; r0 += 4) {
                uint32_t b0[4], b1[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (r0 + i < M_CAP) {
                        const uint32_t* xr = x_cur + row_off[r0 + i];
                        b0[i] = LDS_X ? xr[0] : __ldg(xr);
                        b1[i] = LDS_X ? xr[4] : __ldg(xr + 4);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (r0 + i < M_CAP) {
                        d0[r0 + i] = dot2_f16_acc(a0, b0[i], dot2_f16_acc(a2, b1[i], d0[r0 + i]));
                        d2[r0 + i] = dot2_f16_acc(a1, b0[i], dot2_f16_acc(a3, b1[i], d2[r0 + i]));
                    }
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
            x_cur += 8;
        }
    };

    if constexpr (K_BITS == 6) {
        uint32_t c0 = p0.w0, c1 = p0.w1, c2 = p0.w2;
        int kt = k_start;
        for (; kt + 2 < k_end; kt += 2) {
            const uint32_t* tpn = tile_ptr + kt_stride_u32;
            const uint32_t n0 = ld_weight<NT>(tpn + m6.idx0);
            const uint32_t n1 = ld_weight<NT>(tpn + m6.idx1);
            const uint32_t n2 = ld_weight<NT>(tpn + m6.idx2);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
            acc_tile(a0, a1, a2, a3);

            const uint32_t* tpnn = tpn + kt_stride_u32;
            c0 = ld_weight<NT>(tpnn + m6.idx0);
            c1 = ld_weight<NT>(tpnn + m6.idx1);
            c2 = ld_weight<NT>(tpnn + m6.idx2);
            dq8_mul1_6bit_from_regs(n0, n1, n2, m6, a0, a1, a2, a3);
            acc_tile(a0, a1, a2, a3);
            tile_ptr = tpnn;
        }
        if (kt + 1 < k_end) {
            const uint32_t* tpn = tile_ptr + kt_stride_u32;
            const uint32_t n0 = ld_weight<NT>(tpn + m6.idx0);
            const uint32_t n1 = ld_weight<NT>(tpn + m6.idx1);
            const uint32_t n2 = ld_weight<NT>(tpn + m6.idx2);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
            acc_tile(a0, a1, a2, a3);
            dq8_mul1_6bit_from_regs(n0, n1, n2, m6, a0, a1, a2, a3);
            acc_tile(a0, a1, a2, a3);
        } else {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
            acc_tile(a0, a1, a2, a3);
        }
    } else if constexpr (K_BITS == 5 || K_BITS == 8) {
        // W31-1 + W64-CliffB: 1x raw_buffer_load_b64 per tile with zero-copy alternating
        // 2-tile-batch ping-pong (BATCH2=true for all M_CAP=2..8; chunk-4 acc_tile keeps M=5..8 <= 96 VGPRs, 16 w/S!).
        exl3_hip_run_u2_pp<K_BITS, NT, true>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, m5, p0, acc_tile);
    } else if constexpr (K_BITS == 4) {
        // W31-1 + W64-CliffB: zero-copy alternating ping-pong (4-tile M<=3, 2-tile M=4..8 -> <= 96 VGPRs, 16 w/S!).
        exl3_hip_run_k4_pp<NT, (M_CAP <= 3) ? 4 : 2>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, p0, acc_tile);
    } else {
        for (int kt = k_start; kt < k_end; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            acc_tile(a0, a1, a2, a3);
            tile_ptr += kt_stride_u32;
        }
    }
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        if (r < M) {
            d0[r] += __shfl_xor(d0[r], 1, 32); d0[r] += __shfl_xor(d0[r], 2, 32);
            d2[r] += __shfl_xor(d2[r], 1, 32); d2[r] += __shfl_xor(d2[r], 2, 32);
        }
    }
}

template <int K_BITS, bool NT, bool LDS_X, int M_CAP>
static __device__ __forceinline__ void exl3_hip_dot2_mcap_loop(
    const uint32_t* tile_ptr,
    size_t kt_stride_u32,
    const uint32_t* x_base_u32,
    size_t x_row_stride_u32,
    int M,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
    float d0[M_CAP],
    float d2[M_CAP]
) {
    if (k_start >= k_end) return;
    const Exl3HipPrefetch0<K_BITS> p0 = exl3_hip_prefetch_tile0<K_BITS, NT>(tile_ptr, lane_id, m5, m6);
    exl3_hip_dot2_mcap_loop_pre<K_BITS, NT, LDS_X, M_CAP>(
        tile_ptr, kt_stride_u32, x_base_u32, x_row_stride_u32, M, k_start, k_end, lane_id, m5, m6, p0, d0, d2);
}

#if defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12)
// Software-pipelined M>=2 WMMA tile loop for HIP (branchless 1-deep prefetch for 4b, 5b, and 6b!).
template <int K_BITS, bool NT>
static __device__ __forceinline__ void exl3_hip_wmma_m2p_loop(
    const uint32_t* tile_ptr,
    size_t kt_stride_u32,
    const half* x_wptr,
    bool valid_w,
    int whi,
    int n_kt_slice,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Dq6LaneMeta& m6,
#if defined(NEFON_HIP_WMMA_GFX11)
    uint32_t (&s_w_warp)[(K_BITS == 4) ? 4 : 2][16][12],
#endif
    wmma_fv8_t& wacc
) {
    if (n_kt_slice <= 0) return;
    const wmma_hv_t zero_hv = {};
    auto step_wmma = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int kt) {
#if defined(NEFON_HIP_WMMA_GFX11)
        const wmma_hv_t a_hv = mma_a_to_wmma_hv_lds_pp(a0, a1, a2, a3, lane_id, s_w_warp[kt & 1]);
#else
        const wmma_hv_t a_hv = mma_a_to_wmma_hv(a0, a1, a2, a3, lane_id);
#endif
        const wmma_hv_t b_hv = valid_w ? ld_wmma_hv(x_wptr, whi) : zero_hv;
        wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        x_wptr += 16;
    };

    if constexpr (K_BITS == 6) {
        uint32_t c0 = ld_weight<NT>(tile_ptr + m6.idx0);
        uint32_t c1 = ld_weight<NT>(tile_ptr + m6.idx1);
        uint32_t c2 = ld_weight<NT>(tile_ptr + m6.idx2);
        for (int kt = 0; kt + 1 < n_kt_slice; ++kt) {
            const uint32_t* tpn = tile_ptr + kt_stride_u32;
            const uint32_t n0 = ld_weight<NT>(tpn + m6.idx0);
            const uint32_t n1 = ld_weight<NT>(tpn + m6.idx1);
            const uint32_t n2 = ld_weight<NT>(tpn + m6.idx2);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt);
            c0 = n0; c1 = n1; c2 = n2;
            tile_ptr = tpn;
        }
        uint32_t a0, a1, a2, a3;
        dq8_mul1_6bit_from_regs(c0, c1, c2, m6, a0, a1, a2, a3);
        step_wmma(a0, a1, a2, a3, n_kt_slice - 1);
    } else if constexpr (K_BITS == 5 || K_BITS == 8) {
#if EXL3_DEC_HAS_RAW_BUF
        const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
        const uint32_t voff_b = (K_BITS == 5)
            ? ((static_cast<uint32_t>(lane_id) + (static_cast<uint32_t>(lane_id) >> 2)) << 2)
            : (static_cast<uint32_t>(lane_id) << 3);
        const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
        uint32_t soff = 0u;
        auto load_next = [&]() -> uint2 {
            soff += step_b;
            return exl3_dec_buf_load_u2<NT>(rsrc, voff_b, soff);
        };
        uint2 c = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, 0u);
#else
        exl3_dec_sgpr_u32 tpg = exl3_dec_to_sgpr_u32(tile_ptr);
        auto load_next = [&]() -> uint2 {
            tpg += kt_stride_u32;
            if constexpr (K_BITS == 5) return exl3_dec5_load_u2<NT>(tpg, lane_id);
            else                       return exl3_dec8_load_u2<NT>(tpg, lane_id);
        };
        uint2 c = (K_BITS == 5) ? exl3_dec5_load_u2<NT>(tpg, lane_id) : exl3_dec8_load_u2<NT>(tpg, lane_id);
#endif
        auto dec_u2 = [&](uint2 v, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
            if constexpr (K_BITS == 5) exl3_dec5_decode_u2(v, lane_id, m5, a0, a1, a2, a3);
            else                       exl3_dec8_decode_u2(v, lane_id, a0, a1, a2, a3);
        };
        int kt = 0;
        for (; kt + 2 < n_kt_slice; kt += 2) {
            const uint2 nxt = load_next();
            uint32_t a0, a1, a2, a3;
            dec_u2(c, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt);
            c = load_next();
            dec_u2(nxt, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt + 1);
        }
        if (kt + 1 < n_kt_slice) {
            const uint2 nxt = load_next();
            uint32_t a0, a1, a2, a3;
            dec_u2(c, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt);
            dec_u2(nxt, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt + 1);
        } else {
            uint32_t a0, a1, a2, a3;
            dec_u2(c, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt);
        }
    } else if constexpr (K_BITS == 4) {
        const uint32_t* tp_lane = tile_ptr + lane_id;
        uint32_t p_lo = ld_weight<NT>(tp_lane);
        int kt = 0;
#if defined(NEFON_HIP_WMMA_GFX11)
        const int l16 = lane_id & 15;
        for (; kt + 3 < n_kt_slice; kt += 4) {
            const uint32_t p_1 = ld_weight<NT>(tp_lane + 1 * kt_stride_u32);
            const uint32_t p_2 = ld_weight<NT>(tp_lane + 2 * kt_stride_u32);
            const uint32_t p_3 = ld_weight<NT>(tp_lane + 3 * kt_stride_u32);
            const uint32_t p_4 = (kt + 4 < n_kt_slice) ? ld_weight<NT>(tp_lane + 4 * kt_stride_u32) : 0u;
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3, e0, e1, e2, e3, f0, f1, f2, f3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            dq8_mul1_4bit_reg_mma_a(p_1,  lane_id, c0, c1, c2, c3);
            dq8_mul1_4bit_reg_mma_a(p_2,  lane_id, e0, e1, e2, e3);
            dq8_mul1_4bit_reg_mma_a(p_3,  lane_id, f0, f1, f2, f3);
            mma_a_to_wmma_hv_lds_store(a0, a1, a2, a3, lane_id, s_w_warp[0]);
            mma_a_to_wmma_hv_lds_store(c0, c1, c2, c3, lane_id, s_w_warp[1]);
            mma_a_to_wmma_hv_lds_store(e0, e1, e2, e3, lane_id, s_w_warp[2]);
            mma_a_to_wmma_hv_lds_store(f0, f1, f2, f3, lane_id, s_w_warp[3]);
            const wmma_hv_t b0 = valid_w ? ld_wmma_hv(x_wptr,      whi) : zero_hv;
            const wmma_hv_t b1 = valid_w ? ld_wmma_hv(x_wptr + 16, whi) : zero_hv;
            const wmma_hv_t b2 = valid_w ? ld_wmma_hv(x_wptr + 32, whi) : zero_hv;
            const wmma_hv_t b3 = valid_w ? ld_wmma_hv(x_wptr + 48, whi) : zero_hv;
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            wacc = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w_warp[0][l16][0], whi), b0, wacc);
            wacc = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w_warp[1][l16][0], whi), b1, wacc);
            wacc = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w_warp[2][l16][0], whi), b2, wacc);
            wacc = wmma_f16_f32_16x16x16(ld_wmma_hv(&s_w_warp[3][l16][0], whi), b3, wacc);
            tp_lane += 4 * kt_stride_u32;
            x_wptr  += 64;
            p_lo     = p_4;
        }
#endif
        for (; kt + 1 < n_kt_slice; ++kt) {
            tp_lane += kt_stride_u32;
            const uint32_t p_next = ld_weight<NT>(tp_lane);
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt);
            p_lo = p_next;
        }
        if (kt < n_kt_slice) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_4bit_reg_mma_a(p_lo, lane_id, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt);
        }
    } else {
        for (int kt = 0; kt < n_kt_slice; ++kt) {
            uint32_t a0, a1, a2, a3;
            dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            step_wmma(a0, a1, a2, a3, kt);
            tile_ptr += kt_stride_u32;
        }
    }
}
#endif
};

// ============================================================================
// Wave-81 OPT-1: M=2..4 4-tile b4 s_clause 0x3 + 4-deep b5/b8 u2_double_pp +
//                8-warp (m, k_half) parallel split-K epilogue (opt-in env = 0)
// ============================================================================
struct Exl3HipLoopsOpt1 {

template <int K_BITS, bool NT, typename ConsumeFn>
static __device__ __forceinline__ void exl3_hip_run_u2_double_pp(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Exl3HipPrefetch0<K_BITS>& p0,
    ConsumeFn&& consume_step
) {
    static_assert(K_BITS == 5 || K_BITS == 8, "exl3_hip_run_u2_double_pp expects K_BITS 5 or 8");
#if EXL3_DEC_HAS_RAW_BUF
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
    const uint32_t voff_b = (K_BITS == 5)
        ? ((static_cast<uint32_t>(lane_id) + (static_cast<uint32_t>(lane_id) >> 2)) << 2)
        : (static_cast<uint32_t>(lane_id) << 3);
    const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    uint32_t soff = 0u;
    auto load_burst3 = [&](uint2& v1, uint2& v2, uint2& v3) __attribute__((always_inline)) {
        const uint32_t s1 = soff + step_b;
        const uint32_t s2 = s1 + step_b;
        const uint32_t s3 = s2 + step_b;
        soff = s3;
        __builtin_amdgcn_sched_barrier(0);
        v1 = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, s1);
        v2 = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, s2);
        v3 = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, s3);
        __builtin_amdgcn_sched_barrier(0);
    };
    auto load_burst4 = [&](uint2& v0, uint2& v1, uint2& v2, uint2& v3) __attribute__((always_inline)) {
        const uint32_t s0 = soff + step_b;
        const uint32_t s1 = s0 + step_b;
        const uint32_t s2 = s1 + step_b;
        const uint32_t s3 = s2 + step_b;
        soff = s3;
        __builtin_amdgcn_sched_barrier(0);
        v0 = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, s0);
        v1 = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, s1);
        v2 = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, s2);
        v3 = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, s3);
        __builtin_amdgcn_sched_barrier(0);
    };
    auto load_next = [&]() __attribute__((always_inline)) -> uint2 {
        soff += step_b;
        return exl3_dec_buf_load_u2<NT>(rsrc, voff_b, soff);
    };
#else
    exl3_dec_sgpr_u32 tpg = exl3_dec_to_sgpr_u32(tile_ptr);
    auto load_next = [&]() -> uint2 {
        tpg += kt_stride_u32;
        if constexpr (K_BITS == 5) return exl3_dec5_load_u2<NT>(tpg, lane_id);
        else                       return exl3_dec8_load_u2<NT>(tpg, lane_id);
    };
    auto load_burst3 = [&](uint2& v1, uint2& v2, uint2& v3) { v1 = load_next(); v2 = load_next(); v3 = load_next(); };
    auto load_burst4 = [&](uint2& v0, uint2& v1, uint2& v2, uint2& v3) { v0 = load_next(); v1 = load_next(); v2 = load_next(); v3 = load_next(); };
#endif
    auto dec_and_step = [&](uint2 v) __attribute__((always_inline)) {
        uint32_t a0, a1, a2, a3;
        if constexpr (K_BITS == 5) exl3_dec5_decode_u2(v, lane_id, m5, a0, a1, a2, a3);
        else                       exl3_dec8_decode_u2(v, lane_id, a0, a1, a2, a3);
        consume_step(a0, a1, a2, a3);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    };

    uint2 a0 = make_uint2(p0.w0, p0.w1);
    const int n_kt = k_end - k_start;
    if (n_kt >= 4) {
        uint2 a1, a2, a3;
        load_burst3(a1, a2, a3);
        int kt = k_start;
        for (; kt + 11 < k_end; kt += 8) {
            uint2 b0, b1, b2, b3;
            load_burst4(b0, b1, b2, b3);
            dec_and_step(a0); dec_and_step(a1); dec_and_step(a2); dec_and_step(a3);
            load_burst4(a0, a1, a2, a3);
            dec_and_step(b0); dec_and_step(b1); dec_and_step(b2); dec_and_step(b3);
        }
        if (kt + 7 < k_end) {
            uint2 b0, b1, b2, b3;
            load_burst4(b0, b1, b2, b3);
#if defined(__HIP_DEVICE_COMPILE__)
            asm("" : "+v"(a0.x), "+v"(a0.y)); dec_and_step(a0);
            asm("" : "+v"(a1.x), "+v"(a1.y)); dec_and_step(a1);
            asm("" : "+v"(a2.x), "+v"(a2.y)); dec_and_step(a2);
            asm("" : "+v"(a3.x), "+v"(a3.y)); dec_and_step(a3);
#else
            dec_and_step(a0); dec_and_step(a1); dec_and_step(a2); dec_and_step(a3);
#endif
            dec_and_step(b0); dec_and_step(b1); dec_and_step(b2); dec_and_step(b3);
            kt += 8;
        } else {
            dec_and_step(a0); dec_and_step(a1); dec_and_step(a2); dec_and_step(a3);
            kt += 4;
        }
        #pragma unroll 1
        for (int r = kt; r < k_end; ++r) {
            dec_and_step(load_next());
        }
    } else {
        dec_and_step(a0);
        #pragma unroll 1
        for (int r = k_start + 1; r < k_end; ++r) {
            dec_and_step(load_next());
        }
    }
}

template <bool NT, int BATCH_TILES, typename ConsumeFn>
static __device__ __forceinline__ void exl3_hip_run_k4_pp(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    int k_start,
    int k_end,
    int lane_id,
    const Exl3HipPrefetch0<4>& p0,
    ConsumeFn&& consume_step
) {
#if EXL3_DEC_HAS_RAW_BUF
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
    const uint32_t voff_b = static_cast<uint32_t>(lane_id) << 2;
    const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    uint32_t soff = 0u;
    auto load_burst3_4 = [&](uint32_t& v1, uint32_t& v2, uint32_t& v3) __attribute__((always_inline)) {
        const uint32_t s1 = soff + step_b;
        const uint32_t s2 = s1 + step_b;
        const uint32_t s3 = s2 + step_b;
        soff = s3;
        __builtin_amdgcn_sched_barrier(0);
        v1 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s1);
        v2 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s2);
        v3 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s3);
        __builtin_amdgcn_sched_barrier(0);
    };
    auto load_burst4_4 = [&](uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3) __attribute__((always_inline)) {
        const uint32_t s0 = soff + step_b;
        const uint32_t s1 = s0 + step_b;
        const uint32_t s2 = s1 + step_b;
        const uint32_t s3 = s2 + step_b;
        soff = s3;
        __builtin_amdgcn_sched_barrier(0);
        v0 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s0);
        v1 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s1);
        v2 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s2);
        v3 = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s3);
        __builtin_amdgcn_sched_barrier(0);
    };
    auto load_next4 = [&]() __attribute__((always_inline)) -> uint32_t {
        soff += step_b;
        return exl3_dec_buf_load_u32<NT>(rsrc, voff_b, soff);
    };
#else
    exl3_dec_sgpr_u32 tpg = exl3_dec_to_sgpr_u32(tile_ptr);
    const uint32_t lane_off = static_cast<uint32_t>(lane_id);
    auto load_next4 = [&]() -> uint32_t {
        tpg += kt_stride_u32;
        return ld_weight<NT>(tpg + lane_off);
    };
    auto load_burst3_4 = [&](uint32_t& v1, uint32_t& v2, uint32_t& v3) { v1 = load_next4(); v2 = load_next4(); v3 = load_next4(); };
    auto load_burst4_4 = [&](uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3) { v0 = load_next4(); v1 = load_next4(); v2 = load_next4(); v3 = load_next4(); };
#endif
    auto dec_and_step = [&](uint32_t w) __attribute__((always_inline)) {
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(w, lane_id, a0, a1, a2, a3);
        consume_step(a0, a1, a2, a3);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    };
    const int n_kt = k_end - k_start;
    if constexpr (BATCH_TILES == 4) {
        if (n_kt >= 4) {
            uint32_t w0 = p0.w0, w1, w2, w3;
            load_burst3_4(w1, w2, w3);
            int kt = k_start;
            for (; kt + 11 < k_end; kt += 8) {
                uint32_t v0, v1, v2, v3;
                load_burst4_4(v0, v1, v2, v3);
                dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
                load_burst4_4(w0, w1, w2, w3);
                dec_and_step(v0); dec_and_step(v1); dec_and_step(v2); dec_and_step(v3);
            }
            if (kt + 7 < k_end) {
                uint32_t v0, v1, v2, v3;
                load_burst4_4(v0, v1, v2, v3);
#if defined(__HIP_DEVICE_COMPILE__)
                asm("" : "+v"(w0)); dec_and_step(w0);
                asm("" : "+v"(w1)); dec_and_step(w1);
                asm("" : "+v"(w2)); dec_and_step(w2);
                asm("" : "+v"(w3)); dec_and_step(w3);
#else
                dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
#endif
                dec_and_step(v0); dec_and_step(v1); dec_and_step(v2); dec_and_step(v3);
                kt += 8;
            } else {
                dec_and_step(w0); dec_and_step(w1); dec_and_step(w2); dec_and_step(w3);
                kt += 4;
            }
            #pragma unroll 1
            for (int r = kt; r < k_end; ++r) {
                dec_and_step(load_next4());
            }
        } else {
            dec_and_step(p0.w0);
            #pragma unroll 1
            for (int r = k_start + 1; r < k_end; ++r) {
                dec_and_step(load_next4());
            }
        }
        return;
    }
    if (n_kt >= 4) {
        uint32_t w0 = p0.w0, w1 = load_next4();
        int kt = k_start;
        for (; kt + 5 < k_end; kt += 4) {
            const uint32_t v0 = load_next4(), v1 = load_next4();
            dec_and_step(w0); dec_and_step(w1);
            w0 = load_next4(); w1 = load_next4();
            dec_and_step(v0); dec_and_step(v1);
        }
        if (kt + 3 < k_end) {
            const uint32_t v0 = load_next4(), v1 = load_next4();
            dec_and_step(w0); dec_and_step(w1);
            w0 = v0; w1 = v1;
            kt += 2;
        }
        dec_and_step(w0); dec_and_step(w1);
        #pragma unroll 1
        for (int r = kt + 2; r < k_end; ++r) dec_and_step(load_next4());
    } else {
        dec_and_step(p0.w0);
        #pragma unroll 1
        for (int r = k_start + 1; r < k_end; ++r) dec_and_step(load_next4());
    }
}

template <int K_BITS, bool NT, bool LDS_X, int M_CAP>
static __device__ __forceinline__ void exl3_hip_dot2_mcap_loop_pre(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    const uint32_t* __restrict__ x_base_u32,
    size_t x_row_stride_u32,
    int M,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Exl3HipPrefetch0<K_BITS>& p0,
    float d0[M_CAP],
    float d2[M_CAP]
) {
    static_assert(M_CAP >= 2 && M_CAP <= 6, "Exl3HipLoopsOpt1 expects M_CAP in {2,3,4,5,6}");
    if (k_start >= k_end) return;
    const uint32_t* x_cur = x_base_u32;
    const uint32_t row_stride_u32 = static_cast<uint32_t>(x_row_stride_u32);
    uint32_t row_off[M_CAP];
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        row_off[r] = (r < M) ? (static_cast<uint32_t>(r) * row_stride_u32) : 0u;
    }

    auto acc_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) __attribute__((always_inline)) {
        uint32_t b0[M_CAP], b1[M_CAP];
        #pragma unroll
        for (int r = 0; r < M_CAP; ++r) {
            const uint32_t* xr = x_cur + row_off[r];
            b0[r] = LDS_X ? xr[0] : __ldg(xr);
            b1[r] = LDS_X ? xr[4] : __ldg(xr + 4);
        }
        x_cur += 8;
        #pragma unroll
        for (int r = 0; r < M_CAP; ++r) {
            d0[r] = dot2_f16_acc(a0, b0[r], dot2_f16_acc(a2, b1[r], d0[r]));
            d2[r] = dot2_f16_acc(a1, b0[r], dot2_f16_acc(a3, b1[r], d2[r]));
        }
    };

    if constexpr (K_BITS == 5 || K_BITS == 8) {
        exl3_hip_run_u2_double_pp<K_BITS, NT>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, m5, p0, acc_tile);
    } else if constexpr (K_BITS == 4) {
        exl3_hip_run_k4_pp<NT, 4>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, p0, acc_tile);
    }
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        if (r < M) {
            d0[r] += __shfl_xor(d0[r], 1, 32); d0[r] += __shfl_xor(d0[r], 2, 32);
            d2[r] += __shfl_xor(d2[r], 1, 32); d2[r] += __shfl_xor(d2[r], 2, 32);
        }
    }
}

}; // struct Exl3HipLoopsOpt1

// ============================================================================
// Wave-85 T4: Bit-exact 0-ULP clamped-soffset raw_buffer_load ring (no sched_barrier
//             between tiles, no extra s_barrier, no s_x epilogue round-trip) +
//             2-quad software-pipelined raw_buffer_load_b128 split-K epilogue.
// Fixes all 4 regressions of OPT-1 (ab04_splitk_opt1 +0.26 ms Base / +0.32 ms V4):
//   - No per-tile sched_barrier(0) (keeps cross-tile ds_load & VALU overlap; lk0 8->1..2)
//   - No extra s_barrier / s_x LDS round-trip in epilogue (bar 4->3)
//   - No re-associated k_mid reduction tree (0-ULP bit-exact with baseline OPT1=false)
//   - ~20-26% SMALLER than baseline and ~53-56% SMALLER than OPT-1 (~5.4-6.5 KiB slim!)
// ============================================================================
struct Exl3HipLoopsW85 {

template <int K_BITS, bool NT, int DEPTH, bool PAIR_REFILL, typename ConsumeFn>
static __device__ __forceinline__ void exl3_hip_run_k4_ring(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    int k_start,
    int k_end,
    int lane_id,
    const Exl3HipPrefetch0<K_BITS>& p0,
    ConsumeFn&& consume_step
) {
    static_assert(K_BITS == 4 && (DEPTH == 3 || DEPTH == 4), "k4 ring supports DEPTH 3 or 4");
    const int n_kt = k_end - k_start;
    if (n_kt <= 0) return;
#if EXL3_DEC_HAS_RAW_BUF && defined(__HIP_DEVICE_COMPILE__)
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
    const uint32_t voff_b = static_cast<uint32_t>(lane_id) << 2;
    const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    const uint32_t bperm_prev = static_cast<uint32_t>(((lane_id + 31) & 31) << 2);
    const uint32_t last_soff = static_cast<uint32_t>(n_kt - 1) * step_b;
    auto next_soff = [&](uint32_t& soff) __attribute__((always_inline)) -> uint32_t {
        const uint32_t cur = (soff < last_soff) ? soff : last_soff;
        soff = (soff < last_soff) ? (soff + step_b) : last_soff;
        return cur;
    };
    auto dec4_pair = [&](uint32_t b, uint32_t a) __attribute__((always_inline)) {
        uint32_t s;
        HF_FSHF_IMM(s, b, a, 20);
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
        half2 f00 = decode_mul1_2_u16_hi<false, false>(s >> 8, s >> 4);
        half2 f01 = decode_mul1_2_u16_hi<false, true>(s, b);
        half2 f10 = decode_mul1_2_u16_hi<false, false>(b >> 12, b >> 8);
        half2 f11 = decode_mul1_2_u16_hi<false, false>(b >> 4, b);
#else
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_reg_mma_a(b, lane_id, a0, a1, a2, a3);
        consume_step(a0, a1, a2, a3);
        return;
#endif
        consume_step(
            *reinterpret_cast<const uint32_t*>(&f00),
            *reinterpret_cast<const uint32_t*>(&f10),
            *reinterpret_cast<const uint32_t*>(&f01),
            *reinterpret_cast<const uint32_t*>(&f11));
    };
    auto dec4 = [&](uint32_t b) __attribute__((always_inline)) {
        dec4_pair(b, __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_prev), static_cast<int>(b)));
    };
    if (n_kt >= DEPTH) {
        uint32_t w[DEPTH];
        w[0] = p0.w0;
        #pragma unroll
        for (int i = 1; i < DEPTH; ++i) {
            w[i] = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, step_b * static_cast<uint32_t>(i));
        }
        uint32_t soff = step_b * static_cast<uint32_t>(DEPTH);
        int kt = 0;
        #pragma unroll 1
        for (; kt + DEPTH < n_kt; kt += DEPTH) {
            if constexpr (PAIR_REFILL && DEPTH == 4) {
                const uint32_t o0 = w[0], o1 = w[1];
                const uint32_t a0 = __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_prev), static_cast<int>(o0));
                const uint32_t a1 = __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_prev), static_cast<int>(o1));
                const uint32_t s0 = next_soff(soff), s1 = next_soff(soff);
                w[0] = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s0);
                w[1] = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s1);
                dec4_pair(o0, a0);
                dec4_pair(o1, a1);

                const uint32_t o2 = w[2], o3 = w[3];
                const uint32_t a2 = __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_prev), static_cast<int>(o2));
                const uint32_t a3 = __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_prev), static_cast<int>(o3));
                const uint32_t s2 = next_soff(soff), s3 = next_soff(soff);
                w[2] = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s2);
                w[3] = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, s3);
                dec4_pair(o2, a2);
                dec4_pair(o3, a3);
            } else {
                #pragma unroll
                for (int i = 0; i < DEPTH; ++i) {
                    const uint32_t old = w[i];
                    const uint32_t a = __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_prev), static_cast<int>(old));
                    w[i] = exl3_dec_buf_load_u32<NT>(rsrc, voff_b, next_soff(soff));
                    dec4_pair(old, a);
                }
            }
        }
        const int rem = n_kt - kt;
        #pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            dec4(w[0]);
            #pragma unroll
            for (int i = 0; i + 1 < DEPTH; ++i) w[i] = w[i + 1];
        }
    } else {
        uint32_t w0 = p0.w0;
        uint32_t soff = step_b;
        #pragma unroll 1
        for (int t = 0; t < n_kt; ++t) {
            const uint32_t nxt = (t + 1 < n_kt) ? exl3_dec_buf_load_u32<NT>(rsrc, voff_b, soff) : 0u;
            soff += step_b;
            dec4(w0);
            w0 = nxt;
        }
    }
#else
    Exl3HipLoops::exl3_hip_run_k4_pp<NT, 2>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, p0, consume_step);
#endif
}

template <int K_BITS, bool NT, int DEPTH, typename ConsumeFn>
static __device__ __forceinline__ void exl3_hip_run_u2_ring(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Exl3HipPrefetch0<K_BITS>& p0,
    ConsumeFn&& consume_step
) {
    static_assert((K_BITS == 5 || K_BITS == 8) && (DEPTH == 3 || DEPTH == 4), "u2 ring supports K_BITS 5/8, DEPTH 3/4");
    const int n_kt = k_end - k_start;
    if (n_kt <= 0) return;
#if EXL3_DEC_HAS_RAW_BUF && defined(__HIP_DEVICE_COMPILE__)
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(tile_ptr);
    const uint32_t voff_b = (K_BITS == 5)
        ? ((static_cast<uint32_t>(lane_id) + (static_cast<uint32_t>(lane_id) >> 2)) << 2)
        : (static_cast<uint32_t>(lane_id) << 3);
    const uint32_t step_b = static_cast<uint32_t>(kt_stride_u32 * sizeof(uint32_t));
    const uint32_t bperm_prev = static_cast<uint32_t>(((lane_id + 31) & 31) << 2);
    const uint32_t last_soff = static_cast<uint32_t>(n_kt - 1) * step_b;
    auto next_soff = [&](uint32_t& soff) __attribute__((always_inline)) -> uint32_t {
        const uint32_t cur = (soff < last_soff) ? soff : last_soff;
        soff = (soff < last_soff) ? (soff + step_b) : last_soff;
        return cur;
    };
    auto get_u0 = [&](uint2 v) __attribute__((always_inline)) -> uint32_t {
        const uint32_t send = (K_BITS == 5) ? (((lane_id & 3) == 3) ? v.y : v.x) : v.y;
        return __builtin_amdgcn_ds_bpermute(static_cast<int>(bperm_prev), static_cast<int>(send));
    };
    auto decode_u0 = [&](uint2 v, uint32_t u0, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) __attribute__((always_inline)) {
        if constexpr (K_BITS == 5) {
            const bool lo_half = ((lane_id & 2) == 0);
            dq8_mul1_5bit_from_regs(lo_half ? u0 : v.x, lo_half ? v.x : v.y, v.x, v.y, m5, a0, a1, a2, a3);
        } else {
#if NEFON_EXL3_OPUS_BIASFREE_GFX11
            const half2 f00 = decode_mul1_2_u16_hi<false, true>(__funnelshift_r(v.x, u0, 24u), v.x);
            const half2 f01 = decode_mul1_2_u16_hi<false, false>(v.x >> 8, v.x);
            const half2 f10 = decode_mul1_2_u16_hi<false, true>(__funnelshift_r(v.y, v.x, 24u), v.y);
            const half2 f11 = decode_mul1_2_u16_hi<false, false>(v.y >> 8, v.y);
            a0 = *reinterpret_cast<const uint32_t*>(&f00);
            a1 = *reinterpret_cast<const uint32_t*>(&f10);
            a2 = *reinterpret_cast<const uint32_t*>(&f01);
            a3 = *reinterpret_cast<const uint32_t*>(&f11);
#else
            exl3_dec8_decode_u2(v, lane_id, a0, a1, a2, a3);
#endif
        }
    };
    if (n_kt >= DEPTH) {
        uint2 w[DEPTH];
        w[0] = make_uint2(p0.w0, p0.w1);
        #pragma unroll
        for (int i = 1; i < DEPTH; ++i) {
            w[i] = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, step_b * static_cast<uint32_t>(i));
        }
        uint32_t soff = step_b * static_cast<uint32_t>(DEPTH);
        int kt = 0;
        #pragma unroll 1
        for (; kt + DEPTH < n_kt; kt += DEPTH) {
            // Decode w[i] into a0..a3 BEFORE refilling w[i] in-place so the loop-phi
            // register pair dies prior to buffer_load_b64 (0 latch v_mov copies, 0 vmcnt(0)!).
            #pragma unroll
            for (int i = 0; i < DEPTH; ++i) {
                const uint32_t u0 = get_u0(w[i]);
                uint32_t a0, a1, a2, a3;
                decode_u0(w[i], u0, a0, a1, a2, a3);
                w[i] = exl3_dec_buf_load_u2<NT>(rsrc, voff_b, next_soff(soff));
                consume_step(a0, a1, a2, a3);
            }
        }
        const int rem = n_kt - kt;
        #pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            uint32_t a0, a1, a2, a3;
            decode_u0(w[0], get_u0(w[0]), a0, a1, a2, a3);
            consume_step(a0, a1, a2, a3);
            #pragma unroll
            for (int i = 0; i + 1 < DEPTH; ++i) w[i] = w[i + 1];
        }
    } else {
        uint2 w0 = make_uint2(p0.w0, p0.w1);
        uint32_t soff = step_b;
        #pragma unroll 1
        for (int t = 0; t < n_kt; ++t) {
            const uint2 nxt = (t + 1 < n_kt) ? exl3_dec_buf_load_u2<NT>(rsrc, voff_b, soff) : make_uint2(0u, 0u);
            soff += step_b;
            uint32_t a0, a1, a2, a3;
            decode_u0(w0, get_u0(w0), a0, a1, a2, a3);
            consume_step(a0, a1, a2, a3);
            w0 = nxt;
        }
    }
#else
    Exl3HipLoops::exl3_hip_run_u2_pp<K_BITS, NT, true>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, m5, p0, consume_step);
#endif
}

template <int K_BITS, bool NT, bool LDS_X, int M_CAP>
static __device__ __forceinline__ void exl3_hip_dot2_mcap_loop_pre(
    const uint32_t* __restrict__ tile_ptr,
    size_t kt_stride_u32,
    const uint32_t* __restrict__ x_base_u32,
    size_t x_row_stride_u32,
    int M,
    int k_start,
    int k_end,
    int lane_id,
    const Dq5LaneMeta& m5,
    const Exl3HipPrefetch0<K_BITS>& p0,
    float d0[M_CAP],
    float d2[M_CAP]
) {
    static_assert(M_CAP >= 2 && M_CAP <= 6, "Exl3HipLoopsW85 expects M_CAP in {2,3,4,5,6}");
    if (k_start >= k_end) return;
    const uint32_t* x_cur = x_base_u32;
    const uint32_t row_stride_u32 = static_cast<uint32_t>(x_row_stride_u32);
    uint32_t row_off[M_CAP];
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        row_off[r] = (r < M) ? (static_cast<uint32_t>(r) * row_stride_u32) : 0u;
    }

    auto acc_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) __attribute__((always_inline)) {
        if constexpr (M_CAP <= 4) {
            uint32_t b0[M_CAP], b1[M_CAP];
            #pragma unroll
            for (int r = 0; r < M_CAP; ++r) {
                const uint32_t* xr = x_cur + row_off[r];
                b0[r] = LDS_X ? xr[0] : __ldg(xr);
                b1[r] = LDS_X ? xr[4] : __ldg(xr + 4);
            }
            x_cur += 8;
            #pragma unroll
            for (int r = 0; r < M_CAP; ++r) {
                d0[r] = dot2_f16_acc(a0, b0[r], dot2_f16_acc(a2, b1[r], d0[r]));
                d2[r] = dot2_f16_acc(a1, b0[r], dot2_f16_acc(a3, b1[r], d2[r]));
            }
        } else {
            #pragma unroll
            for (int r0 = 0; r0 < M_CAP; r0 += 4) {
                uint32_t b0[4], b1[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (r0 + i < M_CAP) {
                        const uint32_t* xr = x_cur + row_off[r0 + i];
                        b0[i] = LDS_X ? xr[0] : __ldg(xr);
                        b1[i] = LDS_X ? xr[4] : __ldg(xr + 4);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (r0 + i < M_CAP) {
                        d0[r0 + i] = dot2_f16_acc(a0, b0[i], dot2_f16_acc(a2, b1[i], d0[r0 + i]));
                        d2[r0 + i] = dot2_f16_acc(a1, b0[i], dot2_f16_acc(a3, b1[i], d2[r0 + i]));
                    }
                }
            }
            x_cur += 8;
        }
    };

    if constexpr (K_BITS == 4) {
        constexpr int D4 = (M_CAP <= 4) ? 4 : 3;
        constexpr bool P4 = (M_CAP <= 4);
        exl3_hip_run_k4_ring<4, NT, D4, P4>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, p0, acc_tile);
    } else if constexpr (K_BITS == 5) {
        constexpr int D5 = (M_CAP <= 4) ? 4 : 3;
        exl3_hip_run_u2_ring<5, NT, D5>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, m5, p0, acc_tile);
    } else if constexpr (K_BITS == 8) {
        constexpr int D8 = (M_CAP <= 3) ? 4 : 3;
        exl3_hip_run_u2_ring<8, NT, D8>(tile_ptr, kt_stride_u32, k_start, k_end, lane_id, m5, p0, acc_tile);
    }
    #pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
        if (r < M) {
            d0[r] += __shfl_xor(d0[r], 1, 32); d0[r] += __shfl_xor(d0[r], 2, 32);
            d2[r] += __shfl_xor(d2[r], 1, 32); d2[r] += __shfl_xor(d2[r], 2, 32);
        }
    }
}

}; // struct Exl3HipLoopsW85

// 0-ULP bit-exact 2-quad pipelined raw_buffer_load_b128 split-K partial reducer
// (identical FP32 tree `(p0+p1)+(p2+p3)` and optional InOrder sequential accumulation).
template <bool ALLOW_IN_ORDER>
static __device__ __forceinline__ void exl3_accum_partials_pipe_f4(
    const float* __restrict__ pp_row_base,
    uint32_t lane_off_b,
    size_t ks_stride,
    int k_grid,
    bool in_order,
    float& v0, float& v1, float& v2, float& v3
) {
#if EXL3_DEC_HAS_RAW_BUF_F4 && defined(__HIP_DEVICE_COMPILE__)
    const exl3_dec_buf_rsrc_t prsrc = exl3_dec_make_rsrc(reinterpret_cast<const uint32_t*>(pp_row_base));
    const uint32_t step_b = static_cast<uint32_t>(ks_stride * sizeof(float));
    uint32_t soff = 0u;
    auto ld_q = [&](float4& q0, float4& q1, float4& q2, float4& q3) __attribute__((always_inline)) {
        const uint32_t s0 = soff;
        const uint32_t s1 = s0 + step_b;
        const uint32_t s2 = s1 + step_b;
        const uint32_t s3 = s2 + step_b;
        soff = s3 + step_b;
        q0 = exl3_dec_buf_load_f4(prsrc, lane_off_b, s0);
        q1 = exl3_dec_buf_load_f4(prsrc, lane_off_b, s1);
        q2 = exl3_dec_buf_load_f4(prsrc, lane_off_b, s2);
        q3 = exl3_dec_buf_load_f4(prsrc, lane_off_b, s3);
    };
    auto acc_q = [&](const float4& p0v, const float4& p1v, const float4& p2v, const float4& p3v) __attribute__((always_inline)) {
        if constexpr (ALLOW_IN_ORDER) {
            if (in_order) {
                v0 += p0v.x; v0 += p1v.x; v0 += p2v.x; v0 += p3v.x;
                v1 += p0v.y; v1 += p1v.y; v1 += p2v.y; v1 += p3v.y;
                v2 += p0v.z; v2 += p1v.z; v2 += p2v.z; v2 += p3v.z;
                v3 += p0v.w; v3 += p1v.w; v3 += p2v.w; v3 += p3v.w;
                return;
            }
        }
        v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
        v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
        v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
        v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
    };
    int k = 0;
    if (k_grid >= 8) {
        float4 c0, c1, c2, c3;
        ld_q(c0, c1, c2, c3);
        #pragma unroll 1
        for (; k + 7 < k_grid; k += 4) {
            float4 n0, n1, n2, n3;
            ld_q(n0, n1, n2, n3);
            acc_q(c0, c1, c2, c3);
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        acc_q(c0, c1, c2, c3);
        k += 4;
    } else if (k_grid >= 4) {
        float4 c0, c1, c2, c3;
        ld_q(c0, c1, c2, c3);
        acc_q(c0, c1, c2, c3);
        k = 4;
    }
    #pragma unroll 1
    for (; k < k_grid; ++k) {
        const float4 pv = exl3_dec_buf_load_f4(prsrc, lane_off_b, soff);
        soff += step_b;
        v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
    }
#else
    const float* pp = pp_row_base + (lane_off_b >> 2);
    int k = 0;
    for (; k + 3 < k_grid; k += 4) {
        const float4 p0v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 0) * ks_stride);
        const float4 p1v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 1) * ks_stride);
        const float4 p2v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 2) * ks_stride);
        const float4 p3v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 3) * ks_stride);
        if constexpr (ALLOW_IN_ORDER) {
            if (in_order) {
                v0 += p0v.x; v0 += p1v.x; v0 += p2v.x; v0 += p3v.x;
                v1 += p0v.y; v1 += p1v.y; v1 += p2v.y; v1 += p3v.y;
                v2 += p0v.z; v2 += p1v.z; v2 += p2v.z; v2 += p3v.z;
                v3 += p0v.w; v3 += p1v.w; v3 += p2v.w; v3 += p3v.w;
                continue;
            }
        }
        v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
        v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
        v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
        v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
    }
    for (; k < k_grid; ++k) {
        const float4 pv = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k) * ks_stride);
        v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
    }
#endif
}

template <bool ALLOW_IN_ORDER>
static __device__ __forceinline__ void exl3_accum_partials_range(
    const float* __restrict__ pp_row_base,
    uint32_t lane_off_b,
    size_t ks_stride,
    int ks_lo,
    int ks_hi,
    bool in_order,
    float& v0, float& v1, float& v2, float& v3
) {
    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#if EXL3_DEC_HAS_RAW_BUF_F4
    const exl3_dec_buf_rsrc_t rsrc = exl3_dec_make_rsrc(reinterpret_cast<const uint32_t*>(pp_row_base));
    const uint32_t step_b = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ks_stride * sizeof(float)));
    uint32_t soff = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ks_lo)) * step_b;
    auto load_f4 = [&](uint32_t s_off) __attribute__((always_inline)) -> float4 {
        return exl3_dec_buf_load_f4(rsrc, lane_off_b, s_off);
    };
#else
    const float* p_cur = pp_row_base + static_cast<size_t>(ks_lo) * ks_stride;
#endif
    int k = ks_lo;
    for (; k + 3 < ks_hi; k += 4) {
#if EXL3_DEC_HAS_RAW_BUF_F4
        const uint32_t s0 = soff;
        const uint32_t s1 = s0 + step_b;
        const uint32_t s2 = s1 + step_b;
        const uint32_t s3 = s2 + step_b;
        soff = s3 + step_b;
        __builtin_amdgcn_sched_barrier(0);
        const float4 p0v = load_f4(s0);
        const float4 p1v = load_f4(s1);
        const float4 p2v = load_f4(s2);
        const float4 p3v = load_f4(s3);
        __builtin_amdgcn_sched_barrier(0);
#else
        const float4 p0v = exl3_ld_coh_f32x4(reinterpret_cast<const float*>(reinterpret_cast<const char*>(p_cur) + lane_off_b));
        const float4 p1v = exl3_ld_coh_f32x4(reinterpret_cast<const float*>(reinterpret_cast<const char*>(p_cur + ks_stride) + lane_off_b));
        const float4 p2v = exl3_ld_coh_f32x4(reinterpret_cast<const float*>(reinterpret_cast<const char*>(p_cur + 2 * ks_stride) + lane_off_b));
        const float4 p3v = exl3_ld_coh_f32x4(reinterpret_cast<const float*>(reinterpret_cast<const char*>(p_cur + 3 * ks_stride) + lane_off_b));
        p_cur += 4 * ks_stride;
#endif
        if constexpr (ALLOW_IN_ORDER) {
            if (in_order) {
                v0 += p0v.x; v0 += p1v.x; v0 += p2v.x; v0 += p3v.x;
                v1 += p0v.y; v1 += p1v.y; v1 += p2v.y; v1 += p3v.y;
                v2 += p0v.z; v2 += p1v.z; v2 += p2v.z; v2 += p3v.z;
                v3 += p0v.w; v3 += p1v.w; v3 += p2v.w; v3 += p3v.w;
                continue;
            }
        }
        v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
        v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
        v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
        v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
    }
    if (k + 1 < ks_hi) {
#if EXL3_DEC_HAS_RAW_BUF_F4
        const uint32_t s0 = soff;
        const uint32_t s1 = s0 + step_b;
        soff = s1 + step_b;
        __builtin_amdgcn_sched_barrier(0);
        const float4 p0v = load_f4(s0);
        const float4 p1v = load_f4(s1);
        __builtin_amdgcn_sched_barrier(0);
#else
        const float4 p0v = exl3_ld_coh_f32x4(reinterpret_cast<const float*>(reinterpret_cast<const char*>(p_cur) + lane_off_b));
        const float4 p1v = exl3_ld_coh_f32x4(reinterpret_cast<const float*>(reinterpret_cast<const char*>(p_cur + ks_stride) + lane_off_b));
        p_cur += 2 * ks_stride;
#endif
        if constexpr (ALLOW_IN_ORDER) {
            if (in_order) {
                v0 += p0v.x; v0 += p1v.x;
                v1 += p0v.y; v1 += p1v.y;
                v2 += p0v.z; v2 += p1v.z;
                v3 += p0v.w; v3 += p1v.w;
                k += 2;
            } else {
                v0 += (p0v.x + p1v.x);
                v1 += (p0v.y + p1v.y);
                v2 += (p0v.z + p1v.z);
                v3 += (p0v.w + p1v.w);
                k += 2;
            }
        } else {
            v0 += (p0v.x + p1v.x);
            v1 += (p0v.y + p1v.y);
            v2 += (p0v.z + p1v.z);
            v3 += (p0v.w + p1v.w);
            k += 2;
        }
    }
    if (k < ks_hi) {
#if EXL3_DEC_HAS_RAW_BUF_F4
        const float4 pv = load_f4(soff);
#else
        const float4 pv = exl3_ld_coh_f32x4(reinterpret_cast<const float*>(reinterpret_cast<const char*>(p_cur) + lane_off_b));
#endif
        v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
    }
}
#endif

static inline bool exl3_splitk_opt1_enabled() noexcept {
    static const bool on = []() {
        const char* s = hf::env::get("NEFON_EXL3_SPLITK_OPT1");
        if (!s || !s[0]) return false;
        return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F' ||
                 std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0);
    }();
    return on;
}

static inline bool exl3_splitk_pipe_enabled() noexcept {
    static const bool on = []() {
        const char* s = hf::env::get("NEFON_EXL3_SPLITK_PIPE");
        if (!s || !s[0]) return false;
        return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F' ||
                 std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0);
    }();
    return on;
}

static inline bool exl3_splitk_pipe_w92_enabled() noexcept {
    static const bool on = []() {
        const char* s = hf::env::get("NEFON_EXL3_SPLITK_PIPE_W92");
        if (!s || !s[0]) return false;
        return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F' ||
                 std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0);
    }();
    return on;
}

static inline size_t exl3_opt1_smem_x(int M, int slice_K, int nw_cta, bool fused_reduce, int k_grid) noexcept {
    size_t bytes = static_cast<size_t>(M) * static_cast<size_t>(slice_K) * sizeof(half);
    if (exl3_splitk_opt1_enabled() && nw_cta == 8 && fused_reduce &&
        hf::m56::exl3_opt1_m_eligible(M, hf::m56::m56_fast_path_enabled()) && k_grid >= 4) {
        const size_t min_epi = static_cast<size_t>(std::min(M, 4)) * static_cast<size_t>(512);
        if (bytes < min_epi) bytes = min_epi;
    }
    return bytes;
}

int exl3_splitk_bank_for_stream(cudaStream_t stream) noexcept;
int exl3_hip_mmode();
bool exl3_trellis_verify_dot2_m16_enabled();
int get_hip_splitk_target_ctas(int default_target, int per_cu_mult);
bool exl3_exact_mcap567_enabled();
int exl3_fused_sk_mode();
size_t exl3_splitk_lds_smem_cap(int M, bool use_hip_dot2);

void launch_exl3_linear_decode_with_partials(
    const half* x_rot,
    const Exl3Linear& w,
    float* partials_buf, // non-null if split-K allowed
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool nt = false,
    const int32_t* d_early_stop = nullptr);

void exl3_verify_prerotated_budget(
    const half* x_rot,
    void* scratch,
    size_t explicit_scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override,
    int y_row_stride,
    const int32_t* d_early_stop = nullptr);

template <typename F>
static inline void exl3_dispatch_bits_verify(int bits, F&& fn) {
    switch (bits) {
        case 1: fn.template operator()<1>(); break;
        case 2: fn.template operator()<2>(); break;
        case 3: fn.template operator()<3>(); break;
        case 4: fn.template operator()<4>(); break;
        case 5: fn.template operator()<5>(); break;
        case 6: fn.template operator()<6>(); break;
        case 8: fn.template operator()<8>(); break;
        case 15: fn.template operator()<15>(); break;
        case 25: fn.template operator()<25>(); break;
        case 35: fn.template operator()<35>(); break;
        default:
            throw std::runtime_error("exl3_dispatch_bits_verify: unsupported EXL3 bit-width code " + std::to_string(bits));
    }
}

// Wave-130A (NEFON_EXL3_DOT2_MCAP12_M9_12, default 0): exact HIP_M_CAP=12 for M in [9, 12].
// Bit-exact vs the legacy MCAP=16 (per-row accumulator chains are independent of M_CAP); with the
// flag OFF this dispatcher is byte-for-byte the W124-A2 behaviour (M > 8 -> 16).
static inline bool exl3_dot2_mcap12_enabled() noexcept {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_EXL3_DOT2_MCAP12_M9_12");
        if (!s || s[0] == '\0') return false;
        return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
    }();
    return en;
}

template <typename F>
static inline void exl3_dispatch_hip_mcap(int M, bool use_hip_dot2, F&& fn) {
    if (!use_hip_dot2) {
        fn.template operator()<0>();
#if defined(__HIP_PLATFORM_AMD__)
    } else if (M > 8) {
        if (hf::exl3_dot2_m16::select_splitk_mcap_mcap12(M, true, exl3_dot2_mcap12_enabled()) == hf::exl3_dot2_m16::kMcap12) {
            fn.template operator()<hf::exl3_dot2_m16::kMcap12>();
        } else {
            fn.template operator()<16>();
        }
#endif
    } else if (M <= 2) {
        fn.template operator()<2>();
    } else if (M == 3) {
        fn.template operator()<3>();
    } else if (M == 4) {
        fn.template operator()<4>();
    } else if (M == 5 && exl3_exact_mcap567_enabled()) {
        fn.template operator()<5>();
    } else if (M == 6 && exl3_exact_mcap567_enabled()) {
        fn.template operator()<6>();
    } else if (M == 7 && exl3_exact_mcap567_enabled()) {
        fn.template operator()<7>();
    } else {
        fn.template operator()<8>();
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
static constexpr int EXL3_MAX_DECODE_M = 16;
#else
static constexpr int EXL3_MAX_DECODE_M = 8;
#endif

static inline int exl3_b4_splitk_max_m() noexcept {
    return hf::nemochonk::w111::b4_exl3_splitk_max_m(
        EXL3_MAX_DECODE_M, hf::nemochonk::w111::b4_m16_splitk_enabled());
}

// Pick largest divisor of k_blocks (= K/128) <= max_kg that reaches target_ctas (for exact 128-aligned LDS slices!)
static inline int pick_exl3_kblk_divisor(
    int base_ctas, int k_blocks, int target_ctas, int max_kg, bool no_overshoot = false
) {
    if (base_ctas >= target_ctas || k_blocks <= 1 || max_kg <= 1) return 1;
    const int cap = std::min(k_blocks, max_kg);
    const int want = std::min(cap, (target_ctas + base_ctas - 1) / base_ctas);
    int best_ge = -1, best_le = 1;
    for (int d = 1; d <= cap; ++d) {
        if (k_blocks % d != 0) continue;
        if (d <= want) best_le = d;
        if (d >= want && best_ge < 0) best_ge = d;
    }
    if (!no_overshoot && best_ge > 0 && best_ge * 2 <= want * 3) return best_ge;
    return best_le;
}

// W64-CliffB / W111-A: For M >= 5, if k_grid leaves slice_K > smem_cap (e.g. K=8192, k_grid=2 -> 40..64 KiB,
// or M=12 Dense FFN w1 with k_grid=1 -> 72 KiB), bump k_grid to the smallest exact divisor of k_blocks
// within max_kg that fits smem_cap.
static inline int exl3_bump_kgrid_for_smem(
    int k_grid, int k_blocks, int M, int max_kg, size_t smem_cap
) {
    if (M < 5 || k_blocks <= 1) return k_grid;
    if (k_grid <= 1 && M <= 8) return k_grid;
    const int start_d = (k_grid < 1) ? 1 : k_grid;
    const int cap = std::min(k_blocks, max_kg);
    for (int d = start_d; d <= cap; ++d) {
        if (k_blocks % d != 0) continue;
        const size_t sx = static_cast<size_t>(M) * static_cast<size_t>((k_blocks / d) << 7) * sizeof(half);
        if (sx <= smem_cap) return d;
    }
    return k_grid;
}


struct Exl3VerifyLinearArgs {
    const Exl3Linear& w;
    const float* x_f32;
    float* y_f32;
    half* y_f16;
    float* partials;
    dim3 grid;
    size_t smem_x;
    int k_grid;
    int nw_cta;
    bool out_fp32;
    int M;
    bool nt;
    bool fused_reduce;
    bool use_hip_dot2;
    const int32_t* d_early_stop;
    int done_bank;
    cudaStream_t stream;
};
template<int B> void submit_exl3_linear(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<1>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<2>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<3>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<4>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<5>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<15>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<25>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<6>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<8>(const Exl3VerifyLinearArgs&);
template<> void submit_exl3_linear<35>(const Exl3VerifyLinearArgs&);

struct Exl3VerifyFfnW1Args {
    const Exl3Linear& w1;
    const Exl3Linear& w2;
    const float* x_f32;
    half* a1_rot;
    float* partials;
    float clamp_scale;
    int K1;
    int FF;
    dim3 g1;
    size_t smem1;
    int kg1;
    int nw1;
    int M;
    bool nt;
    bool fused_reduce;
    bool use_hip_dot2;
    const int32_t* d_early_stop;
    int done_bank;
    cudaStream_t stream;
};
template<int B> void submit_exl3_ffn_w1(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<1>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<2>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<3>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<4>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<5>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<15>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<25>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<6>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<8>(const Exl3VerifyFfnW1Args&);
template<> void submit_exl3_ffn_w1<35>(const Exl3VerifyFfnW1Args&);

struct Exl3VerifyFfnW2Args {
    const Exl3Linear& w2;
    half* a1_rot;
    float* partials;
    float* y_f32;
    int FF;
    int N2;
    dim3 g2;
    size_t smem2;
    int kg2;
    int nw2;
    int M;
    bool nt;
    bool fused_reduce;
    bool use_hip_dot2;
    const int32_t* d_early_stop;
    int done_bank;
    cudaStream_t stream;
    bool sum_in_order = false; // Native-Linux pack / L: add the partial sums like wht128_reduce_out_svh_kernel
};
template<int B> void submit_exl3_ffn_w2(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<1>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<2>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<3>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<4>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<5>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<15>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<25>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<6>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<8>(const Exl3VerifyFfnW2Args&);
template<> void submit_exl3_ffn_w2<35>(const Exl3VerifyFfnW2Args&);

struct Exl3VerifyRmsnormW85Args {
    const Exl3Linear& w;
    const float* x_in_f32;
    const float* norm_w_f32;
    float eps;
    float* partials;
    float* y_f32;
    int K;
    int N;
    dim3 grid;
    size_t smem_x;
    int k_grid;
    int M;
    bool nt;
    bool use_hip_dot2;
    const int32_t* d_early_stop;
    int done_bank;
    cudaStream_t stream;
};
template<int B> void submit_exl3_rmsnorm_w85(const Exl3VerifyRmsnormW85Args&);
template<> void submit_exl3_rmsnorm_w85<4>(const Exl3VerifyRmsnormW85Args&);
template<> void submit_exl3_rmsnorm_w85<5>(const Exl3VerifyRmsnormW85Args&);
template<> void submit_exl3_rmsnorm_w85<8>(const Exl3VerifyRmsnormW85Args&);

#ifdef HF_EXL3_VERIFY_SPLITK_OWNER
// ============================================================================
// 2a. HIGH-OCCUPANCY SPLIT-K WITH PER-SPLIT LDS-WHT-IN (+ OPTIONAL LAST-CTA EPILOGUE)
//     - k_grid divides (K/128), so each split-K CTA rotates ONLY its own slice (256B..1.5KB LDS!)
//     - Eliminates wht128_in launch (-208 launches/tok) AND global x_rot round-trip!
//     - FUSED_REDUCE=true ALSO eliminates reduce launch (-208 more launches/tok) via last-CTA epilogue!
//     - Optional FFN_RELU2_ROT epilogue fuses ClampedReLU2 + *w2_suh + WHT-128 -> a1_rot_f16!
// ============================================================================
// Layout of the argument block of the kernel below, for the arguments that are read late (lora_rows::late_arg).
struct Exl3SplitkKernelArgs {
    const void* pointers[9];
    float clamp_scale;
    int M, K, N, k_grid;
    const int32_t* d_early_stop;
    int done_bank;
    WideResTail tail;
    LoraTail lora;
};
static_assert(offsetof(Exl3SplitkKernelArgs, tail) == 112 && offsetof(Exl3SplitkKernelArgs, lora) == 240 && sizeof(Exl3SplitkKernelArgs) == 360);
// A negative cap selects the ordered decode partition without adding a template
// argument to every existing kernel symbol (graph and ELF identity).
template <int K_BITS, int NW_CTA, bool OUT_FP32, bool M_EQ_1, bool NT, bool FUSED_REDUCE,
          bool FFN_RELU2_ROT = false, bool PREROT_IN = false, int CAP_MODE = 0,
          bool HAS_TAIL = (NW_CTA == 8 && OUT_FP32 && FUSED_REDUCE && !FFN_RELU2_ROT),
          bool HAS_LORA = (NW_CTA == 8 && OUT_FP32 && FUSED_REDUCE && !FFN_RELU2_ROT),
          bool OPT1 = false,
          bool HAS_DECENSOR = false,
          bool W85_PIPE = false,
          bool RMSNORM_IN = false>
__global__ __launch_bounds__(NW_CTA * 32)
void exl3_splitk_f32_lds_kernel(
    const float* __restrict__ x_f32,      // [M, K] fp32 (if !PREROT_IN)
    const half* __restrict__ x_rot_in,    // [M, K] fp16 (if PREROT_IN)
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16 * K_BITS]
    const half* __restrict__ suh,         // [K] fp16 (if !PREROT_IN)
    const half* __restrict__ svh,         // [N] fp16 (if FUSED_REDUCE)
    float* __restrict__ partials,         // [k_grid, M, N]
    float* __restrict__ y_f32,            // [M, N]
    half* __restrict__ y_f16,             // [M, N]
    const half* __restrict__ w2_suh,      // [N] fp16 (if FFN_RELU2_ROT)
    float clamp_scale,
    int M, int K, int N, int k_grid,
    const int32_t* __restrict__ d_early_stop = nullptr,
    int done_bank = 0,
    WideResTail tail = {},                // Native-Linux pack / J, filled in by the graph pass only
    LoraTail lora = {}                    // Native-Linux pack / L, the same. kind & InOrder is set by the launch code
) {
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    constexpr bool ordered = CAP_MODE < 0;
    constexpr int HIP_M_CAP = ordered ? -CAP_MODE : CAP_MODE;
    if constexpr (ordered) {
        static_assert(HIP_M_CAP == 12 && NW_CTA == 8 && OUT_FP32 && FUSED_REDUCE &&
                      !M_EQ_1 && !PREROT_IN && !FFN_RELU2_ROT && !OPT1 && !W85_PIPE);
        const int rows = (M + gridDim.z - 1) / gridDim.z;
        const int first = blockIdx.z * rows;
        x_f32 += first * K;
        y_f32 += first * N;
        partials += first * N * k_grid;
        M = min(rows, M - first);
    }
    extern __shared__ half s_x[]; // [M * slice_K] when !PREROT_IN
    constexpr int TILE_U32 = exl3_tile_u32(K_BITS);
    const int cta_x   = blockIdx.x;
    const int ks      = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_tile  = cta_x * NW_CTA + warp_id;
    const int n_tiles_total = N >> 4;
    if (n_tile >= n_tiles_total) return;

    const int k_blocks_total = K >> 7; // K / 128
    const int width = ordered ? K / k_grid : 0;
    const int kb_per   = ordered ? (width + 127) >> 7 : k_blocks_total / k_grid;
    const int kb_start = ordered ? (ks * width) >> 7 : ks * kb_per;
    const int slice_K  = kb_per << 7;
    const int k_start  = ordered ? (ks * width) >> 4 : kb_start << 3;
    const int k_end    = k_start + (ordered ? width >> 4 : kb_per << 3);

    const int total_in_blks = (M_EQ_1 ? 1 : M) * kb_per;
    if constexpr (RMSNORM_IN) {
        static_assert(!PREROT_IN && !FFN_RELU2_ROT && W85_PIPE && !OPT1 && !HAS_DECENSOR &&
                      NW_CTA == 8 && OUT_FP32 && FUSED_REDUCE && !M_EQ_1 &&
                      (K_BITS == 4 || K_BITS == 5 || K_BITS == 8) &&
                      HIP_M_CAP >= 2 && HIP_M_CAP <= 6,
                      "RMSNORM_IN requires !PREROT_IN, !FFN_RELU2_ROT, W85_PIPE, NW_CTA=8, OUT_FP32, FUSED_REDUCE, !M_EQ_1, K_BITS in {4,5,8}, HIP_M_CAP in 2..6");
        // Reuse unused !FFN_RELU2_ROT args (w2_suh -> norm_w_f32, clamp_scale -> eps) so
        // Exl3SplitkKernelArgs ABI (done_bank@104, tail@112, lora@240, sizeof==360) and
        // graph_tail_fusion kProducerKinds ("RRRRRWWWRVVVVVRVTT") stay 100% unchanged.
        const float* __restrict__ norm_w_f32 = reinterpret_cast<const float*>(w2_suh);
        const float eps = clamp_scale;
        const int tid = threadIdx.x;
        __shared__ float s_red[HIP_M_CAP][NW_CTA];
        float sq[HIP_M_CAP];
        #pragma unroll
        for (int r = 0; r < HIP_M_CAP; ++r) sq[r] = 0.0f;
        #pragma unroll
        for (int r = 0; r < HIP_M_CAP; ++r) {
            if (r < M) {
                const float* src = x_f32 + static_cast<size_t>(r) * K;
                float acc = 0.0f;
                for (int d = tid; d < K; d += 256) {
                    const float v = src[d];
                    acc = fmaf(v, v, acc);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
                }
                sq[r] = acc;
            }
        }
        if (lane_id == 0) {
            #pragma unroll
            for (int r = 0; r < HIP_M_CAP; ++r) {
                if (r < M) s_red[r][warp_id] = sq[r];
            }
        }
        exl3_lds_sync();
        for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
            const int m     = idx / kb_per;
            const int lkb   = idx - m * kb_per;
            const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
            const int l_col = (lkb << 7) + (lane_id << 2);
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW_CTA; ++w) tot += s_red[m][w];
            const float inv = rsqrtf(tot / static_cast<float>(K) + eps);
            const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + g_col);
            const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w_f32 + g_col));
            const uint2  sv = __ldg(reinterpret_cast<const uint2*>(suh + g_col));
            const half2  s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2  s1 = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = (xf.x * inv * nw.x) * __low2float(s0);
            float v1 = (xf.y * inv * nw.y) * __high2float(s0);
            float v2 = (xf.z * inv * nw.z) * __low2float(s1);
            float v3 = (xf.w * inv * nw.w) * __high2float(s1);
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            uint2 ov;
            const half2 o0 = __floats2half2_rn(v0, v1);
            const half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(s_x + static_cast<size_t>(m) * slice_K + l_col) = ov;
        }
    } else if constexpr (!PREROT_IN) {
        for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
            const int m      = M_EQ_1 ? 0 : (idx / kb_per);
            const int lkb    = M_EQ_1 ? idx : (idx - m * kb_per);
            const int g_col  = ((kb_start + lkb) << 7) + (lane_id << 2);
            const int l_col  = (lkb << 7) + (lane_id << 2);
            const float4 xf  = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + g_col);
            const uint2 sv   = __ldg(reinterpret_cast<const uint2*>(suh + g_col));
            const half2 s0   = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1   = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xf.x * __low2float(s0);
            float v1 = xf.y * __high2float(s0);
            float v2 = xf.z * __low2float(s1);
            float v3 = xf.w * __high2float(s1);
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            uint2 ov;
            const half2 o0 = __floats2half2_rn(v0, v1);
            const half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(s_x + static_cast<size_t>(m) * slice_K + l_col) = ov;
        }
    } else {
        for (int idx = warp_id; idx < total_in_blks; idx += NW_CTA) {
            const int m     = M_EQ_1 ? 0 : (idx / kb_per);
            const int lkb   = M_EQ_1 ? idx : (idx - m * kb_per);
            const int g_col = ((kb_start + lkb) << 7) + (lane_id << 2);
            const int l_col = (lkb << 7) + (lane_id << 2);
            *reinterpret_cast<uint2*>(s_x + static_cast<size_t>(m) * slice_K + l_col) =
                __ldg(reinterpret_cast<const uint2*>(x_rot_in + static_cast<size_t>(m) * K + g_col));
        }
    }
    const uint32_t* trellis_u32 = reinterpret_cast<const uint32_t*>(trellis);
    const size_t kt_stride_u32  = static_cast<size_t>(n_tiles_total) * TILE_U32;
    const uint32_t* tile_ptr    = trellis_u32 + (static_cast<size_t>(k_start) * n_tiles_total + n_tile) * TILE_U32;

    Dq5LaneMeta m5(lane_id);
    Dq6LaneMeta m6(lane_id);
    const int n_kt_slice = k_end - k_start;
#if defined(__HIP_PLATFORM_AMD__)
    // Prologue weight prefetch BEFORE exl3_lds_sync() to overlap cold-start DRAM latency with WHT-in!
    Exl3HipPrefetch0<K_BITS> pre0{};
    if constexpr (M_EQ_1 || HIP_M_CAP > 0) {
        if (n_kt_slice > 0) pre0 = exl3_hip_prefetch_tile0<K_BITS, NT>(tile_ptr, lane_id, m5, m6);
    }
#endif
    exl3_lds_sync();

    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int k_off0   = tid_in_g * 2;

    if constexpr (M_EQ_1) {
        const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(s_x + k_off0);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        Exl3HipLoops::exl3_hip_dot2_m1_loop_pre<K_BITS, NT, true>(
            tile_ptr, kt_stride_u32, x_ptr0, 0, n_kt_slice, lane_id, m5, m6, pre0, d0, d2);
        (void)d1; (void)d3;
#else
        const bool valid_b = (group_id == 0);
        for (int kt = 0; kt < n_kt_slice; ++kt) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
            else if constexpr (K_BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
            else dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
            const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
            const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            tile_ptr += kt_stride_u32;
            x_ptr0   += 8;
        }
#endif
        if (tid_in_g == 0) {
            float* dst_ks = partials + static_cast<size_t>(ks) * N + (n_tile << 4);
            dst_ks[group_id]     = d0;
            dst_ks[group_id + 8] = d2;
        }
    } else {
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (HIP_M_CAP > 0) {
            const int bias = ordered ? (ks * width) & 127 : 0;
            const uint32_t* x_base_u32 = reinterpret_cast<const uint32_t*>(s_x + bias + k_off0);
            float rd0[HIP_M_CAP], rd2[HIP_M_CAP];
            #pragma unroll
            for (int r = 0; r < HIP_M_CAP; ++r) { rd0[r] = 0.0f; rd2[r] = 0.0f; }
            if constexpr (OPT1) {
                static_assert(NW_CTA == 8 && !M_EQ_1 && (K_BITS == 4 || K_BITS == 5 || K_BITS == 8) &&
                              FUSED_REDUCE && HIP_M_CAP >= 2 && HIP_M_CAP <= 6,
                              "OPT1 requires NW_CTA=8, K_BITS in {4,5,8}, FUSED_REDUCE, HIP_M_CAP in 2..6");
                Exl3HipLoopsOpt1::exl3_hip_dot2_mcap_loop_pre<K_BITS, NT, true, HIP_M_CAP>(
                    tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(slice_K >> 1),
                    M, 0, n_kt_slice, lane_id, m5, pre0, rd0, rd2);
            } else if constexpr (W85_PIPE) {
                static_assert(!OPT1 && NW_CTA == 8 && !M_EQ_1 && (K_BITS == 4 || K_BITS == 5 || K_BITS == 8) &&
                              FUSED_REDUCE && HIP_M_CAP >= 2 && HIP_M_CAP <= 6,
                              "W85_PIPE requires !OPT1, NW_CTA=8, K_BITS in {4,5,8}, FUSED_REDUCE, HIP_M_CAP in 2..6");
                Exl3HipLoopsW85::exl3_hip_dot2_mcap_loop_pre<K_BITS, NT, true, HIP_M_CAP>(
                    tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(slice_K >> 1),
                    M, 0, n_kt_slice, lane_id, m5, pre0, rd0, rd2);
            } else {
                Exl3HipLoops::exl3_hip_dot2_mcap_loop_pre<K_BITS, NT, true, HIP_M_CAP>(
                    tile_ptr, kt_stride_u32, x_base_u32, static_cast<size_t>(slice_K >> 1),
                    M, 0, n_kt_slice, lane_id, m5, m6, pre0, rd0, rd2);
            }
            if (tid_in_g == 0) {
                float* dst_ks = partials + static_cast<size_t>(ks) * M * N + (n_tile << 4);
                #pragma unroll
                for (int r = 0; r < HIP_M_CAP; ++r) {
                    if (r < M) {
                        dst_ks[static_cast<size_t>(r) * N + group_id]     = rd0[r];
                        dst_ks[static_cast<size_t>(r) * N + group_id + 8] = rd2[r];
                    }
                }
            }
        } else
#endif
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        {
#if defined(NEFON_HIP_WMMA_GFX11)
            __shared__ uint32_t s_w[NW_CTA][(K_BITS == 4) ? 4 : 2][16][12];
#endif
            const int wcol = lane_id & 15;
            const int whi  = lane_id >> 4;
            const bool valid_w = (wcol < M);
            const half* x_wptr = valid_w ? (s_x + static_cast<size_t>(wcol) * slice_K) : nullptr;
            wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            Exl3HipLoops::exl3_hip_wmma_m2p_loop<K_BITS, NT>(
                tile_ptr, kt_stride_u32, x_wptr, valid_w, whi, n_kt_slice, lane_id, m5, m6,
#if defined(NEFON_HIP_WMMA_GFX11)
                s_w[warp_id],
#endif
                wacc);
            if (valid_w) {
                float* dst_ks = partials + (static_cast<size_t>(ks) * M + wcol) * N + (n_tile << 4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst_ks[wmma_acc_row(j, whi)] = wacc[j];
            }
        }
#else
        {
            const bool valid_b = (group_id < M);
            const half* x_tok = valid_b ? (s_x + static_cast<size_t>(group_id) * slice_K) : s_x;
            const uint32_t* x_ptr0 = reinterpret_cast<const uint32_t*>(x_tok + k_off0);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int kt = 0; kt < n_kt_slice; ++kt) {
                uint32_t a0, a1, a2, a3;
                if constexpr (K_BITS == 6) dq8_mul1_6bit_vara_mma_a<NT>(tile_ptr, m6, a0, a1, a2, a3);
                else if constexpr (K_BITS == 4) dq8_mul1_4bit_reg_mma_a(ld_weight<NT>(tile_ptr + lane_id), lane_id, a0, a1, a2, a3);
                else dq8_mul1_bits_mma_a<K_BITS, NT>(tile_ptr, lane_id, m5, m6, a0, a1, a2, a3);
                const uint32_t b0 = valid_b ? x_ptr0[0] : 0u;
                const uint32_t b1 = valid_b ? x_ptr0[4] : 0u;
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                tile_ptr += kt_stride_u32;
                x_ptr0   += 8;
            }
            const int m0 = tid_in_g * 2;
            const int m1 = m0 + 1;
            float* dst_ks = partials + static_cast<size_t>(ks) * M * N + (n_tile << 4);
            if (m0 < M) { dst_ks[static_cast<size_t>(m0) * N + group_id] = d0; dst_ks[static_cast<size_t>(m0) * N + group_id + 8] = d2; }
            if (m1 < M) { dst_ks[static_cast<size_t>(m1) * N + group_id] = d1; dst_ks[static_cast<size_t>(m1) * N + group_id + 8] = d3; }
        }
#endif
    }

    if constexpr (!FUSED_REDUCE) {
        return;
    } else {
        // Supports NW_CTA == 8 (1 CTA per blk128) and NW_CTA == 4 (2 CTAs per blk128)!
        constexpr int CTAS_PER_BLK128 = 8 / NW_CTA;
        const int blk128 = cta_x / CTAS_PER_BLK128;
        const int total_arrivals = k_grid * CTAS_PER_BLK128;
        __syncthreads();
        __shared__ int s_is_last;
        if (total_arrivals == 1) {
            if (threadIdx.x == 0) s_is_last = 1;
        } else if (threadIdx.x == 0) {
            const int counter = ordered ? blk128 + blockIdx.z * (N >> 7) : blk128;
            s_is_last = exl3_splitk_arrive_last(counter, total_arrivals, done_bank);
        }
        exl3_lds_sync();
        if (!s_is_last) return;
        exl3_epilogue_acquire_fence();

        const int col = (blk128 << 7) + (lane_id << 2);
        const size_t ks_stride = static_cast<size_t>(M) * N;
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);

        float uf0 = 1.0f, uf1 = 1.0f, uf2 = 1.0f, uf3 = 1.0f;
        if constexpr (FFN_RELU2_ROT) {
            const uint2 du = __ldg(reinterpret_cast<const uint2*>(w2_suh + col));
            const half2 u0 = *reinterpret_cast<const half2*>(&du.x);
            const half2 u1 = *reinterpret_cast<const half2*>(&du.y);
            uf0 = __low2float(u0); uf1 = __high2float(u0); uf2 = __low2float(u1); uf3 = __high2float(u1);
        }

#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (OPT1) {
            static_assert(NW_CTA == 8 && HIP_M_CAP >= 2 && HIP_M_CAP <= 6);
            const bool in_order = PREROT_IN && ((lora.kind & LoraTail::InOrder) != 0);
            const bool use_8warp = (k_grid >= 4) && !in_order && ((N & 127) == 0);
            const int k_half = static_cast<int>(lora_rows::same(static_cast<uint32_t>(warp_id >> 2)));
            const int k_mid = (k_grid == 4) ? 2 : (((k_grid >> 1) + 2) & ~3);
            constexpr int M_PASSES = (HIP_M_CAP <= 4) ? 1 : 2;
            #pragma unroll
            for (int mp = 0; mp < M_PASSES; ++mp) {
                const int m_base = mp * 4;
                if constexpr (M_PASSES > 1) {
                    if (m_base >= M) break;
                }
                const int m_loc = static_cast<int>(lora_rows::same(static_cast<uint32_t>(warp_id & 3)));
                const int m = m_base + m_loc;
                const bool active_sum = (m < M) && (use_8warp || (k_half == 0));

                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                const size_t base = static_cast<size_t>(m) * N + col;
                if (active_sum) {
                    const float* pp_row = partials + static_cast<size_t>(m) * N + (blk128 << 7);
                    const int ks_lo = (use_8warp && k_half != 0) ? k_mid : 0;
                    const int ks_hi = (use_8warp && k_half == 0) ? k_mid : k_grid;
                    exl3_accum_partials_range<PREROT_IN>(pp_row, static_cast<uint32_t>(lane_id) << 4, ks_stride, ks_lo, ks_hi, in_order, v0, v1, v2, v3);
                }
                if (use_8warp) {
                    float* s_epi = reinterpret_cast<float*>(s_x);
                    if (k_half != 0 && m < M) {
                        *reinterpret_cast<float4*>(s_epi + static_cast<size_t>(m_loc) * 128 + (lane_id << 2)) =
                            make_float4(v0, v1, v2, v3);
                    }
                    exl3_lds_sync();
                    if (k_half == 0 && m < M) {
                        const float4 hi = *reinterpret_cast<const float4*>(s_epi + static_cast<size_t>(m_loc) * 128 + (lane_id << 2));
                        v0 += hi.x; v1 += hi.y; v2 += hi.z; v3 += hi.w;
                    }
                }
                if (k_half == 0 && m < M) {
                    wht128_warp_f32(v0, v1, v2, v3, lane_id);
                    v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;

                    if constexpr (FFN_RELU2_ROT) {
                        v0 = exl3_clamped_relu2_f32(v0, clamp_scale) * uf0;
                        v1 = exl3_clamped_relu2_f32(v1, clamp_scale) * uf1;
                        v2 = exl3_clamped_relu2_f32(v2, clamp_scale) * uf2;
                        v3 = exl3_clamped_relu2_f32(v3, clamp_scale) * uf3;
                        wht128_warp_f32(v0, v1, v2, v3, lane_id);
                        uint2 o;
                        const half2 h0 = __floats2half2_rn(v0, v1);
                        const half2 h1 = __floats2half2_rn(v2, v3);
                        o.x = *reinterpret_cast<const uint32_t*>(&h0);
                        o.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(y_f16 + base) = o;
                    } else if constexpr (OUT_FP32) {
                        *reinterpret_cast<float4*>(y_f32 + base) = make_float4(v0, v1, v2, v3);
                    } else {
                        uint2 o;
                        const half2 h0 = __floats2half2_rn(v0, v1);
                        const half2 h1 = __floats2half2_rn(v2, v3);
                        o.x = *reinterpret_cast<const uint32_t*>(&h0);
                        o.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(y_f16 + base) = o;
                    }
                }
                if constexpr (M_PASSES > 1) {
                    if (use_8warp && mp + 1 < M_PASSES && m_base + 4 < M) exl3_lds_sync();
                }
            }
        } else
#endif
        for (int m = warp_id; m < M; m += NW_CTA) {
            const size_t base = static_cast<size_t>(m) * N + col;
            const float* pp = partials + base;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
            if constexpr (W85_PIPE) {
                const bool in_order = PREROT_IN && ((lora.kind & LoraTail::InOrder) != 0);
                const float* pp_row = partials + static_cast<size_t>(m) * N + (blk128 << 7);
                exl3_accum_partials_pipe_f4<PREROT_IN>(pp_row, static_cast<uint32_t>(lane_id) << 4, ks_stride, k_grid, in_order, v0, v1, v2, v3);
                (void)pp;
            } else
#endif
            {
            int k = 0;
            for (; k + 3 < k_grid; k += 4) {
                const float4 p0v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 0) * ks_stride);
                const float4 p1v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 1) * ks_stride);
                const float4 p2v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 2) * ks_stride);
                const float4 p3v = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k + 3) * ks_stride);
                if constexpr (PREROT_IN || ordered) {
                    if (ordered || (lora.kind & LoraTail::InOrder)) { // same bits as wht128_reduce_out_svh_kernel
                        v0 += p0v.x; v0 += p1v.x; v0 += p2v.x; v0 += p3v.x;
                        v1 += p0v.y; v1 += p1v.y; v1 += p2v.y; v1 += p3v.y;
                        v2 += p0v.z; v2 += p1v.z; v2 += p2v.z; v2 += p3v.z;
                        v3 += p0v.w; v3 += p1v.w; v3 += p2v.w; v3 += p3v.w;
                        continue;
                    }
                }
                v0 += (p0v.x + p1v.x) + (p2v.x + p3v.x);
                v1 += (p0v.y + p1v.y) + (p2v.y + p3v.y);
                v2 += (p0v.z + p1v.z) + (p2v.z + p3v.z);
                v3 += (p0v.w + p1v.w) + (p2v.w + p3v.w);
            }
            for (; k < k_grid; ++k) {
                const float4 pv = exl3_ld_coh_f32x4(pp + static_cast<size_t>(k) * ks_stride);
                v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
            }
            }
            wht128_warp_f32(v0, v1, v2, v3, lane_id);
            v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;

            if constexpr (FFN_RELU2_ROT) {
                v0 = exl3_clamped_relu2_f32(v0, clamp_scale) * uf0;
                v1 = exl3_clamped_relu2_f32(v1, clamp_scale) * uf1;
                v2 = exl3_clamped_relu2_f32(v2, clamp_scale) * uf2;
                v3 = exl3_clamped_relu2_f32(v3, clamp_scale) * uf3;
                wht128_warp_f32(v0, v1, v2, v3, lane_id);
                uint2 o;
                const half2 h0 = __floats2half2_rn(v0, v1);
                const half2 h1 = __floats2half2_rn(v2, v3);
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(y_f16 + base) = o;
            } else if constexpr (OUT_FP32) {
                *reinterpret_cast<float4*>(y_f32 + base) = make_float4(v0, v1, v2, v3);
            } else {
                uint2 o;
                const half2 h0 = __floats2half2_rn(v0, v1);
                const half2 h1 = __floats2half2_rn(v2, v3);
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(y_f16 + base) = o;
            }
        }
        if constexpr (HAS_TAIL || HAS_LORA) {
            static_assert(NW_CTA == 8 && OUT_FP32 && FUSED_REDUCE && !FFN_RELU2_ROT,
                          "HAS_TAIL/HAS_LORA require NW_CTA=8, OUT_FP32, FUSED_REDUCE, !FFN_RELU2_ROT");
            // The stage-1 kernel finishes the block if it is not ready yet.
            if constexpr (HAS_LORA) {
                if (lora.arrivals && !lora_rows::arrive_and_run(lora_rows::late_arg(lora, offsetof(Exl3SplitkKernelArgs, lora)), blk128)) return;
            }
            if constexpr (HAS_TAIL) {
                if constexpr (HAS_DECENSOR) {
                    if (tail.arrivals) wide_res_rows::arrive_and_run_decensor(lora_rows::late_arg(tail, offsetof(Exl3SplitkKernelArgs, tail)));
                } else {
                    if (tail.arrivals) wide_res_rows::arrive_and_run(lora_rows::late_arg(tail, offsetof(Exl3SplitkKernelArgs, tail)));
                }
            }
        }
    }
}


// W79B Rank #1: Match graph_any_order.cu tail_fusion() enablement so non-fusion and
// non-eligible (N != kWideResTailH, d_early_stop != nullptr, or !lora_tail_enabled())
// launches dispatch slim exl3_splitk_f32_lds_kernel specializations that fit inside
// gfx1100's 32 KiB L0 I-cache while keeping Patch J / Patch L / COV5 ABI 100% intact.
static inline bool exl3_splitk_tail_fusion_enabled() noexcept {
    static const bool on = []() {
        auto env_on = [](const char* name) {
            const char* e = hf::env::get(name);
            return e && e[0] && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
        };
        return env_on("NEFON_GRAPH_LEVEL_ORDER") && env_on("NEFON_GRAPH_TAIL_FUSION");
    }();
    return on;
}

namespace any_order {
void register_decensor_tail_kernel(const void* base_fn, const void* dec_fn) noexcept;
} // namespace any_order

static inline bool exl3_splitk_decensor_tail_enabled() noexcept {
    static const bool on = []() {
        auto env_on = [](const char* name) {
            const char* e = hf::env::get(name);
            return e && e[0] && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
        };
        return env_on("NEFON_GRAPH_LEVEL_ORDER") && env_on("NEFON_GRAPH_TAIL_FUSION") &&
               (env_on("NEFON_GRAPH_TAIL_DECENSOR") || env_on("NEFON_GRAPH_TAIL_FUSION_W82_GAPS"));
    }();
    return on;
}

template <int K_BITS, bool M_EQ_1, bool NT, bool PREROT_IN, int HIP_M_CAP, bool HAS_LORA, bool OPT1>
static inline void register_decensor_tail_pair() noexcept {
    static const bool reg = []() {
        any_order::register_decensor_tail_kernel(
            reinterpret_cast<const void*>(&exl3_splitk_f32_lds_kernel<K_BITS, 8, true, M_EQ_1, NT, true, false, PREROT_IN, HIP_M_CAP, true, HAS_LORA, OPT1, false>),
            reinterpret_cast<const void*>(&exl3_splitk_f32_lds_kernel<K_BITS, 8, true, M_EQ_1, NT, true, false, PREROT_IN, HIP_M_CAP, true, HAS_LORA, OPT1, true>));
        return true;
    }();
    (void)reg;
}

template <int K_BITS, bool M_EQ_1, bool NT, bool PREROT_IN, int HIP_M_CAP, bool RMSNORM_IN = false>
static inline void launch_exl3_splitk_nw8_f32(
    dim3 grid, size_t smem_x, cudaStream_t stream,
    const float* x_f32, const half* x_rot_in, const uint16_t* trellis,
    const half* suh, const half* svh, float* partials, float* y_f32,
    int M, int K, int N, int k_grid,
    const int32_t* d_early_stop, int done_bank, LoraTail order = {},
    const float* norm_w_f32 = nullptr, float rms_eps = 0.0f
) {
    // W80A P0-1: Patch 01 rolled wide_res_rows.cuh (SgprUniDefer1) fits HAS_TAIL=true, HAS_LORA=false
    // well below gfx1100's 32 KiB L0 I-cache and fuses all 32 V4 early-stop residual updates, so
    // need_tail no longer excludes d_early_stop != nullptr. Keep d_early_stop == nullptr on need_lora
    // because Patch-L intentionally skips V4 early-stop projections.
    const bool need_tail = exl3_splitk_tail_fusion_enabled() &&
                           (N == kWideResTailH);
    const bool need_lora = any_order::lora_tail_enabled() &&
                           (d_early_stop == nullptr) &&
                           (N > 0 && (N & 127) == 0 && (N >> 7) <= kLoraTailMaxBlocks);
    const half* const extra_ptr = RMSNORM_IN ? reinterpret_cast<const half*>(norm_w_f32) : nullptr;
    const float extra_f = RMSNORM_IN ? rms_eps : 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (RMSNORM_IN) {
        static_assert(!M_EQ_1 && !PREROT_IN && (K_BITS == 4 || K_BITS == 5 || K_BITS == 8) &&
                      HIP_M_CAP >= 2 && HIP_M_CAP <= 6,
                      "launch_exl3_splitk_nw8_f32 RMSNORM_IN requires HIP dot2 W85_PIPE shape");
        if (!need_tail && !need_lora) {
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, false, HIP_M_CAP, false, false, false, false, true, true><<<grid, 256, smem_x, stream>>>(
                x_f32, nullptr, trellis, suh, svh, partials, y_f32, nullptr, extra_ptr, extra_f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        } else if (need_tail && !need_lora) {
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, false, HIP_M_CAP, true, false, false, false, true, true><<<grid, 256, smem_x, stream>>>(
                x_f32, nullptr, trellis, suh, svh, partials, y_f32, nullptr, extra_ptr, extra_f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        } else if (!need_tail && need_lora) {
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, false, HIP_M_CAP, false, true, false, false, true, true><<<grid, 256, smem_x, stream>>>(
                x_f32, nullptr, trellis, suh, svh, partials, y_f32, nullptr, extra_ptr, extra_f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        } else {
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, false, HIP_M_CAP, true, true, false, false, true, true><<<grid, 256, smem_x, stream>>>(
                x_f32, nullptr, trellis, suh, svh, partials, y_f32, nullptr, extra_ptr, extra_f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        }
        return;
    } else
    if constexpr (!M_EQ_1 && (K_BITS == 4 || K_BITS == 5 || K_BITS == 8) && HIP_M_CAP >= 2 && HIP_M_CAP <= 6) {
        if (exl3_splitk_opt1_enabled() &&
            hf::m56::exl3_opt1_m_eligible(HIP_M_CAP, hf::m56::m56_fast_path_enabled()) && (N & 127) == 0) {
            if (!need_tail && !need_lora) {
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, false, false, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            } else if (need_tail && !need_lora) {
                if (exl3_splitk_decensor_tail_enabled()) register_decensor_tail_pair<K_BITS, false, NT, PREROT_IN, HIP_M_CAP, false, true>();
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, true, false, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            } else if (!need_tail && need_lora) {
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, false, true, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            } else {
                if (exl3_splitk_decensor_tail_enabled()) register_decensor_tail_pair<K_BITS, false, NT, PREROT_IN, HIP_M_CAP, true, true>();
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, true, true, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            }
            return;
        }
        const hf::exl3_pipe_w92::SplitkPipeQuery pq{
            /*opt1=*/false,
            /*pipe_w85=*/exl3_splitk_pipe_enabled(),
            /*pipe_w92=*/exl3_splitk_pipe_w92_enabled(),
            /*nt=*/NT,
            /*need_tail=*/need_tail,
            /*need_lora=*/need_lora,
            /*exact_n128=*/((N & 127) == 0),
            /*bits=*/K_BITS,
            /*m_cap=*/HIP_M_CAP,
            /*m_eq_1=*/false
        };
        if (hf::exl3_pipe_w92::use_w85_pipe_kernel(pq)) {
            if (!need_tail && !need_lora) {
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, false, false, false, false, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            } else if (need_tail && !need_lora) {
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, true, false, false, false, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            } else if (!need_tail && need_lora) {
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, false, true, false, false, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            } else {
                exl3_splitk_f32_lds_kernel<K_BITS, 8, true, false, NT, true, false, PREROT_IN, HIP_M_CAP, true, true, false, false, true><<<grid, 256, smem_x, stream>>>(
                    x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
            }
            return;
        }
    }
#endif
    if constexpr (!RMSNORM_IN) {
        if (!need_tail && !need_lora) {
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, M_EQ_1, NT, true, false, PREROT_IN, HIP_M_CAP, false, false><<<grid, 256, smem_x, stream>>>(
                x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        } else if (need_tail && !need_lora) {
            if (exl3_splitk_decensor_tail_enabled()) register_decensor_tail_pair<K_BITS, M_EQ_1, NT, PREROT_IN, HIP_M_CAP, false, false>();
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, M_EQ_1, NT, true, false, PREROT_IN, HIP_M_CAP, true, false><<<grid, 256, smem_x, stream>>>(
                x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        } else if (!need_tail && need_lora) {
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, M_EQ_1, NT, true, false, PREROT_IN, HIP_M_CAP, false, true><<<grid, 256, smem_x, stream>>>(
                x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        } else {
            if (exl3_splitk_decensor_tail_enabled()) register_decensor_tail_pair<K_BITS, M_EQ_1, NT, PREROT_IN, HIP_M_CAP, true, false>();
            exl3_splitk_f32_lds_kernel<K_BITS, 8, true, M_EQ_1, NT, true, false, PREROT_IN, HIP_M_CAP, true, true><<<grid, 256, smem_x, stream>>>(
                x_f32, x_rot_in, trellis, suh, svh, partials, y_f32, nullptr, nullptr, 0.0f, M, K, N, k_grid, d_early_stop, done_bank, WideResTail{}, order);
        }
    }
}

template<int B>
static void submit_exl3_linear_impl(const Exl3VerifyLinearArgs& args) {
    const auto& [w, x_f32, y_f32, y_f16, partials, grid, smem_x, k_grid, nw_cta, out_fp32, M, nt, fused_reduce, use_hip_dot2, d_early_stop, done_bank, stream] = args;
    auto launch_body = [&]<bool NT>() {
        if (fused_reduce) {
            if (M == 1) {
#if defined(__HIP_PLATFORM_AMD__)
                if (nw_cta == 4) {
                    if (out_fp32) exl3_splitk_f32_lds_kernel<B, 4, true,  true,  NT, true,  false, false><<<grid, 128, smem_x, stream>>>(
                        x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, 1, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                    else          exl3_splitk_f32_lds_kernel<B, 4, false, true,  NT, true,  false, false><<<grid, 128, smem_x, stream>>>(
                        x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, 1, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                } else
#endif
                {
                    if (out_fp32) launch_exl3_splitk_nw8_f32<B, true, NT, false, 0>(
                        grid, smem_x, stream, x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, 1, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                    else          exl3_splitk_f32_lds_kernel<B, 8, false, true,  NT, true,  false, false><<<grid, 256, smem_x, stream>>>(
                        x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, 1, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                }
            } else {
                exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
#if defined(__HIP_PLATFORM_AMD__)
                    if (nw_cta == 2) {
                        if (out_fp32) exl3_splitk_f32_lds_kernel<B, 2, true,  false, NT, true,  false, false, MCAP><<<grid, 64, smem_x, stream>>>(
                            x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                        else          exl3_splitk_f32_lds_kernel<B, 2, false, false, NT, true,  false, false, MCAP><<<grid, 64, smem_x, stream>>>(
                            x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                    } else if (nw_cta == 4) {
                        if (out_fp32) exl3_splitk_f32_lds_kernel<B, 4, true,  false, NT, true,  false, false, MCAP><<<grid, 128, smem_x, stream>>>(
                            x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                        else          exl3_splitk_f32_lds_kernel<B, 4, false, false, NT, true,  false, false, MCAP><<<grid, 128, smem_x, stream>>>(
                            x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                    } else
#endif
                    {
                        if (out_fp32) launch_exl3_splitk_nw8_f32<B, false, NT, false, MCAP>(
                            grid, smem_x, stream, x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                        else {
#if defined(__HIP_PLATFORM_AMD__)
                            if constexpr ((B == 4 || B == 5 || B == 8) && MCAP >= 2 && MCAP <= 6) {
                                if (exl3_splitk_opt1_enabled() &&
                                    hf::m56::exl3_opt1_m_eligible(MCAP, hf::m56::m56_fast_path_enabled()) &&
                                    (w.out_features & 127) == 0) {
                                    exl3_splitk_f32_lds_kernel<B, 8, false, false, NT, true, false, false, MCAP, false, false, true><<<grid, 256, smem_x, stream>>>(
                                        x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                                    return;
                                }
                                const hf::exl3_pipe_w92::SplitkPipeQuery pq{
                                    /*opt1=*/false,
                                    /*pipe_w85=*/exl3_splitk_pipe_enabled(),
                                    /*pipe_w92=*/exl3_splitk_pipe_w92_enabled(),
                                    /*nt=*/NT,
                                    /*need_tail=*/false,
                                    /*need_lora=*/false,
                                    /*exact_n128=*/((w.out_features & 127) == 0),
                                    /*bits=*/B,
                                    /*m_cap=*/MCAP,
                                    /*m_eq_1=*/false
                                };
                                if (hf::exl3_pipe_w92::use_w85_pipe_kernel(pq)) {
                                    exl3_splitk_f32_lds_kernel<B, 8, false, false, NT, true, false, false, MCAP, false, false, false, false, true><<<grid, 256, smem_x, stream>>>(
                                        x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                                    return;
                                }
                            }
#endif
                            exl3_splitk_f32_lds_kernel<B, 8, false, false, NT, true, false, false, MCAP><<<grid, 256, smem_x, stream>>>(
                                x_f32, nullptr, w.trellis, w.suh, w.svh, partials, y_f32, y_f16, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop, done_bank);
                        }
                    }
                });
            }
        } else {
            if (M == 1) {
                exl3_splitk_f32_lds_kernel<B, 4, true, true,  NT, false, false, false><<<grid, 128, smem_x, stream>>>(
                    x_f32, nullptr, w.trellis, w.suh, w.svh, partials, nullptr, nullptr, nullptr, 0.0f, 1, w.in_features, w.out_features, k_grid, d_early_stop);
            } else {
                exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
                    exl3_splitk_f32_lds_kernel<B, 4, true, false, NT, false, false, false, MCAP><<<grid, 128, smem_x, stream>>>(
                        x_f32, nullptr, w.trellis, w.suh, w.svh, partials, nullptr, nullptr, nullptr, 0.0f, M, w.in_features, w.out_features, k_grid, d_early_stop);
                });
            }
        }
    };
    if (nt) launch_body.template operator()<true>();
    else    launch_body.template operator()<false>();
}

template<int B>
static void submit_exl3_ffn_w1_impl(const Exl3VerifyFfnW1Args& args) {
    const auto& [w1, w2, x_f32, a1_rot, partials, clamp_scale, K1, FF, g1, smem1, kg1, nw1, M, nt, fused_reduce, use_hip_dot2, d_early_stop, done_bank, stream] = args;
    auto launch_w1 = [&]<bool NT>() {
        if (fused_reduce) {
            if (M == 1) {
                exl3_splitk_f32_lds_kernel<B, 8, false, true,  NT, true,  true, false><<<g1, 256, smem1, stream>>>(
                    x_f32, nullptr, w1.trellis, w1.suh, w1.svh, partials, nullptr, a1_rot, w2.suh, clamp_scale, 1, K1, FF, kg1, d_early_stop, done_bank);
            } else {
                exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
#if defined(__HIP_PLATFORM_AMD__)
                    if (nw1 == 4) {
                        exl3_splitk_f32_lds_kernel<B, 4, false, false, NT, true,  true, false, MCAP><<<g1, 128, smem1, stream>>>(
                            x_f32, nullptr, w1.trellis, w1.suh, w1.svh, partials, nullptr, a1_rot, w2.suh, clamp_scale, M, K1, FF, kg1, d_early_stop, done_bank);
                    } else
#endif
                    {
#if defined(__HIP_PLATFORM_AMD__)
                        if constexpr ((B == 4 || B == 5 || B == 8) && MCAP >= 2 && MCAP <= 6) {
                            if (exl3_splitk_opt1_enabled() &&
                                hf::m56::exl3_opt1_m_eligible(MCAP, hf::m56::m56_fast_path_enabled()) &&
                                (FF & 127) == 0) {
                                exl3_splitk_f32_lds_kernel<B, 8, false, false, NT, true, true, false, MCAP, false, false, true><<<g1, 256, smem1, stream>>>(
                                    x_f32, nullptr, w1.trellis, w1.suh, w1.svh, partials, nullptr, a1_rot, w2.suh, clamp_scale, M, K1, FF, kg1, d_early_stop, done_bank);
                                return;
                            }
                            const hf::exl3_pipe_w92::SplitkPipeQuery pq{
                                /*opt1=*/false,
                                /*pipe_w85=*/exl3_splitk_pipe_enabled(),
                                /*pipe_w92=*/exl3_splitk_pipe_w92_enabled(),
                                /*nt=*/NT,
                                /*need_tail=*/false,
                                /*need_lora=*/false,
                                /*exact_n128=*/((FF & 127) == 0),
                                /*bits=*/B,
                                /*m_cap=*/MCAP,
                                /*m_eq_1=*/false
                            };
                            if (hf::exl3_pipe_w92::use_w85_pipe_kernel(pq)) {
                                exl3_splitk_f32_lds_kernel<B, 8, false, false, NT, true, true, false, MCAP, false, false, false, false, true><<<g1, 256, smem1, stream>>>(
                                    x_f32, nullptr, w1.trellis, w1.suh, w1.svh, partials, nullptr, a1_rot, w2.suh, clamp_scale, M, K1, FF, kg1, d_early_stop, done_bank);
                                return;
                            }
                        }
#endif
                        exl3_splitk_f32_lds_kernel<B, 8, false, false, NT, true,  true, false, MCAP><<<g1, 256, smem1, stream>>>(
                            x_f32, nullptr, w1.trellis, w1.suh, w1.svh, partials, nullptr, a1_rot, w2.suh, clamp_scale, M, K1, FF, kg1, d_early_stop, done_bank);
                    }
                });
            }
        } else {
            if (M == 1) {
                exl3_splitk_f32_lds_kernel<B, 4, true,  true,  NT, false, false, false><<<g1, 128, smem1, stream>>>(
                    x_f32, nullptr, w1.trellis, w1.suh, w1.svh, partials, nullptr, nullptr, nullptr, 0.0f, 1, K1, FF, kg1, d_early_stop);
            } else {
                exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
                    exl3_splitk_f32_lds_kernel<B, 4, true,  false, NT, false, false, false, MCAP><<<g1, 128, smem1, stream>>>(
                        x_f32, nullptr, w1.trellis, w1.suh, w1.svh, partials, nullptr, nullptr, nullptr, 0.0f, M, K1, FF, kg1, d_early_stop);
                });
            }
        }
    };
    if (nt) launch_w1.template operator()<true>();
    else    launch_w1.template operator()<false>();
}

template<int B>
static void submit_exl3_ffn_w2_impl(const Exl3VerifyFfnW2Args& args) {
    const auto& [w2, a1_rot, partials, y_f32, FF, N2, g2, smem2, kg2, nw2, M, nt, fused_reduce, use_hip_dot2, d_early_stop, done_bank, stream, sum_in_order] = args;
    LoraTail order;
    order.kind = sum_in_order ? LoraTail::InOrder : 0;
    auto launch_w2 = [&]<bool NT>() {
        if (fused_reduce) {
            if (M == 1) {
                launch_exl3_splitk_nw8_f32<B, true, NT, true, 0>(
                    g2, smem2, stream, nullptr, a1_rot, w2.trellis, nullptr, w2.svh, partials, y_f32, 1, FF, N2, kg2, d_early_stop, done_bank, order);
            } else {
                exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
#if defined(__HIP_PLATFORM_AMD__)
                    if (nw2 == 4) {
                        exl3_splitk_f32_lds_kernel<B, 4, true, false, NT, true,  false, true, MCAP><<<g2, 128, smem2, stream>>>(
                            nullptr, a1_rot, w2.trellis, nullptr, w2.svh, partials, y_f32, nullptr, nullptr, 0.0f, M, FF, N2, kg2, d_early_stop, done_bank);
                    } else
#endif
                    {
                        launch_exl3_splitk_nw8_f32<B, false, NT, true, MCAP>(
                            g2, smem2, stream, nullptr, a1_rot, w2.trellis, nullptr, w2.svh, partials, y_f32, M, FF, N2, kg2, d_early_stop, done_bank, order);
                    }
                });
            }
        } else {
            if (M == 1) {
                exl3_splitk_f32_lds_kernel<B, 4, true, true,  NT, false, false, true><<<g2, 128, smem2, stream>>>(
                    nullptr, a1_rot, w2.trellis, nullptr, w2.svh, partials, nullptr, nullptr, nullptr, 0.0f, 1, FF, N2, kg2, d_early_stop);
            } else {
                exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
                    exl3_splitk_f32_lds_kernel<B, 4, true, false, NT, false, false, true, MCAP><<<g2, 128, smem2, stream>>>(
                        nullptr, a1_rot, w2.trellis, nullptr, w2.svh, partials, nullptr, nullptr, nullptr, 0.0f, M, FF, N2, kg2, d_early_stop);
                });
            }
        }
    };
    if (nt) launch_w2.template operator()<true>();
    else    launch_w2.template operator()<false>();
}

template<int B>
static void submit_exl3_rmsnorm_w85_impl(const Exl3VerifyRmsnormW85Args& args) {
#if defined(__HIP_PLATFORM_AMD__)
    const auto& [w, x_in_f32, norm_w_f32, eps, partials, y_f32, K, N, grid, smem_x, k_grid, M, nt, use_hip_dot2, d_early_stop, done_bank, stream] = args;
    auto launch_rn = [&]<bool NT>() {
        exl3_dispatch_hip_mcap(M, use_hip_dot2, [&]<int MCAP>() {
            if constexpr ((B == 4 || B == 5 || B == 8) && MCAP >= 2 && MCAP <= 6) {
                launch_exl3_splitk_nw8_f32<B, false, NT, false, MCAP, true>(
                    grid, smem_x, stream, x_in_f32, nullptr, w.trellis, w.suh, w.svh,
                    partials, y_f32, M, K, N, k_grid, d_early_stop, done_bank,
                    LoraTail{}, norm_w_f32, eps);
            }
        });
    };
    if (nt) launch_rn.template operator()<true>();
    else    launch_rn.template operator()<false>();
#else
    (void)args;
#endif
}
#endif

} // namespace hf
