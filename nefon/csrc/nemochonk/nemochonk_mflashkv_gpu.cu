// ============================================================================
// Wave-79: mFlashKV-GPU (4-Way Set-Associative Pure-GPU CLOCK VRAM KV Cache)
//        + Fused EDEN-K4V2 / Uniform-K4V2 -> BF16 Pre-Dequant Gather
//
// Strict compliance:
//   - 0 CPU syncs, 0 cudaMemcpyAsync, 0 cudaMemsetAsync
//   - 0 mutable __device__ globals
//   - 0 Arg::Opaque parameters (every kernel arg is a primitive scalar or
//     single-level pointer -> hf::any_order::parse_signature() clean!)
//   - 0/0 VGPR/scratch spills and 0 live VOPD hazards targeted on gfx1100
//   - Exact 16-B coalesced global_load_b128 ... slc dlc on pinned DDR5 misses
// ============================================================================

#define NEFON_MFLASHKV_GPU_WITH_RUNTIME 1
#include "nemochonk_mflashkv_gpu.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace mflashkv_gpu {
namespace {

// Scalar-L0 early exit matching nemochonk_kernels.cuh MEGA_EARLY_EXIT_IF_STOPPED.
__device__ __forceinline__ bool mf_should_early_exit(const int32_t* d_early_stop) noexcept {
    if (d_early_stop == nullptr) return false;
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    const int st = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(const_cast<int32_t*>(d_early_stop), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    return st != 0;
#else
    return *reinterpret_cast<const volatile int32_t*>(d_early_stop) != 0;
#endif
}

// Agent-scoped atomic helpers (clean L2/MALL visibility on RDNA3 gfx1100).
__device__ __forceinline__ uint32_t mf_load_u32_acq(const uint32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ int32_t mf_load_i32_acq(const int32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<int32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile int32_t*>(p);
#endif
}

__device__ __forceinline__ uint32_t mf_load_u32_rlx(const uint32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void mf_store_u32_rel(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__)
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void mf_store_u32_rlx(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void mf_store_i32_rlx(int32_t* p, int32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *reinterpret_cast<volatile int32_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t mf_atomic_add_u32_acq_rel(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ int32_t mf_atomic_add_i32_rlx(int32_t* p, int32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ uint32_t mf_atomic_cas_u32(uint32_t* p, uint32_t expected, uint32_t desired) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    uint32_t exp = expected;
    __scoped_atomic_compare_exchange_n(
        p, &exp, desired, /*weak=*/false,
        __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return exp;
#else
    return atomicCAS(p, expected, desired);
#endif
}

__device__ __forceinline__ uint32_t mf_ballot_sync(uint32_t pred) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

__device__ __forceinline__ uint32_t mf_shfl_u32(uint32_t v, int src_lane) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}

__device__ __forceinline__ float mf_shfl_xor_f32(float v, int mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#endif
}

// Coalesced 16-B streaming load from pinned DDR5 bypassing GL0/GL2 so cold misses
// never thrash MALL/L2.
// Wave-81 B1 FIX: NEVER use raw __asm__("global_load_b128 ...") on gfx1100!
// LLVM SIInsertWaitcnts treats INLINEASM as 0-latency and omits s_waitcnt vmcnt(0)
// before global_store_b128 / dequant consumers (and "=v" without earlyclobber aliases
// the 64-bit source pointer into v[0:3]), causing silent corruption on every miss.
// __builtin_nontemporal_load emits a real hardware nontemporal global_load_b128 with
// full compiler waitcnt tracking and register interference (matching w78_ld_u4_nt).
__device__ __forceinline__ uint4 mf_ld_u4_slc_dlc(const uint4* ptr) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    using u32x4_gp = const __attribute__((address_space(1))) u32x4_t*;
    const u32x4_t v = __builtin_nontemporal_load(
        reinterpret_cast<u32x4_gp>(reinterpret_cast<uintptr_t>(ptr)));
    return make_uint4(v.x, v.y, v.z, v.w);
#elif defined(__CUDA_ARCH__)
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 mf_ld_u4_ca(const uint4* ptr) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    using u32x4_gp = const __attribute__((address_space(1))) uint4*;
    return *reinterpret_cast<u32x4_gp>(reinterpret_cast<uintptr_t>(ptr));
#else
    return *ptr;
#endif
}

// Exact device lookup across 4 ways (lanes 0..3 read tags+meta in parallel).
// Returns matched way in [0..3], or -1 on miss. When update_meta == true,
// updates meta (ref=1, step_stamp) via CAS so concurrent hits never clobber
// an epoch change. Pass update_meta == false on dsa_read_only passes.
// When NOPE_FAS == true, preserves the 2-bit priority in meta[9:8] and stores
// 7-bit step_stamp in meta[7:1] (0 extra KV loads, 0 B extra slab VRAM).
template <bool NOPE_FAS = false>
__device__ __forceinline__ int mf_probe_4way_hit(
    const uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint32_t set_idx,
    uint32_t expected_tag,
    uint32_t cur_epoch,
    uint32_t cur_step_stamp,
    bool update_meta,
    int lane) noexcept
{
    const size_t base = static_cast<size_t>(set_idx) << 2;
    bool hit = false;
    uint32_t old_meta = 0u;
    if (lane < 4) {
        const uint32_t t = mf_load_u32_rlx(tags_l + base + lane);
        if (t == expected_tag) {
            old_meta = mf_load_u32_rlx(meta_l + base + lane);
            if (meta_epoch(old_meta) == cur_epoch) {
                hit = true;
            }
        }
    }
    const uint32_t mask = mf_ballot_sync(hit ? 1u : 0u);
    if (mask == 0u) return -1;
    const int way = __ffs(mask) - 1;
    if (update_meta && lane == way) {
        const uint32_t desired = NOPE_FAS
            ? pack_meta_prio(cur_epoch, cur_step_stamp, meta_prio(old_meta), 1u)
            : pack_meta(cur_epoch, cur_step_stamp, 1u);
        if (old_meta != desired) {
            (void)mf_atomic_cas_u32(meta_l + base + way, old_meta, desired);
        }
    }
    return way;
}

// Wave-84 Track C: Compute 2-bit NoPE-FAS-KV priority (0..3) directly on the
// already-loaded K4V2 row (15 uint4 words held in lanes 0..14 registers).
// Because (FWHT_256 * D_l) is orthogonal, <k_raw, u_l> == <k_rot, FWHT_256(D_l * u_l)>,
// so ZERO inverse WHT and ZERO extra global KV loads are needed!
// MUST be called uniformly by all 32 lanes of the warp.
template <bool EDEN_MODE>
__device__ __forceinline__ uint32_t mf_compute_k4v2_nope_fas_prio(
    uint4 u,
    const float* __restrict__ nope_fas_u,
    uint32_t layer_id,
    int lane) noexcept
{
    const int k_src = lane >> 2; // 0..7
    const uint32_t kx = mf_shfl_u32(u.x, k_src);
    const uint32_t ky = mf_shfl_u32(u.y, k_src);
    const uint32_t kz = mf_shfl_u32(u.z, k_src);
    const uint32_t kw = mf_shfl_u32(u.w, k_src);
    const uint32_t k_raw = (lane & 2) ? ((lane & 1) ? kw : kz) : ((lane & 1) ? ky : kx);

    uint16_t ks_bits = 0u;
    if constexpr (EDEN_MODE) {
        ks_bits = static_cast<uint16_t>(mf_shfl_u32(u.x, 12) & 0xFFFFu);
    } else {
        const uint32_t s0 = mf_shfl_u32(u.x, 12);
        const uint32_t s1 = mf_shfl_u32(u.y, 12);
        const uint32_t s2 = mf_shfl_u32(u.z, 12);
        const uint32_t s3 = mf_shfl_u32(u.w, 12);
        const int g = lane >> 2;
        const uint32_t sp = (g & 4) ? ((g & 2) ? s3 : s2) : ((g & 2) ? s1 : s0);
        ks_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
    }

    float ks = fp16_bits_to_f32(ks_bits);
    if constexpr (EDEN_MODE) {
        if (!isfinite(ks)) ks = 0.0f;
    }

    const float4* u_row4 = reinterpret_cast<const float4*>(
        nope_fas_u + static_cast<size_t>(layer_id) * static_cast<size_t>(kHeadDim) + static_cast<size_t>(lane << 3));
    const float4 u0 = u_row4[0];
    const float4 u1 = u_row4[1];

    float acc = 0.0f;
    if constexpr (EDEN_MODE) {
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 0) & 0xFu] * ks, u0.x, acc);
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 4) & 0xFu] * ks, u0.y, acc);
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 8) & 0xFu] * ks, u0.z, acc);
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 12) & 0xFu] * ks, u0.w, acc);
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 16) & 0xFu] * ks, u1.x, acc);
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 20) & 0xFu] * ks, u1.y, acc);
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 24) & 0xFu] * ks, u1.z, acc);
        acc = fmaf(kEdenLloydMax4b[(k_raw >> 28) & 0xFu] * ks, u1.w, acc);
    } else {
        acc = fmaf((static_cast<float>((k_raw >> 0) & 0xFu) - 8.0f) * ks, u0.x, acc);
        acc = fmaf((static_cast<float>((k_raw >> 4) & 0xFu) - 8.0f) * ks, u0.y, acc);
        acc = fmaf((static_cast<float>((k_raw >> 8) & 0xFu) - 8.0f) * ks, u0.z, acc);
        acc = fmaf((static_cast<float>((k_raw >> 12) & 0xFu) - 8.0f) * ks, u0.w, acc);
        acc = fmaf((static_cast<float>((k_raw >> 16) & 0xFu) - 8.0f) * ks, u1.x, acc);
        acc = fmaf((static_cast<float>((k_raw >> 20) & 0xFu) - 8.0f) * ks, u1.y, acc);
        acc = fmaf((static_cast<float>((k_raw >> 24) & 0xFu) - 8.0f) * ks, u1.z, acc);
        acc = fmaf((static_cast<float>((k_raw >> 28) & 0xFu) - 8.0f) * ks, u1.w, acc);
    }

    acc += mf_shfl_xor_f32(acc, 16);
    acc += mf_shfl_xor_f32(acc, 8);
    acc += mf_shfl_xor_f32(acc, 4);
    acc += mf_shfl_xor_f32(acc, 2);
    acc += mf_shfl_xor_f32(acc, 1);
    return nope_fas_score_to_prio2(fabsf(acc));
}

// Exact self-inverse orthonormal FWHT-256 across one Wave32 (8 dims/lane, 0 B LDS).
// Matches nemochonk_kernels.cu:15165-15201 verbatim.
__device__ __forceinline__ void mf_wht256_warp_inplace(float v[8], int lane) noexcept {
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
            const float peer = mf_shfl_xor_f32(v[j], mask);
            v[j] = peer + sign * v[j];
        }
    }
    constexpr float kInvSqrt256 = 0.0625f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= kInvSqrt256;
    }
}

__device__ __forceinline__ void mf_apply_signs_8(float v[8], uint8_t sign_byte) noexcept {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float s = ((sign_byte >> j) & 1u) ? 1.0f : -1.0f;
        v[j] *= s;
    }
}

__device__ __forceinline__ uint4 mf_pack8_f32_to_bf16_u4(const float v[8]) noexcept {
    const uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_rne_bits(v[0]))
                      | (static_cast<uint32_t>(f32_to_bf16_rne_bits(v[1])) << 16);
    const uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_rne_bits(v[2]))
                      | (static_cast<uint32_t>(f32_to_bf16_rne_bits(v[3])) << 16);
    const uint32_t p2 = static_cast<uint32_t>(f32_to_bf16_rne_bits(v[4]))
                      | (static_cast<uint32_t>(f32_to_bf16_rne_bits(v[5])) << 16);
    const uint32_t p3 = static_cast<uint32_t>(f32_to_bf16_rne_bits(v[6]))
                      | (static_cast<uint32_t>(f32_to_bf16_rne_bits(v[7])) << 16);
    return make_uint4(p0, p1, p2, p3);
}

// Extracts lane's 4-bit K word, 2-bit V word, and FP16 scale/offset bits from the
// 15 uint4 words already held in registers by lanes 0..14 (0 extra global loads, 0 LDS!).
template <bool EDEN_UNBIASED>
__device__ __forceinline__ void mf_dequant_store_kv_bf16_from_u4(
    uint4 u,
    int lane,
    uint32_t layer_idx,
    bool inverse_wht_to_orig,
    uint4* __restrict__ k_dst_u4,
    uint4* __restrict__ v_dst_u4) noexcept
{
    const int k_src = lane >> 2; // 0..7
    const uint32_t kx = mf_shfl_u32(u.x, k_src);
    const uint32_t ky = mf_shfl_u32(u.y, k_src);
    const uint32_t kz = mf_shfl_u32(u.z, k_src);
    const uint32_t kw = mf_shfl_u32(u.w, k_src);
    const uint32_t k_raw = (lane & 2) ? ((lane & 1) ? kw : kz) : ((lane & 1) ? ky : kx);

    uint16_t ks_bits = 0u;
    if constexpr (EDEN_UNBIASED) {
        ks_bits = static_cast<uint16_t>(mf_shfl_u32(u.x, 12) & 0xFFFFu);
    } else {
        const uint32_t s0 = mf_shfl_u32(u.x, 12);
        const uint32_t s1 = mf_shfl_u32(u.y, 12);
        const uint32_t s2 = mf_shfl_u32(u.z, 12);
        const uint32_t s3 = mf_shfl_u32(u.w, 12);
        const int g = lane >> 2;
        const uint32_t sp = (g & 4) ? ((g & 2) ? s3 : s2) : ((g & 2) ? s1 : s0);
        ks_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
    }

    // Dequant & store K first to keep live VGPR footprint tiny (0/0 spills).
    {
        float k_f[8];
        float ks = fp16_bits_to_f32(ks_bits);
        if constexpr (EDEN_UNBIASED) {
            if (!isfinite(ks)) ks = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_f[i] = kEdenLloydMax4b[(k_raw >> (i * 4)) & 0xFu] * ks;
            }
            if (inverse_wht_to_orig) {
                mf_wht256_warp_inplace(k_f, lane);
                const uint8_t k_sign = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);
                mf_apply_signs_8(k_f, k_sign);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t nib = (k_raw >> (i * 4)) & 0xFu;
                k_f[i] = (static_cast<float>(nib) - 8.0f) * ks;
            }
        }
        k_dst_u4[lane] = mf_pack8_f32_to_bf16_u4(k_f);
    }

    const int v_src = 8 + (lane >> 3); // 8..11
    const uint32_t vx = mf_shfl_u32(u.x, v_src);
    const uint32_t vy = mf_shfl_u32(u.y, v_src);
    const uint32_t vz = mf_shfl_u32(u.z, v_src);
    const uint32_t vw = mf_shfl_u32(u.w, v_src);
    const uint32_t v_pair = (lane & 4) ? ((lane & 2) ? vw : vz) : ((lane & 2) ? vy : vx);
    const uint16_t v_raw = static_cast<uint16_t>((lane & 1) ? (v_pair >> 16) : (v_pair & 0xFFFFu));

    uint16_t vs_bits = 0u;
    uint16_t vz_bits = 0u;
    if constexpr (EDEN_UNBIASED) {
        vs_bits = static_cast<uint16_t>(mf_shfl_u32(u.x, 13) & 0xFFFFu);
    } else {
        const uint32_t s0 = mf_shfl_u32(u.x, 13);
        const uint32_t s1 = mf_shfl_u32(u.y, 13);
        const uint32_t s2 = mf_shfl_u32(u.z, 13);
        const uint32_t s3 = mf_shfl_u32(u.w, 13);
        const uint32_t z0 = mf_shfl_u32(u.x, 14);
        const uint32_t z1 = mf_shfl_u32(u.y, 14);
        const uint32_t z2 = mf_shfl_u32(u.z, 14);
        const uint32_t z3 = mf_shfl_u32(u.w, 14);
        const int g = lane >> 2;
        const uint32_t sp = (g & 4) ? ((g & 2) ? s3 : s2) : ((g & 2) ? s1 : s0);
        const uint32_t zp = (g & 4) ? ((g & 2) ? z3 : z2) : ((g & 2) ? z1 : z0);
        vs_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
        vz_bits = static_cast<uint16_t>((g & 1) ? (zp >> 16) : (zp & 0xFFFFu));
    }

    {
        float v_f[8];
        float vs = fp16_bits_to_f32(vs_bits);
        if constexpr (EDEN_UNBIASED) {
            if (!isfinite(vs)) vs = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v_f[i] = kEdenLloydMax2b[(v_raw >> (i * 2)) & 0x3u] * vs;
            }
            if (inverse_wht_to_orig) {
                mf_wht256_warp_inplace(v_f, lane);
                const uint8_t v_sign = eden_rademacher_byte(layer_idx, kEdenRoleValue, lane);
                mf_apply_signs_8(v_f, v_sign);
            }
        } else {
            const float vz_f = fp16_bits_to_f32(vz_bits);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t code = (v_raw >> (i * 2)) & 0x3u;
                v_f[i] = fmaf(static_cast<float>(code), vs, vz_f);
            }
        }
        v_dst_u4[lane] = mf_pack8_f32_to_bf16_u4(v_f);
    }
}

// ----------------------------------------------------------------------------
// Kernel 0: Pure-GPU zero-Memset initializer (tags, meta, clock_hand, ctrls)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void mflashkv_gpu_init_all_kernel(
    uint32_t* __restrict__ tags,
    uint32_t* __restrict__ meta,
    uint32_t* __restrict__ clock_hand,
    uint8_t* __restrict__ ctrl_raw,
    uint32_t total_lines,
    uint32_t total_sets,
    uint32_t num_layers)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < total_lines; i += stride) {
        tags[i] = 0u;
        meta[i] = 0u;
    }
    for (uint32_t s = tid; s < total_sets; s += stride) {
        clock_hand[s] = 0u;
    }
    MFlashKvLayerCtrl* ctrls = reinterpret_cast<MFlashKvLayerCtrl*>(ctrl_raw);
    for (uint32_t l = tid; l < num_layers; l += stride) {
        MFlashKvLayerCtrl& c = ctrls[l];
        c.epoch = 1u;
        c.step_seq = 0u;
        c.miss_cnt[0] = 0;
        c.miss_cnt[1] = 0;
        c.admit_done_cnt = 0u;
        c.force_miss = 0u;
        c.last_misses = 0u;
        c.miss_overflow_cnt = 0u;
        c.epoch_bumps = 0u;
        c.force_miss_skipped = 0u;
    }
}

// ----------------------------------------------------------------------------
// Kernel 1: O(1) epoch invalidation (1 thread per layer, NO 66 MiB memset!)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void mflashkv_gpu_bump_epoch_kernel(
    uint8_t* __restrict__ ctrl_raw,
    uint32_t first_layer,
    uint32_t count)
{
    const uint32_t i = threadIdx.x;
    if (blockIdx.x != 0u || i >= count) return;
    MFlashKvLayerCtrl* c = reinterpret_cast<MFlashKvLayerCtrl*>(ctrl_raw) + (first_layer + i);
    const uint32_t cur = c->epoch;
    if (cur == 0u || cur >= kMetaEpochMask) {
        c->epoch = 1u;
        c->force_miss = 1u; // lock-free per-owner slice wipe runs on next admit_misses
        c->force_miss_skipped = 0u;
    } else {
        c->epoch = cur + 1u;
    }
    c->step_seq = 0u;
    c->miss_cnt[0] = 0;
    c->miss_cnt[1] = 0;
    c->admit_done_cnt = 0u;
    c->epoch_bumps += 1u;
}

// ----------------------------------------------------------------------------
// Kernel 1b: 1-block O(1) range invalidation for [target_pos, target_pos + count)
// (count <= 8; 0 memcpy/memset, 0 Arg::Opaque, AQL-safe!)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void mflashkv_gpu_invalidate_range_kernel(
    uint32_t* __restrict__ tags_base,
    uint32_t* __restrict__ meta_base,
    uint32_t layer_mask,
    uint32_t num_layers,
    uint32_t lines_per_layer,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int32_t target_pos,
    int count)
{
    if (blockIdx.x != 0u) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int off  = lane >> 2; // 0..7 positions checked in parallel
    const int way  = lane & 3;  // 0..3 ways checked in parallel
    const int64_t pos64 = static_cast<int64_t>(target_pos) + static_cast<int64_t>(off);
    const bool active_pos = (off < count) &&
                            (pos64 >= 0LL) &&
                            (pos64 <= static_cast<int64_t>(kMaxCacheableRowIdx));
    const int32_t pos = active_pos ? static_cast<int32_t>(pos64) : 0;
    const uint32_t set_idx = active_pos ? hash_set(pos, sets_mask, sets_shift) : 0u;
    const size_t set_line_off = (static_cast<size_t>(set_idx) << 2) + static_cast<size_t>(way);

    for (uint32_t l = 0u; l < num_layers; ++l) {
        if ((layer_mask & (1u << l)) == 0u) continue;
        if (!active_pos) continue;
        const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(lines_per_layer) + set_line_off;
        const uint32_t expected_tag = pack_tag(l, pos);
        if (mf_load_u32_rlx(tags_base + idx) == expected_tag) {
            mf_store_u32_rel(tags_base + idx, 0u);
            mf_store_u32_rel(meta_base + idx, 0u);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Single-wave write-through for newly quantized K4V2 tokens (M <= 8)
// ----------------------------------------------------------------------------
template <uint32_t SLOT_U4, bool NOPE_FAS = false, bool EDEN_MODE = false>
__global__ __launch_bounds__(32)
void mflashkv_gpu_write_through_kernel(
    const uint4* __restrict__ kv_src_u4,
    uint4* __restrict__ pool_l_u4,
    uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint32_t* __restrict__ clock_l,
    uint8_t* __restrict__ ctrl_l_raw,
    uint32_t layer_id,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int host_past_len,
    const int32_t* __restrict__ d_past_len,
    int M,
    int max_seq_cap,
    const int32_t* __restrict__ d_early_stop,
    const int32_t* __restrict__ d_write_pos,
    const float* __restrict__ nope_fas_u)
{
    if (blockIdx.x != 0u || mf_should_early_exit(d_early_stop)) return;
    const int lane = static_cast<int>(threadIdx.x);
    MFlashKvLayerCtrl* ctrl = reinterpret_cast<MFlashKvLayerCtrl*>(ctrl_l_raw);
    const uint32_t cur_epoch = mf_load_u32_acq(&ctrl->epoch);
    const uint32_t cur_step_stamp = mf_load_u32_acq(&ctrl->step_seq) & (NOPE_FAS ? kMetaPrioStepMask : kMetaStepMask);
    if (cur_epoch == 0u || mf_load_u32_acq(&ctrl->force_miss) != 0u) return;

    const int base_pos = (d_past_len != nullptr) ? mf_load_i32_acq(d_past_len) : host_past_len;
    for (int m = 0; m < M; ++m) {
        // Wave-83 M2: avoid signed int32 overflow when base_pos + m approaches INT32_MAX.
        const int64_t pos64 = (d_write_pos != nullptr)
            ? static_cast<int64_t>(d_write_pos[m])
            : (static_cast<int64_t>(base_pos) + static_cast<int64_t>(m));
        if (pos64 < 0LL || pos64 > static_cast<int64_t>(kMaxCacheableRowIdx)) continue;
        const int32_t pos = static_cast<int32_t>(pos64);
        if (max_seq_cap > 0 && pos >= max_seq_cap) continue;

        const uint32_t set_idx = hash_set(pos, sets_mask, sets_shift);
        const uint32_t expected_tag = pack_tag(layer_id, pos);
        const size_t line_base = static_cast<size_t>(set_idx) << 2;

        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (lane < static_cast<int>(SLOT_U4)) {
            v = mf_ld_u4_ca(kv_src_u4 + (static_cast<size_t>(pos) << 4) + lane);
        }
        uint32_t prio = 0u;
        if constexpr (NOPE_FAS) {
            prio = mf_compute_k4v2_nope_fas_prio<EDEN_MODE>(v, nope_fas_u, layer_id, lane);
        }

        uint32_t victim_packed = 0u;
        if (lane == 0) {
            const uint32_t t0 = tags_l[line_base + 0], t1 = tags_l[line_base + 1];
            const uint32_t t2 = tags_l[line_base + 2], t3 = tags_l[line_base + 3];
            uint32_t m0 = meta_l[line_base + 0], m1 = meta_l[line_base + 1];
            uint32_t m2 = meta_l[line_base + 2], m3 = meta_l[line_base + 3];
            uint32_t hand = clock_l[set_idx];
            bool already = false;
            const uint32_t victim = NOPE_FAS
                ? priority_clock_select_victim_regs(
                      t0, t1, t2, t3, m0, m1, m2, m3, hand, expected_tag, cur_epoch, cur_step_stamp, prio, already)
                : clock_select_victim_regs(
                      t0, t1, t2, t3, m0, m1, m2, m3, hand, expected_tag, cur_epoch, cur_step_stamp, already);
            meta_l[line_base + 0] = m0; meta_l[line_base + 1] = m1;
            meta_l[line_base + 2] = m2; meta_l[line_base + 3] = m3;
            clock_l[set_idx] = hand;
            victim_packed = victim;
        }
        const uint32_t victim = mf_shfl_u32(victim_packed, 0);

        if (lane < static_cast<int>(SLOT_U4)) {
            pool_l_u4[(line_base + victim) * SLOT_U4 + lane] = v;
        }
        __syncwarp();
        if (lane == 0) {
            tags_l[line_base + victim] = expected_tag;
            meta_l[line_base + victim] = NOPE_FAS
                ? pack_meta_prio(cur_epoch, cur_step_stamp, prio, 1u)
                : pack_meta(cur_epoch, cur_step_stamp, 1u);
        }
        __syncwarp();
    }
}

// ----------------------------------------------------------------------------
// Wave-81 Astra W81-01 fix: race-free, divergence-free CTA LDS miss-batch flush.
// All 3 __syncthreads() are unconditional across all 256 threads in the CTA.
// Only thread 0 reads/resets s_miss_cnt and publishes immutable s_flush_cnt + s_global_base
// between Barrier 1 and Barrier 2, so slower waves can NEVER observe s_miss_cnt == 0 early
// or skip an inner barrier.
// ----------------------------------------------------------------------------
template <int MISS_BATCH_CAP>
__device__ __forceinline__ void mf_flush_cta_misses(
    uint2* s_miss_buf,
    int32_t* s_miss_cnt,
    int32_t* s_flush_cnt,
    int32_t* s_global_base,
    int32_t* global_miss_cnt,
    uint2* miss_list_l,
    int max_misses) noexcept
{
    // Unconditional barrier 1: all prior atomicAdd(s_miss_cnt, 1) and s_miss_buf[] writes visible.
    __syncthreads();
    if (threadIdx.x == 0u) {
        const int32_t raw_cnt = *s_miss_cnt;
        const int32_t n_snap = (raw_cnt <= 0)
            ? 0
            : ((raw_cnt > MISS_BATCH_CAP) ? MISS_BATCH_CAP : raw_cnt);
        *s_flush_cnt = n_snap;
        *s_global_base = (n_snap > 0)
            ? mf_atomic_add_i32_rlx(global_miss_cnt, n_snap)
            : 0;
        *s_miss_cnt = 0;
    }
    // Unconditional barrier 2: immutable s_flush_cnt, s_global_base, and s_miss_cnt=0 visible to all waves.
    __syncthreads();
    const int32_t n_local = *s_flush_cnt;
    const int32_t g_base = *s_global_base;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < n_local) {
        const int64_t m_idx = static_cast<int64_t>(g_base) + static_cast<int64_t>(tid);
        if (m_idx >= 0 && m_idx < static_cast<int64_t>(max_misses)) {
            miss_list_l[static_cast<size_t>(m_idx)] = s_miss_buf[tid];
        }
    }
    // Unconditional barrier 3: all reads of s_miss_buf/s_flush_cnt/s_global_base finish before reuse.
    __syncthreads();
}

// ----------------------------------------------------------------------------
// Kernel 3: Phase-1 probe + gather (strictly READ-ONLY on kv_pool/tags/clock!)
// ----------------------------------------------------------------------------
template <uint32_t SLOT_U4, bool NOPE_FAS = false>
__global__ __launch_bounds__(256)
void mflashkv_gpu_probe_gather_kernel(
    const uint4* __restrict__ kv_src_u4,
    const uint4* __restrict__ pool_l_u4,
    const uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint2* __restrict__ miss_list_l,
    uint8_t* __restrict__ ctrl_l_raw,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_union_count,
    uint4* __restrict__ d_compact_u4,
    int32_t* __restrict__ d_out_id_topk,
    uint32_t layer_id,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int max_union_slots,
    int max_seq_cap,
    int max_misses,
    int record_misses_flag,
    int fixed_count,
    const int32_t* __restrict__ d_past_len,
    int host_past_len_plus_m,
    const int32_t* __restrict__ d_early_stop)
{
    if (mf_should_early_exit(d_early_stop)) return;
    const int raw_n = (d_union_count != nullptr)
        ? mf_load_i32_acq(d_union_count)
        : ((fixed_count >= 0) ? fixed_count : max_union_slots);
    const int n_sel = (raw_n <= 0) ? 0 : ((raw_n > max_union_slots) ? max_union_slots : raw_n);
    if (n_sel <= 0 && d_out_id_topk == nullptr) return;

    const bool has_d_past = (d_past_len != nullptr);
    const int32_t past_len_val = has_d_past ? mf_load_i32_acq(d_past_len) : 0;
    const bool has_host_seq = (!has_d_past) && (host_past_len_plus_m > 0);
    const bool record_misses = (record_misses_flag != 0);

    MFlashKvLayerCtrl* ctrl = reinterpret_cast<MFlashKvLayerCtrl*>(ctrl_l_raw);
    const uint32_t cur_epoch  = mf_load_u32_acq(&ctrl->epoch);
    const uint32_t cur_step   = mf_load_u32_acq(&ctrl->step_seq);
    const uint32_t parity     = cur_step & 1u;
    const uint32_t step_stamp = cur_step & (NOPE_FAS ? kMetaPrioStepMask : kMetaStepMask);
    const bool force_miss     = (cur_epoch == 0u) || (mf_load_u32_acq(&ctrl->force_miss) != 0u);

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int slot_stride = static_cast<int>(gridDim.x) * 8;
    const int loop_limit = (d_out_id_topk != nullptr) ? max_union_slots : n_sel;

    // Wave-81 C2(a): CTA-level LDS miss batching (8 warps x 8 iters = <= 64 misses/flush).
    // Replaces up to 48-88 contended global atomics per CTA on ctrl->miss_cnt[parity]
    // with 1-2 batched global atomics and coalesced uint2 miss_list_l stores.
    constexpr int kMissBatchCap = 64;
    __shared__ uint2   s_miss_buf[kMissBatchCap];
    __shared__ int32_t s_miss_cnt;
    __shared__ int32_t s_flush_cnt;
    __shared__ int32_t s_global_base;
    if (record_misses) {
        if (threadIdx.x == 0u) {
            s_miss_cnt = 0;
            s_flush_cnt = 0;
            s_global_base = 0;
        }
        __syncthreads();
    }

    const auto flush_cta_misses = [&]() {
        mf_flush_cta_misses<kMissBatchCap>(
            s_miss_buf, &s_miss_cnt, &s_flush_cnt, &s_global_base,
            &ctrl->miss_cnt[parity], miss_list_l, max_misses);
    };

    int iter = 0;
    for (int cta_base = static_cast<int>(blockIdx.x) * 8; cta_base < loop_limit; cta_base += slot_stride, ++iter) {
        const int slot = cta_base + warp;
        if (slot < loop_limit) {
            const bool in_range = (slot < n_sel);
            const int32_t src_p = in_range ? d_unique_pos[slot] : -1;
            const bool in_seq = has_d_past
                ? (past_len_val >= 0 && src_p <= past_len_val)
                : (!has_host_seq || src_p < host_past_len_plus_m);
            const bool valid = in_range &&
                               (src_p >= 0) &&
                               (max_seq_cap <= 0 || src_p < max_seq_cap) &&
                               in_seq;
            if (d_out_id_topk != nullptr && lane == 0) {
                d_out_id_topk[slot] = valid ? slot : -1;
            }
            if (valid) {
                const bool cacheable = row_idx_cacheable(src_p);
                int hit_way = -1;
                uint32_t set_idx = 0u;
                if (cacheable && !force_miss) {
                    set_idx = hash_set(src_p, sets_mask, sets_shift);
                    const uint32_t expected_tag = pack_tag(layer_id, src_p);
                    hit_way = mf_probe_4way_hit<NOPE_FAS>(tags_l, meta_l, set_idx, expected_tag, cur_epoch, step_stamp, record_misses, lane);
                }

                const size_t dst_row = static_cast<size_t>(slot) << 4;
                if (hit_way >= 0) {
                    if (lane < 16) {
                        uint4 v;
                        if (lane < static_cast<int>(SLOT_U4)) {
                            const size_t src_idx = ((static_cast<size_t>(set_idx) << 2) + hit_way) * SLOT_U4 + lane;
                            v = mf_ld_u4_ca(pool_l_u4 + src_idx);
                        } else {
                            v = make_uint4(0u, 0u, 0u, 0u);
                        }
                        d_compact_u4[dst_row + lane] = v;
                    }
                } else {
                    if (lane < 16) {
                        const uint4 v = mf_ld_u4_slc_dlc(kv_src_u4 + (static_cast<size_t>(src_p) << 4) + lane);
                        d_compact_u4[dst_row + lane] = v;
                    }
                    if (record_misses && cacheable && lane == 0) {
                        const int l_idx = atomicAdd(&s_miss_cnt, 1);
                        if (l_idx >= 0 && l_idx < kMissBatchCap) {
                            s_miss_buf[l_idx] = make_uint2(static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p));
                        } else {
                            const int m_idx = mf_atomic_add_i32_rlx(&ctrl->miss_cnt[parity], 1);
                            if (m_idx >= 0 && m_idx < max_misses) {
                                miss_list_l[m_idx] = make_uint2(static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p));
                            }
                        }
                    }
                }
            }
        }
        if (record_misses && ((iter & 7) == 7)) {
            flush_cta_misses();
        }
    }
    if (record_misses) {
        flush_cta_misses();
    }
}

// ----------------------------------------------------------------------------
// Kernel 4: Phase-2 deterministic set-modulo owner CLOCK admission
// (0 spinlocks, 0 torn 240-B rows, duplicate suppression, wraparound slice wipe)
// ----------------------------------------------------------------------------
template <uint32_t SLOT_U4, bool NOPE_FAS = false, bool EDEN_MODE = false>
__global__ __launch_bounds__(32)
void mflashkv_gpu_admit_misses_kernel(
    const uint4* __restrict__ d_compact_u4,
    const uint4* __restrict__ kv_src_u4,
    uint4* __restrict__ pool_l_u4,
    uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint32_t* __restrict__ clock_l,
    const uint2* __restrict__ miss_list_l,
    uint8_t* __restrict__ ctrl_l_raw,
    uint32_t layer_id,
    uint32_t sets_per_layer,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int max_union_slots,
    int max_seq_cap,
    int max_misses,
    const int32_t* __restrict__ d_early_stop,
    const float* __restrict__ nope_fas_u)
{
    const bool early_stop = mf_should_early_exit(d_early_stop);
    const int lane = static_cast<int>(threadIdx.x);
    const uint32_t owner_id = blockIdx.x;
    const uint32_t owner_cnt = gridDim.x;
    const uint32_t owner_mask = owner_cnt - 1u;

    MFlashKvLayerCtrl* ctrl = reinterpret_cast<MFlashKvLayerCtrl*>(ctrl_l_raw);
    const uint32_t cur_epoch      = mf_load_u32_acq(&ctrl->epoch);
    const uint32_t cur_step       = mf_load_u32_acq(&ctrl->step_seq);
    const uint32_t parity         = cur_step & 1u;
    const uint32_t cur_step_stamp = cur_step & (NOPE_FAS ? kMetaPrioStepMask : kMetaStepMask);
    const bool force_miss         = (mf_load_u32_acq(&ctrl->force_miss) != 0u);
    const int32_t raw_miss        = mf_load_i32_acq(&ctrl->miss_cnt[parity]);
    const int n_miss = (raw_miss <= 0) ? 0 : ((raw_miss > max_misses) ? max_misses : raw_miss);

    // 1-in-4.19M epoch wraparound: each owner wipes its own disjoint set slice.
    // On early_stop, skip writes and latch force_miss_skipped so the final block
    // does NOT clear ctrl->force_miss until a full non-stopped wipe completes.
    if (force_miss) {
        if (!early_stop) {
            for (uint32_t s = owner_id; s < sets_per_layer; s += owner_cnt) {
                if (lane < 4) {
                    tags_l[(static_cast<size_t>(s) << 2) + lane] = 0u;
                    meta_l[(static_cast<size_t>(s) << 2) + lane] = 0u;
                }
                if (lane == 0) {
                    clock_l[s] = 0u;
                }
            }
            __syncwarp();
        } else if (lane == 0) {
            mf_store_u32_rlx(&ctrl->force_miss_skipped, 1u);
        }
    }

    if (!early_stop && cur_epoch != 0u && n_miss > 0) {
        // Wave-81 C2(b): 32-lane coalesced miss-list filtering.
        // All 32 lanes load 32 uint2 entries in parallel, test owner match via
        // mf_ballot_sync, skip empty 32-entry chunks in 1 cycle (~88% @ G=256),
        // and admit matching entries in strictly ascending index order (__ffs) ->
        // 100% bit-identical CLOCK hand evolution and victim selection.
        for (int base_i = 0; base_i < n_miss; base_i += 32) {
            const int idx = base_i + lane;
            uint32_t lane_slot = 0u;
            int32_t  lane_src_p = -1;
            uint32_t lane_set = 0u;
            bool lane_mine = false;
            if (idx < n_miss) {
                const uint2 entry = miss_list_l[idx];
                lane_slot  = entry.x;
                lane_src_p = static_cast<int32_t>(entry.y);
                if (row_idx_cacheable(lane_src_p) && (max_seq_cap <= 0 || lane_src_p < max_seq_cap)) {
                    lane_set = hash_set(lane_src_p, sets_mask, sets_shift);
                    lane_mine = ((lane_set & owner_mask) == owner_id);
                }
            }
            uint32_t match_mask = mf_ballot_sync(lane_mine ? 1u : 0u);
            while (match_mask != 0u) {
                const int b = __ffs(static_cast<int>(match_mask)) - 1;
                match_mask &= (match_mask - 1u);
                const int32_t  slot    = static_cast<int32_t>(mf_shfl_u32(lane_slot, b));
                const int32_t  src_p   = static_cast<int32_t>(mf_shfl_u32(static_cast<uint32_t>(lane_src_p), b));
                const uint32_t set_idx = mf_shfl_u32(lane_set, b);

                const uint32_t expected_tag = pack_tag(layer_id, src_p);
                const size_t line_base = static_cast<size_t>(set_idx) << 2;

                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                uint32_t prio = 0u;
                if constexpr (NOPE_FAS) {
                    if (lane < static_cast<int>(SLOT_U4)) {
                        if (d_compact_u4 != nullptr && slot >= 0 && slot < max_union_slots) {
                            v = mf_ld_u4_ca(d_compact_u4 + (static_cast<size_t>(slot) << 4) + lane);
                        } else {
                            v = mf_ld_u4_slc_dlc(kv_src_u4 + (static_cast<size_t>(src_p) << 4) + lane);
                        }
                    }
                    prio = mf_compute_k4v2_nope_fas_prio<EDEN_MODE>(v, nope_fas_u, layer_id, lane);
                }

                uint32_t decision = 0u; // bit 2 = skip_copy, bits [1:0] = victim
                if (lane == 0) {
                    const uint32_t t0 = tags_l[line_base + 0], t1 = tags_l[line_base + 1];
                    const uint32_t t2 = tags_l[line_base + 2], t3 = tags_l[line_base + 3];
                    uint32_t m0 = meta_l[line_base + 0], m1 = meta_l[line_base + 1];
                    uint32_t m2 = meta_l[line_base + 2], m3 = meta_l[line_base + 3];
                    uint32_t hand = clock_l[set_idx];
                    bool already = false;
                    const uint32_t victim = NOPE_FAS
                        ? priority_clock_select_victim_regs(
                              t0, t1, t2, t3, m0, m1, m2, m3, hand, expected_tag, cur_epoch, cur_step_stamp, prio, already)
                        : clock_select_victim_regs(
                              t0, t1, t2, t3, m0, m1, m2, m3, hand, expected_tag, cur_epoch, cur_step_stamp, already);
                    meta_l[line_base + 0] = m0; meta_l[line_base + 1] = m1;
                    meta_l[line_base + 2] = m2; meta_l[line_base + 3] = m3;
                    clock_l[set_idx] = hand;
                    decision = (already ? 4u : 0u) | (victim & 3u);
                }
                decision = mf_shfl_u32(decision, 0);
                if ((decision & 4u) != 0u) continue;
                const uint32_t victim = decision & 3u;

                if (lane < static_cast<int>(SLOT_U4)) {
                    if constexpr (!NOPE_FAS) {
                        if (d_compact_u4 != nullptr && slot >= 0 && slot < max_union_slots) {
                            v = mf_ld_u4_ca(d_compact_u4 + (static_cast<size_t>(slot) << 4) + lane);
                        } else {
                            v = mf_ld_u4_slc_dlc(kv_src_u4 + (static_cast<size_t>(src_p) << 4) + lane);
                        }
                    }
                    pool_l_u4[(line_base + victim) * SLOT_U4 + lane] = v;
                }
                __syncwarp();
                if (lane == 0) {
                    tags_l[line_base + victim] = expected_tag;
                    meta_l[line_base + victim] = NOPE_FAS
                        ? pack_meta_prio(cur_epoch, cur_step_stamp, prio, 1u)
                        : pack_meta(cur_epoch, cur_step_stamp, 1u);
                }
                __syncwarp();
            }
        }
    }

    // Release-acquire completion barrier across owner blocks: ALWAYS executes
    // even when early_stop == true so admit_done_cnt / miss_cnt[parity] /
    // step_seq can NEVER skew or leak stale miss lists across steps!
    if (lane == 0) {
        const uint32_t done = mf_atomic_add_u32_acq_rel(&ctrl->admit_done_cnt, 1u) + 1u;
        if (done == owner_cnt) {
            if (!early_stop) {
                ctrl->last_misses = static_cast<uint32_t>(n_miss);
                if (raw_miss > max_misses) {
                    ctrl->miss_overflow_cnt += 1u;
                }
            } else {
                ctrl->last_misses = 0u;
            }
            mf_store_i32_rlx(&ctrl->miss_cnt[parity], 0);
            mf_store_u32_rlx(&ctrl->admit_done_cnt, 0u);
            if (force_miss) {
                const uint32_t skipped = mf_load_u32_rlx(&ctrl->force_miss_skipped);
                mf_store_u32_rlx(&ctrl->force_miss_skipped, 0u);
                if (skipped == 0u) {
                    mf_store_u32_rlx(&ctrl->force_miss, 0u);
                }
            }
            mf_store_u32_rel(&ctrl->step_seq, cur_step + 1u);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 5: Fused Phase-1 cache probe + slc/dlc miss + bit-exact K4V2/EDEN -> BF16
// ----------------------------------------------------------------------------
template <uint32_t SLOT_U4, bool EDEN_UNBIASED, bool NOPE_FAS = false>
__global__ __launch_bounds__(256)
void mflashkv_gpu_probe_gather_dequant_bf16_kernel(
    const uint4* __restrict__ kv_src_u4,
    const uint4* __restrict__ pool_l_u4,
    const uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint2* __restrict__ miss_list_l,
    uint8_t* __restrict__ ctrl_l_raw,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_union_count,
    uint4* __restrict__ d_eu_k_bf16_u4,
    uint4* __restrict__ d_eu_v_bf16_u4,
    uint4* __restrict__ d_compact_raw_u4,
    uint32_t layer_id,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int max_union_slots,
    int max_seq_cap,
    int max_misses,
    int inverse_wht_flag,
    int record_misses_flag,
    const int32_t* __restrict__ d_early_stop)
{
    if (mf_should_early_exit(d_early_stop)) return;
    int ucnt = mf_load_i32_acq(d_union_count);
    if (ucnt <= 0) return;
    if (ucnt > max_union_slots) ucnt = max_union_slots;

    MFlashKvLayerCtrl* ctrl = reinterpret_cast<MFlashKvLayerCtrl*>(ctrl_l_raw);
    const uint32_t cur_epoch  = mf_load_u32_acq(&ctrl->epoch);
    const uint32_t cur_step   = mf_load_u32_acq(&ctrl->step_seq);
    const uint32_t parity     = cur_step & 1u;
    const uint32_t step_stamp = cur_step & (NOPE_FAS ? kMetaPrioStepMask : kMetaStepMask);
    const bool force_miss     = (cur_epoch == 0u) || (mf_load_u32_acq(&ctrl->force_miss) != 0u);
    const bool inv_wht        = (inverse_wht_flag != 0);
    const bool record_misses  = (record_misses_flag != 0);

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int slot_stride = static_cast<int>(gridDim.x) * 8;

    constexpr int kMissBatchCap = 64;
    __shared__ uint2   s_miss_buf[kMissBatchCap];
    __shared__ int32_t s_miss_cnt;
    __shared__ int32_t s_flush_cnt;
    __shared__ int32_t s_global_base;
    if (record_misses) {
        if (threadIdx.x == 0u) {
            s_miss_cnt = 0;
            s_flush_cnt = 0;
            s_global_base = 0;
        }
        __syncthreads();
    }

    const auto flush_cta_misses = [&]() {
        mf_flush_cta_misses<kMissBatchCap>(
            s_miss_buf, &s_miss_cnt, &s_flush_cnt, &s_global_base,
            &ctrl->miss_cnt[parity], miss_list_l, max_misses);
    };

    int iter = 0;
    for (int cta_base = static_cast<int>(blockIdx.x) * 8; cta_base < ucnt; cta_base += slot_stride, ++iter) {
        const int slot = cta_base + warp;
        if (slot < ucnt) {
            const int32_t src_p = d_unique_pos[slot];
            if (src_p >= 0 && (max_seq_cap <= 0 || src_p < max_seq_cap)) {
                const bool cacheable = row_idx_cacheable(src_p);
                int hit_way = -1;
                uint32_t set_idx = 0u;
                if (cacheable && !force_miss) {
                    set_idx = hash_set(src_p, sets_mask, sets_shift);
                    const uint32_t expected_tag = pack_tag(layer_id, src_p);
                    hit_way = mf_probe_4way_hit<NOPE_FAS>(tags_l, meta_l, set_idx, expected_tag, cur_epoch, step_stamp, record_misses, lane);
                }

                uint4 u = make_uint4(0u, 0u, 0u, 0u);
                if (hit_way >= 0) {
                    if (lane < static_cast<int>(SLOT_U4)) {
                        const size_t src_idx = ((static_cast<size_t>(set_idx) << 2) + hit_way) * SLOT_U4 + lane;
                        u = mf_ld_u4_ca(pool_l_u4 + src_idx);
                    }
                } else {
                    if (lane < 15) {
                        u = mf_ld_u4_slc_dlc(kv_src_u4 + (static_cast<size_t>(src_p) << 4) + lane);
                    }
                    if (record_misses && cacheable && lane == 0) {
                        const int l_idx = atomicAdd(&s_miss_cnt, 1);
                        if (l_idx >= 0 && l_idx < kMissBatchCap) {
                            s_miss_buf[l_idx] = make_uint2(static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p));
                        } else {
                            const int m_idx = mf_atomic_add_i32_rlx(&ctrl->miss_cnt[parity], 1);
                            if (m_idx >= 0 && m_idx < max_misses) {
                                miss_list_l[m_idx] = make_uint2(static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p));
                            }
                        }
                    }
                }

                if (d_compact_raw_u4 != nullptr && lane < 16) {
                    d_compact_raw_u4[(static_cast<size_t>(slot) << 4) + lane] = (lane < 15) ? u : make_uint4(0u, 0u, 0u, 0u);
                }

                uint4* k_dst = d_eu_k_bf16_u4 + (static_cast<size_t>(slot) << 5); // 32 x uint4 = 256 BF16
                uint4* v_dst = d_eu_v_bf16_u4 + (static_cast<size_t>(slot) << 5);
                mf_dequant_store_kv_bf16_from_u4<EDEN_UNBIASED>(u, lane, layer_id, inv_wht, k_dst, v_dst);
            }
        }
        if (record_misses && ((iter & 7) == 7)) {
            flush_cta_misses();
        }
    }
    if (record_misses) {
        flush_cta_misses();
    }
}

// ----------------------------------------------------------------------------
// Kernel 6: Standalone compact K4V2/EDEN -> BF16 dequant converter
// ----------------------------------------------------------------------------
template <uint32_t ROW_U4, bool EDEN_UNBIASED>
__global__ __launch_bounds__(256)
void mflashkv_gpu_dequant_k4v2_to_bf16_kernel(
    const uint4* __restrict__ d_compact_u4,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_union_count,
    uint4* __restrict__ d_eu_k_bf16_u4,
    uint4* __restrict__ d_eu_v_bf16_u4,
    int max_union_slots,
    uint32_t layer_idx,
    int inverse_wht_flag,
    const int32_t* __restrict__ d_early_stop)
{
    if (mf_should_early_exit(d_early_stop)) return;
    int ucnt = (d_union_count != nullptr) ? mf_load_i32_acq(d_union_count) : max_union_slots;
    if (ucnt <= 0) return;
    if (ucnt > max_union_slots) ucnt = max_union_slots;

    const bool inv_wht = (inverse_wht_flag != 0);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int slot_start = static_cast<int>(blockIdx.x) * 8 + warp;
    const int slot_stride = static_cast<int>(gridDim.x) * 8;

    for (int slot = slot_start; slot < ucnt; slot += slot_stride) {
        if (d_unique_pos != nullptr && d_unique_pos[slot] < 0) continue;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (lane < static_cast<int>(ROW_U4) && lane < 15) {
            u = mf_ld_u4_ca(d_compact_u4 + static_cast<size_t>(slot) * ROW_U4 + lane);
        }
        uint4* k_dst = d_eu_k_bf16_u4 + (static_cast<size_t>(slot) << 5);
        uint4* v_dst = d_eu_v_bf16_u4 + (static_cast<size_t>(slot) << 5);
        mf_dequant_store_kv_bf16_from_u4<EDEN_UNBIASED>(u, lane, layer_idx, inv_wht, k_dst, v_dst);
    }
}

inline int mf_gather_grid_blocks(int max_union_slots) noexcept {
    return std::min(192, std::max(32, (max_union_slots + 7) / 8));
}

} // namespace

// ----------------------------------------------------------------------------
// Host Launchers
// ----------------------------------------------------------------------------
void launch_mflashkv_gpu_init_all(const MFlashKvGpuSlab& slab, cudaStream_t stream) {
    if (!slab.base || !slab.lay.valid) return;
    const uint32_t total_lines = static_cast<uint32_t>(slab.lay.total_lines);
    const uint32_t total_sets  = static_cast<uint32_t>(slab.lay.total_sets);
    const int blocks = std::min(256, std::max(1, static_cast<int>((total_lines + 255u) / 256u)));
    mflashkv_gpu_init_all_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<uint32_t*>(slab.base + slab.lay.tags_off),
        reinterpret_cast<uint32_t*>(slab.base + slab.lay.meta_off),
        reinterpret_cast<uint32_t*>(slab.base + slab.lay.clock_off),
        slab.base + slab.lay.ctrl_off,
        total_lines, total_sets, slab.lay.num_layers);
}

void launch_mflashkv_gpu_invalidate_all(const MFlashKvGpuSlab& slab, cudaStream_t stream) {
    if (!slab.base || !slab.lay.valid) return;
    mflashkv_gpu_bump_epoch_kernel<<<1, 32, 0, stream>>>(
        slab.base + slab.lay.ctrl_off, 0u, slab.lay.num_layers);
}

void launch_mflashkv_gpu_invalidate_layer(const MFlashKvGpuSlab& slab, uint32_t layer_id, cudaStream_t stream) {
    if (!slab.base || !slab.lay.valid || layer_id >= slab.lay.num_layers) return;
    mflashkv_gpu_bump_epoch_kernel<<<1, 32, 0, stream>>>(
        slab.base + slab.lay.ctrl_off, layer_id, 1u);
}

void launch_mflashkv_gpu_invalidate_range(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_mask,
    int32_t target_pos,
    int count,
    cudaStream_t stream)
{
    if (!slab.base || !slab.lay.valid || count <= 0) return;
    const uint32_t all_mask = (1u << slab.lay.num_layers) - 1u;
    const uint32_t eff_mask = layer_mask & all_mask;
    if (eff_mask == 0u) return;
    if (count > 8) {
        if (eff_mask == all_mask) {
            launch_mflashkv_gpu_invalidate_all(slab, stream);
        } else {
            for (uint32_t l = 0u; l < slab.lay.num_layers; ++l) {
                if ((eff_mask & (1u << l)) != 0u) {
                    launch_mflashkv_gpu_invalidate_layer(slab, l, stream);
                }
            }
        }
        return;
    }
    mflashkv_gpu_invalidate_range_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<uint32_t*>(slab.base + slab.lay.tags_off),
        reinterpret_cast<uint32_t*>(slab.base + slab.lay.meta_off),
        eff_mask, slab.lay.num_layers, static_cast<uint32_t>(slab.lay.lines_per_layer),
        slab.lay.sets_mask, slab.lay.sets_shift, target_pos, count);
}

void launch_mflashkv_gpu_write_through(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev,
    int host_past_len,
    const int32_t* d_past_len,
    int M,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    const int32_t* d_write_pos)
{
    if (!slab.base || !slab.lay.valid || !kv_cache_host_dev || layer_id >= slab.lay.num_layers || M <= 0) return;
    const auto* kv_u4 = reinterpret_cast<const uint4*>(kv_cache_host_dev);
    auto* pool_u4     = reinterpret_cast<uint4*>(slab.pool_ptr(layer_id));
    uint32_t* tags_l  = slab.tags_ptr(layer_id);
    uint32_t* meta_l  = slab.meta_ptr(layer_id);
    uint32_t* clock_l = slab.clock_ptr(layer_id);
    uint8_t* ctrl_raw = reinterpret_cast<uint8_t*>(slab.ctrl_ptr(layer_id));

    const float* nf_u = slab.nope_fas_u;
    const bool use_nf = (nf_u != nullptr);
    const bool nf_eden = slab.nope_fas_eden;

    auto dispatch = [&]<uint32_t SLOT_U4>() {
        if (!use_nf) {
            mflashkv_gpu_write_through_kernel<SLOT_U4, false, false><<<1, 32, 0, stream>>>(
                kv_u4, pool_u4, tags_l, meta_l, clock_l, ctrl_raw,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                host_past_len, d_past_len, M, max_seq_cap, d_early_stop, d_write_pos, nullptr);
        } else if (nf_eden) {
            mflashkv_gpu_write_through_kernel<SLOT_U4, true, true><<<1, 32, 0, stream>>>(
                kv_u4, pool_u4, tags_l, meta_l, clock_l, ctrl_raw,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                host_past_len, d_past_len, M, max_seq_cap, d_early_stop, d_write_pos, nf_u);
        } else {
            mflashkv_gpu_write_through_kernel<SLOT_U4, true, false><<<1, 32, 0, stream>>>(
                kv_u4, pool_u4, tags_l, meta_l, clock_l, ctrl_raw,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                host_past_len, d_past_len, M, max_seq_cap, d_early_stop, d_write_pos, nf_u);
        }
    };
    if (slab.lay.slot_bytes == 240u) dispatch.template operator()<15u>();
    else if (slab.lay.slot_bytes == 224u) dispatch.template operator()<14u>();
    else dispatch.template operator()<16u>();
}

void launch_mflashkv_gpu_probe_gather(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    uint8_t* d_compact_kv,
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    bool record_misses,
    const int32_t* d_past_len,
    int host_past_len_plus_m,
    int32_t* d_out_id_topk,
    int fixed_count)
{
    if (!slab.base || !slab.lay.valid || !kv_cache_host_dev || !d_unique_pos ||
        !d_compact_kv || layer_id >= slab.lay.num_layers || max_union_slots <= 0) {
        return;
    }
    if (d_union_count == nullptr && fixed_count == 0 && d_out_id_topk == nullptr) {
        return;
    }
    const int grid = mf_gather_grid_blocks(max_union_slots);
    const auto* kv_u4    = reinterpret_cast<const uint4*>(kv_cache_host_dev);
    const auto* pool_u4  = reinterpret_cast<const uint4*>(slab.pool_ptr(layer_id));
    const uint32_t* tags = slab.tags_ptr(layer_id);
    uint32_t* meta       = slab.meta_ptr(layer_id);
    auto* miss_l         = reinterpret_cast<uint2*>(slab.miss_raw_ptr(layer_id));
    uint8_t* ctrl_raw    = reinterpret_cast<uint8_t*>(slab.ctrl_ptr(layer_id));
    auto* cmp_u4         = reinterpret_cast<uint4*>(d_compact_kv);
    const int max_m      = static_cast<int>(slab.lay.max_misses_per_layer);
    const int rec_flag   = record_misses ? 1 : 0;

    const bool use_nf = (slab.nope_fas_u != nullptr);
    auto dispatch = [&]<uint32_t SLOT_U4>() {
        if (!use_nf) {
            mflashkv_gpu_probe_gather_kernel<SLOT_U4, false><<<grid, 256, 0, stream>>>(
                kv_u4, pool_u4, tags, meta, miss_l, ctrl_raw,
                d_unique_pos, d_union_count, cmp_u4, d_out_id_topk,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, rec_flag, fixed_count,
                d_past_len, host_past_len_plus_m, d_early_stop);
        } else {
            mflashkv_gpu_probe_gather_kernel<SLOT_U4, true><<<grid, 256, 0, stream>>>(
                kv_u4, pool_u4, tags, meta, miss_l, ctrl_raw,
                d_unique_pos, d_union_count, cmp_u4, d_out_id_topk,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, rec_flag, fixed_count,
                d_past_len, host_past_len_plus_m, d_early_stop);
        }
    };
    if (slab.lay.slot_bytes == 240u) dispatch.template operator()<15u>();
    else if (slab.lay.slot_bytes == 224u) dispatch.template operator()<14u>();
    else dispatch.template operator()<16u>();
}

void launch_mflashkv_gpu_admit_misses(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* d_compact_kv,
    const uint8_t* kv_cache_host_dev,
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    uint32_t owner_blocks)
{
    if (!slab.base || !slab.lay.valid || layer_id >= slab.lay.num_layers) return;
    if (!d_compact_kv && !kv_cache_host_dev) return;
    uint32_t g = is_pow2_u32(owner_blocks) ? owner_blocks : kDefaultOwnerBlocks;
    if (g > slab.lay.sets_per_layer) g = slab.lay.sets_per_layer;
    if (g == 0u) g = 1u;

    const auto* cmp_u4   = reinterpret_cast<const uint4*>(d_compact_kv);
    const auto* kv_u4    = reinterpret_cast<const uint4*>(kv_cache_host_dev);
    auto* pool_u4        = reinterpret_cast<uint4*>(slab.pool_ptr(layer_id));
    uint32_t* tags       = slab.tags_ptr(layer_id);
    uint32_t* meta       = slab.meta_ptr(layer_id);
    uint32_t* clock_l    = slab.clock_ptr(layer_id);
    const auto* miss_l   = reinterpret_cast<const uint2*>(slab.miss_raw_ptr(layer_id));
    uint8_t* ctrl_raw    = reinterpret_cast<uint8_t*>(slab.ctrl_ptr(layer_id));
    const int max_m      = static_cast<int>(slab.lay.max_misses_per_layer);

    const float* nf_u = slab.nope_fas_u;
    const bool use_nf = (nf_u != nullptr);
    const bool nf_eden = slab.nope_fas_eden;

    auto dispatch = [&]<uint32_t SLOT_U4>() {
        if (!use_nf) {
            mflashkv_gpu_admit_misses_kernel<SLOT_U4, false, false><<<g, 32, 0, stream>>>(
                cmp_u4, kv_u4, pool_u4, tags, meta, clock_l, miss_l, ctrl_raw,
                layer_id, slab.lay.sets_per_layer, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, d_early_stop, nullptr);
        } else if (nf_eden) {
            mflashkv_gpu_admit_misses_kernel<SLOT_U4, true, true><<<g, 32, 0, stream>>>(
                cmp_u4, kv_u4, pool_u4, tags, meta, clock_l, miss_l, ctrl_raw,
                layer_id, slab.lay.sets_per_layer, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, d_early_stop, nf_u);
        } else {
            mflashkv_gpu_admit_misses_kernel<SLOT_U4, true, false><<<g, 32, 0, stream>>>(
                cmp_u4, kv_u4, pool_u4, tags, meta, clock_l, miss_l, ctrl_raw,
                layer_id, slab.lay.sets_per_layer, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, d_early_stop, nf_u);
        }
    };
    if (slab.lay.slot_bytes == 240u) dispatch.template operator()<15u>();
    else if (slab.lay.slot_bytes == 224u) dispatch.template operator()<14u>();
    else dispatch.template operator()<16u>();
}

void launch_mflashkv_gpu_probe_gather_dequant_bf16(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    uint16_t* d_eu_k_bf16,
    uint16_t* d_eu_v_bf16,
    uint8_t* d_compact_raw_kv,
    int max_union_slots,
    int max_seq_cap,
    bool eden_unbiased,
    bool inverse_wht_to_orig,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    bool record_misses)
{
    if (!slab.base || !slab.lay.valid || !kv_cache_host_dev || !d_unique_pos || !d_union_count ||
        !d_eu_k_bf16 || !d_eu_v_bf16 || layer_id >= slab.lay.num_layers || max_union_slots <= 0) {
        return;
    }
    // Fail-closed (MF-P1-1): uniform K4V2 requires >= 240 B internal rows (bytes 192..239).
    if (!dequant_layout_valid(eden_unbiased, slab.lay.slot_bytes)) {
        return;
    }
    const int grid = mf_gather_grid_blocks(max_union_slots);
    const auto* kv_u4    = reinterpret_cast<const uint4*>(kv_cache_host_dev);
    const auto* pool_u4  = reinterpret_cast<const uint4*>(slab.pool_ptr(layer_id));
    const uint32_t* tags = slab.tags_ptr(layer_id);
    uint32_t* meta       = slab.meta_ptr(layer_id);
    auto* miss_l         = reinterpret_cast<uint2*>(slab.miss_raw_ptr(layer_id));
    uint8_t* ctrl_raw    = reinterpret_cast<uint8_t*>(slab.ctrl_ptr(layer_id));
    auto* k_dst_u4       = reinterpret_cast<uint4*>(d_eu_k_bf16);
    auto* v_dst_u4       = reinterpret_cast<uint4*>(d_eu_v_bf16);
    auto* raw_u4         = reinterpret_cast<uint4*>(d_compact_raw_kv);
    const int max_m      = static_cast<int>(slab.lay.max_misses_per_layer);
    const int inv_flag   = inverse_wht_to_orig ? 1 : 0;
    const int rec_flag   = record_misses ? 1 : 0;

    const bool use_nf = (slab.nope_fas_u != nullptr);
    auto dispatch_dq = [&]<uint32_t SLOT_U4, bool EDEN>() {
        if (!use_nf) {
            mflashkv_gpu_probe_gather_dequant_bf16_kernel<SLOT_U4, EDEN, false><<<grid, 256, 0, stream>>>(
                kv_u4, pool_u4, tags, meta, miss_l, ctrl_raw, d_unique_pos, d_union_count,
                k_dst_u4, v_dst_u4, raw_u4, layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, inv_flag, rec_flag, d_early_stop);
        } else {
            mflashkv_gpu_probe_gather_dequant_bf16_kernel<SLOT_U4, EDEN, true><<<grid, 256, 0, stream>>>(
                kv_u4, pool_u4, tags, meta, miss_l, ctrl_raw, d_unique_pos, d_union_count,
                k_dst_u4, v_dst_u4, raw_u4, layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, inv_flag, rec_flag, d_early_stop);
        }
    };
    if (eden_unbiased) {
        if (slab.lay.slot_bytes == 240u) dispatch_dq.template operator()<15u, true>();
        else if (slab.lay.slot_bytes == 224u) dispatch_dq.template operator()<14u, true>();
        else dispatch_dq.template operator()<16u, true>();
    } else {
        if (slab.lay.slot_bytes == 240u) dispatch_dq.template operator()<15u, false>();
        else dispatch_dq.template operator()<16u, false>();
    }
}

void launch_mflashkv_gpu_dequant_k4v2_to_bf16(
    const uint8_t* d_compact_kv,
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    uint16_t* d_eu_k_bf16,
    uint16_t* d_eu_v_bf16,
    int max_union_slots,
    uint32_t row_stride,
    uint32_t layer_idx,
    bool eden_unbiased,
    bool inverse_wht_to_orig,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (!d_compact_kv || !d_eu_k_bf16 || !d_eu_v_bf16 || max_union_slots <= 0) return;
    if (!dequant_layout_valid(eden_unbiased, row_stride)) return;
    const int grid = mf_gather_grid_blocks(max_union_slots);
    const auto* cmp_u4 = reinterpret_cast<const uint4*>(d_compact_kv);
    auto* k_dst_u4     = reinterpret_cast<uint4*>(d_eu_k_bf16);
    auto* v_dst_u4     = reinterpret_cast<uint4*>(d_eu_v_bf16);
    const int inv_flag = inverse_wht_to_orig ? 1 : 0;

    if (eden_unbiased) {
        if (row_stride == 240u) {
            mflashkv_gpu_dequant_k4v2_to_bf16_kernel<15u, true><<<grid, 256, 0, stream>>>(
                cmp_u4, d_unique_pos, d_union_count, k_dst_u4, v_dst_u4,
                max_union_slots, layer_idx, inv_flag, d_early_stop);
        } else if (row_stride == 224u) {
            mflashkv_gpu_dequant_k4v2_to_bf16_kernel<14u, true><<<grid, 256, 0, stream>>>(
                cmp_u4, d_unique_pos, d_union_count, k_dst_u4, v_dst_u4,
                max_union_slots, layer_idx, inv_flag, d_early_stop);
        } else if (row_stride == 256u) {
            mflashkv_gpu_dequant_k4v2_to_bf16_kernel<16u, true><<<grid, 256, 0, stream>>>(
                cmp_u4, d_unique_pos, d_union_count, k_dst_u4, v_dst_u4,
                max_union_slots, layer_idx, inv_flag, d_early_stop);
        }
    } else {
        if (row_stride == 240u) {
            mflashkv_gpu_dequant_k4v2_to_bf16_kernel<15u, false><<<grid, 256, 0, stream>>>(
                cmp_u4, d_unique_pos, d_union_count, k_dst_u4, v_dst_u4,
                max_union_slots, layer_idx, inv_flag, d_early_stop);
        } else if (row_stride == 256u) {
            mflashkv_gpu_dequant_k4v2_to_bf16_kernel<16u, false><<<grid, 256, 0, stream>>>(
                cmp_u4, d_unique_pos, d_union_count, k_dst_u4, v_dst_u4,
                max_union_slots, layer_idx, inv_flag, d_early_stop);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 7 (Wave-97 T1): HSR VRAM-resident current-epoch top-K selector
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void mflashkv_gpu_build_hsr_resident_topk_kernel(
    const uint32_t* __restrict__ tags_l,
    const uint32_t* __restrict__ meta_l,
    const uint8_t* __restrict__ ctrl_raw,
    uint32_t total_lines,
    uint32_t layer_id,
    int32_t* __restrict__ d_topk_idx,
    int32_t* __restrict__ d_topk_counts,
    const int32_t* __restrict__ d_past_len,
    int host_past_len,
    int M,
    int topk_cap,
    int local_window,
    int32_t mask_lo,
    int32_t mask_hi,
    const int32_t* __restrict__ d_early_stop)
{
    if (mf_should_early_exit(d_early_stop)) return;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M || d_topk_idx == nullptr || d_topk_counts == nullptr || topk_cap <= 0) return;

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_force_miss;
    __shared__ int32_t  s_cnt;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const auto* ctrl = reinterpret_cast<const MFlashKvLayerCtrl*>(ctrl_raw);
        s_epoch = mf_load_u32_acq(&ctrl->epoch) & kMetaEpochMask;
        s_force_miss = mf_load_u32_acq(&ctrl->force_miss);
        s_cnt = 0;
    }
    __syncthreads();

    const int cur_past = (d_past_len != nullptr) ? mf_load_i32_acq(d_past_len) : host_past_len;
    const int seq_len = cur_past + m + 1;
    if (s_epoch == 0u || s_force_miss != 0u || seq_len <= 0) {
        if (tid == 0) d_topk_counts[m] = 0;
        return;
    }

    int32_t* row_out = d_topk_idx + static_cast<size_t>(m) * static_cast<size_t>(topk_cap);
    const uint32_t cur_epoch = s_epoch;
    const int32_t eff_local = (local_window > 0) ? local_window : 512;
    const int32_t recent_lo = (seq_len > eff_local)
        ? ((seq_len - eff_local > 256) ? (seq_len - eff_local) : 256)
        : 256;
    const bool has_mask = (mask_lo >= 0 && mask_hi > mask_lo);
    const uint32_t expected_layer = (layer_id & kTagLayerMask);

    auto scan_band = [&](int32_t band_lo, int32_t band_hi) {
        if (band_lo >= band_hi || *reinterpret_cast<const volatile int32_t*>(&s_cnt) >= topk_cap) return;
        for (uint32_t line = static_cast<uint32_t>(tid); line < total_lines; line += 256u) {
            if (*reinterpret_cast<const volatile int32_t*>(&s_cnt) >= topk_cap) break;
            const uint32_t t = mf_load_u32_rlx(tags_l + line);
            if ((t & kTagValidBit) == 0u) continue;
            if (((t >> kTagLayerShift) & kTagLayerMask) != expected_layer) continue;
            const int32_t row = static_cast<int32_t>(t & kTagRowMask);
            if (row < band_lo || row >= band_hi) continue;
            if (has_mask && row >= mask_lo && row < mask_hi) continue;
            const uint32_t mt = mf_load_u32_rlx(meta_l + line);
            if (meta_epoch(mt) != cur_epoch) continue;
            const int32_t pos = atomicAdd(&s_cnt, 1);
            if (pos < topk_cap) {
                row_out[pos] = row;
            } else {
                break;
            }
        }
        __syncthreads();
    };

    // Priority order: sinks [0..256), recent local tail, then cached long-range needles.
    scan_band(0, (seq_len < 256) ? seq_len : 256);
    scan_band(recent_lo, seq_len);
    scan_band(256, (recent_lo < seq_len) ? recent_lo : seq_len);

    if (tid == 0) {
        d_topk_counts[m] = (s_cnt < topk_cap) ? s_cnt : topk_cap;
    }
}

void launch_mflashkv_gpu_build_hsr_resident_topk(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int host_past_len,
    int M,
    int topk_cap,
    int local_window,
    int32_t mask_lo,
    int32_t mask_hi,
    cudaStream_t stream,
    const int32_t* d_early_stop)
{
    if (!slab.base || !slab.lay.valid || layer_id >= slab.lay.num_layers) return;
    if (!d_topk_idx || !d_topk_counts || M <= 0 || topk_cap <= 0) return;
    const uint32_t total_lines = static_cast<uint32_t>(slab.lay.lines_per_layer);
    if (total_lines == 0u) return;
    mflashkv_gpu_build_hsr_resident_topk_kernel<<<M, 256, 0, stream>>>(
        slab.tags_ptr(layer_id),
        slab.meta_ptr(layer_id),
        reinterpret_cast<const uint8_t*>(slab.ctrl_ptr(layer_id)),
        total_lines,
        layer_id,
        d_topk_idx,
        d_topk_counts,
        d_past_len,
        host_past_len,
        M,
        topk_cap,
        local_window,
        mask_lo,
        mask_hi,
        d_early_stop);
}

} // namespace mflashkv_gpu
} // namespace nemochonk
} // namespace hf

// ============================================================================
// Wave-87 Track 3: Lantern-HOLA-FAS Pure-GPU Kernels (appended at EOF for zero
// merge conflict with W84-C and zero impact on legacy mFlashKV-GPU / W81 tests).
//
// Strict compliance:
//   - 0 CPU syncs, 0 cudaMemcpyAsync, 0 cudaMemsetAsync
//   - 0 mutable __device__ globals
//   - 0 Arg::Opaque parameters (all primitives or single-level pointers)
//   - Exact __builtin_nontemporal_load for DDR5 misses (never raw inline asm!)
//   - Separate lhf_flush_cta_misses (preserves W81 source guard count == 2)
// ============================================================================
#include "nemochonk_lantern_hola_fas.hpp"
#include "nemochonk_surprise_kv_pool.hpp"

namespace hf {
namespace nemochonk {
namespace lantern_hola_fas {
namespace {

__device__ __forceinline__ bool lhf_should_early_exit(const int32_t* d_early_stop) noexcept {
    if (d_early_stop == nullptr) return false;
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    const int st = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(const_cast<int32_t*>(d_early_stop), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    return st != 0;
#else
    return *reinterpret_cast<const volatile int32_t*>(d_early_stop) != 0;
#endif
}

__device__ __forceinline__ uint32_t lhf_ld_u32_acq(const uint32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ int32_t lhf_ld_i32_acq(const int32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<int32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile int32_t*>(p);
#endif
}

__device__ __forceinline__ uint32_t lhf_ld_u32_rlx(const uint32_t* p) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_load_n(const_cast<uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void lhf_st_u32_rel(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__)
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void lhf_st_u32_rlx(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void lhf_st_i32_rlx(int32_t* p, int32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *reinterpret_cast<volatile int32_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t lhf_atomic_add_u32_acq_rel(uint32_t* p, uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ int32_t lhf_atomic_add_i32_rlx(int32_t* p, int32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ uint32_t lhf_atomic_cas_u32(uint32_t* p, uint32_t expected, uint32_t desired) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    uint32_t exp = expected;
    __scoped_atomic_compare_exchange_n(
        p, &exp, desired, /*weak=*/false,
        __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return exp;
#else
    return atomicCAS(p, expected, desired);
#endif
}

__device__ __forceinline__ uint32_t lhf_ballot(uint32_t pred) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

__device__ __forceinline__ uint32_t lhf_shfl_u32(uint32_t v, int src_lane) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}

__device__ __forceinline__ float lhf_shfl_xor_f32(float v, int mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#endif
}

__device__ __forceinline__ uint4 lhf_ld_u4_nt(const uint4* ptr) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    using u32x4_gp = const __attribute__((address_space(1))) u32x4_t*;
    const u32x4_t v = __builtin_nontemporal_load(
        reinterpret_cast<u32x4_gp>(reinterpret_cast<uintptr_t>(ptr)));
    return make_uint4(v.x, v.y, v.z, v.w);
#elif defined(__CUDA_ARCH__)
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 lhf_ld_u4_ca(const uint4* ptr) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    using u32x4_gp = const __attribute__((address_space(1))) uint4*;
    return *reinterpret_cast<u32x4_gp>(reinterpret_cast<uintptr_t>(ptr));
#else
    return *ptr;
#endif
}

// Computes 3-bit fas_q3 [0..7] directly on the 15 uint4 K4V2 words held in lanes 0..14.
// Because (FWHT_256 * D_l) is orthogonal, <k_raw, u_l> == <k_rot, FWHT_256(D_l * u_l)>,
// requiring 0 inverse WHT, 0 extra global KV loads, and 0 B LDS.
template <bool EDEN_MODE>
__device__ __forceinline__ uint32_t lhf_compute_k4v2_fas_q3(
    uint4 u,
    const float* __restrict__ u_l_rot,
    uint32_t layer_id,
    int lane) noexcept
{
    const int k_src = lane >> 2;
    const uint32_t kx = lhf_shfl_u32(u.x, k_src);
    const uint32_t ky = lhf_shfl_u32(u.y, k_src);
    const uint32_t kz = lhf_shfl_u32(u.z, k_src);
    const uint32_t kw = lhf_shfl_u32(u.w, k_src);
    const uint32_t k_raw = (lane & 2) ? ((lane & 1) ? kw : kz) : ((lane & 1) ? ky : kx);

    uint16_t ks_bits = 0u;
    if constexpr (EDEN_MODE) {
        ks_bits = static_cast<uint16_t>(lhf_shfl_u32(u.x, 12) & 0xFFFFu);
    } else {
        const uint32_t s0 = lhf_shfl_u32(u.x, 12);
        const uint32_t s1 = lhf_shfl_u32(u.y, 12);
        const uint32_t s2 = lhf_shfl_u32(u.z, 12);
        const uint32_t s3 = lhf_shfl_u32(u.w, 12);
        const int g = lane >> 2;
        const uint32_t sp = (g & 4) ? ((g & 2) ? s3 : s2) : ((g & 2) ? s1 : s0);
        ks_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
    }

    float ks = mflashkv_gpu::fp16_bits_to_f32(ks_bits);
    if constexpr (EDEN_MODE) {
        if (!isfinite(ks)) ks = 0.0f;
    }

    const float4* u_row4 = reinterpret_cast<const float4*>(
        u_l_rot + static_cast<size_t>(layer_id) * static_cast<size_t>(kHeadDim) + static_cast<size_t>(lane << 3));
    const float4 u0 = u_row4[0];
    const float4 u1 = u_row4[1];

    float acc = 0.0f;
    if constexpr (EDEN_MODE) {
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 0) & 0xFu] * ks, u0.x, acc);
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 4) & 0xFu] * ks, u0.y, acc);
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 8) & 0xFu] * ks, u0.z, acc);
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 12) & 0xFu] * ks, u0.w, acc);
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 16) & 0xFu] * ks, u1.x, acc);
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 20) & 0xFu] * ks, u1.y, acc);
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 24) & 0xFu] * ks, u1.z, acc);
        acc = fmaf(mflashkv_gpu::kEdenLloydMax4b[(k_raw >> 28) & 0xFu] * ks, u1.w, acc);
    } else {
        acc = fmaf((static_cast<float>((k_raw >> 0) & 0xFu) - 8.0f) * ks, u0.x, acc);
        acc = fmaf((static_cast<float>((k_raw >> 4) & 0xFu) - 8.0f) * ks, u0.y, acc);
        acc = fmaf((static_cast<float>((k_raw >> 8) & 0xFu) - 8.0f) * ks, u0.z, acc);
        acc = fmaf((static_cast<float>((k_raw >> 12) & 0xFu) - 8.0f) * ks, u0.w, acc);
        acc = fmaf((static_cast<float>((k_raw >> 16) & 0xFu) - 8.0f) * ks, u1.x, acc);
        acc = fmaf((static_cast<float>((k_raw >> 20) & 0xFu) - 8.0f) * ks, u1.y, acc);
        acc = fmaf((static_cast<float>((k_raw >> 24) & 0xFu) - 8.0f) * ks, u1.z, acc);
        acc = fmaf((static_cast<float>((k_raw >> 28) & 0xFu) - 8.0f) * ks, u1.w, acc);
    }

    acc += lhf_shfl_xor_f32(acc, 16);
    acc += lhf_shfl_xor_f32(acc, 8);
    acc += lhf_shfl_xor_f32(acc, 4);
    acc += lhf_shfl_xor_f32(acc, 2);
    acc += lhf_shfl_xor_f32(acc, 1);
    return score_to_fas_q3(fabsf(acc));
}

// Hit lookup preserving both hola_pin (bit 10) and fas_q3 (bits 13:11) on hits.
__device__ __forceinline__ int lhf_probe_4way_hit(
    const uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint32_t set_idx,
    uint32_t expected_tag,
    uint32_t cur_epoch18,
    uint32_t cur_step9,
    bool update_meta,
    int lane) noexcept
{
    const size_t base = static_cast<size_t>(set_idx) << 2;
    bool hit = false;
    uint32_t old_meta = 0u;
    if (lane < 4) {
        const uint32_t t = lhf_ld_u32_rlx(tags_l + base + lane);
        if (t == expected_tag) {
            old_meta = lhf_ld_u32_rlx(meta_l + base + lane);
            if (meta_epoch18(old_meta) == cur_epoch18) {
                hit = true;
            }
        }
    }
    const uint32_t mask = lhf_ballot(hit ? 1u : 0u);
    if (mask == 0u) return -1;
    const int way = __ffs(static_cast<int>(mask)) - 1;
    if (update_meta && lane == way) {
        const uint32_t desired = pack_meta_lhf(
            cur_epoch18, cur_step9, meta_fas_q3(old_meta), meta_hola_pin(old_meta), 1u);
        if (old_meta != desired) {
            (void)lhf_atomic_cas_u32(meta_l + base + way, old_meta, desired);
        }
    }
    return way;
}

template <int MISS_BATCH_CAP>
__device__ __forceinline__ void lhf_flush_cta_misses(
    uint2* s_miss_buf,
    int32_t* s_miss_cnt,
    int32_t* s_flush_cnt,
    int32_t* s_global_base,
    int32_t* global_miss_cnt,
    uint2* miss_list_l,
    int max_misses) noexcept
{
    __syncthreads();
    if (threadIdx.x == 0u) {
        const int32_t raw_cnt = *s_miss_cnt;
        const int32_t n_snap = (raw_cnt <= 0)
            ? 0
            : ((raw_cnt > MISS_BATCH_CAP) ? MISS_BATCH_CAP : raw_cnt);
        *s_flush_cnt = n_snap;
        *s_global_base = (n_snap > 0)
            ? lhf_atomic_add_i32_rlx(global_miss_cnt, n_snap)
            : 0;
        *s_miss_cnt = 0;
    }
    __syncthreads();
    const int32_t n_local = *s_flush_cnt;
    const int32_t g_base = *s_global_base;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < n_local) {
        const int64_t m_idx = static_cast<int64_t>(g_base) + static_cast<int64_t>(tid);
        if (m_idx >= 0 && m_idx < static_cast<int64_t>(max_misses)) {
            miss_list_l[static_cast<size_t>(m_idx)] = s_miss_buf[tid];
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(32)
void lhf_init_stats_kernel(
    float* __restrict__ psi_partials,
    uint8_t* __restrict__ stats_raw,
    uint32_t num_layers)
{
    if (blockIdx.x != 0u) return;
    const uint32_t tid = threadIdx.x;
    if (stats_raw != nullptr) {
        LanternHolaLayerStats* st = reinterpret_cast<LanternHolaLayerStats*>(stats_raw);
        for (uint32_t l = tid; l < num_layers; l += 32u) {
            st[l].mean = 0.0f;
            st[l].m2 = 0.0f;
            st[l].count = 0u;
            st[l].tau_pin = 0.0f;
            st[l].alpha_q8 = 0u;
            st[l].pinned_cnt = 0u;
            st[l].evict_cnt = 0u;
            st[l].pin_demote_cnt = 0u;
            st[l].last_psi_max = 0.0f;
            for (int p = 0; p < 7; ++p) st[l].pad[p] = 0u;
        }
    }
    if (psi_partials != nullptr) {
        const uint32_t total = num_layers * kPsiLayerStrideElems;
        for (uint32_t i = tid; i < total; i += 32u) {
            psi_partials[i] = 0.0f;
        }
    }
}

__global__ __launch_bounds__(32)
void lhf_bump_epoch_kernel(
    uint8_t* __restrict__ ctrl_raw,
    uint8_t* __restrict__ stats_raw,
    uint32_t first_layer,
    uint32_t count)
{
    const uint32_t i = threadIdx.x;
    if (blockIdx.x != 0u || i >= count) return;
    const uint32_t lid = first_layer + i;
    mflashkv_gpu::MFlashKvLayerCtrl* c =
        reinterpret_cast<mflashkv_gpu::MFlashKvLayerCtrl*>(ctrl_raw) + lid;
    const uint32_t cur = c->epoch;
    if (cur == 0u || cur >= kMetaEpoch18Mask) {
        c->epoch = 1u;
        c->force_miss = 1u;
        c->force_miss_skipped = 0u;
    } else {
        c->epoch = cur + 1u;
    }
    c->step_seq = 0u;
    c->miss_cnt[0] = 0;
    c->miss_cnt[1] = 0;
    c->admit_done_cnt = 0u;
    c->epoch_bumps += 1u;
    if (stats_raw != nullptr) {
        LanternHolaLayerStats* st = reinterpret_cast<LanternHolaLayerStats*>(stats_raw) + lid;
        st->mean = 0.0f;
        st->m2 = 0.0f;
        st->count = 0u;
        st->tau_pin = 0.0f;
        st->pinned_cnt = 0u;
        st->evict_cnt = 0u;
        st->pin_demote_cnt = 0u;
        st->last_psi_max = 0.0f;
        surprise_kv::rm_reset_epoch_state(*st);
    }
}

template <uint32_t SLOT_U4, bool HAS_FAS, bool EDEN_MODE>
__global__ __launch_bounds__(32)
void lhf_write_through_kernel(
    const uint4* __restrict__ kv_src_u4,
    uint4* __restrict__ pool_l_u4,
    uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint32_t* __restrict__ clock_l,
    uint8_t* __restrict__ ctrl_l_raw,
    const float* __restrict__ psi_layer,
    uint8_t* __restrict__ stats_l_raw,
    const float* __restrict__ u_l_rot,
    uint32_t layer_id,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int host_past_len,
    const int32_t* __restrict__ d_past_len,
    int M,
    int max_seq_cap,
    uint32_t gdp_v_heads,
    uint32_t alpha_q8,
    uint32_t pin_cap_per_set,
    uint32_t warmup_min,
    float k_sigma,
    float sigma_clip,
    float tau_floor,
    float static_tau,
    const int32_t* __restrict__ d_early_stop,
    const int32_t* __restrict__ d_write_pos)
{
    if (blockIdx.x != 0u || lhf_should_early_exit(d_early_stop)) return;
    const int lane = static_cast<int>(threadIdx.x);
    mflashkv_gpu::MFlashKvLayerCtrl* ctrl =
        reinterpret_cast<mflashkv_gpu::MFlashKvLayerCtrl*>(ctrl_l_raw);
    const uint32_t cur_epoch = lhf_ld_u32_acq(&ctrl->epoch) & kMetaEpoch18Mask;
    const uint32_t cur_step = lhf_ld_u32_acq(&ctrl->step_seq) & kMetaStepMask;
    if (cur_epoch == 0u || lhf_ld_u32_acq(&ctrl->force_miss) != 0u) return;

    LanternHolaLayerStats* st = reinterpret_cast<LanternHolaLayerStats*>(stats_l_raw);
    const int base_pos = (d_past_len != nullptr) ? lhf_ld_i32_acq(d_past_len) : host_past_len;
    const uint32_t eff_hv = (gdp_v_heads <= kMaxGdpVHeads) ? gdp_v_heads : kMaxGdpVHeads;
    const uint32_t n_partials = eff_hv * kPsiHalfSlots;

    for (int m = 0; m < M; ++m) {
        const int64_t pos64 = (d_write_pos != nullptr)
            ? static_cast<int64_t>(d_write_pos[m])
            : (static_cast<int64_t>(base_pos) + static_cast<int64_t>(m));
        if (pos64 < 0LL || pos64 > static_cast<int64_t>(mflashkv_gpu::kMaxCacheableRowIdx)) continue;
        const int32_t pos = static_cast<int32_t>(pos64);
        if (max_seq_cap > 0 && pos >= max_seq_cap) continue;

        const uint32_t set_idx = mflashkv_gpu::hash_set(pos, sets_mask, sets_shift);
        const uint32_t expected_tag = mflashkv_gpu::pack_tag(layer_id, pos);
        const size_t line_base = static_cast<size_t>(set_idx) << 2;

        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (lane < static_cast<int>(SLOT_U4)) {
            v = lhf_ld_u4_ca(kv_src_u4 + (static_cast<size_t>(pos) << 4) + lane);
        }
        uint32_t fas_q3 = 0u;
        if constexpr (HAS_FAS) {
            fas_q3 = lhf_compute_k4v2_fas_q3<EDEN_MODE>(v, u_l_rot, layer_id, lane);
        }

        uint32_t decision_packed = 0u;
        if (lane == 0) {
            uint32_t new_pin = 0u;
            if (psi_layer != nullptr && st != nullptr && m < static_cast<int>(kMaxVerifyM)) {
                float psi_m = 0.0f;
                const float* row_p = psi_layer + static_cast<size_t>(m) * eff_hv * kPsiHalfSlots;
                for (uint32_t i = 0u; i < n_partials; ++i) {
                    const float p = row_p[i];
                    if (isfinite(p)) psi_m += p;
                }
                const bool is_needle = (static_tau <= 0.0f && surprise_kv::rm_quantile_enabled(*st))
                    ? surprise_kv::rm_quantile_observe_and_classify(*st, psi_m, warmup_min, tau_floor)
                    : lhf_welford_observe_and_classify(
                          *st, psi_m, warmup_min, k_sigma, sigma_clip, tau_floor, static_tau);
                st->alpha_q8 = alpha_q8;
                new_pin = is_needle ? 1u : 0u;
            }

            const uint32_t t0 = tags_l[line_base + 0], t1 = tags_l[line_base + 1];
            const uint32_t t2 = tags_l[line_base + 2], t3 = tags_l[line_base + 3];
            uint32_t m0 = meta_l[line_base + 0], m1 = meta_l[line_base + 1];
            uint32_t m2 = meta_l[line_base + 2], m3 = meta_l[line_base + 3];
            uint32_t hand = clock_l[set_idx];
            bool already = false;
            bool demoted = false;
            uint32_t eff_fas = fas_q3;
            uint32_t eff_pin = new_pin;
            uint32_t old_pin = 0u;
            // Wave-95 Part A (e8fda8a): when Surprise-KV RM quantile mode is active, reserve
            // meta_l[11] exclusively for k8v8_resident while keeping fas_q3_hi [13:12] and
            // hola_pin [10] untouched (default legacy W87-T3 path stays 100% bit-identical).
            uint32_t skv_fas_q3 = fas_q3;
            uint32_t old_res_bit = 0u;
            const bool skv_reserve_bit11 = (st != nullptr && surprise_kv::rm_quantile_enabled(*st));
            if (skv_reserve_bit11) {
                skv_fas_q3 = fas_q3 & ~1u;
                if (t0 == expected_tag && meta_epoch18(m0) == cur_epoch) old_res_bit = meta_fas_q3(m0) & 1u;
                else if (t1 == expected_tag && meta_epoch18(m1) == cur_epoch) old_res_bit = meta_fas_q3(m1) & 1u;
                else if (t2 == expected_tag && meta_epoch18(m2) == cur_epoch) old_res_bit = meta_fas_q3(m2) & 1u;
                else if (t3 == expected_tag && meta_epoch18(m3) == cur_epoch) old_res_bit = meta_fas_q3(m3) & 1u;
            }
            const uint32_t victim = lhf_select_victim_regs(
                t0, t1, t2, t3, m0, m1, m2, m3, hand,
                expected_tag, cur_epoch, cur_step,
                skv_fas_q3, new_pin, alpha_q8, pin_cap_per_set,
                already, eff_fas, eff_pin, demoted, old_pin);
            if (skv_reserve_bit11) {
                eff_fas = (eff_fas & ~1u) | (already ? old_res_bit : 0u);
            }
            meta_l[line_base + 0] = m0; meta_l[line_base + 1] = m1;
            meta_l[line_base + 2] = m2; meta_l[line_base + 3] = m3;
            clock_l[set_idx] = hand;
            if (st != nullptr) {
                if (demoted) st->pin_demote_cnt += 1u;
                if (old_pin == 0u && eff_pin != 0u) st->pinned_cnt += 1u;
                if (!already && lhf_get4(t0, t1, t2, t3, victim) != 0u &&
                    meta_epoch18(lhf_get4(m0, m1, m2, m3, victim)) == cur_epoch) {
                    st->evict_cnt += 1u;
                }
            }
            decision_packed = (victim & 3u) | ((eff_pin & 1u) << 2) | ((eff_fas & 7u) << 3);
        }
        const uint32_t dp = lhf_shfl_u32(decision_packed, 0);
        const uint32_t victim = dp & 3u;
        const uint32_t eff_pin = (dp >> 2) & 1u;
        const uint32_t eff_fas = (dp >> 3) & 7u;

        if (lane < static_cast<int>(SLOT_U4)) {
            pool_l_u4[(line_base + victim) * SLOT_U4 + lane] = v;
        }
        __syncwarp();
        if (lane == 0) {
            tags_l[line_base + victim] = expected_tag;
            meta_l[line_base + victim] = pack_meta_lhf(cur_epoch, cur_step, eff_fas, eff_pin, 1u);
        }
        __syncwarp();
    }
}

template <uint32_t SLOT_U4>
__global__ __launch_bounds__(256)
void lhf_probe_gather_kernel(
    const uint4* __restrict__ kv_src_u4,
    const uint4* __restrict__ pool_l_u4,
    const uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint2* __restrict__ miss_list_l,
    uint8_t* __restrict__ ctrl_l_raw,
    const int32_t* __restrict__ d_unique_pos,
    const int32_t* __restrict__ d_union_count,
    uint4* __restrict__ d_compact_u4,
    int32_t* __restrict__ d_out_id_topk,
    uint32_t layer_id,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int max_union_slots,
    int max_seq_cap,
    int max_misses,
    int record_misses_flag,
    int fixed_count,
    const int32_t* __restrict__ d_past_len,
    int host_past_len_plus_m,
    const int32_t* __restrict__ d_early_stop)
{
    if (lhf_should_early_exit(d_early_stop)) return;
    const int raw_n = (d_union_count != nullptr)
        ? lhf_ld_i32_acq(d_union_count)
        : ((fixed_count >= 0) ? fixed_count : max_union_slots);
    const int n_sel = (raw_n <= 0) ? 0 : ((raw_n > max_union_slots) ? max_union_slots : raw_n);
    if (n_sel <= 0 && d_out_id_topk == nullptr) return;

    const bool has_d_past = (d_past_len != nullptr);
    const int32_t past_len_val = has_d_past ? lhf_ld_i32_acq(d_past_len) : 0;
    const bool has_host_seq = (!has_d_past) && (host_past_len_plus_m > 0);
    const bool record_misses = (record_misses_flag != 0);

    mflashkv_gpu::MFlashKvLayerCtrl* ctrl =
        reinterpret_cast<mflashkv_gpu::MFlashKvLayerCtrl*>(ctrl_l_raw);
    const uint32_t cur_epoch  = lhf_ld_u32_acq(&ctrl->epoch) & kMetaEpoch18Mask;
    const uint32_t cur_step   = lhf_ld_u32_acq(&ctrl->step_seq);
    const uint32_t parity     = cur_step & 1u;
    const uint32_t step_stamp = cur_step & kMetaStepMask;
    const bool force_miss     = (cur_epoch == 0u) || (lhf_ld_u32_acq(&ctrl->force_miss) != 0u);

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int slot_stride = static_cast<int>(gridDim.x) * 8;
    const int loop_limit = (d_out_id_topk != nullptr) ? max_union_slots : n_sel;

    constexpr int kMissBatchCap = 64;
    __shared__ uint2   s_miss_buf[kMissBatchCap];
    __shared__ int32_t s_miss_cnt;
    __shared__ int32_t s_flush_cnt;
    __shared__ int32_t s_global_base;
    if (record_misses) {
        if (threadIdx.x == 0u) {
            s_miss_cnt = 0;
            s_flush_cnt = 0;
            s_global_base = 0;
        }
        __syncthreads();
    }

    int iter = 0;
    for (int cta_base = static_cast<int>(blockIdx.x) * 8; cta_base < loop_limit; cta_base += slot_stride, ++iter) {
        const int slot = cta_base + warp;
        if (slot < loop_limit) {
            const bool in_range = (slot < n_sel);
            const int32_t src_p = in_range ? d_unique_pos[slot] : -1;
            const bool in_seq = has_d_past
                ? (past_len_val >= 0 && src_p <= past_len_val)
                : (!has_host_seq || src_p < host_past_len_plus_m);
            const bool valid = in_range &&
                               (src_p >= 0) &&
                               (max_seq_cap <= 0 || src_p < max_seq_cap) &&
                               in_seq;
            if (d_out_id_topk != nullptr && lane == 0) {
                d_out_id_topk[slot] = valid ? slot : -1;
            }
            if (valid) {
                const bool cacheable = mflashkv_gpu::row_idx_cacheable(src_p);
                int hit_way = -1;
                uint32_t set_idx = 0u;
                if (cacheable && !force_miss) {
                    set_idx = mflashkv_gpu::hash_set(src_p, sets_mask, sets_shift);
                    const uint32_t expected_tag = mflashkv_gpu::pack_tag(layer_id, src_p);
                    hit_way = lhf_probe_4way_hit(tags_l, meta_l, set_idx, expected_tag, cur_epoch, step_stamp, record_misses, lane);
                }

                const size_t dst_row = static_cast<size_t>(slot) << 4;
                if (hit_way >= 0) {
                    if (lane < 16) {
                        uint4 v;
                        if (lane < static_cast<int>(SLOT_U4)) {
                            const size_t src_idx = ((static_cast<size_t>(set_idx) << 2) + hit_way) * SLOT_U4 + lane;
                            v = lhf_ld_u4_ca(pool_l_u4 + src_idx);
                        } else {
                            v = make_uint4(0u, 0u, 0u, 0u);
                        }
                        d_compact_u4[dst_row + lane] = v;
                    }
                } else {
                    if (lane < 16) {
                        const uint4 v = lhf_ld_u4_nt(kv_src_u4 + (static_cast<size_t>(src_p) << 4) + lane);
                        d_compact_u4[dst_row + lane] = v;
                    }
                    if (record_misses && cacheable && lane == 0) {
                        const int l_idx = atomicAdd(&s_miss_cnt, 1);
                        if (l_idx >= 0 && l_idx < kMissBatchCap) {
                            s_miss_buf[l_idx] = make_uint2(static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p));
                        } else {
                            const int m_idx = lhf_atomic_add_i32_rlx(&ctrl->miss_cnt[parity], 1);
                            if (m_idx >= 0 && m_idx < max_misses) {
                                miss_list_l[m_idx] = make_uint2(static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p));
                            }
                        }
                    }
                }
            }
        }
        if (record_misses && ((iter & 7) == 7)) {
            lhf_flush_cta_misses<kMissBatchCap>(
                s_miss_buf, &s_miss_cnt, &s_flush_cnt, &s_global_base,
                &ctrl->miss_cnt[parity], miss_list_l, max_misses);
        }
    }
    if (record_misses) {
        lhf_flush_cta_misses<kMissBatchCap>(
            s_miss_buf, &s_miss_cnt, &s_flush_cnt, &s_global_base,
            &ctrl->miss_cnt[parity], miss_list_l, max_misses);
    }
}

template <uint32_t SLOT_U4, bool HAS_FAS, bool EDEN_MODE>
__global__ __launch_bounds__(32)
void lhf_admit_misses_kernel(
    const uint4* __restrict__ d_compact_u4,
    const uint4* __restrict__ kv_src_u4,
    uint4* __restrict__ pool_l_u4,
    uint32_t* __restrict__ tags_l,
    uint32_t* __restrict__ meta_l,
    uint32_t* __restrict__ clock_l,
    const uint2* __restrict__ miss_list_l,
    uint8_t* __restrict__ ctrl_l_raw,
    const float* __restrict__ u_l_rot,
    uint32_t layer_id,
    uint32_t sets_per_layer,
    uint32_t sets_mask,
    uint32_t sets_shift,
    int max_union_slots,
    int max_seq_cap,
    int max_misses,
    uint32_t alpha_q8,
    uint32_t pin_cap_per_set,
    const int32_t* __restrict__ d_early_stop)
{
    const bool early_stop = lhf_should_early_exit(d_early_stop);
    const int lane = static_cast<int>(threadIdx.x);
    const uint32_t owner_id = blockIdx.x;
    const uint32_t owner_cnt = gridDim.x;
    const uint32_t owner_mask = owner_cnt - 1u;

    mflashkv_gpu::MFlashKvLayerCtrl* ctrl =
        reinterpret_cast<mflashkv_gpu::MFlashKvLayerCtrl*>(ctrl_l_raw);
    const uint32_t cur_epoch      = lhf_ld_u32_acq(&ctrl->epoch) & kMetaEpoch18Mask;
    const uint32_t cur_step       = lhf_ld_u32_acq(&ctrl->step_seq);
    const uint32_t parity         = cur_step & 1u;
    const uint32_t cur_step_stamp = cur_step & kMetaStepMask;
    const bool force_miss         = (lhf_ld_u32_acq(&ctrl->force_miss) != 0u);
    const int32_t raw_miss        = lhf_ld_i32_acq(&ctrl->miss_cnt[parity]);
    const int n_miss = (raw_miss <= 0) ? 0 : ((raw_miss > max_misses) ? max_misses : raw_miss);

    if (force_miss) {
        if (!early_stop) {
            for (uint32_t s = owner_id; s < sets_per_layer; s += owner_cnt) {
                if (lane < 4) {
                    tags_l[(static_cast<size_t>(s) << 2) + lane] = 0u;
                    meta_l[(static_cast<size_t>(s) << 2) + lane] = 0u;
                }
                if (lane == 0) {
                    clock_l[s] = 0u;
                }
            }
            __syncwarp();
        } else if (lane == 0) {
            lhf_st_u32_rlx(&ctrl->force_miss_skipped, 1u);
        }
    }

    if (!early_stop && cur_epoch != 0u && n_miss > 0) {
        for (int base_i = 0; base_i < n_miss; base_i += 32) {
            const int idx = base_i + lane;
            uint32_t lane_slot = 0u;
            int32_t  lane_src_p = -1;
            uint32_t lane_set = 0u;
            bool lane_mine = false;
            if (idx < n_miss) {
                const uint2 entry = miss_list_l[idx];
                lane_slot  = entry.x;
                lane_src_p = static_cast<int32_t>(entry.y);
                if (mflashkv_gpu::row_idx_cacheable(lane_src_p) && (max_seq_cap <= 0 || lane_src_p < max_seq_cap)) {
                    lane_set = mflashkv_gpu::hash_set(lane_src_p, sets_mask, sets_shift);
                    lane_mine = ((lane_set & owner_mask) == owner_id);
                }
            }
            uint32_t match_mask = lhf_ballot(lane_mine ? 1u : 0u);
            while (match_mask != 0u) {
                const int b = __ffs(static_cast<int>(match_mask)) - 1;
                match_mask &= (match_mask - 1u);
                const int32_t  slot    = static_cast<int32_t>(lhf_shfl_u32(lane_slot, b));
                const int32_t  src_p   = static_cast<int32_t>(lhf_shfl_u32(static_cast<uint32_t>(lane_src_p), b));
                const uint32_t set_idx = lhf_shfl_u32(lane_set, b);

                const uint32_t expected_tag = mflashkv_gpu::pack_tag(layer_id, src_p);
                const size_t line_base = static_cast<size_t>(set_idx) << 2;

                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                uint32_t fas_q3 = 0u;
                if constexpr (HAS_FAS) {
                    if (lane < static_cast<int>(SLOT_U4)) {
                        if (d_compact_u4 != nullptr && slot >= 0 && slot < max_union_slots) {
                            v = lhf_ld_u4_ca(d_compact_u4 + (static_cast<size_t>(slot) << 4) + lane);
                        } else {
                            v = lhf_ld_u4_nt(kv_src_u4 + (static_cast<size_t>(src_p) << 4) + lane);
                        }
                    }
                    fas_q3 = lhf_compute_k4v2_fas_q3<EDEN_MODE>(v, u_l_rot, layer_id, lane);
                }

                uint32_t decision = 0u; // bit 2 = skip_copy, bits [1:0] = victim, bits [5:3] = eff_fas, bit 6 = eff_pin
                if (lane == 0) {
                    const uint32_t t0 = tags_l[line_base + 0], t1 = tags_l[line_base + 1];
                    const uint32_t t2 = tags_l[line_base + 2], t3 = tags_l[line_base + 3];
                    uint32_t m0 = meta_l[line_base + 0], m1 = meta_l[line_base + 1];
                    uint32_t m2 = meta_l[line_base + 2], m3 = meta_l[line_base + 3];
                    uint32_t hand = clock_l[set_idx];
                    bool already = false;
                    bool demoted = false;
                    uint32_t eff_fas = fas_q3;
                    uint32_t eff_pin = 0u;
                    uint32_t old_pin = 0u;
                    const uint32_t victim = lhf_select_victim_regs(
                        t0, t1, t2, t3, m0, m1, m2, m3, hand,
                        expected_tag, cur_epoch, cur_step_stamp,
                        fas_q3, /*new_pin=*/0u, alpha_q8, pin_cap_per_set,
                        already, eff_fas, eff_pin, demoted, old_pin);
                    meta_l[line_base + 0] = m0; meta_l[line_base + 1] = m1;
                    meta_l[line_base + 2] = m2; meta_l[line_base + 3] = m3;
                    clock_l[set_idx] = hand;
                    decision = (already ? 4u : 0u) | (victim & 3u) | ((eff_fas & 7u) << 3) | ((eff_pin & 1u) << 6);
                }
                decision = lhf_shfl_u32(decision, 0);
                if ((decision & 4u) != 0u) continue;
                const uint32_t victim  = decision & 3u;
                const uint32_t eff_fas = (decision >> 3) & 7u;
                const uint32_t eff_pin = (decision >> 6) & 1u;

                if (lane < static_cast<int>(SLOT_U4)) {
                    if constexpr (!HAS_FAS) {
                        if (d_compact_u4 != nullptr && slot >= 0 && slot < max_union_slots) {
                            v = lhf_ld_u4_ca(d_compact_u4 + (static_cast<size_t>(slot) << 4) + lane);
                        } else {
                            v = lhf_ld_u4_nt(kv_src_u4 + (static_cast<size_t>(src_p) << 4) + lane);
                        }
                    }
                    pool_l_u4[(line_base + victim) * SLOT_U4 + lane] = v;
                }
                __syncwarp();
                if (lane == 0) {
                    tags_l[line_base + victim] = expected_tag;
                    meta_l[line_base + victim] = pack_meta_lhf(cur_epoch, cur_step_stamp, eff_fas, eff_pin, 1u);
                }
                __syncwarp();
            }
        }
    }

    if (lane == 0) {
        const uint32_t done = lhf_atomic_add_u32_acq_rel(&ctrl->admit_done_cnt, 1u) + 1u;
        if (done == owner_cnt) {
            if (!early_stop) {
                ctrl->last_misses = static_cast<uint32_t>(n_miss);
                if (raw_miss > max_misses) {
                    ctrl->miss_overflow_cnt += 1u;
                }
            } else {
                ctrl->last_misses = 0u;
            }
            lhf_st_i32_rlx(&ctrl->miss_cnt[parity], 0);
            lhf_st_u32_rlx(&ctrl->admit_done_cnt, 0u);
            if (force_miss) {
                const uint32_t skipped = lhf_ld_u32_rlx(&ctrl->force_miss_skipped);
                lhf_st_u32_rlx(&ctrl->force_miss_skipped, 0u);
                if (skipped == 0u) {
                    lhf_st_u32_rlx(&ctrl->force_miss, 0u);
                }
            }
            lhf_st_u32_rel(&ctrl->step_seq, cur_step + 1u);
        }
    }
}

inline int lhf_gather_grid_blocks(int max_union_slots) noexcept {
    return std::min(192, std::max(32, (max_union_slots + 7) / 8));
}

} // namespace

void launch_lhf_init_stats(const LanternHolaGpuCtx& ctx, uint32_t num_layers, cudaStream_t stream) {
    if (num_layers == 0u || (!ctx.layer_stats && !ctx.psi_partials)) return;
    lhf_init_stats_kernel<<<1, 32, 0, stream>>>(
        ctx.psi_partials, reinterpret_cast<uint8_t*>(ctx.layer_stats), num_layers);
}

void launch_lhf_invalidate_all(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    cudaStream_t stream)
{
    if (!slab.base || !slab.lay.valid) return;
    lhf_bump_epoch_kernel<<<1, 32, 0, stream>>>(
        slab.base + slab.lay.ctrl_off,
        reinterpret_cast<uint8_t*>(ctx.layer_stats),
        0u, slab.lay.num_layers);
}

void launch_lhf_invalidate_layer(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    uint32_t layer_id,
    cudaStream_t stream)
{
    if (!slab.base || !slab.lay.valid || layer_id >= slab.lay.num_layers) return;
    lhf_bump_epoch_kernel<<<1, 32, 0, stream>>>(
        slab.base + slab.lay.ctrl_off,
        reinterpret_cast<uint8_t*>(ctx.layer_stats),
        layer_id, 1u);
}

void launch_lhf_write_through(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev,
    int host_past_len,
    const int32_t* d_past_len,
    int M,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    const int32_t* d_write_pos)
{
    if (!slab.base || !slab.lay.valid || !kv_cache_host_dev || layer_id >= slab.lay.num_layers || M <= 0) return;
    const auto* kv_u4 = reinterpret_cast<const uint4*>(kv_cache_host_dev);
    auto* pool_u4     = reinterpret_cast<uint4*>(slab.pool_ptr(layer_id));
    uint32_t* tags_l  = slab.tags_ptr(layer_id);
    uint32_t* meta_l  = slab.meta_ptr(layer_id);
    uint32_t* clock_l = slab.clock_ptr(layer_id);
    uint8_t* ctrl_raw = reinterpret_cast<uint8_t*>(slab.ctrl_ptr(layer_id));
    const float* psi_l = ctx.psi_layer_ptr(layer_id);
    uint8_t* stats_raw = reinterpret_cast<uint8_t*>(ctx.stats_layer_ptr(layer_id));
    const float* u_rot = ctx.u_l_rot;
    const uint32_t a_q8 = ctx.layer_alpha_q8(layer_id);
    const bool has_fas = (u_rot != nullptr);

    auto dispatch = [&]<uint32_t SLOT_U4>() {
        if (!has_fas) {
            lhf_write_through_kernel<SLOT_U4, false, false><<<1, 32, 0, stream>>>(
                kv_u4, pool_u4, tags_l, meta_l, clock_l, ctrl_raw, psi_l, stats_raw, nullptr,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                host_past_len, d_past_len, M, max_seq_cap,
                ctx.gdp_v_heads, 0u, ctx.pin_cap_per_set, ctx.warmup_min,
                ctx.k_sigma, ctx.sigma_clip, ctx.tau_floor, ctx.static_tau,
                d_early_stop, d_write_pos);
        } else if (ctx.eden_mode) {
            lhf_write_through_kernel<SLOT_U4, true, true><<<1, 32, 0, stream>>>(
                kv_u4, pool_u4, tags_l, meta_l, clock_l, ctrl_raw, psi_l, stats_raw, u_rot,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                host_past_len, d_past_len, M, max_seq_cap,
                ctx.gdp_v_heads, a_q8, ctx.pin_cap_per_set, ctx.warmup_min,
                ctx.k_sigma, ctx.sigma_clip, ctx.tau_floor, ctx.static_tau,
                d_early_stop, d_write_pos);
        } else {
            lhf_write_through_kernel<SLOT_U4, true, false><<<1, 32, 0, stream>>>(
                kv_u4, pool_u4, tags_l, meta_l, clock_l, ctrl_raw, psi_l, stats_raw, u_rot,
                layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
                host_past_len, d_past_len, M, max_seq_cap,
                ctx.gdp_v_heads, a_q8, ctx.pin_cap_per_set, ctx.warmup_min,
                ctx.k_sigma, ctx.sigma_clip, ctx.tau_floor, ctx.static_tau,
                d_early_stop, d_write_pos);
        }
    };
    if (slab.lay.slot_bytes == 240u) dispatch.template operator()<15u>();
    else if (slab.lay.slot_bytes == 224u) dispatch.template operator()<14u>();
    else dispatch.template operator()<16u>();
}

void launch_lhf_probe_gather(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    uint8_t* d_compact_kv,
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    bool record_misses,
    const int32_t* d_past_len,
    int host_past_len_plus_m,
    int32_t* d_out_id_topk,
    int fixed_count)
{
    if (!slab.base || !slab.lay.valid || !kv_cache_host_dev || !d_unique_pos ||
        !d_compact_kv || layer_id >= slab.lay.num_layers || max_union_slots <= 0) {
        return;
    }
    if (d_union_count == nullptr && fixed_count == 0 && d_out_id_topk == nullptr) return;
    const int grid = lhf_gather_grid_blocks(max_union_slots);
    const auto* kv_u4    = reinterpret_cast<const uint4*>(kv_cache_host_dev);
    const auto* pool_u4  = reinterpret_cast<const uint4*>(slab.pool_ptr(layer_id));
    const uint32_t* tags = slab.tags_ptr(layer_id);
    uint32_t* meta       = slab.meta_ptr(layer_id);
    auto* miss_l         = reinterpret_cast<uint2*>(slab.miss_raw_ptr(layer_id));
    uint8_t* ctrl_raw    = reinterpret_cast<uint8_t*>(slab.ctrl_ptr(layer_id));
    auto* cmp_u4         = reinterpret_cast<uint4*>(d_compact_kv);
    const int max_m      = static_cast<int>(slab.lay.max_misses_per_layer);
    const int rec_flag   = record_misses ? 1 : 0;

    if (slab.lay.slot_bytes == 240u) {
        lhf_probe_gather_kernel<15u><<<grid, 256, 0, stream>>>(
            kv_u4, pool_u4, tags, meta, miss_l, ctrl_raw,
            d_unique_pos, d_union_count, cmp_u4, d_out_id_topk,
            layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
            max_union_slots, max_seq_cap, max_m, rec_flag, fixed_count,
            d_past_len, host_past_len_plus_m, d_early_stop);
    } else if (slab.lay.slot_bytes == 224u) {
        lhf_probe_gather_kernel<14u><<<grid, 256, 0, stream>>>(
            kv_u4, pool_u4, tags, meta, miss_l, ctrl_raw,
            d_unique_pos, d_union_count, cmp_u4, d_out_id_topk,
            layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
            max_union_slots, max_seq_cap, max_m, rec_flag, fixed_count,
            d_past_len, host_past_len_plus_m, d_early_stop);
    } else {
        lhf_probe_gather_kernel<16u><<<grid, 256, 0, stream>>>(
            kv_u4, pool_u4, tags, meta, miss_l, ctrl_raw,
            d_unique_pos, d_union_count, cmp_u4, d_out_id_topk,
            layer_id, slab.lay.sets_mask, slab.lay.sets_shift,
            max_union_slots, max_seq_cap, max_m, rec_flag, fixed_count,
            d_past_len, host_past_len_plus_m, d_early_stop);
    }
}

void launch_lhf_admit_misses(
    const mflashkv_gpu::MFlashKvGpuSlab& slab,
    const LanternHolaGpuCtx& ctx,
    uint32_t layer_id,
    const uint8_t* d_compact_kv,
    const uint8_t* kv_cache_host_dev,
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop,
    uint32_t owner_blocks)
{
    if (!slab.base || !slab.lay.valid || layer_id >= slab.lay.num_layers) return;
    if (!d_compact_kv && !kv_cache_host_dev) return;
    uint32_t g = mflashkv_gpu::is_pow2_u32(owner_blocks) ? owner_blocks : mflashkv_gpu::kDefaultOwnerBlocks;
    if (g > slab.lay.sets_per_layer) g = slab.lay.sets_per_layer;
    if (g == 0u) g = 1u;

    const auto* cmp_u4   = reinterpret_cast<const uint4*>(d_compact_kv);
    const auto* kv_u4    = reinterpret_cast<const uint4*>(kv_cache_host_dev);
    auto* pool_u4        = reinterpret_cast<uint4*>(slab.pool_ptr(layer_id));
    uint32_t* tags       = slab.tags_ptr(layer_id);
    uint32_t* meta       = slab.meta_ptr(layer_id);
    uint32_t* clock_l    = slab.clock_ptr(layer_id);
    const auto* miss_l   = reinterpret_cast<const uint2*>(slab.miss_raw_ptr(layer_id));
    uint8_t* ctrl_raw    = reinterpret_cast<uint8_t*>(slab.ctrl_ptr(layer_id));
    const int max_m      = static_cast<int>(slab.lay.max_misses_per_layer);
    const float* u_rot   = ctx.u_l_rot;
    const uint32_t a_q8  = ctx.layer_alpha_q8(layer_id);
    const bool has_fas   = (u_rot != nullptr);

    auto dispatch = [&]<uint32_t SLOT_U4>() {
        if (!has_fas) {
            lhf_admit_misses_kernel<SLOT_U4, false, false><<<g, 32, 0, stream>>>(
                cmp_u4, kv_u4, pool_u4, tags, meta, clock_l, miss_l, ctrl_raw, nullptr,
                layer_id, slab.lay.sets_per_layer, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, 0u, ctx.pin_cap_per_set, d_early_stop);
        } else if (ctx.eden_mode) {
            lhf_admit_misses_kernel<SLOT_U4, true, true><<<g, 32, 0, stream>>>(
                cmp_u4, kv_u4, pool_u4, tags, meta, clock_l, miss_l, ctrl_raw, u_rot,
                layer_id, slab.lay.sets_per_layer, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, a_q8, ctx.pin_cap_per_set, d_early_stop);
        } else {
            lhf_admit_misses_kernel<SLOT_U4, true, false><<<g, 32, 0, stream>>>(
                cmp_u4, kv_u4, pool_u4, tags, meta, clock_l, miss_l, ctrl_raw, u_rot,
                layer_id, slab.lay.sets_per_layer, slab.lay.sets_mask, slab.lay.sets_shift,
                max_union_slots, max_seq_cap, max_m, a_q8, ctx.pin_cap_per_set, d_early_stop);
        }
    };
    if (slab.lay.slot_bytes == 240u) dispatch.template operator()<15u>();
    else if (slab.lay.slot_bytes == 224u) dispatch.template operator()<14u>();
    else dispatch.template operator()<16u>();
}

} // namespace lantern_hola_fas
} // namespace nemochonk
} // namespace hf
