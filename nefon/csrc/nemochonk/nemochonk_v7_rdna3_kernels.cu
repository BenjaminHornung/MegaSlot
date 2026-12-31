// ============================================================================
// Wave-7D #1: Core-v7 (-214 MiB VRAM Unlock) — Standalone HIP gfx1100 TU
// ============================================================================
// Sole translation unit defining and launching:
//   1. k1s_int8_sudot4_kernel              (v_dot4_i32_iu8, M=1..4)
//   2. k1s_int8_wmma_iu8_kernel            (v_wmma_i32_16x16x16_iu8, M=8..16)
//   3. lm_head_tiered_654_1dispatch_kernel (1-dispatch 6/5/4 bpw, 1,152 WGs)
//   4. fused_dlc_gemv_lora_w32_kernel      (DLC=1 + delta*=128 B, VGPR<=32)
//
// Compile target (offline ROCm 10.3, gfx1100, Wave32, VOPD=0):
//   hipcc --offload-arch=gfx1100 -O3 -mllvm -amdgpu-enable-vopd=0 \
//     -I nefon/include -S nefon/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu \
//     -o /tmp/v7_rdna3.s
//
// Invariants:
//   - Zero VOPD (0 v_dual_ instructions with -amdgpu-enable-vopd=0)
//   - Zero grid.sync() / cooperative launch
//   - <= 96 VGPR, 0/0 SGPR/VGPR spills across all three kernels
//   - __builtin_nontemporal_load (DLC=1 MALL bypass) on streaming weights
//   - Independent 2-accumulator OP-Diag/svh design (acc_lora never sees svh)
//   - Live alpha_0 in [0, 1.15] costs 0 us (group scale multiply on g=0..1)
// ============================================================================

#include "nemochonk_v7_rdna3_kernels.cuh"
#include "nemochonk_draft_head_16k.hpp"
#include "m56_fast_path.hpp"
#include "graph_any_order.hpp"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace hf {
namespace nemochonk {
namespace v7_rdna3 {

namespace {

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ bool dh16_early_stopped(const int32_t* d_early_stop) noexcept {
    if (d_early_stop == nullptr) return false;
    const int st = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(const_cast<int32_t*>(d_early_stop), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    return st != 0;
}
#else
__device__ __forceinline__ bool dh16_early_stopped(const int32_t* d_early_stop) noexcept {
    return d_early_stop != nullptr && *reinterpret_cast<const volatile int32_t*>(d_early_stop) != 0;
}
#endif

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

// ----------------------------------------------------------------------------
// DLC=1 Non-Temporal Streaming Load Helpers (MALL Bypass on gfx1100)
// Uses integer scalar __builtin_nontemporal_load to avoid Clang vector/half
// overload issues while guaranteeing `dlc` on global_load_* instructions.
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t nt_load_u32(const uint32_t* ptr) noexcept {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ int32_t nt_load_i32(const int32_t* ptr) noexcept {
    return static_cast<int32_t>(
        __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr)));
}

__device__ __forceinline__ uint16_t nt_load_u16(const uint16_t* ptr) noexcept {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ float nt_load_f32(const float* ptr) noexcept {
    const uint32_t bits =
        __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ float4 nt_load_f4(const float4* ptr) noexcept {
    // Use 4 explicit scalar uint32_t __builtin_nontemporal_load calls (ROCm 10.3 Clang
    // miscompiles ext_vector_type(4) __builtin_nontemporal_load into a single broadcast
    // global_load_b32). Scalar loads coalesce cleanly with guaranteed `dlc` on gfx1100.
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    const uint32_t w0 = __builtin_nontemporal_load(p + 0);
    const uint32_t w1 = __builtin_nontemporal_load(p + 1);
    const uint32_t w2 = __builtin_nontemporal_load(p + 2);
    const uint32_t w3 = __builtin_nontemporal_load(p + 3);
    return make_float4(__builtin_bit_cast(float, w0),
                       __builtin_bit_cast(float, w1),
                       __builtin_bit_cast(float, w2),
                       __builtin_bit_cast(float, w3));
}

__device__ __forceinline__ uint2 nt_load_u2(const uint2* ptr) noexcept {
    // Two explicit scalar uint32_t __builtin_nontemporal_load calls (ROCm 10.3
    // workaround matching nt_load_f4; avoids vector __builtin_nontemporal_load bug).
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    const uint32_t w0 = __builtin_nontemporal_load(p + 0);
    const uint32_t w1 = __builtin_nontemporal_load(p + 1);
    return make_uint2(w0, w1);
}

__device__ __forceinline__ float f16_bits_to_f32_dev(uint16_t bits) noexcept {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float bf16_bits_to_f32_dev(uint16_t bits) noexcept {
    return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
}

// ----------------------------------------------------------------------------
// Exact Wave32 In-Register WHT-128 (32 lanes x 4 floats = 128 elements)
// Bit-matches K1s_int8.cl::wht128_wave32 and nemochonk_lora_int8.hpp.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void wht128_wave32(float v[4]) noexcept {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[2] = a0 - a2;
    v[1] = a1 + a3;
    v[3] = a1 - a3;

    const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float x = v[k];
        float p;
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x041Fu));
        x = (lane & 1u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x081Fu));
        x = (lane & 2u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x101Fu));
        x = (lane & 4u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x201Fu));
        x = (lane & 8u) ? (p - x) : (x + p);
        p = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), 0x401Fu));
        x = (lane & 16u) ? (p - x) : (x + p);
        v[k] = x * kWht128InvSqrt;
    }
}

// ----------------------------------------------------------------------------
// Bit-Exact EXL3 mul1 Codebook Decode (matches mcg_codebook.cuh & K1s_int8.cl)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float decode_mul1_f32(uint32_t state16) noexcept {
    const uint32_t x = (state16 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t sum = __builtin_amdgcn_sad_u8(x, 0u, kExl3Mul1Acc);
    const __half hval = __ushort_as_half(static_cast<uint16_t>(sum));
    const __half out = __hfma(hval,
                              __ushort_as_half(kExl3Mul1KInvF16Bits),
                              __ushort_as_half(kExl3Mul1KBiasF16Bits));
    return __half2float(out);
}

// ----------------------------------------------------------------------------
// Wave32 Butterfly Sum Reduction via ds_swizzle (0 LDS, 0 lane divergence)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float wave32_sum_reduce(float acc) noexcept {
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x041Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x081Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x101Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x201Fu));
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, acc), 0x401Fu));
    return acc;
}

template <uint32_t PATTERN>
__device__ __forceinline__ float wave32_xor_f32(float x) noexcept {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, x), PATTERN));
}

template <uint32_t PATTERN>
__device__ __forceinline__ uint32_t wave32_xor_u32(uint32_t x) noexcept {
    return __builtin_amdgcn_ds_swizzle(x, PATTERN);
}

// ============================================================================
// W19-C07 / W28-1: Core v7 16K L3-Resident Draft-Head Device Helpers & Partials
//   - MALL-cached loads (no DLC=1 bypass!) so the 30-36 MiB slab stays L3-hot.
//   - 384 WGs x 256 threads (8 Wave32s/WG) = 3,072 waves = 4 WGs/CU x 96 CUs
//     (16 waves/SIMD = 100% occupancy on gfx1100 at <= 96 VGPRs & <= 16 KiB LDS).
//   - Zero-LDS EXL3 ring256 decoder (global_load_b64 + ds_bpermute, 0 ds_store,
//     0 s_barrier, 4x software-pipelined loads in flight).
//   - Wave-uniform row indexing via readfirstlane -> SGPR-base global_load_b64.
//   - Multi-M batched kernel (BM=4/8) reads & decodes W_draft ONCE per batch.
//   - Bounded static __device__ partials (144 KiB BSS): zero hipMalloc, graph-safe.
// ============================================================================
constexpr uint32_t kDh16MaxPartWgs = 384u;   // 4 WGs/CU exact on 96 CUs (gfx1100)
constexpr uint32_t kDh16MaxChunkM = 32u;
constexpr uint32_t kDh16HdsCap = 3072u;      // 12 KiB LDS (fits 4 WGs/CU = 51.2 KiB <= 64 KiB)
constexpr uint32_t kDh16RowsPerWg = 8u;      // 8 Wave32s / WG (256 threads/WG)
constexpr uint32_t kDh16ThreadsPerWg = kDh16RowsPerWg * 32u;
constexpr uint32_t kDh16InvalidGid = 0xFFFFFFFFu;

__device__ float g_dh16_part_max[kDh16MaxChunkM * kDh16MaxPartWgs];
__device__ uint32_t g_dh16_part_gid[kDh16MaxChunkM * kDh16MaxPartWgs];
__device__ float g_dh16_part_sum[kDh16MaxChunkM * kDh16MaxPartWgs];
// Wave-96: exact Shannon entropy partial accumulator sum_i exp(z_i - m) * (z_i - m).
__device__ float g_dh16_part_sz[kDh16MaxChunkM * kDh16MaxPartWgs];
// W35-2: Extra bounded BSS partials exclusively for DICE mode (zero hipMalloc, zero greedy impact!).
//   g_dh16_part_score    holds perturbed best score (val * inv_t + gumbel),
//   g_dh16_part_max      holds best_raw (unperturbed raw logit when mode=0; scaled val*inv_t when mode=1),
//   g_dh16_part_mrun     holds true UNPERTURBED WG max (raw when mode=0; scaled val*inv_t when mode=1),
//   g_dh16_part_mrun_gid holds unperturbed WG argmax gid (mode=1 min_p fallback safety).
__device__ float g_dh16_part_score[kDh16MaxChunkM * kDh16MaxPartWgs];
__device__ float g_dh16_part_mrun[kDh16MaxChunkM * kDh16MaxPartWgs];
__device__ uint32_t g_dh16_part_mrun_gid[kDh16MaxChunkM * kDh16MaxPartWgs];
__device__ uint32_t g_dh16_arrivals = 0u; // Wave-83 Track 5: last-WG arrival counter for M=1 fused stage1+2
// Wave-84 Track D: Extra bounded BSS partials for single-row greedy Top-2 (0 B hipMalloc, graph-safe).
__device__ float g_dh16_part_max2[kDh16MaxPartWgs];
__device__ uint32_t g_dh16_part_gid2[kDh16MaxPartWgs];

// Exact bit-for-bit mirror of nemochonk_kernels.cu::sampler_hash_gumbel + kSamplerRowMix
// (shared RNG field with verify stage, 0 B RNG state transfer).
constexpr uint64_t kDh16SamplerRowMix = 0x517cc1b727220a95ULL;

__device__ __forceinline__ uint64_t dh16_sampler_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float dh16_sampler_hash_u01(uint64_t seed, int m, uint32_t tag) noexcept {
    const uint64_t h = dh16_sampler_splitmix64(
        seed ^ (static_cast<uint64_t>(m + 1) * kDh16SamplerRowMix) ^
        (static_cast<uint64_t>(tag) * 0x94d049bb133111ebULL));
    // Strict open interval (0, 1) with full 32-bit tail precision; clamp below 1.0f to match
    // nemochonk_kernels.cu::sampler_hash_u01 bit-for-bit on uint32_t(h) == 0xFFFFFFFFu.
    const float u = (static_cast<float>(static_cast<uint32_t>(h)) + 0.5f) * 2.3283064365386963e-10f;
    return fminf(u, 0.99999994f);
}

__device__ __forceinline__ float dh16_sampler_hash_gumbel(uint64_t seed, int m, uint32_t v) noexcept {
    const float vu = dh16_sampler_hash_u01(seed, m, v);
    // E = -log(1 - vu) ~ Exp(1), exact in upper tail (small vu -> small E -> large Gumbel!)
    const float e = (vu < 1e-4f)
        ? (vu + 0.5f * vu * vu)
        : ((vu < 0.5f) ? (-log1pf(-vu)) : (-__logf(1.0f - vu)));
    return -__logf(e);
}

__device__ __forceinline__ float dh16_fp8_e4m3fn_to_f32_dev(uint8_t x) noexcept {
    const uint32_t sign = static_cast<uint32_t>(x & 0x80u) << 24;
    const uint32_t exp = (x >> 3) & 0x0Fu;
    const uint32_t mant = x & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return __builtin_bit_cast(float, sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) return __builtin_bit_cast(float, sign);
        const uint32_t lz = static_cast<uint32_t>(__builtin_clz(mant)) - 28u;
        const uint32_t norm_m = (mant << lz) & 0x07u;
        const uint32_t norm_e = 121u - lz;
        return __builtin_bit_cast(float, sign | (norm_e << 23) | (norm_m << 20));
    }
    return __builtin_bit_cast(float, sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float dh16_fp8_e5m2_to_f32_dev(uint8_t x) noexcept {
    const uint32_t sign = static_cast<uint32_t>(x & 0x80u) << 24;
    const uint32_t exp = (x >> 2) & 0x1Fu;
    const uint32_t mant = x & 0x03u;
    if (exp == 0u) {
        if (mant == 0u) return __builtin_bit_cast(float, sign);
        const uint32_t lz = static_cast<uint32_t>(__builtin_clz(mant)) - 29u;
        const uint32_t norm_m = (mant << lz) & 0x03u;
        const uint32_t norm_e = 113u - lz;
        return __builtin_bit_cast(float, sign | (norm_e << 23) | (norm_m << 21));
    }
    if (exp == 31u) {
        if (mant == 0u) return __builtin_bit_cast(float, sign | 0x7F800000u);
        return __builtin_bit_cast(float, sign | 0x7FC00000u | (mant << 21));
    }
    return __builtin_bit_cast(float, sign | ((exp + 112u) << 23) | (mant << 21));
}

__device__ __forceinline__ void dh16_online_ms_update(
    float val, float& m_run, float& s_run) noexcept
{
    if (isfinite(val)) {
        if (val > m_run) {
            s_run = (m_run > -INFINITY) ? (s_run * expf(m_run - val) + 1.0f) : 1.0f;
            m_run = val;
        } else if (isfinite(m_run)) {
            s_run += expf(val - m_run);
        }
    } else if (val == INFINITY) {
        m_run = INFINITY;
        s_run = INFINITY;
    }
}

__device__ __forceinline__ void dh16_online_ms_merge(
    float om, float os, float& m_run, float& s_run) noexcept
{
    const float nm = fmaxf(m_run, om);
    if (nm > -INFINITY) {
        if (isfinite(nm)) {
            const float a = (m_run > -INFINITY) ? (s_run * expf(m_run - nm)) : 0.0f;
            const float b = (om > -INFINITY) ? (os * expf(om - nm)) : 0.0f;
            s_run = a + b;
        } else {
            s_run = ((m_run == nm) ? s_run : 0.0f) + ((om == nm) ? os : 0.0f);
        }
        m_run = nm;
    }
}

__device__ __forceinline__ void dh16_online_msz_update(
    float val, float& m_run, float& s_run, float& sz_run) noexcept
{
    if (isfinite(val)) {
        if (val > m_run) {
            if (m_run > -INFINITY && s_run > 0.0f) {
                const float delta = m_run - val;
                const float alpha = expf(delta);
                sz_run = (alpha > 0.0f) ? (alpha * (sz_run + delta * s_run)) : 0.0f;
                s_run = s_run * alpha + 1.0f;
            } else {
                s_run = 1.0f;
                sz_run = 0.0f;
            }
            m_run = val;
        } else if (isfinite(m_run)) {
            const float d = val - m_run;
            const float e = expf(d);
            s_run += e;
            if (e > 0.0f) sz_run += d * e;
        }
    } else if (val == INFINITY) {
        m_run = INFINITY;
        s_run = INFINITY;
        sz_run = 0.0f;
    }
}

__device__ __forceinline__ void dh16_online_msz_merge(
    float om, float os, float osz, float& m_run, float& s_run, float& sz_run) noexcept
{
    const float nm = fmaxf(m_run, om);
    if (nm > -INFINITY) {
        if (isfinite(nm)) {
            float ns = 0.0f;
            float nsz = 0.0f;
            if (m_run > -INFINITY && s_run > 0.0f) {
                const float da = m_run - nm;
                const float a = expf(da);
                if (a > 0.0f) {
                    ns += s_run * a;
                    nsz += a * (sz_run + da * s_run);
                }
            }
            if (om > -INFINITY && os > 0.0f) {
                const float db = om - nm;
                const float b = expf(db);
                if (b > 0.0f) {
                    ns += os * b;
                    nsz += b * (osz + db * os);
                }
            }
            s_run = ns;
            sz_run = nsz;
        } else {
            s_run = ((m_run == nm) ? s_run : 0.0f) + ((om == nm) ? os : 0.0f);
            sz_run = 0.0f;
        }
        m_run = nm;
    }
}

__device__ __forceinline__ bool dh16_better(
    float cand_v, uint32_t cand_gid, float cur_v, uint32_t cur_gid) noexcept
{
    if (cand_gid == kDh16InvalidGid || isnan(cand_v)) return false;
    if (cur_gid == kDh16InvalidGid) return true;
    return (cand_v > cur_v) || (cand_v == cur_v && cand_gid < cur_gid);
}

__device__ __forceinline__ void dh16_top2_push(
    float cand_v, uint32_t cand_gid,
    float& best_v, uint32_t& best_g,
    float& sec_v, uint32_t& sec_g) noexcept
{
    if (cand_gid == kDh16InvalidGid || isnan(cand_v) || cand_v == -INFINITY ||
        cand_gid == best_g || cand_gid == sec_g) {
        return;
    }
    if (dh16_better(cand_v, cand_gid, best_v, best_g)) {
        sec_v = best_v;
        sec_g = best_g;
        best_v = cand_v;
        best_g = cand_gid;
    } else if (dh16_better(cand_v, cand_gid, sec_v, sec_g)) {
        sec_v = cand_v;
        sec_g = cand_gid;
    }
}

// Generic EXL3 ring decoder for small test dimensions (D % 16 == 0, D % 256 != 0).
template <uint32_t BPW>
__device__ __forceinline__ uint32_t dh16_read_ring_state16_generic(
    const uint32_t* ring, uint32_t wpr_w, uint32_t idx) noexcept
{
    const uint32_t ring_bits = wpr_w * BPW;
    const uint32_t bit0 = (idx % wpr_w) * BPW;
    uint32_t state = 0u;
    #pragma unroll
    for (uint32_t b = 0u; b < 16u; ++b) {
        uint32_t pos = bit0 + b;
        if (pos >= ring_bits) pos -= ring_bits;
        const uint32_t bit = (ring[pos >> 5] >> (pos & 31u)) & 1u;
        state |= (bit << b);
    }
    return state;
}

// Packed EXL3 mul1 pair decode via v_pk_fma_f16 (0-ULP identical to 2x decode_mul1_f32).
__device__ __forceinline__ float2 dh16_decode_mul1_pair_f32(uint32_t s0, uint32_t s1) noexcept {
    const uint32_t x0 = (s0 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t x1 = (s1 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t sum0 = __builtin_amdgcn_sad_u8(x0, 0u, kExl3Mul1Acc);
    const uint32_t sum1 = __builtin_amdgcn_sad_u8(x1, 0u, kExl3Mul1Acc);
    const uint32_t packed = sum0 | (sum1 << 16);
    const __half2 hval = __builtin_bit_cast(__half2, packed);
    const __half2 kinv = __builtin_bit_cast(
        __half2,
        static_cast<uint32_t>(kExl3Mul1KInvF16Bits) |
            (static_cast<uint32_t>(kExl3Mul1KInvF16Bits) << 16));
    const __half2 kbias = __builtin_bit_cast(
        __half2,
        static_cast<uint32_t>(kExl3Mul1KBiasF16Bits) |
            (static_cast<uint32_t>(kExl3Mul1KBiasF16Bits) << 16));
    return __half22float2(__hfma2(hval, kinv, kbias));
}

// W74 Track B: Full-rate RDNA3 16-bit hash (matches mcg_codebook.cuh::exl3_mul1_hash_u16,
// 0-ULP bit-exact over all 65,536 16-bit trellis states; replaces quarter-rate v_mul_lo_u32).
__device__ __forceinline__ uint32_t lm654_mul1_hash_u16(uint32_t s) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    uint32_t r, p;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    return p;
#else
    return (s & 0xFFFFu) * kExl3Mul1Const;
#endif
}

// Packed EXL3 mul1 pair decode returning raw half2 bits for v_dot2_f32_f16 (0 v_mul_lo_u32,
// 0 v_cvt_f32_f16; bit-exact with dh16_decode_mul1_pair_f32 prior to FP16->FP32 conversion).
__device__ __forceinline__ uint32_t dh16_decode_mul1_pair_h2(uint32_t s0, uint32_t s1) noexcept {
    const uint32_t x0 = lm654_mul1_hash_u16(s0);
    const uint32_t x1 = lm654_mul1_hash_u16(s1);
    constexpr uint32_t kAccPacked = kExl3Mul1Acc | (kExl3Mul1Acc << 16);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sad_hi_u8) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    const uint32_t t0 = __builtin_amdgcn_sad_u8(x0, 0u, kAccPacked);
    const uint32_t packed = __builtin_amdgcn_sad_hi_u8(x1, 0u, t0);
#else
    const uint32_t sum0 = __builtin_amdgcn_sad_u8(x0, 0u, kExl3Mul1Acc);
    const uint32_t sum1 = __builtin_amdgcn_sad_u8(x1, 0u, kExl3Mul1Acc);
    const uint32_t packed = sum0 | (sum1 << 16);
#endif
    const __half2 hval = __builtin_bit_cast(__half2, packed);
    const __half2 kinv = __builtin_bit_cast(
        __half2,
        static_cast<uint32_t>(kExl3Mul1KInvF16Bits) |
            (static_cast<uint32_t>(kExl3Mul1KInvF16Bits) << 16));
    const __half2 kbias = __builtin_bit_cast(
        __half2,
        static_cast<uint32_t>(kExl3Mul1KBiasF16Bits) |
            (static_cast<uint32_t>(kExl3Mul1KBiasF16Bits) << 16));
    return __builtin_bit_cast(uint32_t, __hfma2(hval, kinv, kbias));
}

using lm654_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float lm654_dot2_f16_acc(uint32_t u, uint32_t v, float acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_fdot2) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(lm654_f16x2_t, u),
                                  __builtin_bit_cast(lm654_f16x2_t, v),
                                  acc, false);
#else
    const float2 fu = __half22float2(__builtin_bit_cast(__half2, u));
    const float2 fv = __half22float2(__builtin_bit_cast(__half2, v));
    return __fmaf_rn(fu.x, fv.x, __fmaf_rn(fu.y, fv.y, acc));
#endif
}

// Zero-bank-conflict LDS layout for ring256 / Bf16 / Fp16 (lane * 8 elements/iter):
// Maps d = (ring * 256) + (lane_w * 8) + k -> (ring * 256) + ((k >> 2) * 128) + (lane_w * 4) + (k & 3).
// Reading float4 at (r << 8) + (lane << 2) and +128 accesses 8 lanes x 4 banks = 32 banks (0 conflict!).
__device__ __forceinline__ uint32_t dh16_h_swizzle_idx(uint32_t d) noexcept {
    const uint32_t ring = d >> 8;
    const uint32_t in_ring = d & 255u;
    const uint32_t lane_w = in_ring >> 3;
    const uint32_t k = in_ring & 7u;
    return (ring << 8) + ((k >> 2) << 7) + (lane_w << 2) + (k & 3u);
}

// Zero-LDS EXL3 ring256 intra-wave permutation plan (precomputed once outside loops).
//   - BPW=6 (48 u32 = 192 B): lanes 0..23 load 1x uint2 (global_load_b64) + 4x ds_bpermute
//   - BPW=5 (40 u32 = 160 B): lanes 0..19 load 1x uint2 (global_load_b64) + 4x ds_bpermute
//   - BPW=4 (32 u32 = 128 B): lanes 0..31 load 1x uint32_t (global_load_b32) + 1x ds_bpermute
// Branchless load_lane clamps idle lanes to 0 (L1 hit inside cache line 0) so LLVM
// issues multiple pipelined global_load_b64 instructions back-to-back without splitting BBs.
template <uint32_t BPW>
struct Dh16RingPerm {
    uint32_t load_lane;
    int idx_ex0_b;
    int idx_ey0_b;
    int idx_ex1_b;
    int idx_ey1_b;
    uint32_t sh;
    uint32_t e_first;
};

template <uint32_t BPW>
__device__ __forceinline__ Dh16RingPerm<BPW> dh16_make_ring_perm(uint32_t lane) noexcept {
    constexpr uint32_t kWprWords = (kLmHeadWeightsPerRing * BPW) / 32u;
    Dh16RingPerm<BPW> p{};
    if constexpr (BPW == 6u || BPW == 5u) {
        constexpr uint32_t kHalfWords = kWprWords / 2u;
        const uint32_t bit0 = lane * (8u * BPW);
        const uint32_t i0 = bit0 >> 5;
        const uint32_t i1 = (i0 + 1u < kWprWords) ? (i0 + 1u) : (i0 + 1u - kWprWords);
        const uint32_t i2 = (i0 + 2u < kWprWords) ? (i0 + 2u) : (i0 + 2u - kWprWords);
        const uint32_t e_first = ((i0 & 1u) == 0u) ? 1u : 0u;
        const uint32_t ex0 = (e_first != 0u) ? (i0 >> 1) : (i1 >> 1);
        const uint32_t ey0 = (e_first != 0u) ? (i1 >> 1) : (i0 >> 1);
        const uint32_t ex1 = (e_first != 0u) ? (i2 >> 1) : 0u;
        const uint32_t ey1 = (e_first != 0u) ? 0u : (i2 >> 1);
        p.load_lane = (lane < kHalfWords) ? lane : 0u;
        p.idx_ex0_b = static_cast<int>(ex0 << 2);
        p.idx_ey0_b = static_cast<int>(ey0 << 2);
        p.idx_ex1_b = static_cast<int>(ex1 << 2);
        p.idx_ey1_b = static_cast<int>(ey1 << 2);
        p.sh = bit0 & 31u;
        p.e_first = e_first;
    } else {
        p.load_lane = lane;
        p.idx_ex0_b = 0;
        p.idx_ey0_b = 0;
        p.idx_ex1_b = static_cast<int>(((lane + 1u) & 31u) << 2);
        p.idx_ey1_b = 0;
        p.sh = 16u;
        p.e_first = 1u;
    }
    return p;
}

template <uint32_t BPW, bool ALIGNED8>
__device__ __forceinline__ uint2 dh16_load_ring_u2(
    const uint32_t* rp,
    uint32_t load_lane) noexcept
{
    if constexpr (BPW == 4u) {
        return make_uint2(rp[load_lane], 0u);
    } else if constexpr (ALIGNED8) {
        return reinterpret_cast<const uint2*>(rp)[load_lane];
    } else {
        const uint32_t widx = load_lane << 1;
        return make_uint2(rp[widx], rp[widx + 1u]);
    }
}

template <uint32_t BPW>
__device__ __forceinline__ void dh16_extract_ring_states(
    uint2 p,
    const Dh16RingPerm<BPW>& perm,
    uint32_t s[8]) noexcept
{
    if constexpr (BPW == 6u) {
        const uint32_t ex0 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ex0_b, static_cast<int>(p.x)));
        const uint32_t ey0 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ey0_b, static_cast<int>(p.y)));
        const uint32_t ex1 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ex1_b, static_cast<int>(p.x)));
        const uint32_t ey1 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ey1_b, static_cast<int>(p.y)));
        const uint32_t u0 = (perm.e_first != 0u) ? ex0 : ey0;
        const uint32_t u1 = (perm.e_first != 0u) ? ey0 : ex0;
        const uint32_t u2 = (perm.e_first != 0u) ? ex1 : ey1;
        const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, perm.sh);
        const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, perm.sh);
        const uint32_t m18 = __builtin_amdgcn_alignbit(hi, lo, 18u);
        const uint32_t m36 = hi >> 4u;
        s[0] = lo & 0xFFFFu;
        s[1] = __builtin_amdgcn_ubfe(lo, 6u, 16u);
        s[2] = __builtin_amdgcn_ubfe(lo, 12u, 16u);
        s[3] = m18 & 0xFFFFu;
        s[4] = __builtin_amdgcn_ubfe(m18, 6u, 16u);
        s[5] = __builtin_amdgcn_ubfe(m18, 12u, 16u);
        s[6] = m36 & 0xFFFFu;
        s[7] = __builtin_amdgcn_ubfe(hi, 10u, 16u);
    } else if constexpr (BPW == 5u) {
        const uint32_t ex0 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ex0_b, static_cast<int>(p.x)));
        const uint32_t ey0 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ey0_b, static_cast<int>(p.y)));
        const uint32_t ex1 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ex1_b, static_cast<int>(p.x)));
        const uint32_t ey1 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ey1_b, static_cast<int>(p.y)));
        const uint32_t u0 = (perm.e_first != 0u) ? ex0 : ey0;
        const uint32_t u1 = (perm.e_first != 0u) ? ey0 : ex0;
        const uint32_t u2 = (perm.e_first != 0u) ? ex1 : ey1;
        const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, perm.sh);
        const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, perm.sh);
        const uint32_t m20 = __builtin_amdgcn_alignbit(hi, lo, 20u);
        s[0] = lo & 0xFFFFu;
        s[1] = __builtin_amdgcn_ubfe(lo, 5u, 16u);
        s[2] = __builtin_amdgcn_ubfe(lo, 10u, 16u);
        s[3] = __builtin_amdgcn_ubfe(lo, 15u, 16u);
        s[4] = m20 & 0xFFFFu;
        s[5] = __builtin_amdgcn_ubfe(m20, 5u, 16u);
        s[6] = __builtin_amdgcn_ubfe(m20, 10u, 16u);
        s[7] = __builtin_amdgcn_ubfe(m20, 15u, 16u);
    } else {
        const uint32_t u0 = p.x;
        const uint32_t u1 = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(perm.idx_ex1_b, static_cast<int>(u0)));
        const uint32_t m16 = __builtin_amdgcn_alignbit(u1, u0, 16u);
        s[0] = u0 & 0xFFFFu;
        s[1] = __builtin_amdgcn_ubfe(u0, 4u, 16u);
        s[2] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
        s[3] = __builtin_amdgcn_ubfe(u0, 12u, 16u);
        s[4] = m16 & 0xFFFFu;
        s[5] = __builtin_amdgcn_ubfe(m16, 4u, 16u);
        s[6] = __builtin_amdgcn_ubfe(m16, 8u, 16u);
        s[7] = __builtin_amdgcn_ubfe(m16, 12u, 16u);
    }
}

__device__ __forceinline__ float dh16_fma8_states(
    const uint32_t s[8], float4 h0, float4 h1, float acc) noexcept
{
    const float2 w01 = dh16_decode_mul1_pair_f32(s[0], s[1]);
    const float2 w23 = dh16_decode_mul1_pair_f32(s[2], s[3]);
    const float2 w45 = dh16_decode_mul1_pair_f32(s[4], s[5]);
    const float2 w67 = dh16_decode_mul1_pair_f32(s[6], s[7]);
    acc = __fmaf_rn(w01.x, h0.x, acc);
    acc = __fmaf_rn(w01.y, h0.y, acc);
    acc = __fmaf_rn(w23.x, h0.z, acc);
    acc = __fmaf_rn(w23.y, h0.w, acc);
    acc = __fmaf_rn(w45.x, h1.x, acc);
    acc = __fmaf_rn(w45.y, h1.y, acc);
    acc = __fmaf_rn(w67.x, h1.z, acc);
    acc = __fmaf_rn(w67.y, h1.w, acc);
    return acc;
}

template <uint32_t BPW, bool ALIGNED8, typename HVec8>
__device__ __forceinline__ float dh16_dot_row_exl3_ring256_w32(
    const uint32_t* row_ptr,
    HVec8 h_load8,
    uint32_t num_rings,
    const Dh16RingPerm<BPW>& perm) noexcept
{
    constexpr uint32_t kWprWords = (kLmHeadWeightsPerRing * BPW) / 32u;
    float acc = 0.0f;

    auto consume = [&](uint2 p, uint32_t r) {
        uint32_t s[8];
        float4 h0, h1;
        h_load8(r, h0, h1);
        dh16_extract_ring_states<BPW>(p, perm, s);
        acc = dh16_fma8_states(s, h0, h1, acc);
    };

    const uint32_t* rp = row_ptr;
    if (num_rings >= 2u) {
        uint2 a = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
        rp += kWprWords;
        uint32_t r = 0u;
        #pragma clang loop unroll(disable)
        for (; r + 2u < num_rings; r += 2u) {
            const uint2 b = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
            rp += kWprWords;
            consume(a, r);
            a = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
            rp += kWprWords;
            consume(b, r + 1u);
        }
        if (r + 1u < num_rings) {
            const uint2 b = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
            consume(a, r);
            consume(b, r + 1u);
        } else {
            consume(a, r);
        }
    } else if (num_rings == 1u) {
        const uint2 a = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
        consume(a, 0u);
    }
    return acc;
}

// 2-row tiled zero-LDS EXL3 ring256 dot product (ping-pong software pipeline):
//   - Compile-time ALIGNED8 keeps row_ptr0/row_ptr1 in SGPRs -> pure SGPR-base global_load_b64!
//   - Ping-pong buffers a0/a1 and b0/b1 eliminate backedge v_mov copies and keep
//     vmcnt(2)/vmcnt(3) (never vmcnt(0)) while hiding MALL latency under decode + FMA.
//   - Loads h[r] ONCE per 2 rows (0-bank-conflict ds_load_b128 on h_lds).
template <uint32_t BPW, bool ALIGNED8, typename HVec8>
__device__ __forceinline__ void dh16_dot_row_pair_exl3_ring256_w32(
    const uint32_t* row_ptr0,
    const uint32_t* row_ptr1,
    HVec8 h_load8,
    uint32_t num_rings,
    const Dh16RingPerm<BPW>& perm,
    float& acc0,
    float& acc1) noexcept
{
    constexpr uint32_t kWprWords = (kLmHeadWeightsPerRing * BPW) / 32u;
    acc0 = 0.0f;
    acc1 = 0.0f;

    auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r) {
        float4 h0, h1;
        uint32_t s0[8], s1[8];
        h_load8(r, h0, h1);
        dh16_extract_ring_states<BPW>(p0, perm, s0);
        acc0 = dh16_fma8_states(s0, h0, h1, acc0);
        dh16_extract_ring_states<BPW>(p1, perm, s1);
        acc1 = dh16_fma8_states(s1, h0, h1, acc1);
    };

    const uint32_t* rp0 = row_ptr0;
    const uint32_t* rp1 = row_ptr1;
    if (num_rings >= 2u) {
        uint2 a0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
        uint2 a1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
        rp0 += kWprWords;
        rp1 += kWprWords;
        uint32_t r = 0u;
        #pragma clang loop unroll(disable)
        for (; r + 2u < num_rings; r += 2u) {
            const uint2 b0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
            const uint2 b1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
            rp0 += kWprWords;
            rp1 += kWprWords;
            consume_pair(a0, a1, r);
            a0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
            a1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
            rp0 += kWprWords;
            rp1 += kWprWords;
            consume_pair(b0, b1, r + 1u);
        }
        if (r + 1u < num_rings) {
            const uint2 b0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
            const uint2 b1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
            consume_pair(a0, a1, r);
            consume_pair(b0, b1, r + 1u);
        } else {
            consume_pair(a0, a1, r);
        }
    } else if (num_rings == 1u) {
        const uint2 ta0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
        const uint2 ta1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
        consume_pair(ta0, ta1, 0u);
    }
}

// W79B Rank #5B: FP16 h_lds + v_dot2_f32_f16 EXL3 ring256 dot product helpers for draft_head_16k.
//   - Linear FP16 h_lds layout (r * 256 + lane * 8) accesses 8 lanes x 4 banks = 32 banks
//     with ZERO bank conflicts via a single ds_load_b128 (16 B = 8 x FP16 vs 2x ds_load_b128 FP32).
//   - Uses full-rate lm654_mul1_hash_u16 + v_sad_hi_u8 + v_pk_fma_f16 (0 v_mul_lo_u32)
//     and v_dot2_f32_f16 (2x fewer MACs, 0 v_fma_mix_f32).
template <uint32_t BPW, bool ALIGNED8>
__device__ __forceinline__ float dh16_dot_row_exl3_ring256_dot2_w32(
    const uint32_t* row_ptr,
    const uint16_t* h_lds_f16,
    uint32_t col8,
    uint32_t num_rings,
    const Dh16RingPerm<BPW>& perm) noexcept
{
    constexpr uint32_t kWprWords = (kLmHeadWeightsPerRing * BPW) / 32u;
    float acc = 0.0f;

    auto consume = [&](uint2 p, uint32_t r) {
        const uint4 hv = *reinterpret_cast<const uint4*>(&h_lds_f16[(r << 8) + col8]);
        uint32_t s[8];
        dh16_extract_ring_states<BPW>(p, perm, s);
        const uint32_t w01 = dh16_decode_mul1_pair_h2(s[0], s[1]);
        const uint32_t w23 = dh16_decode_mul1_pair_h2(s[2], s[3]);
        const uint32_t w45 = dh16_decode_mul1_pair_h2(s[4], s[5]);
        const uint32_t w67 = dh16_decode_mul1_pair_h2(s[6], s[7]);
        acc = lm654_dot2_f16_acc(w01, hv.x, acc);
        acc = lm654_dot2_f16_acc(w23, hv.y, acc);
        acc = lm654_dot2_f16_acc(w45, hv.z, acc);
        acc = lm654_dot2_f16_acc(w67, hv.w, acc);
    };

    const uint32_t* rp = row_ptr;
    if (num_rings >= 2u) {
        uint2 a = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
        rp += kWprWords;
        uint32_t r = 0u;
        #pragma clang loop unroll(disable)
        for (; r + 2u < num_rings; r += 2u) {
            const uint2 b = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
            rp += kWprWords;
            consume(a, r);
            a = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
            rp += kWprWords;
            consume(b, r + 1u);
        }
        if (r + 1u < num_rings) {
            const uint2 b = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
            consume(a, r);
            consume(b, r + 1u);
        } else {
            consume(a, r);
        }
    } else if (num_rings == 1u) {
        const uint2 a = dh16_load_ring_u2<BPW, ALIGNED8>(rp, perm.load_lane);
        consume(a, 0u);
    }
    return acc;
}

template <uint32_t BPW, bool ALIGNED8>
__device__ __forceinline__ void dh16_dot_row_pair_exl3_ring256_dot2_w32(
    const uint32_t* row_ptr0,
    const uint32_t* row_ptr1,
    const uint16_t* h_lds_f16,
    uint32_t col8,
    uint32_t num_rings,
    const Dh16RingPerm<BPW>& perm,
    float& acc0,
    float& acc1) noexcept
{
    constexpr uint32_t kWprWords = (kLmHeadWeightsPerRing * BPW) / 32u;
    acc0 = 0.0f;
    acc1 = 0.0f;

    auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r) {
        const uint4 hv = *reinterpret_cast<const uint4*>(&h_lds_f16[(r << 8) + col8]);
        uint32_t s0[8], s1[8];
        dh16_extract_ring_states<BPW>(p0, perm, s0);
        dh16_extract_ring_states<BPW>(p1, perm, s1);
        const uint32_t w0_0 = dh16_decode_mul1_pair_h2(s0[0], s0[1]);
        const uint32_t w0_1 = dh16_decode_mul1_pair_h2(s0[2], s0[3]);
        const uint32_t w0_2 = dh16_decode_mul1_pair_h2(s0[4], s0[5]);
        const uint32_t w0_3 = dh16_decode_mul1_pair_h2(s0[6], s0[7]);
        const uint32_t w1_0 = dh16_decode_mul1_pair_h2(s1[0], s1[1]);
        const uint32_t w1_1 = dh16_decode_mul1_pair_h2(s1[2], s1[3]);
        const uint32_t w1_2 = dh16_decode_mul1_pair_h2(s1[4], s1[5]);
        const uint32_t w1_3 = dh16_decode_mul1_pair_h2(s1[6], s1[7]);
        acc0 = lm654_dot2_f16_acc(w0_0, hv.x, acc0);
        acc0 = lm654_dot2_f16_acc(w0_1, hv.y, acc0);
        acc0 = lm654_dot2_f16_acc(w0_2, hv.z, acc0);
        acc0 = lm654_dot2_f16_acc(w0_3, hv.w, acc0);
        acc1 = lm654_dot2_f16_acc(w1_0, hv.x, acc1);
        acc1 = lm654_dot2_f16_acc(w1_1, hv.y, acc1);
        acc1 = lm654_dot2_f16_acc(w1_2, hv.z, acc1);
        acc1 = lm654_dot2_f16_acc(w1_3, hv.w, acc1);
    };

    const uint32_t* rp0 = row_ptr0;
    const uint32_t* rp1 = row_ptr1;
    if (num_rings >= 2u) {
        uint2 a0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
        uint2 a1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
        rp0 += kWprWords;
        rp1 += kWprWords;
        uint32_t r = 0u;
        #pragma clang loop unroll(disable)
        for (; r + 2u < num_rings; r += 2u) {
            const uint2 b0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
            const uint2 b1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
            rp0 += kWprWords;
            rp1 += kWprWords;
            consume_pair(a0, a1, r);
            a0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
            a1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
            rp0 += kWprWords;
            rp1 += kWprWords;
            consume_pair(b0, b1, r + 1u);
        }
        if (r + 1u < num_rings) {
            const uint2 b0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
            const uint2 b1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
            consume_pair(a0, a1, r);
            consume_pair(b0, b1, r + 1u);
        } else {
            consume_pair(a0, a1, r);
        }
    } else if (num_rings == 1u) {
        const uint2 ta0 = dh16_load_ring_u2<BPW, ALIGNED8>(rp0, perm.load_lane);
        const uint2 ta1 = dh16_load_ring_u2<BPW, ALIGNED8>(rp1, perm.load_lane);
        consume_pair(ta0, ta1, 0u);
    }
}

}  // namespace

// ============================================================================
// Kernel 1: k1s_int8_sudot4_kernel (v_dot4_i32_iu8, M = 1..4)
//   Grid:  (N_out / 128, M, 1)
//   Block: (32, 1, 1) — 1 Wave32 = 128 output channels (4 cols/lane)
//   R = 160 = 5 x 32-element groups (Slot 0: g=0..1, Slot 1: g=2, Slot 2: g=3..4)
//   y[m, n] = fma(WHT128(acc_base)[m, n], svh[n], acc_lora[m, n])
// ============================================================================
__global__ void __launch_bounds__(32)
k1s_int8_sudot4_kernel(
    const float* __restrict__ acc_base_in,     // [M, N_out] pre-WHT base accumulator
    const uint16_t* __restrict__ svh_f16,      // [N_out] OP-Diag / output scale (FP16 bits)
    const int32_t* __restrict__ s_q8,          // [M, 40] packed int8x4 of s[160]
    const float* __restrict__ s_scales,        // [M, 5] per-(tok, group) scales
    const int32_t* __restrict__ B_q8,          // [N_out, 40] packed int8x4 of B_cat
    const uint16_t* __restrict__ B_scales_f16, // [N_out, 5] FP16 per-32-group scales
    const int32_t* __restrict__ B_lo_q8,       // [N_out, 8] optional Dual-INT8 residual (g=0)
    const uint16_t* __restrict__ B_lo_sc_f16,  // [N_out] optional FP16 scale (g=0 low)
    float* __restrict__ y_out,                 // [M, N_out] final FP32 output
    uint32_t N_out,
    float alpha_0,
    uint32_t use_dual_hi)
{
    const uint32_t wg_n = blockIdx.x;
    const uint32_t m_idx = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_base = wg_n * kK1sSudot4ColsPerWg;

    // Broadcast s_q8[m_idx, 0..39] and scaled s_scales[m_idx, 0..4] through LDS
    __shared__ int32_t s_lds[kK1sPackedI32PerRow];
    __shared__ float sg_lds[kK1sNumGroups];

    const int32_t* s_row = s_q8 + static_cast<size_t>(m_idx) * kK1sPackedI32PerRow;
    const float* sc_row = s_scales + static_cast<size_t>(m_idx) * kK1sNumGroups;

    s_lds[lane] = s_row[lane];
    if (lane < 8u) {
        s_lds[32u + lane] = s_row[32u + lane];
    }
    if (lane < kK1sNumGroups) {
        // Live alpha_0 in [0, 1.15] multiplies Slot 0 (groups 0..1, r=64) in 0 us.
        const float slot_gain = (lane < kK1sSlot0Groups) ? alpha_0 : 1.0f;
        sg_lds[lane] = sc_row[lane] * slot_gain;
    }
    __builtin_amdgcn_wave_barrier();

    // Accumulator 1 (Base): 4 pre-WHT outputs/lane -> exact Wave32 WHT-128
    const size_t m_row_off = static_cast<size_t>(m_idx) * N_out;
    float base4[4];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        base4[k] = acc_base_in[m_row_off + n_base + lane * 4u + k];
    }
    wht128_wave32(base4);

    // Accumulator 2 (3-Slot LoRA INT8 via v_dot4_i32_iu8, independent of svh!)
    float lora4[4];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t row = n_base + lane * 4u + k;
        const int32_t* brow = B_q8 + static_cast<size_t>(row) * kK1sPackedI32PerRow;
        const uint16_t* bsc = B_scales_f16 + static_cast<size_t>(row) * kK1sNumGroups;
        float acc = 0.0f;

        #pragma clang loop unroll(disable)
        for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
            int32_t idot = 0;
            #pragma unroll
            for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                const int32_t bw = nt_load_i32(brow + g * kK1sPackedI32PerGroup + w);
                const int32_t sw = s_lds[g * kK1sPackedI32PerGroup + w];
                idot = __builtin_amdgcn_sudot4(true, bw, true, sw, idot, false);
            }
            const float b_scale = f16_bits_to_f32_dev(nt_load_u16(bsc + g));
            acc = __fmaf_rn(static_cast<float>(idot), b_scale * sg_lds[g], acc);
        }

        if (use_dual_hi != 0u) {
            int32_t idot_lo = 0;
            const int32_t* blr = B_lo_q8 + static_cast<size_t>(row) * kK1sPackedI32PerGroup;
            #pragma unroll
            for (uint32_t w = 0u; w < kK1sPackedI32PerGroup; ++w) {
                const int32_t bw = nt_load_i32(blr + w);
                idot_lo = __builtin_amdgcn_sudot4(true, bw, true, s_lds[w], idot_lo, false);
            }
            const float lo_scale = f16_bits_to_f32_dev(nt_load_u16(B_lo_sc_f16 + row));
            acc = __fmaf_rn(static_cast<float>(idot_lo), lo_scale * sg_lds[0], acc);
        }
        lora4[k] = acc;
    }

    // Combine: y = fma(WHT128(acc_base), svh, acc_lora) (OP-Diag / svh invariant!)
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t col = n_base + lane * 4u + k;
        const float svh_val = f16_bits_to_f32_dev(nt_load_u16(svh_f16 + col));
        y_out[m_row_off + col] = __fmaf_rn(base4[k], svh_val, lora4[k]);
    }
}

// ============================================================================
// Kernel 2: k1s_int8_wmma_iu8_kernel (v_wmma_i32_16x16x16_iu8, M = 8..16)
//   Grid:  (N_out / 16, 1, 1)
//   Block: (32, 1, 1) — 1 Wave32 computes a 16x16 tile across R = 160 (5 x 32)
//
//   RDNA3 Wave32 WMMA 16x16x16 operand layout (lane L: row16 = L&15, half_w = L>>4):
//     - Operand A (fa): s_q8[m = row16, k = 0..15]          (row-major M x K)
//     - Operand B (fb): B_q8[n = n_base + row16, k = 0..15] (col-major K x N)
//     - Accumulator C:  element i owns (m = 2*i + half_w, n = row16), so
//                       C[m, n] = dot(s_q8[m, :], B_q8[n_base + n, :])!
// ============================================================================
__global__ void __launch_bounds__(32)
k1s_int8_wmma_iu8_kernel(
    const float* __restrict__ acc_base_mat,    // [M, N_out] post-WHT base (or pre-svh if svh_f16 != null)
    const uint16_t* __restrict__ svh_f16,      // Optional [N_out] OP-Diag / output scale (FP16 bits)
    const int32_t* __restrict__ s_q8,          // [M, 40] packed int8x4
    const float* __restrict__ s_scales,        // [M, 5] per-(tok, group) scales
    const int32_t* __restrict__ B_q8,          // [N_out, 40] packed int8x4
    const uint16_t* __restrict__ B_scales_f16, // [N_out, 5] FP16 per-(row, group) scales
    float* __restrict__ y_out,                 // [M, N_out]
    uint32_t N_out,
    uint32_t M,
    float alpha_0)
{
    const uint32_t wg_id = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_base = wg_id * kK1sWmmaTileN;
    const uint32_t row16 = lane & 15u;
    const uint32_t half_w = lane >> 4;
    const uint32_t col = n_base + row16;

    float acc_f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool s_row_valid = (row16 < M);

    #pragma clang loop unroll(disable)
    for (uint32_t g = 0u; g < kK1sNumGroups; ++g) {
        const float slot_gain = (g < kK1sSlot0Groups) ? alpha_0 : 1.0f;
        v8i iacc = {0, 0, 0, 0, 0, 0, 0, 0};

        // 2 WMMA K=16 tiles accumulate the full 32-element group in exact INT32.
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t w_off = g * kK1sPackedI32PerGroup + sub * 4u;

            v4i fa = {0, 0, 0, 0};
            if (s_row_valid) {
                const int32_t* sp = s_q8 + static_cast<size_t>(row16) * kK1sPackedI32PerRow + w_off;
                fa[0] = sp[0];
                fa[1] = sp[1];
                fa[2] = sp[2];
                fa[3] = sp[3];
            }

            const int32_t* bp = B_q8 + static_cast<size_t>(col) * kK1sPackedI32PerRow + w_off;
            v4i fb = {
                nt_load_i32(bp + 0),
                nt_load_i32(bp + 1),
                nt_load_i32(bp + 2),
                nt_load_i32(bp + 3),
            };

            iacc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb, iacc, false);
        }

        const float b_sc = f16_bits_to_f32_dev(
            nt_load_u16(B_scales_f16 + static_cast<size_t>(col) * kK1sNumGroups + g));

        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m = i * 2u + half_w;
            if (m < M) {
                const float s_sc = s_scales[static_cast<size_t>(m) * kK1sNumGroups + g] * slot_gain;
                acc_f[i] = __fmaf_rn(static_cast<float>(iacc[i]), b_sc * s_sc, acc_f[i]);
            }
        }
    }

    // Independent 2-accumulator epilogue: acc_lora never depends on svh / OP-Diag.
    const bool has_svh = (svh_f16 != nullptr);
    const float svh_val = has_svh ? f16_bits_to_f32_dev(nt_load_u16(svh_f16 + col)) : 1.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t m = i * 2u + half_w;
        if (m < M) {
            const size_t idx = static_cast<size_t>(m) * N_out + col;
            const float base_val = acc_base_mat[idx];
            y_out[idx] = has_svh ? __fmaf_rn(base_val, svh_val, acc_f[i]) : (base_val + acc_f[i]);
        }
    }
}

// ============================================================================
// Kernel 3: lm_head_tiered_654_1dispatch_kernel
//   Grid:  (1152, 1, 1)  -> 1,152 WGs x 128 rows = 147,456 vocab (1 dispatch!)
//   Block: (128, 1, 1)   -> 4 Wave32s/WG, 32 rows/wave
//
//   Workgroup-uniform tier selection (0 lane divergence, 0 extra launches):
//     wg_id < g6_end_wg              -> 6 bpw (48 u32/ring, 12 rings/row)
//     g6_end_wg <= wg_id < g5_end_wg -> 5 bpw (40 u32/ring, 12 rings/row)
//     wg_id >= g5_end_wg             -> 4 bpw (32 u32/ring, 12 rings/row)
//
//   Streaming weights, row_sc, and inv_perm use DLC=1 nontemporal loads.
//   Writes logits directly to original vocab order via inv_perm[srow].
// ============================================================================
__global__ void __launch_bounds__(128)
lm_head_tiered_654_1dispatch_kernel(
    const uint16_t* __restrict__ h_in_f16, // [3072] hidden state (FP16 bits)
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab: [g6_end_wg * 128, 12 * 48] u32
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab: [(g5_end_wg - g6_end_wg) * 128, 12 * 40] u32
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab: [(1152 - g5_end_wg) * 128, 12 * 32] u32
    const float* __restrict__ row_sc,      // [147456] per-vocab-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    float* __restrict__ logits,            // [147456] output logits (original vocab order)
    uint32_t g6_end_wg,
    uint32_t g5_end_wg)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = blockIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier6WordsPerRing + 1u)];

    for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
        h_lds[i] = h_in_f16[i];
    }
    __syncthreads();

    uint32_t* my_ring = ring_lds + wave * (kTier6WordsPerRing + 1u);
    const uint32_t row_base = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;

    if (wg_id < g6_end_wg) {
        // ---- TIER 6: 6 bpw (48 u32 per 256-wt ring, 12 rings/row) ----
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w6_buf + (static_cast<size_t>(srow) * kLmHeadRingsPerRow + r) *
                                                  kTier6WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 16u) {
                    my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                }
                if (lane == 0u) {
                    my_ring[48u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t bit0 = lane * 48u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m18 = __builtin_amdgcn_alignbit(hi, lo, 18u);
                // Note: bits [36..51] of (hi:lo) are hi >> 4 (fixes K1s_int8.cl alignbit bug).
                const uint32_t m36 = hi >> 4u;

                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 6u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 12u, 16u);
                s[3] = m18 & 0xFFFFu;
                s[4] = __builtin_amdgcn_ubfe(m18, 6u, 16u);
                s[5] = __builtin_amdgcn_ubfe(m18, 12u, 16u);
                s[6] = m36 & 0xFFFFu;
                s[7] = __builtin_amdgcn_ubfe(hi, 10u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    } else if (wg_id < g5_end_wg) {
        // ---- TIER 5: 5 bpw (40 u32 per 256-wt ring, 12 rings/row) ----
        const uint32_t tier_base = g6_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w5_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier5WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 8u) {
                    my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                }
                if (lane == 0u) {
                    my_ring[40u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t bit0 = lane * 40u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m20 = __builtin_amdgcn_alignbit(hi, lo, 20u);

                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 5u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 10u, 16u);
                s[3] = __builtin_amdgcn_ubfe(lo, 15u, 16u);
                s[4] = m20 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m20, 5u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m20, 10u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m20, 15u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    } else {
        // ---- TIER 4: 4 bpw (32 u32 = 128 B per 256-wt ring, 12 rings/row) ----
        const uint32_t tier_base = g5_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w4_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier4WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane == 0u) {
                    my_ring[32u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t u0 = my_ring[lane];
                const uint32_t u1 = my_ring[lane + 1u];
                const uint32_t m16 = __builtin_amdgcn_alignbit(u1, u0, 16u);

                uint32_t s[8];
                s[0] = u0 & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(u0, 4u, 16u);
                s[2] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
                s[3] = __builtin_amdgcn_ubfe(u0, 12u, 16u);
                s[4] = m16 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m16, 4u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m16, 8u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m16, 12u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    }
}

// ============================================================================
// Kernel 3A: lm_head_tiered_654_top6_m1_kernel (M = 1 Tier-6 Draft Head)
//   Grid:  (g6_end_wg, 1, 1) -> Tier-6 hot-vocab WGs only (230 WGs on Core v7)
//   Block: (128, 1, 1)       -> 4 Wave32s/WG, 32 rows/wave
//
//   Fixes batched<4>'s 384x h_in_f16 reload + 768 __syncthreads()/WG storm:
//     - Optional workgroup-uniform d_early_stop returns immediately before
//       touching LDS or streaming any bytes of w6_buf.
//     - Stages h_in_f16 (6 KiB) ONCE into h_lds with ONE __syncthreads()/WG.
//     - Bit-exact mirror of lm_head_tiered_654_1dispatch_kernel's Tier-6 path.
// ============================================================================
__global__ void __launch_bounds__(128)
lm_head_tiered_654_top6_m1_kernel(
    const uint16_t* __restrict__ h_in_f16,     // [3072] hidden state (FP16 bits)
    const uint32_t* __restrict__ w6_buf,       // Tier-6 slab: [g6_end_wg * 128, 12 * 48] u32
    const float* __restrict__ row_sc,          // [147456] per-vocab-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm,     // [147456] sorted_row -> original_vocab_id
    float* __restrict__ logits,                // [147456] output logits (Tier-6 rows only)
    const int32_t* __restrict__ d_early_stop)  // optional early-stop flag (skip if != 0)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = blockIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier6WordsPerRing + 1u)];

    for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
        h_lds[i] = h_in_f16[i];
    }
    __syncthreads();

    uint32_t* my_ring = ring_lds + wave * (kTier6WordsPerRing + 1u);
    const uint32_t row_base = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;

    for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
        const uint32_t srow = row_base + j;
        float acc = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
            const uint32_t* rp = w6_buf + (static_cast<size_t>(srow) * kLmHeadRingsPerRow + r) *
                                              kTier6WordsPerRing;
            const uint32_t w0 = nt_load_u32(rp + lane);
            my_ring[lane] = w0;
            if (lane < 16u) {
                my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
            }
            if (lane == 0u) {
                my_ring[48u] = w0;
            }
            __builtin_amdgcn_wave_barrier();

            const uint32_t bit0 = lane * 48u;
            const uint32_t idx0 = bit0 >> 5;
            const uint32_t sh = bit0 & 31u;
            const uint32_t u0 = my_ring[idx0];
            const uint32_t u1 = my_ring[idx0 + 1u];
            const uint32_t u2 = my_ring[idx0 + 2u];
            const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
            const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
            const uint32_t m18 = __builtin_amdgcn_alignbit(hi, lo, 18u);
            const uint32_t m36 = hi >> 4u;

            uint32_t s[8];
            s[0] = lo & 0xFFFFu;
            s[1] = __builtin_amdgcn_ubfe(lo, 6u, 16u);
            s[2] = __builtin_amdgcn_ubfe(lo, 12u, 16u);
            s[3] = m18 & 0xFFFFu;
            s[4] = __builtin_amdgcn_ubfe(m18, 6u, 16u);
            s[5] = __builtin_amdgcn_ubfe(m18, 12u, 16u);
            s[6] = m36 & 0xFFFFu;
            s[7] = __builtin_amdgcn_ubfe(hi, 10u, 16u);

            const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
            }
        }
        acc = wave32_sum_reduce(acc);
        if (lane == 0u) {
            const uint32_t orig_id = nt_load_u32(inv_perm + srow);
            logits[orig_id] = acc * nt_load_f32(row_sc + srow);
        }
    }
}

// ============================================================================
// Kernel 3B: lm_head_tiered_654_batched_kernel<BM> (M = 1..17, 1 weight read!)
//   Grid:  (1152, 1, 1)  -> 1,152 WGs x 128 rows = 147,456 vocab
//   Block: (128, 1, 1)   -> 4 Wave32s/WG, 32 rows/wave
//
//   Per-ring tiled LDS:
//     h_lds[BM][256]                 <= 8,704 B
//     ring_lds[4 * (48 + 1)]         =   784 B
//     Total LDS                      <= 9,488 B (fits easily in 64 KiB!)
//
//   All M in [1..17] rows share ONE DLC=1 read of the 271.125 MiB 6/5/4 lm_head!
//   Compile-time unrolled acc[BM] avoids scratch spills on AMDGPU.
//
//   M654 dynamic batch cap (W19-5): BM is the compile-time accumulator cap chosen by
//   the launcher from the runtime M (M <= 4 -> BM=4, M <= 8 -> BM=8, else BM=17).
//   BM=17 is the original kernel verbatim (bit-exact ISA); smaller BM drop the dead
//   accumulator iterations (10-13 fewer live VGPRs per row) while every row m < uM runs
//   the identical FMA chain in the identical order => bit-exact logits for all BM.
// ============================================================================
template <int BM>
__device__ __forceinline__ void lm_head_654_batched_accum_ring(
    const uint32_t s[8],
    const uint16_t h_lds[BM][kLmHeadWeightsPerRing],
    uint32_t col8,
    uint32_t uM,
    float acc[BM]) noexcept
{
    float w[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        w[k] = decode_mul1_f32(s[k]);
    }
    #pragma unroll
    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
        if (m < uM) {
            const uint16_t* hr = &h_lds[m][col8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[m] = __fmaf_rn(w[k], f16_bits_to_f32_dev(hr[k]), acc[m]);
            }
        }
    }
}

template <int BM>
__global__ void __launch_bounds__(128)
lm_head_tiered_654_batched_kernel(
    const uint16_t* __restrict__ h_in_f16, // [M, h_stride_elems] hidden states (FP16 bits)
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab: [g6_end_wg * 128, 12 * 48] u32
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab: [(g5_end_wg - g6_end_wg) * 128, 12 * 40] u32
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab: [(1152 - g5_end_wg) * 128, 12 * 32] u32
    const float* __restrict__ row_sc,      // [147456] per-vocab-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    float* __restrict__ logits,            // [M, logits_stride_elems] output logits (original order)
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    const int32_t* __restrict__ d_early_stop)
{
    static_assert(BM > 0 && BM <= static_cast<int>(kLmHeadMaxBatchM),
                  "lm_head_tiered_654_batched_kernel: BM must be in [1, kLmHeadMaxBatchM]");

    if (d_early_stop != nullptr && *d_early_stop != 0) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = blockIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ uint16_t h_lds[BM][kLmHeadWeightsPerRing];       // <= 8,704 B (BM=17)
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier6WordsPerRing + 1u)]; // 784 B
    // Total LDS = 9,488 B (BM=17)

    uint32_t* my_ring = ring_lds + wave * (kTier6WordsPerRing + 1u);
    const uint32_t row_base = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;

    auto stage_ring = [&](uint32_t r) {
        const uint32_t h_off = r * kLmHeadWeightsPerRing;
        for (uint32_t m = 0u; m < uM; ++m) {
            const uint16_t* hm = h_in_f16 + static_cast<size_t>(m) * h_stride + h_off;
            h_lds[m][tid] = hm[tid];
            h_lds[m][tid + 128u] = hm[tid + 128u];
        }
        __syncthreads();
    };

    auto store_row = [&](uint32_t srow, const float acc[BM]) {
        uint32_t orig_id = 0u;
        float sc = 0.0f;
        if (lane == 0u) {
            orig_id = nt_load_u32(inv_perm + srow);
            sc = nt_load_f32(row_sc + srow);
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                const float s_m = wave32_sum_reduce(acc[m]);
                if (lane == 0u) {
                    logits[static_cast<size_t>(m) * l_stride + orig_id] = s_m * sc;
                }
            }
        }
    };

    if (wg_id < g6_end_wg) {
        // ---- TIER 6: 6 bpw (48 u32 per 256-wt ring, 12 rings/row) ----
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;

            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                const uint32_t* rp = w6_buf + (static_cast<size_t>(srow) * kLmHeadRingsPerRow + r) *
                                                  kTier6WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 16u) {
                    my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                }
                if (lane == 0u) {
                    my_ring[48u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t bit0 = lane * 48u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m18 = __builtin_amdgcn_alignbit(hi, lo, 18u);
                const uint32_t m36 = hi >> 4u;

                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 6u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 12u, 16u);
                s[3] = m18 & 0xFFFFu;
                s[4] = __builtin_amdgcn_ubfe(m18, 6u, 16u);
                s[5] = __builtin_amdgcn_ubfe(m18, 12u, 16u);
                s[6] = m36 & 0xFFFFu;
                s[7] = __builtin_amdgcn_ubfe(hi, 10u, 16u);

                lm_head_654_batched_accum_ring<BM>(s, h_lds, col8, uM, acc);
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) {
                    __syncthreads();
                }
            }
            store_row(srow, acc);
        }
    } else if (wg_id < g5_end_wg) {
        // ---- TIER 5: 5 bpw (40 u32 per 256-wt ring, 12 rings/row) ----
        const uint32_t tier_base = g6_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;

            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                const uint32_t* rp = w5_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier5WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 8u) {
                    my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                }
                if (lane == 0u) {
                    my_ring[40u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t bit0 = lane * 40u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m20 = __builtin_amdgcn_alignbit(hi, lo, 20u);

                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 5u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 10u, 16u);
                s[3] = __builtin_amdgcn_ubfe(lo, 15u, 16u);
                s[4] = m20 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m20, 5u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m20, 10u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m20, 15u, 16u);

                lm_head_654_batched_accum_ring<BM>(s, h_lds, col8, uM, acc);
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) {
                    __syncthreads();
                }
            }
            store_row(srow, acc);
        }
    } else {
        // ---- TIER 4: 4 bpw (32 u32 = 128 B per 256-wt ring, 12 rings/row) ----
        const uint32_t tier_base = g5_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;

            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                const uint32_t* rp = w4_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier4WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane == 0u) {
                    my_ring[32u] = w0;
                }
                __builtin_amdgcn_wave_barrier();

                const uint32_t u0 = my_ring[lane];
                const uint32_t u1 = my_ring[lane + 1u];
                const uint32_t m16 = __builtin_amdgcn_alignbit(u1, u0, 16u);

                uint32_t s[8];
                s[0] = u0 & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(u0, 4u, 16u);
                s[2] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
                s[3] = __builtin_amdgcn_ubfe(u0, 12u, 16u);
                s[4] = m16 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m16, 4u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m16, 8u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m16, 12u, 16u);

                lm_head_654_batched_accum_ring<BM>(s, h_lds, col8, uM, acc);
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) {
                    __syncthreads();
                }
            }
            store_row(srow, acc);
        }
    }
}

// ============================================================================
// Kernel 3C: Fused Tiered 6/5/4 lm_head + FP32->FP16 + Masking + 2-Stage Argmax (W31-2)
//   Eliminates launch_f32_to_f16, mask_reserved_logits_992_995, and (when WRITE_LOGITS==false)
//   the entire d_logits_ HBM write + readback (1.15-4.6 MiB saved per decode/verify step).
//
//   - Raw buffer resource loads (SGPR descriptor + 32-bit soffset + slc dlc) eliminate
//     64-bit VGPR address pairs on the 271.125 MiB DLC=1 weight stream.
//   - M == 1 kernel converts D=3072 FP32 -> FP16 once via float4 -> __float22half2_rn into
//     h_lds[3072] (6,144 B + 784 B ring_lds + 32 B red = 6,960 B LDS, 16 waves/SIMD!).
//   - M == 2..4 kernel uses TILE_J=4 row blocking over h_lds[4][256] (2,048 B + 784 B + 128 B
//     = 2,960 B LDS, 16 waves/SIMD!) with float2 -> __float22half2_rn stage_ring (4x fewer
//     h reloads and __syncthreads() barriers than batched<4>!).
//   - Strictly 2 launches: stage1 (1,152 WGs x 128 thr) -> stage2 (M WGs x 128 thr).
//   - Static BSS fallback scratch: 8 * 1152 * 8 B = 72 KiB (zero hipMalloc, graph-safe).
// ============================================================================
__device__ float g_lm654_argmax_vals[kLmHeadArgmaxMaxM * kLmHeadTotalWgs];
__device__ int32_t g_lm654_argmax_idx[kLmHeadArgmaxMaxM * kLmHeadTotalWgs];

static void register_default_lm654_argmax_scratch(float* vals, int32_t* idx) noexcept {
    static std::once_flag once;
    std::call_once(once, [vals, idx]() {
        auto& regions = hf::any_order::RegionTable::arena();
        regions.add(vals, sizeof(g_lm654_argmax_vals));
        regions.add(idx, sizeof(g_lm654_argmax_idx));
    });
}

#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define NEFON_LM654_HAS_RAW_BUF_LOAD 1
using lm654_buf_rsrc_t = __amdgpu_buffer_rsrc_t;

__device__ __forceinline__ lm654_buf_rsrc_t lm654_make_buf_rsrc(const void* p) noexcept {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
    const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    return __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
}

__device__ __forceinline__ uint32_t lm654_buf_load_u32_nt(
    lm654_buf_rsrc_t rsrc, uint32_t voff_bytes, uint32_t soff_bytes) noexcept {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff_bytes, soff_bytes, 6);
}

__device__ __forceinline__ uint32_t lm654_buf_load_u32_cached(
    lm654_buf_rsrc_t rsrc, uint32_t voff_bytes, uint32_t soff_bytes) noexcept {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff_bytes, soff_bytes, 0);
}

__device__ __forceinline__ uint2 lm654_buf_load_u64_nt(
    lm654_buf_rsrc_t rsrc, uint32_t voff_bytes, uint32_t soff_bytes) noexcept {
    using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
    const u32x2_t v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff_bytes, soff_bytes, 6);
    return make_uint2(v.x, v.y);
}
#else
#define NEFON_LM654_HAS_RAW_BUF_LOAD 0
#endif

__device__ __forceinline__ uint32_t lm654_readfirstlane_u32(uint32_t v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
#else
    return v;
#endif
}

__device__ __forceinline__ int32_t lm654_first_unbanned_token(
    int32_t vocab_size, int32_t banned_tok, int32_t banned_tok2) noexcept {
    int32_t t = 0;
    while (t + 1 < vocab_size && (t == banned_tok || t == banned_tok2)) ++t;
    return t;
}

__device__ __forceinline__ uint32_t lm654_f32x2_to_f16x2_bits(float a, float b) noexcept {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    return __builtin_bit_cast(uint32_t, h2);
}

// Loads one 256-weight ring (BPW in {4, 5, 6}) via DLC=1 raw buffer loads (when available)
// into wave-private ring_lds and extracts the 8 uint16 EXL3 codebook states for this lane.
template <int BPW>
__device__ __forceinline__ void lm654_load_decode_ring(
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    lm654_buf_rsrc_t w_rsrc,
#else
    const uint32_t* w_buf,
#endif
    uint32_t lrow,
    uint32_t r,
    uint32_t lane,
    uint32_t* my_ring,
    uint32_t s[8]) noexcept
{
    static_assert(BPW == 4 || BPW == 5 || BPW == 6, "BPW must be 4, 5, or 6");
    constexpr uint32_t kWords = (BPW == 6) ? kTier6WordsPerRing :
                                (BPW == 5) ? kTier5WordsPerRing : kTier4WordsPerRing;
    const uint32_t base_u32 = (lrow * kLmHeadRingsPerRow + r) * kWords;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const uint32_t soff = base_u32 << 2;
    const uint32_t voff = lane << 2;
    const uint32_t w0 = lm654_buf_load_u32_nt(w_rsrc, voff, soff);
    my_ring[lane] = w0;
    if constexpr (BPW == 6) {
        if (lane < 16u) {
            my_ring[32u + lane] = lm654_buf_load_u32_nt(w_rsrc, voff, soff + 128u);
        }
    } else if constexpr (BPW == 5) {
        if (lane < 8u) {
            my_ring[32u + lane] = lm654_buf_load_u32_nt(w_rsrc, voff, soff + 128u);
        }
    }
#else
    const uint32_t* rp = w_buf + static_cast<size_t>(base_u32);
    const uint32_t w0 = nt_load_u32(rp + lane);
    my_ring[lane] = w0;
    if constexpr (BPW == 6) {
        if (lane < 16u) {
            my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
        }
    } else if constexpr (BPW == 5) {
        if (lane < 8u) {
            my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
        }
    }
#endif
    if (lane == 0u) {
        my_ring[kWords] = w0;
    }
    __builtin_amdgcn_wave_barrier();

    if constexpr (BPW == 6) {
        const uint32_t bit0 = lane * 48u;
        const uint32_t idx0 = bit0 >> 5;
        const uint32_t sh = bit0 & 31u;
        const uint32_t u0 = my_ring[idx0];
        const uint32_t u1 = my_ring[idx0 + 1u];
        const uint32_t u2 = my_ring[idx0 + 2u];
        const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
        const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
        const uint32_t m18 = __builtin_amdgcn_alignbit(hi, lo, 18u);
        const uint32_t m36 = hi >> 4u;
        s[0] = lo & 0xFFFFu;
        s[1] = __builtin_amdgcn_ubfe(lo, 6u, 16u);
        s[2] = __builtin_amdgcn_ubfe(lo, 12u, 16u);
        s[3] = m18 & 0xFFFFu;
        s[4] = __builtin_amdgcn_ubfe(m18, 6u, 16u);
        s[5] = __builtin_amdgcn_ubfe(m18, 12u, 16u);
        s[6] = m36 & 0xFFFFu;
        s[7] = __builtin_amdgcn_ubfe(hi, 10u, 16u);
    } else if constexpr (BPW == 5) {
        const uint32_t bit0 = lane * 40u;
        const uint32_t idx0 = bit0 >> 5;
        const uint32_t sh = bit0 & 31u;
        const uint32_t u0 = my_ring[idx0];
        const uint32_t u1 = my_ring[idx0 + 1u];
        const uint32_t u2 = my_ring[idx0 + 2u];
        const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
        const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
        const uint32_t m20 = __builtin_amdgcn_alignbit(hi, lo, 20u);
        s[0] = lo & 0xFFFFu;
        s[1] = __builtin_amdgcn_ubfe(lo, 5u, 16u);
        s[2] = __builtin_amdgcn_ubfe(lo, 10u, 16u);
        s[3] = __builtin_amdgcn_ubfe(lo, 15u, 16u);
        s[4] = m20 & 0xFFFFu;
        s[5] = __builtin_amdgcn_ubfe(m20, 5u, 16u);
        s[6] = __builtin_amdgcn_ubfe(m20, 10u, 16u);
        s[7] = __builtin_amdgcn_ubfe(m20, 15u, 16u);
    } else {
        const uint32_t u0 = my_ring[lane];
        const uint32_t u1 = my_ring[lane + 1u];
        const uint32_t m16 = __builtin_amdgcn_alignbit(u1, u0, 16u);
        s[0] = u0 & 0xFFFFu;
        s[1] = __builtin_amdgcn_ubfe(u0, 4u, 16u);
        s[2] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
        s[3] = __builtin_amdgcn_ubfe(u0, 12u, 16u);
        s[4] = m16 & 0xFFFFu;
        s[5] = __builtin_amdgcn_ubfe(m16, 4u, 16u);
        s[6] = __builtin_amdgcn_ubfe(m16, 8u, 16u);
        s[7] = __builtin_amdgcn_ubfe(m16, 12u, 16u);
    }
    __builtin_amdgcn_wave_barrier();
}

__device__ __forceinline__ void lm654_argmax_update(
    float val,
    uint32_t orig_id,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float& best_v,
    int32_t& best_i) noexcept
{
    const bool is_res = (mask_reserved_992_995 != 0u && orig_id >= 992u && orig_id <= 995u);
    const int32_t id_i = static_cast<int32_t>(orig_id);
    if (!is_res && id_i != banned_tok && id_i != banned_tok2) {
        if (val > best_v || (val == best_v && id_i < best_i)) {
            best_v = val;
            best_i = id_i;
        }
    }
}

template <bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_tiered_654_1dispatch_argmax_m1_kernel(
    const float* __restrict__ x_f32,       // [3072] FP32 hidden state
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab
    const float* __restrict__ row_sc,      // [147456] per-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,      // unused when !WRITE_LOGITS
    float* __restrict__ d_stage_vals,      // [1152]
    int32_t* __restrict__ d_stage_idx)     // [1152]
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;

    __shared__ alignas(16) uint16_t h_lds[kLmHeadHiddenDim];                    // 6,144 B
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier6WordsPerRing + 1u)]; //   784 B
    __shared__ float s_wmax[kLmHeadWavesPerWg];                                  //    16 B
    __shared__ int32_t s_widx[kLmHeadWavesPerWg];                                //    16 B
    // Total LDS = 6,960 B -> 16 waves/SIMD on gfx1100!

    // Convert D=3072 FP32 -> FP16 once per WG at entry (vectorized float4 -> uint2).
    if ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32);
        uint2* h4 = reinterpret_cast<uint2*>(h_lds);
        #pragma unroll
        for (uint32_t i = tid; i < kLmHeadHiddenDim / 4u; i += kLmHeadRowsPerWg) {
            const float4 v = x4[i];
            h4[i] = make_uint2(
                lm654_f32x2_to_f16x2_bits(v.x, v.y),
                lm654_f32x2_to_f16x2_bits(v.z, v.w));
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
            h_lds[i] = __builtin_bit_cast(uint16_t, __float2half_rn(x_f32[i]));
        }
    }
    __syncthreads();

    uint32_t* my_ring = ring_lds + wave * (kTier6WordsPerRing + 1u);
    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

    float best_v = -FLT_MAX;
    int32_t best_i = 0x7FFFFFFF;

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif

    auto finish_row = [&](uint32_t srow, float acc) {
        acc = wave32_sum_reduce(acc);
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t soff_meta = srow << 2;
            const uint32_t orig_id = lm654_buf_load_u32_nt(inv_rsrc, 0u, soff_meta);
            const float sc = __builtin_bit_cast(float, lm654_buf_load_u32_nt(sc_rsrc, 0u, soff_meta));
#else
            const uint32_t orig_id = nt_load_u32(inv_perm + srow);
            const float sc = nt_load_f32(row_sc + srow);
#endif
            const float val = acc * sc;
            if constexpr (WRITE_LOGITS) {
                const bool is_res = (mask_reserved_992_995 != 0u && orig_id >= 992u && orig_id <= 995u);
                d_logits_out[orig_id] = is_res ? -INFINITY : val;
            }
            lm654_argmax_update(val, orig_id, mask_reserved_992_995, banned_tok, banned_tok2, best_v, best_i);
        }
    };

    auto run_tier = [&]<int BPW>(const uint32_t* w_buf, uint32_t tier_base) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_rsrc = lm654_make_buf_rsrc(w_buf);
#endif
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
            const uint32_t lrow = lm654_readfirstlane_u32(srow - tier_base);
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                lm654_load_decode_ring<BPW>(w_rsrc, lrow, r, lane, my_ring, s);
#else
                lm654_load_decode_ring<BPW>(w_buf, lrow, r, lane, my_ring, s);
#endif
                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + col8;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            finish_row(srow, acc);
        }
    };

    if (wg_id < g6_end_wg) {
        run_tier.template operator()<6>(w6_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5>(w5_buf, g6_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    if (lane == 0u) {
        s_wmax[wave] = best_v;
        s_widx[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = s_wmax[0];
        int32_t fi = s_widx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < kLmHeadWavesPerWg; ++w) {
            const float ov = s_wmax[w];
            const int32_t oi = s_widx[w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        d_stage_vals[wg_id] = fv;
        d_stage_idx[wg_id] = fi;
    }
}

template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_tiered_654_1dispatch_argmax_batched_kernel(
    const float* __restrict__ x_f32,       // [M, h_stride_elems] FP32 hidden states
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab
    const float* __restrict__ row_sc,      // [147456] per-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,      // unused when !WRITE_LOGITS
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,      // [M, 1152]
    int32_t* __restrict__ d_stage_idx)     // [M, 1152]
{
    static_assert(BM >= 2 && BM <= static_cast<int>(kLmHeadArgmaxMaxM), "BM must be in [2, kLmHeadArgmaxMaxM]");
    constexpr uint32_t kTileJ = (BM <= 4) ? 4u : 2u; // 4 rows (BM<=4) or 2 rows (BM=5..8) share 1 ring load & 1 __syncthreads()
    static_assert((kLmHeadRowsPerWave % kTileJ) == 0u, "kTileJ must divide rows per wave");

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ alignas(8) uint16_t h_lds[BM][kLmHeadWeightsPerRing];            // 2,048 B (BM=4)
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier6WordsPerRing + 1u)]; //   784 B
    __shared__ float s_wmax[BM][kLmHeadWavesPerWg];                              //    64 B
    __shared__ int32_t s_widx[BM][kLmHeadWavesPerWg];                            //    64 B
    // Total LDS = 2,960 B (BM=4) -> 16 waves/SIMD on gfx1100!

    uint32_t* my_ring = ring_lds + wave * (kTier6WordsPerRing + 1u);
    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

    float best_v[BM];
    int32_t best_i[BM];
    #pragma unroll
    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
        best_v[m] = -FLT_MAX;
        best_i[m] = 0x7FFFFFFF;
    }

    const bool x_aligned8 = ((reinterpret_cast<uintptr_t>(x_f32) & 7u) == 0u) && ((h_stride_elems & 1u) == 0u);
    auto stage_ring = [&](uint32_t r) {
        const uint32_t h_off = r * kLmHeadWeightsPerRing;
        if (x_aligned8) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                if (m < uM) {
                    const float2 v = *reinterpret_cast<const float2*>(
                        x_f32 + static_cast<size_t>(m) * h_stride + h_off + tid * 2u);
                    *reinterpret_cast<uint32_t*>(&h_lds[m][tid * 2u]) = lm654_f32x2_to_f16x2_bits(v.x, v.y);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                if (m < uM) {
                    const float* xm = x_f32 + static_cast<size_t>(m) * h_stride + h_off;
                    h_lds[m][tid] = __builtin_bit_cast(uint16_t, __float2half_rn(xm[tid]));
                    h_lds[m][tid + 128u] = __builtin_bit_cast(uint16_t, __float2half_rn(xm[tid + 128u]));
                }
            }
        }
        __syncthreads();
    };

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif

    auto finish_row = [&](uint32_t srow, const float acc_row[BM]) {
        uint32_t orig_id = 0u;
        float sc = 0.0f;
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t soff_meta = srow << 2;
            orig_id = lm654_buf_load_u32_nt(inv_rsrc, 0u, soff_meta);
            sc = __builtin_bit_cast(float, lm654_buf_load_u32_nt(sc_rsrc, 0u, soff_meta));
#else
            orig_id = nt_load_u32(inv_perm + srow);
            sc = nt_load_f32(row_sc + srow);
#endif
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                const float s_m = wave32_sum_reduce(acc_row[m]);
                if (lane == 0u) {
                    const float val = s_m * sc;
                    if constexpr (WRITE_LOGITS) {
                        const bool is_res = (mask_reserved_992_995 != 0u && orig_id >= 992u && orig_id <= 995u);
                        d_logits_out[static_cast<size_t>(m) * l_stride + orig_id] = is_res ? -INFINITY : val;
                    }
                    lm654_argmax_update(val, orig_id, mask_reserved_992_995, banned_tok, banned_tok2,
                                        best_v[m], best_i[m]);
                }
            }
        }
    };

    auto run_tier = [&]<int BPW>(const uint32_t* w_buf, uint32_t tier_base) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_rsrc = lm654_make_buf_rsrc(w_buf);
#endif
        for (uint32_t j0 = 0u; j0 < kLmHeadRowsPerWave; j0 += kTileJ) {
            float acc[kTileJ][BM];
            #pragma unroll
            for (uint32_t jj = 0u; jj < kTileJ; ++jj) {
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[jj][m] = 0.0f;
            }
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                #pragma unroll
                for (uint32_t jj = 0u; jj < kTileJ; ++jj) {
                    const uint32_t lrow = lm654_readfirstlane_u32(row_base + j0 + jj - tier_base);
                    uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                    lm654_load_decode_ring<BPW>(w_rsrc, lrow, r, lane, my_ring, s);
#else
                    lm654_load_decode_ring<BPW>(w_buf, lrow, r, lane, my_ring, s);
#endif
                    {
                        float w[8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) w[k] = decode_mul1_f32(s[k]);
                        #pragma unroll
                        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                            if (m < uM) {
                                const uint16_t* hr = &h_lds[m][col8];
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) {
                                    acc[jj][m] = __fmaf_rn(w[k], f16_bits_to_f32_dev(hr[k]), acc[jj][m]);
                                }
                            }
                        }
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j0 + kTileJ < kLmHeadRowsPerWave) {
                    __syncthreads();
                }
            }
            #pragma unroll
            for (uint32_t jj = 0u; jj < kTileJ; ++jj) {
                finish_row(lm654_readfirstlane_u32(row_base + j0 + jj), acc[jj]);
            }
        }
    };

    if (wg_id < g6_end_wg) {
        run_tier.template operator()<6>(w6_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5>(w5_buf, g6_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                s_wmax[m][wave] = best_v[m];
                s_widx[m][wave] = best_i[m];
            }
        }
    }
    __syncthreads();
    if (tid < uM) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kLmHeadWavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// ============================================================================
// W43-2: High-Bandwidth Zero-LDS 2-Row Ping-Pong Tiered 6/5/4 Argmax Kernel
//   Specializes exact BM in {1, 2, 3, 4} (default ON via NEFON_LM_HEAD_654_FAST_BATCH=1;
//   set =0 to fall back to legacy m1/batched kernels for clean A/B).
//   - Single shared 271.12 MiB weight stream across all BM tokens (0-ULP identical FMAs).
//   - h_lds[BM][3072] staged ONCE at WG entry via float4 -> half2 (1 __syncthreads() total,
//     0 barriers / 0 buffer_gl0_inv inside the 384-ring loop, 0-conflict ds_load_b128 reads!).
//   - Zero ring_lds / zero ds_store / zero wave_barrier: reuses dh16_extract_ring_states<BPW>
//     with raw_buffer_load_b64 (BPW=6,5) / raw_buffer_load_b32 (BPW=4) NT (slc dlc, policy=6).
//   - 2-row ping-pong software pipeline (a0/a1, b0/b1) keeps 2 rings in flight continuously.
//   - Cached inv_perm + row_sc (policy=0) issued for both rows BEFORE wave32_sum_reduce.
// ============================================================================
template <uint32_t BPW>
__device__ __forceinline__ uint2 lm654_fast_load_ring_u2_nt(
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    lm654_buf_rsrc_t w_rsrc,
#else
    const uint32_t* w_buf,
#endif
    uint32_t soff_bytes,
    uint32_t voff_bytes) noexcept
{
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    if constexpr (BPW == 4u) {
        return make_uint2(lm654_buf_load_u32_nt(w_rsrc, voff_bytes, soff_bytes), 0u);
    } else {
        return lm654_buf_load_u64_nt(w_rsrc, voff_bytes, soff_bytes);
    }
#else
    const uint32_t* rp = w_buf + (soff_bytes >> 2);
    if constexpr (BPW == 4u) {
        return make_uint2(nt_load_u32(rp + (voff_bytes >> 2)), 0u);
    } else {
        const uint32_t widx = voff_bytes >> 2;
        return make_uint2(nt_load_u32(rp + widx), nt_load_u32(rp + widx + 1u));
    }
#endif
}

template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_tiered_654_fast_argmax_kernel(
    const float* __restrict__ x_f32,       // [BM, h_stride_elems] FP32 hidden states
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab (8-B aligned)
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab (8-B aligned)
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab (8-B aligned)
    const float* __restrict__ row_sc,      // [147456] per-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,      // unused when !WRITE_LOGITS
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,      // [BM, 1152]
    int32_t* __restrict__ d_stage_idx)     // [BM, 1152]
{
    static_assert(BM >= 1 && BM <= 4, "BM must be in [1, 4]");
    static_assert((kLmHeadRowsPerWave & 1u) == 0u, "kLmHeadRowsPerWave must be even");
    static_assert((kLmHeadRingsPerRow & 1u) == 0u, "kLmHeadRingsPerRow must be even");

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane << 3;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    // Total LDS: BM=1: 6,176 B (16 w/S), BM=2: 12,352 B (10 w/S),
    //            BM=3: 18,528 B (7 w/S),  BM=4: 24,704 B (5 CTAs/WGP = 20 w/WGP).
    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadHiddenDim];
    __shared__ float s_wmax[BM][kLmHeadWavesPerWg];
    __shared__ int32_t s_widx[BM][kLmHeadWavesPerWg];

    // Stage all BM x D=3072 FP32 -> FP16 ONCE at WG entry (1 __syncthreads() total!).
    const bool x_aligned16 =
        ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u) && ((h_stride_elems & 3u) == 0u);
    if (x_aligned16) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * h_stride);
            uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
            #pragma unroll
            for (uint32_t i = tid; i < kLmHeadHiddenDim / 4u; i += kLmHeadRowsPerWg) {
                const float4 v = x4[i];
                h4[i] = make_uint2(
                    lm654_f32x2_to_f16x2_bits(v.x, v.y),
                    lm654_f32x2_to_f16x2_bits(v.z, v.w));
            }
        }
    } else {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
            for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
                h_lds[m][i] = __builtin_bit_cast(uint16_t, __float2half_rn(xm[i]));
            }
        }
    }
    __syncthreads();

    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

    float best_v[BM];
    int32_t best_i[BM];
    #pragma unroll
    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
        best_v[m] = -FLT_MAX;
        best_i[m] = 0x7FFFFFFF;
    }

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif

    auto finish_pair = [&](uint32_t srow0, uint32_t srow1,
                           const float acc0[BM], const float acc1[BM]) {
        uint32_t orig0 = 0u, orig1 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f;
        // Cached metadata (1.15 MiB << 96 MiB MALL): fire all 4 loads BEFORE ds_swizzle reductions.
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t off0 = srow0 << 2;
            const uint32_t off1 = srow1 << 2;
            orig0 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off0);
            sc0 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off0));
            orig1 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off1);
            sc1 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off1));
#else
            orig0 = inv_perm[srow0];
            sc0 = row_sc[srow0];
            orig1 = inv_perm[srow1];
            sc1 = row_sc[srow1];
#endif
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float s0 = wave32_sum_reduce(acc0[m]);
            const float s1 = wave32_sum_reduce(acc1[m]);
            if (lane == 0u) {
                const float v0 = s0 * sc0;
                const float v1 = s1 * sc1;
                if constexpr (WRITE_LOGITS) {
                    const bool r0 = (mask_reserved_992_995 != 0u && orig0 >= 992u && orig0 <= 995u);
                    const bool r1 = (mask_reserved_992_995 != 0u && orig1 >= 992u && orig1 <= 995u);
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig0] = r0 ? -INFINITY : v0;
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig1] = r1 ? -INFINITY : v1;
                }
                lm654_argmax_update(v0, orig0, mask_reserved_992_995, banned_tok, banned_tok2,
                                    best_v[m], best_i[m]);
                lm654_argmax_update(v1, orig1, mask_reserved_992_995, banned_tok, banned_tok2,
                                    best_v[m], best_i[m]);
            }
        }
    };

    auto run_tier = [&]<uint32_t BPW>(const uint32_t* w_buf, uint32_t tier_base) {
        constexpr uint32_t kWords = (kLmHeadWeightsPerRing * BPW) / 32u;
        constexpr uint32_t kRingBytes = kWords << 2;
        constexpr uint32_t kRowBytes = kLmHeadRingsPerRow * kRingBytes;
        const Dh16RingPerm<BPW> perm = dh16_make_ring_perm<BPW>(lane);
        const uint32_t voff = (BPW == 4u) ? (perm.load_lane << 2) : (perm.load_lane << 3);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_src = lm654_make_buf_rsrc(w_buf);
#else
        const uint32_t* w_src = w_buf;
#endif

        auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r,
                                float acc0[BM], float acc1[BM]) {
            uint32_t s0[8], s1[8];
            dh16_extract_ring_states<BPW>(p0, perm, s0);
            dh16_extract_ring_states<BPW>(p1, perm, s1);
            const float2 w0_01 = dh16_decode_mul1_pair_f32(s0[0], s0[1]);
            const float2 w0_23 = dh16_decode_mul1_pair_f32(s0[2], s0[3]);
            const float2 w0_45 = dh16_decode_mul1_pair_f32(s0[4], s0[5]);
            const float2 w0_67 = dh16_decode_mul1_pair_f32(s0[6], s0[7]);
            const float2 w1_01 = dh16_decode_mul1_pair_f32(s1[0], s1[1]);
            const float2 w1_23 = dh16_decode_mul1_pair_f32(s1[2], s1[3]);
            const float2 w1_45 = dh16_decode_mul1_pair_f32(s1[4], s1[5]);
            const float2 w1_67 = dh16_decode_mul1_pair_f32(s1[6], s1[7]);
            const uint32_t h_off = r * kLmHeadWeightsPerRing + col8;
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const uint4 hv = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                const float2 f01 = __half22float2(__builtin_bit_cast(__half2, hv.x));
                const float2 f23 = __half22float2(__builtin_bit_cast(__half2, hv.y));
                const float2 f45 = __half22float2(__builtin_bit_cast(__half2, hv.z));
                const float2 f67 = __half22float2(__builtin_bit_cast(__half2, hv.w));
                acc0[m] = __fmaf_rn(w0_01.x, f01.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_01.y, f01.y, acc0[m]);
                acc0[m] = __fmaf_rn(w0_23.x, f23.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_23.y, f23.y, acc0[m]);
                acc0[m] = __fmaf_rn(w0_45.x, f45.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_45.y, f45.y, acc0[m]);
                acc0[m] = __fmaf_rn(w0_67.x, f67.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_67.y, f67.y, acc0[m]);
                acc1[m] = __fmaf_rn(w1_01.x, f01.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_01.y, f01.y, acc1[m]);
                acc1[m] = __fmaf_rn(w1_23.x, f23.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_23.y, f23.y, acc1[m]);
                acc1[m] = __fmaf_rn(w1_45.x, f45.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_45.y, f45.y, acc1[m]);
                acc1[m] = __fmaf_rn(w1_67.x, f67.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_67.y, f67.y, acc1[m]);
            }
        };

        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; j += 2u) {
            const uint32_t srow0 = lm654_readfirstlane_u32(row_base + j);
            const uint32_t srow1 = lm654_readfirstlane_u32(srow0 + 1u);
            const uint32_t lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
            uint32_t soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
            uint32_t soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);

            float acc0[BM], acc1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            uint2 a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            uint2 a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            soff0 += kRingBytes;
            soff1 += kRingBytes;
            uint32_t r = 0u;
            #pragma clang loop unroll(disable)
            for (; r + 2u < kLmHeadRingsPerRow; r += 2u) {
                const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(a0, a1, r, acc0, acc1);
                a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(b0, b1, r + 1u, acc0, acc1);
            }
            const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            consume_pair(a0, a1, r, acc0, acc1);
            consume_pair(b0, b1, r + 1u, acc0, acc1);

            finish_pair(srow0, srow1, acc0, acc1);
        }
    };

    if (wg_id < g6_end_wg) {
        run_tier.template operator()<6u>(w6_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5u>(w5_buf, g6_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4u>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s_wmax[m][wave] = best_v[m];
            s_widx[m][wave] = best_i[m];
        }
    }
    __syncthreads();
    if (tid < static_cast<uint32_t>(BM)) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kLmHeadWavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// W64-T2: Zero-Spill High-Bandwidth Tiered 6/5/4 Fused Argmax Kernel for BM in {5, 6, 7, 8}
//   - Preserves M=1..4 kernel (lm_head_tiered_654_fast_argmax_kernel<1..4>) 100% bit-identical.
//   - Keeps the exact single-pass 271.12 MiB weight stream, 1-barrier h_lds[BM][3072] staging,
//     zero ring_lds, 2-row ping-pong software pipeline, and 0-ULP identical FMA order.
//   - Holds running per-wave (best_v, best_i) in s_wmax/s_widx (saves 2*BM = 10..16 live VGPRs)
//     and schedules per-m LDS loads sequentially via sched_barrier to stay <= 120 VGPR, 0/0 spills.
template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_tiered_654_fast_argmax_wide_kernel(
    const float* __restrict__ x_f32,       // [BM, h_stride_elems] FP32 hidden states
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab (8-B aligned)
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab (8-B aligned)
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab (8-B aligned)
    const float* __restrict__ row_sc,      // [147456] per-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,      // unused when !WRITE_LOGITS
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,      // [BM, 1152]
    int32_t* __restrict__ d_stage_idx)     // [BM, 1152]
{
    static_assert(BM >= 5 && BM <= static_cast<int>(kLmHeadArgmaxMaxM), "BM must be in [5, kLmHeadArgmaxMaxM]");
    static_assert((kLmHeadRowsPerWave & 1u) == 0u, "kLmHeadRowsPerWave must be even");
    static_assert((kLmHeadRingsPerRow & 1u) == 0u, "kLmHeadRingsPerRow must be even");

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane << 3;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    // Total LDS: BM=5: 30,880 B (4 CTA/WGP), BM=6: 37,056 B (3 CTA/WGP),
    //            BM=7: 43,232 B (3 CTA/WGP), BM=8: 49,408 B (2 CTA/WGP).
    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadHiddenDim];
    __shared__ float s_wmax[BM][kLmHeadWavesPerWg];
    __shared__ int32_t s_widx[BM][kLmHeadWavesPerWg];

    const bool x_aligned16 =
        ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u) && ((h_stride_elems & 3u) == 0u);
    if (x_aligned16) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * h_stride);
            uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
            #pragma unroll
            for (uint32_t i = tid; i < kLmHeadHiddenDim / 4u; i += kLmHeadRowsPerWg) {
                const float4 v = x4[i];
                h4[i] = make_uint2(
                    lm654_f32x2_to_f16x2_bits(v.x, v.y),
                    lm654_f32x2_to_f16x2_bits(v.z, v.w));
            }
        }
    } else {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
            for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
                h_lds[m][i] = __builtin_bit_cast(uint16_t, __float2half_rn(xm[i]));
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s_wmax[m][wave] = -FLT_MAX;
            s_widx[m][wave] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif

    auto finish_pair = [&](uint32_t srow0, uint32_t srow1,
                           const float acc0[BM], const float acc1[BM]) {
        uint32_t orig0 = 0u, orig1 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t off0 = srow0 << 2;
            const uint32_t off1 = srow1 << 2;
            orig0 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off0);
            sc0 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off0));
            orig1 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off1);
            sc1 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off1));
#else
            orig0 = inv_perm[srow0];
            sc0 = row_sc[srow0];
            orig1 = inv_perm[srow1];
            sc1 = row_sc[srow1];
#endif
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float s0 = wave32_sum_reduce(acc0[m]);
            const float s1 = wave32_sum_reduce(acc1[m]);
            if (lane == 0u) {
                const float v0 = s0 * sc0;
                const float v1 = s1 * sc1;
                if constexpr (WRITE_LOGITS) {
                    const bool r0 = (mask_reserved_992_995 != 0u && orig0 >= 992u && orig0 <= 995u);
                    const bool r1 = (mask_reserved_992_995 != 0u && orig1 >= 992u && orig1 <= 995u);
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig0] = r0 ? -INFINITY : v0;
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig1] = r1 ? -INFINITY : v1;
                }
                float bv = s_wmax[m][wave];
                int32_t bi = s_widx[m][wave];
                lm654_argmax_update(v0, orig0, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                lm654_argmax_update(v1, orig1, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                s_wmax[m][wave] = bv;
                s_widx[m][wave] = bi;
            }
        }
    };

    auto run_tier = [&]<uint32_t BPW>(const uint32_t* w_buf, uint32_t tier_base) {
        constexpr uint32_t kWords = (kLmHeadWeightsPerRing * BPW) / 32u;
        constexpr uint32_t kRingBytes = kWords << 2;
        constexpr uint32_t kRowBytes = kLmHeadRingsPerRow * kRingBytes;
        const Dh16RingPerm<BPW> perm = dh16_make_ring_perm<BPW>(lane);
        const uint32_t voff = (BPW == 4u) ? (perm.load_lane << 2) : (perm.load_lane << 3);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_src = lm654_make_buf_rsrc(w_buf);
#else
        const uint32_t* w_src = w_buf;
#endif

        auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r,
                                float acc0[BM], float acc1[BM]) {
            uint32_t s0[8], s1[8];
            dh16_extract_ring_states<BPW>(p0, perm, s0);
            dh16_extract_ring_states<BPW>(p1, perm, s1);
            const float2 w0_01 = dh16_decode_mul1_pair_f32(s0[0], s0[1]);
            const float2 w0_23 = dh16_decode_mul1_pair_f32(s0[2], s0[3]);
            const float2 w0_45 = dh16_decode_mul1_pair_f32(s0[4], s0[5]);
            const float2 w0_67 = dh16_decode_mul1_pair_f32(s0[6], s0[7]);
            const float2 w1_01 = dh16_decode_mul1_pair_f32(s1[0], s1[1]);
            const float2 w1_23 = dh16_decode_mul1_pair_f32(s1[2], s1[3]);
            const float2 w1_45 = dh16_decode_mul1_pair_f32(s1[4], s1[5]);
            const float2 w1_67 = dh16_decode_mul1_pair_f32(s1[6], s1[7]);
            const uint32_t h_off = r * kLmHeadWeightsPerRing + col8;
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const uint4 hv = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                const float2 f01 = __half22float2(__builtin_bit_cast(__half2, hv.x));
                const float2 f23 = __half22float2(__builtin_bit_cast(__half2, hv.y));
                const float2 f45 = __half22float2(__builtin_bit_cast(__half2, hv.z));
                const float2 f67 = __half22float2(__builtin_bit_cast(__half2, hv.w));
                acc0[m] = __fmaf_rn(w0_01.x, f01.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_01.y, f01.y, acc0[m]);
                acc0[m] = __fmaf_rn(w0_23.x, f23.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_23.y, f23.y, acc0[m]);
                acc0[m] = __fmaf_rn(w0_45.x, f45.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_45.y, f45.y, acc0[m]);
                acc0[m] = __fmaf_rn(w0_67.x, f67.x, acc0[m]);
                acc0[m] = __fmaf_rn(w0_67.y, f67.y, acc0[m]);
                acc1[m] = __fmaf_rn(w1_01.x, f01.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_01.y, f01.y, acc1[m]);
                acc1[m] = __fmaf_rn(w1_23.x, f23.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_23.y, f23.y, acc1[m]);
                acc1[m] = __fmaf_rn(w1_45.x, f45.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_45.y, f45.y, acc1[m]);
                acc1[m] = __fmaf_rn(w1_67.x, f67.x, acc1[m]);
                acc1[m] = __fmaf_rn(w1_67.y, f67.y, acc1[m]);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        };

        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; j += 2u) {
            const uint32_t srow0 = lm654_readfirstlane_u32(row_base + j);
            const uint32_t srow1 = lm654_readfirstlane_u32(srow0 + 1u);
            const uint32_t lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
            uint32_t soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
            uint32_t soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);

            float acc0[BM], acc1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            uint2 a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            uint2 a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            soff0 += kRingBytes;
            soff1 += kRingBytes;
            uint32_t r = 0u;
            #pragma clang loop unroll(disable)
            for (; r + 2u < kLmHeadRingsPerRow; r += 2u) {
                const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(a0, a1, r, acc0, acc1);
                a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(b0, b1, r + 1u, acc0, acc1);
            }
            const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            consume_pair(a0, a1, r, acc0, acc1);
            consume_pair(b0, b1, r + 1u, acc0, acc1);

            finish_pair(srow0, srow1, acc0, acc1);
        }
    };

    if (wg_id < g6_end_wg) {
        run_tier.template operator()<6u>(w6_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5u>(w5_buf, g6_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4u>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    __syncthreads();
    if (tid < static_cast<uint32_t>(BM)) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kLmHeadWavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// W74 Track B: Opt-in dot2 + 16-bit hash + 256-thread (8 waves/WG, 10 waves/SIMD at BM=4)
// tiered 6/5/4 argmax kernel (NEFON_LM_HEAD_654_DOT2=1).
//   - Replaces quarter-rate v_mul_lo_u32 with full-rate lm654_mul1_hash_u16 (v_pk_mul_lo_u16 + v_mad_u32_u16).
//   - Uses v_dot2_f32_f16 (0 v_cvt_f32_f16, 2x fewer MACs, 2x fewer live weight VGPRs).
//   - Doubles occupancy (5 -> 10 waves/SIMD on BM=4) with same 1,152 WGs and ~24.8 KiB LDS.
//   - Per-m sched_barrier(0) prevents LLVM hoisting all BM uint4 LDS loads simultaneously (<= 96 VGPR, 0/0 spill).
template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256)
lm_head_tiered_654_fast_argmax_dot2_kernel(
    const float* __restrict__ x_f32,       // [BM, h_stride_elems] FP32 hidden states
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab (8-B aligned)
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab (8-B aligned)
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab (8-B aligned)
    const float* __restrict__ row_sc,      // [147456] per-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,      // unused when !WRITE_LOGITS
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,      // [BM, 1152]
    int32_t* __restrict__ d_stage_idx)     // [BM, 1152]
{
    static_assert(BM >= 1 && BM <= 6, "BM must be in [1, 6]");
    constexpr uint32_t kDot2WavesPerWg = 8u;
    constexpr uint32_t kDot2BlockSize = kDot2WavesPerWg * 32u; // 256
    constexpr uint32_t kDot2RowsPerWave = kLmHeadRowsPerWg / kDot2WavesPerWg; // 16
    static_assert((kDot2RowsPerWave & 1u) == 0u, "kDot2RowsPerWave must be even");
    static_assert((kLmHeadRingsPerRow & 1u) == 0u, "kLmHeadRingsPerRow must be even");

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane << 3;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    // Total LDS: BM=4: 24,576 + 256 = 24,832 B (5 CTAs/WGP * 8 waves = 40 waves/WGP = 10 waves/SIMD).
    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadHiddenDim];
    __shared__ float s_wmax[BM][kDot2WavesPerWg];
    __shared__ int32_t s_widx[BM][kDot2WavesPerWg];

    // W79B Rank #3: Branchless float4 (global_load_b128) prologue with overlapped loads.
    // D=3072 -> 768 float4s / 256 threads = 3 float4s/thread exact (0 tail branches, 0 scalar gld32).
    // On gfx1100, global_load_b128 requires only 4B alignment (const float* is always 4B-aligned),
    // so __builtin_memcpy lowers cleanly to global_load_b128 without UB even if h_stride % 4 != 0.
    constexpr uint32_t kF4PerThread = (kLmHeadHiddenDim / 4u) / kDot2BlockSize; // 3
    static_assert((kLmHeadHiddenDim % (4u * kDot2BlockSize)) == 0u,
                  "kLmHeadHiddenDim must be divisible by 4 * kDot2BlockSize");
    const uint32_t tid_u = tid & (kDot2BlockSize - 1u);
    {
        if constexpr (BM > 4) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                float4 vm[kF4PerThread];
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    __builtin_memcpy(&vm[k], xm + (idx << 2), sizeof(float4));
                }
                uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    h4[idx] = make_uint2(
                        lm654_f32x2_to_f16x2_bits(vm[k].x, vm[k].y),
                        lm654_f32x2_to_f16x2_bits(vm[k].z, vm[k].w));
                }
            }
        } else {
            float4 v[BM][kF4PerThread];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    __builtin_memcpy(&v[m][k], xm + (idx << 2), sizeof(float4));
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    h4[idx] = make_uint2(
                        lm654_f32x2_to_f16x2_bits(v[m][k].x, v[m][k].y),
                        lm654_f32x2_to_f16x2_bits(v[m][k].z, v[m][k].w));
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s_wmax[m][wave] = -FLT_MAX;
            s_widx[m][wave] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kLmHeadRowsPerWg + wave * kDot2RowsPerWave);

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif

    auto finish_pair = [&](uint32_t srow0, uint32_t srow1,
                           const float acc0[BM], const float acc1[BM]) {
        uint32_t orig0 = 0u, orig1 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t off0 = srow0 << 2;
            const uint32_t off1 = srow1 << 2;
            orig0 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off0);
            sc0 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off0));
            orig1 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off1);
            sc1 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off1));
#else
            orig0 = inv_perm[srow0];
            sc0 = row_sc[srow0];
            orig1 = inv_perm[srow1];
            sc1 = row_sc[srow1];
#endif
        }
        // Lockstep 5-stage butterfly sum reduction across all 2*BM accumulators (bit-identical
        // per-(row, m) addition order to calling wave32_sum_reduce independently, 8x fewer lgkm0).
        float s0[BM], s1[BM];
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s0[m] = acc0[m];
            s1[m] = acc1[m];
        }
        auto swiz_step = [&]<uint32_t PAT>() {
            float p0[BM], p1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                p0[m] = wave32_xor_f32<PAT>(s0[m]);
                p1[m] = wave32_xor_f32<PAT>(s1[m]);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                s0[m] += p0[m];
                s1[m] += p1[m];
            }
        };
        swiz_step.template operator()<0x041Fu>();
        swiz_step.template operator()<0x081Fu>();
        swiz_step.template operator()<0x101Fu>();
        swiz_step.template operator()<0x201Fu>();
        swiz_step.template operator()<0x401Fu>();
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float v0 = s0[m] * sc0;
                const float v1 = s1[m] * sc1;
                if constexpr (WRITE_LOGITS) {
                    const bool r0 = (mask_reserved_992_995 != 0u && orig0 >= 992u && orig0 <= 995u);
                    const bool r1 = (mask_reserved_992_995 != 0u && orig1 >= 992u && orig1 <= 995u);
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig0] = r0 ? -INFINITY : v0;
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig1] = r1 ? -INFINITY : v1;
                }
                float bv = s_wmax[m][wave];
                int32_t bi = s_widx[m][wave];
                lm654_argmax_update(v0, orig0, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                lm654_argmax_update(v1, orig1, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                s_wmax[m][wave] = bv;
                s_widx[m][wave] = bi;
            }
        }
    };

    auto run_tier = [&]<uint32_t BPW>(const uint32_t* w_buf, uint32_t tier_base) {
        constexpr uint32_t kWords = (kLmHeadWeightsPerRing * BPW) / 32u;
        constexpr uint32_t kRingBytes = kWords << 2;
        constexpr uint32_t kRowBytes = kLmHeadRingsPerRow * kRingBytes;
        const Dh16RingPerm<BPW> perm = dh16_make_ring_perm<BPW>(lane);
        const uint32_t voff = (BPW == 4u) ? (perm.load_lane << 2) : (perm.load_lane << 3);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_src = lm654_make_buf_rsrc(w_buf);
#else
        const uint32_t* w_src = w_buf;
#endif

        auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r,
                                float acc0[BM], float acc1[BM]) {
            uint32_t s0[8], s1[8];
            dh16_extract_ring_states<BPW>(p0, perm, s0);
            dh16_extract_ring_states<BPW>(p1, perm, s1);
            const uint32_t w0_0 = dh16_decode_mul1_pair_h2(s0[0], s0[1]);
            const uint32_t w0_1 = dh16_decode_mul1_pair_h2(s0[2], s0[3]);
            const uint32_t w0_2 = dh16_decode_mul1_pair_h2(s0[4], s0[5]);
            const uint32_t w0_3 = dh16_decode_mul1_pair_h2(s0[6], s0[7]);
            const uint32_t w1_0 = dh16_decode_mul1_pair_h2(s1[0], s1[1]);
            const uint32_t w1_1 = dh16_decode_mul1_pair_h2(s1[2], s1[3]);
            const uint32_t w1_2 = dh16_decode_mul1_pair_h2(s1[4], s1[5]);
            const uint32_t w1_3 = dh16_decode_mul1_pair_h2(s1[6], s1[7]);
            const uint32_t h_off = r * kLmHeadWeightsPerRing + col8;
            auto dot_m = [&](uint32_t m, uint4 hv) {
                acc0[m] = lm654_dot2_f16_acc(w0_0, hv.x, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_1, hv.y, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_2, hv.z, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_3, hv.w, acc0[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_0, hv.x, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_1, hv.y, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_2, hv.z, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_3, hv.w, acc1[m]);
            };
            // W79B Rank #3: Unblock 4x serial ds_load_b128 -> lgkmcnt(0) stalls!
            // Keep running (best_v, best_i) in s_wmax/s_widx (-8 VGPRs) and batch 2-wide
            // pipelined ds_load_b128 across m=0..BM-1 so LDS latency overlaps decode + dot2
            // while staying strictly <= 96 VGPR (0/0 spills) with bit-identical dot2 order.
            if constexpr (BM > 4) {
                // Wave-82: stream h_lds per row for BM in {5,6} to avoid 20..24 extra live VGPRs.
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    const uint4 hvm = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                    dot_m(m, hvm);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            } else {
                uint4 hv[BM];
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    hv[m] = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                }
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    dot_m(m, hv[m]);
                }
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        };

        for (uint32_t j = 0u; j < kDot2RowsPerWave; j += 2u) {
            const uint32_t srow0 = lm654_readfirstlane_u32(row_base + j);
            const uint32_t srow1 = lm654_readfirstlane_u32(srow0 + 1u);
            const uint32_t lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
            uint32_t soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
            uint32_t soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);

            float acc0[BM], acc1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            uint2 a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            uint2 a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            soff0 += kRingBytes;
            soff1 += kRingBytes;
            uint32_t r = 0u;
            #pragma clang loop unroll(disable)
            for (; r + 2u < kLmHeadRingsPerRow; r += 2u) {
                const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(a0, a1, r, acc0, acc1);
                a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(b0, b1, r + 1u, acc0, acc1);
            }
            const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            consume_pair(a0, a1, r, acc0, acc1);
            consume_pair(b0, b1, r + 1u, acc0, acc1);

            finish_pair(srow0, srow1, acc0, acc1);
        }
    };

    if (wg_id < g6_end_wg) {
        run_tier.template operator()<6u>(w6_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5u>(w5_buf, g6_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4u>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    __syncthreads();
    if (tid < static_cast<uint32_t>(BM)) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kDot2WavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// ============================================================================
// Wave-86 T2: Opt-in Cross-Pair Prefetched + 16-Wave/SIMD lm_head_654_dot2
//   Gated by NEFON_LM_HEAD_654_DOT2_W86_OPT (default 0 = legacy dot2 untouched):
//     1: 576 WGs x 512 thr (16 waves/WG, 256 rows/WG, 16 waves/SIMD = 100% occ
//        at BM=1..5, 3x4 exact WGPs = 0% tail, 2x fewer x_f32 L2 loads) + cross-pair
//        ring prefetch (falls back to mode 2 if g6_end_wg or g5_end_wg is odd).
//     2: 1,152 WGs x 256 thr (8 waves/WG, 128 rows/WG) + cross-pair ring prefetch.
//   Note: Exact Cauchy-Schwarz / centroid / PCA-64 / 1-bit residual BnB pruning was
//   measured on real core_v7pp_final_exl3/lm_head_tiered_654.safetensors (0.00% skip
//   at cos <= 0.75; 0.00% plain/centroid at cos=0.85) and intentionally NOT shipped.
// ============================================================================
template <int BM, bool WRITE_LOGITS, uint32_t WAVES_PER_WG>
__global__ void __launch_bounds__(WAVES_PER_WG * 32u)
lm_head_tiered_654_fast_argmax_dot2_w86_kernel(
    const float* __restrict__ x_f32,       // [BM, h_stride_elems] FP32 hidden states
    const uint32_t* __restrict__ w6_buf,   // Tier-6 slab (8-B aligned)
    const uint32_t* __restrict__ w5_buf,   // Tier-5 slab (8-B aligned)
    const uint32_t* __restrict__ w4_buf,   // Tier-4 slab (8-B aligned)
    const float* __restrict__ row_sc,      // [147456] per-row scale (sorted order)
    const uint32_t* __restrict__ inv_perm, // [147456] sorted_row -> original_vocab_id
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,      // unused when !WRITE_LOGITS
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,      // [BM, 1152] (uses [0..total_wgs-1])
    int32_t* __restrict__ d_stage_idx)     // [BM, 1152] (uses [0..total_wgs-1])
{
    static_assert(BM >= 1 && BM <= 6, "BM must be in [1, 6]");
    static_assert(WAVES_PER_WG == 8u || WAVES_PER_WG == 16u, "WAVES_PER_WG must be 8 or 16");
    constexpr uint32_t kBlockSize = WAVES_PER_WG * 32u; // 256 or 512
    constexpr uint32_t kRowsPerWg = (WAVES_PER_WG == 16u) ? (kLmHeadRowsPerWg * 2u) : kLmHeadRowsPerWg;
    constexpr uint32_t kRowsPerWave = kRowsPerWg / WAVES_PER_WG; // 16 in both modes
    static_assert(kRowsPerWave == 16u, "Expected 16 rows/wave");
    static_assert((kLmHeadRingsPerRow & 1u) == 0u, "kLmHeadRingsPerRow must be even");

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane << 3;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    // LDS: BM=4, WAVES=16 -> 24,576 + 512 = 25,088 B (4 CTAs/WGP = 64 w/WGP = 16 w/SIMD!).
    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadHiddenDim];
    __shared__ float s_wmax[BM][WAVES_PER_WG];
    __shared__ int32_t s_widx[BM][WAVES_PER_WG];

    const uint32_t tid_u = tid & (kBlockSize - 1u);
    if constexpr (WAVES_PER_WG == 8u) {
        constexpr uint32_t kF4PerThread = (kLmHeadHiddenDim / 4u) / kBlockSize; // 3
        static_assert((kLmHeadHiddenDim % (4u * kBlockSize)) == 0u, "D % (4 * block) == 0");
        if constexpr (BM > 4) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                float4 vm[kF4PerThread];
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    __builtin_memcpy(&vm[k], xm + (idx << 2), sizeof(float4));
                }
                uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    h4[idx] = make_uint2(
                        lm654_f32x2_to_f16x2_bits(vm[k].x, vm[k].y),
                        lm654_f32x2_to_f16x2_bits(vm[k].z, vm[k].w));
                }
            }
        } else {
            float4 v[BM][kF4PerThread];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    __builtin_memcpy(&v[m][k], xm + (idx << 2), sizeof(float4));
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    h4[idx] = make_uint2(
                        lm654_f32x2_to_f16x2_bits(v[m][k].x, v[m][k].y),
                        lm654_f32x2_to_f16x2_bits(v[m][k].z, v[m][k].w));
                }
            }
        }
    } else {
        // WAVES_PER_WG == 16 (512 thr): D=3072 -> 1536 float2s / 512 thr = 3 float2s/thread exact!
        constexpr uint32_t kF2PerThread = (kLmHeadHiddenDim / 2u) / kBlockSize; // 3
        static_assert((kLmHeadHiddenDim % (2u * kBlockSize)) == 0u, "D % (2 * block) == 0");
        if constexpr (BM > 4) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                float2 vm[kF2PerThread];
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF2PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    __builtin_memcpy(&vm[k], xm + (idx << 1), sizeof(float2));
                }
                uint32_t* h2 = reinterpret_cast<uint32_t*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF2PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    h2[idx] = lm654_f32x2_to_f16x2_bits(vm[k].x, vm[k].y);
                }
            }
        } else {
            float2 v[BM][kF2PerThread];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF2PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    __builtin_memcpy(&v[m][k], xm + (idx << 1), sizeof(float2));
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                uint32_t* h2 = reinterpret_cast<uint32_t*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF2PerThread; ++k) {
                    const uint32_t idx = k * kBlockSize + tid_u;
                    h2[idx] = lm654_f32x2_to_f16x2_bits(v[m][k].x, v[m][k].y);
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s_wmax[m][wave] = -FLT_MAX;
            s_widx[m][wave] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kRowsPerWg + wave * kRowsPerWave);

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif

    auto finish_pair = [&](uint32_t srow0, uint32_t srow1,
                           const float acc0[BM], const float acc1[BM]) {
        uint32_t orig0 = 0u, orig1 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t off0 = srow0 << 2;
            const uint32_t off1 = srow1 << 2;
            orig0 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off0);
            sc0 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off0));
            orig1 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off1);
            sc1 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off1));
#else
            orig0 = inv_perm[srow0];
            sc0 = row_sc[srow0];
            orig1 = inv_perm[srow1];
            sc1 = row_sc[srow1];
#endif
        }
        float s0[BM], s1[BM];
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s0[m] = acc0[m];
            s1[m] = acc1[m];
        }
        auto swiz_step = [&]<uint32_t PAT>() {
            float p0[BM], p1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                p0[m] = wave32_xor_f32<PAT>(s0[m]);
                p1[m] = wave32_xor_f32<PAT>(s1[m]);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                s0[m] += p0[m];
                s1[m] += p1[m];
            }
        };
        swiz_step.template operator()<0x041Fu>();
        swiz_step.template operator()<0x081Fu>();
        swiz_step.template operator()<0x101Fu>();
        swiz_step.template operator()<0x201Fu>();
        swiz_step.template operator()<0x401Fu>();
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float v0 = s0[m] * sc0;
                const float v1 = s1[m] * sc1;
                if constexpr (WRITE_LOGITS) {
                    const bool r0 = (mask_reserved_992_995 != 0u && orig0 >= 992u && orig0 <= 995u);
                    const bool r1 = (mask_reserved_992_995 != 0u && orig1 >= 992u && orig1 <= 995u);
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig0] = r0 ? -INFINITY : v0;
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig1] = r1 ? -INFINITY : v1;
                }
                float bv = s_wmax[m][wave];
                int32_t bi = s_widx[m][wave];
                lm654_argmax_update(v0, orig0, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                lm654_argmax_update(v1, orig1, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                s_wmax[m][wave] = bv;
                s_widx[m][wave] = bi;
            }
        }
    };

    auto run_tier = [&]<uint32_t BPW>(const uint32_t* w_buf, uint32_t tier_base) {
        constexpr uint32_t kWords = (kLmHeadWeightsPerRing * BPW) / 32u;
        constexpr uint32_t kRingBytes = kWords << 2;
        constexpr uint32_t kRowBytes = kLmHeadRingsPerRow * kRingBytes;
        const Dh16RingPerm<BPW> perm = dh16_make_ring_perm<BPW>(lane);
        const uint32_t voff = (BPW == 4u) ? (perm.load_lane << 2) : (perm.load_lane << 3);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_src = lm654_make_buf_rsrc(w_buf);
#else
        const uint32_t* w_src = w_buf;
#endif

        auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r,
                                float acc0[BM], float acc1[BM]) {
            uint32_t s0[8], s1[8];
            dh16_extract_ring_states<BPW>(p0, perm, s0);
            dh16_extract_ring_states<BPW>(p1, perm, s1);
            const uint32_t w0_0 = dh16_decode_mul1_pair_h2(s0[0], s0[1]);
            const uint32_t w0_1 = dh16_decode_mul1_pair_h2(s0[2], s0[3]);
            const uint32_t w0_2 = dh16_decode_mul1_pair_h2(s0[4], s0[5]);
            const uint32_t w0_3 = dh16_decode_mul1_pair_h2(s0[6], s0[7]);
            const uint32_t w1_0 = dh16_decode_mul1_pair_h2(s1[0], s1[1]);
            const uint32_t w1_1 = dh16_decode_mul1_pair_h2(s1[2], s1[3]);
            const uint32_t w1_2 = dh16_decode_mul1_pair_h2(s1[4], s1[5]);
            const uint32_t w1_3 = dh16_decode_mul1_pair_h2(s1[6], s1[7]);
            const uint32_t h_off = r * kLmHeadWeightsPerRing + col8;
            auto dot_m = [&](uint32_t m, uint4 hv) {
                acc0[m] = lm654_dot2_f16_acc(w0_0, hv.x, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_1, hv.y, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_2, hv.z, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_3, hv.w, acc0[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_0, hv.x, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_1, hv.y, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_2, hv.z, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_3, hv.w, acc1[m]);
            };
            if constexpr (BM > 4) {
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    const uint4 hvm = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                    dot_m(m, hvm);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            } else {
                uint4 hv[BM];
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    hv[m] = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                }
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    dot_m(m, hv[m]);
                }
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        };

        // Prime ring 0 of pair j=0 once outside the outer j loop so the HBM pipeline
        // never drains to vmcnt(0) between row pairs (0 of 7 inter-pair bubbles!).
        // Guarded to BM <= 4 so BM=5 stays <= 96 VGPR (16 waves/SIMD = 4 CTAs/WGP!).
        // Note: Peeling the final pair j=kRowsPerWave-2 keeps the j=0..12 CFG unconditional
        // so LLVM SIInsertWaitcnts emits vmcnt(3)/vmcnt(2) instead of merging with vmcnt(1)/vmcnt(0).
        constexpr bool kCrossPairPrefetch = (BM <= 4);
        uint32_t srow0 = lm654_readfirstlane_u32(row_base);
        uint32_t srow1 = lm654_readfirstlane_u32(srow0 + 1u);
        uint32_t lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
        uint32_t soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
        uint32_t soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);
        uint2 a0{}, a1{};
        if constexpr (kCrossPairPrefetch) {
            a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
        }

        auto run_one_pair = [&](bool do_prefetch_next) {
            soff0 += kRingBytes;
            soff1 += kRingBytes;

            float acc0[BM], acc1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            uint32_t r = 0u;
            #pragma clang loop unroll(disable)
            for (; r + 2u < kLmHeadRingsPerRow; r += 2u) {
                const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(a0, a1, r, acc0, acc1);
                a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(b0, b1, r + 1u, acc0, acc1);
            }
            const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            consume_pair(a0, a1, r, acc0, acc1);

            const uint32_t cur_srow0 = srow0;
            const uint32_t cur_srow1 = srow1;
            if (do_prefetch_next) {
                srow0 = lm654_readfirstlane_u32(cur_srow0 + 2u);
                srow1 = lm654_readfirstlane_u32(cur_srow0 + 3u);
                lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
                soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
                soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);
                a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            }
            consume_pair(b0, b1, r + 1u, acc0, acc1);
            finish_pair(cur_srow0, cur_srow1, acc0, acc1);
        };

        if constexpr (kCrossPairPrefetch) {
            #pragma clang loop unroll(disable)
            for (uint32_t j = 0u; j + 2u < kRowsPerWave; j += 2u) {
                run_one_pair(true);
            }
            run_one_pair(false);
        } else {
            for (uint32_t j = 0u; j < kRowsPerWave; j += 2u) {
                srow0 = lm654_readfirstlane_u32(row_base + j);
                srow1 = lm654_readfirstlane_u32(srow0 + 1u);
                lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
                soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
                soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);
                a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                run_one_pair(false);
            }
        }
    };

    const uint32_t wg_scale = (WAVES_PER_WG == 16u) ? 2u : 1u;
    const uint32_t wg_orig_lo = wg_id * wg_scale;
    if (wg_orig_lo < g6_end_wg) {
        run_tier.template operator()<6u>(w6_buf, 0u);
    } else if (wg_orig_lo < g5_end_wg) {
        run_tier.template operator()<5u>(w5_buf, g6_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4u>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    __syncthreads();
    if (tid < static_cast<uint32_t>(BM)) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < WAVES_PER_WG; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// Stage 2 for 576-WG W86 kernel: 64 threads x 9 iterations = 576 exact (0 tail branches).
__global__ void __launch_bounds__(64)
lm_head_tiered_654_argmax_stage2_w86_kernel(
    const float* __restrict__ d_stage_vals,  // [M, 1152] (valid [0..575])
    const int32_t* __restrict__ d_stage_idx, // [M, 1152] (valid [0..575])
    int32_t* __restrict__ d_argmax_out,      // [M]
    int32_t banned_tok,
    int32_t banned_tok2)
{
    constexpr uint32_t kWgs576 = kLmHeadTotalWgs / 2u; // 576
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t base = static_cast<size_t>(m) * kLmHeadTotalWgs;

    float bv = -FLT_MAX;
    int32_t bi = 0x7FFFFFFF;
    #pragma unroll
    for (uint32_t k = 0u; k < kWgs576 / 64u; ++k) {
        const size_t idx = base + tid + k * 64u;
        const float v = d_stage_vals[idx];
        const int32_t i = d_stage_idx[idx];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }

    auto xor_argmax = [&]<uint32_t PAT>() {
        const float ov = wave32_xor_f32<PAT>(bv);
        const int32_t oi = static_cast<int32_t>(wave32_xor_u32<PAT>(static_cast<uint32_t>(bi)));
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    };
    xor_argmax.template operator()<0x041Fu>();
    xor_argmax.template operator()<0x081Fu>();
    xor_argmax.template operator()<0x101Fu>();
    xor_argmax.template operator()<0x201Fu>();
    xor_argmax.template operator()<0x401Fu>();

    __shared__ float sv[2];
    __shared__ int32_t si[2];
    if (lane == 0u) {
        sv[wave] = bv;
        si[wave] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = sv[0];
        int32_t fi = si[0];
        if (sv[1] > fv || (sv[1] == fv && si[1] < fi)) {
            fv = sv[1];
            fi = si[1];
        }
        if (fi == 0x7FFFFFFF) {
            fi = lm654_first_unbanned_token(static_cast<int32_t>(kLmHeadVocabSize), banned_tok, banned_tok2);
        }
        d_argmax_out[m] = fi;
    }
}

static inline int lm_head_654_dot2_w86_opt_mode() noexcept {
    static const int mode = []() {
        const char* s = std::getenv("NEFON_LM_HEAD_654_DOT2_W86_OPT");
        if (s && s[0] != '\0') {
            const int v = std::atoi(s);
            if (v >= 1 && v <= 2) return v;
        }
        return 0;
    }();
    return mode;
}

static inline bool lm_head_654_dot2_enabled() noexcept {
    static const bool en = []() {
        const char* s = std::getenv("NEFON_LM_HEAD_654_DOT2");
        if (s && s[0] != '\0') return std::atoi(s) != 0;
        return false;
    }();
    return en;
}

static inline bool lm_head_654_fast_batch_enabled() noexcept {
    static const bool en = []() {
        const char* s = std::getenv("NEFON_LM_HEAD_654_FAST_BATCH");
        if (s && s[0] != '\0') return std::atoi(s) != 0;
        return true;
    }();
    return en;
}

// Stage 2: 1 WG per token (M=1..8) reduces the 1,152 per-WG (max_val, max_idx) pairs.
// 128 threads x 9 iterations = 1,152 exact (0 tail branches), 32 B LDS.
__global__ void __launch_bounds__(128)
lm_head_tiered_654_argmax_stage2_kernel(
    const float* __restrict__ d_stage_vals,  // [M, 1152]
    const int32_t* __restrict__ d_stage_idx, // [M, 1152]
    int32_t* __restrict__ d_argmax_out,      // [M]
    int32_t banned_tok,
    int32_t banned_tok2)
{
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t base = static_cast<size_t>(m) * kLmHeadTotalWgs;

    float bv = -FLT_MAX;
    int32_t bi = 0x7FFFFFFF;
    #pragma unroll
    for (uint32_t k = 0u; k < kLmHeadTotalWgs / 128u; ++k) {
        const size_t idx = base + tid + k * 128u;
        const float v = d_stage_vals[idx];
        const int32_t i = d_stage_idx[idx];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }

    auto xor_argmax = [&]<uint32_t PAT>() {
        const float ov = wave32_xor_f32<PAT>(bv);
        const int32_t oi = static_cast<int32_t>(wave32_xor_u32<PAT>(static_cast<uint32_t>(bi)));
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    };
    xor_argmax.template operator()<0x041Fu>();
    xor_argmax.template operator()<0x081Fu>();
    xor_argmax.template operator()<0x101Fu>();
    xor_argmax.template operator()<0x201Fu>();
    xor_argmax.template operator()<0x401Fu>();

    __shared__ float sv[kLmHeadWavesPerWg];
    __shared__ int32_t si[kLmHeadWavesPerWg];
    if (lane == 0u) {
        sv[wave] = bv;
        si[wave] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = sv[0];
        int32_t fi = si[0];
        #pragma unroll
        for (uint32_t w = 1u; w < kLmHeadWavesPerWg; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        if (fi == 0x7FFFFFFF) {
            fi = lm654_first_unbanned_token(static_cast<int32_t>(kLmHeadVocabSize), banned_tok, banned_tok2);
        }
        d_argmax_out[m] = fi;
    }
}

// ============================================================================
// Kernel 3D: dola_apc_m654_kernel (W32C-2: ~2-4 us DoLa-APC on Tiered 6/5/4 Head)
//   Grid:  (M, 1, 1)    -> 1 block per token row
//   Block: (256, 1, 1)  -> 8 Wave32s/WG (8,548 B LDS -> 16 waves/SIMD on gfx1100!)
//   1. Converts d_h1_normed_f32[m] (D=3072) -> FP16 once into h_lds[3072].
//   2. Scans d_logits_final[m] (147,456) to find max_logit (skipping masked tokens).
//   3. Collects <= 64 APC candidates V_head = { v : L_final[v] >= max + logf(beta) }
//      (on >64 overflow, narrows exact threshold in registers with 0 extra LDS).
//   4. Sets d_logits_final[m][v] = -INFINITY for all v (vectorized float4 store).
//   5. Evaluates L_early[v] ONLY for v in V_head via d_fwd_perm[v] -> tiered 6/5/4
//      raw_buffer_load_b32 slc|dlc row decoder on h_lds, writes L_final[v] - alpha * L_early[v]
//      back to d_logits_final[m][v], and optionally emits d_argmax_out[m].
// ============================================================================
__device__ __forceinline__ float dola_wave32_max(float x) noexcept {
    x = fmaxf(x, wave32_xor_f32<0x041Fu>(x));
    x = fmaxf(x, wave32_xor_f32<0x081Fu>(x));
    x = fmaxf(x, wave32_xor_f32<0x101Fu>(x));
    x = fmaxf(x, wave32_xor_f32<0x201Fu>(x));
    x = fmaxf(x, wave32_xor_f32<0x401Fu>(x));
    return x;
}

__device__ __forceinline__ bool dola_is_masked(
    uint32_t tok, uint32_t mask_res, int32_t banned1, int32_t banned2) noexcept {
    if (mask_res != 0u && tok >= 992u && tok <= 995u) return true;
    const int32_t ti = static_cast<int32_t>(tok);
    return (ti == banned1 || ti == banned2);
}

__global__ void __launch_bounds__(256)
dola_apc_m654_kernel(
    const float* __restrict__ d_h1_normed_f32, // [M, h_stride_elems]
    const uint32_t* __restrict__ w6_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,          // [147456]
    const int32_t* __restrict__ d_fwd_perm,    // [147456] global_tok -> srow
    float* __restrict__ d_logits_final,        // [M, logits_stride_elems]
    uint32_t g6_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    float alpha,
    float log_beta,
    int32_t* __restrict__ d_argmax_out,        // optional [M]
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2)
{
    constexpr uint32_t kCap = kDolaApcMaxCandidates; // 64
    constexpr uint32_t kWaves = 8u;
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;

    __shared__ alignas(16) uint16_t h_lds[kLmHeadHiddenDim];               // 6,144 B
    __shared__ uint32_t ring_lds[kWaves * (kTier6WordsPerRing + 1u)];      // 1,568 B
    __shared__ uint32_t s_cand_id[kCap];                                   //   256 B
    __shared__ float s_cand_val[kCap];                                     //   256 B
    __shared__ float s_wmax[kWaves];                                       //    32 B
    __shared__ uint32_t s_cnt;                                             //     4 B
    __shared__ uint32_t s_cnt_eq;                                          //     4 B
    __shared__ float s_thresh;                                             //     4 B
    __shared__ float s_lo;                                                 //     4 B
    __shared__ float s_hi;                                                 //     4 B
    // Total LDS = 8,276 B (<< 16 KiB -> 8 CTAs/WGP = 16 waves/SIMD on gfx1100!)

    const float* hm = d_h1_normed_f32 + static_cast<size_t>(m) * h_stride_elems;
    if ((reinterpret_cast<uintptr_t>(hm) & 15u) == 0u) {
        const float4* h4 = reinterpret_cast<const float4*>(hm);
        uint2* dst4 = reinterpret_cast<uint2*>(h_lds);
        #pragma unroll
        for (uint32_t i = tid; i < kLmHeadHiddenDim / 4u; i += 256u) {
            const float4 v = h4[i];
            dst4[i] = make_uint2(
                lm654_f32x2_to_f16x2_bits(v.x, v.y),
                lm654_f32x2_to_f16x2_bits(v.z, v.w));
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadHiddenDim; i += 256u) {
            h_lds[i] = __builtin_bit_cast(uint16_t, __float2half_rn(hm[i]));
        }
    }

    float* row_m = d_logits_final + static_cast<size_t>(m) * logits_stride_elems;
    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row_m) & 15u) == 0u);

    // Pass 1: find max_logit across [0, 147456) skipping masked tokens.
    float max_v = -FLT_MAX;
    if (row_aligned16) {
        const float4* r4 = reinterpret_cast<const float4*>(row_m);
        for (uint32_t i = tid; i < kLmHeadVocabSize / 4u; i += 256u) {
            const float4 v4 = r4[i];
            const uint32_t b = i << 2;
            if (!dola_is_masked(b + 0u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.x > max_v) max_v = v4.x;
            if (!dola_is_masked(b + 1u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.y > max_v) max_v = v4.y;
            if (!dola_is_masked(b + 2u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.z > max_v) max_v = v4.z;
            if (!dola_is_masked(b + 3u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.w > max_v) max_v = v4.w;
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (!dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) {
                const float v = row_m[i];
                if (v > max_v) max_v = v;
            }
        }
    }
    max_v = dola_wave32_max(max_v);
    if (lane == 0u) s_wmax[wave] = max_v;
    __syncthreads();
    if (tid == 0u) {
        float gm = s_wmax[0];
        #pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) {
            if (s_wmax[w] > gm) gm = s_wmax[w];
        }
        const float th = (gm > -FLT_MAX) ? (gm + log_beta) : -FLT_MAX;
        s_thresh = th;
        s_lo = th;
        s_hi = gm;
        s_cnt = 0u;
    }
    __syncthreads();

    // Pass 2: collect APC candidates V_head = { v : L_final[v] >= s_thresh }.
    const float thresh0 = s_thresh;
    if (thresh0 > -FLT_MAX) {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
            const float v = row_m[i];
            if (v >= thresh0) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kCap) {
                    s_cand_id[pos] = i;
                    s_cand_val[pos] = v;
                }
            }
        }
    }
    __syncthreads();

    // Overflow fallback (rare flat logits where |V_head| > 64): narrow exact 64th-largest logit.
    uint32_t n_cand = s_cnt;
    if (n_cand > kCap) {
        for (int it = 0; it < 16; ++it) {
            const float lo = s_lo;
            const float hi = s_hi;
            const float mid = 0.5f * (lo + hi);
            if (tid == 0u) s_cnt = 0u;
            __syncthreads();
            uint32_t loc = 0u;
            for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
                if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
                if (row_m[i] >= mid) ++loc;
            }
            if (loc > 0u) atomicAdd(&s_cnt, loc);
            __syncthreads();
            const uint32_t cnt_mid = s_cnt;
            if (tid == 0u) {
                if (cnt_mid > kCap) s_lo = mid;
                else s_hi = mid;
            }
            __syncthreads();
            if (cnt_mid == kCap || (s_hi - s_lo) <= 1e-6f * fmaxf(1.0f, fabsf(s_hi))) break;
        }
        const float cut = s_lo;
        if (tid == 0u) {
            s_cnt = 0u;
            s_cnt_eq = 0u;
        }
        __syncthreads();
        // Fill strictly > cut first; then fill ties == cut up to kCap.
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
            const float v = row_m[i];
            if (v > cut) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kCap) {
                    s_cand_id[pos] = i;
                    s_cand_val[pos] = v;
                }
            }
        }
        __syncthreads();
        const uint32_t n_gt = (s_cnt < kCap) ? s_cnt : kCap;
        if (n_gt < kCap) {
            for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
                if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
                const float v = row_m[i];
                if (v == cut) {
                    const uint32_t ep = atomicAdd(&s_cnt_eq, 1u);
                    if (n_gt + ep < kCap) {
                        s_cand_id[n_gt + ep] = i;
                        s_cand_val[n_gt + ep] = v;
                    }
                }
            }
            __syncthreads();
            n_cand = n_gt + s_cnt_eq;
            if (n_cand > kCap) n_cand = kCap;
        } else {
            n_cand = kCap;
        }
    }

    // Pass 3: mask all entries outside V_head to -INFINITY (V_head values are safe in LDS).
    if (row_aligned16) {
        const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4* r4 = reinterpret_cast<float4*>(row_m);
        for (uint32_t i = tid; i < kLmHeadVocabSize / 4u; i += 256u) {
            r4[i] = neg_inf4;
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            row_m[i] = -INFINITY;
        }
    }

    // Pass 4: evaluate L_early[v] ONLY for v in V_head (<= 64 rows across 8 Wave32s!).
    uint32_t* my_ring = ring_lds + wave * (kTier6WordsPerRing + 1u);
    const uint32_t g6_rows = g6_end_wg * kLmHeadRowsPerWg;
    const uint32_t g5_rows = g5_end_wg * kLmHeadRowsPerWg;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t w6_rsrc = lm654_make_buf_rsrc(w6_buf);
    const lm654_buf_rsrc_t w5_rsrc = lm654_make_buf_rsrc(w5_buf);
    const lm654_buf_rsrc_t w4_rsrc = lm654_make_buf_rsrc(w4_buf);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
    const lm654_buf_rsrc_t fp_rsrc = lm654_make_buf_rsrc(d_fwd_perm);
#endif

    for (uint32_t c = wave; c < n_cand; c += kWaves) {
        const uint32_t gid = lm654_readfirstlane_u32(s_cand_id[c]);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const uint32_t srow_u = lm654_readfirstlane_u32(
            lm654_buf_load_u32_nt(fp_rsrc, 0u, gid << 2));
#else
        const uint32_t srow_u = lm654_readfirstlane_u32(
            static_cast<uint32_t>(d_fwd_perm[gid]));
#endif
        float l_early = 0.0f;
        if (srow_u < kLmHeadVocabSize) {
            float acc = 0.0f;
            if (srow_u < g6_rows) {
                #pragma clang loop unroll(disable)
                for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                    uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                    lm654_load_decode_ring<6>(w6_rsrc, srow_u, r, lane, my_ring, s);
#else
                    lm654_load_decode_ring<6>(w6_buf, srow_u, r, lane, my_ring, s);
#endif
                    const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + col8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                    }
                }
            } else if (srow_u < g5_rows) {
                const uint32_t lrow = lm654_readfirstlane_u32(srow_u - g6_rows);
                #pragma clang loop unroll(disable)
                for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                    uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                    lm654_load_decode_ring<5>(w5_rsrc, lrow, r, lane, my_ring, s);
#else
                    lm654_load_decode_ring<5>(w5_buf, lrow, r, lane, my_ring, s);
#endif
                    const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + col8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                    }
                }
            } else {
                const uint32_t lrow = lm654_readfirstlane_u32(srow_u - g5_rows);
                #pragma clang loop unroll(disable)
                for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                    uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                    lm654_load_decode_ring<4>(w4_rsrc, lrow, r, lane, my_ring, s);
#else
                    lm654_load_decode_ring<4>(w4_buf, lrow, r, lane, my_ring, s);
#endif
                    const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + col8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                    }
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                const float sc = __builtin_bit_cast(float, lm654_buf_load_u32_nt(sc_rsrc, 0u, srow_u << 2));
#else
                const float sc = nt_load_f32(row_sc + srow_u);
#endif
                l_early = acc * sc;
            }
        }
        if (lane == 0u) {
            s_cand_val[c] = s_cand_val[c] - alpha * l_early;
        }
    }
    __syncthreads();

    // Pass 5: scatter contrasted V_head scores back into d_logits_final[m].
    if (tid < n_cand) {
        row_m[s_cand_id[tid]] = s_cand_val[tid];
    }

    // Optional greedy argmax directly in the same launch (lower original vocab ID breaks ties).
    if (d_argmax_out != nullptr && tid == 0u) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (uint32_t c = 0u; c < n_cand; ++c) {
            const float v = s_cand_val[c];
            const int32_t id = static_cast<int32_t>(s_cand_id[c]);
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        if (best_i == 0x7FFFFFFF) {
            best_i = lm654_first_unbanned_token(static_cast<int32_t>(kLmHeadVocabSize), banned_tok, banned_tok2);
        }
        d_argmax_out[m] = best_i;
    }
}

// ============================================================================
// Wave-88 T1: MTP-DiagSplit (+6 KiB Diagonal Skip) & Tiered-LMHead-854 Kernels
//   Strictly additive: leaves all existing lm_head_tiered_654_* kernels untouched
//   (bit-identical symbols, LDS, VGPRs, zero conflict with W86-T2 dot2_w86 hunks).
// ============================================================================

// Pure elementwise diagonal-skip epilogue for mtp_linear [H, 2H]:
//   y[m, i] += diag_h[i] * cat_in[m, H + i]
// Grid: (M, 1, 1), Block: (256, 1, 1). Zero LDS, zero host sync, zero Arg::Opaque.
__global__ void __launch_bounds__(256)
nemochonk_mtp_diagsplit_add_kernel(
    float* __restrict__ y,                    // [M, H] read-write
    const float* __restrict__ cat_in,         // [M, 2 * H] read (h_norm in [H..2H))
    const float* __restrict__ diag_h,         // [H] read (lossless FP32 copy of F16/BF16/F32 d_h)
    int H,
    const int32_t* __restrict__ d_early_stop) // optional guard (skip if != 0)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) {
        return;
    }
    const size_t m = static_cast<size_t>(blockIdx.x);
    const size_t h_sz = static_cast<size_t>(H);
    float* ym = y + m * h_sz;
    const float* hm = cat_in + m * (2u * h_sz) + h_sz;

    const bool vec_ok =
        ((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(ym) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(hm) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(diag_h) & 15u) == 0u);
    if (vec_ok) {
        const int H4 = H >> 2;
        float4* y4 = reinterpret_cast<float4*>(ym);
        const float4* h4 = reinterpret_cast<const float4*>(hm);
        const float4* d4 = reinterpret_cast<const float4*>(diag_h);
        for (int idx = static_cast<int>(threadIdx.x); idx < H4; idx += 256) {
            float4 yv = y4[idx];
            const float4 hv = h4[idx];
            const float4 dv = d4[idx];
            yv.x = __fmaf_rn(dv.x, hv.x, yv.x);
            yv.y = __fmaf_rn(dv.y, hv.y, yv.y);
            yv.z = __fmaf_rn(dv.z, hv.z, yv.z);
            yv.w = __fmaf_rn(dv.w, hv.w, yv.w);
            y4[idx] = yv;
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
            ym[i] = __fmaf_rn(diag_h[i], hm[i], ym[i]);
        }
    }
}

// ----------------------------------------------------------------------------
// Tier-8 (8 bpw, 64 u32 / 256-wt ring = 256 B/ring, 3,072 B/row) Ring Helpers
//   Every lane l in [0..31] owns (u0 = ring[2*l], u1 = ring[2*l+1]) with 0 shift
//   and 0 idle lanes; u2 = ring[(2*l+2) & 63] via ONE ds_bpermute from lane (l+1)&31.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void lm854_extract_ring8_from_words(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t s[8]) noexcept
{
    s[0] = u0 & 0xFFFFu;
    s[1] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
    s[2] = __builtin_amdgcn_ubfe(u0, 16u, 16u);
    s[3] = __builtin_amdgcn_alignbit(u1, u0, 24u) & 0xFFFFu;
    s[4] = u1 & 0xFFFFu;
    s[5] = __builtin_amdgcn_ubfe(u1, 8u, 16u);
    s[6] = __builtin_amdgcn_ubfe(u1, 16u, 16u);
    s[7] = __builtin_amdgcn_alignbit(u2, u1, 24u) & 0xFFFFu;
}

template <int BPW>
__device__ __forceinline__ void lm854_load_decode_ring(
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    lm654_buf_rsrc_t w_rsrc,
#else
    const uint32_t* w_buf,
#endif
    uint32_t lrow,
    uint32_t r,
    uint32_t lane,
    uint32_t* my_ring,
    uint32_t s[8]) noexcept
{
    if constexpr (BPW == 8) {
        const uint32_t base_u32 = (lrow * kLmHeadRingsPerRow + r) * kTier8WordsPerRing;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const uint32_t soff = base_u32 << 2;
        const uint32_t voff = lane << 2;
        const uint32_t w0 = lm654_buf_load_u32_nt(w_rsrc, voff, soff);
        const uint32_t w1 = lm654_buf_load_u32_nt(w_rsrc, voff, soff + 128u);
#else
        const uint32_t* rp = w_buf + static_cast<size_t>(base_u32);
        const uint32_t w0 = nt_load_u32(rp + lane);
        const uint32_t w1 = nt_load_u32(rp + 32u + lane);
#endif
        my_ring[lane] = w0;
        my_ring[32u + lane] = w1;
        if (lane == 0u) {
            my_ring[kTier8WordsPerRing] = w0;
        }
        __builtin_amdgcn_wave_barrier();
        const uint32_t idx0 = lane << 1;
        lm854_extract_ring8_from_words(my_ring[idx0], my_ring[idx0 + 1u], my_ring[idx0 + 2u], s);
        __builtin_amdgcn_wave_barrier();
    } else {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        lm654_load_decode_ring<BPW>(w_rsrc, lrow, r, lane, my_ring, s);
#else
        lm654_load_decode_ring<BPW>(w_buf, lrow, r, lane, my_ring, s);
#endif
    }
}

template <uint32_t BPW>
__device__ __forceinline__ uint2 lm854_fast_load_ring_u2_nt(
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    lm654_buf_rsrc_t w_rsrc,
#else
    const uint32_t* w_buf,
#endif
    uint32_t soff_bytes,
    uint32_t voff_bytes) noexcept
{
    if constexpr (BPW == 8u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        return lm654_buf_load_u64_nt(w_rsrc, voff_bytes, soff_bytes);
#else
        const uint32_t* rp = w_buf + (soff_bytes >> 2);
        const uint32_t widx = voff_bytes >> 2;
        return make_uint2(nt_load_u32(rp + widx), nt_load_u32(rp + widx + 1u));
#endif
    } else {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        return lm654_fast_load_ring_u2_nt<BPW>(w_rsrc, soff_bytes, voff_bytes);
#else
        return lm654_fast_load_ring_u2_nt<BPW>(w_buf, soff_bytes, voff_bytes);
#endif
    }
}

template <uint32_t BPW>
__device__ __forceinline__ int lm854_make_next_u0_idx(uint32_t lane) noexcept {
    return static_cast<int>(((lane + 1u) & 31u) << 2);
}

// Single-dispatch 8/5/4 full-logits kernel (1,152 WGs x 128 thr).
__global__ void __launch_bounds__(128)
lm_head_tiered_854_1dispatch_kernel(
    const uint16_t* __restrict__ h_in_f16,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = blockIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier8WordsPerRing + 1u)];

    for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
        h_lds[i] = h_in_f16[i];
    }
    __syncthreads();

    uint32_t* my_ring = ring_lds + wave * (kTier8WordsPerRing + 1u);
    const uint32_t row_base = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;

    auto run_tier = [&]<int BPW>(const uint32_t* w_buf, uint32_t tier_base) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_rsrc = lm654_make_buf_rsrc(w_buf);
#endif
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                lm854_load_decode_ring<BPW>(w_rsrc, lrow, r, lane, my_ring, s);
#else
                lm854_load_decode_ring<BPW>(w_buf, lrow, r, lane, my_ring, s);
#endif
                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    };

    if (wg_id < g8_end_wg) {
        run_tier.template operator()<8>(w8_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5>(w5_buf, g8_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }
}

// M = 1 Tier-8 hot-vocab draft head (128 WGs x 128 thr for top-16,384 vocab).
__global__ void __launch_bounds__(128)
lm_head_tiered_854_top8_m1_kernel(
    const uint16_t* __restrict__ h_in_f16,
    const uint32_t* __restrict__ w8_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits,
    const int32_t* __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && *d_early_stop != 0) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = blockIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier8WordsPerRing + 1u)];

    for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
        h_lds[i] = h_in_f16[i];
    }
    __syncthreads();

    uint32_t* my_ring = ring_lds + wave * (kTier8WordsPerRing + 1u);
    const uint32_t row_base = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t w_rsrc = lm654_make_buf_rsrc(w8_buf);
#endif
    for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
        const uint32_t srow = row_base + j;
        float acc = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
            uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            lm854_load_decode_ring<8>(w_rsrc, srow, r, lane, my_ring, s);
#else
            lm854_load_decode_ring<8>(w8_buf, srow, r, lane, my_ring, s);
#endif
            const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
            }
        }
        acc = wave32_sum_reduce(acc);
        if (lane == 0u) {
            const uint32_t orig_id = nt_load_u32(inv_perm + srow);
            logits[orig_id] = acc * nt_load_f32(row_sc + srow);
        }
    }
}

// Batched 8/5/4 full-logits (and top-8-only) kernel (M = 2..17).
template <int BM>
__global__ void __launch_bounds__(128)
lm_head_tiered_854_batched_kernel(
    const uint16_t* __restrict__ h_in_f16,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    const int32_t* __restrict__ d_early_stop)
{
    static_assert(BM > 0 && BM <= static_cast<int>(kLmHeadMaxBatchM),
                  "lm_head_tiered_854_batched_kernel: BM must be in [1, kLmHeadMaxBatchM]");
    if (d_early_stop != nullptr && *d_early_stop != 0) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = blockIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ uint16_t h_lds[BM][kLmHeadWeightsPerRing];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier8WordsPerRing + 1u)];
    uint32_t* my_ring = ring_lds + wave * (kTier8WordsPerRing + 1u);
    const uint32_t row_base = wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave;

    auto stage_ring = [&](uint32_t r) {
        const uint32_t h_off = r * kLmHeadWeightsPerRing;
        for (uint32_t m = 0u; m < uM; ++m) {
            const uint16_t* hm = h_in_f16 + static_cast<size_t>(m) * h_stride + h_off;
            h_lds[m][tid] = hm[tid];
            h_lds[m][tid + 128u] = hm[tid + 128u];
        }
        __syncthreads();
    };
    auto store_row = [&](uint32_t srow, const float acc[BM]) {
        uint32_t orig_id = 0u;
        float sc = 0.0f;
        if (lane == 0u) {
            orig_id = nt_load_u32(inv_perm + srow);
            sc = nt_load_f32(row_sc + srow);
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                const float s_m = wave32_sum_reduce(acc[m]);
                if (lane == 0u) {
                    logits[static_cast<size_t>(m) * l_stride + orig_id] = s_m * sc;
                }
            }
        }
    };
    auto run_tier = [&]<int BPW>(const uint32_t* w_buf, uint32_t tier_base) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_rsrc = lm654_make_buf_rsrc(w_buf);
#endif
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                lm854_load_decode_ring<BPW>(w_rsrc, lrow, r, lane, my_ring, s);
#else
                lm854_load_decode_ring<BPW>(w_buf, lrow, r, lane, my_ring, s);
#endif
                lm_head_654_batched_accum_ring<BM>(s, h_lds, col8, uM, acc);
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) {
                    __syncthreads();
                }
            }
            store_row(srow, acc);
        }
    };

    if (wg_id < g8_end_wg) {
        run_tier.template operator()<8>(w8_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5>(w5_buf, g8_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }
}

// Non-dot2 / M=7..8 fallback 8/5/4 fused argmax (reuses lm_head_tiered_654_argmax_stage2_kernel).
template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_tiered_854_1dispatch_argmax_batched_kernel(
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,
    int32_t* __restrict__ d_stage_idx)
{
    static_assert(BM >= 1 && BM <= static_cast<int>(kLmHeadArgmaxMaxM), "BM must be in [1, kLmHeadArgmaxMaxM]");
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadWeightsPerRing];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier8WordsPerRing + 1u)];
    __shared__ float s_wmax[BM][kLmHeadWavesPerWg];
    __shared__ int32_t s_widx[BM][kLmHeadWavesPerWg];

    uint32_t* my_ring = ring_lds + wave * (kTier8WordsPerRing + 1u);
    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

    float best_v[BM];
    int32_t best_i[BM];
    #pragma unroll
    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
        best_v[m] = -FLT_MAX;
        best_i[m] = 0x7FFFFFFF;
    }

    auto stage_ring = [&](uint32_t r) {
        const uint32_t h_off = r * kLmHeadWeightsPerRing;
        for (uint32_t m = 0u; m < uM; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * h_stride + h_off;
            if ((reinterpret_cast<uintptr_t>(xm) & 7u) == 0u) {
                const float2 v = *reinterpret_cast<const float2*>(xm + tid * 2u);
                *reinterpret_cast<uint32_t*>(&h_lds[m][tid * 2u]) = lm654_f32x2_to_f16x2_bits(v.x, v.y);
            } else {
                h_lds[m][tid] = __builtin_bit_cast(uint16_t, __float2half_rn(xm[tid]));
                h_lds[m][tid + 128u] = __builtin_bit_cast(uint16_t, __float2half_rn(xm[tid + 128u]));
            }
        }
        __syncthreads();
    };

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif
    auto finish_row = [&](uint32_t srow, const float acc[BM]) {
        uint32_t orig_id = 0u;
        float sc = 0.0f;
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t soff_meta = srow << 2;
            orig_id = lm654_buf_load_u32_nt(inv_rsrc, 0u, soff_meta);
            sc = __builtin_bit_cast(float, lm654_buf_load_u32_nt(sc_rsrc, 0u, soff_meta));
#else
            orig_id = nt_load_u32(inv_perm + srow);
            sc = nt_load_f32(row_sc + srow);
#endif
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                const float s_m = wave32_sum_reduce(acc[m]);
                if (lane == 0u) {
                    const float val = s_m * sc;
                    if constexpr (WRITE_LOGITS) {
                        const bool is_res = (mask_reserved_992_995 != 0u && orig_id >= 992u && orig_id <= 995u);
                        d_logits_out[static_cast<size_t>(m) * l_stride + orig_id] = is_res ? -INFINITY : val;
                    }
                    lm654_argmax_update(val, orig_id, mask_reserved_992_995, banned_tok, banned_tok2,
                                        best_v[m], best_i[m]);
                }
            }
        }
    };
    auto run_tier = [&]<int BPW>(const uint32_t* w_buf, uint32_t tier_base) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_rsrc = lm654_make_buf_rsrc(w_buf);
#endif
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
            const uint32_t lrow = lm654_readfirstlane_u32(srow - tier_base);
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                lm854_load_decode_ring<BPW>(w_rsrc, lrow, r, lane, my_ring, s);
#else
                lm854_load_decode_ring<BPW>(w_buf, lrow, r, lane, my_ring, s);
#endif
                float w[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) w[k] = decode_mul1_f32(s[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m < uM) {
                        const uint16_t* hr = &h_lds[m][col8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[m] = __fmaf_rn(w[k], f16_bits_to_f32_dev(hr[k]), acc[m]);
                        }
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) {
                    __syncthreads();
                }
            }
            finish_row(srow, acc);
        }
    };

    if (wg_id < g8_end_wg) {
        run_tier.template operator()<8>(w8_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5>(w5_buf, g8_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                s_wmax[m][wave] = best_v[m];
                s_widx[m][wave] = best_i[m];
            }
        }
    }
    __syncthreads();
    if (tid < uM) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kLmHeadWavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// Fast dot2 + 16-bit hash + zero-LDS 256-thread tiered 8/5/4 argmax kernel (M = 1..6).
// Tier-8 uses ONE coalesced uint2 load + ONE ds_bpermute (faster than Tier-6's 4 bpermutes).
template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256)
lm_head_tiered_854_fast_argmax_dot2_kernel(
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,
    int32_t* __restrict__ d_stage_idx)
{
    static_assert(BM >= 1 && BM <= 6, "BM must be in [1, 6]");
    constexpr uint32_t kDot2WavesPerWg = 8u;
    constexpr uint32_t kDot2BlockSize = kDot2WavesPerWg * 32u; // 256
    constexpr uint32_t kDot2RowsPerWave = kLmHeadRowsPerWg / kDot2WavesPerWg; // 16
    constexpr uint32_t kF4PerThread = (kLmHeadHiddenDim / 4u) / kDot2BlockSize; // 3

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane << 3;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadHiddenDim];
    __shared__ float s_wmax[BM][kDot2WavesPerWg];
    __shared__ int32_t s_widx[BM][kDot2WavesPerWg];

    const uint32_t tid_u = tid & (kDot2BlockSize - 1u);
    {
        if constexpr (BM > 4) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                float4 vm[kF4PerThread];
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    __builtin_memcpy(&vm[k], xm + (idx << 2), sizeof(float4));
                }
                uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    h4[idx] = make_uint2(
                        lm654_f32x2_to_f16x2_bits(vm[k].x, vm[k].y),
                        lm654_f32x2_to_f16x2_bits(vm[k].z, vm[k].w));
                }
            }
        } else {
            float4 v[BM][kF4PerThread];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    __builtin_memcpy(&v[m][k], xm + (idx << 2), sizeof(float4));
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
                #pragma unroll
                for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                    const uint32_t idx = k * kDot2BlockSize + tid_u;
                    h4[idx] = make_uint2(
                        lm654_f32x2_to_f16x2_bits(v[m][k].x, v[m][k].y),
                        lm654_f32x2_to_f16x2_bits(v[m][k].z, v[m][k].w));
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s_wmax[m][wave] = -FLT_MAX;
            s_widx[m][wave] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const uint32_t row_base = lm654_readfirstlane_u32(wg_id * kLmHeadRowsPerWg + wave * kDot2RowsPerWave);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif
    auto finish_pair = [&](uint32_t srow0, uint32_t srow1,
                           const float acc0[BM], const float acc1[BM]) {
        uint32_t orig0 = 0u, orig1 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t off0 = srow0 << 2;
            const uint32_t off1 = srow1 << 2;
            orig0 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off0);
            sc0 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off0));
            orig1 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off1);
            sc1 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off1));
#else
            orig0 = inv_perm[srow0];
            sc0 = row_sc[srow0];
            orig1 = inv_perm[srow1];
            sc1 = row_sc[srow1];
#endif
        }
        float s0[BM], s1[BM];
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s0[m] = acc0[m];
            s1[m] = acc1[m];
        }
        auto swiz_step = [&]<uint32_t PAT>() {
            float p0[BM], p1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                p0[m] = wave32_xor_f32<PAT>(s0[m]);
                p1[m] = wave32_xor_f32<PAT>(s1[m]);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                s0[m] += p0[m];
                s1[m] += p1[m];
            }
        };
        swiz_step.template operator()<0x041Fu>();
        swiz_step.template operator()<0x081Fu>();
        swiz_step.template operator()<0x101Fu>();
        swiz_step.template operator()<0x201Fu>();
        swiz_step.template operator()<0x401Fu>();
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float v0 = s0[m] * sc0;
                const float v1 = s1[m] * sc1;
                if constexpr (WRITE_LOGITS) {
                    const bool r0 = (mask_reserved_992_995 != 0u && orig0 >= 992u && orig0 <= 995u);
                    const bool r1 = (mask_reserved_992_995 != 0u && orig1 >= 992u && orig1 <= 995u);
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig0] = r0 ? -INFINITY : v0;
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig1] = r1 ? -INFINITY : v1;
                }
                float bv = s_wmax[m][wave];
                int32_t bi = s_widx[m][wave];
                lm654_argmax_update(v0, orig0, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                lm654_argmax_update(v1, orig1, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                s_wmax[m][wave] = bv;
                s_widx[m][wave] = bi;
            }
        }
    };

    auto run_tier = [&]<uint32_t BPW>(const uint32_t* w_buf, uint32_t tier_base) {
        constexpr uint32_t kWords = (kLmHeadWeightsPerRing * BPW) / 32u;
        constexpr uint32_t kRingBytes = kWords << 2;
        constexpr uint32_t kRowBytes = kLmHeadRingsPerRow * kRingBytes;
        const int next_u0_idx = lm854_make_next_u0_idx<BPW>(lane);
        const uint32_t voff = (BPW == 8u)
            ? (lane << 3)
            : ((BPW == 4u) ? (dh16_make_ring_perm<4u>(lane).load_lane << 2)
                           : (dh16_make_ring_perm<5u>(lane).load_lane << 3));
        const Dh16RingPerm<(BPW == 8u) ? 4u : BPW> perm = dh16_make_ring_perm<(BPW == 8u) ? 4u : BPW>(lane);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w_src = lm654_make_buf_rsrc(w_buf);
#else
        const uint32_t* w_src = w_buf;
#endif
        auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r,
                                float acc0[BM], float acc1[BM]) {
            uint32_t s0[8], s1[8];
            if constexpr (BPW == 8u) {
                const uint32_t u2_0 = static_cast<uint32_t>(
                    __builtin_amdgcn_ds_bpermute(next_u0_idx, static_cast<int>(p0.x)));
                const uint32_t u2_1 = static_cast<uint32_t>(
                    __builtin_amdgcn_ds_bpermute(next_u0_idx, static_cast<int>(p1.x)));
                lm854_extract_ring8_from_words(p0.x, p0.y, u2_0, s0);
                lm854_extract_ring8_from_words(p1.x, p1.y, u2_1, s1);
            } else {
                dh16_extract_ring_states<BPW>(p0, perm, s0);
                dh16_extract_ring_states<BPW>(p1, perm, s1);
            }
            const uint32_t w0_0 = dh16_decode_mul1_pair_h2(s0[0], s0[1]);
            const uint32_t w0_1 = dh16_decode_mul1_pair_h2(s0[2], s0[3]);
            const uint32_t w0_2 = dh16_decode_mul1_pair_h2(s0[4], s0[5]);
            const uint32_t w0_3 = dh16_decode_mul1_pair_h2(s0[6], s0[7]);
            const uint32_t w1_0 = dh16_decode_mul1_pair_h2(s1[0], s1[1]);
            const uint32_t w1_1 = dh16_decode_mul1_pair_h2(s1[2], s1[3]);
            const uint32_t w1_2 = dh16_decode_mul1_pair_h2(s1[4], s1[5]);
            const uint32_t w1_3 = dh16_decode_mul1_pair_h2(s1[6], s1[7]);
            const uint32_t h_off = r * kLmHeadWeightsPerRing + col8;
            auto dot_m = [&](uint32_t m, uint4 hv) {
                acc0[m] = lm654_dot2_f16_acc(w0_0, hv.x, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_1, hv.y, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_2, hv.z, acc0[m]);
                acc0[m] = lm654_dot2_f16_acc(w0_3, hv.w, acc0[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_0, hv.x, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_1, hv.y, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_2, hv.z, acc1[m]);
                acc1[m] = lm654_dot2_f16_acc(w1_3, hv.w, acc1[m]);
            };
            if constexpr (BM > 4) {
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    const uint4 hvm = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                    dot_m(m, hvm);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            } else {
                uint4 hv[BM];
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    hv[m] = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                }
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    dot_m(m, hv[m]);
                }
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        };

        for (uint32_t j = 0u; j < kDot2RowsPerWave; j += 2u) {
            const uint32_t srow0 = lm654_readfirstlane_u32(row_base + j);
            const uint32_t srow1 = lm654_readfirstlane_u32(srow0 + 1u);
            const uint32_t lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
            uint32_t soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
            uint32_t soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);

            float acc0[BM], acc1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
            uint2 a0 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            uint2 a1 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            soff0 += kRingBytes;
            soff1 += kRingBytes;
            uint32_t r = 0u;
            #pragma clang loop unroll(disable)
            for (; r + 2u < kLmHeadRingsPerRow; r += 2u) {
                const uint2 b0 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                const uint2 b1 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(a0, a1, r, acc0, acc1);
                a0 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                a1 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                consume_pair(b0, b1, r + 1u, acc0, acc1);
            }
            const uint2 b0 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
            const uint2 b1 = lm854_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
            consume_pair(a0, a1, r, acc0, acc1);
            consume_pair(b0, b1, r + 1u, acc0, acc1);
            finish_pair(srow0, srow1, acc0, acc1);
        }
    };

    if (wg_id < g8_end_wg) {
        run_tier.template operator()<8u>(w8_buf, 0u);
    } else if (wg_id < g5_end_wg) {
        run_tier.template operator()<5u>(w5_buf, g8_end_wg * kLmHeadRowsPerWg);
    } else {
        run_tier.template operator()<4u>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
    }

    __syncthreads();
    if (tid < static_cast<uint32_t>(BM)) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kDot2WavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// DoLa-APC Layer-Contrastive Decoding on Tiered 8/5/4 Head (<<<M, 256>>>).
__global__ void __launch_bounds__(256)
dola_apc_m854_kernel(
    const float* __restrict__ d_h1_normed_f32,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const int32_t* __restrict__ d_fwd_perm,
    float* __restrict__ d_logits_final,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    float alpha,
    float log_beta,
    int32_t* __restrict__ d_argmax_out,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2)
{
    constexpr uint32_t kCap = kDolaApcMaxCandidates;
    constexpr uint32_t kWaves = 8u;
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;

    __shared__ alignas(16) uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kWaves * (kTier8WordsPerRing + 1u)];
    __shared__ uint32_t s_cand_id[kCap];
    __shared__ float s_cand_val[kCap];
    __shared__ float s_wmax[kWaves];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_cnt_eq;
    __shared__ float s_thresh;
    __shared__ float s_lo;
    __shared__ float s_hi;

    const float* hm = d_h1_normed_f32 + static_cast<size_t>(m) * h_stride_elems;
    if ((reinterpret_cast<uintptr_t>(hm) & 15u) == 0u) {
        const float4* h4 = reinterpret_cast<const float4*>(hm);
        uint2* dst4 = reinterpret_cast<uint2*>(h_lds);
        #pragma unroll
        for (uint32_t i = tid; i < kLmHeadHiddenDim / 4u; i += 256u) {
            const float4 v = h4[i];
            dst4[i] = make_uint2(
                lm654_f32x2_to_f16x2_bits(v.x, v.y),
                lm654_f32x2_to_f16x2_bits(v.z, v.w));
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadHiddenDim; i += 256u) {
            h_lds[i] = __builtin_bit_cast(uint16_t, __float2half_rn(hm[i]));
        }
    }

    float* row_m = d_logits_final + static_cast<size_t>(m) * logits_stride_elems;
    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row_m) & 15u) == 0u);

    float max_v = -FLT_MAX;
    if (row_aligned16) {
        const float4* r4 = reinterpret_cast<const float4*>(row_m);
        for (uint32_t i = tid; i < kLmHeadVocabSize / 4u; i += 256u) {
            const float4 v4 = r4[i];
            const uint32_t b = i << 2;
            if (!dola_is_masked(b + 0u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.x > max_v) max_v = v4.x;
            if (!dola_is_masked(b + 1u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.y > max_v) max_v = v4.y;
            if (!dola_is_masked(b + 2u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.z > max_v) max_v = v4.z;
            if (!dola_is_masked(b + 3u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.w > max_v) max_v = v4.w;
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (!dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) {
                const float v = row_m[i];
                if (v > max_v) max_v = v;
            }
        }
    }
    max_v = dola_wave32_max(max_v);
    if (lane == 0u) s_wmax[wave] = max_v;
    __syncthreads();
    if (tid == 0u) {
        float gm = s_wmax[0];
        #pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) {
            if (s_wmax[w] > gm) gm = s_wmax[w];
        }
        const float th = (gm > -FLT_MAX) ? (gm + log_beta) : -FLT_MAX;
        s_thresh = th;
        s_lo = th;
        s_hi = gm;
        s_cnt = 0u;
    }
    __syncthreads();

    const float thresh0 = s_thresh;
    if (thresh0 > -FLT_MAX) {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
            const float v = row_m[i];
            if (v >= thresh0) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kCap) {
                    s_cand_id[pos] = i;
                    s_cand_val[pos] = v;
                }
            }
        }
    }
    __syncthreads();

    uint32_t n_cand = s_cnt;
    if (n_cand > kCap) {
        for (int it = 0; it < 16; ++it) {
            const float lo = s_lo;
            const float hi = s_hi;
            const float mid = 0.5f * (lo + hi);
            if (tid == 0u) s_cnt = 0u;
            __syncthreads();
            uint32_t loc = 0u;
            for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
                if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
                if (row_m[i] >= mid) ++loc;
            }
            if (loc > 0u) atomicAdd(&s_cnt, loc);
            __syncthreads();
            const uint32_t cnt_mid = s_cnt;
            if (tid == 0u) {
                if (cnt_mid > kCap) s_lo = mid;
                else s_hi = mid;
            }
            __syncthreads();
            if (cnt_mid == kCap || (s_hi - s_lo) <= 1e-6f * fmaxf(1.0f, fabsf(s_hi))) break;
        }
        const float cut = s_lo;
        if (tid == 0u) {
            s_cnt = 0u;
            s_cnt_eq = 0u;
        }
        __syncthreads();
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
            const float v = row_m[i];
            if (v > cut) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kCap) {
                    s_cand_id[pos] = i;
                    s_cand_val[pos] = v;
                }
            }
        }
        __syncthreads();
        const uint32_t n_gt = (s_cnt < kCap) ? s_cnt : kCap;
        if (n_gt < kCap) {
            for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
                if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
                const float v = row_m[i];
                if (v == cut) {
                    const uint32_t ep = atomicAdd(&s_cnt_eq, 1u);
                    if (n_gt + ep < kCap) {
                        s_cand_id[n_gt + ep] = i;
                        s_cand_val[n_gt + ep] = v;
                    }
                }
            }
            __syncthreads();
            n_cand = n_gt + s_cnt_eq;
            if (n_cand > kCap) n_cand = kCap;
        } else {
            n_cand = kCap;
        }
    }

    if (row_aligned16) {
        const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4* r4 = reinterpret_cast<float4*>(row_m);
        for (uint32_t i = tid; i < kLmHeadVocabSize / 4u; i += 256u) {
            r4[i] = neg_inf4;
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            row_m[i] = -INFINITY;
        }
    }

    uint32_t* my_ring = ring_lds + wave * (kTier8WordsPerRing + 1u);
    const uint32_t g8_rows = g8_end_wg * kLmHeadRowsPerWg;
    const uint32_t g5_rows = g5_end_wg * kLmHeadRowsPerWg;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t w8_rsrc = lm654_make_buf_rsrc(w8_buf);
    const lm654_buf_rsrc_t w5_rsrc = lm654_make_buf_rsrc(w5_buf);
    const lm654_buf_rsrc_t w4_rsrc = lm654_make_buf_rsrc(w4_buf);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
    const lm654_buf_rsrc_t fp_rsrc = lm654_make_buf_rsrc(d_fwd_perm);
#endif
    for (uint32_t c = wave; c < n_cand; c += kWaves) {
        const uint32_t gid = lm654_readfirstlane_u32(s_cand_id[c]);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const uint32_t srow_u = lm654_readfirstlane_u32(lm654_buf_load_u32_nt(fp_rsrc, 0u, gid << 2));
#else
        const uint32_t srow_u = lm654_readfirstlane_u32(static_cast<uint32_t>(d_fwd_perm[gid]));
#endif
        float l_early = 0.0f;
        if (srow_u < kLmHeadVocabSize) {
            float acc = 0.0f;
            auto eval_row = [&]<int BPW>(
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                lm654_buf_rsrc_t wr,
#else
                const uint32_t* wb,
#endif
                uint32_t lrow) {
                #pragma clang loop unroll(disable)
                for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                    uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                    lm854_load_decode_ring<BPW>(wr, lrow, r, lane, my_ring, s);
#else
                    lm854_load_decode_ring<BPW>(wb, lrow, r, lane, my_ring, s);
#endif
                    const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + col8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                    }
                }
            };
            if (srow_u < g8_rows) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                eval_row.template operator()<8>(w8_rsrc, srow_u);
#else
                eval_row.template operator()<8>(w8_buf, srow_u);
#endif
            } else if (srow_u < g5_rows) {
                const uint32_t lrow = lm654_readfirstlane_u32(srow_u - g8_rows);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                eval_row.template operator()<5>(w5_rsrc, lrow);
#else
                eval_row.template operator()<5>(w5_buf, lrow);
#endif
            } else {
                const uint32_t lrow = lm654_readfirstlane_u32(srow_u - g5_rows);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                eval_row.template operator()<4>(w4_rsrc, lrow);
#else
                eval_row.template operator()<4>(w4_buf, lrow);
#endif
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                const float sc = __builtin_bit_cast(float, lm654_buf_load_u32_nt(sc_rsrc, 0u, srow_u << 2));
#else
                const float sc = nt_load_f32(row_sc + srow_u);
#endif
                l_early = acc * sc;
            }
        }
        if (lane == 0u) {
            s_cand_val[c] = s_cand_val[c] - alpha * l_early;
        }
    }
    __syncthreads();

    if (tid < n_cand) {
        row_m[s_cand_id[tid]] = s_cand_val[tid];
    }
    if (d_argmax_out != nullptr && tid == 0u) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (uint32_t c = 0u; c < n_cand; ++c) {
            const float v = s_cand_val[c];
            const int32_t id = static_cast<int32_t>(s_cand_id[c]);
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
            }
        }
        if (best_i == 0x7FFFFFFF) {
            best_i = lm654_first_unbanned_token(static_cast<int32_t>(kLmHeadVocabSize), banned_tok, banned_tok2);
        }
        d_argmax_out[m] = best_i;
    }
}

// ============================================================================
// Kernel 4: fused_dlc_gemv_lora_w32_kernel (Paket #7 P3)
//   Grid:  (ceil(M / 2), 1, 1)  -> 2 output rows per Wave32 WG
//   Block: (32, 1, 1)           -> 1 Wave32, __launch_bounds__(32, 16)
//
//   - DLC=1 non-temporal float4 loads on W_stream (global_load_b128 ... dlc),
//     bypassing the 96 MiB MALL cache so persistent state never thrashes.
//   - Coprime stride padding k_stride_f4 = k_f4 + pad_f4 (delta*=128 B -> +8).
//   - Register-only Wave32 butterfly sum reduction (0 B LDS).
//   - Fused 2-accumulator rank-r LoRA epilogue: y = W_stream * x + B * (A * x).
//   - Target: VGPR <= 32, 0/0 SGPR/VGPR spills, 0 B LDS, 0 VOPD.
// ============================================================================
__global__ void __launch_bounds__(32, 16)
fused_dlc_gemv_lora_w32_kernel(
    const float4* __restrict__ W_stream, // [M, k_stride_f4] (DLC=1 streaming!)
    const float4* __restrict__ x_in,     // [k_f4]           (HOT, MALL-cached!)
    const float* __restrict__ lora_z,    // [lora_r]         (precomputed A*x, HOT)
    const float* __restrict__ lora_B,    // [M, lora_r]      (rank-r epilogue)
    float* __restrict__ y_out,           // [M]
    uint32_t M,
    uint32_t k_f4,
    uint32_t k_stride_f4,
    uint32_t lora_r)
{
    const uint32_t wid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t row0 = wid * kFusedDlcRowsPerWg;
    const uint32_t row1 = row0 + 1u;
    const bool valid0 = (row0 < M);
    const bool valid1 = (row1 < M);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const float4* w0 = valid0 ? (W_stream + static_cast<size_t>(row0) * static_cast<size_t>(k_stride_f4)) : nullptr;
    const float4* w1 = valid1 ? (W_stream + static_cast<size_t>(row1) * static_cast<size_t>(k_stride_f4)) : nullptr;

    // Main streaming loop: DLC=1 on weights, normal cached load on hot x_in
    for (uint32_t i = lane; i < k_f4; i += kWaveSize) {
        const float4 xv = x_in[i];
        if (valid0) {
            const float4 wv0 = nt_load_f4(w0 + i);
            acc0 = __fmaf_rn(wv0.x, xv.x, acc0);
            acc0 = __fmaf_rn(wv0.y, xv.y, acc0);
            acc0 = __fmaf_rn(wv0.z, xv.z, acc0);
            acc0 = __fmaf_rn(wv0.w, xv.w, acc0);
        }
        if (valid1) {
            const float4 wv1 = nt_load_f4(w1 + i);
            acc1 = __fmaf_rn(wv1.x, xv.x, acc1);
            acc1 = __fmaf_rn(wv1.y, xv.y, acc1);
            acc1 = __fmaf_rn(wv1.z, xv.z, acc1);
            acc1 = __fmaf_rn(wv1.w, xv.w, acc1);
        }
    }

    // Reduce both row accumulators in registers (0 B LDS)
    const float s0 = wave32_sum_reduce(acc0);
    const float s1 = wave32_sum_reduce(acc1);

    // Fused 2-accumulator low-rank epilogue: B * (A * x)
    float es0 = 0.0f;
    float es1 = 0.0f;
    if (lora_r > 0u) {
        float e0 = 0.0f;
        float e1 = 0.0f;
        const float* b0 = valid0 ? (lora_B + static_cast<size_t>(row0) * static_cast<size_t>(lora_r)) : nullptr;
        const float* b1 = valid1 ? (lora_B + static_cast<size_t>(row1) * static_cast<size_t>(lora_r)) : nullptr;
        for (uint32_t j = lane; j < lora_r; j += kWaveSize) {
            const float zj = lora_z[j];
            if (valid0) e0 = __fmaf_rn(b0[j], zj, e0);
            if (valid1) e1 = __fmaf_rn(b1[j], zj, e1);
        }
        es0 = wave32_sum_reduce(e0);
        es1 = wave32_sum_reduce(e1);
    }

    if (lane == 0u) {
        if (valid0) y_out[row0] = s0 + es0;
        if (valid1) y_out[row1] = s1 + es1;
    }
}

// ============================================================================
// Kernel 4B: fused_dlc_gemv_lora_f16_w32_kernel (FP16/BF16 W/B, -50% DRAM BW)
//   Grid:  (ceil(M / 2), 1, 1)  -> 2 output rows per Wave32 WG
//   Block: (32, 1, 1)           -> 1 Wave32, __launch_bounds__(32, 16)
//   - Scalar-2 uint32_t __builtin_nontemporal_load (ROCm 10.3 safe, NO u32x4!)
//   - Supports pad_f4 = 0 (k_stride_f4 == k_f4) on dense scans.
//   - Guards odd-M w1/b1 pointer formation (zero UB).
// ============================================================================
template <bool IS_BF16>
__global__ void __launch_bounds__(32, 16)
fused_dlc_gemv_lora_f16_w32_kernel(
    const uint2* __restrict__ W_stream,    // [M, k_stride_f4] (4 x f16/bf16 per uint2, DLC=1)
    const float4* __restrict__ x_in,       // [k_f4]           (HOT, MALL-cached)
    const float* __restrict__ lora_z,      // [lora_r]         (precomputed A*x, HOT)
    const uint16_t* __restrict__ lora_B,   // [M, lora_r]      (FP16/BF16 rank-r epilogue)
    float* __restrict__ y_out,             // [M]
    uint32_t M,
    uint32_t k_f4,
    uint32_t k_stride_f4,
    uint32_t lora_r)
{
    const uint32_t wid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t row0 = wid * kFusedDlcRowsPerWg;
    const uint32_t row1 = row0 + 1u;
    const bool valid0 = (row0 < M);
    const bool valid1 = (row1 < M);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const uint2* w0 = valid0 ? (W_stream + static_cast<size_t>(row0) * static_cast<size_t>(k_stride_f4)) : nullptr;
    const uint2* w1 = valid1 ? (W_stream + static_cast<size_t>(row1) * static_cast<size_t>(k_stride_f4)) : nullptr;

    auto accum4 = [&](float acc, const uint2 wv, const float4 xv) -> float {
        if constexpr (IS_BF16) {
            acc = __fmaf_rn(__builtin_bit_cast(float, (wv.x & 0xFFFFu) << 16), xv.x, acc);
            acc = __fmaf_rn(__builtin_bit_cast(float, wv.x & 0xFFFF0000u),     xv.y, acc);
            acc = __fmaf_rn(__builtin_bit_cast(float, (wv.y & 0xFFFFu) << 16), xv.z, acc);
            acc = __fmaf_rn(__builtin_bit_cast(float, wv.y & 0xFFFF0000u),     xv.w, acc);
        } else {
            const float2 f01 = __half22float2(__builtin_bit_cast(__half2, wv.x));
            const float2 f23 = __half22float2(__builtin_bit_cast(__half2, wv.y));
            acc = __fmaf_rn(f01.x, xv.x, acc);
            acc = __fmaf_rn(f01.y, xv.y, acc);
            acc = __fmaf_rn(f23.x, xv.z, acc);
            acc = __fmaf_rn(f23.y, xv.w, acc);
        }
        return acc;
    };

    for (uint32_t i = lane; i < k_f4; i += kWaveSize) {
        const float4 xv = x_in[i];
        if (valid0) {
            acc0 = accum4(acc0, nt_load_u2(w0 + i), xv);
        }
        if (valid1) {
            acc1 = accum4(acc1, nt_load_u2(w1 + i), xv);
        }
    }

    const float s0 = wave32_sum_reduce(acc0);
    const float s1 = wave32_sum_reduce(acc1);

    float es0 = 0.0f;
    float es1 = 0.0f;
    if (lora_r > 0u) {
        float e0 = 0.0f;
        float e1 = 0.0f;
        const uint16_t* b0 = valid0 ? (lora_B + static_cast<size_t>(row0) * static_cast<size_t>(lora_r)) : nullptr;
        const uint16_t* b1 = valid1 ? (lora_B + static_cast<size_t>(row1) * static_cast<size_t>(lora_r)) : nullptr;
        for (uint32_t j = lane; j < lora_r; j += kWaveSize) {
            const float zj = lora_z[j];
            if (valid0) {
                const float bv0 = IS_BF16 ? bf16_bits_to_f32_dev(b0[j]) : f16_bits_to_f32_dev(b0[j]);
                e0 = __fmaf_rn(bv0, zj, e0);
            }
            if (valid1) {
                const float bv1 = IS_BF16 ? bf16_bits_to_f32_dev(b1[j]) : f16_bits_to_f32_dev(b1[j]);
                e1 = __fmaf_rn(bv1, zj, e1);
            }
        }
        es0 = wave32_sum_reduce(e0);
        es1 = wave32_sum_reduce(e1);
    }

    if (lane == 0u) {
        if (valid0) y_out[row0] = s0 + es0;
        if (valid1) y_out[row1] = s1 + es1;
    }
}

// ============================================================================
// Kernel 5A: draft_head_16k_stage1_kernel<FMT> (W19-C07 / W28-1 L3-resident GEMV)
//   Grid:  (num_part_wgs, chunk_M, 1)  (num_part_wgs <= 384, chunk_M <= 32)
//   Block: (256, 1, 1)                 (8 Wave32s / WG -> 3,072 waves = 4 WGs/CU!)
//   Supports draft_head_16k::WeightFormat:
//     Bf16(0), Fp16(1), Int8(2), Fp8E4M3(3), Fp8E5M2(4),
//     Exl3_6b(5), Exl3_5b(6), Exl3_4b(7).
//   Uses MALL-cached global loads (NOT DLC=1) to stay hot in 96 MiB L3!
//   h_lds = 12 KiB (D <= 3072) -> 4 WGs/CU = 51.2 KiB <= 64 KiB -> 16 waves/SIMD!
// ============================================================================
template <draft_head_16k::WeightFormat FMT, bool DICE_MODE = false, bool FP16_DOT2 = false, bool TRACK_TOP2 = false, bool TRACK_ENTROPY = false>
__device__ __forceinline__ void dh16_stage1_body_impl(
    const void* __restrict__ d_weights,
    const float* __restrict__ d_row_scale,
    const uint32_t* __restrict__ d_local_to_global,
    const float* __restrict__ d_h_in,
    uint32_t D,
    uint32_t draft_vocab,
    uint32_t need_prob,
    uint32_t num_part_wgs,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const uint64_t* __restrict__ d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    const float* __restrict__ d_dice_inv_temps,
    const int32_t* __restrict__ d_dice_pos_offsets,
    const float* __restrict__ d_logit_delta,
    uint32_t dice_prob_mode,
    const uint16_t* __restrict__ d_nowait_local_ids = nullptr,
    const int32_t* __restrict__ d_nowait_count = nullptr,
    const float* __restrict__ d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u)
{
    using WF = draft_head_16k::WeightFormat;
    constexpr bool kIsExl3 = (FMT == WF::Exl3_6b || FMT == WF::Exl3_5b || FMT == WF::Exl3_4b);
    constexpr bool kUseFp16Dot2 = FP16_DOT2 && kIsExl3;
    constexpr bool kSwizzleH = (!kUseFp16Dot2 && kIsExl3) || (FMT == WF::Bf16) || (FMT == WF::Fp16);
    constexpr uint32_t kBpw =
        (FMT == WF::Exl3_6b) ? 6u :
        (FMT == WF::Exl3_5b) ? 5u :
        (FMT == WF::Exl3_4b) ? 4u : 0u;
    constexpr bool kHasScale = (FMT != WF::Bf16 && FMT != WF::Fp16);

    const uint32_t tid = threadIdx.x;
    // Uniform across Wave32 -> forces SGPR row indexing & SGPR-base global_load_b64!
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t wg_x = blockIdx.x;
    const uint32_t m_idx = blockIdx.y;

    // W79B Rank #5B: FP16_DOT2 halves h_lds from 12,288 B -> 6,144 B (6,240 B total vs 12,384 B).
    using HdsElem = std::conditional_t<kUseFp16Dot2, uint16_t, float>;
    __shared__ alignas(16) HdsElem h_lds[kDh16HdsCap];
    __shared__ float s_wmax[kDh16RowsPerWg];
    __shared__ uint32_t s_wgid[kDh16RowsPerWg];
    __shared__ float s_wsum[kDh16RowsPerWg];
    __shared__ float s_wsz[TRACK_ENTROPY ? kDh16RowsPerWg : 1u];
    __shared__ float s_wscore[DICE_MODE ? kDh16RowsPerWg : 1u];
    __shared__ float s_wmrun[DICE_MODE ? kDh16RowsPerWg : 1u];
    __shared__ uint32_t s_wmrun_gid[DICE_MODE ? kDh16RowsPerWg : 1u];
    constexpr uint32_t kDh16NowaitMaxIds = 128u;
    constexpr uint32_t kDh16NowaitBitsetRows = 24576u; // 768 u32 = exact 3 * 256 clear
    constexpr uint32_t kDh16NowaitBitsetWords = kDh16NowaitBitsetRows >> 5; // 3,072 B LDS
    __shared__ uint32_t s_nw_mask[kDh16NowaitBitsetWords];
    __shared__ float s_wmax2[TRACK_TOP2 ? kDh16RowsPerWg : 1u];
    __shared__ uint32_t s_wgid2[TRACK_TOP2 ? kDh16RowsPerWg : 1u];

    const bool nw_ptrs =
        (d_nowait_local_ids != nullptr) &&
        (d_nowait_count != nullptr) &&
        (d_nowait_strength != nullptr) &&
        (draft_vocab <= kDh16NowaitBitsetRows);
    const float nw_st_raw = nw_ptrs ? d_nowait_strength[0] : 0.0f;
    const int32_t nw_cnt_raw = (nw_ptrs && nw_st_raw != 0.0f) ? d_nowait_count[0] : 0;
    const uint32_t nw_cnt = (nw_cnt_raw > 0)
        ? ((static_cast<uint32_t>(nw_cnt_raw) < kDh16NowaitMaxIds)
               ? static_cast<uint32_t>(nw_cnt_raw)
               : kDh16NowaitMaxIds)
        : 0u;
    const bool nw_active = (nw_st_raw != 0.0f) && (nw_cnt > 0u);
    if (nw_active) {
        for (uint32_t w = tid; w < kDh16NowaitBitsetWords; w += kDh16ThreadsPerWg) {
            s_nw_mask[w] = 0u;
        }
        __syncthreads();
        if (tid < nw_cnt) {
            const uint32_t li = d_nowait_local_ids[tid];
            if (li < kDh16NowaitBitsetRows) {
                atomicOr(&s_nw_mask[li >> 5], 1u << (li & 31u));
            }
        }
    }

    uint64_t dice_seed = 0ULL;
    float dice_inv_t = 0.0f;
    int dice_m_hash = 0;
    if constexpr (DICE_MODE) {
        dice_seed = (d_dice_row_seeds != nullptr) ? d_dice_row_seeds[0] : 0ULL;
        dice_inv_t = (d_dice_inv_temps != nullptr) ? d_dice_inv_temps[0] : dice_inv_temp;
        dice_m_hash = (d_dice_pos_offsets != nullptr) ? d_dice_pos_offsets[0] : dice_pos_offset;
    }

    const float* h_global = d_h_in + static_cast<size_t>(m_idx) * static_cast<size_t>(D);
    const bool use_h_lds = (D <= kDh16HdsCap);
    const bool d_ring256 = ((D & 255u) == 0u);
    if constexpr (kUseFp16Dot2) {
        // Host launcher guarantees D <= kDh16HdsCap and (D & 255u) == 0u for FP16_DOT2=true.
        if (!use_h_lds || !d_ring256) return;
        const uint32_t tid_u = tid & (kDh16ThreadsPerWg - 1u);
        uint2* h4 = reinterpret_cast<uint2*>(h_lds);
        if (D == kDh16HdsCap) {
            constexpr uint32_t kF4PerThread = (kDh16HdsCap / 4u) / kDh16ThreadsPerWg; // 3 exact
            static_assert((kDh16HdsCap % (4u * kDh16ThreadsPerWg)) == 0u,
                          "kDh16HdsCap must divide evenly by 4 * kDh16ThreadsPerWg");
            float4 v[kF4PerThread];
            #pragma unroll
            for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                const uint32_t idx = k * kDh16ThreadsPerWg + tid_u;
                __builtin_memcpy(&v[k], h_global + (idx << 2), sizeof(float4));
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                const uint32_t idx = k * kDh16ThreadsPerWg + tid_u;
                h4[idx] = make_uint2(
                    lm654_f32x2_to_f16x2_bits(v[k].x, v[k].y),
                    lm654_f32x2_to_f16x2_bits(v[k].z, v[k].w));
            }
        } else {
            const uint32_t n_f4 = D >> 2;
            for (uint32_t idx = tid_u; idx < n_f4; idx += kDh16ThreadsPerWg) {
                float4 v;
                __builtin_memcpy(&v, h_global + (idx << 2), sizeof(float4));
                h4[idx] = make_uint2(
                    lm654_f32x2_to_f16x2_bits(v.x, v.y),
                    lm654_f32x2_to_f16x2_bits(v.z, v.w));
            }
        }
        __syncthreads();
    } else if (use_h_lds) {
        if constexpr (kSwizzleH) {
            if (d_ring256) {
                for (uint32_t d = tid; d < D; d += kDh16ThreadsPerWg) {
                    h_lds[dh16_h_swizzle_idx(d)] = h_global[d];
                }
            } else {
                for (uint32_t d = tid; d < D; d += kDh16ThreadsPerWg) {
                    h_lds[d] = h_global[d];
                }
            }
        } else {
            for (uint32_t d = tid; d < D; d += kDh16ThreadsPerWg) {
                h_lds[d] = h_global[d];
            }
        }
        __syncthreads();
    } else if (nw_active) {
        __syncthreads();
    }

    const uint32_t row_start = wg_x * kDh16RowsPerWg + wave;
    const uint32_t row_stride = num_part_wgs * kDh16RowsPerWg;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(d_weights);
    const bool align_vec16 = ((reinterpret_cast<uintptr_t>(w_bytes) & 15u) == 0u) &&
                             ((D & 15u) == 0u);
    const bool align_vec8 = ((reinterpret_cast<uintptr_t>(w_bytes) & 15u) == 0u) &&
                            ((D & 7u) == 0u);
    const bool exl3_align8 = ((reinterpret_cast<uintptr_t>(w_bytes) & 7u) == 0u);

    float best_val = -INFINITY;
    float best_raw = -INFINITY;
    uint32_t best_gid = kDh16InvalidGid;
    float sec_val = -INFINITY;
    uint32_t sec_gid = kDh16InvalidGid;
    float m_run = -INFINITY;
    uint32_t m_run_gid = kDh16InvalidGid;
    float s_run = 0.0f;
    float sz_run = 0.0f;

    const uint32_t eff_delta_cols = (logit_delta_cols > 0u) ? logit_delta_cols : draft_vocab;

    auto update_row_lane0 = [&](uint32_t row, float acc_sum) {
        if (lane == 0u) {
            const uint32_t gid = d_local_to_global[row];
            const bool masked =
                (mask_reserved_992_995 != 0u && gid >= 992u && gid <= 995u) ||
                (banned_tok >= 0 && gid == static_cast<uint32_t>(banned_tok)) ||
                (banned_tok2 >= 0 && gid == static_cast<uint32_t>(banned_tok2));
            if (!masked) {
                float val = kHasScale ? (acc_sum * d_row_scale[row]) : acc_sum;
                if (d_logit_delta != nullptr && row < eff_delta_cols) {
                    val += d_logit_delta[row];
                }
                if (nw_active && row < kDh16NowaitBitsetRows &&
                    ((s_nw_mask[row >> 5] & (1u << (row & 31u))) != 0u)) {
                    val += nw_st_raw;
                }
                if constexpr (DICE_MODE) {
                    const float scaled_val = (dice_inv_t > 0.0f) ? (val * dice_inv_t) : val;
                    const float pval = (dice_prob_mode != 0u) ? scaled_val : val;
                    const float score = (dice_inv_t > 0.0f)
                        ? (scaled_val + dh16_sampler_hash_gumbel(dice_seed, dice_m_hash, gid))
                        : val;
                    if (dh16_better(score, gid, best_val, best_gid)) {
                        best_val = score;
                        best_raw = pval;
                        best_gid = gid;
                    }
                    if (need_prob != 0u) {
                        if (dice_prob_mode != 0u && dh16_better(pval, gid, m_run, m_run_gid)) {
                            m_run_gid = gid;
                        }
                        if constexpr (TRACK_ENTROPY) {
                            dh16_online_msz_update(pval, m_run, s_run, sz_run);
                        } else {
                            dh16_online_ms_update(pval, m_run, s_run);
                        }
                    } else if (dice_prob_mode != 0u) {
                        if (dh16_better(pval, gid, m_run, m_run_gid)) {
                            m_run = pval;
                            m_run_gid = gid;
                        }
                    }
                } else {
                    if constexpr (TRACK_TOP2) {
                        dh16_top2_push(val, gid, best_val, best_gid, sec_val, sec_gid);
                    } else {
                        if (dh16_better(val, gid, best_val, best_gid)) {
                            best_val = val;
                            best_gid = gid;
                        }
                    }
                    if (need_prob != 0u) {
                        if constexpr (TRACK_ENTROPY) {
                            dh16_online_msz_update(val, m_run, s_run, sz_run);
                        } else {
                            dh16_online_ms_update(val, m_run, s_run);
                        }
                    }
                }
            }
        }
    };

    auto update_row_stats = [&](uint32_t row, float acc) {
        update_row_lane0(row, wave32_sum_reduce(acc));
    };

    auto update_row_pair_stats = [&](uint32_t row0, float acc0, uint32_t row1, float acc1) {
        // Lockstep 5-stage butterfly reduction across both rows (bit-exact with 2x wave32_sum_reduce).
        auto swiz2 = [&]<uint32_t PAT>() {
            const float p0 = wave32_xor_f32<PAT>(acc0);
            const float p1 = wave32_xor_f32<PAT>(acc1);
            acc0 += p0;
            acc1 += p1;
        };
        swiz2.template operator()<0x041Fu>();
        swiz2.template operator()<0x081Fu>();
        swiz2.template operator()<0x101Fu>();
        swiz2.template operator()<0x201Fu>();
        swiz2.template operator()<0x401Fu>();
        update_row_lane0(row0, acc0);
        update_row_lane0(row1, acc1);
    };

    if constexpr (kUseFp16Dot2) {
        const uint32_t row_words = (D * kBpw) / 32u;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_bytes);
        const uint32_t num_rings = D >> 8;
        const uint32_t col8 = lane << 3;
        const Dh16RingPerm<kBpw> perm = dh16_make_ring_perm<kBpw>(lane);
        auto run_exl3_dot2 = [&]<bool ALIGNED8>() {
            uint32_t row = row_start;
            for (; row + row_stride < draft_vocab; row += 2u * row_stride) {
                const uint32_t row1 = row + row_stride;
                const uint32_t* wrow0 = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(row_words);
                const uint32_t* wrow1 = w_u32 + static_cast<size_t>(row1) * static_cast<size_t>(row_words);
                float acc0, acc1;
                dh16_dot_row_pair_exl3_ring256_dot2_w32<kBpw, ALIGNED8>(
                    wrow0, wrow1, h_lds, col8, num_rings, perm, acc0, acc1);
                update_row_pair_stats(row, acc0, row1, acc1);
            }
            if (row < draft_vocab) {
                const uint32_t* wrow = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(row_words);
                const float acc = dh16_dot_row_exl3_ring256_dot2_w32<kBpw, ALIGNED8>(
                    wrow, h_lds, col8, num_rings, perm);
                update_row_stats(row, acc);
            }
        };
        if constexpr (kBpw == 4u) {
            run_exl3_dot2.template operator()<true>();
        } else {
            if (exl3_align8) {
                run_exl3_dot2.template operator()<true>();
            } else {
                run_exl3_dot2.template operator()<false>();
            }
        }
    } else if constexpr (kIsExl3) {
        const uint32_t row_words = (D * kBpw) / 32u;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_bytes);
        if (d_ring256) {
            const uint32_t num_rings = D >> 8;
            const Dh16RingPerm<kBpw> perm = dh16_make_ring_perm<kBpw>(lane);
            auto run_exl3_ring = [&]<bool ALIGNED8>(auto h_load8) {
                uint32_t row = row_start;
                for (; row + row_stride < draft_vocab; row += 2u * row_stride) {
                    const uint32_t row1 = row + row_stride;
                    const uint32_t* wrow0 = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(row_words);
                    const uint32_t* wrow1 = w_u32 + static_cast<size_t>(row1) * static_cast<size_t>(row_words);
                    float acc0, acc1;
                    dh16_dot_row_pair_exl3_ring256_w32<kBpw, ALIGNED8>(
                        wrow0, wrow1, h_load8, num_rings, perm, acc0, acc1);
                    update_row_stats(row, acc0);
                    update_row_stats(row1, acc1);
                }
                if (row < draft_vocab) {
                    const uint32_t* wrow = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(row_words);
                    const float acc = dh16_dot_row_exl3_ring256_w32<kBpw, ALIGNED8>(
                        wrow, h_load8, num_rings, perm);
                    update_row_stats(row, acc);
                }
            };
            if (use_h_lds) {
                auto h_load8_lds = [&](uint32_t r, float4& h0, float4& h1) {
                    const uint32_t off = (r << 8) + (lane << 2);
                    h0 = *reinterpret_cast<const float4*>(h_lds + off);
                    h1 = *reinterpret_cast<const float4*>(h_lds + off + 128u);
                };
                if (kBpw == 4u || exl3_align8) {
                    run_exl3_ring.template operator()<true>(h_load8_lds);
                } else {
                    run_exl3_ring.template operator()<false>(h_load8_lds);
                }
            } else {
                auto h_load8_glb = [&](uint32_t r, float4& h0, float4& h1) {
                    const float* hp = h_global + (r << 8) + (lane << 3);
                    h0 = make_float4(hp[0], hp[1], hp[2], hp[3]);
                    h1 = make_float4(hp[4], hp[5], hp[6], hp[7]);
                };
                if (kBpw == 4u || exl3_align8) {
                    run_exl3_ring.template operator()<true>(h_load8_glb);
                } else {
                    run_exl3_ring.template operator()<false>(h_load8_glb);
                }
            }
        } else {
            auto run_generic = [&](auto h_get) {
                for (uint32_t row = row_start; row < draft_vocab; row += row_stride) {
                    const uint32_t* wrow = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(row_words);
                    float acc = 0.0f;
                    for (uint32_t d = lane; d < D; d += kWaveSize) {
                        const uint32_t st = dh16_read_ring_state16_generic<kBpw>(wrow, D, d);
                        acc = __fmaf_rn(decode_mul1_f32(st), h_get(d), acc);
                    }
                    update_row_stats(row, acc);
                }
            };
            if (use_h_lds) {
                run_generic([&](uint32_t d) -> float { return h_lds[d]; });
            } else {
                run_generic([&](uint32_t d) -> float { return h_global[d]; });
            }
        }
    } else if constexpr (FMT == WF::Bf16 || FMT == WF::Fp16) {
        auto run_f16 = [&](auto h_load8, auto h_get) {
            for (uint32_t row = row_start; row < draft_vocab; row += row_stride) {
                const uint16_t* wrow = reinterpret_cast<const uint16_t*>(w_bytes) +
                                       static_cast<size_t>(row) * static_cast<size_t>(D);
                float acc = 0.0f;
                if (align_vec8) {
                    const uint4* wv = reinterpret_cast<const uint4*>(wrow);
                    const uint32_t n_vec = D >> 3;
                    #pragma unroll 2
                    for (uint32_t i = lane; i < n_vec; i += kWaveSize) {
                        const uint4 packed = wv[i];
                        float4 h0, h1;
                        h_load8(i, h0, h1);
                        if constexpr (FMT == WF::Bf16) {
                            acc = __fmaf_rn(__builtin_bit_cast(float, (packed.x & 0xFFFFu) << 16), h0.x, acc);
                            acc = __fmaf_rn(__builtin_bit_cast(float, packed.x & 0xFFFF0000u),     h0.y, acc);
                            acc = __fmaf_rn(__builtin_bit_cast(float, (packed.y & 0xFFFFu) << 16), h0.z, acc);
                            acc = __fmaf_rn(__builtin_bit_cast(float, packed.y & 0xFFFF0000u),     h0.w, acc);
                            acc = __fmaf_rn(__builtin_bit_cast(float, (packed.z & 0xFFFFu) << 16), h1.x, acc);
                            acc = __fmaf_rn(__builtin_bit_cast(float, packed.z & 0xFFFF0000u),     h1.y, acc);
                            acc = __fmaf_rn(__builtin_bit_cast(float, (packed.w & 0xFFFFu) << 16), h1.z, acc);
                            acc = __fmaf_rn(__builtin_bit_cast(float, packed.w & 0xFFFF0000u),     h1.w, acc);
                        } else {
                            const float2 f01 = __half22float2(__builtin_bit_cast(__half2, packed.x));
                            const float2 f23 = __half22float2(__builtin_bit_cast(__half2, packed.y));
                            const float2 f45 = __half22float2(__builtin_bit_cast(__half2, packed.z));
                            const float2 f67 = __half22float2(__builtin_bit_cast(__half2, packed.w));
                            acc = __fmaf_rn(f01.x, h0.x, acc);
                            acc = __fmaf_rn(f01.y, h0.y, acc);
                            acc = __fmaf_rn(f23.x, h0.z, acc);
                            acc = __fmaf_rn(f23.y, h0.w, acc);
                            acc = __fmaf_rn(f45.x, h1.x, acc);
                            acc = __fmaf_rn(f45.y, h1.y, acc);
                            acc = __fmaf_rn(f67.x, h1.z, acc);
                            acc = __fmaf_rn(f67.y, h1.w, acc);
                        }
                    }
                } else {
                    for (uint32_t d = lane; d < D; d += kWaveSize) {
                        const float wv = (FMT == WF::Bf16) ? bf16_bits_to_f32_dev(wrow[d])
                                                           : f16_bits_to_f32_dev(wrow[d]);
                        acc = __fmaf_rn(wv, h_get(d), acc);
                    }
                }
                update_row_stats(row, acc);
            }
        };
        if (use_h_lds && d_ring256) {
            run_f16(
                [&](uint32_t i, float4& h0, float4& h1) {
                    const uint32_t r = i >> 5;
                    const uint32_t off = (r << 8) + (lane << 2);
                    h0 = *reinterpret_cast<const float4*>(h_lds + off);
                    h1 = *reinterpret_cast<const float4*>(h_lds + off + 128u);
                },
                [&](uint32_t d) -> float { return h_lds[dh16_h_swizzle_idx(d)]; });
        } else if (use_h_lds) {
            run_f16(
                [&](uint32_t i, float4& h0, float4& h1) {
                    const float* hp = h_lds + (i << 3);
                    h0 = make_float4(hp[0], hp[1], hp[2], hp[3]);
                    h1 = make_float4(hp[4], hp[5], hp[6], hp[7]);
                },
                [&](uint32_t d) -> float { return h_lds[d]; });
        } else {
            run_f16(
                [&](uint32_t i, float4& h0, float4& h1) {
                    const float* hp = h_global + (i << 3);
                    h0 = make_float4(hp[0], hp[1], hp[2], hp[3]);
                    h1 = make_float4(hp[4], hp[5], hp[6], hp[7]);
                },
                [&](uint32_t d) -> float { return h_global[d]; });
        }
    } else {
        auto decode_u8 = [&](uint8_t b) -> float {
            if constexpr (FMT == WF::Int8) {
                return static_cast<float>(static_cast<int8_t>(b));
            } else if constexpr (FMT == WF::Fp8E4M3) {
                return dh16_fp8_e4m3fn_to_f32_dev(b);
            } else {
                return dh16_fp8_e5m2_to_f32_dev(b);
            }
        };
        auto run_u8 = [&](auto h_get) {
            for (uint32_t row = row_start; row < draft_vocab; row += row_stride) {
                const uint8_t* wrow = w_bytes + static_cast<size_t>(row) * static_cast<size_t>(D);
                float acc = 0.0f;
                if (align_vec16) {
                    const uint4* wv = reinterpret_cast<const uint4*>(wrow);
                    const uint32_t n_vec = D >> 4;
                    #pragma unroll 2
                    for (uint32_t i = lane; i < n_vec; i += kWaveSize) {
                        const uint4 packed = wv[i];
                        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
                        const uint32_t base = i << 4;
                        #pragma unroll
                        for (uint32_t wi = 0u; wi < 4u; ++wi) {
                            const uint32_t w = words[wi];
                            acc = __fmaf_rn(decode_u8(static_cast<uint8_t>(w & 0xFFu)),         h_get(base + wi * 4u + 0u), acc);
                            acc = __fmaf_rn(decode_u8(static_cast<uint8_t>((w >> 8) & 0xFFu)),  h_get(base + wi * 4u + 1u), acc);
                            acc = __fmaf_rn(decode_u8(static_cast<uint8_t>((w >> 16) & 0xFFu)), h_get(base + wi * 4u + 2u), acc);
                            acc = __fmaf_rn(decode_u8(static_cast<uint8_t>((w >> 24) & 0xFFu)), h_get(base + wi * 4u + 3u), acc);
                        }
                    }
                } else {
                    for (uint32_t d = lane; d < D; d += kWaveSize) {
                        acc = __fmaf_rn(decode_u8(wrow[d]), h_get(d), acc);
                    }
                }
                update_row_stats(row, acc);
            }
        };
        if (use_h_lds) {
            run_u8([&](uint32_t d) -> float { return h_lds[d]; });
        } else {
            run_u8([&](uint32_t d) -> float { return h_global[d]; });
        }
    }

    if (lane == 0u) {
        if constexpr (DICE_MODE) {
            s_wscore[wave] = best_val;
            s_wmax[wave] = best_raw;
            s_wmrun[wave] = m_run;
            s_wmrun_gid[wave] = m_run_gid;
        } else {
            s_wmax[wave] = best_val;
            if constexpr (TRACK_TOP2) {
                s_wmax2[wave] = sec_val;
                s_wgid2[wave] = sec_gid;
            }
        }
        s_wgid[wave] = best_gid;
        s_wsum[wave] = (need_prob != 0u) ? s_run : 0.0f;
        if constexpr (TRACK_ENTROPY) {
            s_wsz[wave] = (need_prob != 0u) ? sz_run : 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        if constexpr (DICE_MODE) {
            float wg_sc = s_wscore[0];
            float wg_raw = s_wmax[0];
            uint32_t wg_g = s_wgid[0];
            float wg_m = s_wmrun[0];
            uint32_t wg_mg = s_wmrun_gid[0];
            float wg_s = (need_prob != 0u) ? s_wsum[0] : 0.0f;
            float wg_sz = (TRACK_ENTROPY && need_prob != 0u) ? s_wsz[0] : 0.0f;
            #pragma unroll
            for (uint32_t w = 1u; w < kDh16RowsPerWg; ++w) {
                const float osc = s_wscore[w];
                const uint32_t og = s_wgid[w];
                if (dh16_better(osc, og, wg_sc, wg_g)) {
                    wg_sc = osc;
                    wg_raw = s_wmax[w];
                    wg_g = og;
                }
                if (need_prob != 0u) {
                    if (dice_prob_mode != 0u && dh16_better(s_wmrun[w], s_wmrun_gid[w], wg_m, wg_mg)) {
                        wg_mg = s_wmrun_gid[w];
                    }
                    if constexpr (TRACK_ENTROPY) {
                        dh16_online_msz_merge(s_wmrun[w], s_wsum[w], s_wsz[w], wg_m, wg_s, wg_sz);
                    } else {
                        dh16_online_ms_merge(s_wmrun[w], s_wsum[w], wg_m, wg_s);
                    }
                } else if (dice_prob_mode != 0u) {
                    if (dh16_better(s_wmrun[w], s_wmrun_gid[w], wg_m, wg_mg)) {
                        wg_m = s_wmrun[w];
                        wg_mg = s_wmrun_gid[w];
                    }
                }
            }
            const uint32_t slot = m_idx * num_part_wgs + wg_x;
            g_dh16_part_score[slot] = wg_sc;
            g_dh16_part_max[slot] = wg_raw;
            g_dh16_part_gid[slot] = wg_g;
            if (need_prob != 0u || dice_prob_mode != 0u) {
                g_dh16_part_mrun[slot] = wg_m;
                if (dice_prob_mode != 0u) {
                    g_dh16_part_mrun_gid[slot] = wg_mg;
                }
                if (need_prob != 0u) {
                    g_dh16_part_sum[slot] = wg_s;
                    if constexpr (TRACK_ENTROPY) {
                        g_dh16_part_sz[slot] = wg_sz;
                    }
                }
            }
        } else {
            float wg_v = s_wmax[0];
            uint32_t wg_g = s_wgid[0];
            float wg_v2 = TRACK_TOP2 ? s_wmax2[0] : -INFINITY;
            uint32_t wg_g2 = TRACK_TOP2 ? s_wgid2[0] : kDh16InvalidGid;
            float wg_m = (wg_g != kDh16InvalidGid) ? wg_v : -INFINITY;
            float wg_s = (need_prob != 0u) ? s_wsum[0] : 0.0f;
            float wg_sz = (TRACK_ENTROPY && need_prob != 0u) ? s_wsz[0] : 0.0f;
            #pragma unroll
            for (uint32_t w = 1u; w < kDh16RowsPerWg; ++w) {
                const float ov = s_wmax[w];
                const uint32_t og = s_wgid[w];
                if constexpr (TRACK_TOP2) {
                    dh16_top2_push(ov, og, wg_v, wg_g, wg_v2, wg_g2);
                    dh16_top2_push(s_wmax2[w], s_wgid2[w], wg_v, wg_g, wg_v2, wg_g2);
                } else {
                    if (dh16_better(ov, og, wg_v, wg_g)) {
                        wg_v = ov;
                        wg_g = og;
                    }
                }
                if (need_prob != 0u) {
                    const float om = (og != kDh16InvalidGid) ? ov : -INFINITY;
                    if constexpr (TRACK_ENTROPY) {
                        dh16_online_msz_merge(om, s_wsum[w], s_wsz[w], wg_m, wg_s, wg_sz);
                    } else {
                        dh16_online_ms_merge(om, s_wsum[w], wg_m, wg_s);
                    }
                }
            }
            const uint32_t slot = m_idx * num_part_wgs + wg_x;
            g_dh16_part_max[slot] = wg_v;
            g_dh16_part_gid[slot] = wg_g;
            if constexpr (TRACK_TOP2) {
                g_dh16_part_max2[wg_x] = wg_v2;
                g_dh16_part_gid2[wg_x] = wg_g2;
            }
            if (need_prob != 0u) {
                g_dh16_part_sum[slot] = wg_s;
                if constexpr (TRACK_ENTROPY) {
                    g_dh16_part_sz[slot] = wg_sz;
                }
            }
        }
    }
}

template <draft_head_16k::WeightFormat FMT, bool DICE_MODE = false, bool FP16_DOT2 = false, bool TRACK_TOP2 = false>
__global__ void __launch_bounds__(kDh16ThreadsPerWg, 4)
draft_head_16k_stage1_kernel(
    const void* __restrict__ d_weights,
    const float* __restrict__ d_row_scale,
    const uint32_t* __restrict__ d_local_to_global,
    const float* __restrict__ d_h_in,
    uint32_t D,
    uint32_t draft_vocab,
    uint32_t need_prob,
    uint32_t num_part_wgs,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const uint64_t* __restrict__ d_dice_row_seeds = nullptr,
    float dice_inv_temp = 0.0f,
    int dice_pos_offset = 0,
    const float* __restrict__ d_dice_inv_temps = nullptr,
    const int32_t* __restrict__ d_dice_pos_offsets = nullptr,
    const float* __restrict__ d_logit_delta = nullptr,
    uint32_t dice_prob_mode = 0u,
    const uint16_t* __restrict__ d_nowait_local_ids = nullptr,
    const int32_t* __restrict__ d_nowait_count = nullptr,
    const float* __restrict__ d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u)
{
    if (dh16_early_stopped(d_early_stop)) return;
    dh16_stage1_body_impl<FMT, DICE_MODE, FP16_DOT2, TRACK_TOP2>(
        d_weights, d_row_scale, d_local_to_global, d_h_in,
        D, draft_vocab, need_prob, num_part_wgs,
        mask_reserved_992_995, banned_tok, banned_tok2,
        d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
        d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, dice_prob_mode,
        d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
}

// Exact device mirror of nemochonk_kernels.cuh::turbo_v3_gate_step_decision (0-ULP parity).
__device__ __forceinline__ int dh16_turbo_v3_gate_step_decision(
    int step_d, int k_steps, float prob, float& cum_prob, int32_t& n_emit,
    bool bellman_mode, float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0) noexcept
{
    cum_prob *= prob;
    if (!bellman_mode) {
        if (spec_min > 0.0f) {
            if (step_d == 0) {
                if (!spec_always_d0 && prob < spec_min) {
                    n_emit = 0;
                    return -1;
                }
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps || prob < spec_chain1) return 0;
            } else if (step_d < 3) {
                if (prob < spec_chain2) return 0;
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps) return 0;
                if (step_d == 1) {
                    if (prob < spec_chain1) return 0;
                } else {
                    if (prob < 0.78f || cum_prob < 0.48f) return 0;
                }
            } else {
                if (prob < 0.65f) return 0;
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps) return 0;
                const float next_p_min = (step_d == 3) ? 0.82f : 0.85f;
                const float next_c_min = (step_d == 3) ? 0.42f : 0.36f;
                if (prob < next_p_min || cum_prob < next_c_min) return 0;
            }
        } else {
            n_emit = step_d + 1;
            if (step_d + 1 >= k_steps) return 0;
        }
        return 1;
    }
    if (!(spec_always_d0 && step_d == 0) && cum_prob < gate_a) return 0;
    n_emit = step_d + 1;
    const float tau_b = gate_b0 + 0.03f * static_cast<float>(step_d);
    if (step_d + 1 >= k_steps || cum_prob < tau_b) return 0;
    return 1;
}

__device__ __forceinline__ void dh16_turbo_v3_gate_lane0(
    float prob,
    int32_t* d_ctrl_stop,
    int32_t* d_ctrl_n_emit,
    int32_t* d_ctrl_steps_run,
    float* d_ctrl_cum_prob,
    int step_d, int k_steps, bool bellman_mode,
    float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0) noexcept
{
    if (d_ctrl_stop == nullptr || step_d < 0 || step_d >= 6) return;
    const int already_stopped = __scoped_atomic_load_n(
        d_ctrl_stop, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    if (already_stopped != 0) return;
    *d_ctrl_steps_run += 1;
    float cum_prob = *d_ctrl_cum_prob;
    int32_t n_emit = *d_ctrl_n_emit;
    const int rc = dh16_turbo_v3_gate_step_decision(
        step_d, k_steps, prob, cum_prob, n_emit,
        bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0);
    *d_ctrl_cum_prob = cum_prob;
    *d_ctrl_n_emit = n_emit;
    if (rc <= 0) {
        __scoped_atomic_store_n(d_ctrl_stop, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <bool DICE_MODE, bool TRACK_ENTROPY = false>
__device__ __forceinline__ float dh16_stage2_m1_reduce_and_store(
    uint32_t num_part_wgs,
    uint32_t need_prob,
    int32_t* __restrict__ d_argmax_global_out,
    float* __restrict__ d_prob_out,
    const float* __restrict__ d_dice_inv_temps,
    float dice_inv_temp,
    const float* __restrict__ d_dice_min_p_logs,
    float dice_min_p_log,
    uint32_t dice_prob_mode,
    float* __restrict__ d_entropy_out = nullptr) noexcept
{
    const uint32_t lane = threadIdx.x;
    float out_prob = 0.0f;
    if constexpr (!DICE_MODE) {
        (void)d_dice_inv_temps; (void)dice_inv_temp; (void)d_dice_min_p_logs; (void)dice_min_p_log; (void)dice_prob_mode;
        float best_v = -INFINITY;
        uint32_t best_g = kDh16InvalidGid;
        float m_run = -INFINITY;
        float s_run = 0.0f;
        float sz_run = 0.0f;
        for (uint32_t i = lane; i < num_part_wgs; i += kWaveSize) {
            const float pv = g_dh16_part_max[i];
            const uint32_t pg = g_dh16_part_gid[i];
            if (dh16_better(pv, pg, best_v, best_g)) { best_v = pv; best_g = pg; }
            if (need_prob != 0u) {
                const float ps = g_dh16_part_sum[i];
                const float pm = (pg != kDh16InvalidGid && isfinite(pv)) ? pv : (pv == INFINITY ? INFINITY : -INFINITY);
                if constexpr (TRACK_ENTROPY) {
                    dh16_online_msz_merge(pm, ps, g_dh16_part_sz[i], m_run, s_run, sz_run);
                } else {
                    dh16_online_ms_merge(pm, ps, m_run, s_run);
                }
            }
        }
        auto xor_step = [&]<uint32_t PAT>() {
            const float ov = wave32_xor_f32<PAT>(best_v);
            const uint32_t og = wave32_xor_u32<PAT>(best_g);
            if (dh16_better(ov, og, best_v, best_g)) { best_v = ov; best_g = og; }
            if (need_prob != 0u) {
                const float om = wave32_xor_f32<PAT>(m_run);
                const float os = wave32_xor_f32<PAT>(s_run);
                if constexpr (TRACK_ENTROPY) {
                    const float osz = wave32_xor_f32<PAT>(sz_run);
                    dh16_online_msz_merge(om, os, osz, m_run, s_run, sz_run);
                } else {
                    dh16_online_ms_merge(om, os, m_run, s_run);
                }
            }
        };
        xor_step.template operator()<0x041Fu>();
        xor_step.template operator()<0x081Fu>();
        xor_step.template operator()<0x101Fu>();
        xor_step.template operator()<0x201Fu>();
        xor_step.template operator()<0x401Fu>();
        if (lane == 0u) {
            d_argmax_global_out[0] = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
            if (d_prob_out != nullptr && need_prob != 0u) {
                if (best_g != kDh16InvalidGid && isfinite(best_v) && isfinite(m_run) && s_run > 0.0f) {
                    out_prob = expf(best_v - m_run) / s_run;
                    if (out_prob > 1.0f) out_prob = 1.0f;
                    if (out_prob < 0.0f) out_prob = 0.0f;
                }
                d_prob_out[0] = out_prob;
            }
            if constexpr (TRACK_ENTROPY) {
                if (d_entropy_out != nullptr && need_prob != 0u) {
                    float h = 0.0f;
                    if (isfinite(m_run) && isfinite(s_run) && s_run > 0.0f && isfinite(sz_run)) {
                        h = logf(s_run) - (sz_run / s_run);
                        if (!isfinite(h) || h < 0.0f) h = 0.0f;
                        if (h > 12.0f) h = 12.0f;
                    }
                    d_entropy_out[0] = h;
                }
            }
        }
        return out_prob;
    } else {
        const float dice_inv_t_m = (d_dice_inv_temps != nullptr) ? d_dice_inv_temps[0] : dice_inv_temp;
        const float min_p_log_m = (d_dice_min_p_logs != nullptr) ? d_dice_min_p_logs[0] : dice_min_p_log;
        float best_sc = -INFINITY;
        float best_raw = -INFINITY;
        uint32_t best_g = kDh16InvalidGid;
        float m_run = -INFINITY;
        uint32_t m_run_gid = kDh16InvalidGid;
        float s_run = 0.0f;
        float sz_run = 0.0f;
        for (uint32_t i = lane; i < num_part_wgs; i += kWaveSize) {
            const float psc = g_dh16_part_score[i];
            const float praw = g_dh16_part_max[i];
            const uint32_t pg = g_dh16_part_gid[i];
            if (dh16_better(psc, pg, best_sc, best_g)) { best_sc = psc; best_raw = praw; best_g = pg; }
            if (need_prob != 0u || dice_prob_mode != 0u) {
                const float pm = g_dh16_part_mrun[i];
                if (dice_prob_mode != 0u) {
                    const uint32_t pmg = g_dh16_part_mrun_gid[i];
                    if (dh16_better(pm, pmg, m_run, m_run_gid)) {
                        if (need_prob == 0u) m_run = pm;
                        m_run_gid = pmg;
                    }
                }
                if (need_prob != 0u) {
                    if constexpr (TRACK_ENTROPY) {
                        dh16_online_msz_merge(pm, g_dh16_part_sum[i], g_dh16_part_sz[i], m_run, s_run, sz_run);
                    } else {
                        dh16_online_ms_merge(pm, g_dh16_part_sum[i], m_run, s_run);
                    }
                }
            }
        }
        auto xor_step = [&]<uint32_t PAT>() {
            const float osc = wave32_xor_f32<PAT>(best_sc);
            const float oraw = wave32_xor_f32<PAT>(best_raw);
            const uint32_t og = wave32_xor_u32<PAT>(best_g);
            if (dh16_better(osc, og, best_sc, best_g)) { best_sc = osc; best_raw = oraw; best_g = og; }
            if (need_prob != 0u || dice_prob_mode != 0u) {
                const float om = wave32_xor_f32<PAT>(m_run);
                if (dice_prob_mode != 0u) {
                    const uint32_t omg = wave32_xor_u32<PAT>(m_run_gid);
                    if (dh16_better(om, omg, m_run, m_run_gid)) {
                        if (need_prob == 0u) m_run = om;
                        m_run_gid = omg;
                    }
                }
                if (need_prob != 0u) {
                    const float os = wave32_xor_f32<PAT>(s_run);
                    if constexpr (TRACK_ENTROPY) {
                        const float osz = wave32_xor_f32<PAT>(sz_run);
                        dh16_online_msz_merge(om, os, osz, m_run, s_run, sz_run);
                    } else {
                        dh16_online_ms_merge(om, os, m_run, s_run);
                    }
                }
            }
        };
        xor_step.template operator()<0x041Fu>();
        xor_step.template operator()<0x081Fu>();
        xor_step.template operator()<0x101Fu>();
        xor_step.template operator()<0x201Fu>();
        xor_step.template operator()<0x401Fu>();
        const bool min_p_active =
            (dice_prob_mode != 0u) && (dice_inv_t_m > 0.0f) &&
            isfinite(min_p_log_m) && (min_p_log_m > -1e30f) && isfinite(m_run);
        if (min_p_active && best_g != kDh16InvalidGid && best_raw < (m_run + min_p_log_m)) {
            const float cutoff = m_run + min_p_log_m;
            float f_sc = -INFINITY, f_raw = -INFINITY;
            uint32_t f_g = kDh16InvalidGid;
            for (uint32_t i = lane; i < num_part_wgs; i += kWaveSize) {
                const float praw = g_dh16_part_max[i];
                const uint32_t pg = g_dh16_part_gid[i];
                if (pg != kDh16InvalidGid && praw >= cutoff) {
                    const float psc = g_dh16_part_score[i];
                    if (dh16_better(psc, pg, f_sc, f_g)) { f_sc = psc; f_raw = praw; f_g = pg; }
                }
            }
            auto xor_filt = [&]<uint32_t PAT>() {
                const float osc = wave32_xor_f32<PAT>(f_sc);
                const float oraw = wave32_xor_f32<PAT>(f_raw);
                const uint32_t og = wave32_xor_u32<PAT>(f_g);
                if (dh16_better(osc, og, f_sc, f_g)) { f_sc = osc; f_raw = oraw; f_g = og; }
            };
            xor_filt.template operator()<0x041Fu>();
            xor_filt.template operator()<0x081Fu>();
            xor_filt.template operator()<0x101Fu>();
            xor_filt.template operator()<0x201Fu>();
            xor_filt.template operator()<0x401Fu>();
            if (f_g != kDh16InvalidGid) { best_sc = f_sc; best_raw = f_raw; best_g = f_g; }
            else if (m_run_gid != kDh16InvalidGid) { best_raw = m_run; best_g = m_run_gid; }
        }
        if (lane == 0u) {
            d_argmax_global_out[0] = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
            if (d_prob_out != nullptr && need_prob != 0u) {
                if (best_g != kDh16InvalidGid && isfinite(best_raw) && isfinite(m_run) && s_run > 0.0f) {
                    out_prob = (dice_prob_mode != 0u) ? (1.0f / s_run) : (expf(best_raw - m_run) / s_run);
                    if (out_prob > 1.0f) out_prob = 1.0f;
                    if (out_prob < 0.0f) out_prob = 0.0f;
                }
                d_prob_out[0] = out_prob;
            }
            if constexpr (TRACK_ENTROPY) {
                if (d_entropy_out != nullptr && need_prob != 0u) {
                    float h = 0.0f;
                    if (isfinite(m_run) && isfinite(s_run) && s_run > 0.0f && isfinite(sz_run)) {
                        h = logf(s_run) - (sz_run / s_run);
                        if (!isfinite(h) || h < 0.0f) h = 0.0f;
                        if (h > 12.0f) h = 12.0f;
                    }
                    d_entropy_out[0] = h;
                }
            }
        }
        return out_prob;
    }
}

// Wave-83 Track 5 (NEFON_MTP_GRAPH_OPT=1): single-launch M=1 DH16 stage1 + stage2 + optional TurboChip v3 gate.
// Eliminates 2 launches & 2 AQL barriers per MTP step (-6 per K=3 chain), 0 B extra VRAM, 0-ULP parity.
template <draft_head_16k::WeightFormat FMT, bool DICE_MODE = false, bool FP16_DOT2 = false, bool TRACK_ENTROPY = false>
__global__ void __launch_bounds__(kDh16ThreadsPerWg, 4)
draft_head_16k_m1_fused_stage12_kernel(
    const void* __restrict__ d_weights,
    const float* __restrict__ d_row_scale,
    const uint32_t* __restrict__ d_local_to_global,
    const float* __restrict__ d_h_in,
    uint32_t D,
    uint32_t draft_vocab,
    uint32_t need_prob,
    uint32_t num_part_wgs,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const uint64_t* __restrict__ d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    const float* __restrict__ d_dice_inv_temps,
    const int32_t* __restrict__ d_dice_pos_offsets,
    const float* __restrict__ d_logit_delta,
    const float* __restrict__ d_dice_min_p_logs,
    float dice_min_p_log,
    uint32_t dice_prob_mode,
    int32_t* __restrict__ d_argmax_global_out,
    float* __restrict__ d_prob_out,
    int32_t* d_ctrl_stop,
    int32_t* d_ctrl_n_emit,
    int32_t* d_ctrl_steps_run,
    float* d_ctrl_cum_prob,
    int step_d, int k_steps, bool bellman_mode,
    float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0,
    const uint16_t* __restrict__ d_nowait_local_ids = nullptr,
    const int32_t* __restrict__ d_nowait_count = nullptr,
    const float* __restrict__ d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u,
    float* __restrict__ d_entropy_out = nullptr)
{
    if (num_part_wgs == 0u || dh16_early_stopped(d_early_stop)) return;
    dh16_stage1_body_impl<FMT, DICE_MODE, FP16_DOT2, false, TRACK_ENTROPY>(
        d_weights, d_row_scale, d_local_to_global, d_h_in,
        D, draft_vocab, need_prob, num_part_wgs,
        mask_reserved_992_995, banned_tok, banned_tok2,
        d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
        d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, dice_prob_mode,
        d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
    __shared__ uint32_t s_dh16_last;
    if (threadIdx.x == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(
            &g_dh16_arrivals, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev + 1u == num_part_wgs) {
            __scoped_atomic_store_n(&g_dh16_arrivals, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            s_dh16_last = 1u;
        } else {
            s_dh16_last = 0u;
        }
    }
    __syncthreads();
    if (s_dh16_last == 0u || threadIdx.x >= kWaveSize) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    const float prob = dh16_stage2_m1_reduce_and_store<DICE_MODE, TRACK_ENTROPY>(
        num_part_wgs, need_prob, d_argmax_global_out, d_prob_out,
        d_dice_inv_temps, dice_inv_temp, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode,
        d_entropy_out);
    if (threadIdx.x == 0u && d_ctrl_stop != nullptr) {
        dh16_turbo_v3_gate_lane0(
            prob, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob,
            step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2,
            gate_a, gate_b0, spec_always_d0);
    }
}

// ============================================================================
// Kernel 5A-Multi: draft_head_16k_stage1_multi_kernel<FMT, BM> (M = 2..32)
//   Grid:  (num_part_wgs, ceil(chunk_M / BM), 1)
//   Block: (256, 1, 1)   -> 8 Wave32s / WG = 3,072 waves @ 384 WGs
//   Reads & decodes W_draft ONCE for all BM tokens in the batch (4x-8x less L3 BW
//   & EXL3 trellis decode!). Keeps per-wave best_val/gid/m_run/s_run in LDS (0 VGPRs)
//   so BM=4 and BM=8 stay strictly <= 96 VGPRs (16 waves/SIMD = 100% occ, 0/0 spills).
//   Runs the exact same per-token FMA chain in identical order -> 0-ULP parity!
// ============================================================================
template <draft_head_16k::WeightFormat FMT, uint32_t BM, bool DICE_MODE = false, bool DICE_FIX_MODE = false>
__global__ void __launch_bounds__(kDh16ThreadsPerWg, 4)
draft_head_16k_stage1_multi_kernel(
    const void* __restrict__ d_weights,
    const float* __restrict__ d_row_scale,
    const uint32_t* __restrict__ d_local_to_global,
    const float* __restrict__ d_h_in,
    uint32_t chunk_m,
    uint32_t D,
    uint32_t draft_vocab,
    uint32_t need_prob,
    uint32_t num_part_wgs,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const uint64_t* __restrict__ d_dice_row_seeds = nullptr,
    float dice_inv_temp = 0.0f,
    int dice_pos_offset = 0,
    const float* __restrict__ d_dice_inv_temps = nullptr,
    const int32_t* __restrict__ d_dice_pos_offsets = nullptr,
    int dice_row_seed_stride = 1,
    const float* __restrict__ d_logit_delta = nullptr,
    uint32_t logit_delta_cols = 0u,
    const uint16_t* __restrict__ d_nowait_local_ids = nullptr,
    const int32_t* __restrict__ d_nowait_count = nullptr,
    const float* __restrict__ d_nowait_strength = nullptr)
{
    constexpr bool kDiceFix = DICE_MODE && DICE_FIX_MODE;
    if (dh16_early_stopped(d_early_stop)) return;
    const uint32_t eff_delta_cols = (logit_delta_cols > 0u) ? logit_delta_cols : draft_vocab;
    using WF = draft_head_16k::WeightFormat;
    constexpr bool kIsExl3 = (FMT == WF::Exl3_6b || FMT == WF::Exl3_5b || FMT == WF::Exl3_4b);
    constexpr uint32_t kBpw =
        (FMT == WF::Exl3_6b) ? 6u :
        (FMT == WF::Exl3_5b) ? 5u :
        (FMT == WF::Exl3_4b) ? 4u : 0u;
    constexpr bool kHasScale = (FMT != WF::Bf16 && FMT != WF::Fp16);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t wg_x = blockIdx.x;
    const uint32_t m_base = blockIdx.y * BM;
    const uint32_t uM = (chunk_m - m_base < BM) ? (chunk_m - m_base) : BM;

    // Only 1-2 KiB LDS for BM=8 (leaves >58 KiB free with s_nw_mask -> never LDS-limited!).
    // Holds per-wave running argmax/online-softmax so those states consume 0 VGPRs.
    __shared__ float s_wmax[BM][kDh16RowsPerWg];
    __shared__ uint32_t s_wgid[BM][kDh16RowsPerWg];
    __shared__ float s_wmrun[BM][kDh16RowsPerWg];
    __shared__ float s_wsum[BM][kDh16RowsPerWg];
    __shared__ float s_wscore[DICE_MODE ? BM : 1u][DICE_MODE ? kDh16RowsPerWg : 1u];
    __shared__ uint32_t s_wmrun_gid[kDiceFix ? BM : 1u][kDiceFix ? kDh16RowsPerWg : 1u];
    __shared__ uint64_t s_dice_seed[DICE_MODE ? BM : 1u];
    __shared__ float s_dice_invt[DICE_MODE ? BM : 1u];
    __shared__ int32_t s_dice_mhash[DICE_MODE ? BM : 1u];
    __shared__ const float* s_delta_batch[DICE_MODE ? 1u : 1u];
    __shared__ uint32_t s_delta_stride[DICE_MODE ? 1u : 1u];
    constexpr uint32_t kDh16NowaitMaxIds = 128u;
    constexpr uint32_t kDh16NowaitBitsetRows = 24576u; // 768 u32 = exact 3 * 256 clear (covers DH20K)
    constexpr uint32_t kDh16NowaitBitsetWords = kDh16NowaitBitsetRows >> 5;
    __shared__ uint32_t s_nw_mask[kDh16NowaitBitsetWords];
    __shared__ float s_nw_strength;

    {
        const bool nw_ptrs =
            (d_nowait_local_ids != nullptr) &&
            (d_nowait_count != nullptr) &&
            (d_nowait_strength != nullptr) &&
            (draft_vocab <= kDh16NowaitBitsetRows);
        const float nw_st_raw = nw_ptrs ? d_nowait_strength[0] : 0.0f;
        const int32_t nw_cnt_raw = (nw_ptrs && nw_st_raw != 0.0f) ? d_nowait_count[0] : 0;
        const uint32_t nw_cnt = (nw_cnt_raw > 0)
            ? ((static_cast<uint32_t>(nw_cnt_raw) < kDh16NowaitMaxIds)
                   ? static_cast<uint32_t>(nw_cnt_raw)
                   : kDh16NowaitMaxIds)
            : 0u;
        const bool nw_active = (nw_st_raw != 0.0f) && (nw_cnt > 0u);
        if (tid == 0u) {
            s_nw_strength = nw_active ? nw_st_raw : 0.0f;
        }
        if (nw_active) {
            for (uint32_t w = tid; w < kDh16NowaitBitsetWords; w += kDh16ThreadsPerWg) {
                s_nw_mask[w] = 0u;
            }
            __syncthreads();
            if (tid < nw_cnt) {
                const uint32_t li = d_nowait_local_ids[tid];
                if (li < kDh16NowaitBitsetRows) {
                    atomicOr(&s_nw_mask[li >> 5], 1u << (li & 31u));
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < BM; ++m) {
            s_wmax[m][wave] = -INFINITY;
            s_wgid[m][wave] = kDh16InvalidGid;
            s_wmrun[m][wave] = -INFINITY;
            s_wsum[m][wave] = 0.0f;
            if constexpr (DICE_MODE) {
                s_wscore[m][wave] = -INFINITY;
            }
            if constexpr (kDiceFix) {
                s_wmrun_gid[m][wave] = kDh16InvalidGid;
            }
        }
    }
    if (tid == 0u) {
        s_delta_batch[0] = (d_logit_delta != nullptr)
            ? (d_logit_delta + static_cast<size_t>(m_base) * static_cast<size_t>(eff_delta_cols))
            : nullptr;
        s_delta_stride[0] = eff_delta_cols;
    }
    if constexpr (DICE_MODE) {
        if (tid < uM) {
            const uint32_t mg = m_base + tid;
            s_dice_seed[tid] = (d_dice_row_seeds != nullptr)
                ? d_dice_row_seeds[static_cast<size_t>(mg) * static_cast<size_t>(dice_row_seed_stride)]
                : 0ULL;
            s_dice_invt[tid] = (d_dice_inv_temps != nullptr) ? d_dice_inv_temps[mg] : dice_inv_temp;
            s_dice_mhash[tid] = (d_dice_pos_offsets != nullptr)
                ? d_dice_pos_offsets[mg]
                : (static_cast<int32_t>(mg) + dice_pos_offset);
        }
    }
    __syncthreads();

    const uint32_t row_start = wg_x * kDh16RowsPerWg + wave;
    const uint32_t row_stride = num_part_wgs * kDh16RowsPerWg;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(d_weights);
    const float* h_batch = d_h_in + static_cast<size_t>(m_base) * static_cast<size_t>(D);
    const bool align_vec16 = ((reinterpret_cast<uintptr_t>(w_bytes) & 15u) == 0u) &&
                             ((D & 15u) == 0u);
    const bool align_vec8 = ((reinterpret_cast<uintptr_t>(w_bytes) & 15u) == 0u) &&
                            ((D & 7u) == 0u);
    const bool exl3_align8 = ((reinterpret_cast<uintptr_t>(w_bytes) & 7u) == 0u);
    const bool d_ring256 = ((D & 255u) == 0u);

    auto commit_row = [&](uint32_t row, float acc[BM]) {
        uint32_t gid = kDh16InvalidGid;
        float sc = 1.0f;
        bool masked = true;
        if (lane == 0u) {
            gid = d_local_to_global[row];
            masked =
                (mask_reserved_992_995 != 0u && gid >= 992u && gid <= 995u) ||
                (banned_tok >= 0 && gid == static_cast<uint32_t>(banned_tok)) ||
                (banned_tok2 >= 0 && gid == static_cast<uint32_t>(banned_tok2));
            if (!masked && kHasScale) {
                sc = d_row_scale[row];
            }
        }
        const float* delta_row = nullptr;
        uint32_t delta_stride = 0u;
        float nw_bias = 0.0f;
        if (lane == 0u && !masked) {
            const float* db = s_delta_batch[0];
            const uint32_t ds = s_delta_stride[0];
            if (db != nullptr && row < ds) {
                delta_row = db + row;
                delta_stride = ds;
            }
            const float nw_st = s_nw_strength;
            if (nw_st != 0.0f && row < kDh16NowaitBitsetRows &&
                ((s_nw_mask[row >> 5] & (1u << (row & 31u))) != 0u)) {
                nw_bias = nw_st;
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < BM; ++m) {
            if (m < uM) {
                const float sm = wave32_sum_reduce(acc[m]);
                if (lane == 0u && !masked) {
                    float val = kHasScale ? (sm * sc) : sm;
                    if (delta_row != nullptr) {
                        val += delta_row[static_cast<size_t>(m) * static_cast<size_t>(delta_stride)];
                    }
                    val += nw_bias;
                    if constexpr (DICE_MODE) {
                        const float inv_t = s_dice_invt[m];
                        const float scaled_val = (inv_t > 0.0f) ? (val * inv_t) : val;
                        const float pval = kDiceFix ? scaled_val : val;
                        const float score = (inv_t > 0.0f)
                            ? (scaled_val + dh16_sampler_hash_gumbel(s_dice_seed[m], s_dice_mhash[m], gid))
                            : val;
                        const float bs = s_wscore[m][wave];
                        const uint32_t bg = s_wgid[m][wave];
                        if (dh16_better(score, gid, bs, bg)) {
                            s_wscore[m][wave] = score;
                            s_wmax[m][wave] = pval;
                            s_wgid[m][wave] = gid;
                        }
                        if (need_prob != 0u) {
                            float mr = s_wmrun[m][wave];
                            float sr = s_wsum[m][wave];
                            if constexpr (kDiceFix) {
                                uint32_t mgid = s_wmrun_gid[m][wave];
                                if (dh16_better(pval, gid, mr, mgid)) {
                                    s_wmrun_gid[m][wave] = gid;
                                }
                            }
                            dh16_online_ms_update(pval, mr, sr);
                            s_wmrun[m][wave] = mr;
                            s_wsum[m][wave] = sr;
                        } else if constexpr (kDiceFix) {
                            float mr = s_wmrun[m][wave];
                            uint32_t mgid = s_wmrun_gid[m][wave];
                            if (dh16_better(pval, gid, mr, mgid)) {
                                s_wmrun[m][wave] = pval;
                                s_wmrun_gid[m][wave] = gid;
                            }
                        }
                    } else {
                        const float bv = s_wmax[m][wave];
                        const uint32_t bg = s_wgid[m][wave];
                        if (dh16_better(val, gid, bv, bg)) {
                            s_wmax[m][wave] = val;
                            s_wgid[m][wave] = gid;
                        }
                        if (need_prob != 0u) {
                            float mr = s_wmrun[m][wave];
                            float sr = s_wsum[m][wave];
                            dh16_online_ms_update(val, mr, sr);
                            s_wmrun[m][wave] = mr;
                            s_wsum[m][wave] = sr;
                        }
                    }
                }
            }
        }
    };

    if constexpr (kIsExl3) {
        constexpr uint32_t kWprWords = (kLmHeadWeightsPerRing * kBpw) / 32u;
        const uint32_t row_words = (D * kBpw) / 32u;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_bytes);
        if (d_ring256) {
            const uint32_t num_rings = D >> 8;
            const Dh16RingPerm<kBpw> perm = dh16_make_ring_perm<kBpw>(lane);
            auto run_multi_ring = [&]<bool ALIGNED8>() {
                for (uint32_t row = row_start; row < draft_vocab; row += row_stride) {
                    const uint32_t* wrow = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(row_words);
                    float acc[BM];
                    #pragma unroll
                    for (uint32_t m = 0u; m < BM; ++m) acc[m] = 0.0f;

                    auto consume_multi = [&](uint2 p, uint32_t r) {
                        uint32_t s[8];
                        dh16_extract_ring_states<kBpw>(p, perm, s);
                        const float2 w01 = dh16_decode_mul1_pair_f32(s[0], s[1]);
                        const float2 w23 = dh16_decode_mul1_pair_f32(s[2], s[3]);
                        const float2 w45 = dh16_decode_mul1_pair_f32(s[4], s[5]);
                        const float2 w67 = dh16_decode_mul1_pair_f32(s[6], s[7]);
                        const uint32_t h_off = (r << 8) + (lane << 3);
                        #pragma unroll
                        for (uint32_t m = 0u; m < BM; ++m) {
                            if (m < uM) {
                                const float* hm = h_batch + static_cast<size_t>(m) * static_cast<size_t>(D) + h_off;
                                float a = acc[m];
                                a = __fmaf_rn(w01.x, hm[0], a);
                                a = __fmaf_rn(w01.y, hm[1], a);
                                a = __fmaf_rn(w23.x, hm[2], a);
                                a = __fmaf_rn(w23.y, hm[3], a);
                                a = __fmaf_rn(w45.x, hm[4], a);
                                a = __fmaf_rn(w45.y, hm[5], a);
                                a = __fmaf_rn(w67.x, hm[6], a);
                                a = __fmaf_rn(w67.y, hm[7], a);
                                acc[m] = a;
                            }
                        }
                    };

                    const uint32_t* rp = wrow;
                    if (num_rings >= 2u) {
                        uint2 a = dh16_load_ring_u2<kBpw, ALIGNED8>(rp, perm.load_lane);
                        rp += kWprWords;
                        uint32_t r = 0u;
                        #pragma clang loop unroll(disable)
                        for (; r + 2u < num_rings; r += 2u) {
                            const uint2 b = dh16_load_ring_u2<kBpw, ALIGNED8>(rp, perm.load_lane);
                            rp += kWprWords;
                            consume_multi(a, r);
                            a = dh16_load_ring_u2<kBpw, ALIGNED8>(rp, perm.load_lane);
                            rp += kWprWords;
                            consume_multi(b, r + 1u);
                        }
                        if (r + 1u < num_rings) {
                            const uint2 b = dh16_load_ring_u2<kBpw, ALIGNED8>(rp, perm.load_lane);
                            consume_multi(a, r);
                            consume_multi(b, r + 1u);
                        } else {
                            consume_multi(a, r);
                        }
                    } else if (num_rings == 1u) {
                        const uint2 pt = dh16_load_ring_u2<kBpw, ALIGNED8>(rp, perm.load_lane);
                        consume_multi(pt, 0u);
                    }
                    commit_row(row, acc);
                }
            };
            if (kBpw == 4u || exl3_align8) {
                run_multi_ring.template operator()<true>();
            } else {
                run_multi_ring.template operator()<false>();
            }
        } else {
            for (uint32_t row = row_start; row < draft_vocab; row += row_stride) {
                const uint32_t* wrow = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(row_words);
                float acc[BM];
                #pragma unroll
                for (uint32_t m = 0u; m < BM; ++m) acc[m] = 0.0f;
                for (uint32_t d = lane; d < D; d += kWaveSize) {
                    const float wv = decode_mul1_f32(dh16_read_ring_state16_generic<kBpw>(wrow, D, d));
                    #pragma unroll
                    for (uint32_t m = 0u; m < BM; ++m) {
                        if (m < uM) {
                            acc[m] = __fmaf_rn(wv, h_batch[static_cast<size_t>(m) * D + d], acc[m]);
                        }
                    }
                }
                commit_row(row, acc);
            }
        }
    } else if constexpr (FMT == WF::Bf16 || FMT == WF::Fp16) {
        for (uint32_t row = row_start; row < draft_vocab; row += row_stride) {
            const uint16_t* wrow = reinterpret_cast<const uint16_t*>(w_bytes) +
                                   static_cast<size_t>(row) * static_cast<size_t>(D);
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < BM; ++m) acc[m] = 0.0f;
            if (align_vec8) {
                const uint4* wv = reinterpret_cast<const uint4*>(wrow);
                const uint32_t n_vec = D >> 3;
                for (uint32_t i = lane; i < n_vec; i += kWaveSize) {
                    const uint4 packed = wv[i];
                    float w0, w1, w2, w3, w4, w5, w6, w7;
                    if constexpr (FMT == WF::Bf16) {
                        w0 = __builtin_bit_cast(float, (packed.x & 0xFFFFu) << 16);
                        w1 = __builtin_bit_cast(float, packed.x & 0xFFFF0000u);
                        w2 = __builtin_bit_cast(float, (packed.y & 0xFFFFu) << 16);
                        w3 = __builtin_bit_cast(float, packed.y & 0xFFFF0000u);
                        w4 = __builtin_bit_cast(float, (packed.z & 0xFFFFu) << 16);
                        w5 = __builtin_bit_cast(float, packed.z & 0xFFFF0000u);
                        w6 = __builtin_bit_cast(float, (packed.w & 0xFFFFu) << 16);
                        w7 = __builtin_bit_cast(float, packed.w & 0xFFFF0000u);
                    } else {
                        const float2 f01 = __half22float2(__builtin_bit_cast(__half2, packed.x));
                        const float2 f23 = __half22float2(__builtin_bit_cast(__half2, packed.y));
                        const float2 f45 = __half22float2(__builtin_bit_cast(__half2, packed.z));
                        const float2 f67 = __half22float2(__builtin_bit_cast(__half2, packed.w));
                        w0 = f01.x; w1 = f01.y; w2 = f23.x; w3 = f23.y;
                        w4 = f45.x; w5 = f45.y; w6 = f67.x; w7 = f67.y;
                    }
                    const uint32_t base = i << 3;
                    #pragma unroll
                    for (uint32_t m = 0u; m < BM; ++m) {
                        if (m < uM) {
                            const float* hm = h_batch + static_cast<size_t>(m) * D + base;
                            float a = acc[m];
                            a = __fmaf_rn(w0, hm[0], a);
                            a = __fmaf_rn(w1, hm[1], a);
                            a = __fmaf_rn(w2, hm[2], a);
                            a = __fmaf_rn(w3, hm[3], a);
                            a = __fmaf_rn(w4, hm[4], a);
                            a = __fmaf_rn(w5, hm[5], a);
                            a = __fmaf_rn(w6, hm[6], a);
                            a = __fmaf_rn(w7, hm[7], a);
                            acc[m] = a;
                        }
                    }
                }
            } else {
                for (uint32_t d = lane; d < D; d += kWaveSize) {
                    const float wv = (FMT == WF::Bf16) ? bf16_bits_to_f32_dev(wrow[d])
                                                       : f16_bits_to_f32_dev(wrow[d]);
                    #pragma unroll
                    for (uint32_t m = 0u; m < BM; ++m) {
                        if (m < uM) {
                            acc[m] = __fmaf_rn(wv, h_batch[static_cast<size_t>(m) * D + d], acc[m]);
                        }
                    }
                }
            }
            commit_row(row, acc);
        }
    } else {
        auto decode_u8 = [&](uint8_t b) -> float {
            if constexpr (FMT == WF::Int8) {
                return static_cast<float>(static_cast<int8_t>(b));
            } else if constexpr (FMT == WF::Fp8E4M3) {
                return dh16_fp8_e4m3fn_to_f32_dev(b);
            } else {
                return dh16_fp8_e5m2_to_f32_dev(b);
            }
        };
        for (uint32_t row = row_start; row < draft_vocab; row += row_stride) {
            const uint8_t* wrow = w_bytes + static_cast<size_t>(row) * static_cast<size_t>(D);
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < BM; ++m) acc[m] = 0.0f;
            if (align_vec16) {
                const uint4* wv = reinterpret_cast<const uint4*>(wrow);
                const uint32_t n_vec = D >> 4;
                for (uint32_t i = lane; i < n_vec; i += kWaveSize) {
                    const uint4 packed = wv[i];
                    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
                    const uint32_t base = i << 4;
                    #pragma unroll
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t w = words[wi];
                        const float d0 = decode_u8(static_cast<uint8_t>(w & 0xFFu));
                        const float d1 = decode_u8(static_cast<uint8_t>((w >> 8) & 0xFFu));
                        const float d2 = decode_u8(static_cast<uint8_t>((w >> 16) & 0xFFu));
                        const float d3 = decode_u8(static_cast<uint8_t>((w >> 24) & 0xFFu));
                        const uint32_t off = base + wi * 4u;
                        #pragma unroll
                        for (uint32_t m = 0u; m < BM; ++m) {
                            if (m < uM) {
                                const float* hm = h_batch + static_cast<size_t>(m) * D + off;
                                float a = acc[m];
                                a = __fmaf_rn(d0, hm[0], a);
                                a = __fmaf_rn(d1, hm[1], a);
                                a = __fmaf_rn(d2, hm[2], a);
                                a = __fmaf_rn(d3, hm[3], a);
                                acc[m] = a;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t d = lane; d < D; d += kWaveSize) {
                    const float wv = decode_u8(wrow[d]);
                    #pragma unroll
                    for (uint32_t m = 0u; m < BM; ++m) {
                        if (m < uM) {
                            acc[m] = __fmaf_rn(wv, h_batch[static_cast<size_t>(m) * D + d], acc[m]);
                        }
                    }
                }
            }
            commit_row(row, acc);
        }
    }

    __syncthreads();
    // Threads 0..uM-1 each reduce 1 token across the 8 waves in parallel (vs serial tid==0).
    if (tid < uM) {
        const uint32_t m = tid;
        if constexpr (DICE_MODE) {
            float wg_sc = s_wscore[m][0];
            float wg_raw = s_wmax[m][0];
            uint32_t wg_g = s_wgid[m][0];
            float wg_m = s_wmrun[m][0];
            uint32_t wg_mg = kDiceFix ? s_wmrun_gid[m][0] : kDh16InvalidGid;
            float wg_s = (need_prob != 0u) ? s_wsum[m][0] : 0.0f;
            #pragma unroll
            for (uint32_t w = 1u; w < kDh16RowsPerWg; ++w) {
                const float osc = s_wscore[m][w];
                const uint32_t og = s_wgid[m][w];
                if (dh16_better(osc, og, wg_sc, wg_g)) {
                    wg_sc = osc;
                    wg_raw = s_wmax[m][w];
                    wg_g = og;
                }
                if (need_prob != 0u) {
                    if constexpr (kDiceFix) {
                        if (dh16_better(s_wmrun[m][w], s_wmrun_gid[m][w], wg_m, wg_mg)) {
                            wg_mg = s_wmrun_gid[m][w];
                        }
                    }
                    dh16_online_ms_merge(s_wmrun[m][w], s_wsum[m][w], wg_m, wg_s);
                } else if constexpr (kDiceFix) {
                    if (dh16_better(s_wmrun[m][w], s_wmrun_gid[m][w], wg_m, wg_mg)) {
                        wg_m = s_wmrun[m][w];
                        wg_mg = s_wmrun_gid[m][w];
                    }
                }
            }
            const uint32_t slot = (m_base + m) * num_part_wgs + wg_x;
            g_dh16_part_score[slot] = wg_sc;
            g_dh16_part_max[slot] = wg_raw;
            g_dh16_part_gid[slot] = wg_g;
            if constexpr (kDiceFix) {
                g_dh16_part_mrun[slot] = wg_m;
                g_dh16_part_mrun_gid[slot] = wg_mg;
                if (need_prob != 0u) {
                    g_dh16_part_sum[slot] = wg_s;
                }
            } else if (need_prob != 0u) {
                g_dh16_part_mrun[slot] = wg_m;
                g_dh16_part_sum[slot] = wg_s;
            }
        } else {
            float wg_v = s_wmax[m][0];
            uint32_t wg_g = s_wgid[m][0];
            float wg_m = (wg_g != kDh16InvalidGid) ? wg_v : -INFINITY;
            float wg_s = (need_prob != 0u) ? s_wsum[m][0] : 0.0f;
            #pragma unroll
            for (uint32_t w = 1u; w < kDh16RowsPerWg; ++w) {
                const float ov = s_wmax[m][w];
                const uint32_t og = s_wgid[m][w];
                if (dh16_better(ov, og, wg_v, wg_g)) {
                    wg_v = ov;
                    wg_g = og;
                }
                if (need_prob != 0u) {
                    dh16_online_ms_merge(s_wmrun[m][w], s_wsum[m][w], wg_m, wg_s);
                }
            }
            const uint32_t slot = (m_base + m) * num_part_wgs + wg_x;
            g_dh16_part_max[slot] = wg_v;
            g_dh16_part_gid[slot] = wg_g;
            if (need_prob != 0u) {
                g_dh16_part_sum[slot] = wg_s;
            }
        }
    }
}

// ============================================================================
// Kernel 5B: draft_head_16k_stage2_kernel (global argmax + softmax max prob)
//   Grid:  (chunk_M, 1, 1)
//   Block: (32, 1, 1)   -> 1 Wave32, 0 B LDS, 0 s_barrier
//   Split need_prob==0 fast path (skips g_dh16_part_sum & all expf!) and
//   4x-prefetched partial loads to eliminate serialized vmcnt(0) stalls.
// ============================================================================
__global__ void __launch_bounds__(32)
draft_head_16k_stage2_kernel(
    uint32_t num_part_wgs,
    uint32_t need_prob,
    int32_t* __restrict__ d_argmax_global_out,
    float* __restrict__ d_prob_out,
    const int32_t* d_early_stop)
{
    if (dh16_early_stopped(d_early_stop)) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t m_idx = blockIdx.x;
    const uint32_t base = m_idx * num_part_wgs;

    float best_v = -INFINITY;
    uint32_t best_g = kDh16InvalidGid;
    float m_run = -INFINITY;
    float s_run = 0.0f;

    if (need_prob == 0u) {
        uint32_t i = lane;
        for (; i + 3u * kWaveSize < num_part_wgs; i += 4u * kWaveSize) {
            const float v0 = g_dh16_part_max[base + i + 0u * kWaveSize];
            const uint32_t g0 = g_dh16_part_gid[base + i + 0u * kWaveSize];
            const float v1 = g_dh16_part_max[base + i + 1u * kWaveSize];
            const uint32_t g1 = g_dh16_part_gid[base + i + 1u * kWaveSize];
            const float v2 = g_dh16_part_max[base + i + 2u * kWaveSize];
            const uint32_t g2 = g_dh16_part_gid[base + i + 2u * kWaveSize];
            const float v3 = g_dh16_part_max[base + i + 3u * kWaveSize];
            const uint32_t g3 = g_dh16_part_gid[base + i + 3u * kWaveSize];
            if (dh16_better(v0, g0, best_v, best_g)) { best_v = v0; best_g = g0; }
            if (dh16_better(v1, g1, best_v, best_g)) { best_v = v1; best_g = g1; }
            if (dh16_better(v2, g2, best_v, best_g)) { best_v = v2; best_g = g2; }
            if (dh16_better(v3, g3, best_v, best_g)) { best_v = v3; best_g = g3; }
        }
        for (; i < num_part_wgs; i += kWaveSize) {
            const float pv = g_dh16_part_max[base + i];
            const uint32_t pg = g_dh16_part_gid[base + i];
            if (dh16_better(pv, pg, best_v, best_g)) {
                best_v = pv;
                best_g = pg;
            }
        }

        auto xor_argmax = [&]<uint32_t PAT>() {
            const float ov = wave32_xor_f32<PAT>(best_v);
            const uint32_t og = wave32_xor_u32<PAT>(best_g);
            if (dh16_better(ov, og, best_v, best_g)) {
                best_v = ov;
                best_g = og;
            }
        };
        xor_argmax.template operator()<0x041Fu>();
        xor_argmax.template operator()<0x081Fu>();
        xor_argmax.template operator()<0x101Fu>();
        xor_argmax.template operator()<0x201Fu>();
        xor_argmax.template operator()<0x401Fu>();

        if (lane == 0u) {
            d_argmax_global_out[m_idx] = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
        }
        return;
    }

    uint32_t i = lane;
    for (; i + 3u * kWaveSize < num_part_wgs; i += 4u * kWaveSize) {
        const float v0 = g_dh16_part_max[base + i + 0u * kWaveSize];
        const uint32_t g0 = g_dh16_part_gid[base + i + 0u * kWaveSize];
        const float s0 = g_dh16_part_sum[base + i + 0u * kWaveSize];
        const float v1 = g_dh16_part_max[base + i + 1u * kWaveSize];
        const uint32_t g1 = g_dh16_part_gid[base + i + 1u * kWaveSize];
        const float s1 = g_dh16_part_sum[base + i + 1u * kWaveSize];
        const float v2 = g_dh16_part_max[base + i + 2u * kWaveSize];
        const uint32_t g2 = g_dh16_part_gid[base + i + 2u * kWaveSize];
        const float s2 = g_dh16_part_sum[base + i + 2u * kWaveSize];
        const float v3 = g_dh16_part_max[base + i + 3u * kWaveSize];
        const uint32_t g3 = g_dh16_part_gid[base + i + 3u * kWaveSize];
        const float s3 = g_dh16_part_sum[base + i + 3u * kWaveSize];

        auto fold = [&](float pv, uint32_t pg, float ps) {
            if (dh16_better(pv, pg, best_v, best_g)) {
                best_v = pv;
                best_g = pg;
            }
            const float pm = (pg != kDh16InvalidGid && isfinite(pv)) ? pv
                             : (pv == INFINITY ? INFINITY : -INFINITY);
            dh16_online_ms_merge(pm, ps, m_run, s_run);
        };
        fold(v0, g0, s0);
        fold(v1, g1, s1);
        fold(v2, g2, s2);
        fold(v3, g3, s3);
    }
    for (; i < num_part_wgs; i += kWaveSize) {
        const float pv = g_dh16_part_max[base + i];
        const uint32_t pg = g_dh16_part_gid[base + i];
        const float ps = g_dh16_part_sum[base + i];
        if (dh16_better(pv, pg, best_v, best_g)) {
            best_v = pv;
            best_g = pg;
        }
        const float pm = (pg != kDh16InvalidGid && isfinite(pv)) ? pv
                         : (pv == INFINITY ? INFINITY : -INFINITY);
        dh16_online_ms_merge(pm, ps, m_run, s_run);
    }

    auto xor_reduce_step = [&]<uint32_t PAT>() {
        const float ov = wave32_xor_f32<PAT>(best_v);
        const uint32_t og = wave32_xor_u32<PAT>(best_g);
        if (dh16_better(ov, og, best_v, best_g)) {
            best_v = ov;
            best_g = og;
        }
        const float om = wave32_xor_f32<PAT>(m_run);
        const float os = wave32_xor_f32<PAT>(s_run);
        dh16_online_ms_merge(om, os, m_run, s_run);
    };
    xor_reduce_step.template operator()<0x041Fu>();
    xor_reduce_step.template operator()<0x081Fu>();
    xor_reduce_step.template operator()<0x101Fu>();
    xor_reduce_step.template operator()<0x201Fu>();
    xor_reduce_step.template operator()<0x401Fu>();

    if (lane == 0u) {
        d_argmax_global_out[m_idx] = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
        if (d_prob_out != nullptr) {
            float prob = 0.0f;
            if (best_g != kDh16InvalidGid && isfinite(best_v) && isfinite(m_run) && s_run > 0.0f) {
                prob = expf(best_v - m_run) / s_run;
                if (prob > 1.0f) prob = 1.0f;
                if (prob < 0.0f) prob = 0.0f;
            }
            d_prob_out[m_idx] = prob;
        }
    }
}

// Wave-84 Track D: Single-row DH16 Stage-2 Top-2 reduction (1 Wave32, 0 B LDS, 0 s_barrier).
__global__ void __launch_bounds__(32)
draft_head_16k_stage2_top2_kernel(
    uint32_t num_part_wgs,
    uint32_t need_prob,
    int32_t* __restrict__ d_argmax1_global_out,
    float* __restrict__ d_prob1_out,
    int32_t* __restrict__ d_argmax2_global_out,
    float* __restrict__ d_prob2_out,
    const int32_t* d_early_stop)
{
    if (dh16_early_stopped(d_early_stop)) return;
    const uint32_t lane = threadIdx.x;

    float best_v = -INFINITY;
    uint32_t best_g = kDh16InvalidGid;
    float sec_v = -INFINITY;
    uint32_t sec_g = kDh16InvalidGid;
    float m_run = -INFINITY;
    float s_run = 0.0f;

    for (uint32_t i = lane; i < num_part_wgs; i += kWaveSize) {
        const float v1 = g_dh16_part_max[i];
        const uint32_t g1 = g_dh16_part_gid[i];
        const float v2 = g_dh16_part_max2[i];
        const uint32_t g2 = g_dh16_part_gid2[i];
        dh16_top2_push(v1, g1, best_v, best_g, sec_v, sec_g);
        dh16_top2_push(v2, g2, best_v, best_g, sec_v, sec_g);
        if (need_prob != 0u) {
            const float ps = g_dh16_part_sum[i];
            const float pm = (g1 != kDh16InvalidGid && isfinite(v1)) ? v1
                             : (v1 == INFINITY ? INFINITY : -INFINITY);
            dh16_online_ms_merge(pm, ps, m_run, s_run);
        }
    }

    auto xor_reduce_top2 = [&]<uint32_t PAT>() {
        const float ov1 = wave32_xor_f32<PAT>(best_v);
        const uint32_t og1 = wave32_xor_u32<PAT>(best_g);
        const float ov2 = wave32_xor_f32<PAT>(sec_v);
        const uint32_t og2 = wave32_xor_u32<PAT>(sec_g);
        dh16_top2_push(ov1, og1, best_v, best_g, sec_v, sec_g);
        dh16_top2_push(ov2, og2, best_v, best_g, sec_v, sec_g);
        if (need_prob != 0u) {
            const float om = wave32_xor_f32<PAT>(m_run);
            const float os = wave32_xor_f32<PAT>(s_run);
            dh16_online_ms_merge(om, os, m_run, s_run);
        }
    };
    xor_reduce_top2.template operator()<0x041Fu>();
    xor_reduce_top2.template operator()<0x081Fu>();
    xor_reduce_top2.template operator()<0x101Fu>();
    xor_reduce_top2.template operator()<0x201Fu>();
    xor_reduce_top2.template operator()<0x401Fu>();

    if (lane == 0u) {
        d_argmax1_global_out[0] = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
        if (d_argmax2_global_out != nullptr) {
            d_argmax2_global_out[0] = (sec_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(sec_g);
        }
        if (d_prob1_out != nullptr) {
            float p1 = 0.0f;
            if (best_g != kDh16InvalidGid && isfinite(best_v) && isfinite(m_run) && s_run > 0.0f) {
                p1 = expf(best_v - m_run) / s_run;
                if (p1 > 1.0f) p1 = 1.0f;
                if (p1 < 0.0f) p1 = 0.0f;
            }
            d_prob1_out[0] = p1;
        }
        if (d_prob2_out != nullptr) {
            float p2 = 0.0f;
            if (sec_g != kDh16InvalidGid && isfinite(sec_v) && isfinite(m_run) && s_run > 0.0f) {
                p2 = expf(sec_v - m_run) / s_run;
                if (p2 > 1.0f) p2 = 1.0f;
                if (p2 < 0.0f) p2 = 0.0f;
            }
            d_prob2_out[0] = p2;
        }
    }
}

// W35-2 / W82 P0: DICE Stage-2 global argmax over g_dh16_part_score.
//   dice_prob_mode == 0: legacy T=1 softmax prob expf(best_raw - m_run) / s_run of Gumbel winner, no min_p.
//   dice_prob_mode == 1: exact min_p cutoff (cutoff = m_run + min_p_log over scaled pval = val * inv_t;
//                        WG-winner filter + global unperturbed argmax m_run_gid fallback) and
//                        temperature-scaled peak softmax prob 1 / s_run (= max_v q_T(v)) so valid
//                        non-top-1 Gumbel wins are never killed by chain2=0.45.
__global__ void __launch_bounds__(32)
draft_head_16k_dice_stage2_kernel(
    uint32_t num_part_wgs,
    uint32_t need_prob,
    int32_t* __restrict__ d_argmax_global_out,
    float* __restrict__ d_prob_out,
    const int32_t* d_early_stop,
    const float* __restrict__ d_dice_inv_temps = nullptr,
    float dice_inv_temp = 0.0f,
    const float* __restrict__ d_dice_min_p_logs = nullptr,
    float dice_min_p_log = -__builtin_huge_valf(),
    uint32_t dice_prob_mode = 0u)
{
    if (dh16_early_stopped(d_early_stop)) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t m_idx = blockIdx.x;
    const uint32_t base = m_idx * num_part_wgs;

    const float dice_inv_t_m = (d_dice_inv_temps != nullptr) ? d_dice_inv_temps[m_idx] : dice_inv_temp;
    const float min_p_log_m = (d_dice_min_p_logs != nullptr) ? d_dice_min_p_logs[m_idx] : dice_min_p_log;

    float best_sc = -INFINITY;
    float best_raw = -INFINITY;
    uint32_t best_g = kDh16InvalidGid;
    float m_run = -INFINITY;
    uint32_t m_run_gid = kDh16InvalidGid;
    float s_run = 0.0f;
    float sz_run = 0.0f;

    auto apply_min_p_filter = [&]() {
        const bool min_p_active =
            (dice_prob_mode != 0u) && (dice_inv_t_m > 0.0f) &&
            isfinite(min_p_log_m) && (min_p_log_m > -1e30f) && isfinite(m_run);
        if (!min_p_active || best_g == kDh16InvalidGid) return;
        const float cutoff = m_run + min_p_log_m;
        if (best_raw >= cutoff) return;
        float f_sc = -INFINITY;
        float f_raw = -INFINITY;
        uint32_t f_g = kDh16InvalidGid;
        for (uint32_t i = lane; i < num_part_wgs; i += kWaveSize) {
            const float praw = g_dh16_part_max[base + i];
            const uint32_t pg = g_dh16_part_gid[base + i];
            if (pg != kDh16InvalidGid && praw >= cutoff) {
                const float psc = g_dh16_part_score[base + i];
                if (dh16_better(psc, pg, f_sc, f_g)) {
                    f_sc = psc;
                    f_raw = praw;
                    f_g = pg;
                }
            }
        }
        auto xor_filt = [&]<uint32_t PAT>() {
            const float osc = wave32_xor_f32<PAT>(f_sc);
            const float oraw = wave32_xor_f32<PAT>(f_raw);
            const uint32_t og = wave32_xor_u32<PAT>(f_g);
            if (dh16_better(osc, og, f_sc, f_g)) {
                f_sc = osc;
                f_raw = oraw;
                f_g = og;
            }
        };
        xor_filt.template operator()<0x041Fu>();
        xor_filt.template operator()<0x081Fu>();
        xor_filt.template operator()<0x101Fu>();
        xor_filt.template operator()<0x201Fu>();
        xor_filt.template operator()<0x401Fu>();
        if (f_g != kDh16InvalidGid) {
            best_sc = f_sc;
            best_raw = f_raw;
            best_g = f_g;
        } else if (m_run_gid != kDh16InvalidGid) {
            best_raw = m_run;
            best_g = m_run_gid;
        }
    };

    if (need_prob == 0u) {
        for (uint32_t i = lane; i < num_part_wgs; i += kWaveSize) {
            const float ps = g_dh16_part_score[base + i];
            const uint32_t pg = g_dh16_part_gid[base + i];
            if (dh16_better(ps, pg, best_sc, best_g)) {
                best_sc = ps;
                best_g = pg;
                if (dice_prob_mode != 0u) {
                    best_raw = g_dh16_part_max[base + i];
                }
            }
            if (dice_prob_mode != 0u) {
                const float pm = g_dh16_part_mrun[base + i];
                const uint32_t pmg = g_dh16_part_mrun_gid[base + i];
                if (dh16_better(pm, pmg, m_run, m_run_gid)) {
                    m_run = pm;
                    m_run_gid = pmg;
                }
            }
        }
        auto xor_argmax = [&]<uint32_t PAT>() {
            const float os = wave32_xor_f32<PAT>(best_sc);
            const uint32_t og = wave32_xor_u32<PAT>(best_g);
            const float oraw = (dice_prob_mode != 0u) ? wave32_xor_f32<PAT>(best_raw) : -INFINITY;
            if (dh16_better(os, og, best_sc, best_g)) {
                best_sc = os;
                best_g = og;
                if (dice_prob_mode != 0u) best_raw = oraw;
            }
            if (dice_prob_mode != 0u) {
                const float om = wave32_xor_f32<PAT>(m_run);
                const uint32_t omg = wave32_xor_u32<PAT>(m_run_gid);
                if (dh16_better(om, omg, m_run, m_run_gid)) {
                    m_run = om;
                    m_run_gid = omg;
                }
            }
        };
        xor_argmax.template operator()<0x041Fu>();
        xor_argmax.template operator()<0x081Fu>();
        xor_argmax.template operator()<0x101Fu>();
        xor_argmax.template operator()<0x201Fu>();
        xor_argmax.template operator()<0x401Fu>();
        apply_min_p_filter();
        if (lane == 0u) {
            d_argmax_global_out[m_idx] = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
        }
        return;
    }

    for (uint32_t i = lane; i < num_part_wgs; i += kWaveSize) {
        const float psc = g_dh16_part_score[base + i];
        const float praw = g_dh16_part_max[base + i];
        const uint32_t pg = g_dh16_part_gid[base + i];
        const float pm = g_dh16_part_mrun[base + i];
        const float ps = g_dh16_part_sum[base + i];
        if (dh16_better(psc, pg, best_sc, best_g)) {
            best_sc = psc;
            best_raw = praw;
            best_g = pg;
        }
        if (dice_prob_mode != 0u) {
            const uint32_t pmg = g_dh16_part_mrun_gid[base + i];
            if (dh16_better(pm, pmg, m_run, m_run_gid)) {
                m_run_gid = pmg;
            }
        }
        dh16_online_ms_merge(pm, ps, m_run, s_run);
    }

    auto xor_reduce_step = [&]<uint32_t PAT>() {
        const float osc = wave32_xor_f32<PAT>(best_sc);
        const float oraw = wave32_xor_f32<PAT>(best_raw);
        const uint32_t og = wave32_xor_u32<PAT>(best_g);
        if (dh16_better(osc, og, best_sc, best_g)) {
            best_sc = osc;
            best_raw = oraw;
            best_g = og;
        }
        const float om = wave32_xor_f32<PAT>(m_run);
        const float os = wave32_xor_f32<PAT>(s_run);
        if (dice_prob_mode != 0u) {
            const uint32_t omg = wave32_xor_u32<PAT>(m_run_gid);
            if (dh16_better(om, omg, m_run, m_run_gid)) {
                m_run_gid = omg;
            }
        }
        dh16_online_ms_merge(om, os, m_run, s_run);
    };
    xor_reduce_step.template operator()<0x041Fu>();
    xor_reduce_step.template operator()<0x081Fu>();
    xor_reduce_step.template operator()<0x101Fu>();
    xor_reduce_step.template operator()<0x201Fu>();
    xor_reduce_step.template operator()<0x401Fu>();

    apply_min_p_filter();

    if (lane == 0u) {
        d_argmax_global_out[m_idx] = (best_g == kDh16InvalidGid) ? -1 : static_cast<int32_t>(best_g);
        if (d_prob_out != nullptr) {
            float prob = 0.0f;
            if (best_g != kDh16InvalidGid && isfinite(best_raw) && isfinite(m_run) && s_run > 0.0f) {
                prob = (dice_prob_mode != 0u)
                    ? (1.0f / s_run)
                    : (expf(best_raw - m_run) / s_run);
                if (prob > 1.0f) prob = 1.0f;
                if (prob < 0.0f) prob = 0.0f;
            }
            d_prob_out[m_idx] = prob;
        }
    }
}

// ============================================================================
// Graph-Safe Host Launchers (sole TU permitted to launch __global__ kernels)
// ============================================================================
bool launch_k1s_int8_sudot4(const K1sSudot4Params& p, StreamHandle stream) {
    if (!validate_k1s_sudot4_params(p)) {
        return false;
    }
    const dim3 grid(p.N_out / kK1sSudot4ColsPerWg, p.M, 1u);
    const dim3 block(kWaveSize, 1u, 1u);
    hipLaunchKernelGGL(
        k1s_int8_sudot4_kernel, grid, block, 0, stream,
        p.acc_base_in, p.svh_f16, p.s_q8, p.s_scales,
        p.B_q8, p.B_scales_f16, p.B_lo_q8, p.B_lo_sc_f16,
        p.y_out, p.N_out, p.alpha_0, p.use_dual_hi);
    return hipGetLastError() == hipSuccess;
}

bool launch_k1s_int8_wmma_iu8(const K1sWmmaIu8Params& p, StreamHandle stream) {
    if (!validate_k1s_wmma_iu8_params(p)) {
        return false;
    }
    const dim3 grid(p.N_out / kK1sWmmaTileN, 1u, 1u);
    const dim3 block(kWaveSize, 1u, 1u);
    hipLaunchKernelGGL(
        k1s_int8_wmma_iu8_kernel, grid, block, 0, stream,
        p.acc_base_mat, p.svh_f16, p.s_q8, p.s_scales,
        p.B_q8, p.B_scales_f16, p.y_out, p.N_out, p.M, p.alpha_0);
    return hipGetLastError() == hipSuccess;
}

// ============================================================================
// M654 Dynamic Batch Cap + Tier-6 Hot-Vocab Draft Head (W19-5)
//   Shared dispatch for the full-vocab and the Tier-6-only batched heads. Both run the
//   same lm_head_tiered_654_batched_kernel<BM>; only the grid (number of Tier-6-leading
//   WGs) differs, so the hot rows are bit-identical between the two heads.
// ============================================================================
namespace {

template <int BM>
inline hipError_t launch_lm_head_654_batched_bm(
    const LmHeadTiered654Params& p,
    uint32_t grid_wgs,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop) noexcept
{
    const dim3 grid(grid_wgs, 1u, 1u);
    const dim3 block(kLmHeadRowsPerWg, 1u, 1u);
    hipLaunchKernelGGL(
        lm_head_tiered_654_batched_kernel<BM>, grid, block, 0, stream,
        p.h_in_f16, p.w6_buf, p.w5_buf, p.w4_buf,
        p.row_sc, p.inv_perm, p.logits, p.g6_end_wg, p.g5_end_wg,
        uM, h_stride_elems, logits_stride_elems, d_early_stop);
    return hipGetLastError();
}

// Compile-time accumulator cap from the runtime M (caller guarantees 1 <= M <= 17):
//   M <= 4  -> BM = 4  (13 dead acc iterations removed)
//   M <= 8  -> BM = 8  ( 9 dead acc iterations removed)
//   else    -> BM = 17 (original kernel verbatim)
inline hipError_t launch_lm_head_654_batched_dispatch(
    const LmHeadTiered654Params& p,
    uint32_t grid_wgs,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop = nullptr) noexcept
{
    const uint32_t uM = static_cast<uint32_t>(M);
    const uint32_t hs = static_cast<uint32_t>(h_stride_elems);
    const uint32_t ls = static_cast<uint32_t>(logits_stride_elems);
    if (M <= 4) {
        return launch_lm_head_654_batched_bm<4>(p, grid_wgs, uM, hs, ls, stream, d_early_stop);
    }
    if (M <= 8) {
        return launch_lm_head_654_batched_bm<8>(p, grid_wgs, uM, hs, ls, stream, d_early_stop);
    }
    return launch_lm_head_654_batched_bm<static_cast<int>(kLmHeadMaxBatchM)>(
        p, grid_wgs, uM, hs, ls, stream, d_early_stop);
}

}  // namespace

bool launch_lm_head_tiered_654_1dispatch(const LmHeadTiered654Params& p, StreamHandle stream) {
    if (!validate_lm_head_tiered_654_params(p)) {
        return false;
    }
    const dim3 grid(kLmHeadTotalWgs, 1u, 1u);
    const dim3 block(kLmHeadRowsPerWg, 1u, 1u);
    hipLaunchKernelGGL(
        lm_head_tiered_654_1dispatch_kernel, grid, block, 0, stream,
        p.h_in_f16, p.w6_buf, p.w5_buf, p.w4_buf,
        p.row_sc, p.inv_perm, p.logits, p.g6_end_wg, p.g5_end_wg);
    return hipGetLastError() == hipSuccess;
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_654_batched(
    const LmHeadTiered654Params& p,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    cudaStream_t stream)
#else
hipError_t launch_lm_head_tiered_654_batched(
    const LmHeadTiered654Params& p,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream)
#endif
{
    if (!validate_lm_head_tiered_654_params(p)) {
        return hipErrorInvalidValue;
    }
    if (M < 1 || M > static_cast<int>(kLmHeadMaxBatchM)) {
        return hipErrorInvalidValue;
    }
    if (M == 1) {
        return launch_lm_head_tiered_654_1dispatch(p, stream) ? hipSuccess : hipErrorLaunchFailure;
    }
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    return launch_lm_head_654_batched_dispatch(
        p, kLmHeadTotalWgs, M, h_stride_elems, logits_stride_elems, stream);
}

// Tier-6 Hot-Vocab Draft Head: fast shortlist logits for draft_mtp.
// Launches ONLY the Tier-6 hot-vocabulary workgroups [0, g6_end_wg) (0 B extra VRAM,
// 0 extra kernels): hot rows are bit-identical to the full 1,152-WG launch.
// Only the Tier-6 logits rows (scattered through inv_perm) are written; every other vocab
// entry of logits[0..M-1] is left UNMODIFIED. The caller MUST mask the non-hot entries
// (e.g. to -inf) before sampling / top-k on the shortlist.
//   M == 1          -> single-stage lm_head_tiered_654_top6_m1_kernel (1 x 6 KiB h_lds
//                      load + 1 __syncthreads()/WG, vs 384 reloads / 768 barriers in BM=4).
//   d_early_stop    -> optional device flag; when *d_early_stop != 0, returns immediately
//                      with 0 B of w6_buf read (skips wasted reads on turbo_v3 draft steps).
//   g6_end_wg == 0  -> hipErrorInvalidValue (no hot rows; fail closed instead of an
//                      all-stale shortlist).
#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_654_top6_only(
    const LmHeadTiered654Params& p,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    cudaStream_t stream,
    const int32_t* d_early_stop)
#else
hipError_t launch_lm_head_tiered_654_top6_only(
    const LmHeadTiered654Params& p,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop)
#endif
{
    if (!validate_lm_head_tiered_654_params(p)) {
        return hipErrorInvalidValue;
    }
    if (M < 1 || M > static_cast<int>(kLmHeadMaxBatchM)) {
        return hipErrorInvalidValue;
    }
    if (p.g6_end_wg == 0u) {
        return hipErrorInvalidValue;
    }
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    if (M == 1) {
        const dim3 grid(p.g6_end_wg, 1u, 1u);
        const dim3 block(kLmHeadRowsPerWg, 1u, 1u);
        hipLaunchKernelGGL(
            lm_head_tiered_654_top6_m1_kernel, grid, block, 0, stream,
            p.h_in_f16, p.w6_buf, p.row_sc, p.inv_perm, p.logits, d_early_stop);
        return hipGetLastError();
    }
    return launch_lm_head_654_batched_dispatch(
        p, p.g6_end_wg, M, h_stride_elems, logits_stride_elems, stream, d_early_stop);
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_654_1dispatch_argmax(
    const LmHeadTiered654Params& p,
    const float* x_f32,
    int M,
    int h_stride_elems,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* d_logits_out,
    int logits_stride_elems,
    float* d_stage_vals,
    int32_t* d_stage_idx)
#else
hipError_t launch_lm_head_tiered_654_1dispatch_argmax(
    const LmHeadTiered654Params& p,
    const float* x_f32,
    int M,
    int h_stride_elems,
    int32_t* d_argmax_out,
    hipStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* d_logits_out,
    int logits_stride_elems,
    float* d_stage_vals,
    int32_t* d_stage_idx)
#endif
{
    if (!x_f32 || !d_argmax_out || !p.row_sc || !p.inv_perm) {
        return hipErrorInvalidValue;
    }
    if (p.g6_end_wg > p.g5_end_wg || p.g5_end_wg > kLmHeadTotalWgs) {
        return hipErrorInvalidValue;
    }
    if (p.g6_end_wg > 0u && !p.w6_buf) return hipErrorInvalidValue;
    if ((p.g5_end_wg - p.g6_end_wg) > 0u && !p.w5_buf) return hipErrorInvalidValue;
    if ((kLmHeadTotalWgs - p.g5_end_wg) > 0u && !p.w4_buf) return hipErrorInvalidValue;
    if (M < 1 || M > static_cast<int>(kLmHeadArgmaxMaxM)) {
        return hipErrorInvalidValue;
    }
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim)) {
        return hipErrorInvalidValue;
    }
    if (d_logits_out != nullptr && logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    if ((d_stage_vals == nullptr) != (d_stage_idx == nullptr)) {
        return hipErrorInvalidValue;
    }

    float* stage_vals = d_stage_vals;
    int32_t* stage_idx = d_stage_idx;
    if (stage_vals == nullptr) {
        hipError_t err = hipGetSymbolAddress(
            reinterpret_cast<void**>(&stage_vals), HIP_SYMBOL(g_lm654_argmax_vals));
        if (err != hipSuccess) return err;
        err = hipGetSymbolAddress(
            reinterpret_cast<void**>(&stage_idx), HIP_SYMBOL(g_lm654_argmax_idx));
        if (err != hipSuccess) return err;
        register_default_lm654_argmax_scratch(stage_vals, stage_idx);
    }

    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const dim3 grid1(kLmHeadTotalWgs, 1u, 1u);
    const dim3 block1(kLmHeadRowsPerWg, 1u, 1u);
    const bool w_aligned8 =
        (p.g6_end_wg == 0u || (reinterpret_cast<uintptr_t>(p.w6_buf) & 7u) == 0u) &&
        ((p.g5_end_wg - p.g6_end_wg) == 0u || (reinterpret_cast<uintptr_t>(p.w5_buf) & 7u) == 0u) &&
        ((kLmHeadTotalWgs - p.g5_end_wg) == 0u || (reinterpret_cast<uintptr_t>(p.w4_buf) & 7u) == 0u);
    const bool use_fast = lm_head_654_fast_batch_enabled() && w_aligned8;
    const uint32_t hs = static_cast<uint32_t>(h_stride_elems);
    const uint32_t ls = (d_logits_out != nullptr) ? static_cast<uint32_t>(logits_stride_elems) : 0u;
    bool used_w86_576 = false;
    if (use_fast) {
        const bool use_dot2 = lm_head_654_dot2_enabled();
        const int w86_opt = use_dot2 ? lm_head_654_dot2_w86_opt_mode() : 0;
        const bool can_w86_576 = (w86_opt == 1) &&
            ((p.g6_end_wg & 1u) == 0u) && ((p.g5_end_wg & 1u) == 0u) &&
            ((kLmHeadTotalWgs & 1u) == 0u);
        const dim3 block_dot2(256u, 1u, 1u);
        const dim3 grid_576(kLmHeadTotalWgs / 2u, 1u, 1u);
        const dim3 block_512(512u, 1u, 1u);
        auto launch_dot2_w86 = [&]<int BM>() {
            if (can_w86_576) {
                used_w86_576 = true;
                if (d_logits_out != nullptr) {
                    hipLaunchKernelGGL(
                        (lm_head_tiered_654_fast_argmax_dot2_w86_kernel<BM, true, 16u>),
                        grid_576, block_512, 0, stream,
                        x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                        p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                        d_logits_out, ls, stage_vals, stage_idx);
                } else {
                    hipLaunchKernelGGL(
                        (lm_head_tiered_654_fast_argmax_dot2_w86_kernel<BM, false, 16u>),
                        grid_576, block_512, 0, stream,
                        x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                        p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                        nullptr, ls, stage_vals, stage_idx);
                }
            } else {
                if (d_logits_out != nullptr) {
                    hipLaunchKernelGGL(
                        (lm_head_tiered_654_fast_argmax_dot2_w86_kernel<BM, true, 8u>),
                        grid1, block_dot2, 0, stream,
                        x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                        p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                        d_logits_out, ls, stage_vals, stage_idx);
                } else {
                    hipLaunchKernelGGL(
                        (lm_head_tiered_654_fast_argmax_dot2_w86_kernel<BM, false, 8u>),
                        grid1, block_dot2, 0, stream,
                        x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                        p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                        nullptr, ls, stage_vals, stage_idx);
                }
            }
        };
        auto launch_fast = [&]<int BM>() {
            if (use_dot2) {
                if (w86_opt > 0) {
                    launch_dot2_w86.template operator()<BM>();
                    return;
                }
                if (d_logits_out != nullptr) {
                    hipLaunchKernelGGL(
                        (lm_head_tiered_654_fast_argmax_dot2_kernel<BM, true>),
                        grid1, block_dot2, 0, stream,
                        x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                        p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                        d_logits_out, ls, stage_vals, stage_idx);
                } else {
                    hipLaunchKernelGGL(
                        (lm_head_tiered_654_fast_argmax_dot2_kernel<BM, false>),
                        grid1, block_dot2, 0, stream,
                        x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                        p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                        nullptr, ls, stage_vals, stage_idx);
                }
                return;
            }
            if (d_logits_out != nullptr) {
                hipLaunchKernelGGL(
                    (lm_head_tiered_654_fast_argmax_kernel<BM, true>),
                    grid1, block1, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    d_logits_out, ls, stage_vals, stage_idx);
            } else {
                hipLaunchKernelGGL(
                    (lm_head_tiered_654_fast_argmax_kernel<BM, false>),
                    grid1, block1, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    nullptr, ls, stage_vals, stage_idx);
            }
        };
        auto launch_fast_wide = [&]<int BM>() {
            if (d_logits_out != nullptr) {
                hipLaunchKernelGGL(
                    (lm_head_tiered_654_fast_argmax_wide_kernel<BM, true>),
                    grid1, block1, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    d_logits_out, ls, stage_vals, stage_idx);
            } else {
                hipLaunchKernelGGL(
                    (lm_head_tiered_654_fast_argmax_wide_kernel<BM, false>),
                    grid1, block1, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    nullptr, ls, stage_vals, stage_idx);
            }
        };
        auto launch_dot2_m56 = [&]<int BM>() {
            if (w86_opt > 0) {
                launch_dot2_w86.template operator()<BM>();
                return;
            }
            if (d_logits_out != nullptr) {
                hipLaunchKernelGGL(
                    (lm_head_tiered_654_fast_argmax_dot2_kernel<BM, true>),
                    grid1, block_dot2, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    d_logits_out, ls, stage_vals, stage_idx);
            } else {
                hipLaunchKernelGGL(
                    (lm_head_tiered_654_fast_argmax_dot2_kernel<BM, false>),
                    grid1, block_dot2, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    nullptr, ls, stage_vals, stage_idx);
            }
        };
        const auto route = hf::m56::resolve_lm_head_654_fast_route(
            M, use_dot2, hf::m56::m56_fast_path_enabled());
        if (route == hf::m56::LmHead654FastRoute::Dot2_5To6) {
            if (M == 5) launch_dot2_m56.template operator()<5>();
            else        launch_dot2_m56.template operator()<6>();
        } else {
            switch (M) {
                case 1: launch_fast.template operator()<1>(); break;
                case 2: launch_fast.template operator()<2>(); break;
                case 3: launch_fast.template operator()<3>(); break;
                case 4: launch_fast.template operator()<4>(); break;
                case 5: launch_fast_wide.template operator()<5>(); break;
                case 6: launch_fast_wide.template operator()<6>(); break;
                case 7: launch_fast_wide.template operator()<7>(); break;
                default: launch_fast_wide.template operator()<8>(); break;
            }
        }
    } else if (M == 1) {
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_m1_kernel<true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_m1_kernel<false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uMaskRes, banned_tok, banned_tok2,
                nullptr, stage_vals, stage_idx);
        }
    } else if (M <= 4) {
        const uint32_t uM = static_cast<uint32_t>(M);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<4, true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<4, false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
        }
    } else if (M <= 8) {
        const uint32_t uM = static_cast<uint32_t>(M);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<8, true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<8, false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
        }
    } else if (M <= 12) {
        const uint32_t uM = static_cast<uint32_t>(M);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<12, true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<12, false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
        }
    } else {
        // W112-A: keep legacy 654 1-dispatch argmax at 0/0 SGPR spills by splitting M in (12..16]
        // into <12> + <4> chunks (M854/M854_int8sym use native single-launch <16> at 0/0 spills).
        const uint32_t uM0 = 12u;
        const uint32_t uM1 = static_cast<uint32_t>(M - 12);
        const float* x1 = x_f32 + size_t(12) * size_t(hs);
        float* logits1 = (d_logits_out != nullptr) ? (d_logits_out + size_t(12) * size_t(ls)) : nullptr;
        float* sv1 = stage_vals + size_t(12) * size_t(kLmHeadTotalWgs);
        int32_t* si1 = stage_idx + size_t(12) * size_t(kLmHeadTotalWgs);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<12, true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM0, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<4, true>),
                grid1, block1, 0, stream,
                x1, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM1, hs, uMaskRes, banned_tok, banned_tok2,
                logits1, ls, sv1, si1);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<12, false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM0, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
            hipLaunchKernelGGL(
                (lm_head_tiered_654_1dispatch_argmax_batched_kernel<4, false>),
                grid1, block1, 0, stream,
                x1, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM1, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, sv1, si1);
        }
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const dim3 grid2(static_cast<uint32_t>(M), 1u, 1u);
    if (used_w86_576) {
        const dim3 block2_w86(64u, 1u, 1u);
        hipLaunchKernelGGL(
            lm_head_tiered_654_argmax_stage2_w86_kernel,
            grid2, block2_w86, 0, stream,
            stage_vals, stage_idx, d_argmax_out, banned_tok, banned_tok2);
    } else {
        const dim3 block2(128u, 1u, 1u);
        hipLaunchKernelGGL(
            lm_head_tiered_654_argmax_stage2_kernel,
            grid2, block2, 0, stream,
            stage_vals, stage_idx, d_argmax_out, banned_tok, banned_tok2);
    }
    return hipGetLastError();
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_dola_apc_m654_kernel(
    const LmHeadTiered654Params& p,
    const int32_t* d_fwd_perm,
    const float* d_h1_normed_f32,
    float* d_logits_final,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    float alpha,
    float beta,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2)
#else
hipError_t launch_dola_apc_m654_kernel(
    const LmHeadTiered654Params& p,
    const int32_t* d_fwd_perm,
    const float* d_h1_normed_f32,
    float* d_logits_final,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    float alpha,
    float beta,
    int32_t* d_argmax_out,
    hipStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2)
#endif
{
    if (!d_fwd_perm || !d_h1_normed_f32 || !d_logits_final || !p.row_sc) {
        return hipErrorInvalidValue;
    }
    if (p.g6_end_wg > p.g5_end_wg || p.g5_end_wg > kLmHeadTotalWgs) {
        return hipErrorInvalidValue;
    }
    if (p.g6_end_wg > 0u && !p.w6_buf) return hipErrorInvalidValue;
    if ((p.g5_end_wg - p.g6_end_wg) > 0u && !p.w5_buf) return hipErrorInvalidValue;
    if ((kLmHeadTotalWgs - p.g5_end_wg) > 0u && !p.w4_buf) return hipErrorInvalidValue;
    if (M < 1 || h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    if (!std::isfinite(alpha) || !std::isfinite(beta) || beta <= 0.0f) {
        return hipErrorInvalidValue;
    }
    const float log_beta = std::log(std::max(beta, 1e-6f));
    hipLaunchKernelGGL(
        dola_apc_m654_kernel,
        dim3(static_cast<uint32_t>(M), 1u, 1u),
        dim3(256u, 1u, 1u),
        0, stream,
        d_h1_normed_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, d_fwd_perm, d_logits_final,
        p.g6_end_wg, p.g5_end_wg,
        static_cast<uint32_t>(h_stride_elems),
        static_cast<uint32_t>(logits_stride_elems),
        alpha, log_beta, d_argmax_out,
        mask_reserved_992_995 ? 1u : 0u,
        banned_tok, banned_tok2);
    return hipGetLastError();
}

// ============================================================================
// Wave-88 T1 Host Launchers: MTP-DiagSplit & Tiered-LMHead-854
// ============================================================================
bool launch_nemochonk_mtp_diagsplit_add(
    float* y,
    const float* cat_in,
    const float* diag_h,
    int M,
    int H,
    StreamHandle stream,
    const int32_t* d_early_stop)
{
    if (!y || !cat_in || !diag_h || M <= 0 || H <= 0) {
        return false;
    }
    const dim3 grid(static_cast<uint32_t>(M), 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    hipLaunchKernelGGL(
        nemochonk_mtp_diagsplit_add_kernel, grid, block, 0, stream,
        y, cat_in, diag_h, H, d_early_stop);
    return hipGetLastError() == hipSuccess;
}

namespace {

template <int BM>
inline hipError_t launch_lm_head_854_batched_bm(
    const LmHeadTiered654Params& p,
    uint32_t grid_wgs,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop) noexcept
{
    const dim3 grid(grid_wgs, 1u, 1u);
    const dim3 block(kLmHeadRowsPerWg, 1u, 1u);
    hipLaunchKernelGGL(
        lm_head_tiered_854_batched_kernel<BM>, grid, block, 0, stream,
        p.h_in_f16, p.w6_buf, p.w5_buf, p.w4_buf,
        p.row_sc, p.inv_perm, p.logits, p.g6_end_wg, p.g5_end_wg,
        uM, h_stride_elems, logits_stride_elems, d_early_stop);
    return hipGetLastError();
}

inline hipError_t launch_lm_head_854_batched_dispatch(
    const LmHeadTiered654Params& p,
    uint32_t grid_wgs,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop = nullptr) noexcept
{
    const uint32_t uM = static_cast<uint32_t>(M);
    const uint32_t hs = static_cast<uint32_t>(h_stride_elems);
    const uint32_t ls = static_cast<uint32_t>(logits_stride_elems);
    if (M <= 4) return launch_lm_head_854_batched_bm<4>(p, grid_wgs, uM, hs, ls, stream, d_early_stop);
    if (M <= 8) return launch_lm_head_854_batched_bm<8>(p, grid_wgs, uM, hs, ls, stream, d_early_stop);
    return launch_lm_head_854_batched_bm<static_cast<int>(kLmHeadMaxBatchM)>(
        p, grid_wgs, uM, hs, ls, stream, d_early_stop);
}

}  // namespace

bool launch_lm_head_tiered_854_1dispatch(const LmHeadTiered654Params& p, StreamHandle stream) {
    if (!validate_lm_head_tiered_654_params(p)) {
        return false;
    }
    const dim3 grid(kLmHeadTotalWgs, 1u, 1u);
    const dim3 block(kLmHeadRowsPerWg, 1u, 1u);
    hipLaunchKernelGGL(
        lm_head_tiered_854_1dispatch_kernel, grid, block, 0, stream,
        p.h_in_f16, p.w6_buf, p.w5_buf, p.w4_buf,
        p.row_sc, p.inv_perm, p.logits, p.g6_end_wg, p.g5_end_wg);
    return hipGetLastError() == hipSuccess;
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_batched(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems, cudaStream_t stream)
#else
hipError_t launch_lm_head_tiered_854_batched(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems, hipStream_t stream)
#endif
{
    if (!validate_lm_head_tiered_654_params(p) || M < 1 || M > static_cast<int>(kLmHeadMaxBatchM)) {
        return hipErrorInvalidValue;
    }
    if (M == 1) {
        return launch_lm_head_tiered_854_1dispatch(p, stream) ? hipSuccess : hipErrorLaunchFailure;
    }
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    return launch_lm_head_854_batched_dispatch(p, kLmHeadTotalWgs, M, h_stride_elems, logits_stride_elems, stream);
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_top8_only(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems,
    cudaStream_t stream, const int32_t* d_early_stop)
#else
hipError_t launch_lm_head_tiered_854_top8_only(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems,
    hipStream_t stream, const int32_t* d_early_stop)
#endif
{
    if (!validate_lm_head_tiered_654_params(p) || M < 1 || M > static_cast<int>(kLmHeadMaxBatchM) || p.g6_end_wg == 0u) {
        return hipErrorInvalidValue;
    }
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    if (M == 1) {
        const dim3 grid(p.g6_end_wg, 1u, 1u);
        const dim3 block(kLmHeadRowsPerWg, 1u, 1u);
        hipLaunchKernelGGL(
            lm_head_tiered_854_top8_m1_kernel, grid, block, 0, stream,
            p.h_in_f16, p.w6_buf, p.row_sc, p.inv_perm, p.logits, d_early_stop);
        return hipGetLastError();
    }
    return launch_lm_head_854_batched_dispatch(p, p.g6_end_wg, M, h_stride_elems, logits_stride_elems, stream, d_early_stop);
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_1dispatch_argmax(
    const LmHeadTiered654Params& p, const float* x_f32, int M, int h_stride_elems, int32_t* d_argmax_out,
    cudaStream_t stream, bool mask_reserved_992_995, int32_t banned_tok, int32_t banned_tok2,
    float* d_logits_out, int logits_stride_elems, float* d_stage_vals, int32_t* d_stage_idx)
#else
hipError_t launch_lm_head_tiered_854_1dispatch_argmax(
    const LmHeadTiered654Params& p, const float* x_f32, int M, int h_stride_elems, int32_t* d_argmax_out,
    hipStream_t stream, bool mask_reserved_992_995, int32_t banned_tok, int32_t banned_tok2,
    float* d_logits_out, int logits_stride_elems, float* d_stage_vals, int32_t* d_stage_idx)
#endif
{
    if (!x_f32 || !d_argmax_out || !p.row_sc || !p.inv_perm) return hipErrorInvalidValue;
    if (p.g6_end_wg > p.g5_end_wg || p.g5_end_wg > kLmHeadTotalWgs) return hipErrorInvalidValue;
    if (p.g6_end_wg > 0u && !p.w6_buf) return hipErrorInvalidValue;
    if ((p.g5_end_wg - p.g6_end_wg) > 0u && !p.w5_buf) return hipErrorInvalidValue;
    if ((kLmHeadTotalWgs - p.g5_end_wg) > 0u && !p.w4_buf) return hipErrorInvalidValue;
    if (M < 1 || M > static_cast<int>(kLmHeadArgmaxMaxM)) return hipErrorInvalidValue;
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim)) return hipErrorInvalidValue;
    if (d_logits_out != nullptr && logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) return hipErrorInvalidValue;
    if ((d_stage_vals == nullptr) != (d_stage_idx == nullptr)) return hipErrorInvalidValue;

    float* stage_vals = d_stage_vals;
    int32_t* stage_idx = d_stage_idx;
    if (stage_vals == nullptr) {
        hipError_t err = hipGetSymbolAddress(reinterpret_cast<void**>(&stage_vals), HIP_SYMBOL(g_lm654_argmax_vals));
        if (err != hipSuccess) return err;
        err = hipGetSymbolAddress(reinterpret_cast<void**>(&stage_idx), HIP_SYMBOL(g_lm654_argmax_idx));
        if (err != hipSuccess) return err;
        register_default_lm654_argmax_scratch(stage_vals, stage_idx);
    }

    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const dim3 grid1(kLmHeadTotalWgs, 1u, 1u);
    const dim3 block1(kLmHeadRowsPerWg, 1u, 1u);
    const uint32_t hs = static_cast<uint32_t>(h_stride_elems);
    const uint32_t ls = (d_logits_out != nullptr) ? static_cast<uint32_t>(logits_stride_elems) : 0u;
    const bool w_aligned8 =
        (p.g6_end_wg == 0u || (reinterpret_cast<uintptr_t>(p.w6_buf) & 7u) == 0u) &&
        ((p.g5_end_wg - p.g6_end_wg) == 0u || (reinterpret_cast<uintptr_t>(p.w5_buf) & 7u) == 0u) &&
        ((kLmHeadTotalWgs - p.g5_end_wg) == 0u || (reinterpret_cast<uintptr_t>(p.w4_buf) & 7u) == 0u);
    const bool use_dot2 = lm_head_654_dot2_enabled() && w_aligned8 && (M <= 6);

    if (use_dot2) {
        const dim3 block_dot2(256u, 1u, 1u);
        auto launch_dot2 = [&]<int BM>() {
            if (d_logits_out != nullptr) {
                hipLaunchKernelGGL(
                    (lm_head_tiered_854_fast_argmax_dot2_kernel<BM, true>),
                    grid1, block_dot2, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    d_logits_out, ls, stage_vals, stage_idx);
            } else {
                hipLaunchKernelGGL(
                    (lm_head_tiered_854_fast_argmax_dot2_kernel<BM, false>),
                    grid1, block_dot2, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    nullptr, ls, stage_vals, stage_idx);
            }
        };
        switch (M) {
            case 1: launch_dot2.template operator()<1>(); break;
            case 2: launch_dot2.template operator()<2>(); break;
            case 3: launch_dot2.template operator()<3>(); break;
            case 4: launch_dot2.template operator()<4>(); break;
            case 5: launch_dot2.template operator()<5>(); break;
            default: launch_dot2.template operator()<6>(); break;
        }
    } else if (M <= 4) {
        const uint32_t uM = static_cast<uint32_t>(M);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<4, true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<4, false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
        }
    } else if (M <= 8) {
        const uint32_t uM = static_cast<uint32_t>(M);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<8, true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<8, false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
        }
    } else if (M <= 12) {
        const uint32_t uM = static_cast<uint32_t>(M);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<12, true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<12, false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
        }
    } else {
        const uint32_t uM = static_cast<uint32_t>(M);
        if (d_logits_out != nullptr) {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<static_cast<int>(kLmHeadArgmaxMaxM), true>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                d_logits_out, ls, stage_vals, stage_idx);
        } else {
            hipLaunchKernelGGL(
                (lm_head_tiered_854_1dispatch_argmax_batched_kernel<static_cast<int>(kLmHeadArgmaxMaxM), false>),
                grid1, block1, 0, stream,
                x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                nullptr, ls, stage_vals, stage_idx);
        }
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const dim3 grid2(static_cast<uint32_t>(M), 1u, 1u);
    const dim3 block2(128u, 1u, 1u);
    hipLaunchKernelGGL(
        lm_head_tiered_654_argmax_stage2_kernel,
        grid2, block2, 0, stream,
        stage_vals, stage_idx, d_argmax_out, banned_tok, banned_tok2);
    return hipGetLastError();
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_dola_apc_m854_kernel(
    const LmHeadTiered654Params& p, const int32_t* d_fwd_perm, const float* d_h1_normed_f32,
    float* d_logits_final, int M, int h_stride_elems, int logits_stride_elems,
    float alpha, float beta, int32_t* d_argmax_out, cudaStream_t stream,
    bool mask_reserved_992_995, int32_t banned_tok, int32_t banned_tok2)
#else
hipError_t launch_dola_apc_m854_kernel(
    const LmHeadTiered654Params& p, const int32_t* d_fwd_perm, const float* d_h1_normed_f32,
    float* d_logits_final, int M, int h_stride_elems, int logits_stride_elems,
    float alpha, float beta, int32_t* d_argmax_out, hipStream_t stream,
    bool mask_reserved_992_995, int32_t banned_tok, int32_t banned_tok2)
#endif
{
    if (!d_fwd_perm || !d_h1_normed_f32 || !d_logits_final || !p.row_sc) return hipErrorInvalidValue;
    if (p.g6_end_wg > p.g5_end_wg || p.g5_end_wg > kLmHeadTotalWgs) return hipErrorInvalidValue;
    if (p.g6_end_wg > 0u && !p.w6_buf) return hipErrorInvalidValue;
    if ((p.g5_end_wg - p.g6_end_wg) > 0u && !p.w5_buf) return hipErrorInvalidValue;
    if ((kLmHeadTotalWgs - p.g5_end_wg) > 0u && !p.w4_buf) return hipErrorInvalidValue;
    if (M < 1 || h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) return hipErrorInvalidValue;
    if (!std::isfinite(alpha) || !std::isfinite(beta) || beta <= 0.0f) return hipErrorInvalidValue;

    const float log_beta = std::log(std::max(beta, 1e-6f));
    hipLaunchKernelGGL(
        dola_apc_m854_kernel,
        dim3(static_cast<uint32_t>(M), 1u, 1u),
        dim3(256u, 1u, 1u),
        0, stream,
        d_h1_normed_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, d_fwd_perm, d_logits_final,
        p.g6_end_wg, p.g5_end_wg,
        static_cast<uint32_t>(h_stride_elems),
        static_cast<uint32_t>(logits_stride_elems),
        alpha, log_beta, d_argmax_out,
        mask_reserved_992_995 ? 1u : 0u,
        banned_tok, banned_tok2);
    return hipGetLastError();
}

namespace {

// W79B Rank #5B: FP16 h_lds + v_dot2_f32_f16 gate for EXL3 draft_head_16k_stage1_kernel.
// Default ON (max logit diff < 1e-3 on parity fixtures, max prob diff < 1e-4, 100% top-1
// agreement on realistic RMSNorm hidden states). Set NEFON_DH16_DOT2=0 for FP32 rollback.
static inline bool dh16_dot2_enabled() noexcept {
    static const bool en = []() {
        const char* s = hf::env::get("NEFON_DH16_DOT2");
        if (s && s[0] != '\0') return draft_head_16k::parse_draft_head_16k_flag(s);
        return true;
    }();
    return en;
}

template <draft_head_16k::WeightFormat FMT, bool DICE_MODE = false>
inline hipError_t launch_dh16_stage1(
    const void* d_weights,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_chunk,
    uint32_t chunk_m,
    uint32_t D,
    uint32_t draft_vocab,
    uint32_t need_prob,
    uint32_t num_part_wgs,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    hipStream_t stream,
    const int32_t* d_early_stop,
    const uint64_t* d_dice_row_seeds = nullptr,
    float dice_inv_temp = 0.0f,
    int dice_pos_offset = 0,
    const float* d_dice_inv_temps = nullptr,
    const int32_t* d_dice_pos_offsets = nullptr,
    int dice_row_seed_stride = 1,
    const float* d_logit_delta = nullptr,
    uint32_t dice_prob_mode = 0u,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u) noexcept
{
    using WF = draft_head_16k::WeightFormat;
    const dim3 block(kDh16ThreadsPerWg, 1u, 1u);
    if (chunk_m == 1u) {
        const dim3 grid(num_part_wgs, 1u, 1u);
        if constexpr (FMT == WF::Exl3_6b || FMT == WF::Exl3_5b || FMT == WF::Exl3_4b) {
            if (dh16_dot2_enabled() && D <= kDh16HdsCap && (D & 255u) == 0u) {
                hipLaunchKernelGGL(
                    (draft_head_16k_stage1_kernel<FMT, DICE_MODE, true>), grid, block, 0, stream,
                    d_weights, d_row_scale, d_local_to_global, d_h_chunk,
                    D, draft_vocab, need_prob, num_part_wgs,
                    mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
                    d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
                    d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                return hipGetLastError();
            }
        }
        hipLaunchKernelGGL(
            (draft_head_16k_stage1_kernel<FMT, DICE_MODE, false>), grid, block, 0, stream,
            d_weights, d_row_scale, d_local_to_global, d_h_chunk,
            D, draft_vocab, need_prob, num_part_wgs,
            mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
            d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
            d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, dice_prob_mode,
            d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
        return hipGetLastError();
    }
    if (chunk_m <= 4u) {
        const dim3 grid(num_part_wgs, 1u, 1u);
        if constexpr (DICE_MODE) {
            if (dice_prob_mode != 0u) {
                hipLaunchKernelGGL(
                    (draft_head_16k_stage1_multi_kernel<FMT, 4u, true, true>), grid, block, 0, stream,
                    d_weights, d_row_scale, d_local_to_global, d_h_chunk,
                    chunk_m, D, draft_vocab, need_prob, num_part_wgs,
                    mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
                    d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
                    d_dice_inv_temps, d_dice_pos_offsets, dice_row_seed_stride, d_logit_delta,
                    logit_delta_cols, d_nowait_local_ids, d_nowait_count, d_nowait_strength);
                return hipGetLastError();
            }
        }
        hipLaunchKernelGGL(
            (draft_head_16k_stage1_multi_kernel<FMT, 4u, DICE_MODE, false>), grid, block, 0, stream,
            d_weights, d_row_scale, d_local_to_global, d_h_chunk,
            chunk_m, D, draft_vocab, need_prob, num_part_wgs,
            mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
            d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
            d_dice_inv_temps, d_dice_pos_offsets, dice_row_seed_stride, d_logit_delta,
            logit_delta_cols, d_nowait_local_ids, d_nowait_count, d_nowait_strength);
        return hipGetLastError();
    }
    const dim3 grid(num_part_wgs, (chunk_m + 7u) >> 3, 1u);
    if constexpr (DICE_MODE) {
        if (dice_prob_mode != 0u) {
            hipLaunchKernelGGL(
                (draft_head_16k_stage1_multi_kernel<FMT, 8u, true, true>), grid, block, 0, stream,
                d_weights, d_row_scale, d_local_to_global, d_h_chunk,
                chunk_m, D, draft_vocab, need_prob, num_part_wgs,
                mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
                d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
                d_dice_inv_temps, d_dice_pos_offsets, dice_row_seed_stride, d_logit_delta,
                logit_delta_cols, d_nowait_local_ids, d_nowait_count, d_nowait_strength);
            return hipGetLastError();
        }
    }
    hipLaunchKernelGGL(
        (draft_head_16k_stage1_multi_kernel<FMT, 8u, DICE_MODE, false>), grid, block, 0, stream,
        d_weights, d_row_scale, d_local_to_global, d_h_chunk,
        chunk_m, D, draft_vocab, need_prob, num_part_wgs,
        mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
        d_dice_row_seeds, dice_inv_temp, dice_pos_offset,
        d_dice_inv_temps, d_dice_pos_offsets, dice_row_seed_stride, d_logit_delta,
        logit_delta_cols, d_nowait_local_ids, d_nowait_count, d_nowait_strength);
    return hipGetLastError();
}

}  // namespace

#if defined(cudaError_t) || defined(__CUDACC__)
int launch_draft_head_16k_dice_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    const uint64_t* d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    cudaStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const float* d_dice_inv_temps,
    const int32_t* d_dice_pos_offsets,
    int dice_row_seed_stride,
    const float* d_logit_delta,
    const float* d_dice_min_p_logs,
    float dice_min_p_log,
    uint32_t dice_prob_mode,
    const uint16_t* d_nowait_local_ids,
    const int32_t* d_nowait_count,
    const float* d_nowait_strength,
    uint32_t logit_delta_cols)
#else
int launch_draft_head_16k_dice_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    const uint64_t* d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    hipStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const float* d_dice_inv_temps,
    const int32_t* d_dice_pos_offsets,
    int dice_row_seed_stride,
    const float* d_logit_delta,
    const float* d_dice_min_p_logs,
    float dice_min_p_log,
    uint32_t dice_prob_mode,
    const uint16_t* d_nowait_local_ids,
    const int32_t* d_nowait_count,
    const float* d_nowait_strength,
    uint32_t logit_delta_cols)
#endif
{
    if (d_dice_row_seeds == nullptr) {
        return launch_draft_head_16k_argmax_prob(
            d_weights, format_code, d_row_scale, d_local_to_global,
            d_h_in, M, D, draft_vocab, d_argmax_global_out, d_prob_out,
            stream, mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop, d_logit_delta,
            d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
    }
    using WF = draft_head_16k::WeightFormat;
    if (!d_weights || !d_local_to_global || !d_h_in || !d_argmax_global_out) {
        return -1;
    }
    if (M <= 0 || D <= 0 || draft_vocab <= 0 || dice_row_seed_stride < 0) {
        return -1;
    }
    if (format_code < 0 || !draft_head_16k::is_valid_format_code(static_cast<uint32_t>(format_code))) {
        return -1;
    }
    const WF fmt = static_cast<WF>(static_cast<uint8_t>(format_code));
    if (draft_head_16k::format_has_row_scale(fmt) && !d_row_scale) {
        return -1;
    }
    if (draft_head_16k::format_is_exl3(fmt)) {
        if ((static_cast<uint32_t>(D) & 15u) != 0u || (reinterpret_cast<uintptr_t>(d_weights) & 3u) != 0u) {
            return -1;
        }
    } else if (fmt == WF::Bf16 || fmt == WF::Fp16) {
        if ((reinterpret_cast<uintptr_t>(d_weights) & 1u) != 0u) {
            return -1;
        }
    }

    const uint32_t uD = static_cast<uint32_t>(D);
    const uint32_t uV = static_cast<uint32_t>(draft_vocab);
    const uint32_t need_prob = (d_prob_out != nullptr) ? 1u : 0u;
    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const uint32_t max_useful_wgs = (uV + kDh16RowsPerWg - 1u) / kDh16RowsPerWg;
    const uint32_t num_part_wgs =
        (max_useful_wgs < kDh16MaxPartWgs) ? max_useful_wgs : kDh16MaxPartWgs;

    for (int m_base = 0; m_base < M; m_base += static_cast<int>(kDh16MaxChunkM)) {
        const uint32_t chunk_m = static_cast<uint32_t>(
            (M - m_base < static_cast<int>(kDh16MaxChunkM))
                ? (M - m_base)
                : static_cast<int>(kDh16MaxChunkM));
        const float* h_chunk = d_h_in + static_cast<size_t>(m_base) * static_cast<size_t>(uD);
        int32_t* argmax_chunk = d_argmax_global_out + m_base;
        float* prob_chunk = (d_prob_out != nullptr) ? (d_prob_out + m_base) : nullptr;
        const uint64_t* seed_chunk = d_dice_row_seeds + static_cast<size_t>(m_base) * static_cast<size_t>(dice_row_seed_stride);
        const float* invt_chunk = (d_dice_inv_temps != nullptr) ? (d_dice_inv_temps + m_base) : nullptr;
        const int32_t* poff_chunk = (d_dice_pos_offsets != nullptr) ? (d_dice_pos_offsets + m_base) : nullptr;
        const float* minp_chunk = (d_dice_min_p_logs != nullptr) ? (d_dice_min_p_logs + m_base) : nullptr;
        const uint32_t eff_delta_cols = (logit_delta_cols > 0u) ? logit_delta_cols : uV;
        const float* delta_chunk = (d_logit_delta != nullptr)
            ? (d_logit_delta + static_cast<size_t>(m_base) * static_cast<size_t>(eff_delta_cols))
            : nullptr;
        const int poff_base = dice_pos_offset + m_base;

        hipError_t err = hipErrorInvalidValue;
        switch (fmt) {
            case WF::Bf16:
                err = launch_dh16_stage1<WF::Bf16, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Fp16:
                err = launch_dh16_stage1<WF::Fp16, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Int8:
                err = launch_dh16_stage1<WF::Int8, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Fp8E4M3:
                err = launch_dh16_stage1<WF::Fp8E4M3, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Fp8E5M2:
                err = launch_dh16_stage1<WF::Fp8E5M2, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Exl3_6b:
                err = launch_dh16_stage1<WF::Exl3_6b, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Exl3_5b:
                err = launch_dh16_stage1<WF::Exl3_5b, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Exl3_4b:
                err = launch_dh16_stage1<WF::Exl3_4b, true>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk, chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    seed_chunk, dice_inv_temp, poff_base, invt_chunk, poff_chunk, dice_row_seed_stride, delta_chunk, dice_prob_mode,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
        }
        if (err != hipSuccess) {
            return -1;
        }
        hipLaunchKernelGGL(
            draft_head_16k_dice_stage2_kernel,
            dim3(chunk_m, 1u, 1u),
            dim3(kWaveSize, 1u, 1u),
            0, stream,
            num_part_wgs, need_prob, argmax_chunk, prob_chunk, d_early_stop,
            invt_chunk, dice_inv_temp, minp_chunk, dice_min_p_log, dice_prob_mode);
        if (hipGetLastError() != hipSuccess) {
            return -1;
        }
    }
    return 0;
}

#if defined(cudaError_t) || defined(__CUDACC__)
int launch_draft_head_16k_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    cudaStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const float* d_logit_delta,
    const uint16_t* d_nowait_local_ids,
    const int32_t* d_nowait_count,
    const float* d_nowait_strength,
    uint32_t logit_delta_cols)
#else
int launch_draft_head_16k_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    hipStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const float* d_logit_delta,
    const uint16_t* d_nowait_local_ids,
    const int32_t* d_nowait_count,
    const float* d_nowait_strength,
    uint32_t logit_delta_cols)
#endif
{
    using WF = draft_head_16k::WeightFormat;
    if (!d_weights || !d_local_to_global || !d_h_in || !d_argmax_global_out) {
        return -1;
    }
    if (M <= 0 || D <= 0 || draft_vocab <= 0) {
        return -1;
    }
    if (format_code < 0 || !draft_head_16k::is_valid_format_code(static_cast<uint32_t>(format_code))) {
        return -1;
    }
    const WF fmt = static_cast<WF>(static_cast<uint8_t>(format_code));
    if (draft_head_16k::format_has_row_scale(fmt) && !d_row_scale) {
        return -1;
    }
    if (draft_head_16k::format_is_exl3(fmt)) {
        if ((static_cast<uint32_t>(D) & 15u) != 0u) {
            return -1;
        }
        if ((reinterpret_cast<uintptr_t>(d_weights) & 3u) != 0u) {
            return -1;
        }
    } else if (fmt == WF::Bf16 || fmt == WF::Fp16) {
        if ((reinterpret_cast<uintptr_t>(d_weights) & 1u) != 0u) {
            return -1;
        }
    }

    const uint32_t uD = static_cast<uint32_t>(D);
    const uint32_t uV = static_cast<uint32_t>(draft_vocab);
    const uint32_t need_prob = (d_prob_out != nullptr) ? 1u : 0u;
    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const uint32_t max_useful_wgs = (uV + kDh16RowsPerWg - 1u) / kDh16RowsPerWg;
    const uint32_t num_part_wgs =
        (max_useful_wgs < kDh16MaxPartWgs) ? max_useful_wgs : kDh16MaxPartWgs;

    for (int m_base = 0; m_base < M; m_base += static_cast<int>(kDh16MaxChunkM)) {
        const uint32_t chunk_m = static_cast<uint32_t>(
            (M - m_base < static_cast<int>(kDh16MaxChunkM))
                ? (M - m_base)
                : static_cast<int>(kDh16MaxChunkM));
        const float* h_chunk = d_h_in + static_cast<size_t>(m_base) * static_cast<size_t>(uD);
        int32_t* argmax_chunk = d_argmax_global_out + m_base;
        float* prob_chunk = (d_prob_out != nullptr) ? (d_prob_out + m_base) : nullptr;
        const uint32_t eff_delta_cols = (logit_delta_cols > 0u) ? logit_delta_cols : uV;
        const float* delta_chunk = (d_logit_delta != nullptr)
            ? (d_logit_delta + static_cast<size_t>(m_base) * static_cast<size_t>(eff_delta_cols))
            : nullptr;

        hipError_t err = hipErrorInvalidValue;
        switch (fmt) {
            case WF::Bf16:
                err = launch_dh16_stage1<WF::Bf16>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Fp16:
                err = launch_dh16_stage1<WF::Fp16>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Int8:
                err = launch_dh16_stage1<WF::Int8>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Fp8E4M3:
                err = launch_dh16_stage1<WF::Fp8E4M3>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Fp8E5M2:
                err = launch_dh16_stage1<WF::Fp8E5M2>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Exl3_6b:
                err = launch_dh16_stage1<WF::Exl3_6b>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Exl3_5b:
                err = launch_dh16_stage1<WF::Exl3_5b>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
            case WF::Exl3_4b:
                err = launch_dh16_stage1<WF::Exl3_4b>(
                    d_weights, d_row_scale, d_local_to_global, h_chunk,
                    chunk_m, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, stream, d_early_stop,
                    nullptr, 0.0f, 0, nullptr, nullptr, 1, delta_chunk, 0u,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
                break;
        }
        if (err != hipSuccess) {
            return -1;
        }
        hipLaunchKernelGGL(
            draft_head_16k_stage2_kernel,
            dim3(chunk_m, 1u, 1u),
            dim3(kWaveSize, 1u, 1u),
            0, stream,
            num_part_wgs, need_prob, argmax_chunk, prob_chunk, d_early_stop);
        if (hipGetLastError() != hipSuccess) {
            return -1;
        }
    }
    return 0;
}

template <draft_head_16k::WeightFormat FMT, bool DICE_MODE>
static inline hipError_t launch_dh16_fused_m1_dispatch(
    const void* d_weights, const float* d_row_scale, const uint32_t* d_local_to_global,
    const float* d_h_in, uint32_t uD, uint32_t uV, uint32_t need_prob, uint32_t num_part_wgs,
    uint32_t uMaskRes, int32_t banned_tok, int32_t banned_tok2, hipStream_t stream,
    const int32_t* d_early_stop, const uint64_t* d_dice_row_seeds, float dice_inv_temp,
    int dice_pos_offset, const float* d_dice_inv_temps, const int32_t* d_dice_pos_offsets,
    const float* d_logit_delta, const float* d_dice_min_p_logs, float dice_min_p_log,
    uint32_t dice_prob_mode, int32_t* d_argmax_global_out, float* d_prob_out,
    int32_t* d_ctrl_stop, int32_t* d_ctrl_n_emit, int32_t* d_ctrl_steps_run, float* d_ctrl_cum_prob,
    int step_d, int k_steps, bool bellman_mode, float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u,
    float* d_entropy_out = nullptr) noexcept
{
    using WF = draft_head_16k::WeightFormat;
    if (num_part_wgs == 0u) return hipErrorInvalidValue;
    const dim3 grid(num_part_wgs, 1u, 1u);
    const dim3 block(kDh16ThreadsPerWg, 1u, 1u);
    const bool track_h = (d_entropy_out != nullptr && need_prob != 0u);
    if constexpr (FMT == WF::Exl3_6b || FMT == WF::Exl3_5b || FMT == WF::Exl3_4b) {
        if (dh16_dot2_enabled() && uD <= kDh16HdsCap && (uD & 255u) == 0u) {
            if (track_h) {
                hipLaunchKernelGGL(
                    (draft_head_16k_m1_fused_stage12_kernel<FMT, DICE_MODE, true, true>), grid, block, 0, stream,
                    d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, d_early_stop, d_dice_row_seeds, dice_inv_temp,
                    dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta,
                    d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out,
                    d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob,
                    step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out);
            } else {
                hipLaunchKernelGGL(
                    (draft_head_16k_m1_fused_stage12_kernel<FMT, DICE_MODE, true, false>), grid, block, 0, stream,
                    d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs,
                    uMaskRes, banned_tok, banned_tok2, d_early_stop, d_dice_row_seeds, dice_inv_temp,
                    dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta,
                    d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out,
                    d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob,
                    step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0,
                    d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, nullptr);
            }
            return hipGetLastError();
        }
    }
    if (track_h) {
        hipLaunchKernelGGL(
            (draft_head_16k_m1_fused_stage12_kernel<FMT, DICE_MODE, false, true>), grid, block, 0, stream,
            d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs,
            uMaskRes, banned_tok, banned_tok2, d_early_stop, d_dice_row_seeds, dice_inv_temp,
            dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta,
            d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out,
            d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob,
            step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0,
            d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out);
    } else {
        hipLaunchKernelGGL(
            (draft_head_16k_m1_fused_stage12_kernel<FMT, DICE_MODE, false, false>), grid, block, 0, stream,
            d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs,
            uMaskRes, banned_tok, banned_tok2, d_early_stop, d_dice_row_seeds, dice_inv_temp,
            dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta,
            d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out,
            d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob,
            step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0,
            d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, nullptr);
    }
    return hipGetLastError();
}

int launch_draft_head_16k_argmax_prob_fused_m1(
    const void* d_weights, int format_code, const float* d_row_scale, const uint32_t* d_local_to_global,
    const float* d_h_in, int D, int draft_vocab, int32_t* d_argmax_global_out, float* d_prob_out,
    hipStream_t stream, bool mask_reserved_992_995, int32_t banned_tok, int32_t banned_tok2,
    const int32_t* d_early_stop, const float* d_logit_delta,
    int32_t* d_ctrl_stop, int32_t* d_ctrl_n_emit, int32_t* d_ctrl_steps_run, float* d_ctrl_cum_prob,
    int step_d, int k_steps, bool bellman_mode, float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0,
    const uint16_t* d_nowait_local_ids, const int32_t* d_nowait_count, const float* d_nowait_strength,
    uint32_t logit_delta_cols, float* d_entropy_out)
{
    using WF = draft_head_16k::WeightFormat;
    if (!d_weights || !d_local_to_global || !d_h_in || !d_argmax_global_out || D <= 0 || draft_vocab <= 0) return -1;
    if (d_ctrl_stop != nullptr && (!d_prob_out || !d_ctrl_n_emit || !d_ctrl_steps_run || !d_ctrl_cum_prob)) return -1;
    if (format_code < 0 || !draft_head_16k::is_valid_format_code(static_cast<uint32_t>(format_code))) return -1;
    const WF fmt = static_cast<WF>(static_cast<uint8_t>(format_code));
    if (draft_head_16k::format_has_row_scale(fmt) && !d_row_scale) return -1;
    if (draft_head_16k::format_is_exl3(fmt)) {
        if ((static_cast<uint32_t>(D) & 15u) != 0u || (reinterpret_cast<uintptr_t>(d_weights) & 3u) != 0u) return -1;
    } else if ((fmt == WF::Bf16 || fmt == WF::Fp16) && (reinterpret_cast<uintptr_t>(d_weights) & 1u) != 0u) {
        return -1;
    }
    const uint32_t uD = static_cast<uint32_t>(D), uV = static_cast<uint32_t>(draft_vocab);
    const uint32_t need_prob = (d_prob_out != nullptr) ? 1u : 0u;
    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const uint32_t max_wgs = (uV + kDh16RowsPerWg - 1u) / kDh16RowsPerWg;
    const uint32_t num_part_wgs = (max_wgs < kDh16MaxPartWgs) ? max_wgs : kDh16MaxPartWgs;
    hipError_t err = hipErrorInvalidValue;
    switch (fmt) {
        case WF::Bf16:    err = launch_dh16_fused_m1_dispatch<WF::Bf16, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Fp16:    err = launch_dh16_fused_m1_dispatch<WF::Fp16, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Int8:    err = launch_dh16_fused_m1_dispatch<WF::Int8, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Fp8E4M3: err = launch_dh16_fused_m1_dispatch<WF::Fp8E4M3, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Fp8E5M2: err = launch_dh16_fused_m1_dispatch<WF::Fp8E5M2, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Exl3_6b: err = launch_dh16_fused_m1_dispatch<WF::Exl3_6b, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Exl3_5b: err = launch_dh16_fused_m1_dispatch<WF::Exl3_5b, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Exl3_4b: err = launch_dh16_fused_m1_dispatch<WF::Exl3_4b, false>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, nullptr, -__builtin_huge_valf(), 0u, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
    }
    return (err == hipSuccess) ? 0 : -1;
}

int launch_draft_head_16k_dice_argmax_prob_fused_m1(
    const void* d_weights, int format_code, const float* d_row_scale, const uint32_t* d_local_to_global,
    const float* d_h_in, int D, int draft_vocab, int32_t* d_argmax_global_out, float* d_prob_out,
    const uint64_t* d_dice_row_seeds, float dice_inv_temp, int dice_pos_offset, hipStream_t stream,
    bool mask_reserved_992_995, int32_t banned_tok, int32_t banned_tok2, const int32_t* d_early_stop,
    const float* d_dice_inv_temps, const int32_t* d_dice_pos_offsets, const float* d_logit_delta,
    const float* d_dice_min_p_logs, float dice_min_p_log, uint32_t dice_prob_mode,
    int32_t* d_ctrl_stop, int32_t* d_ctrl_n_emit, int32_t* d_ctrl_steps_run, float* d_ctrl_cum_prob,
    int step_d, int k_steps, bool bellman_mode, float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0,
    const uint16_t* d_nowait_local_ids, const int32_t* d_nowait_count, const float* d_nowait_strength,
    uint32_t logit_delta_cols, float* d_entropy_out)
{
    if (d_dice_row_seeds == nullptr) {
        return launch_draft_head_16k_argmax_prob_fused_m1(
            d_weights, format_code, d_row_scale, d_local_to_global, d_h_in, D, draft_vocab,
            d_argmax_global_out, d_prob_out, stream, mask_reserved_992_995, banned_tok, banned_tok2,
            d_early_stop, d_logit_delta, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob,
            step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0,
            d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out);
    }
    using WF = draft_head_16k::WeightFormat;
    if (!d_weights || !d_local_to_global || !d_h_in || !d_argmax_global_out || D <= 0 || draft_vocab <= 0) return -1;
    if (d_ctrl_stop != nullptr && (!d_prob_out || !d_ctrl_n_emit || !d_ctrl_steps_run || !d_ctrl_cum_prob)) return -1;
    if (format_code < 0 || !draft_head_16k::is_valid_format_code(static_cast<uint32_t>(format_code))) return -1;
    const WF fmt = static_cast<WF>(static_cast<uint8_t>(format_code));
    if (draft_head_16k::format_has_row_scale(fmt) && !d_row_scale) return -1;
    if (draft_head_16k::format_is_exl3(fmt)) {
        if ((static_cast<uint32_t>(D) & 15u) != 0u || (reinterpret_cast<uintptr_t>(d_weights) & 3u) != 0u) return -1;
    } else if ((fmt == WF::Bf16 || fmt == WF::Fp16) && (reinterpret_cast<uintptr_t>(d_weights) & 1u) != 0u) {
        return -1;
    }
    const uint32_t uD = static_cast<uint32_t>(D), uV = static_cast<uint32_t>(draft_vocab);
    const uint32_t need_prob = (d_prob_out != nullptr) ? 1u : 0u;
    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const uint32_t max_wgs = (uV + kDh16RowsPerWg - 1u) / kDh16RowsPerWg;
    const uint32_t num_part_wgs = (max_wgs < kDh16MaxPartWgs) ? max_wgs : kDh16MaxPartWgs;
    hipError_t err = hipErrorInvalidValue;
    switch (fmt) {
        case WF::Bf16:    err = launch_dh16_fused_m1_dispatch<WF::Bf16, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Fp16:    err = launch_dh16_fused_m1_dispatch<WF::Fp16, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Int8:    err = launch_dh16_fused_m1_dispatch<WF::Int8, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Fp8E4M3: err = launch_dh16_fused_m1_dispatch<WF::Fp8E4M3, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Fp8E5M2: err = launch_dh16_fused_m1_dispatch<WF::Fp8E5M2, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Exl3_6b: err = launch_dh16_fused_m1_dispatch<WF::Exl3_6b, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Exl3_5b: err = launch_dh16_fused_m1_dispatch<WF::Exl3_5b, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
        case WF::Exl3_4b: err = launch_dh16_fused_m1_dispatch<WF::Exl3_4b, true>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_dice_row_seeds, dice_inv_temp, dice_pos_offset, d_dice_inv_temps, d_dice_pos_offsets, d_logit_delta, d_dice_min_p_logs, dice_min_p_log, dice_prob_mode, d_argmax_global_out, d_prob_out, d_ctrl_stop, d_ctrl_n_emit, d_ctrl_steps_run, d_ctrl_cum_prob, step_d, k_steps, bellman_mode, spec_min, spec_chain1, spec_chain2, gate_a, gate_b0, spec_always_d0, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols, d_entropy_out); break;
    }
    return (err == hipSuccess) ? 0 : -1;
}

template <draft_head_16k::WeightFormat FMT>
inline hipError_t launch_dh16_stage1_top2(
    const void* d_weights,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    uint32_t D,
    uint32_t draft_vocab,
    uint32_t need_prob,
    uint32_t num_part_wgs,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    hipStream_t stream,
    const int32_t* d_early_stop,
    const float* d_logit_delta,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u) noexcept
{
    using WF = draft_head_16k::WeightFormat;
    if (num_part_wgs == 0u) return hipErrorInvalidValue;
    const dim3 grid(num_part_wgs, 1u, 1u);
    const dim3 block(kDh16ThreadsPerWg, 1u, 1u);
    if constexpr (FMT == WF::Exl3_6b || FMT == WF::Exl3_5b || FMT == WF::Exl3_4b) {
        if (dh16_dot2_enabled() && D <= kDh16HdsCap && (D & 255u) == 0u) {
            hipLaunchKernelGGL(
                (draft_head_16k_stage1_kernel<FMT, false, true, true>), grid, block, 0, stream,
                d_weights, d_row_scale, d_local_to_global, d_h_in,
                D, draft_vocab, need_prob, num_part_wgs,
                mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
                nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, 0u,
                d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            return hipGetLastError();
        }
    }
    hipLaunchKernelGGL(
        (draft_head_16k_stage1_kernel<FMT, false, false, true>), grid, block, 0, stream,
        d_weights, d_row_scale, d_local_to_global, d_h_in,
        D, draft_vocab, need_prob, num_part_wgs,
        mask_reserved_992_995, banned_tok, banned_tok2, d_early_stop,
        nullptr, 0.0f, 0, nullptr, nullptr, d_logit_delta, 0u,
        d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
    return hipGetLastError();
}

#if defined(cudaError_t) || defined(__CUDACC__)
int launch_draft_head_16k_argmax_top2_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax1_global_out,
    float* d_prob1_out,
    int32_t* d_argmax2_global_out,
    float* d_prob2_out,
    cudaStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const float* d_logit_delta,
    const uint16_t* d_nowait_local_ids,
    const int32_t* d_nowait_count,
    const float* d_nowait_strength,
    uint32_t logit_delta_cols)
#else
int launch_draft_head_16k_argmax_top2_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax1_global_out,
    float* d_prob1_out,
    int32_t* d_argmax2_global_out,
    float* d_prob2_out,
    hipStream_t stream,
    bool mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    const int32_t* d_early_stop,
    const float* d_logit_delta,
    const uint16_t* d_nowait_local_ids,
    const int32_t* d_nowait_count,
    const float* d_nowait_strength,
    uint32_t logit_delta_cols)
#endif
{
    using WF = draft_head_16k::WeightFormat;
    if (!d_weights || !d_local_to_global || !d_h_in || !d_argmax1_global_out) return -1;
    if (D <= 0 || draft_vocab <= 0) return -1;
    if (format_code < 0 || !draft_head_16k::is_valid_format_code(static_cast<uint32_t>(format_code))) return -1;
    const WF fmt = static_cast<WF>(static_cast<uint8_t>(format_code));
    if (draft_head_16k::format_has_row_scale(fmt) && !d_row_scale) return -1;
    if (draft_head_16k::format_is_exl3(fmt)) {
        if ((static_cast<uint32_t>(D) & 15u) != 0u || (reinterpret_cast<uintptr_t>(d_weights) & 3u) != 0u) return -1;
    } else if (fmt == WF::Bf16 || fmt == WF::Fp16) {
        if ((reinterpret_cast<uintptr_t>(d_weights) & 1u) != 0u) return -1;
    }

    const uint32_t uD = static_cast<uint32_t>(D);
    const uint32_t uV = static_cast<uint32_t>(draft_vocab);
    const uint32_t need_prob = (d_prob1_out != nullptr || d_prob2_out != nullptr) ? 1u : 0u;
    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const uint32_t max_useful_wgs = (uV + kDh16RowsPerWg - 1u) / kDh16RowsPerWg;
    const uint32_t num_part_wgs =
        (max_useful_wgs < kDh16MaxPartWgs) ? max_useful_wgs : kDh16MaxPartWgs;

    hipError_t err = hipErrorInvalidValue;
    switch (fmt) {
        case WF::Bf16:
            err = launch_dh16_stage1_top2<WF::Bf16>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
        case WF::Fp16:
            err = launch_dh16_stage1_top2<WF::Fp16>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
        case WF::Int8:
            err = launch_dh16_stage1_top2<WF::Int8>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
        case WF::Fp8E4M3:
            err = launch_dh16_stage1_top2<WF::Fp8E4M3>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
        case WF::Fp8E5M2:
            err = launch_dh16_stage1_top2<WF::Fp8E5M2>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
        case WF::Exl3_6b:
            err = launch_dh16_stage1_top2<WF::Exl3_6b>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
        case WF::Exl3_5b:
            err = launch_dh16_stage1_top2<WF::Exl3_5b>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
        case WF::Exl3_4b:
            err = launch_dh16_stage1_top2<WF::Exl3_4b>(d_weights, d_row_scale, d_local_to_global, d_h_in, uD, uV, need_prob, num_part_wgs, uMaskRes, banned_tok, banned_tok2, stream, d_early_stop, d_logit_delta, d_nowait_local_ids, d_nowait_count, d_nowait_strength, logit_delta_cols);
            break;
    }
    if (err != hipSuccess) return -1;
    hipLaunchKernelGGL(
        draft_head_16k_stage2_top2_kernel,
        dim3(1u, 1u, 1u),
        dim3(kWaveSize, 1u, 1u),
        0, stream,
        num_part_wgs, need_prob,
        d_argmax1_global_out, d_prob1_out, d_argmax2_global_out, d_prob2_out,
        d_early_stop);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

bool launch_fused_dlc_gemv_lora_w32(const FusedDlcGemvLoraParams& p, StreamHandle stream) {
    if (!validate_fused_dlc_gemv_lora_params(p)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(p.W_stream) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(p.x_in) & 15u) != 0u) {
        return false;
    }
    const dim3 grid((p.M + kFusedDlcRowsPerWg - 1u) / kFusedDlcRowsPerWg, 1u, 1u);
    const dim3 block(kWaveSize, 1u, 1u);
    hipLaunchKernelGGL(
        fused_dlc_gemv_lora_w32_kernel, grid, block, 0, stream,
        reinterpret_cast<const float4*>(p.W_stream),
        reinterpret_cast<const float4*>(p.x_in),
        p.lora_z, p.lora_B, p.y_out,
        p.M, p.k_f4, p.k_stride_f4, p.lora_r);
    return hipGetLastError() == hipSuccess;
}

bool launch_fused_dlc_gemv_lora_f16_w32(const FusedDlcGemvLoraF16Params& p, StreamHandle stream) {
    if (!validate_fused_dlc_gemv_lora_f16_params(p)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(p.W_stream) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(p.x_in) & 15u) != 0u) {
        return false;
    }
    const dim3 grid((p.M + kFusedDlcRowsPerWg - 1u) / kFusedDlcRowsPerWg, 1u, 1u);
    const dim3 block(kWaveSize, 1u, 1u);
    if (p.is_bf16 != 0u) {
        hipLaunchKernelGGL(
            fused_dlc_gemv_lora_f16_w32_kernel<true>, grid, block, 0, stream,
            reinterpret_cast<const uint2*>(p.W_stream),
            reinterpret_cast<const float4*>(p.x_in),
            p.lora_z, p.lora_B, p.y_out,
            p.M, p.k_f4, p.k_stride_f4, p.lora_r);
    } else {
        hipLaunchKernelGGL(
            fused_dlc_gemv_lora_f16_w32_kernel<false>, grid, block, 0, stream,
            reinterpret_cast<const uint2*>(p.W_stream),
            reinterpret_cast<const float4*>(p.x_in),
            p.lora_z, p.lora_B, p.y_out,
            p.M, p.k_f4, p.k_stride_f4, p.lora_r);
    }
    return hipGetLastError() == hipSuccess;
}

// ============================================================================
// Wave-89 T5: M854 int8_sym Zero-LDS Tier-0 LM-Head + Router-PhantomFold INT8
//   Strictly additive kernels: existing 6/5/4 kernels are 100% untouched.
//   - Tier-0 int8_sym: ZERO ring_lds, ZERO wave_barrier, ZERO ds_bpermute,
//     ZERO decode_mul1_f32! Coalesced 16-B (uint4 = 512 B/wave) DLC=1 loads,
//     exact int8 -> half2 via v_perm_b32 + v_pk_add_f16(-1152.0h), and
//     v_dot2_f32_f16 FP32 accumulation.
//   - Router-PhantomFold INT8: 1-launch M=1..6 (+ grid.y for M > 6) coalesced
//     uint4 DLC=1 GEMV with in-WG Rank-1 Mean-Cone restore (56 B LDS -> 16 w/S).
// ============================================================================
namespace {

__device__ __forceinline__ uint4 lm854_buf_load_u128_nt(
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    lm654_buf_rsrc_t rsrc,
    uint32_t voff_bytes,
    uint32_t soff_bytes
#else
    const uint32_t* ptr
#endif
) noexcept {
#if NEFON_LM654_HAS_RAW_BUF_LOAD && __has_builtin(__builtin_amdgcn_raw_buffer_load_b128)
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_t v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff_bytes, soff_bytes, 6);
    return make_uint4(v.x, v.y, v.z, v.w);
#elif NEFON_LM654_HAS_RAW_BUF_LOAD
    const uint2 lo = lm654_buf_load_u64_nt(rsrc, voff_bytes, soff_bytes);
    const uint2 hi = lm654_buf_load_u64_nt(rsrc, voff_bytes + 8u, soff_bytes);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
    // Four explicit scalar uint32_t __builtin_nontemporal_load calls (ROCm 10.3 safe).
    return make_uint4(
        nt_load_u32(ptr + 0u),
        nt_load_u32(ptr + 1u),
        nt_load_u32(ptr + 2u),
        nt_load_u32(ptr + 3u));
#endif
}

// Bit-exact int8x4 -> two packed half2 values (0 rounding error for all [-128, 127]).
//   u_k = uint8_t(q_k) ^ 0x80 = q_k + 128 in [0, 255].
//   0x6400 | u_k represents 1024.0 + u_k = 1152.0 + q_k exactly in IEEE binary16.
//   Adding -1152.0h (0xE480) yields exact half(q_k) with zero v_cvt_f16_i32.
__device__ __forceinline__ void lm854_i8x4_to_h2_pair(
    uint32_t pk, uint32_t& h01, uint32_t& h23) noexcept {
    const uint32_t u = pk ^ 0x80808080u;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    constexpr uint32_t kExp1024 = 0x64006400u;
    const uint32_t raw01 = __builtin_amdgcn_perm(kExp1024, u, 0x07010500u);
    const uint32_t raw23 = __builtin_amdgcn_perm(kExp1024, u, 0x07030502u);
#else
    const uint32_t raw01 = ((u & 0xFFu) | 0x6400u) | ((((u >> 8) & 0xFFu) | 0x6400u) << 16);
    const uint32_t raw23 = (((u >> 16) & 0xFFu) | 0x6400u) | ((((u >> 24) & 0xFFu) | 0x6400u) << 16);
#endif
    constexpr uint32_t kNeg1152Bits = 0xE480E480u;
    const __half2 neg1152 = __builtin_bit_cast(__half2, kNeg1152Bits);
    h01 = __builtin_bit_cast(uint32_t, __hadd2(__builtin_bit_cast(__half2, raw01), neg1152));
    h23 = __builtin_bit_cast(uint32_t, __hadd2(__builtin_bit_cast(__half2, raw23), neg1152));
}

__device__ __forceinline__ float lm854_dot16_i8_h2(
    uint4 qv, uint4 hv0, uint4 hv1, float acc) noexcept {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    lm854_i8x4_to_h2_pair(qv.x, w0, w1);
    lm854_i8x4_to_h2_pair(qv.y, w2, w3);
    lm854_i8x4_to_h2_pair(qv.z, w4, w5);
    lm854_i8x4_to_h2_pair(qv.w, w6, w7);
    acc = lm654_dot2_f16_acc(w0, hv0.x, acc);
    acc = lm654_dot2_f16_acc(w1, hv0.y, acc);
    acc = lm654_dot2_f16_acc(w2, hv0.z, acc);
    acc = lm654_dot2_f16_acc(w3, hv0.w, acc);
    acc = lm654_dot2_f16_acc(w4, hv1.x, acc);
    acc = lm654_dot2_f16_acc(w5, hv1.y, acc);
    acc = lm654_dot2_f16_acc(w6, hv1.z, acc);
    acc = lm654_dot2_f16_acc(w7, hv1.w, acc);
    return acc;
}

__device__ __forceinline__ void lm854_decode_u128_i8_to_h2(
    uint4 qv, uint32_t w[8]) noexcept {
    lm854_i8x4_to_h2_pair(qv.x, w[0], w[1]);
    lm854_i8x4_to_h2_pair(qv.y, w[2], w[3]);
    lm854_i8x4_to_h2_pair(qv.z, w[4], w[5]);
    lm854_i8x4_to_h2_pair(qv.w, w[6], w[7]);
}

__device__ __forceinline__ float lm854_dot16_predecoded_h2(
    const uint32_t w[8], uint4 hv0, uint4 hv1, float acc) noexcept {
    acc = lm654_dot2_f16_acc(w[0], hv0.x, acc);
    acc = lm654_dot2_f16_acc(w[1], hv0.y, acc);
    acc = lm654_dot2_f16_acc(w[2], hv0.z, acc);
    acc = lm654_dot2_f16_acc(w[3], hv0.w, acc);
    acc = lm654_dot2_f16_acc(w[4], hv1.x, acc);
    acc = lm654_dot2_f16_acc(w[5], hv1.y, acc);
    acc = lm654_dot2_f16_acc(w[6], hv1.z, acc);
    acc = lm654_dot2_f16_acc(w[7], hv1.w, acc);
    return acc;
}

// Coalesced zero-LDS Tier-0 int8_sym row dot over D=3,072 (6 x 512 B/wave = 3,072 B exact).
__device__ __forceinline__ float lm854_dot_row_int8_lds_h16(
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    lm654_buf_rsrc_t w8_rsrc,
#else
    const uint32_t* w8_buf,
#endif
    uint32_t srow,
    uint32_t lane,
    const uint16_t* h_lds) noexcept {
    constexpr uint32_t kRowBytes = kLmHeadHiddenDim;          // 3,072 B
    constexpr uint32_t kStrideBytes = kWaveSize * 16u;        // 512 B/wave
    constexpr uint32_t kIters = kRowBytes / kStrideBytes;     // 6
    const uint32_t row_off = lm654_readfirstlane_u32(srow * kRowBytes);
    const uint32_t voff_base = lane << 4;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t d = it * kStrideBytes + voff_base;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const uint4 qv = lm854_buf_load_u128_nt(w8_rsrc, voff_base, row_off + it * kStrideBytes);
#else
        const uint4 qv = lm854_buf_load_u128_nt(w8_buf + ((row_off + d) >> 2));
#endif
        const uint4 hv0 = *reinterpret_cast<const uint4*>(h_lds + d);
        const uint4 hv1 = *reinterpret_cast<const uint4*>(h_lds + d + 8u);
        acc = lm854_dot16_i8_h2(qv, hv0, hv1, acc);
    }
    return acc;
}

// Kernel 5A: M854 int8_sym 1-dispatch (1,152 WGs x 128 thr)
//   Tier-0: zero-LDS coalesced uint4 int8_sym (no ring_lds, no wave barrier, no mul1).
//   Tier-5/4: exact mirror of lm_head_tiered_654_1dispatch_kernel.
__global__ void __launch_bounds__(128)
lm_head_tiered_854_int8sym_1dispatch_kernel(
    const uint16_t* __restrict__ h_in_f16,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;

    __shared__ alignas(16) uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier5WordsPerRing + 1u)];

    for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
        h_lds[i] = h_in_f16[i];
    }
    __syncthreads();

    uint32_t* my_ring = ring_lds + wave * (kTier5WordsPerRing + 1u);
    const uint32_t row_base = lm654_readfirstlane_u32(
        wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

    if (wg_id < g8_end_wg) {
        // ---- TIER 8 (int8_sym): ZERO ring_lds, ZERO wave_barrier, ZERO mul1 ----
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w8_rsrc = lm654_make_buf_rsrc(w8_buf);
#endif
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            float acc = lm854_dot_row_int8_lds_h16(w8_rsrc, srow, lane, h_lds);
#else
            float acc = lm854_dot_row_int8_lds_h16(w8_buf, srow, lane, h_lds);
#endif
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    } else if (wg_id < g5_end_wg) {
        const uint32_t tier_base = g8_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w5_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier5WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 8u) my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                if (lane == 0u) my_ring[40u] = w0;
                __builtin_amdgcn_wave_barrier();

                const uint32_t bit0 = lane * 40u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m20 = __builtin_amdgcn_alignbit(hi, lo, 20u);

                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 5u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 10u, 16u);
                s[3] = __builtin_amdgcn_ubfe(lo, 15u, 16u);
                s[4] = m20 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m20, 5u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m20, 10u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m20, 15u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    } else {
        const uint32_t tier_base = g5_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                const uint32_t* rp = w4_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier4WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane == 0u) my_ring[32u] = w0;
                __builtin_amdgcn_wave_barrier();

                const uint32_t u0 = my_ring[lane];
                const uint32_t u1 = my_ring[lane + 1u];
                const uint32_t m16 = __builtin_amdgcn_alignbit(u1, u0, 16u);

                uint32_t s[8];
                s[0] = u0 & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(u0, 4u, 16u);
                s[2] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
                s[3] = __builtin_amdgcn_ubfe(u0, 12u, 16u);
                s[4] = m16 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m16, 4u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m16, 8u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m16, 12u, 16u);

                const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + lane * 8u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
                const uint32_t orig_id = nt_load_u32(inv_perm + srow);
                logits[orig_id] = acc * nt_load_f32(row_sc + srow);
            }
        }
    }
}

// Kernel 5B: M854 int8_sym Top-8 M=1 draft head (ZERO ring_lds, ZERO wave_barrier!)
__global__ void __launch_bounds__(128)
lm_head_tiered_854_int8sym_top8_m1_kernel(
    const uint16_t* __restrict__ h_in_f16,
    const uint32_t* __restrict__ w8_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits,
    const int32_t* __restrict__ d_early_stop)
{
    if (d_early_stop != nullptr && dh16_early_stopped(d_early_stop)) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;

    __shared__ alignas(16) uint16_t h_lds[kLmHeadHiddenDim]; // 6,144 B total (16 waves/SIMD!)
    for (uint32_t i = tid; i < kLmHeadHiddenDim; i += kLmHeadRowsPerWg) {
        h_lds[i] = h_in_f16[i];
    }
    __syncthreads();

    const uint32_t row_base = lm654_readfirstlane_u32(
        wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t w8_rsrc = lm654_make_buf_rsrc(w8_buf);
#endif
    for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
        const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        float acc = lm854_dot_row_int8_lds_h16(w8_rsrc, srow, lane, h_lds);
#else
        float acc = lm854_dot_row_int8_lds_h16(w8_buf, srow, lane, h_lds);
#endif
        acc = wave32_sum_reduce(acc);
        if (lane == 0u) {
            const uint32_t orig_id = nt_load_u32(inv_perm + srow);
            logits[orig_id] = acc * nt_load_f32(row_sc + srow);
        }
    }
}

// Kernel 5C: M854 int8_sym batched (M=2..17, also used for top8_only when grid=g8_end_wg)
template <int BM>
__global__ void __launch_bounds__(128)
lm_head_tiered_854_int8sym_batched_kernel(
    const uint16_t* __restrict__ h_in_f16,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    float* __restrict__ logits,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    const int32_t* __restrict__ d_early_stop)
{
    static_assert(BM > 0 && BM <= static_cast<int>(kLmHeadMaxBatchM));
    if (d_early_stop != nullptr && dh16_early_stopped(d_early_stop)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadWeightsPerRing];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier5WordsPerRing + 1u)];

    uint32_t* my_ring = ring_lds + wave * (kTier5WordsPerRing + 1u);
    const uint32_t row_base = lm654_readfirstlane_u32(
        wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

    auto stage_ring = [&](uint32_t r) {
        const uint32_t h_off = r * kLmHeadWeightsPerRing;
        for (uint32_t m = 0u; m < uM; ++m) {
            const uint16_t* hm = h_in_f16 + static_cast<size_t>(m) * h_stride + h_off;
            h_lds[m][tid] = hm[tid];
            h_lds[m][tid + 128u] = hm[tid + 128u];
        }
        __syncthreads();
    };

    auto store_row = [&](uint32_t srow, const float acc[BM]) {
        uint32_t orig_id = 0u;
        float sc = 0.0f;
        if (lane == 0u) {
            orig_id = nt_load_u32(inv_perm + srow);
            sc = nt_load_f32(row_sc + srow);
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                const float s_m = wave32_sum_reduce(acc[m]);
                if (lane == 0u) logits[static_cast<size_t>(m) * l_stride + orig_id] = s_m * sc;
            }
        }
    };

    if (wg_id < g8_end_wg) {
        // Zero ring_lds, zero wave_barrier: load 8 int8/lane per 256-wt ring (uint2 coalesced).
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                const uint32_t* rp = w8_buf + (static_cast<size_t>(srow) * kLmHeadRingsPerRow + r) *
                                                  kTier8WordsPerRing;
                const uint2 q2 = nt_load_u2(reinterpret_cast<const uint2*>(rp + lane * 2u));
                uint32_t w0, w1, w2, w3;
                lm854_i8x4_to_h2_pair(q2.x, w0, w1);
                lm854_i8x4_to_h2_pair(q2.y, w2, w3);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m < uM) {
                        const uint4 hv = *reinterpret_cast<const uint4*>(&h_lds[m][col8]);
                        acc[m] = lm654_dot2_f16_acc(w0, hv.x, acc[m]);
                        acc[m] = lm654_dot2_f16_acc(w1, hv.y, acc[m]);
                        acc[m] = lm654_dot2_f16_acc(w2, hv.z, acc[m]);
                        acc[m] = lm654_dot2_f16_acc(w3, hv.w, acc[m]);
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) __syncthreads();
            }
            store_row(srow, acc);
        }
    } else if (wg_id < g5_end_wg) {
        const uint32_t tier_base = g8_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                const uint32_t* rp = w5_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier5WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane < 8u) my_ring[32u + lane] = nt_load_u32(rp + 32u + lane);
                if (lane == 0u) my_ring[40u] = w0;
                __builtin_amdgcn_wave_barrier();
                const uint32_t bit0 = lane * 40u;
                const uint32_t idx0 = bit0 >> 5;
                const uint32_t sh = bit0 & 31u;
                const uint32_t u0 = my_ring[idx0];
                const uint32_t u1 = my_ring[idx0 + 1u];
                const uint32_t u2 = my_ring[idx0 + 2u];
                const uint32_t lo = __builtin_amdgcn_alignbit(u1, u0, sh);
                const uint32_t hi = __builtin_amdgcn_alignbit(u2, u1, sh);
                const uint32_t m20 = __builtin_amdgcn_alignbit(hi, lo, 20u);
                uint32_t s[8];
                s[0] = lo & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(lo, 5u, 16u);
                s[2] = __builtin_amdgcn_ubfe(lo, 10u, 16u);
                s[3] = __builtin_amdgcn_ubfe(lo, 15u, 16u);
                s[4] = m20 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m20, 5u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m20, 10u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m20, 15u, 16u);
                float w[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) w[k] = decode_mul1_f32(s[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m < uM) {
                        const uint16_t* hr = &h_lds[m][col8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[m] = __fmaf_rn(w[k], f16_bits_to_f32_dev(hr[k]), acc[m]);
                        }
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) __syncthreads();
            }
            store_row(srow, acc);
        }
    } else {
        const uint32_t tier_base = g5_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = row_base + j;
            const uint32_t lrow = srow - tier_base;
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                const uint32_t* rp = w4_buf + (static_cast<size_t>(lrow) * kLmHeadRingsPerRow + r) *
                                                  kTier4WordsPerRing;
                const uint32_t w0 = nt_load_u32(rp + lane);
                my_ring[lane] = w0;
                if (lane == 0u) my_ring[32u] = w0;
                __builtin_amdgcn_wave_barrier();
                const uint32_t u0 = my_ring[lane];
                const uint32_t u1 = my_ring[lane + 1u];
                const uint32_t m16 = __builtin_amdgcn_alignbit(u1, u0, 16u);
                uint32_t s[8];
                s[0] = u0 & 0xFFFFu;
                s[1] = __builtin_amdgcn_ubfe(u0, 4u, 16u);
                s[2] = __builtin_amdgcn_ubfe(u0, 8u, 16u);
                s[3] = __builtin_amdgcn_ubfe(u0, 12u, 16u);
                s[4] = m16 & 0xFFFFu;
                s[5] = __builtin_amdgcn_ubfe(m16, 4u, 16u);
                s[6] = __builtin_amdgcn_ubfe(m16, 8u, 16u);
                s[7] = __builtin_amdgcn_ubfe(m16, 12u, 16u);
                float w[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) w[k] = decode_mul1_f32(s[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m < uM) {
                        const uint16_t* hr = &h_lds[m][col8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[m] = __fmaf_rn(w[k], f16_bits_to_f32_dev(hr[k]), acc[m]);
                        }
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) __syncthreads();
            }
            store_row(srow, acc);
        }
    }
}

// Kernel 5D: M854 int8_sym Zero-LDS 2-Row Ping-Pong Fast Argmax dot2 (BM=1..6, 256 thr)
//   Tier-0 (wg_id < g8_end_wg): ZERO ring_lds, ZERO ds_bpermute, ZERO wave_barrier,
//   ZERO decode_mul1_f32! Coalesced uint4 (16 B/lane = 512 B/wave, 6 iters/row)
//   2-row ping-pong loads -> v_perm_b32 + v_pk_add_f16 -> v_dot2_f32_f16.
//   Tier-5/4: exact zero-LDS sibling of lm_head_tiered_654_fast_argmax_dot2_kernel.
template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256)
lm_head_tiered_854_int8sym_fast_argmax_dot2_kernel(
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,
    int32_t* __restrict__ d_stage_idx)
{
    static_assert(BM >= 1 && BM <= 6, "BM must be in [1, 6]");
    constexpr uint32_t kDot2WavesPerWg = 8u;
    constexpr uint32_t kDot2BlockSize = kDot2WavesPerWg * 32u; // 256
    constexpr uint32_t kDot2RowsPerWave = kLmHeadRowsPerWg / kDot2WavesPerWg; // 16
    constexpr uint32_t kF4PerThread = (kLmHeadHiddenDim / 4u) / kDot2BlockSize; // 3

    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane << 3;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadHiddenDim];
    __shared__ float s_wmax[BM][kDot2WavesPerWg];
    __shared__ int32_t s_widx[BM][kDot2WavesPerWg];

    const uint32_t tid_u = tid & (kDot2BlockSize - 1u);
    if constexpr (BM > 4) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            float4 vm[kF4PerThread];
            const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
            #pragma unroll
            for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                const uint32_t idx = k * kDot2BlockSize + tid_u;
                __builtin_memcpy(&vm[k], xm + (idx << 2), sizeof(float4));
            }
            uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
            #pragma unroll
            for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                const uint32_t idx = k * kDot2BlockSize + tid_u;
                h4[idx] = make_uint2(
                    lm654_f32x2_to_f16x2_bits(vm[k].x, vm[k].y),
                    lm654_f32x2_to_f16x2_bits(vm[k].z, vm[k].w));
            }
        }
    } else {
        float4 v[BM][kF4PerThread];
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * h_stride;
            #pragma unroll
            for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                const uint32_t idx = k * kDot2BlockSize + tid_u;
                __builtin_memcpy(&v[m][k], xm + (idx << 2), sizeof(float4));
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            uint2* h4 = reinterpret_cast<uint2*>(h_lds[m]);
            #pragma unroll
            for (uint32_t k = 0u; k < kF4PerThread; ++k) {
                const uint32_t idx = k * kDot2BlockSize + tid_u;
                h4[idx] = make_uint2(
                    lm654_f32x2_to_f16x2_bits(v[m][k].x, v[m][k].y),
                    lm654_f32x2_to_f16x2_bits(v[m][k].z, v[m][k].w));
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s_wmax[m][wave] = -FLT_MAX;
            s_widx[m][wave] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const uint32_t row_base = lm654_readfirstlane_u32(
        wg_id * kLmHeadRowsPerWg + wave * kDot2RowsPerWave);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t inv_rsrc = lm654_make_buf_rsrc(inv_perm);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
#endif

    auto finish_pair = [&](uint32_t srow0, uint32_t srow1,
                           const float acc0[BM], const float acc1[BM]) {
        uint32_t orig0 = 0u, orig1 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint32_t off0 = srow0 << 2;
            const uint32_t off1 = srow1 << 2;
            orig0 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off0);
            sc0 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off0));
            orig1 = lm654_buf_load_u32_cached(inv_rsrc, 0u, off1);
            sc1 = __builtin_bit_cast(float, lm654_buf_load_u32_cached(sc_rsrc, 0u, off1));
#else
            orig0 = inv_perm[srow0];
            sc0 = row_sc[srow0];
            orig1 = inv_perm[srow1];
            sc1 = row_sc[srow1];
#endif
        }
        float s0[BM], s1[BM];
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s0[m] = acc0[m];
            s1[m] = acc1[m];
        }
        auto swiz_step = [&]<uint32_t PAT>() {
            float p0[BM], p1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                p0[m] = wave32_xor_f32<PAT>(s0[m]);
                p1[m] = wave32_xor_f32<PAT>(s1[m]);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                s0[m] += p0[m];
                s1[m] += p1[m];
            }
        };
        swiz_step.template operator()<0x041Fu>();
        swiz_step.template operator()<0x081Fu>();
        swiz_step.template operator()<0x101Fu>();
        swiz_step.template operator()<0x201Fu>();
        swiz_step.template operator()<0x401Fu>();
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                const float v0 = s0[m] * sc0;
                const float v1 = s1[m] * sc1;
                if constexpr (WRITE_LOGITS) {
                    const bool r0 = (mask_reserved_992_995 != 0u && orig0 >= 992u && orig0 <= 995u);
                    const bool r1 = (mask_reserved_992_995 != 0u && orig1 >= 992u && orig1 <= 995u);
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig0] = r0 ? -INFINITY : v0;
                    d_logits_out[static_cast<size_t>(m) * l_stride + orig1] = r1 ? -INFINITY : v1;
                }
                float bv = s_wmax[m][wave];
                int32_t bi = s_widx[m][wave];
                lm654_argmax_update(v0, orig0, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                lm654_argmax_update(v1, orig1, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                s_wmax[m][wave] = bv;
                s_widx[m][wave] = bi;
            }
        }
    };

    if (wg_id < g8_end_wg) {
        // ---- TIER 8 (int8_sym): coalesced uint4 2-row ping-pong, ZERO ring_lds/mul1 ----
        constexpr uint32_t kRowBytes = kLmHeadHiddenDim;       // 3,072 B
        constexpr uint32_t kStrideBytes = kWaveSize * 16u;     // 512 B/wave
        constexpr uint32_t kIters = kRowBytes / kStrideBytes;  // 6
        const uint32_t voff = lane << 4;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t w8_src = lm654_make_buf_rsrc(w8_buf);
#endif
        auto consume_i8_pair = [&](uint4 q0, uint4 q1, uint32_t it,
                                   float acc0[BM], float acc1[BM]) {
            const uint32_t h_off = it * kStrideBytes + voff;
            // Process in two 8-weight (uint2) halves so live decoded weight VGPRs match
            // 654_fast_argmax_dot2 (zero spills across BM=1..6, 10..16 w/SIMD!).
            auto dot_half = [&](uint32_t q0a, uint32_t q0b, uint32_t q1a, uint32_t q1b,
                                uint32_t hoff_half) {
                uint32_t w0_0, w0_1, w0_2, w0_3;
                uint32_t w1_0, w1_1, w1_2, w1_3;
                lm854_i8x4_to_h2_pair(q0a, w0_0, w0_1);
                lm854_i8x4_to_h2_pair(q0b, w0_2, w0_3);
                lm854_i8x4_to_h2_pair(q1a, w1_0, w1_1);
                lm854_i8x4_to_h2_pair(q1b, w1_2, w1_3);
                if constexpr (BM > 4) {
                    #pragma unroll
                    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                        const uint4 hvm = *reinterpret_cast<const uint4*>(&h_lds[m][hoff_half]);
                        acc0[m] = lm654_dot2_f16_acc(w0_0, hvm.x, acc0[m]);
                        acc0[m] = lm654_dot2_f16_acc(w0_1, hvm.y, acc0[m]);
                        acc0[m] = lm654_dot2_f16_acc(w0_2, hvm.z, acc0[m]);
                        acc0[m] = lm654_dot2_f16_acc(w0_3, hvm.w, acc0[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_0, hvm.x, acc1[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_1, hvm.y, acc1[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_2, hvm.z, acc1[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_3, hvm.w, acc1[m]);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                    }
                } else {
                    #pragma unroll
                    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                        const uint4 hvm = *reinterpret_cast<const uint4*>(&h_lds[m][hoff_half]);
                        acc0[m] = lm654_dot2_f16_acc(w0_0, hvm.x, acc0[m]);
                        acc0[m] = lm654_dot2_f16_acc(w0_1, hvm.y, acc0[m]);
                        acc0[m] = lm654_dot2_f16_acc(w0_2, hvm.z, acc0[m]);
                        acc0[m] = lm654_dot2_f16_acc(w0_3, hvm.w, acc0[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_0, hvm.x, acc1[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_1, hvm.y, acc1[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_2, hvm.z, acc1[m]);
                        acc1[m] = lm654_dot2_f16_acc(w1_3, hvm.w, acc1[m]);
                    }
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            };
            dot_half(q0.x, q0.y, q1.x, q1.y, h_off);
            dot_half(q0.z, q0.w, q1.z, q1.w, h_off + 8u);
        };

        for (uint32_t j = 0u; j < kDot2RowsPerWave; j += 2u) {
            const uint32_t srow0 = lm654_readfirstlane_u32(row_base + j);
            const uint32_t srow1 = lm654_readfirstlane_u32(srow0 + 1u);
            uint32_t soff0 = lm654_readfirstlane_u32(srow0 * kRowBytes);
            uint32_t soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);
            float acc0[BM], acc1[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            uint4 a0 = lm854_buf_load_u128_nt(w8_src, voff, soff0);
            uint4 a1 = lm854_buf_load_u128_nt(w8_src, voff, soff1);
#else
            uint4 a0 = lm854_buf_load_u128_nt(w8_buf + ((soff0 + voff) >> 2));
            uint4 a1 = lm854_buf_load_u128_nt(w8_buf + ((soff1 + voff) >> 2));
#endif
            soff0 += kStrideBytes;
            soff1 += kStrideBytes;
            uint32_t it = 0u;
            #pragma clang loop unroll(disable)
            for (; it + 2u < kIters; it += 2u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                const uint4 b0 = lm854_buf_load_u128_nt(w8_src, voff, soff0);
                const uint4 b1 = lm854_buf_load_u128_nt(w8_src, voff, soff1);
#else
                const uint4 b0 = lm854_buf_load_u128_nt(w8_buf + ((soff0 + voff) >> 2));
                const uint4 b1 = lm854_buf_load_u128_nt(w8_buf + ((soff1 + voff) >> 2));
#endif
                soff0 += kStrideBytes;
                soff1 += kStrideBytes;
                consume_i8_pair(a0, a1, it, acc0, acc1);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                a0 = lm854_buf_load_u128_nt(w8_src, voff, soff0);
                a1 = lm854_buf_load_u128_nt(w8_src, voff, soff1);
#else
                a0 = lm854_buf_load_u128_nt(w8_buf + ((soff0 + voff) >> 2));
                a1 = lm854_buf_load_u128_nt(w8_buf + ((soff1 + voff) >> 2));
#endif
                soff0 += kStrideBytes;
                soff1 += kStrideBytes;
                consume_i8_pair(b0, b1, it + 1u, acc0, acc1);
            }
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint4 b0 = lm854_buf_load_u128_nt(w8_src, voff, soff0);
            const uint4 b1 = lm854_buf_load_u128_nt(w8_src, voff, soff1);
#else
            const uint4 b0 = lm854_buf_load_u128_nt(w8_buf + ((soff0 + voff) >> 2));
            const uint4 b1 = lm854_buf_load_u128_nt(w8_buf + ((soff1 + voff) >> 2));
#endif
            consume_i8_pair(a0, a1, kIters - 2u, acc0, acc1);
            consume_i8_pair(b0, b1, kIters - 1u, acc0, acc1);
            finish_pair(srow0, srow1, acc0, acc1);
        }
    } else {
        auto run_mul1_tier = [&]<uint32_t BPW>(const uint32_t* w_buf, uint32_t tier_base) {
            constexpr uint32_t kWords = (kLmHeadWeightsPerRing * BPW) / 32u;
            constexpr uint32_t kRingBytes = kWords << 2;
            constexpr uint32_t kRowBytes = kLmHeadRingsPerRow * kRingBytes;
            const Dh16RingPerm<BPW> perm = dh16_make_ring_perm<BPW>(lane);
            const uint32_t voff = (BPW == 4u) ? (perm.load_lane << 2) : (perm.load_lane << 3);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const lm654_buf_rsrc_t w_src = lm654_make_buf_rsrc(w_buf);
#else
            const uint32_t* w_src = w_buf;
#endif
            auto consume_pair = [&](uint2 p0, uint2 p1, uint32_t r,
                                    float acc0[BM], float acc1[BM]) {
                uint32_t s0[8], s1[8];
                dh16_extract_ring_states<BPW>(p0, perm, s0);
                dh16_extract_ring_states<BPW>(p1, perm, s1);
                const uint32_t w0_0 = dh16_decode_mul1_pair_h2(s0[0], s0[1]);
                const uint32_t w0_1 = dh16_decode_mul1_pair_h2(s0[2], s0[3]);
                const uint32_t w0_2 = dh16_decode_mul1_pair_h2(s0[4], s0[5]);
                const uint32_t w0_3 = dh16_decode_mul1_pair_h2(s0[6], s0[7]);
                const uint32_t w1_0 = dh16_decode_mul1_pair_h2(s1[0], s1[1]);
                const uint32_t w1_1 = dh16_decode_mul1_pair_h2(s1[2], s1[3]);
                const uint32_t w1_2 = dh16_decode_mul1_pair_h2(s1[4], s1[5]);
                const uint32_t w1_3 = dh16_decode_mul1_pair_h2(s1[6], s1[7]);
                const uint32_t h_off = r * kLmHeadWeightsPerRing + col8;
                auto dot_m = [&](uint32_t m, uint4 hv) {
                    acc0[m] = lm654_dot2_f16_acc(w0_0, hv.x, acc0[m]);
                    acc0[m] = lm654_dot2_f16_acc(w0_1, hv.y, acc0[m]);
                    acc0[m] = lm654_dot2_f16_acc(w0_2, hv.z, acc0[m]);
                    acc0[m] = lm654_dot2_f16_acc(w0_3, hv.w, acc0[m]);
                    acc1[m] = lm654_dot2_f16_acc(w1_0, hv.x, acc1[m]);
                    acc1[m] = lm654_dot2_f16_acc(w1_1, hv.y, acc1[m]);
                    acc1[m] = lm654_dot2_f16_acc(w1_2, hv.z, acc1[m]);
                    acc1[m] = lm654_dot2_f16_acc(w1_3, hv.w, acc1[m]);
                };
                if constexpr (BM > 4) {
                    #pragma unroll
                    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                        const uint4 hvm = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                        dot_m(m, hvm);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                    }
                } else {
                    uint4 hv[BM];
                    #pragma unroll
                    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                        hv[m] = *reinterpret_cast<const uint4*>(&h_lds[m][h_off]);
                    }
                    #pragma unroll
                    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                        dot_m(m, hv[m]);
                    }
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            };
            for (uint32_t j = 0u; j < kDot2RowsPerWave; j += 2u) {
                const uint32_t srow0 = lm654_readfirstlane_u32(row_base + j);
                const uint32_t srow1 = lm654_readfirstlane_u32(srow0 + 1u);
                const uint32_t lrow0 = lm654_readfirstlane_u32(srow0 - tier_base);
                uint32_t soff0 = lm654_readfirstlane_u32(lrow0 * kRowBytes);
                uint32_t soff1 = lm654_readfirstlane_u32(soff0 + kRowBytes);
                float acc0[BM], acc1[BM];
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    acc0[m] = 0.0f;
                    acc1[m] = 0.0f;
                }
                uint2 a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                uint2 a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                soff0 += kRingBytes;
                soff1 += kRingBytes;
                uint32_t r = 0u;
                #pragma clang loop unroll(disable)
                for (; r + 2u < kLmHeadRingsPerRow; r += 2u) {
                    const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                    const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                    soff0 += kRingBytes;
                    soff1 += kRingBytes;
                    consume_pair(a0, a1, r, acc0, acc1);
                    a0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                    a1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                    soff0 += kRingBytes;
                    soff1 += kRingBytes;
                    consume_pair(b0, b1, r + 1u, acc0, acc1);
                }
                const uint2 b0 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff0, voff);
                const uint2 b1 = lm654_fast_load_ring_u2_nt<BPW>(w_src, soff1, voff);
                consume_pair(a0, a1, r, acc0, acc1);
                consume_pair(b0, b1, r + 1u, acc0, acc1);
                finish_pair(srow0, srow1, acc0, acc1);
            }
        };
        if (wg_id < g5_end_wg) {
            run_mul1_tier.template operator()<5u>(w5_buf, g8_end_wg * kLmHeadRowsPerWg);
        } else {
            run_mul1_tier.template operator()<4u>(w4_buf, g5_end_wg * kLmHeadRowsPerWg);
        }
    }

    __syncthreads();
    if (tid < static_cast<uint32_t>(BM)) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kDot2WavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// Kernel 5E: Fallback M854 int8_sym argmax for M=7..8 or unaligned pointers (zero-LDS Tier-0).
template <int BM, bool WRITE_LOGITS>
__global__ void __launch_bounds__(128)
lm_head_tiered_854_int8sym_argmax_batched_kernel(
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ inv_perm,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2,
    float* __restrict__ d_logits_out,
    uint32_t logits_stride_elems,
    float* __restrict__ d_stage_vals,
    int32_t* __restrict__ d_stage_idx)
{
    static_assert(BM >= 1 && BM <= static_cast<int>(kLmHeadArgmaxMaxM));
    const uint32_t tid = threadIdx.x;
    const uint32_t wg_id = lm654_readfirstlane_u32(blockIdx.x);
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;
    const size_t h_stride = static_cast<size_t>(h_stride_elems);
    const size_t l_stride = static_cast<size_t>(logits_stride_elems);

    __shared__ alignas(16) uint16_t h_lds[BM][kLmHeadWeightsPerRing];
    __shared__ uint32_t ring_lds[kLmHeadWavesPerWg * (kTier5WordsPerRing + 1u)];
    __shared__ float s_wmax[BM][kLmHeadWavesPerWg];
    __shared__ int32_t s_widx[BM][kLmHeadWavesPerWg];

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            s_wmax[m][wave] = -FLT_MAX;
            s_widx[m][wave] = 0x7FFFFFFF;
        }
    }

    uint32_t* my_ring = ring_lds + wave * (kTier5WordsPerRing + 1u);
    const uint32_t row_base = lm654_readfirstlane_u32(
        wg_id * kLmHeadRowsPerWg + wave * kLmHeadRowsPerWave);

    auto stage_ring = [&](uint32_t r) {
        const uint32_t h_off = r * kLmHeadWeightsPerRing;
        for (uint32_t m = 0u; m < uM; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * h_stride + h_off;
            const uint32_t i0 = tid << 1;
            const uint32_t hi = lm654_f32x2_to_f16x2_bits(xm[i0], xm[i0 + 1u]);
            *reinterpret_cast<uint32_t*>(&h_lds[m][i0]) = hi;
        }
        __syncthreads();
    };

    auto finish_row = [&](uint32_t srow, const float acc[BM]) {
        uint32_t orig_id = 0u;
        float sc = 0.0f;
        if (lane == 0u) {
            orig_id = nt_load_u32(inv_perm + srow);
            sc = nt_load_f32(row_sc + srow);
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            if (m < uM) {
                const float s_m = wave32_sum_reduce(acc[m]);
                if (lane == 0u) {
                    const float val = s_m * sc;
                    if constexpr (WRITE_LOGITS) {
                        const bool is_res = (mask_reserved_992_995 != 0u && orig_id >= 992u && orig_id <= 995u);
                        d_logits_out[static_cast<size_t>(m) * l_stride + orig_id] = is_res ? -INFINITY : val;
                    }
                    float bv = s_wmax[m][wave];
                    int32_t bi = s_widx[m][wave];
                    lm654_argmax_update(val, orig_id, mask_reserved_992_995, banned_tok, banned_tok2, bv, bi);
                    s_wmax[m][wave] = bv;
                    s_widx[m][wave] = bi;
                }
            }
        }
    };

#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t w5_rsrc = lm654_make_buf_rsrc(w5_buf);
    const lm654_buf_rsrc_t w4_rsrc = lm654_make_buf_rsrc(w4_buf);
#endif
    if (wg_id < g8_end_wg) {
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                const uint32_t* rp = w8_buf + (static_cast<size_t>(srow) * kLmHeadRingsPerRow + r) *
                                                  kTier8WordsPerRing + lane * 2u;
                const uint32_t pk0 = nt_load_u32(rp + 0u);
                const uint32_t pk1 = nt_load_u32(rp + 1u);
                uint32_t w0, w1, w2, w3;
                lm854_i8x4_to_h2_pair(pk0, w0, w1);
                lm854_i8x4_to_h2_pair(pk1, w2, w3);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m < uM) {
                        const uint4 hv = *reinterpret_cast<const uint4*>(&h_lds[m][col8]);
                        acc[m] = lm654_dot2_f16_acc(w0, hv.x, acc[m]);
                        acc[m] = lm654_dot2_f16_acc(w1, hv.y, acc[m]);
                        acc[m] = lm654_dot2_f16_acc(w2, hv.z, acc[m]);
                        acc[m] = lm654_dot2_f16_acc(w3, hv.w, acc[m]);
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) __syncthreads();
            }
            finish_row(srow, acc);
        }
    } else if (wg_id < g5_end_wg) {
        const uint32_t tier_base = g8_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
            const uint32_t lrow = lm654_readfirstlane_u32(srow - tier_base);
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                lm654_load_decode_ring<5>(w5_rsrc, lrow, r, lane, my_ring, s);
#else
                lm654_load_decode_ring<5>(w5_buf, lrow, r, lane, my_ring, s);
#endif
                float w[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) w[k] = decode_mul1_f32(s[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m < uM) {
                        const uint16_t* hr = &h_lds[m][col8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[m] = __fmaf_rn(w[k], f16_bits_to_f32_dev(hr[k]), acc[m]);
                        }
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) __syncthreads();
            }
            finish_row(srow, acc);
        }
    } else {
        const uint32_t tier_base = g5_end_wg * kLmHeadRowsPerWg;
        for (uint32_t j = 0u; j < kLmHeadRowsPerWave; ++j) {
            const uint32_t srow = lm654_readfirstlane_u32(row_base + j);
            const uint32_t lrow = lm654_readfirstlane_u32(srow - tier_base);
            float acc[BM];
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                stage_ring(r);
                uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                lm654_load_decode_ring<4>(w4_rsrc, lrow, r, lane, my_ring, s);
#else
                lm654_load_decode_ring<4>(w4_buf, lrow, r, lane, my_ring, s);
#endif
                float w[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) w[k] = decode_mul1_f32(s[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m < uM) {
                        const uint16_t* hr = &h_lds[m][col8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc[m] = __fmaf_rn(w[k], f16_bits_to_f32_dev(hr[k]), acc[m]);
                        }
                    }
                }
                if (r + 1u < kLmHeadRingsPerRow || j + 1u < kLmHeadRowsPerWave) __syncthreads();
            }
            finish_row(srow, acc);
        }
    }

    __syncthreads();
    if (tid < uM) {
        const uint32_t m = tid;
        float fv = s_wmax[m][0];
        int32_t fi = s_widx[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < kLmHeadWavesPerWg; ++w) {
            const float ov = s_wmax[m][w];
            const int32_t oi = s_widx[m][w];
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        const size_t o = static_cast<size_t>(m) * kLmHeadTotalWgs + wg_id;
        d_stage_vals[o] = fv;
        d_stage_idx[o] = fi;
    }
}

// Kernel 5F: DoLa-APC on M854 int8_sym (Tier-0 uses zero-LDS coalesced uint4 int8_sym)
__global__ void __launch_bounds__(256)
dola_apc_m854_int8sym_kernel(
    const float* __restrict__ d_h1_normed_f32,
    const uint32_t* __restrict__ w8_buf,
    const uint32_t* __restrict__ w5_buf,
    const uint32_t* __restrict__ w4_buf,
    const float* __restrict__ row_sc,
    const int32_t* __restrict__ d_fwd_perm,
    float* __restrict__ d_logits_final,
    uint32_t g8_end_wg,
    uint32_t g5_end_wg,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    float alpha,
    float log_beta,
    int32_t* __restrict__ d_argmax_out,
    uint32_t mask_reserved_992_995,
    int32_t banned_tok,
    int32_t banned_tok2)
{
    constexpr uint32_t kCap = kDolaApcMaxCandidates;
    constexpr uint32_t kWaves = 8u;
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = lane * 8u;

    __shared__ alignas(16) uint16_t h_lds[kLmHeadHiddenDim];
    __shared__ uint32_t ring_lds[kWaves * (kTier5WordsPerRing + 1u)];
    __shared__ uint32_t s_cand_id[kCap];
    __shared__ float s_cand_val[kCap];
    __shared__ float s_wmax[kWaves];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_cnt_eq;
    __shared__ float s_thresh;
    __shared__ float s_lo;
    __shared__ float s_hi;

    const float* hm = d_h1_normed_f32 + static_cast<size_t>(m) * h_stride_elems;
    if ((reinterpret_cast<uintptr_t>(hm) & 15u) == 0u) {
        const float4* h4 = reinterpret_cast<const float4*>(hm);
        uint2* dst4 = reinterpret_cast<uint2*>(h_lds);
        #pragma unroll
        for (uint32_t i = tid; i < kLmHeadHiddenDim / 4u; i += 256u) {
            const float4 v = h4[i];
            dst4[i] = make_uint2(
                lm654_f32x2_to_f16x2_bits(v.x, v.y),
                lm654_f32x2_to_f16x2_bits(v.z, v.w));
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadHiddenDim; i += 256u) {
            h_lds[i] = __builtin_bit_cast(uint16_t, __float2half_rn(hm[i]));
        }
    }

    float* row_m = d_logits_final + static_cast<size_t>(m) * logits_stride_elems;
    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row_m) & 15u) == 0u);

    float max_v = -FLT_MAX;
    if (row_aligned16) {
        const float4* r4 = reinterpret_cast<const float4*>(row_m);
        for (uint32_t i = tid; i < kLmHeadVocabSize / 4u; i += 256u) {
            const float4 v4 = r4[i];
            const uint32_t b = i << 2;
            if (!dola_is_masked(b + 0u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.x > max_v) max_v = v4.x;
            if (!dola_is_masked(b + 1u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.y > max_v) max_v = v4.y;
            if (!dola_is_masked(b + 2u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.z > max_v) max_v = v4.z;
            if (!dola_is_masked(b + 3u, mask_reserved_992_995, banned_tok, banned_tok2) && v4.w > max_v) max_v = v4.w;
        }
    } else {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (!dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) {
                const float v = row_m[i];
                if (v > max_v) max_v = v;
            }
        }
    }
    max_v = dola_wave32_max(max_v);
    if (lane == 0u) s_wmax[wave] = max_v;
    __syncthreads();
    if (tid == 0u) {
        float gm = s_wmax[0];
        #pragma unroll
        for (uint32_t w = 1u; w < kWaves; ++w) if (s_wmax[w] > gm) gm = s_wmax[w];
        const float th = (gm > -FLT_MAX) ? (gm + log_beta) : -FLT_MAX;
        s_thresh = th; s_lo = th; s_hi = gm; s_cnt = 0u;
    }
    __syncthreads();

    const float thresh0 = s_thresh;
    if (thresh0 > -FLT_MAX) {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
            const float v = row_m[i];
            if (v >= thresh0) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kCap) { s_cand_id[pos] = i; s_cand_val[pos] = v; }
            }
        }
    }
    __syncthreads();

    uint32_t n_cand = s_cnt;
    if (n_cand > kCap) {
        for (int it = 0; it < 16; ++it) {
            const float mid = 0.5f * (s_lo + s_hi);
            if (tid == 0u) s_cnt = 0u;
            __syncthreads();
            uint32_t loc = 0u;
            for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
                if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
                if (row_m[i] >= mid) ++loc;
            }
            if (loc > 0u) atomicAdd(&s_cnt, loc);
            __syncthreads();
            const uint32_t cnt_mid = s_cnt;
            if (tid == 0u) { if (cnt_mid > kCap) s_lo = mid; else s_hi = mid; }
            __syncthreads();
            if (cnt_mid == kCap || (s_hi - s_lo) <= 1e-6f * fmaxf(1.0f, fabsf(s_hi))) break;
        }
        const float cut = s_lo;
        if (tid == 0u) { s_cnt = 0u; s_cnt_eq = 0u; }
        __syncthreads();
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
            if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
            const float v = row_m[i];
            if (v > cut) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kCap) { s_cand_id[pos] = i; s_cand_val[pos] = v; }
            }
        }
        __syncthreads();
        const uint32_t n_gt = (s_cnt < kCap) ? s_cnt : kCap;
        if (n_gt < kCap) {
            for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) {
                if (dola_is_masked(i, mask_reserved_992_995, banned_tok, banned_tok2)) continue;
                const float v = row_m[i];
                if (v == cut) {
                    const uint32_t ep = atomicAdd(&s_cnt_eq, 1u);
                    if (n_gt + ep < kCap) { s_cand_id[n_gt + ep] = i; s_cand_val[n_gt + ep] = v; }
                }
            }
            __syncthreads();
            n_cand = n_gt + s_cnt_eq;
            if (n_cand > kCap) n_cand = kCap;
        } else {
            n_cand = kCap;
        }
    }

    if (row_aligned16) {
        const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4* r4 = reinterpret_cast<float4*>(row_m);
        for (uint32_t i = tid; i < kLmHeadVocabSize / 4u; i += 256u) r4[i] = neg_inf4;
    } else {
        for (uint32_t i = tid; i < kLmHeadVocabSize; i += 256u) row_m[i] = -INFINITY;
    }

    uint32_t* my_ring = ring_lds + wave * (kTier5WordsPerRing + 1u);
    const uint32_t g8_rows = g8_end_wg * kLmHeadRowsPerWg;
    const uint32_t g5_rows = g5_end_wg * kLmHeadRowsPerWg;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
    const lm654_buf_rsrc_t w8_rsrc = lm654_make_buf_rsrc(w8_buf);
    const lm654_buf_rsrc_t w5_rsrc = lm654_make_buf_rsrc(w5_buf);
    const lm654_buf_rsrc_t w4_rsrc = lm654_make_buf_rsrc(w4_buf);
    const lm654_buf_rsrc_t sc_rsrc = lm654_make_buf_rsrc(row_sc);
    const lm654_buf_rsrc_t fp_rsrc = lm654_make_buf_rsrc(d_fwd_perm);
#endif
    for (uint32_t c = wave; c < n_cand; c += kWaves) {
        const uint32_t gid = lm654_readfirstlane_u32(s_cand_id[c]);
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const uint32_t srow_u = lm654_readfirstlane_u32(lm654_buf_load_u32_nt(fp_rsrc, 0u, gid << 2));
#else
        const uint32_t srow_u = lm654_readfirstlane_u32(static_cast<uint32_t>(d_fwd_perm[gid]));
#endif
        float l_early = 0.0f;
        if (srow_u < kLmHeadVocabSize) {
            float acc = 0.0f;
            if (srow_u < g8_rows) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                acc = lm854_dot_row_int8_lds_h16(w8_rsrc, srow_u, lane, h_lds);
#else
                acc = lm854_dot_row_int8_lds_h16(w8_buf, srow_u, lane, h_lds);
#endif
            } else if (srow_u < g5_rows) {
                const uint32_t lrow = lm654_readfirstlane_u32(srow_u - g8_rows);
                #pragma clang loop unroll(disable)
                for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                    uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                    lm654_load_decode_ring<5>(w5_rsrc, lrow, r, lane, my_ring, s);
#else
                    lm654_load_decode_ring<5>(w5_buf, lrow, r, lane, my_ring, s);
#endif
                    const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + col8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                    }
                }
            } else {
                const uint32_t lrow = lm654_readfirstlane_u32(srow_u - g5_rows);
                #pragma clang loop unroll(disable)
                for (uint32_t r = 0u; r < kLmHeadRingsPerRow; ++r) {
                    uint32_t s[8];
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                    lm654_load_decode_ring<4>(w4_rsrc, lrow, r, lane, my_ring, s);
#else
                    lm654_load_decode_ring<4>(w4_buf, lrow, r, lane, my_ring, s);
#endif
                    const uint16_t* hr = h_lds + r * kLmHeadWeightsPerRing + col8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc = __fmaf_rn(decode_mul1_f32(s[k]), f16_bits_to_f32_dev(hr[k]), acc);
                    }
                }
            }
            acc = wave32_sum_reduce(acc);
            if (lane == 0u) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
                const float sc = __builtin_bit_cast(float, lm654_buf_load_u32_nt(sc_rsrc, 0u, srow_u << 2));
#else
                const float sc = nt_load_f32(row_sc + srow_u);
#endif
                l_early = acc * sc;
            }
        }
        if (lane == 0u) s_cand_val[c] = s_cand_val[c] - alpha * l_early;
    }
    __syncthreads();

    if (tid < n_cand) row_m[s_cand_id[tid]] = s_cand_val[tid];
    if (d_argmax_out != nullptr && tid == 0u) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (uint32_t c = 0u; c < n_cand; ++c) {
            const float v = s_cand_val[c];
            const int32_t id = static_cast<int32_t>(s_cand_id[c]);
            if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
        }
        if (best_i == 0x7FFFFFFF) {
            best_i = lm654_first_unbanned_token(static_cast<int32_t>(kLmHeadVocabSize), banned_tok, banned_tok2);
        }
        d_argmax_out[m] = best_i;
    }
}

// Kernel 5G: Router-PhantomFold Per-Row Symmetric INT8 + Rank-1 Mean-Cone GEMV
//   Grid:  (ceil(E / 4), ceil(M / BM), 1) -> 128 WGs at E=512 (fills all 96 CUs!)
//   Block: (128, 1, 1) -> 4 Wave32s/WG, 1 row/wave, 56 B LDS (16 waves/SIMD cap!)
//   Fast path: coalesced uint4 (16 B/lane = 512 B/wave) DLC=1 loads + L1/L2 cached
//   float4 x_in loads -> v_perm_b32 + v_pk_add_f16 -> v_dot2_f32_f16.
//   0 spills, 0 B scratch, 0 Arg::Opaque, 100% graph/AQL-safe.
template <int BM, bool HAS_MEAN_CONE, bool FAST_U4, bool HAS_DIV_GAMMA = false>
__global__ void __launch_bounds__(128)
nemochonk_router_int8_gemv_kernel(
    const uint32_t* __restrict__ q_packed,
    const float* __restrict__ row_sc,
    const uint16_t* __restrict__ mean_cone_f16,
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    uint32_t E,
    uint32_t H,
    uint32_t M,
    uint32_t x_stride_elems,
    uint32_t y_stride_elems,
    const int32_t* __restrict__ d_early_stop,
    const float* __restrict__ norm_w_div = nullptr)
{
    static_assert(BM >= 1 && BM <= 6);
    if (d_early_stop != nullptr && dh16_early_stopped(d_early_stop)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = lm654_readfirstlane_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t m_base = lm654_readfirstlane_u32(blockIdx.y * static_cast<uint32_t>(BM));
    const uint32_t e = lm654_readfirstlane_u32(blockIdx.x * 4u + wave);
    const size_t x_stride = static_cast<size_t>(x_stride_elems);
    const size_t y_stride = static_cast<size_t>(y_stride_elems);

    __shared__ float s_mc_part[HAS_MEAN_CONE ? BM : 1][4];
    __shared__ float s_mc[HAS_MEAN_CONE ? BM : 1];

    if constexpr (HAS_MEAN_CONE) {
        float mc_acc[BM];
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) mc_acc[m] = 0.0f;
        const uint32_t wpr = H >> 2;
        if constexpr (FAST_U4) {
            const uint32_t n_u4 = H >> 4;
            for (uint32_t idx = tid; idx < n_u4; idx += 128u) {
                const uint32_t d = idx << 4;
                const uint4 g0 = *reinterpret_cast<const uint4*>(mean_cone_f16 + d);
                const uint4 g1 = *reinterpret_cast<const uint4*>(mean_cone_f16 + d + 8u);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m_base + m < M) {
                        const float* xm = x_in + static_cast<size_t>(m_base + m) * x_stride + d;
                        float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                        float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4u));
                        float4 x2 = __ldg(reinterpret_cast<const float4*>(xm + 8u));
                        float4 x3 = __ldg(reinterpret_cast<const float4*>(xm + 12u));
                        if constexpr (HAS_DIV_GAMMA) {
                            const float4 gv0 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d));
                            const float4 gv1 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d + 4u));
                            const float4 gv2 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d + 8u));
                            const float4 gv3 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d + 12u));
                            x0.x = (gv0.x != 0.0f) ? (x0.x / gv0.x) : 0.0f;
                            x0.y = (gv0.y != 0.0f) ? (x0.y / gv0.y) : 0.0f;
                            x0.z = (gv0.z != 0.0f) ? (x0.z / gv0.z) : 0.0f;
                            x0.w = (gv0.w != 0.0f) ? (x0.w / gv0.w) : 0.0f;
                            x1.x = (gv1.x != 0.0f) ? (x1.x / gv1.x) : 0.0f;
                            x1.y = (gv1.y != 0.0f) ? (x1.y / gv1.y) : 0.0f;
                            x1.z = (gv1.z != 0.0f) ? (x1.z / gv1.z) : 0.0f;
                            x1.w = (gv1.w != 0.0f) ? (x1.w / gv1.w) : 0.0f;
                            x2.x = (gv2.x != 0.0f) ? (x2.x / gv2.x) : 0.0f;
                            x2.y = (gv2.y != 0.0f) ? (x2.y / gv2.y) : 0.0f;
                            x2.z = (gv2.z != 0.0f) ? (x2.z / gv2.z) : 0.0f;
                            x2.w = (gv2.w != 0.0f) ? (x2.w / gv2.w) : 0.0f;
                            x3.x = (gv3.x != 0.0f) ? (x3.x / gv3.x) : 0.0f;
                            x3.y = (gv3.y != 0.0f) ? (x3.y / gv3.y) : 0.0f;
                            x3.z = (gv3.z != 0.0f) ? (x3.z / gv3.z) : 0.0f;
                            x3.w = (gv3.w != 0.0f) ? (x3.w / gv3.w) : 0.0f;
                        }
                        const uint32_t hx0 = lm654_f32x2_to_f16x2_bits(x0.x, x0.y);
                        const uint32_t hx1 = lm654_f32x2_to_f16x2_bits(x0.z, x0.w);
                        const uint32_t hx2 = lm654_f32x2_to_f16x2_bits(x1.x, x1.y);
                        const uint32_t hx3 = lm654_f32x2_to_f16x2_bits(x1.z, x1.w);
                        const uint32_t hx4 = lm654_f32x2_to_f16x2_bits(x2.x, x2.y);
                        const uint32_t hx5 = lm654_f32x2_to_f16x2_bits(x2.z, x2.w);
                        const uint32_t hx6 = lm654_f32x2_to_f16x2_bits(x3.x, x3.y);
                        const uint32_t hx7 = lm654_f32x2_to_f16x2_bits(x3.z, x3.w);
                        mc_acc[m] = lm654_dot2_f16_acc(g0.x, hx0, mc_acc[m]);
                        mc_acc[m] = lm654_dot2_f16_acc(g0.y, hx1, mc_acc[m]);
                        mc_acc[m] = lm654_dot2_f16_acc(g0.z, hx2, mc_acc[m]);
                        mc_acc[m] = lm654_dot2_f16_acc(g0.w, hx3, mc_acc[m]);
                        mc_acc[m] = lm654_dot2_f16_acc(g1.x, hx4, mc_acc[m]);
                        mc_acc[m] = lm654_dot2_f16_acc(g1.y, hx5, mc_acc[m]);
                        mc_acc[m] = lm654_dot2_f16_acc(g1.z, hx6, mc_acc[m]);
                        mc_acc[m] = lm654_dot2_f16_acc(g1.w, hx7, mc_acc[m]);
                    }
                }
            }
        } else {
            for (uint32_t w = tid; w < wpr; w += 128u) {
                const uint32_t d = w << 2;
                const float g0 = f16_bits_to_f32_dev(mean_cone_f16[d + 0u]);
                const float g1 = f16_bits_to_f32_dev(mean_cone_f16[d + 1u]);
                const float g2 = f16_bits_to_f32_dev(mean_cone_f16[d + 2u]);
                const float g3 = f16_bits_to_f32_dev(mean_cone_f16[d + 3u]);
                #pragma unroll
                for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                    if (m_base + m < M) {
                        const float* xm = x_in + static_cast<size_t>(m_base + m) * x_stride + d;
                        float xv0 = xm[0], xv1 = xm[1], xv2 = xm[2], xv3 = xm[3];
                        if constexpr (HAS_DIV_GAMMA) {
                            const float gv0 = __ldg(norm_w_div + d + 0u);
                            const float gv1 = __ldg(norm_w_div + d + 1u);
                            const float gv2 = __ldg(norm_w_div + d + 2u);
                            const float gv3 = __ldg(norm_w_div + d + 3u);
                            xv0 = (gv0 != 0.0f) ? (xv0 / gv0) : 0.0f;
                            xv1 = (gv1 != 0.0f) ? (xv1 / gv1) : 0.0f;
                            xv2 = (gv2 != 0.0f) ? (xv2 / gv2) : 0.0f;
                            xv3 = (gv3 != 0.0f) ? (xv3 / gv3) : 0.0f;
                        }
                        mc_acc[m] = __fmaf_rn(g0, xv0, mc_acc[m]);
                        mc_acc[m] = __fmaf_rn(g1, xv1, mc_acc[m]);
                        mc_acc[m] = __fmaf_rn(g2, xv2, mc_acc[m]);
                        mc_acc[m] = __fmaf_rn(g3, xv3, mc_acc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
            const float sm = wave32_sum_reduce(mc_acc[m]);
            if (lane == 0u) s_mc_part[m][wave] = sm;
        }
        __syncthreads();
        if (tid < static_cast<uint32_t>(BM)) {
            s_mc[tid] = (s_mc_part[tid][0] + s_mc_part[tid][1]) +
                        (s_mc_part[tid][2] + s_mc_part[tid][3]);
        }
        __syncthreads();
    }

    if (e >= E) return;

    const uint32_t wpr = H >> 2;
    const uint32_t* row_q = q_packed + static_cast<size_t>(e) * wpr;
    float acc[BM];
    #pragma unroll
    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) acc[m] = 0.0f;

    if constexpr (FAST_U4) {
#if NEFON_LM654_HAS_RAW_BUF_LOAD
        const lm654_buf_rsrc_t q_rsrc = lm654_make_buf_rsrc(q_packed);
        const uint32_t row_off = lm654_readfirstlane_u32(e * H);
#endif
        const uint32_t voff = lane << 4;
        for (uint32_t base = 0u; base < H; base += 512u) {
            const uint32_t d = base + voff;
#if NEFON_LM654_HAS_RAW_BUF_LOAD
            const uint4 qv = lm854_buf_load_u128_nt(q_rsrc, voff, row_off + base);
#else
            const uint4 qv = lm854_buf_load_u128_nt(row_q + (d >> 2));
#endif
            uint32_t w[8];
            lm854_decode_u128_i8_to_h2(qv, w);
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                if (m_base + m < M) {
                    const float* xm = x_in + static_cast<size_t>(m_base + m) * x_stride + d;
                    float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                    float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4u));
                    float4 x2 = __ldg(reinterpret_cast<const float4*>(xm + 8u));
                    float4 x3 = __ldg(reinterpret_cast<const float4*>(xm + 12u));
                    if constexpr (HAS_DIV_GAMMA) {
                        const float4 gv0 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d));
                        const float4 gv1 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d + 4u));
                        const float4 gv2 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d + 8u));
                        const float4 gv3 = __ldg(reinterpret_cast<const float4*>(norm_w_div + d + 12u));
                        x0.x = (gv0.x != 0.0f) ? (x0.x / gv0.x) : 0.0f;
                        x0.y = (gv0.y != 0.0f) ? (x0.y / gv0.y) : 0.0f;
                        x0.z = (gv0.z != 0.0f) ? (x0.z / gv0.z) : 0.0f;
                        x0.w = (gv0.w != 0.0f) ? (x0.w / gv0.w) : 0.0f;
                        x1.x = (gv1.x != 0.0f) ? (x1.x / gv1.x) : 0.0f;
                        x1.y = (gv1.y != 0.0f) ? (x1.y / gv1.y) : 0.0f;
                        x1.z = (gv1.z != 0.0f) ? (x1.z / gv1.z) : 0.0f;
                        x1.w = (gv1.w != 0.0f) ? (x1.w / gv1.w) : 0.0f;
                        x2.x = (gv2.x != 0.0f) ? (x2.x / gv2.x) : 0.0f;
                        x2.y = (gv2.y != 0.0f) ? (x2.y / gv2.y) : 0.0f;
                        x2.z = (gv2.z != 0.0f) ? (x2.z / gv2.z) : 0.0f;
                        x2.w = (gv2.w != 0.0f) ? (x2.w / gv2.w) : 0.0f;
                        x3.x = (gv3.x != 0.0f) ? (x3.x / gv3.x) : 0.0f;
                        x3.y = (gv3.y != 0.0f) ? (x3.y / gv3.y) : 0.0f;
                        x3.z = (gv3.z != 0.0f) ? (x3.z / gv3.z) : 0.0f;
                        x3.w = (gv3.w != 0.0f) ? (x3.w / gv3.w) : 0.0f;
                    }
                    const uint4 hv0 = make_uint4(
                        lm654_f32x2_to_f16x2_bits(x0.x, x0.y),
                        lm654_f32x2_to_f16x2_bits(x0.z, x0.w),
                        lm654_f32x2_to_f16x2_bits(x1.x, x1.y),
                        lm654_f32x2_to_f16x2_bits(x1.z, x1.w));
                    const uint4 hv1 = make_uint4(
                        lm654_f32x2_to_f16x2_bits(x2.x, x2.y),
                        lm654_f32x2_to_f16x2_bits(x2.z, x2.w),
                        lm654_f32x2_to_f16x2_bits(x3.x, x3.y),
                        lm654_f32x2_to_f16x2_bits(x3.z, x3.w));
                    acc[m] = lm854_dot16_predecoded_h2(w, hv0, hv1, acc[m]);
                }
            }
        }
    } else {
        for (uint32_t w = lane; w < wpr; w += 32u) {
            const uint32_t pk = nt_load_u32(row_q + w);
            const uint32_t d = w << 2;
            const float w0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
            const float w1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
            const float w3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
            #pragma unroll
            for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
                if (m_base + m < M) {
                    const float* xm = x_in + static_cast<size_t>(m_base + m) * x_stride + d;
                    float xv0 = xm[0], xv1 = xm[1], xv2 = xm[2], xv3 = xm[3];
                    if constexpr (HAS_DIV_GAMMA) {
                        const float gv0 = __ldg(norm_w_div + d + 0u);
                        const float gv1 = __ldg(norm_w_div + d + 1u);
                        const float gv2 = __ldg(norm_w_div + d + 2u);
                        const float gv3 = __ldg(norm_w_div + d + 3u);
                        xv0 = (gv0 != 0.0f) ? (xv0 / gv0) : 0.0f;
                        xv1 = (gv1 != 0.0f) ? (xv1 / gv1) : 0.0f;
                        xv2 = (gv2 != 0.0f) ? (xv2 / gv2) : 0.0f;
                        xv3 = (gv3 != 0.0f) ? (xv3 / gv3) : 0.0f;
                    }
                    acc[m] = __fmaf_rn(w0, xv0, acc[m]);
                    acc[m] = __fmaf_rn(w1, xv1, acc[m]);
                    acc[m] = __fmaf_rn(w2, xv2, acc[m]);
                    acc[m] = __fmaf_rn(w3, xv3, acc[m]);
                }
            }
        }
    }

    const float sc = (lane == 0u) ? nt_load_f32(row_sc + e) : 0.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < static_cast<uint32_t>(BM); ++m) {
        if (m_base + m < M) {
            const float sum_m = wave32_sum_reduce(acc[m]);
            if (lane == 0u) {
                const float shift = HAS_MEAN_CONE ? s_mc[m] : 0.0f;
                y_out[static_cast<size_t>(m_base + m) * y_stride + e] = __fmaf_rn(sum_m, sc, shift);
            }
        }
    }
}

template <int BM>
inline hipError_t launch_lm_head_854_int8sym_batched_bm(
    const LmHeadTiered654Params& p,
    uint32_t grid_wgs,
    uint32_t uM,
    uint32_t h_stride_elems,
    uint32_t logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop) noexcept {
    hipLaunchKernelGGL(
        lm_head_tiered_854_int8sym_batched_kernel<BM>,
        dim3(grid_wgs, 1u, 1u), dim3(kLmHeadRowsPerWg, 1u, 1u), 0, stream,
        p.h_in_f16, p.w6_buf, p.w5_buf, p.w4_buf,
        p.row_sc, p.inv_perm, p.logits, p.g6_end_wg, p.g5_end_wg,
        uM, h_stride_elems, logits_stride_elems, d_early_stop);
    return hipGetLastError();
}

inline hipError_t launch_lm_head_854_int8sym_batched_dispatch(
    const LmHeadTiered654Params& p,
    uint32_t grid_wgs,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop = nullptr) noexcept {
    const uint32_t uM = static_cast<uint32_t>(M);
    const uint32_t hs = static_cast<uint32_t>(h_stride_elems);
    const uint32_t ls = static_cast<uint32_t>(logits_stride_elems);
    if (M <= 4) return launch_lm_head_854_int8sym_batched_bm<4>(p, grid_wgs, uM, hs, ls, stream, d_early_stop);
    if (M <= 8) return launch_lm_head_854_int8sym_batched_bm<8>(p, grid_wgs, uM, hs, ls, stream, d_early_stop);
    if (M <= 12) return launch_lm_head_854_int8sym_batched_bm<12>(p, grid_wgs, uM, hs, ls, stream, d_early_stop);
    return launch_lm_head_854_int8sym_batched_bm<static_cast<int>(kLmHeadMaxBatchM)>(
        p, grid_wgs, uM, hs, ls, stream, d_early_stop);
}

}  // namespace

bool launch_lm_head_tiered_854_int8sym_1dispatch(const LmHeadTiered654Params& p, StreamHandle stream) {
    if (!validate_lm_head_tiered_654_params(p)) return false;
    if ((p.g6_end_wg > 0u) && (reinterpret_cast<uintptr_t>(p.w6_buf) & 15u) != 0u) return false;
    hipLaunchKernelGGL(
        lm_head_tiered_854_int8sym_1dispatch_kernel,
        dim3(kLmHeadTotalWgs, 1u, 1u), dim3(kLmHeadRowsPerWg, 1u, 1u), 0, stream,
        p.h_in_f16, p.w6_buf, p.w5_buf, p.w4_buf,
        p.row_sc, p.inv_perm, p.logits, p.g6_end_wg, p.g5_end_wg);
    return hipGetLastError() == hipSuccess;
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_int8sym_batched(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems,
    cudaStream_t stream)
#else
hipError_t launch_lm_head_tiered_854_int8sym_batched(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems,
    hipStream_t stream)
#endif
{
    if (!validate_lm_head_tiered_654_params(p) || M < 1 || M > static_cast<int>(kLmHeadMaxBatchM)) {
        return hipErrorInvalidValue;
    }
    if (M == 1) {
        return launch_lm_head_tiered_854_int8sym_1dispatch(p, stream) ? hipSuccess : hipErrorLaunchFailure;
    }
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    if ((p.g6_end_wg > 0u) && (reinterpret_cast<uintptr_t>(p.w6_buf) & 15u) != 0u) {
        return hipErrorInvalidValue;
    }
    return launch_lm_head_854_int8sym_batched_dispatch(
        p, kLmHeadTotalWgs, M, h_stride_elems, logits_stride_elems, stream);
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_int8sym_top8_only(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems,
    cudaStream_t stream, const int32_t* d_early_stop)
#else
hipError_t launch_lm_head_tiered_854_int8sym_top8_only(
    const LmHeadTiered654Params& p, int M, int h_stride_elems, int logits_stride_elems,
    hipStream_t stream, const int32_t* d_early_stop)
#endif
{
    if (!validate_lm_head_tiered_654_params(p) || M < 1 || M > static_cast<int>(kLmHeadMaxBatchM) ||
        p.g6_end_wg == 0u || h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(p.w6_buf) & 15u) != 0u) return hipErrorInvalidValue;
    if (M == 1) {
        hipLaunchKernelGGL(
            lm_head_tiered_854_int8sym_top8_m1_kernel,
            dim3(p.g6_end_wg, 1u, 1u), dim3(kLmHeadRowsPerWg, 1u, 1u), 0, stream,
            p.h_in_f16, p.w6_buf, p.row_sc, p.inv_perm, p.logits, d_early_stop);
        return hipGetLastError();
    }
    return launch_lm_head_854_int8sym_batched_dispatch(
        p, p.g6_end_wg, M, h_stride_elems, logits_stride_elems, stream, d_early_stop);
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_int8sym_1dispatch_argmax(
    const LmHeadTiered654Params& p, const float* x_f32, int M, int h_stride_elems,
    int32_t* d_argmax_out, cudaStream_t stream, bool mask_reserved_992_995,
    int32_t banned_tok, int32_t banned_tok2, float* d_logits_out,
    int logits_stride_elems, float* d_stage_vals, int32_t* d_stage_idx)
#else
hipError_t launch_lm_head_tiered_854_int8sym_1dispatch_argmax(
    const LmHeadTiered654Params& p, const float* x_f32, int M, int h_stride_elems,
    int32_t* d_argmax_out, hipStream_t stream, bool mask_reserved_992_995,
    int32_t banned_tok, int32_t banned_tok2, float* d_logits_out,
    int logits_stride_elems, float* d_stage_vals, int32_t* d_stage_idx)
#endif
{
    if (!x_f32 || !d_argmax_out || !p.row_sc || !p.inv_perm) return hipErrorInvalidValue;
    if (p.g6_end_wg > p.g5_end_wg || p.g5_end_wg > kLmHeadTotalWgs) return hipErrorInvalidValue;
    if (p.g6_end_wg > 0u && !p.w6_buf) return hipErrorInvalidValue;
    if ((p.g5_end_wg - p.g6_end_wg) > 0u && !p.w5_buf) return hipErrorInvalidValue;
    if ((kLmHeadTotalWgs - p.g5_end_wg) > 0u && !p.w4_buf) return hipErrorInvalidValue;
    if (M < 1 || M > static_cast<int>(kLmHeadArgmaxMaxM)) return hipErrorInvalidValue;
    if (h_stride_elems < static_cast<int>(kLmHeadHiddenDim)) return hipErrorInvalidValue;
    if (d_logits_out != nullptr && logits_stride_elems < static_cast<int>(kLmHeadVocabSize)) {
        return hipErrorInvalidValue;
    }
    if ((d_stage_vals == nullptr) != (d_stage_idx == nullptr)) return hipErrorInvalidValue;

    float* stage_vals = d_stage_vals;
    int32_t* stage_idx = d_stage_idx;
    if (stage_vals == nullptr) {
        hipError_t err = hipGetSymbolAddress(
            reinterpret_cast<void**>(&stage_vals), HIP_SYMBOL(g_lm654_argmax_vals));
        if (err != hipSuccess) return err;
        err = hipGetSymbolAddress(
            reinterpret_cast<void**>(&stage_idx), HIP_SYMBOL(g_lm654_argmax_idx));
        if (err != hipSuccess) return err;
        register_default_lm654_argmax_scratch(stage_vals, stage_idx);
    }

    const uint32_t uMaskRes = mask_reserved_992_995 ? 1u : 0u;
    const uint32_t hs = static_cast<uint32_t>(h_stride_elems);
    const uint32_t ls = (d_logits_out != nullptr) ? static_cast<uint32_t>(logits_stride_elems) : 0u;
    const dim3 grid1(kLmHeadTotalWgs, 1u, 1u);
    const bool w_aligned =
        (p.g6_end_wg == 0u || (reinterpret_cast<uintptr_t>(p.w6_buf) & 15u) == 0u) &&
        ((p.g5_end_wg - p.g6_end_wg) == 0u || (reinterpret_cast<uintptr_t>(p.w5_buf) & 7u) == 0u) &&
        ((kLmHeadTotalWgs - p.g5_end_wg) == 0u || (reinterpret_cast<uintptr_t>(p.w4_buf) & 7u) == 0u);

    if (w_aligned && M <= 6) {
        const dim3 block_dot2(256u, 1u, 1u);
        auto launch_d2 = [&]<int BM>() {
            if (d_logits_out != nullptr) {
                hipLaunchKernelGGL(
                    (lm_head_tiered_854_int8sym_fast_argmax_dot2_kernel<BM, true>),
                    grid1, block_dot2, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    d_logits_out, ls, stage_vals, stage_idx);
            } else {
                hipLaunchKernelGGL(
                    (lm_head_tiered_854_int8sym_fast_argmax_dot2_kernel<BM, false>),
                    grid1, block_dot2, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, hs, uMaskRes, banned_tok, banned_tok2,
                    nullptr, ls, stage_vals, stage_idx);
            }
        };
        switch (M) {
            case 1: launch_d2.template operator()<1>(); break;
            case 2: launch_d2.template operator()<2>(); break;
            case 3: launch_d2.template operator()<3>(); break;
            case 4: launch_d2.template operator()<4>(); break;
            case 5: launch_d2.template operator()<5>(); break;
            default: launch_d2.template operator()<6>(); break;
        }
    } else {
        const dim3 block1(kLmHeadRowsPerWg, 1u, 1u);
        const uint32_t uM = static_cast<uint32_t>(M);
        auto launch_fb = [&]<int BM>() {
            if (d_logits_out != nullptr) {
                hipLaunchKernelGGL(
                    (lm_head_tiered_854_int8sym_argmax_batched_kernel<BM, true>),
                    grid1, block1, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                    d_logits_out, ls, stage_vals, stage_idx);
            } else {
                hipLaunchKernelGGL(
                    (lm_head_tiered_854_int8sym_argmax_batched_kernel<BM, false>),
                    grid1, block1, 0, stream,
                    x_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, p.inv_perm,
                    p.g6_end_wg, p.g5_end_wg, uM, hs, uMaskRes, banned_tok, banned_tok2,
                    nullptr, ls, stage_vals, stage_idx);
            }
        };
        if (M == 1) launch_fb.template operator()<1>();
        else if (M <= 4) launch_fb.template operator()<4>();
        else if (M <= 8) launch_fb.template operator()<8>();
        else if (M <= 12) launch_fb.template operator()<12>();
        else launch_fb.template operator()<static_cast<int>(kLmHeadArgmaxMaxM)>();
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        lm_head_tiered_654_argmax_stage2_kernel,
        dim3(static_cast<uint32_t>(M), 1u, 1u), dim3(128u, 1u, 1u), 0, stream,
        stage_vals, stage_idx, d_argmax_out, banned_tok, banned_tok2);
    return hipGetLastError();
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_dola_apc_m854_int8sym_kernel(
    const LmHeadTiered654Params& p, const int32_t* d_fwd_perm, const float* d_h1_normed_f32,
    float* d_logits_final, int M, int h_stride_elems, int logits_stride_elems, float alpha,
    float beta, int32_t* d_argmax_out, cudaStream_t stream, bool mask_reserved_992_995,
    int32_t banned_tok, int32_t banned_tok2)
#else
hipError_t launch_dola_apc_m854_int8sym_kernel(
    const LmHeadTiered654Params& p, const int32_t* d_fwd_perm, const float* d_h1_normed_f32,
    float* d_logits_final, int M, int h_stride_elems, int logits_stride_elems, float alpha,
    float beta, int32_t* d_argmax_out, hipStream_t stream, bool mask_reserved_992_995,
    int32_t banned_tok, int32_t banned_tok2)
#endif
{
    if (!d_fwd_perm || !d_h1_normed_f32 || !d_logits_final || !p.row_sc) return hipErrorInvalidValue;
    if (p.g6_end_wg > p.g5_end_wg || p.g5_end_wg > kLmHeadTotalWgs) return hipErrorInvalidValue;
    if (p.g6_end_wg > 0u && (!p.w6_buf || (reinterpret_cast<uintptr_t>(p.w6_buf) & 15u) != 0u)) {
        return hipErrorInvalidValue;
    }
    if ((p.g5_end_wg - p.g6_end_wg) > 0u && !p.w5_buf) return hipErrorInvalidValue;
    if ((kLmHeadTotalWgs - p.g5_end_wg) > 0u && !p.w4_buf) return hipErrorInvalidValue;
    if (M < 1 || h_stride_elems < static_cast<int>(kLmHeadHiddenDim) ||
        logits_stride_elems < static_cast<int>(kLmHeadVocabSize) ||
        !std::isfinite(alpha) || !std::isfinite(beta) || beta <= 0.0f) {
        return hipErrorInvalidValue;
    }
    const float log_beta = std::log(std::max(beta, 1e-6f));
    hipLaunchKernelGGL(
        dola_apc_m854_int8sym_kernel,
        dim3(static_cast<uint32_t>(M), 1u, 1u), dim3(256u, 1u, 1u), 0, stream,
        d_h1_normed_f32, p.w6_buf, p.w5_buf, p.w4_buf, p.row_sc, d_fwd_perm, d_logits_final,
        p.g6_end_wg, p.g5_end_wg,
        static_cast<uint32_t>(h_stride_elems), static_cast<uint32_t>(logits_stride_elems),
        alpha, log_beta, d_argmax_out,
        mask_reserved_992_995 ? 1u : 0u, banned_tok, banned_tok2);
    return hipGetLastError();
}

#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_router_int8_gemv(const RouterInt8GemvParams& p, cudaStream_t stream)
#else
hipError_t launch_router_int8_gemv(const RouterInt8GemvParams& p, hipStream_t stream)
#endif
{
    if (!validate_router_int8_gemv_params(p)) return hipErrorInvalidValue;
    const bool has_mc = (p.mean_cone_f16 != nullptr);
    const bool has_div_gamma = (p.norm_w_div != nullptr);
    const bool fast_u4 =
        ((p.H & 511u) == 0u) &&
        ((p.x_stride_elems & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(p.q_packed) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(p.x_in) & 15u) == 0u) &&
        (!has_mc || (reinterpret_cast<uintptr_t>(p.mean_cone_f16) & 15u) == 0u) &&
        (!has_div_gamma || (reinterpret_cast<uintptr_t>(p.norm_w_div) & 15u) == 0u);
    const uint32_t grid_x = (p.E + 3u) >> 2;
    const dim3 block(128u, 1u, 1u);

    auto launch_cfg = [&]<int BM>() {
        const uint32_t grid_y = (p.M + static_cast<uint32_t>(BM) - 1u) / static_cast<uint32_t>(BM);
        const dim3 grid(grid_x, grid_y, 1u);
        auto fire = [&]<bool MC, bool U4>() {
            if (has_div_gamma) {
                hipLaunchKernelGGL(
                    (nemochonk_router_int8_gemv_kernel<BM, MC, U4, true>), grid, block, 0, stream,
                    p.q_packed, p.row_sc, MC ? p.mean_cone_f16 : nullptr, p.x_in, p.y_out,
                    p.E, p.H, p.M, p.x_stride_elems, p.y_stride_elems, p.d_early_stop, p.norm_w_div);
            } else {
                hipLaunchKernelGGL(
                    (nemochonk_router_int8_gemv_kernel<BM, MC, U4, false>), grid, block, 0, stream,
                    p.q_packed, p.row_sc, MC ? p.mean_cone_f16 : nullptr, p.x_in, p.y_out,
                    p.E, p.H, p.M, p.x_stride_elems, p.y_stride_elems, p.d_early_stop, nullptr);
            }
        };
        if (has_mc && fast_u4)      fire.template operator()<true, true>();
        else if (has_mc)            fire.template operator()<true, false>();
        else if (fast_u4)           fire.template operator()<false, true>();
        else                        fire.template operator()<false, false>();
    };

    switch (p.M) {
        case 1u: launch_cfg.template operator()<1>(); break;
        case 2u: launch_cfg.template operator()<2>(); break;
        case 3u: launch_cfg.template operator()<3>(); break;
        case 4u: launch_cfg.template operator()<4>(); break;
        case 5u: launch_cfg.template operator()<5>(); break;
        default: launch_cfg.template operator()<6>(); break;
    }
    return hipGetLastError();
}

}  // namespace v7_rdna3
}  // namespace nemochonk
}  // namespace hf

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
