// ============================================================================
// Block 6A: 4M+ Native Engine Profile RDNA3 Wave32 HIP Kernels
// ----------------------------------------------------------------------------
// Safety & Codegen Guarantees (AMD RDNA3 gfx1100, Wave32, ROCm 7.2 / Clang 22):
//   - Zero hipCUB / cub dependencies.
//   - Strictly width-32 shuffles ONLY (__shfl*(_, _, 32)) -> ROCm #6384 safe.
//   - Unconditional __syncthreads() between LDS write/read -> LLVM #207883 safe.
//   - Zero unaligned pointer casts / strict-aliasing UB (all packed loads/stores
//     use m4_memcpy).
//   - Zero FP64 instructions on device; 0 B per-thread scratch target.
//   - Zero host syncs / allocations; 100% HIP-graph-capture safe.
// ============================================================================

#include "nemochonk_4m_native.cuh"

#include <cstdint>

namespace hf {
namespace nemochonk {
namespace m4_native {

namespace {

// ----------------------------------------------------------------------------
// Predicated Early Exit (Scalar L0 Read)
// ----------------------------------------------------------------------------

__device__ __forceinline__ bool m4_early_stopped(const int32_t* d_early_stop) noexcept {
    if (d_early_stop == nullptr) {
        return false;
    }
#if defined(__HIP_PLATFORM_AMD__)
    const int st = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(const_cast<int32_t*>(d_early_stop),
                               __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
    return st != 0;
#else
    return *reinterpret_cast<const volatile int32_t*>(d_early_stop) != 0;
#endif
}

// ----------------------------------------------------------------------------
// Strictly Width-32 Shuffle & Ballot Helpers (ROCm #6384 Safe)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float m4_shfl_xor_w32(float v, int mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
#endif
}

__device__ __forceinline__ uint32_t m4_shfl_xor_u32_w32(uint32_t v, int mask) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
#endif
}

__device__ __forceinline__ int32_t m4_shfl_i32_w32(int32_t v, int src_lane) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane, 32);
#endif
}

__device__ __forceinline__ uint32_t m4_ballot_w32(int pred) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, pred));
#endif
}

__device__ __forceinline__ float m4_allreduce_sum_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = m4_fadd_rn(v, m4_shfl_xor_w32(v, off));
    }
    return v;
}

__device__ __forceinline__ float m4_allreduce_max_w32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, m4_shfl_xor_w32(v, off));
    }
    return v;
}

// Group-8 (8-lane) butterfly max: masks {4,2,1} isolate [0..7],[8..15],[16..23],[24..31].
__device__ __forceinline__ float m4_group8_max_w32(float v) noexcept {
    v = fmaxf(v, m4_shfl_xor_w32(v, 4));
    v = fmaxf(v, m4_shfl_xor_w32(v, 2));
    v = fmaxf(v, m4_shfl_xor_w32(v, 1));
    return v;
}

// Subspace orthogonal R-WHT-32 (+) R-WHT-64 (+) R-WHT-32 strictly in Wave32 registers.
// Lane mapping (4 dims/lane):
//   lanes [0..7]   -> prefix [0..31]  (R-WHT-32)
//   lanes [8..23]  -> middle [32..95] (R-WHT-64)
//   lanes [24..31] -> tail   [96..127](R-WHT-32)
// ZERO LDS, ZERO cross-subspace mixing, ALL lanes execute every shuffle unconditionally.
__device__ __forceinline__ void m4_rwht_32_64_32_wave32(
    float& v0, float& v1, float& v2, float& v3,
    int      lane,
    uint64_t seed_p,
    uint64_t seed_m,
    uint64_t seed_t) noexcept
{
    uint64_t seed = seed_p;
    int local_d0 = lane * 4;
    if (lane >= 24) {
        seed = seed_t;
        local_d0 = (lane - 24) * 4;
    } else if (lane >= 8) {
        seed = seed_m;
        local_d0 = (lane - 8) * 4;
    }
    v0 *= m4_det_sign(seed, local_d0 + 0);
    v1 *= m4_det_sign(seed, local_d0 + 1);
    v2 *= m4_det_sign(seed, local_d0 + 2);
    v3 *= m4_det_sign(seed, local_d0 + 3);

    // Intra-lane WHT-4 (len = 1, 2)
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

    // Inter-lane WHT-8 (masks 1, 2, 4): keeps [0..7], [8..15], [16..23], [24..31] isolated!
#pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
        const float p0 = m4_shfl_xor_w32(v0, mask);
        const float p1 = m4_shfl_xor_w32(v1, mask);
        const float p2 = m4_shfl_xor_w32(v2, mask);
        const float p3 = m4_shfl_xor_w32(v3, mask);
        const float sgn = ((lane & mask) == 0) ? 1.0f : -1.0f;
        v0 = p0 + sgn * v0;
        v1 = p1 + sgn * v1;
        v2 = p2 + sgn * v2;
        v3 = p3 + sgn * v3;
    }

    // Extra WHT stage (mask 8) applied STRICTLY to middle subspace lanes [8..23]!
    // All 32 lanes execute shuffles unconditionally (ROCm convergence safe).
    const float m0 = m4_shfl_xor_w32(v0, 8);
    const float m1 = m4_shfl_xor_w32(v1, 8);
    const float m2 = m4_shfl_xor_w32(v2, 8);
    const float m3 = m4_shfl_xor_w32(v3, 8);
    if (lane >= 8 && lane < 24) {
        const float sgn8 = (((lane - 8) & 8) == 0) ? 1.0f : -1.0f;
        v0 = m0 + sgn8 * v0;
        v1 = m1 + sgn8 * v1;
        v2 = m2 + sgn8 * v2;
        v3 = m3 + sgn8 * v3;
        v0 *= kM4InvSqrt64;
        v1 *= kM4InvSqrt64;
        v2 *= kM4InvSqrt64;
        v3 *= kM4InvSqrt64;
    } else {
        v0 *= kM4InvSqrt32;
        v1 *= kM4InvSqrt32;
        v2 *= kM4InvSqrt32;
        v3 *= kM4InvSqrt32;
    }
}

// ----------------------------------------------------------------------------
// Kernel 1: rqbalsa28_pack_store_kernel (+ _dpos graph-safe launcher)
//   1 Wave32 (32 lanes x 4 dims = 128 dims) packs 1 token into:
//     - RqBalsa28Row (28 B VRAM)
//     - RQTail64Row  (64 B cache-line-aligned Host-RAM tail, optional)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4)
void rqbalsa28_pack_store_kernel(
    const float* __restrict__  k_raw,
    const float* __restrict__  tk_matrix,
    RqBalsa28Row* __restrict__ out_rows,
    RQTail64Row* __restrict__  out_tails,
    int32_t* __restrict__      out_vault_count,
    const int32_t* __restrict__ d_pos_ptr,
    int                        pos_base,
    int                        M,
    M4PackParams               params,
    const int32_t* __restrict__ d_early_stop)
{
    if (m4_early_stopped(d_early_stop)) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int wave_id = tid >> 5;
    const int tok_off = static_cast<int>(blockIdx.x) * 8 + wave_id;
    if (tok_off >= M) return;

    const int base_pos = (d_pos_ptr != nullptr) ? *d_pos_ptr : pos_base;
    const int dst_pos  = base_pos + tok_off;
    if (dst_pos < 0) return;

    const float* k_src = k_raw + static_cast<size_t>(tok_off) * kM4Dim;
    const int d0 = lane * 4;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (tk_matrix != nullptr) {
        const float* r0 = tk_matrix + static_cast<size_t>(d0 + 0) * kM4Dim;
        const float* r1 = tk_matrix + static_cast<size_t>(d0 + 1) * kM4Dim;
        const float* r2 = tk_matrix + static_cast<size_t>(d0 + 2) * kM4Dim;
        const float* r3 = tk_matrix + static_cast<size_t>(d0 + 3) * kM4Dim;
        for (int c = 0; c < kM4Dim; ++c) {
            const float kv = k_src[c];
            v0 = m4_fma_rn(r0[c], kv, v0);
            v1 = m4_fma_rn(r1[c], kv, v1);
            v2 = m4_fma_rn(r2[c], kv, v2);
            v3 = m4_fma_rn(r3[c], kv, v3);
        }
    } else {
        v0 = k_src[d0 + 0];
        v1 = k_src[d0 + 1];
        v2 = k_src[d0 + 2];
        v3 = k_src[d0 + 3];
    }

    // Subspace orthogonal R-WHT-32 (+) R-WHT-64 (+) R-WHT-32 strictly in registers.
    m4_rwht_32_64_32_wave32(v0, v1, v2, v3, lane,
                            params.rwht_seed_p, params.rwht_seed_m, params.rwht_seed_t);

    // Per-group-32 symmetric mid-riser INT4 quantization (4 isolated 8-lane groups).
    const float local_amax = fmaxf(fmaxf(m4_abs_f32(v0), m4_abs_f32(v1)),
                                   fmaxf(m4_abs_f32(v2), m4_abs_f32(v3)));
    const float g_amax = m4_group8_max_w32(local_amax);
    const float raw_sc = (g_amax > 0.0f) ? m4_fmul_rn(g_amax, 1.0f / 7.5f) : 0.0f;
    const uint16_t h_sc = m4_f32_to_fp16_rn_bits(raw_sc);
    const float sc_f = m4_fp16_bits_to_f32(h_sc);
    const bool valid_sc = (g_amax > 0.0f && sc_f > 0.0f && m4_is_finite(sc_f));
    const float inv_sc = valid_sc ? (1.0f / sc_f) : 0.0f;
    const float eff_sc = valid_sc ? sc_f : 0.0f;

    int u0 = static_cast<int>(floorf(m4_fma_rn(v0, inv_sc, 8.0f)));
    int u1 = static_cast<int>(floorf(m4_fma_rn(v1, inv_sc, 8.0f)));
    int u2 = static_cast<int>(floorf(m4_fma_rn(v2, inv_sc, 8.0f)));
    int u3 = static_cast<int>(floorf(m4_fma_rn(v3, inv_sc, 8.0f)));
    u0 = (u0 < 0) ? 0 : ((u0 > 15) ? 15 : u0);
    u1 = (u1 < 0) ? 0 : ((u1 > 15) ? 15 : u1);
    u2 = (u2 < 0) ? 0 : ((u2 > 15) ? 15 : u2);
    u3 = (u3 < 0) ? 0 : ((u3 > 15) ? 15 : u3);

    const uint16_t packed = static_cast<uint16_t>(u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));
    const float kh0 = m4_fmul_rn(static_cast<float>(u0) - 7.5f, eff_sc);
    const float kh1 = m4_fmul_rn(static_cast<float>(u1) - 7.5f, eff_sc);
    const float kh2 = m4_fmul_rn(static_cast<float>(u2) - 7.5f, eff_sc);
    const float kh3 = m4_fmul_rn(static_cast<float>(u3) - 7.5f, eff_sc);

    RqBalsa28Row* dst_row = out_rows + static_cast<size_t>(dst_pos);
    if (lane < 8) {
        m4_memcpy(dst_row->prefix_i4 + lane * 2, &packed, sizeof(uint16_t));
        if (lane == 0) {
            m4_memcpy(&dst_row->prefix_sc, &h_sc, sizeof(uint16_t));
        }
    } else if (out_tails != nullptr) {
        RQTail64Row* dst_tail = out_tails + static_cast<size_t>(dst_pos);
        const int tl = lane - 8;
        m4_memcpy(dst_tail->tail_i4 + tl * 2, &packed, sizeof(uint16_t));
        if ((tl & 7) == 0) {
            m4_memcpy(&dst_tail->tail_sc[tl >> 3], &h_sc, sizeof(uint16_t));
        }
    }

    // 64-bit 1-bit RaBitQ sign mask on middle dims [32..95] (lanes [8..23]).
    const float alpha_eff = (params.alpha_m >= 0.0f && m4_is_finite(params.alpha_m))
        ? params.alpha_m : 0.0f;
    uint32_t s_word = 0u;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float t32_amax_local = 0.0f;
    if (lane >= 8 && lane < 24) {
        const bool p0 = (kh0 >= 0.0f);
        const bool p1 = (kh1 >= 0.0f);
        const bool p2 = (kh2 >= 0.0f);
        const bool p3 = (kh3 >= 0.0f);
        const uint32_t local_bits =
            (p0 ? 1u : 0u) | (p1 ? 2u : 0u) | (p2 ? 4u : 0u) | (p3 ? 8u : 0u);
        s_word = local_bits << ((lane & 7) * 4);
        r0 = m4_fsub_rn(kh0, p0 ? alpha_eff : -alpha_eff);
        r1 = m4_fsub_rn(kh1, p1 ? alpha_eff : -alpha_eff);
        r2 = m4_fsub_rn(kh2, p2 ? alpha_eff : -alpha_eff);
        r3 = m4_fsub_rn(kh3, p3 ? alpha_eff : -alpha_eff);
    } else if (lane >= 24) {
        r0 = kh0;
        r1 = kh1;
        r2 = kh2;
        r3 = kh3;
        t32_amax_local = fmaxf(fmaxf(m4_abs_f32(kh0), m4_abs_f32(kh1)),
                               fmaxf(m4_abs_f32(kh2), m4_abs_f32(kh3)));
    }

    // Reduce 32-bit sign words within [8..15] (low 32 bits) and [16..23] (high 32 bits).
    // All 32 lanes participate unconditionally.
    s_word |= m4_shfl_xor_u32_w32(s_word, 1);
    s_word |= m4_shfl_xor_u32_w32(s_word, 2);
    s_word |= m4_shfl_xor_u32_w32(s_word, 4);
    if (lane == 8) {
        m4_memcpy(dst_row->sketch_bits + 0, &s_word, sizeof(uint32_t));
    } else if (lane == 16) {
        m4_memcpy(dst_row->sketch_bits + 4, &s_word, sizeof(uint32_t));
    }

    // Overflow/underflow-safe exact dequantized residual norm r_k over dims [32..127].
    const float res_amax_local = fmaxf(fmaxf(m4_abs_f32(r0), m4_abs_f32(r1)),
                                       fmaxf(m4_abs_f32(r2), m4_abs_f32(r3)));
    const float res_amax = m4_allreduce_max_w32(res_amax_local);
    float rk_upper = 0.0f;
    if (res_amax > 0.0f) {
        if (!m4_is_finite(res_amax)) {
            rk_upper = m4_u32_to_f32(0x7F800000u);
        } else {
            float p2 = 1.0f, inv_p2 = 1.0f;
            m4_norm_pow2_rescale(res_amax, p2, inv_p2);
            const float s0 = m4_fmul_rn(r0, inv_p2);
            const float s1 = m4_fmul_rn(r1, inv_p2);
            const float s2 = m4_fmul_rn(r2, inv_p2);
            const float s3 = m4_fmul_rn(r3, inv_p2);
            const float ss_local = m4_fma_rn(s3, s3, m4_fma_rn(s2, s2, m4_fma_rn(s1, s1, m4_fmul_rn(s0, s0))));
            const float ss = m4_allreduce_sum_w32(ss_local);
            rk_upper = m4_finalize_norm_upper_96(ss, p2);
        }
    }

    // Optional tail-32 norm (dims [96..127]) for OOD Vault threshold comparison.
    bool is_vault = false;
    const bool tail_nonzero_any = (m4_allreduce_max_w32(
        (lane >= 8) ? local_amax : 0.0f) > 0.0f);
    if (params.vault_threshold > 0.0f && m4_is_finite(params.vault_threshold)) {
        if (params.vault_use_tail32) {
            const float t32_amax = m4_allreduce_max_w32(t32_amax_local);
            float t32_norm = 0.0f;
            if (t32_amax > 0.0f) {
                if (!m4_is_finite(t32_amax)) {
                    t32_norm = m4_u32_to_f32(0x7F800000u);
                } else {
                    float tp2 = 1.0f, tinv = 1.0f;
                    m4_norm_pow2_rescale(t32_amax, tp2, tinv);
                    const float z0 = (lane >= 24) ? m4_fmul_rn(kh0, tinv) : 0.0f;
                    const float z1 = (lane >= 24) ? m4_fmul_rn(kh1, tinv) : 0.0f;
                    const float z2 = (lane >= 24) ? m4_fmul_rn(kh2, tinv) : 0.0f;
                    const float z3 = (lane >= 24) ? m4_fmul_rn(kh3, tinv) : 0.0f;
                    const float tss_local = m4_fma_rn(z3, z3, m4_fma_rn(z2, z2, m4_fma_rn(z1, z1, m4_fmul_rn(z0, z0))));
                    t32_norm = m4_finalize_norm_upper_96(m4_allreduce_sum_w32(tss_local), tp2);
                }
            }
            is_vault = (t32_norm > params.vault_threshold);
        } else {
            is_vault = (rk_upper > params.vault_threshold);
        }
    }

    if (lane == 0) {
        uint16_t h_rk = static_cast<uint16_t>(m4_f32_to_fp16_ceil_bits(rk_upper) & 0x7FFFu);
        if (is_vault) h_rk |= kM4RqBalsaVaultBit;
        m4_memcpy(&dst_row->tail_norm_fp16, &h_rk, sizeof(uint16_t));
        if (out_vault_count != nullptr && is_vault) {
            atomicAdd(out_vault_count, 1);
        }
        if (out_tails != nullptr) {
            RQTail64Row* dst_tail = out_tails + static_cast<size_t>(dst_pos);
            uint16_t tflags = 0u;
            if (is_vault) tflags |= kM4RqTailFlagVault;
            if (!tail_nonzero_any) tflags |= kM4RqTailFlagZero;
            if (!m4_is_finite(rk_upper)) tflags |= kM4RqTailFlagOverflow;
            dst_tail->flags = tflags;
            dst_tail->rk_exact_f32 = rk_upper;
            dst_tail->token_pos_tag = static_cast<uint32_t>(dst_pos);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: rqbalsa28_m11_register_filter_union_kernel
//   Dedicated M=1..11 Wave32 register scorer + ZERO-ATOMIC union bitset!
//   - LDS holds q[M][4][96] (16.5 KiB max), precomputed L1 norms (352 B),
//     w[M][4] (176 B), q_res_norms[M][4] (176 B), and thresholds (132 B).
//   - All 32 lanes read the exact same (m, h, d) address -> hardware LDS
//     broadcast (ZERO bank conflicts!).
//   - Each Wave32 owns an aligned 32-token tile -> __ballot(survives) writes
//     out_union_bitset[tile] with ZERO atomics!
//   - Single wave-aggregated atomicAdd appends unique survivors to out_union_idx
//     with overflow-safe fallback flag.
//   - Opus P2 #4: Vaulted rows (bit 15 == 1) and non-finite r_k ALWAYS survive
//     (and bypass PageBalsaBucket68 skip!).
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 3)
void rqbalsa28_m11_register_filter_union_kernel(
    const float* __restrict__          q_heads,            // [M * 4 * 128]
    const float* __restrict__          q_res_norms,        // [M * 4]
    const float* __restrict__          w_heads,            // [M * 4]
    const RqBalsa28Row* __restrict__   rq_rows,            // [seq_len]
    const uint32_t* __restrict__       bucket_active_mask, // optional
    const uint16_t* __restrict__       token_bucket_ids,   // optional
    const M4GvrThreshold* __restrict__ d_thresh,           // optional [M]
    int                                M,
    int                                seq_len_arg,
    const int32_t* __restrict__        d_seq_len,
    uint32_t* __restrict__             out_union_bitset,
    int32_t* __restrict__              out_union_idx,
    M4UnionFilterState* __restrict__   d_state,
    M4FilterParams                     params,
    const int32_t* __restrict__        d_early_stop)
{
    if (m4_early_stopped(d_early_stop)) return;
    if (M <= 0 || M > kM4MaxVerifyM) return;

    const int seq_len = (d_seq_len != nullptr) ? *d_seq_len : seq_len_arg;
    if (seq_len <= 0) return;

    __shared__ float    s_q[kM4MaxVerifyM][kM4Heads][kM4VramScanDim96]; // 16,896 B
    __shared__ float    s_q_pref_l1[kM4MaxVerifyM][kM4Heads];           //    176 B
    __shared__ float    s_q_mid_l1[kM4MaxVerifyM][kM4Heads];            //    176 B
    __shared__ float    s_w[kM4MaxVerifyM][kM4Heads];                   //    176 B
    __shared__ float    s_q_res_norm[kM4MaxVerifyM][kM4Heads];          //    176 B
    __shared__ float    s_tau[kM4MaxVerifyM];                           //     44 B
    __shared__ int32_t  s_tau_idx[kM4MaxVerifyM];                       //     44 B
    __shared__ int32_t  s_tau_active[kM4MaxVerifyM];                    //     44 B

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave_id = tid >> 5;

    // Cooperative LDS preload of q[M][4][96] (zero race after __syncthreads).
    const int total_q = M * kM4Heads * kM4VramScanDim96;
    for (int idx = tid; idx < total_q; idx += kM4BlockThreads) {
        const int d = idx % kM4VramScanDim96;
        const int mh = idx / kM4VramScanDim96;
        const int h = mh & 3;
        const int m = mh >> 2;
        s_q[m][h][d] = q_heads[(static_cast<size_t>(m) * kM4Heads + h) * kM4Dim + d];
    }

    const int total_mh = M * kM4Heads;
    for (int mh = tid; mh < total_mh; mh += kM4BlockThreads) {
        const int m = mh >> 2;
        const int h = mh & 3;
        s_w[m][h] = w_heads[mh];
        s_q_res_norm[m][h] = q_res_norms[mh];
        const float* qh = q_heads + (static_cast<size_t>(m) * kM4Heads + h) * kM4Dim;
        float pl1 = 0.0f;
        for (int d = 0; d < 32; ++d) pl1 = m4_fadd_rn(pl1, m4_abs_f32(qh[d]));
        float ml1 = 0.0f;
        for (int d = 32; d < 96; ++d) ml1 = m4_fadd_rn(ml1, m4_abs_f32(qh[d]));
        s_q_pref_l1[m][h] = pl1;
        s_q_mid_l1[m][h]  = ml1;
    }

    if (tid < M) {
        if (d_thresh != nullptr) {
            s_tau[tid]        = d_thresh[tid].tau_score;
            s_tau_idx[tid]    = d_thresh[tid].tau_idx;
            s_tau_active[tid] = d_thresh[tid].active;
        } else {
            s_tau[tid]        = 0.0f;
            s_tau_idx[tid]    = 0;
            s_tau_active[tid] = 0;
        }
    }
    __syncthreads();

    const bool alpha_bad = (!m4_is_finite(params.alpha_m) || params.alpha_m < 0.0f);
    const float alpha_eff = alpha_bad ? 0.0f : params.alpha_m;
    const bool use_buckets = (bucket_active_mask != nullptr && token_bucket_ids != nullptr);
    const int n_tiles = (seq_len + 31) >> 5;
    const int global_wave = static_cast<int>(blockIdx.x) * 8 + wave_id;
    const int wave_stride = static_cast<int>(gridDim.x) * 8;

    for (int tile = global_wave; tile < n_tiles; tile += wave_stride) {
        const int tok_idx = (tile << 5) + lane;
        bool survives = false;
        bool saw_vault = false;

        if (tok_idx < seq_len) {
            const RqBalsa28Row* rp = rq_rows + static_cast<size_t>(tok_idx);
            uint16_t raw_tn = 0u;
            m4_memcpy(&raw_tn, &rp->tail_norm_fp16, sizeof(uint16_t));
            const bool is_vault = (raw_tn & kM4RqBalsaVaultBit) != 0u;
            const float r_k = m4_fp16_bits_to_f32(static_cast<uint16_t>(raw_tn & 0x7FFFu));

            if (is_vault || !m4_is_finite(r_k) || alpha_bad) {
                // Opus P2 #4: Vaulted row without exact tail & overflowed r_k ALWAYS survive!
                survives = true;
                saw_vault = is_vault;
            } else {
                bool bucket_ok = true;
                if (use_buckets) {
                    const uint32_t local_bid = static_cast<uint32_t>(token_bucket_ids[tok_idx]);
                    const uint32_t gbid = (params.bucket_chunk_size > 0)
                        ? (static_cast<uint32_t>(tok_idx / params.bucket_chunk_size) *
                           static_cast<uint32_t>(params.buckets_per_chunk) + local_bid)
                        : local_bid;
                    bucket_ok = ((bucket_active_mask[gbid >> 5] >> (gbid & 31u)) & 1u) != 0u;
                }

                if (bucket_ok) {
                    // Check if any row has inactive threshold (unconditional accept).
                    bool any_inactive = false;
                    for (int m = 0; m < M; ++m) {
                        if (s_tau_active[m] == 0) {
                            any_inactive = true;
                            break;
                        }
                    }
                    if (any_inactive) {
                        survives = true;
                    } else {
                        // Load packed 28B row once into scalar registers (zero scratch, zero UB!).
                        uint32_t pw0 = 0u, pw1 = 0u, pw2 = 0u, pw3 = 0u;
                        uint16_t h_sc = 0u;
                        uint32_t s_lo = 0u, s_hi = 0u;
                        m4_memcpy(&pw0, rp->prefix_i4 +  0, sizeof(uint32_t));
                        m4_memcpy(&pw1, rp->prefix_i4 +  4, sizeof(uint32_t));
                        m4_memcpy(&pw2, rp->prefix_i4 +  8, sizeof(uint32_t));
                        m4_memcpy(&pw3, rp->prefix_i4 + 12, sizeof(uint32_t));
                        m4_memcpy(&h_sc, &rp->prefix_sc, sizeof(uint16_t));
                        m4_memcpy(&s_lo, rp->sketch_bits + 0, sizeof(uint32_t));
                        m4_memcpy(&s_hi, rp->sketch_bits + 4, sizeof(uint32_t));

                        const float sc_raw = m4_fp16_bits_to_f32(h_sc);
                        const float eff_sc = (sc_raw > 0.0f && m4_is_finite(sc_raw)) ? sc_raw : 0.0f;

                        // Outer loop over M=1..11 verify rows; short-circuit lane once accepted.
                        // Scalar accumulators (no runtime-indexed local arrays -> 0 B scratch!).
                        for (int m = 0; m < M && !survives; ++m) {
                            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll 1
                            for (int h = 0; h < kM4Heads; ++h) {
                                const float* sq_mh = s_q[m][h];
                                float p_sum = 0.0f;
#pragma unroll 1
                                for (int w = 0; w < 4; ++w) {
                                    uint32_t pw = (w == 0) ? pw0 : ((w == 1) ? pw1 : ((w == 2) ? pw2 : pw3));
                                    const int dbase = w * 8;
#pragma unroll 1
                                    for (int n = 0; n < 8; ++n) {
                                        const float kf = static_cast<float>(pw & 0xFu) - 7.5f;
                                        p_sum = m4_fma_rn(sq_mh[dbase + n], kf, p_sum);
                                        pw >>= 4;
                                    }
                                }
                                float s_sum = 0.0f;
                                uint32_t ml = s_lo;
#pragma unroll 1
                                for (int i = 0; i < 32; ++i) {
                                    const float qv = sq_mh[32 + i];
                                    const uint32_t sgn_flip = ((ml & 1u) ^ 1u) << 31;
                                    s_sum = m4_fadd_rn(s_sum, m4_u32_to_f32(m4_f32_to_u32(qv) ^ sgn_flip));
                                    ml >>= 1;
                                }
                                uint32_t mh = s_hi;
#pragma unroll 1
                                for (int i = 0; i < 32; ++i) {
                                    const float qv = sq_mh[64 + i];
                                    const uint32_t sgn_flip = ((mh & 1u) ^ 1u) << 31;
                                    s_sum = m4_fadd_rn(s_sum, m4_u32_to_f32(m4_f32_to_u32(qv) ^ sgn_flip));
                                    mh >>= 1;
                                }
                                const float z_vram = m4_fma_rn(s_sum, alpha_eff, m4_fmul_rn(p_sum, eff_sc));
                                // Sound upper bound on sum_{d=0..95} |q_d * k_vram_d|:
                                const float p_abs_up = m4_fmul_rn(m4_fmul_rn(7.5f, eff_sc), s_q_pref_l1[m][h]);
                                const float m_abs_up = m4_fmul_rn(alpha_eff, s_q_mid_l1[m][h]);
                                const float abs_up   = m4_f32_next_up_nonneg(m4_fadd_rn(p_abs_up, m_abs_up));
                                const float e_prod   = m4_fmul_rn(s_q_res_norm[m][h], r_k);
                                const float th       = m4_head_upper_term_f32(z_vram, abs_up, e_prod, s_w[m][h]);
                                if (h == 0) t0 = th;
                                else if (h == 1) t1 = th;
                                else if (h == 2) t2 = th;
                                else t3 = th;
                            }
                            const float u_mi = m4_combine_4head_upper_f32(t0, t1, t2, t3);
                            const float tau_m = s_tau[m];
                            if (u_mi > tau_m || (u_mi == tau_m && tok_idx <= s_tau_idx[m])) {
                                survives = true;
                            }
                        }
                    }
                }
            }
        }

        // ZERO-ATOMIC 32-bit union bitset store (512 KiB @ 4Mi tokens!).
        const uint32_t surv_mask  = m4_ballot_w32(survives ? 1 : 0);
        const uint32_t vault_mask = m4_ballot_w32(saw_vault ? 1 : 0);
        if (lane == 0 && out_union_bitset != nullptr) {
            out_union_bitset[tile] = surv_mask;
        }
        if (lane == 0 && d_state != nullptr && vault_mask != 0u) {
            atomicAdd(&d_state->vault_seen, __popc(vault_mask));
        }

        // Single wave-aggregated atomicAdd for compacted unique survivor list.
        if (surv_mask != 0u && d_state != nullptr) {
            const int n_wave = __popc(surv_mask);
            int32_t base_out = 0;
            if (lane == 0) {
                base_out = atomicAdd(&d_state->survivor_count, n_wave);
                const uint32_t cap = (params.max_survivors > 0)
                    ? static_cast<uint32_t>(params.max_survivors) : 0u;
                const uint32_t ubase = static_cast<uint32_t>(base_out);
                const uint32_t un = static_cast<uint32_t>(n_wave);
                if (base_out < 0 || ubase > cap || un > (cap - ubase)) {
                    atomicExch(&d_state->overflow_flag, 1);
                }
            }
            base_out = m4_shfl_i32_w32(base_out, 0);
            if (survives && out_union_idx != nullptr && base_out >= 0) {
                const uint32_t prefix_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
                const int rank = __popc(surv_mask & prefix_mask);
                const int dst = base_out + rank;
                if (dst >= 0 && dst < params.max_survivors) {
                    out_union_idx[dst] = tok_idx;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: rqbalsa28_union_exact_refine_m11_kernel
//   Reads each unique surviving key's 64 B aligned RQTail64Row ONCE across all
//   M=1..11 verify rows and computes exact 128-dim signed-ReLU scores!
//   Falls back cleanly to exact full scan [0..seq_len) if overflow != 0.
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 2)
void rqbalsa28_union_exact_refine_m11_kernel(
    const float* __restrict__              q_heads,
    const float* __restrict__              w_heads,
    const RqBalsa28Row* __restrict__       rq_rows,
    const RQTail64Row* __restrict__        tail_rows,
    const int32_t* __restrict__            union_survivor_idx,
    const M4UnionFilterState* __restrict__ d_state,
    int                                    M,
    int                                    seq_len_arg,
    const int32_t* __restrict__            d_seq_len,
    int                                    max_survivors,
    uint32_t* __restrict__                 out_keys,
    int32_t* __restrict__                  out_idx,
    float* __restrict__                    out_scores,
    int32_t* __restrict__                  out_count,
    int32_t* __restrict__                  out_truncated,
    int                                    out_cap,
    int                                    out_stride,
    const int32_t* __restrict__            d_early_stop)
{
    if (m4_early_stopped(d_early_stop)) return;
    if (M <= 0 || M > kM4MaxVerifyM) return;

    const int seq_len = (d_seq_len != nullptr) ? *d_seq_len : seq_len_arg;
    if (seq_len <= 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (out_count != nullptr) *out_count = 0;
            if (out_truncated != nullptr) *out_truncated = 0;
        }
        return;
    }

    const bool full_scan =
        (d_state == nullptr) ||
        (d_state->overflow_flag != 0) ||
        (d_state->survivor_count < 0) ||
        (d_state->survivor_count > max_survivors) ||
        (union_survivor_idx == nullptr);
    const int n_eval = full_scan ? seq_len : d_state->survivor_count;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (out_count != nullptr) *out_count = n_eval;
        if (out_truncated != nullptr) *out_truncated = (n_eval > out_cap) ? 1 : 0;
    }
    const int n_emit = (n_eval < out_cap) ? n_eval : out_cap;
    if (n_emit <= 0) return;

    // SoA LDS layout s_q[m][h][c][lane]: 32 unique banks -> ZERO bank conflicts!
    // Max size: 11 * 4 * 4 * 32 * 4 B = 22,528 B (22.0 KiB).
    __shared__ float s_q[kM4MaxVerifyM][kM4Heads][4][kM4WaveSize];
    __shared__ float s_w[kM4MaxVerifyM][kM4Heads];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave_id = tid >> 5;

    const int total_q = M * kM4Heads * kM4Dim;
    for (int idx = tid; idx < total_q; idx += kM4BlockThreads) {
        const int d  = idx & 127;
        const int mh = idx >> 7;
        const int h  = mh & 3;
        const int m  = mh >> 2;
        const int c  = d & 3;
        const int l  = d >> 2;
        s_q[m][h][c][l] = q_heads[idx];
    }
    const int total_mh = M * kM4Heads;
    for (int mh = tid; mh < total_mh; mh += kM4BlockThreads) {
        s_w[mh >> 2][mh & 3] = w_heads[mh];
    }
    __syncthreads();

    const int global_wave = static_cast<int>(blockIdx.x) * 8 + wave_id;
    const int wave_stride = static_cast<int>(gridDim.x) * 8;

    for (int k = global_wave; k < n_emit; k += wave_stride) {
        const int32_t tok_idx = full_scan ? k : union_survivor_idx[k];
        if (tok_idx < 0 || tok_idx >= seq_len) continue;

        // Read key ONCE across all M=1..11 verify rows:
        //   lanes [0..7]  -> 16B prefix + 2B scale from VRAM RqBalsa28Row
        //   lanes [8..31] -> 48B INT4 + 6B scales from single 64B cache-line RQTail64Row!
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (lane < 8) {
            const RqBalsa28Row* rp = rq_rows + static_cast<size_t>(tok_idx);
            uint16_t packed = 0u;
            uint16_t h_sc   = 0u;
            m4_memcpy(&packed, rp->prefix_i4 + lane * 2, sizeof(uint16_t));
            m4_memcpy(&h_sc,   &rp->prefix_sc, sizeof(uint16_t));
            const float sc_raw = m4_fp16_bits_to_f32(h_sc);
            const float eff_sc = (sc_raw > 0.0f && m4_is_finite(sc_raw)) ? sc_raw : 0.0f;
            k0 = m4_fmul_rn(static_cast<float>( packed        & 0xFu) - 7.5f, eff_sc);
            k1 = m4_fmul_rn(static_cast<float>((packed >>  4) & 0xFu) - 7.5f, eff_sc);
            k2 = m4_fmul_rn(static_cast<float>((packed >>  8) & 0xFu) - 7.5f, eff_sc);
            k3 = m4_fmul_rn(static_cast<float>((packed >> 12) & 0xFu) - 7.5f, eff_sc);
        } else if (tail_rows != nullptr) {
            const RQTail64Row* tp = tail_rows + static_cast<size_t>(tok_idx);
            const int tl = lane - 8;
            uint16_t packed = 0u;
            uint16_t h_sc   = 0u;
            m4_memcpy(&packed, tp->tail_i4 + tl * 2, sizeof(uint16_t));
            m4_memcpy(&h_sc,   &tp->tail_sc[tl >> 3], sizeof(uint16_t));
            const float sc_raw = m4_fp16_bits_to_f32(h_sc);
            const float eff_sc = (sc_raw > 0.0f && m4_is_finite(sc_raw)) ? sc_raw : 0.0f;
            k0 = m4_fmul_rn(static_cast<float>( packed        & 0xFu) - 7.5f, eff_sc);
            k1 = m4_fmul_rn(static_cast<float>((packed >>  4) & 0xFu) - 7.5f, eff_sc);
            k2 = m4_fmul_rn(static_cast<float>((packed >>  8) & 0xFu) - 7.5f, eff_sc);
            k3 = m4_fmul_rn(static_cast<float>((packed >> 12) & 0xFu) - 7.5f, eff_sc);
        }

        for (int m = 0; m < M; ++m) {
            float d0 = m4_fma_rn(s_q[m][0][0][lane], k0,
                       m4_fma_rn(s_q[m][0][1][lane], k1,
                       m4_fma_rn(s_q[m][0][2][lane], k2,
                                 m4_fmul_rn(s_q[m][0][3][lane], k3))));
            float d1 = m4_fma_rn(s_q[m][1][0][lane], k0,
                       m4_fma_rn(s_q[m][1][1][lane], k1,
                       m4_fma_rn(s_q[m][1][2][lane], k2,
                                 m4_fmul_rn(s_q[m][1][3][lane], k3))));
            float d2 = m4_fma_rn(s_q[m][2][0][lane], k0,
                       m4_fma_rn(s_q[m][2][1][lane], k1,
                       m4_fma_rn(s_q[m][2][2][lane], k2,
                                 m4_fmul_rn(s_q[m][2][3][lane], k3))));
            float d3 = m4_fma_rn(s_q[m][3][0][lane], k0,
                       m4_fma_rn(s_q[m][3][1][lane], k1,
                       m4_fma_rn(s_q[m][3][2][lane], k2,
                                 m4_fmul_rn(s_q[m][3][3][lane], k3))));

            d0 = m4_allreduce_sum_w32(d0);
            d1 = m4_allreduce_sum_w32(d1);
            d2 = m4_allreduce_sum_w32(d2);
            d3 = m4_allreduce_sum_w32(d3);

            if (lane == 0) {
                float total = 0.0f;
                if (d0 > 0.0f) total = m4_fma_rn(s_w[m][0], d0, total);
                if (d1 > 0.0f) total = m4_fma_rn(s_w[m][1], d1, total);
                if (d2 > 0.0f) total = m4_fma_rn(s_w[m][2], d2, total);
                if (d3 > 0.0f) total = m4_fma_rn(s_w[m][3], d3, total);

                const size_t dst = static_cast<size_t>(m) * static_cast<size_t>(out_stride) +
                                   static_cast<size_t>(k);
                if (out_scores != nullptr) out_scores[dst] = total;
                if (out_keys != nullptr)   out_keys[dst]   = m4_f32_to_sortable_u32(total);
                if (out_idx != nullptr)    out_idx[dst]    = tok_idx;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 4: hot_slot_indirect_bind_kernel (ROCm/hip#3887 1-Level Indirection)
// ----------------------------------------------------------------------------

__global__ __launch_bounds__(32, 1)
void hot_slot_indirect_bind_kernel(
    const DeviceHotSlotTable* __restrict__ d_table,
    const int32_t* __restrict__            d_active_slot_idx,
    const uint64_t* __restrict__           d_expected_gen,
    DeviceActiveSlotPointers* __restrict__ d_out_active,
    int32_t* __restrict__                  d_out_seq_len,
    const int32_t* __restrict__            d_early_stop)
{
    if (m4_early_stopped(d_early_stop)) return;
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    const int32_t slot_id = (d_active_slot_idx != nullptr) ? *d_active_slot_idx : -1;
    const bool check_gen  = (d_expected_gen != nullptr);
    const uint64_t exp_g  = check_gen ? *d_expected_gen : 0ULL;

    DeviceActiveSlotPointers resolved{};
    if (d_table != nullptr) {
        (void)m4_resolve_hot_slot(*d_table, slot_id, check_gen, exp_g, &resolved);
    } else {
        resolved.slot_id = slot_id;
        resolved.valid = 0;
        resolved.stale_error = 1;
    }

    if (d_out_active != nullptr) {
        *d_out_active = resolved;
    }
    if (d_out_seq_len != nullptr) {
        *d_out_seq_len = resolved.valid ? resolved.seq_len : 0;
    }
}

} // namespace

// ----------------------------------------------------------------------------
// Host Launch Wrappers (100% HIP-Graph-Safe: Zero Syncs, Zero Allocations!)
// ----------------------------------------------------------------------------

void launch_rqbalsa28_pack_store(
    const float*        k_raw,
    const float*        tk_matrix,
    RqBalsa28Row*       out_rows,
    RQTail64Row*        out_tails,
    int32_t*            out_vault_count,
    int                 pos_base,
    int                 M,
    const M4PackParams& params,
    M4_STREAM           stream,
    const int32_t*      d_early_stop)
{
    if (k_raw == nullptr || out_rows == nullptr || M <= 0) return;
    const int grid = (M + 7) / 8;
    hipLaunchKernelGGL(
        rqbalsa28_pack_store_kernel,
        dim3(static_cast<unsigned int>(grid)),
        dim3(kM4BlockThreads),
        0,
        stream,
        k_raw, tk_matrix, out_rows, out_tails, out_vault_count,
        nullptr, pos_base, M, params, d_early_stop);
}

void launch_rqbalsa28_pack_store_dpos(
    const float*        k_raw,
    const float*        tk_matrix,
    RqBalsa28Row*       out_rows,
    RQTail64Row*        out_tails,
    int32_t*            out_vault_count,
    const int32_t*      d_pos_ptr,
    int                 M,
    const M4PackParams& params,
    M4_STREAM           stream,
    const int32_t*      d_early_stop)
{
    if (k_raw == nullptr || out_rows == nullptr || d_pos_ptr == nullptr || M <= 0) return;
    const int grid = (M + 7) / 8;
    hipLaunchKernelGGL(
        rqbalsa28_pack_store_kernel,
        dim3(static_cast<unsigned int>(grid)),
        dim3(kM4BlockThreads),
        0,
        stream,
        k_raw, tk_matrix, out_rows, out_tails, out_vault_count,
        d_pos_ptr, 0, M, params, d_early_stop);
}

void launch_rqbalsa28_m11_register_filter_union(
    const float*          q_heads,
    const float*          q_res_norms,
    const float*          w_heads,
    const RqBalsa28Row*   rq_rows,
    const uint32_t*       bucket_active_mask,
    const uint16_t*       token_bucket_ids,
    const M4GvrThreshold* d_thresh,
    int                   M,
    int                   seq_len,
    uint32_t*             out_union_bitset,
    int32_t*              out_union_idx,
    M4UnionFilterState*   d_state,
    const M4FilterParams& params,
    M4_STREAM             stream,
    const int32_t*        d_seq_len,
    const int32_t*        d_early_stop)
{
    if (q_heads == nullptr || q_res_norms == nullptr || w_heads == nullptr ||
        rq_rows == nullptr || M <= 0 || M > kM4MaxVerifyM) {
        return;
    }
    if (d_seq_len == nullptr && seq_len <= 0) return;
    const int max_tiles = (d_seq_len != nullptr)
        ? ((seq_len > 0) ? ((seq_len + 31) >> 5) : 1024)
        : ((seq_len + 31) >> 5);
    int grid = (max_tiles + 7) / 8;
    if (grid > 384) grid = 384; // 96 CUs * 4 CTAs/CU cap for high wave residency
    if (grid < 1) grid = 1;
    hipLaunchKernelGGL(
        rqbalsa28_m11_register_filter_union_kernel,
        dim3(static_cast<unsigned int>(grid)),
        dim3(kM4BlockThreads),
        0,
        stream,
        q_heads, q_res_norms, w_heads, rq_rows,
        bucket_active_mask, token_bucket_ids, d_thresh,
        M, seq_len, d_seq_len,
        out_union_bitset, out_union_idx, d_state, params, d_early_stop);
}

void launch_rqbalsa28_union_exact_refine_m11(
    const float*              q_heads,
    const float*              w_heads,
    const RqBalsa28Row*       rq_rows,
    const RQTail64Row*        tail_rows,
    const int32_t*            union_survivor_idx,
    const M4UnionFilterState* d_state,
    int                       M,
    int                       seq_len,
    int                       max_survivors,
    uint32_t*                 out_keys,
    int32_t*                  out_idx,
    float*                    out_scores,
    int32_t*                  out_count,
    int32_t*                  out_truncated,
    int                       out_cap,
    int                       out_stride,
    M4_STREAM                 stream,
    const int32_t*            d_seq_len,
    const int32_t*            d_early_stop)
{
    if (q_heads == nullptr || w_heads == nullptr || rq_rows == nullptr ||
        M <= 0 || M > kM4MaxVerifyM || out_cap <= 0 || out_stride < out_cap) {
        return;
    }
    if (d_seq_len == nullptr && seq_len <= 0) return;
    int est_eval = (d_state != nullptr && max_survivors > 0) ? max_survivors : seq_len;
    if (est_eval < 1) est_eval = 1;
    int grid = (est_eval + 7) / 8;
    if (grid > 384) grid = 384;
    if (grid < 1) grid = 1;
    hipLaunchKernelGGL(
        rqbalsa28_union_exact_refine_m11_kernel,
        dim3(static_cast<unsigned int>(grid)),
        dim3(kM4BlockThreads),
        0,
        stream,
        q_heads, w_heads, rq_rows, tail_rows, union_survivor_idx, d_state,
        M, seq_len, d_seq_len,
        max_survivors, out_keys, out_idx, out_scores,
        out_count, out_truncated, out_cap, out_stride, d_early_stop);
}

void launch_hot_slot_indirect_bind(
    const DeviceHotSlotTable* d_table,
    const int32_t*            d_active_slot_idx,
    const uint64_t*           d_expected_gen,
    DeviceActiveSlotPointers* d_out_active,
    int32_t*                  d_out_seq_len,
    M4_STREAM                 stream,
    const int32_t*            d_early_stop)
{
    if (d_out_active == nullptr && d_out_seq_len == nullptr) return;
    hipLaunchKernelGGL(
        hot_slot_indirect_bind_kernel,
        dim3(1u),
        dim3(32u),
        0,
        stream,
        d_table, d_active_slot_idx, d_expected_gen,
        d_out_active, d_out_seq_len, d_early_stop);
}

} // namespace m4_native
} // namespace nemochonk
} // namespace hf
