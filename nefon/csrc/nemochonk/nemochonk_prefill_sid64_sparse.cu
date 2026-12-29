// ============================================================================
// Wave-80 Pillar 3: Pure-GPU GpuSid64 Prefill 64-Query Tile Screener (Mode A)
// & 4096-Row Active-Slab Mask Emitter (Mode B) for OpusK2 V2_INLINE SPARSE=true
// ============================================================================
// Offline gfx1100 compile (0% GPU):
//   /home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/llvm/bin/clang++ \
//     -x hip --offload-arch=gfx1100 -O3 -std=gnu++20 \
//     -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off -DNDEBUG -fPIC \
//     -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 \
//     -I/home/hornung/AI/MegaSlot/nefon/include \
//     -I/home/hornung/AI/MegaSlot/nefon/include/hip_compat \
//     -include /home/hornung/AI/MegaSlot/nefon/include/hip_compat/cuda_runtime.h \
//     -DW80_USE_MEGASLOT_HEADERS=1 \
//     -c w80_prefill_sid64_screener.cu -o w80_prefill_sid64_screener.o
//
// Design guarantees:
//   - 0 mutable __device__ globals
//   - 0 hipMemcpyAsync / hipMemsetAsync inside any launcher
//   - 0 Arg::Opaque parameters (strictly single-level pointers & primitives)
//   - 0/0 VGPR/SGPR spills on gfx1100
//   - 0 live VOPD hazards (compiled with -amdgpu-enable-vopd=0)
//   - Strictly ascending DsaSidPruneView rows (default EMIT_BLOCK_SIZE=128)
// ============================================================================

#include "nemochonk_prefill_sid64_sparse.cuh"

#if !W80_SID_HAS_HIP
#error "nemochonk_prefill_sid64_sparse.cu must be compiled with HIP/clang++ -x hip"
#endif

#include <hip/hip_runtime.h>
#include <cfloat>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define W80_SID_RDNA3_WMMA 1
#else
#define W80_SID_RDNA3_WMMA 0
#endif

namespace hf {
namespace nemochonk {
namespace w80_prefill_sid {
namespace {

using w80_h16 = _Float16 __attribute__((ext_vector_type(16)));
using w80_f8  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float w80_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float w80_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t w80_warp_prefix_incl_u32(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ uint32_t w80_wave_or_u32(uint32_t v) {
    return static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, v != 0u) != 0u);
}

__device__ __forceinline__ w80_f8 w80_wmma_f16(const w80_h16& a, const w80_h16& b, w80_f8 c) {
#if W80_SID_RDNA3_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int hi16 = lane >> 4;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_m = (v << 1) | hi16;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float av = __shfl_sync(0xFFFFFFFFu, static_cast<float>(a[k]), src_m);
            acc = fmaf(av, static_cast<float>(b[k]), acc);
        }
        c[v] += acc;
    }
    return c;
#endif
}

__device__ __forceinline__ const uint8_t* w80_resolve_i4_row(
    int tok,
    const uint8_t* idx_k_cold,
    const uint8_t* idx_k_hot,
    int hot_prefix_end)
{
    if (idx_k_hot != nullptr && tok < hot_prefix_end) {
        return idx_k_hot + static_cast<size_t>(tok) * 72ULL;
    }
    return idx_k_cold + static_cast<size_t>(tok) * 72ULL;
}

__device__ __forceinline__ uint16_t w80_load_u16_aligned(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(uint16_t));
    return v;
}

// ============================================================================
// Shared 16-query sub-tile LDS bundle (~19.1 KiB, fits 3 CTAs/WGP with s_c16!)
// ============================================================================
struct alignas(16) W80QSubLds {
    _Float16 q16[kSubQueries][kSid64Heads][kSid64HeadDim]; // 16,384 B
    float    q_sc_pre[kSubQueries][kSid64Heads];          //    256 B
    float    w_eval[kSubQueries][kSid64Heads];            //    256 B
    float    q_norm[kSubQueries][kSid64Heads];            //    256 B
    float    q16_norm[kSubQueries][kSid64Heads];          //    256 B
    float    q_fp16_err[kSubQueries][kSid64Heads];        //    256 B
    float    q_l1[kSubQueries][kSid64Heads];              //    256 B
    float    q_unc_l2[kSubQueries][kSid64Heads];          //    256 B
    float    q_unc_l1[kSubQueries][kSid64Heads];          //    256 B
    float    abs_norm[kSubQueries][16];                   //  1,024 B
    float    awqn_sum[kSubQueries];                       //     64 B
    float    tau[kSubQueries];                            //     64 B
    uint32_t vis[kSubQueries];                            //     64 B
    uint32_t pos_mask[kSubQueries];                       //     64 B
    uint32_t neg_mask[kSubQueries];                       //     64 B
    uint8_t  q_active[kSubQueries];                       //     16 B
    uint8_t  q_bad[kSubQueries];                          //     16 B
    uint8_t  q_dense[kSubQueries];                        //     16 B
    uint8_t  pad[16];                                     //     16 B
};

struct alignas(16) W80Block64Lds {
    _Float16 c16[kSid64BlockSize][kSid64HeadDim]; // 16,384 B (exact FP16 of int8!)
    float    c_scale[kSid64BlockSize];            //    256 B
    float    c_rad[kSid64BlockSize];              //    256 B
    float    c_mn[kSid64BlockSize];               //    256 B
    float    c8_norm[kSid64BlockSize];            //    256 B
    uint8_t  c_ok[kSid64BlockSize];               //     64 B
    uint8_t  pad[16];
};

// Loads and certifies 16 queries [q_base, q_base + 16) using 128 threads (4 Wave32s).
// Each wave processes 4 queries sequentially; 32 lanes handle 4 dims/lane (group = lane >> 3).
__device__ void w80_load_qsub_128(
    W80QSubLds& qs,
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const float* __restrict__ d_tau,
    const uint32_t* __restrict__ d_vis_limit,
    int M,
    int past_len,
    int topk,
    int q_base,
    int eval_format,
    float tau_rel_margin,
    int tid)
{
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 -> dims [lane*4 .. lane*4+3]
    const int d0   = lane * 4;
    const int g    = lane >> 3;  // group-32 index 0..3

    const bool fmt_ok = (eval_format == kEvalExactF32 || eval_format == kEvalWmmaFp16 ||
                         eval_format == kEvalBf16Fused || eval_format == kEvalOpusK2Q12 ||
                         eval_format == kEvalOpusK2Q8);
    const bool is_fp16_q = (eval_format == kEvalWmmaFp16 || eval_format == kEvalBf16Fused);
    const int32_t k2_qmax = (eval_format == kEvalOpusK2Q12) ? 2047
                          : ((eval_format == kEvalOpusK2Q8) ? 127 : 0);

    for (int qi = warp; qi < kSubQueries; qi += 4) {
        const int qg = q_base + qi;
        const bool active = (qg < M);
        if (lane == 0) {
            qs.q_active[qi] = active ? 1u : 0u;
            qs.pos_mask[qi] = 0u;
            qs.neg_mask[qi] = 0u;
            if (!active) {
                qs.q_bad[qi] = 0u;
                qs.q_dense[qi] = 0u;
                qs.vis[qi] = 0u;
                qs.tau[qi] = -FLT_MAX;
                qs.awqn_sum[qi] = 0.0f;
            }
        }
        if (!active) continue;

        const uint32_t vis_q = (d_vis_limit != nullptr)
            ? d_vis_limit[qg]
            : static_cast<uint32_t>(past_len + qg + 1);
        const float raw_tau = (d_tau != nullptr) ? d_tau[qg] : -FLT_MAX;
        const bool tau_fin = isfinite(raw_tau);
        float eff_tau = tau_fin ? raw_tau : -FLT_MAX;
        if (tau_fin && tau_rel_margin > 0.0f && eff_tau > -FLT_MAX) {
            eff_tau = w80_step_f32_ulps(eff_tau - fabsf(eff_tau) * tau_rel_margin, -1);
            if (!isfinite(eff_tau)) eff_tau = -FLT_MAX;
        }
        const bool dense = (topk <= 0) || (vis_q <= static_cast<uint32_t>(topk)) || (eff_tau <= -FLT_MAX);
        if (lane == 0) {
            qs.vis[qi] = vis_q;
            qs.tau[qi] = eff_tau;
            qs.q_dense[qi] = dense ? 1u : 0u;
        }

        uint32_t bad_q = fmt_ok ? 0u : 1u;
        if (!tau_fin && d_tau != nullptr) bad_q = 1u;

        // Per-head registers with constant unrolled indices -> 0 B private stack!
        float qe0[4], qe1[4], qe2[4], qe3[4];
        float w_ev0 = 0.0f, w_ev1 = 0.0f, w_ev2 = 0.0f, w_ev3 = 0.0f;
        float awqn = 0.0f;
        uint32_t pm = 0u, nm = 0u;

        #pragma unroll
        for (int h = 0; h < kSid64Heads; ++h) {
            const float* src = iq + (static_cast<size_t>(qg) * kSid64Heads + h) * kSid64HeadDim + d0;
            const float4 qv = *reinterpret_cast<const float4*>(src);
            float q_raw[4] = {qv.x, qv.y, qv.z, qv.w};
            const float wh = iw_scaled[static_cast<size_t>(qg) * kSid64Heads + h];
            if (__ballot_sync(0xFFFFFFFFu,
                    !isfinite(q_raw[0]) || !isfinite(q_raw[1]) || !isfinite(q_raw[2]) || !isfinite(q_raw[3]) ||
                    !isfinite(wh)) != 0u) {
                bad_q = 1u;
            }

            float q_ev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float qu[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
            float q_sc_pre = 1.0f;
            float w_h_eval = wh;
            float fp16_err = 0.0f;

            if (is_fp16_q) {
                float am = fmaxf(fmaxf(fabsf(q_raw[0]), fabsf(q_raw[1])),
                                 fmaxf(fabsf(q_raw[2]), fabsf(q_raw[3])));
                am = w80_warp_max(am);
                const bool scaled = isfinite(am) && (am > 1e-6f);
                const float q_sc = scaled ? (am * (1.0f / 16.0f)) : 1.0f;
                const float inv_q = (q_sc > 0.0f && isfinite(q_sc)) ? (1.0f / q_sc) : 1.0f;
                w_h_eval = wh * q_sc;
                if (!isfinite(inv_q) || !isfinite(w_h_eval)) bad_q = 1u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float xm = q_raw[i] * inv_q;
                    const float v16 = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(xm));
                    q_ev[i] = v16;
                    qs.q16[qi][h][d0 + i] = static_cast<_Float16>(v16);
                    if (!isfinite(xm) || !isfinite(v16)) {
                        bad_q = 1u;
                    } else if (scaled) {
                        const float vlo = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(w80_step_f32_ulps(xm, -kRcpUlpBracket)));
                        const float vhi = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(w80_step_f32_ulps(xm,  kRcpUlpBracket)));
                        if (!isfinite(vlo) || !isfinite(vhi)) bad_q = 1u;
                        else qu[i] = fmaxf(fabsf(vhi - v16), fabsf(v16 - vlo));
                    }
                }
            } else {
                if (k2_qmax > 0) {
                    // Group-32 amax across 8 lanes (XOR 4, 2, 1 stays inside group g).
                    float amg = fmaxf(fmaxf(fabsf(q_raw[0]), fabsf(q_raw[1])),
                                      fmaxf(fabsf(q_raw[2]), fabsf(q_raw[3])));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 4));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 2));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 1));
                    const float qmax_f = static_cast<float>(k2_qmax);
                    const float q_sc = (isfinite(amg) && amg > 0.0f) ? (amg * (1.0f / qmax_f)) : 0.0f;
                    const float inv_sc = (q_sc > 0.0f && isfinite(q_sc)) ? (1.0f / q_sc) : 0.0f;
                    if (q_sc > 0.0f && !isfinite(inv_sc)) bad_q = 1u;
                    auto qk2 = [&](float s) -> int32_t {
                        const float r = rintf(s);
                        if (r >= qmax_f) return k2_qmax;
                        if (r <= -qmax_f) return -k2_qmax;
                        return static_cast<int32_t>(r);
                    };
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (inv_sc > 0.0f && isfinite(inv_sc)) {
                            const float xm = q_raw[i] * inv_sc;
                            const int32_t qint = qk2(xm);
                            const float qf = static_cast<float>(qint) * q_sc;
                            q_ev[i] = qf;
                            if (!isfinite(xm) || !isfinite(qf)) {
                                bad_q = 1u;
                            } else {
                                const int32_t qlo = qk2(w80_step_f32_ulps(xm, -kRcpUlpBracket));
                                const int32_t qhi = qk2(w80_step_f32_ulps(xm,  kRcpUlpBracket));
                                const float dlo = fabsf(static_cast<float>(qlo - qint) * q_sc);
                                const float dhi = fabsf(static_cast<float>(qhi - qint) * q_sc);
                                const float drep = fabsf(qf) * 6.0e-8f;
                                qu[i] = fmaxf(fmaxf(dlo, dhi), drep);
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) q_ev[i] = q_raw[i];
                }
                float am_ev = fmaxf(fmaxf(fabsf(q_ev[0]), fabsf(q_ev[1])),
                                    fmaxf(fabsf(q_ev[2]), fabsf(q_ev[3])));
                am_ev = w80_warp_max(am_ev);
                const bool scaled_pre = isfinite(am_ev) && (am_ev > 1e-6f);
                q_sc_pre = scaled_pre ? (am_ev * (1.0f / 16.0f)) : 1.0f;
                const float inv_pre = 1.0f / q_sc_pre;
                float dq2 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float q16 = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(q_ev[i] * inv_pre));
                    qs.q16[qi][h][d0 + i] = static_cast<_Float16>(q16);
                    if (!isfinite(q16)) bad_q = 1u;
                    const float df = fmaf(-q16, q_sc_pre, q_ev[i]);
                    dq2 = fmaf(df, df, dq2);
                }
                dq2 = w80_warp_sum(dq2);
                fp16_err = isfinite(dq2) ? (sqrtf(dq2) * (1.0f + kRelGuardF32) + 1e-7f * am_ev + 16.0f * kMinNormalF32)
                                         : INFINITY;
                if (!isfinite(fp16_err)) bad_q = 1u;
            }

            if (h == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) qe0[i] = q_ev[i];
                w_ev0 = w_h_eval;
            } else if (h == 1) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) qe1[i] = q_ev[i];
                w_ev1 = w_h_eval;
            } else if (h == 2) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) qe2[i] = q_ev[i];
                w_ev2 = w_h_eval;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) qe3[i] = q_ev[i];
                w_ev3 = w_h_eval;
            }
            if (w_h_eval > 0.0f) pm |= (1u << h);
            else if (w_h_eval < 0.0f) nm |= (1u << h);

            float n2 = 0.0f, n16_2 = 0.0f, l1 = 0.0f, ul1 = 0.0f, u2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qv16 = static_cast<float>(qs.q16[qi][h][d0 + i]);
                n2 = fmaf(q_ev[i], q_ev[i], n2);
                n16_2 = fmaf(qv16, qv16, n16_2);
                l1 += fabsf(q_ev[i]);
                ul1 += qu[i];
                u2 = fmaf(qu[i], qu[i], u2);
            }
            n2 = w80_warp_sum(n2);
            n16_2 = w80_warp_sum(n16_2);
            l1 = w80_warp_sum(l1);
            ul1 = w80_warp_sum(ul1);
            u2 = w80_warp_sum(u2);

            const float qn = isfinite(n2) ? (sqrtf(n2) * (1.0f + kRelGuardF32)) : INFINITY;
            const float q16n = isfinite(n16_2) ? (sqrtf(n16_2) * (1.0f + kRelGuardF32)) : INFINITY;
            const float ql1 = l1 * (1.0f + kRelGuardF32);
            const float qul1 = ul1 * (1.0f + kRelGuardF32);
            const float qul2 = isfinite(u2) ? (sqrtf(u2) * (1.0f + kRelGuardF32)) : INFINITY;
            if (!isfinite(qn) || !isfinite(q16n) || !isfinite(ql1) || !isfinite(qul1) || !isfinite(qul2)) {
                bad_q = 1u;
            }
            if (lane == 0) {
                qs.q_sc_pre[qi][h] = q_sc_pre;
                qs.w_eval[qi][h] = w_h_eval;
                qs.q_norm[qi][h] = qn;
                qs.q16_norm[qi][h] = q16n;
                qs.q_fp16_err[qi][h] = fp16_err;
                qs.q_l1[qi][h] = ql1;
                qs.q_unc_l1[qi][h] = qul1;
                qs.q_unc_l2[qi][h] = qul2;
                awqn = fmaf(fabsf(w_h_eval), qn, awqn);
            }
        }
        // Keep g used cleanly across compilers when k2_qmax == 0.
        (void)g;

        if (lane == 0) {
            qs.abs_norm[qi][0] = 0.0f;
            qs.pos_mask[qi] = pm;
            qs.neg_mask[qi] = nm;
            qs.awqn_sum[qi] = awqn;
            if (!isfinite(awqn)) bad_q = 1u;
        }
        // 15-subset weighted query norms ||sum_{h in mask} w_h * q_h||_2 (constant indices, 0 stack).
        #pragma clang loop unroll(disable)
        for (uint32_t mask = 1u; mask < 16u; ++mask) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (mask & 1u) {
                v0 = fmaf(w_ev0, qe0[0], v0); v1 = fmaf(w_ev0, qe0[1], v1);
                v2 = fmaf(w_ev0, qe0[2], v2); v3 = fmaf(w_ev0, qe0[3], v3);
            }
            if (mask & 2u) {
                v0 = fmaf(w_ev1, qe1[0], v0); v1 = fmaf(w_ev1, qe1[1], v1);
                v2 = fmaf(w_ev1, qe1[2], v2); v3 = fmaf(w_ev1, qe1[3], v3);
            }
            if (mask & 4u) {
                v0 = fmaf(w_ev2, qe2[0], v0); v1 = fmaf(w_ev2, qe2[1], v1);
                v2 = fmaf(w_ev2, qe2[2], v2); v3 = fmaf(w_ev2, qe2[3], v3);
            }
            if (mask & 8u) {
                v0 = fmaf(w_ev3, qe3[0], v0); v1 = fmaf(w_ev3, qe3[1], v1);
                v2 = fmaf(w_ev3, qe3[2], v2); v3 = fmaf(w_ev3, qe3[3], v3);
            }
            const float sn2 = w80_warp_sum(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
            if (lane == 0) {
                const float sn = isfinite(sn2) ? (sqrtf(sn2) * (1.0f + kRelGuardF32)) : INFINITY;
                qs.abs_norm[qi][mask] = sn;
                if (!isfinite(sn)) bad_q = 1u;
            }
        }
        bad_q = (__ballot_sync(0xFFFFFFFFu, bad_q != 0u) != 0u) ? 1u : 0u;
        if (lane == 0) {
            qs.q_bad[qi] = (bad_q != 0u) ? 1u : 0u;
        }
    }
}

// Loads 64 consecutive GpuSid64 blocks [blk_base, blk_base + 64) into LDS (128 threads).
__device__ void w80_load_blocks64_128(
    W80Block64Lds& bs,
    const int8_t* __restrict__ d_centroids_i8,
    const Sid64Meta8* __restrict__ d_meta8,
    int blk_base,
    int built_blocks,
    int num_blocks,
    float max_k_norm,
    int tid)
{
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    for (int bl = warp; bl < kSid64BlockSize; bl += 4) {
        const int b = blk_base + bl;
        bool ok = false;
        float c_sc = 0.0f, rad = INFINITY, mn = INFINITY, c8n = 0.0f;
        if (b < num_blocks && b < built_blocks) {
            const Sid64Meta8 meta = d_meta8[b];
            const uint16_t fl = meta.flags_count;
            c_sc = w80_fp16_bits_to_f32(meta.c_scale_f16);
            rad  = w80_fp16_bits_to_f32(meta.radius_f16);
            mn   = w80_fp16_bits_to_f32(meta.max_norm_f16);
            ok = ((fl & (kSid64FlagVaultedInf | kSid64FlagMutable | kSid64FlagSinkPin)) == 0u) &&
                 ((fl & kSid64CountMask) == 64u) &&
                 isfinite(c_sc) && (c_sc >= 0.0f) &&
                 isfinite(rad) && (rad >= 0.0f) &&
                 isfinite(mn) && (mn >= 0.0f) && (mn <= max_k_norm);
        }
        float n2 = 0.0f;
        if (ok) {
            const char4 raw = *reinterpret_cast<const char4*>(
                d_centroids_i8 + static_cast<size_t>(b) * kSid64HeadDim + d0);
            const float f0 = static_cast<float>(raw.x);
            const float f1 = static_cast<float>(raw.y);
            const float f2 = static_cast<float>(raw.z);
            const float f3 = static_cast<float>(raw.w);
            bs.c16[bl][d0 + 0] = static_cast<_Float16>(f0);
            bs.c16[bl][d0 + 1] = static_cast<_Float16>(f1);
            bs.c16[bl][d0 + 2] = static_cast<_Float16>(f2);
            bs.c16[bl][d0 + 3] = static_cast<_Float16>(f3);
            n2 = w80_warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
            c8n = sqrtf(n2) * (1.0f + kRelGuardF32);
        } else {
            bs.c16[bl][d0 + 0] = static_cast<_Float16>(0.0f);
            bs.c16[bl][d0 + 1] = static_cast<_Float16>(0.0f);
            bs.c16[bl][d0 + 2] = static_cast<_Float16>(0.0f);
            bs.c16[bl][d0 + 3] = static_cast<_Float16>(0.0f);
        }
        if (lane == 0) {
            bs.c_scale[bl] = c_sc;
            bs.c_rad[bl]   = rad;
            bs.c_mn[bl]    = mn;
            bs.c8_norm[bl] = c8n;
            bs.c_ok[bl]    = ok ? 1u : 0u;
        }
    }
}

// Certified 0-FN SubsetNorm15 ∩ PerHead test for one (query, block) pair.
// Factored out with unroll(disable) on subset loops to eliminate SGPR/VGPR bloat.
__device__ __forceinline__ bool w80_keep_one_pair_0fn(
    const W80QSubLds& qs,
    int qi,
    float d0, float d1, float d2, float d3,
    float c_sc, float rad, float mn, float c8n, float c_hn, float k_ne,
    float k_rel_err, float k_abs_err, float out_rel_err, float out_abs_err)
{
    const float tau_q = qs.tau[qi];
    const uint32_t pm_all = qs.pos_mask[qi];
    const uint32_t nm_all = qs.neg_mask[qi];
    const float d_arr[4] = {d0, d1, d2, d3};

    float qd[4], ed[4];
    float ub_ph = 0.0f, sum_terms_abs = 0.0f, extra_err = 0.0f;
    bool bad_eval = false;

    #pragma unroll
    for (int h = 0; h < kSid64Heads; ++h) {
        const float sc_p = c_sc * qs.q_sc_pre[qi][h];
        const float dh = d_arr[h] * sc_p;
        const float wmma_e = sc_p * (kGamma128Rtz * (qs.q16_norm[qi][h] * c8n) + 128.0f * kMinNormalF32);
        const float eh = (wmma_e + qs.q_fp16_err[qi][h] * c_hn) * (1.0f + kRelGuardF32) +
                         16.0f * kMinNormalF32;
        qd[h] = dh;
        ed[h] = eh;

        const float wh = qs.w_eval[qi][h];
        const float aw = fabsf(wh);
        const float qn = qs.q_norm[qi][h];
        const float delta = qn * rad + eh;
        if (wh > 0.0f) ub_ph = fmaf(wh, fmaxf(0.0f, fminf(dh + delta, qn * mn)), ub_ph);
        else if (wh < 0.0f) ub_ph = fmaf(wh, fmaxf(0.0f, dh - delta), ub_ph);
        sum_terms_abs = fmaf(aw, fabsf(dh) + delta, sum_terms_abs);

        const float s1 = qn * k_ne;
        const float qu_s1 = qs.q_unc_l2[qi][h] * k_ne;
        const float s1_gpu = fmaf(s1 + qu_s1, 1.0f + k_rel_err,
                                  k_abs_err * (qs.q_l1[qi][h] + qs.q_unc_l1[qi][h]));
        if (!isfinite(dh) || !isfinite(eh) || !isfinite(s1_gpu) ||
            s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
            bad_eval = true;
        }
        const float k_e = fmaf(k_rel_err, s1, k_abs_err * qs.q_l1[qi][h]);
        const float qu_e = fmaf(qu_s1, 1.0f + k_rel_err, k_abs_err * qs.q_unc_l1[qi][h]);
        const float a_e = fmaf(kGamma128Rtz, s1_gpu, 128.0f * kMinNormalF32);
        const float s_e = 16.0f * kUnitRoundoffF32 * s1_gpu;
        extra_err = fmaf(aw, k_e + qu_e + a_e + s_e, extra_err);
    }
    if (bad_eval) return true;

    float ub_sub = -INFINITY;
    #pragma clang loop unroll(disable)
    for (uint32_t pm = 0u; pm < 16u; ++pm) {
        if ((pm & ~pm_all) != 0u) continue;
        float best_n = INFINITY;
        #pragma clang loop unroll(disable)
        for (uint32_t nm = 0u; nm < 16u; ++nm) {
            if ((nm & ~nm_all) != 0u) continue;
            const uint32_t mask = pm | nm;
            float val = 0.0f;
            if (mask != 0u) {
                float dc = 0.0f, es = 0.0f;
                #pragma unroll
                for (int h = 0; h < kSid64Heads; ++h) {
                    if (mask & (1u << h)) {
                        const float wh = qs.w_eval[qi][h];
                        dc = fmaf(wh, qd[h], dc);
                        es = fmaf(fabsf(wh), ed[h], es);
                    }
                }
                const float sn = qs.abs_norm[qi][mask];
                val = fminf(dc + sn * rad + es, sn * mn);
            }
            if (val < best_n) best_n = val;
        }
        if (best_n > ub_sub) ub_sub = best_n;
    }

    float ub = fminf(ub_sub, ub_ph);
    ub += kRelGuardF32 * fmaf(qs.awqn_sum[qi], mn, sum_terms_abs) +
          fmaf(extra_err, 1.0f + 1.0e-5f, 16.0f * kMinNormalF32 + 1.0e-6f);
    if (out_rel_err > 0.0f || out_abs_err > 0.0f) {
        ub += fmaf(fabsf(ub), out_rel_err, out_abs_err);
    }
    if (!isfinite(ub) || fabsf(ub) > kMaxSafeF32Score) return true;
    ub = w80_step_f32_ulps(ub, 2);
    return (!isfinite(ub) || ub >= tau_q);
}

// Evaluates 16 queries (in qs) x 64 blocks (in bs) using 4 Wave32s x WMMA(16x16x16).
// Returns a 64-bit mask (low32 = blocks 0..31, high32 = blocks 32..63) of blocks kept
// by ANY query in qs. Each wave handles 16 blocks: bl = warp*16 + (lane & 15).
// Wave-81 A4: already_lo/already_hi mark blocks already kept by prior sub-tiles so
// saturated waves bypass WMMA and already-kept columns bypass SubsetNorm15!
__device__ void w80_eval_qsub_x_blocks64_wmma(
    const W80QSubLds& qs,
    const W80Block64Lds& bs,
    int blk_base,
    int num_blocks,
    int block_tok_size,
    float k_rel_err,
    float k_abs_err,
    float out_rel_err,
    float out_abs_err,
    int warp,
    int lane,
    uint32_t& out_mask_lo,
    uint32_t& out_mask_hi,
    uint32_t already_lo = 0u,
    uint32_t already_hi = 0u)
{
    const int col  = lane & 15;
    const int hi16 = lane >> 4;
    const int bl   = warp * 16 + col;
    const int b    = blk_base + bl;

    const uint32_t col_already = (b < num_blocks)
        ? (((bl < 32) ? (already_lo >> bl) : (already_hi >> (bl - 32))) & 1u)
        : 1u;
    if (__ballot_sync(0xFFFFFFFFu, col_already == 0u) == 0u) {
        out_mask_lo = 0u;
        out_mask_hi = 0u;
        return;
    }

    uint32_t keep_col = col_already;
    if (b < num_blocks) {
        const bool blk_ok = (bs.c_ok[bl] != 0u);
        const float c_sc  = bs.c_scale[bl];
        const float rad   = bs.c_rad[bl];
        const float mn    = bs.c_mn[bl];
        const float c8n   = bs.c8_norm[bl];
        const float c_hn  = c_sc * c8n;
        const float k_ne  = mn * (1.0f + 1.0e-5f);
        const int tok_lo  = b * block_tok_size;
        const int tok_hi  = tok_lo + block_tok_size;

        // Compute 4-head WMMA dots for (16 queries x 16 blocks) in registers.
        // Separate per-head accumulators avoid dynamic indexing -> 0 B stack!
        w80_f8 a0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        w80_f8 a1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        w80_f8 a2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        w80_f8 a3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma clang loop unroll(disable)
        for (int kt = 0; kt < 8; ++kt) {
            const int k0 = kt * 16;
            w80_h16 fb, fa0, fa1, fa2, fa3;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                fb[i]  = bs.c16[bl][k0 + i];
                fa0[i] = qs.q16[col][0][k0 + i];
                fa1[i] = qs.q16[col][1][k0 + i];
                fa2[i] = qs.q16[col][2][k0 + i];
                fa3[i] = qs.q16[col][3][k0 + i];
            }
            a0 = w80_wmma_f16(fa0, fb, a0);
            a1 = w80_wmma_f16(fa1, fb, a1);
            a2 = w80_wmma_f16(fa2, fb, a2);
            a3 = w80_wmma_f16(fa3, fb, a3);
        }

        // Certify 0-FN SubsetNorm15 ∩ PerHead for each of the 8 queries assigned to this lane.
        // Note: short-circuit on keep_col != 0 skips redundant subset checks once a block survives!
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (keep_col != 0u) break;
            const int qi = (v << 1) | hi16;
            if (qs.q_active[qi] == 0u) continue;
            const uint32_t vis_q = qs.vis[qi];
            if (static_cast<uint32_t>(tok_lo) >= vis_q) continue;
            if (!blk_ok || qs.q_bad[qi] != 0u || qs.q_dense[qi] != 0u ||
                static_cast<uint32_t>(tok_hi) > vis_q ||
                w80_keep_one_pair_0fn(
                    qs, qi, a0[v], a1[v], a2[v], a3[v],
                    c_sc, rad, mn, c8n, c_hn, k_ne,
                    k_rel_err, k_abs_err, out_rel_err, out_abs_err)) {
                keep_col = 1u;
            }
        }
    }

    // Merge hi16 and lo16 lanes into a 16-bit mask for this wave's 16 blocks.
    const uint32_t w_ballot = __ballot_sync(0xFFFFFFFFu, (keep_col != 0u) && (b < num_blocks));
    const uint32_t b16 = (w_ballot | (w_ballot >> 16)) & 0xFFFFu;
    out_mask_lo = 0u;
    out_mask_hi = 0u;
    if (warp < 2) out_mask_lo = b16 << (warp * 16);
    else          out_mask_hi = b16 << ((warp - 2) * 16);
}

// ============================================================================
// Kernel 1: dsa_sid64_build_super4096_kernel (64 GpuSid64 -> 1 super-block)
// ============================================================================
__global__ __launch_bounds__(128)
void dsa_sid64_build_super4096_kernel(
    const int8_t* __restrict__ d_centroids_i8,
    const Sid64Meta8* __restrict__ d_meta8,
    int8_t* __restrict__ d_super_cent_i8,
    Sid64Meta8* __restrict__ d_super_meta8,
    int first_slab,
    int num_slabs,
    int built_blocks)
{
    if (static_cast<int>(blockIdx.x) >= num_slabs) return;
    constexpr int D = kSid64HeadDim;
    const int slab = first_slab + static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b0   = slab * kChildrenPerSuper;
    const int b1   = b0 + kChildrenPerSuper;

    __shared__ float    s_sum[D];
    __shared__ float    s_chat[D];
    __shared__ float    s_red[4];
    __shared__ uint32_t s_bad;
    __shared__ uint32_t s_sc_bits;
    __shared__ float    s_sc_f;
    __shared__ float    s_max_norm;

    const uint16_t sink_fl = (slab == 0) ? kSid64FlagSinkPin : 0u;
    if (b1 > built_blocks) {
        d_super_cent_i8[static_cast<size_t>(slab) * D + tid] = 0;
        if (tid == 0) {
            const uint16_t vc = static_cast<uint16_t>(max(0, min(kChildrenPerSuper, built_blocks - b0)));
            d_super_meta8[slab] = Sid64Meta8{
                0u, 0x7C00u, 0x7C00u,
                static_cast<uint16_t>(vc | sink_fl | kSid64FlagMutable | kSid64FlagVaultedInf)};
        }
        return;
    }

    if (tid == 0) {
        s_bad = 0u;
        s_max_norm = 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    float local_mn = 0.0f;
    uint32_t local_bad = 0u;
    for (int b = b0; b < b1; ++b) {
        const Sid64Meta8 m = d_meta8[b];
        const uint16_t fl = m.flags_count;
        const float sc = w80_fp16_bits_to_f32(m.c_scale_f16);
        const float r  = w80_fp16_bits_to_f32(m.radius_f16);
        const float mn = w80_fp16_bits_to_f32(m.max_norm_f16);
        if (((fl & (kSid64FlagVaultedInf | kSid64FlagMutable)) != 0u) ||
            ((fl & kSid64CountMask) != 64u) ||
            !isfinite(sc) || sc < 0.0f || !isfinite(r) || r < 0.0f || !isfinite(mn) || mn < 0.0f) {
            local_bad = 1u;
        } else {
            local_mn = fmaxf(local_mn, mn);
            acc = fmaf(static_cast<float>(d_centroids_i8[static_cast<size_t>(b) * D + tid]), sc, acc);
        }
    }
    const float cf = acc * (1.0f / static_cast<float>(kChildrenPerSuper));
    s_sum[tid] = cf;
    if (!isfinite(cf)) local_bad = 1u;
    if (local_bad != 0u) atomicOr(&s_bad, 1u);

    const float wm = w80_warp_max(isfinite(cf) ? fabsf(cf) : 0.0f);
    if (lane == 0) s_red[warp] = wm;
    __syncthreads();

    if (tid == 0) {
        float ma = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) ma = fmaxf(ma, s_red[w]);
        const uint16_t sb = w80_f32_to_fp16_ceil_bits(ma * (1.0f / 127.0f));
        const float sf = w80_fp16_bits_to_f32(sb);
        s_sc_bits = static_cast<uint32_t>(sb);
        s_sc_f = sf;
        s_max_norm = local_mn;
        if (!isfinite(sf)) s_bad = 1u;
    }
    __syncthreads();

    int8_t qv = 0;
    float chat = 0.0f;
    if (s_bad == 0u && s_sc_f > 0.0f) {
        qv = w80_round_clamp_i8(s_sum[tid] / s_sc_f);
        chat = static_cast<float>(qv) * s_sc_f;
    }
    d_super_cent_i8[static_cast<size_t>(slab) * D + tid] = qv;
    s_chat[tid] = chat;
    __syncthreads();

    // Exact triangle-inequality enclosing radius across all 64 child balls.
    float max_rad = 0.0f;
    if (s_bad == 0u) {
        const int d0 = lane * 4;
        const float ch0 = s_chat[d0 + 0], ch1 = s_chat[d0 + 1];
        const float ch2 = s_chat[d0 + 2], ch3 = s_chat[d0 + 3];
        for (int b = b0 + warp; b < b1; b += 4) {
            const Sid64Meta8 m = d_meta8[b];
            const float sc = w80_fp16_bits_to_f32(m.c_scale_f16);
            const float r  = w80_fp16_bits_to_f32(m.radius_f16);
            const char4 raw = *reinterpret_cast<const char4*>(
                d_centroids_i8 + static_cast<size_t>(b) * D + d0);
            const float df0 = fmaf(static_cast<float>(raw.x), sc, -ch0);
            const float df1 = fmaf(static_cast<float>(raw.y), sc, -ch1);
            const float df2 = fmaf(static_cast<float>(raw.z), sc, -ch2);
            const float df3 = fmaf(static_cast<float>(raw.w), sc, -ch3);
            const float d2 = w80_warp_sum(fmaf(df0, df0, fmaf(df1, df1, fmaf(df2, df2, df3 * df3))));
            if (lane == 0) {
                if (isfinite(d2)) max_rad = fmaxf(max_rad, r + sqrtf(d2));
                else              atomicOr(&s_bad, 1u);
            }
        }
    }
    if (lane == 0) s_red[warp] = max_rad;
    __syncthreads();

    if (tid == 0) {
        float mr = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) mr = fmaxf(mr, s_red[w]);
        const bool bad = (s_bad != 0u);
        const float rf = bad ? INFINITY : (mr * (1.0f + kRelGuardF32) + 1.0e-7f);
        const float mf = bad ? INFINITY : s_max_norm;
        const uint16_t fl = static_cast<uint16_t>(kChildrenPerSuper | sink_fl | (bad ? kSid64FlagVaultedInf : 0u));
        d_super_meta8[slab] = Sid64Meta8{
            bad ? uint16_t(0u) : static_cast<uint16_t>(s_sc_bits),
            w80_f32_to_fp16_ceil_bits(rf),
            w80_f32_to_fp16_ceil_bits(mf),
            fl};
    }
}

// ============================================================================
// Kernel 2: dsa_sid64_prefill_pigeonhole_tau_kernel (0-FN lower bound tau_q)
//   Wave-81 A1 FIX: 8-query shared-key tile CTA (256 threads = 8 Wave32s,
//   warp w owns query q_base + w). Cooperatively loads & dequantizes 16 keys
//   at a time into LDS s_k[16][128] (8 KiB), eliminating:
//     - 8x key bandwidth & dequant redundancy (and in seed_mode=1 all tiles
//       share a single ~368 KiB recent window hot in 96 MiB MALL -> 0 PCIe bomb!)
//     - ALL LDS atomics on s_hist (each warp updates its own uint16_t s_hist[warp]!)
//     - The O(n_full * 48) tid==0 serial bottleneck in seed_mode=2 (replaced by
//       disjoint mod-8 per-warp top-4 + 16 recent blocks with 0 inner syncs!).
//   0-FN guarantee: all sampled keys lie in [0, tile_vis_min) where tile_vis_min
//   is the minimum clamped_vis across all active non-dense queries in the CTA,
//   so every sampled key is strictly distinct and causal for EVERY query in the CTA.
// ============================================================================
__global__ __launch_bounds__(256)
void dsa_sid64_prefill_pigeonhole_tau_kernel(
    const float* __restrict__ d_iq,
    const float* __restrict__ d_iw_scaled,
    const uint8_t* __restrict__ d_idx_k_cold,
    const uint8_t* __restrict__ d_idx_k_hot,
    const int8_t* __restrict__ d_centroids_i8,
    const Sid64Meta8* __restrict__ d_meta8,
    int built_blocks,
    int hot_prefix_end,
    int total_tokens,
    int past_len,
    const uint32_t* __restrict__ d_vis_limit,
    int M,
    int topk,
    int eval_format,
    int seed_mode,
    float* __restrict__ d_tau_out)
{
    const int q_base = static_cast<int>(blockIdx.x) * 8;
    if (q_base >= M) return;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int m     = q_base + warp;
    const int d0    = lane * 4;
    const int g_off = 64 + (lane >> 3) * 2;

    const bool fmt_ok =
        (eval_format == kEvalExactF32 || eval_format == kEvalWmmaFp16 ||
         eval_format == kEvalBf16Fused || eval_format == kEvalOpusK2Q12 ||
         eval_format == kEvalOpusK2Q8);
    if (topk <= 0 || static_cast<uint32_t>(topk) >= kPigeonSampleK || !fmt_ok) {
        if (m < M && lane == 0) d_tau_out[m] = -FLT_MAX;
        return;
    }

    __shared__ uint16_t s_hist[8][kHistBins]; // 32 KiB: 1 private histogram per warp (0 atomics!)
    __shared__ float    s_k[16][kSid64HeadDim]; // 8 KiB: 16 shared dequantized keys
    __shared__ float    s_w[8][kSid64Heads];
    __shared__ int32_t  s_top_blk[48];
    __shared__ uint32_t s_tile_vis_min;
    __shared__ uint32_t s_tile_any_ok;
    __shared__ uint32_t s_k_bad;
    __shared__ uint32_t s_use_top48;

    // Zero all 8 warp histograms (coalesced 256-thread sweep, 64 bins/thread).
    for (int i = tid; i < 8 * kHistBins; i += 256) {
        s_hist[i >> 11][i & (kHistBins - 1)] = 0u;
    }
    if (tid == 0) {
        s_tile_vis_min = 0xFFFFFFFFu;
        s_tile_any_ok  = 0u;
        s_k_bad        = 0u;
        s_use_top48    = 0u;
    }
    __syncthreads();

    const bool is_fp16_q = (eval_format == kEvalWmmaFp16 || eval_format == kEvalBf16Fused);
    const bool is_bf16_o = (eval_format == kEvalBf16Fused);
    const int32_t k2_qmax = (eval_format == kEvalOpusK2Q12) ? 2047
                          : ((eval_format == kEvalOpusK2Q8) ? 127 : 0);

    bool my_ok = false;
    float qv[kSid64Heads][4];
    float my_w[kSid64Heads] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t my_vis = 0u;

    if (m < M) {
        const uint32_t vis_q = (d_vis_limit != nullptr)
            ? d_vis_limit[m]
            : static_cast<uint32_t>(past_len + m + 1);
        my_vis = (total_tokens > 0 && vis_q > static_cast<uint32_t>(total_tokens))
            ? static_cast<uint32_t>(total_tokens) : vis_q;
        if (my_vis > static_cast<uint32_t>(topk)) {
            uint32_t q_bad = 0u;
            const float* q_ptr = d_iq + static_cast<size_t>(m) * (kSid64Heads * kSid64HeadDim);
            #pragma unroll
            for (int h = 0; h < kSid64Heads; ++h) {
                my_w[h] = d_iw_scaled[static_cast<size_t>(m) * kSid64Heads + h];
                if (!isfinite(my_w[h])) q_bad = 1u;
                const float4 r = *reinterpret_cast<const float4*>(q_ptr + h * kSid64HeadDim + d0);
                float raw[4] = {r.x, r.y, r.z, r.w};
                if (!isfinite(raw[0]) || !isfinite(raw[1]) || !isfinite(raw[2]) || !isfinite(raw[3])) {
                    q_bad = 1u;
                }
                if (is_fp16_q) {
                    const float am = w80_warp_max(fmaxf(fmaxf(fabsf(raw[0]), fabsf(raw[1])),
                                                        fmaxf(fabsf(raw[2]), fabsf(raw[3]))));
                    const float q_sc = (isfinite(am) && am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                    const float inv_q = (q_sc > 0.0f && isfinite(q_sc)) ? (1.0f / q_sc) : 1.0f;
                    my_w[h] *= q_sc;
                    if (!isfinite(my_w[h])) q_bad = 1u;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) qv[h][i] = w80_fp16_bits_to_f32(w80_f32_to_fp16_bits(raw[i] * inv_q));
                } else if (k2_qmax > 0) {
                    float amg = fmaxf(fmaxf(fabsf(raw[0]), fabsf(raw[1])),
                                      fmaxf(fabsf(raw[2]), fabsf(raw[3])));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 4));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 2));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 1));
                    const float qmax_f = static_cast<float>(k2_qmax);
                    const float q_sc = (isfinite(amg) && amg > 0.0f) ? (amg * (1.0f / qmax_f)) : 0.0f;
                    const float inv_sc = (q_sc > 0.0f && isfinite(q_sc)) ? (1.0f / q_sc) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (inv_sc > 0.0f && isfinite(inv_sc)) {
                            const float s = rintf(raw[i] * inv_sc);
                            const float c = fminf(fmaxf(s, -qmax_f), qmax_f);
                            qv[h][i] = c * q_sc;
                        } else {
                            qv[h][i] = 0.0f;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) qv[h][i] = raw[i];
                }
            }
            const bool any_q_bad = (__ballot_sync(0xFFFFFFFFu, q_bad != 0u) != 0u);
            if (!any_q_bad) {
                my_ok = true;
                if (lane == 0) {
                    #pragma unroll
                    for (int h = 0; h < kSid64Heads; ++h) s_w[warp][h] = my_w[h];
                    atomicMin(&s_tile_vis_min, my_vis);
                    atomicOr(&s_tile_any_ok, 1u);
                }
            }
        }
    }
    __syncthreads();

    if (s_tile_any_ok == 0u || s_tile_vis_min == 0xFFFFFFFFu) {
        if (m < M && lane == 0) d_tau_out[m] = -FLT_MAX;
        return;
    }

    const uint32_t tile_vis_min = s_tile_vis_min;
    const uint32_t s_cnt = (tile_vis_min <= kPigeonSampleK) ? tile_vis_min : kPigeonSampleK;
    const uint32_t rec_base = (tile_vis_min > s_cnt) ? (tile_vis_min - s_cnt) : 0u;
    const int n_full = min(built_blocks, static_cast<int>(tile_vis_min >> 6));
    const bool try_top48 = (seed_mode == 2) && (tile_vis_min > kPigeonSampleK) &&
                           (d_centroids_i8 != nullptr) && (d_meta8 != nullptr) &&
                           (n_full >= 48);

    // Optional seed_mode == 2: parallel mod-8 top-32 centroid blocks + 16 recent blocks
    // = 48 strictly distinct causal blocks (< tile_vis_min), zero inner __syncthreads()!
    if (try_top48) {
        // Publish first valid query in CTA into s_k[0..3] so all 8 warps scan disjoint mod-8 stripes.
        if (tid == 0) s_top_blk[0] = -1;
        __syncthreads();
        if (my_ok && lane == 0) atomicCAS(&s_top_blk[0], -1, warp);
        __syncthreads();
        const int rep_warp = s_top_blk[0];
        if (rep_warp >= 0) {
            if (warp == rep_warp) {
                #pragma unroll
                for (int h = 0; h < kSid64Heads; ++h) {
                    *reinterpret_cast<float4*>(&s_k[h][d0]) = make_float4(qv[h][0], qv[h][1], qv[h][2], qv[h][3]);
                }
            }
            __syncthreads();
            float rq[kSid64Heads][4];
            float rw[kSid64Heads];
            #pragma unroll
            for (int h = 0; h < kSid64Heads; ++h) {
                const float4 v = *reinterpret_cast<const float4*>(&s_k[h][d0]);
                rq[h][0] = v.x; rq[h][1] = v.y; rq[h][2] = v.z; rq[h][3] = v.w;
                rw[h] = s_w[rep_warp][h];
            }
            const int scan_lim = n_full - 16; // >= 32 guaranteed
            int32_t tb[4] = {-1, -1, -1, -1};
            float   ts[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (int b = warp; b < scan_lim; b += 8) {
                const Sid64Meta8 meta = d_meta8[b];
                const float c_sc = w80_fp16_bits_to_f32(meta.c_scale_f16);
                const bool ok = ((meta.flags_count & kSid64FlagVaultedInf) == 0u) &&
                                ((meta.flags_count & kSid64CountMask) == 64u) &&
                                isfinite(c_sc) && (c_sc >= 0.0f);
                if (!ok) continue;
                const char4 raw = *reinterpret_cast<const char4*>(
                    d_centroids_i8 + static_cast<size_t>(b) * kSid64HeadDim + d0);
                const float c0 = static_cast<float>(raw.x) * c_sc;
                const float c1 = static_cast<float>(raw.y) * c_sc;
                const float c2 = static_cast<float>(raw.z) * c_sc;
                const float c3 = static_cast<float>(raw.w) * c_sc;
                const float d_0 = w80_warp_sum(fmaf(rq[0][0], c0, fmaf(rq[0][1], c1, fmaf(rq[0][2], c2, rq[0][3] * c3))));
                const float d_1 = w80_warp_sum(fmaf(rq[1][0], c0, fmaf(rq[1][1], c1, fmaf(rq[1][2], c2, rq[1][3] * c3))));
                const float d_2 = w80_warp_sum(fmaf(rq[2][0], c0, fmaf(rq[2][1], c1, fmaf(rq[2][2], c2, rq[2][3] * c3))));
                const float d_3 = w80_warp_sum(fmaf(rq[3][0], c0, fmaf(rq[3][1], c1, fmaf(rq[3][2], c2, rq[3][3] * c3))));
                if (lane == 0) {
                    const float tot = fmaf(rw[0], fmaxf(0.0f, d_0),
                                      fmaf(rw[1], fmaxf(0.0f, d_1),
                                      fmaf(rw[2], fmaxf(0.0f, d_2),
                                           rw[3] * fmaxf(0.0f, d_3))));
                    if (isfinite(tot)) {
                        int min_i = 0;
                        float min_v = ts[0];
                        #pragma unroll
                        for (int k = 1; k < 4; ++k) {
                            if (tb[k] < 0 || (tb[min_i] >= 0 && ts[k] < min_v)) { min_v = ts[k]; min_i = k; }
                        }
                        if (tb[min_i] < 0 || tot > min_v) {
                            tb[min_i] = b;
                            ts[min_i] = tot;
                        }
                    }
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) s_top_blk[warp * 4 + k] = tb[k];
            }
            if (tid < 16) s_top_blk[32 + tid] = scan_lim + tid;
            __syncthreads();
            if (tid == 0) {
                bool all_valid = true;
                for (int k = 0; k < 48; ++k) {
                    if (s_top_blk[k] < 0) { all_valid = false; break; }
                }
                s_use_top48 = all_valid ? 1u : 0u;
            }
            __syncthreads();
        }
    }

    const bool use_top48 = (s_use_top48 != 0u);
    uint32_t my_score_bad = 0u;

    for (uint32_t i0 = 0u; i0 < s_cnt; i0 += 16u) {
        const uint32_t b_cnt = min(16u, s_cnt - i0);
        // All 8 warps cooperatively load & dequantize 16 keys into s_k[0..15][0..127].
        #pragma unroll
        for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
            const uint32_t ki = static_cast<uint32_t>(warp) + k_sub * 8u;
            if (ki < b_cnt) {
                const uint32_t idx = i0 + ki;
                uint32_t tok;
                if (use_top48) {
                    tok = static_cast<uint32_t>(s_top_blk[idx >> 6] << 6) + (idx & 63u);
                } else if (seed_mode == 1) {
                    tok = rec_base + idx;
                } else {
                    tok = w80_pigeonhole_offset(idx, tile_vis_min, s_cnt);
                }
                const uint8_t* kr = w80_resolve_i4_row(static_cast<int>(tok), d_idx_k_cold, d_idx_k_hot, hot_prefix_end);
                const uint16_t packed = w80_load_u16_aligned(kr + lane * 2);
                const uint16_t h_sc   = w80_load_u16_aligned(kr + g_off);
                const float g_sc = w80_fp16_bits_to_f32(h_sc);
                if (!isfinite(g_sc)) atomicOr(&s_k_bad, 1u);
                const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
                const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
                const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
                const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
                *reinterpret_cast<float4*>(&s_k[ki][d0]) = make_float4(k0, k1, k2, k3);
            }
        }
        __syncthreads();
        if (s_k_bad != 0u) break;

        if (my_ok) {
            for (uint32_t ki = 0u; ki < b_cnt; ++ki) {
                const float4 kv = *reinterpret_cast<const float4*>(&s_k[ki][d0]);
                const float d_0 = w80_warp_sum(fmaf(qv[0][0], kv.x, fmaf(qv[0][1], kv.y, fmaf(qv[0][2], kv.z, qv[0][3] * kv.w))));
                const float d_1 = w80_warp_sum(fmaf(qv[1][0], kv.x, fmaf(qv[1][1], kv.y, fmaf(qv[1][2], kv.z, qv[1][3] * kv.w))));
                const float d_2 = w80_warp_sum(fmaf(qv[2][0], kv.x, fmaf(qv[2][1], kv.y, fmaf(qv[2][2], kv.z, qv[2][3] * kv.w))));
                const float d_3 = w80_warp_sum(fmaf(qv[3][0], kv.x, fmaf(qv[3][1], kv.y, fmaf(qv[3][2], kv.z, qv[3][3] * kv.w))));
                if (lane == 0) {
                    const float tot = fmaf(my_w[0], fmaxf(0.0f, d_0),
                                      fmaf(my_w[1], fmaxf(0.0f, d_1),
                                      fmaf(my_w[2], fmaxf(0.0f, d_2),
                                           my_w[3] * fmaxf(0.0f, d_3))));
                    if (!isfinite(tot)) {
                        my_score_bad = 1u;
                    } else {
                        const uint32_t bin = w80_f32_to_sortable_u32(tot) >> 21;
                        s_hist[warp][bin] = static_cast<uint16_t>(s_hist[warp][bin] + 1u);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (m >= M) return;
    my_score_bad = __shfl_sync(0xFFFFFFFFu, my_score_bad, 0);
    if (!my_ok || s_k_bad != 0u || my_score_bad != 0u) {
        if (lane == 0) d_tau_out[m] = -FLT_MAX;
        return;
    }

    // Per-warp exact 11-bit descending histogram prefix sum (64 bins/lane, 0 __syncthreads()!).
    const int rev_base = lane * 64;
    uint32_t local_sum = 0u;
    for (int i = 0; i < 64; ++i) {
        local_sum += static_cast<uint32_t>(s_hist[warp][2047 - (rev_base + i)]);
    }
    const uint32_t v = w80_warp_prefix_incl_u32(local_sum, lane);
    const uint32_t tot_valid = __shfl_sync(0xFFFFFFFFu, v, 31);
    const uint32_t target = static_cast<uint32_t>(topk);
    if (tot_valid < target) {
        if (lane == 0) d_tau_out[m] = -FLT_MAX;
        return;
    }
    const uint32_t excl = v - local_sum;
    if (excl < target && excl + local_sum >= target) {
        uint32_t acc = excl;
        int cut = 0;
        for (int i = 0; i < 64; ++i) {
            const int b = 2047 - (rev_base + i);
            const uint32_t c = static_cast<uint32_t>(s_hist[warp][b]);
            if (acc + c >= target) { cut = b; break; }
            acc += c;
        }
        const float lb = w80_hist_bin_lower_bound_f32(cut);
        // Downward guard covers FP32/OpusK2/WMMA rounding delta (and BF16 2^-8 when applicable).
        const float rel_g = is_bf16_o ? (1.0f / 256.0f + 1.0e-4f) : 1.0e-4f;
        d_tau_out[m] = (lb <= -FLT_MAX) ? -FLT_MAX : (lb - fabsf(lb) * rel_g - 1.0e-5f);
    }
}

// ============================================================================
// Kernel 3 (Mode A): dsa_sid64_prefill_tile_screen_kernel
//   1 CTA (128 threads, 4 Wave32s) per 64-query tile.
//   Screens at 64-token GpuSid64 granularity, emits strictly ascending
//   EMIT_BLOCK_SIZE (64/128/256) IDs directly into DsaSidPruneView!
// ============================================================================
template <int EMIT_BLOCK_SIZE, bool USE_SUPER4096>
__global__ __launch_bounds__(128)
void dsa_sid64_prefill_tile_screen_kernel(
    const float* __restrict__ d_iq,
    const float* __restrict__ d_iw_scaled,
    const int8_t* __restrict__ d_centroids_i8,
    const Sid64Meta8* __restrict__ d_meta8,
    const int8_t* __restrict__ d_super_cent_i8,
    const Sid64Meta8* __restrict__ d_super_meta8,
    const float* __restrict__ d_tau,
    const uint32_t* __restrict__ d_vis_limit,
    int M,
    int past_len,
    int topk,
    int built_blocks,
    int num_blocks,
    int num_slabs,
    int eval_format,
    float tau_rel_margin,
    int32_t* __restrict__ d_active_blocks,
    int32_t* __restrict__ d_active_count,
    int32_t* __restrict__ d_overflow_flag,
    int max_active_blocks,
    int row_stride)
{
    static_assert(EMIT_BLOCK_SIZE == 64 || EMIT_BLOCK_SIZE == 128 || EMIT_BLOCK_SIZE == 256,
                  "EMIT_BLOCK_SIZE must be 64, 128, or 256");
    constexpr int kGrp64 = EMIT_BLOCK_SIZE / kSid64BlockSize; // 1, 2, or 4

    const int tile = static_cast<int>(blockIdx.x);
    const int q_tile_base = tile * kTileQueries;
    if (q_tile_base >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ W80QSubLds    s_qsub;
    __shared__ W80Block64Lds s_blk;
    __shared__ uint32_t      s_keep_bits[kChunkBitWords]; // 2,048 B -> covers 1M tokens/pass!
    __shared__ uint32_t      s_super_keep[8];             // 256 bits for 256 slabs in chunk
    __shared__ uint32_t      s_warp_tot[4];
    __shared__ uint32_t      s_out_cnt;

    const bool is_fp16_q = (eval_format == kEvalWmmaFp16 || eval_format == kEvalBf16Fused);
    const bool is_bf16_o = (eval_format == kEvalBf16Fused);
    const float k_rel_err   = is_fp16_q ? (1.0f / 2048.0f) : 0.0f;
    const float k_abs_err   = is_fp16_q ? (1.0f / 8388608.0f) : 0.0f;
    const float max_k_norm  = is_fp16_q ? kMaxWmmaFp16KNorm : FLT_MAX;
    const float out_rel_err = is_bf16_o ? (1.0f / 256.0f) : 0.0f;
    const float out_abs_err = is_bf16_o ? kMinNormalF32 : 0.0f;

    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    int32_t* row_out = d_active_blocks + static_cast<size_t>(tile) * static_cast<size_t>(row_stride);

    for (int chunk_b0 = 0; chunk_b0 < num_blocks; chunk_b0 += kChunkBlocks) {
        const int chunk_blks = min(kChunkBlocks, num_blocks - chunk_b0);
        const int chunk_words = (chunk_blks + 31) >> 5;
        for (int i = tid; i < kChunkBitWords; i += 128) s_keep_bits[i] = 0u;
        if (tid < 8) s_super_keep[tid] = 0u;
        __syncthreads();

        // Wave-81 A4: single q_sub pass loads each 16-query sub-tile ONCE (instead of 2..5x),
        // applies tighter per-q_sub super-block screening, and skips strips/columns already
        // marked 1 in s_keep_bits by earlier sub-tiles!
        const int chunk_s0 = chunk_b0 >> 6;
        const int chunk_slabs = min(256, max(0, num_slabs - chunk_s0));
        for (int q_sub = 0; q_sub < kTileQueries; q_sub += kSubQueries) {
            if (q_tile_base + q_sub >= M) break;
            w80_load_qsub_128(
                s_qsub, d_iq, d_iw_scaled, d_tau, d_vis_limit,
                M, past_len, topk, q_tile_base + q_sub, eval_format, tau_rel_margin, tid);
            if constexpr (USE_SUPER4096) {
                if (tid < 8) s_super_keep[tid] = 0u;
            }
            __syncthreads();

            if constexpr (USE_SUPER4096) {
                for (int sb_base = 0; sb_base < chunk_slabs; sb_base += kSid64BlockSize) {
                    // Build 64-bit mask of slabs whose 64 child blocks are ALREADY saturated in s_keep_bits.
                    uint32_t sat_lo = 0u, sat_hi = 0u;
                    const int rem_s = min(64, chunk_slabs - sb_base);
                    bool is_sat = false;
                    if (tid < rem_s) {
                        const int sl = sb_base + tid;
                        const int w_off = sl * 2;
                        const int child_rem = min(64, chunk_blks - sl * 64);
                        const uint32_t vlo = (child_rem <= 0) ? 0u : ((child_rem >= 32) ? 0xFFFFFFFFu : ((1u << child_rem) - 1u));
                        const uint32_t vhi = (child_rem >= 64) ? 0xFFFFFFFFu : ((child_rem > 32) ? ((1u << (child_rem - 32)) - 1u) : 0u);
                        is_sat = (child_rem > 0) &&
                                 ((s_keep_bits[w_off + 0] & vlo) == vlo) &&
                                 ((s_keep_bits[w_off + 1] & vhi) == vhi);
                    }
                    const uint32_t bm = __ballot_sync(0xFFFFFFFFu, is_sat);
                    if (lane == 0 && (warp == 0 || warp == 1)) {
                        s_warp_tot[warp] = bm;
                    }
                    __syncthreads();
                    sat_lo = s_warp_tot[0];
                    sat_hi = (rem_s > 32) ? s_warp_tot[1] : 0u;
                    const uint32_t sv_lo = (rem_s >= 32) ? 0xFFFFFFFFu : ((1u << rem_s) - 1u);
                    const uint32_t sv_hi = (rem_s >= 64) ? 0xFFFFFFFFu : ((rem_s > 32) ? ((1u << (rem_s - 32)) - 1u) : 0u);
                    if (((sat_lo & sv_lo) == sv_lo) && ((sat_hi & sv_hi) == sv_hi)) continue;

                    w80_load_blocks64_128(
                        s_blk, d_super_cent_i8, d_super_meta8,
                        chunk_s0 + sb_base, num_slabs, chunk_s0 + chunk_slabs, max_k_norm, tid);
                    __syncthreads();
                    uint32_t mlo = 0u, mhi = 0u;
                    w80_eval_qsub_x_blocks64_wmma(
                        s_qsub, s_blk, chunk_s0 + sb_base, chunk_s0 + chunk_slabs, kSlabRows,
                        k_rel_err, k_abs_err, out_rel_err, out_abs_err, warp, lane, mlo, mhi,
                        sat_lo, sat_hi);
                    if (lane == 0 && (warp == 0 || warp == 1)) atomicOr(&s_super_keep[(sb_base >> 5) + 0], mlo & ~sat_lo);
                    if (lane == 0 && (warp == 2 || warp == 3)) atomicOr(&s_super_keep[(sb_base >> 5) + 1], mhi & ~sat_hi);
                    __syncthreads();
                }
            }

            for (int off_b = 0; off_b < chunk_blks; off_b += kSid64BlockSize) {
                if constexpr (USE_SUPER4096) {
                    const int slab_loc = off_b >> 6;
                    if (((s_super_keep[slab_loc >> 5] >> (slab_loc & 31)) & 1u) == 0u) continue;
                }
                const uint32_t already_lo = s_keep_bits[(off_b >> 5) + 0];
                const uint32_t already_hi = s_keep_bits[(off_b >> 5) + 1];
                const int rem_b = min(64, chunk_blks - off_b);
                const uint32_t valid_lo = (rem_b >= 32) ? 0xFFFFFFFFu : ((1u << rem_b) - 1u);
                const uint32_t valid_hi = (rem_b >= 64) ? 0xFFFFFFFFu : ((rem_b > 32) ? ((1u << (rem_b - 32)) - 1u) : 0u);
                if (((already_lo & valid_lo) == valid_lo) && ((already_hi & valid_hi) == valid_hi)) continue;

                w80_load_blocks64_128(
                    s_blk, d_centroids_i8, d_meta8,
                    chunk_b0 + off_b, built_blocks, num_blocks, max_k_norm, tid);
                __syncthreads();
                uint32_t mlo = 0u, mhi = 0u;
                w80_eval_qsub_x_blocks64_wmma(
                    s_qsub, s_blk, chunk_b0 + off_b, num_blocks, kSid64BlockSize,
                    k_rel_err, k_abs_err, out_rel_err, out_abs_err, warp, lane, mlo, mhi,
                    already_lo, already_hi);
                if (lane == 0 && (warp == 0 || warp == 1)) atomicOr(&s_keep_bits[(off_b >> 5) + 0], mlo);
                if (lane == 0 && (warp == 2 || warp == 3)) atomicOr(&s_keep_bits[(off_b >> 5) + 1], mhi);
                __syncthreads();
            }
        }

        // Compact chunk_bits into strictly ascending EMIT_BLOCK_SIZE IDs via warp prefix sums.
        const int emit_per_word = 32 / kGrp64; // 32, 16, or 8
        constexpr uint32_t kGrpMask = (kGrp64 == 1) ? 1u : ((kGrp64 == 2) ? 3u : 15u);
        for (int w_base = 0; w_base < chunk_words; w_base += 128) {
            const int wi = w_base + tid;
            uint32_t emask = 0u;
            uint32_t pop = 0u;
            if (wi < chunk_words) {
                const uint32_t bits = s_keep_bits[wi];
                #pragma unroll
                for (int e = 0; e < emit_per_word; ++e) {
                    if ((bits & (kGrpMask << (e * kGrp64))) != 0u) {
                        emask |= (1u << e);
                    }
                }
                pop = static_cast<uint32_t>(__popc(emask));
            }
            const uint32_t wincl = w80_warp_prefix_incl_u32(pop, lane);
            if (lane == 31) s_warp_tot[warp] = wincl;
            __syncthreads();
            if (tid == 0) {
                uint32_t a = s_out_cnt;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t t = s_warp_tot[w];
                    s_warp_tot[w] = a;
                    a += t;
                }
                s_out_cnt = a;
            }
            __syncthreads();
            if (pop != 0u) {
                uint32_t dst = s_warp_tot[warp] + (wincl - pop);
                const int emit_base = (chunk_b0 + wi * 32) / kGrp64;
                while (emask != 0u) {
                    const int e = __ffs(static_cast<int>(emask)) - 1;
                    emask &= (emask - 1u);
                    if (dst < static_cast<uint32_t>(max_active_blocks)) {
                        row_out[dst] = emit_base + e;
                    } else if (d_overflow_flag != nullptr) {
                        atomicExch(d_overflow_flag, 1);
                    }
                    ++dst;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const uint32_t final_cnt = s_out_cnt;
        if (d_active_count != nullptr) {
            d_active_count[tile] = static_cast<int32_t>(
                (final_cnt < static_cast<uint32_t>(max_active_blocks))
                    ? final_cnt : static_cast<uint32_t>(max_active_blocks));
        }
        if (final_cnt > static_cast<uint32_t>(max_active_blocks) && d_overflow_flag != nullptr) {
            atomicExch(d_overflow_flag, 1);
        }
    }
}

// ============================================================================
// Kernel 4 (Mode B): dsa_sid64_prefill_slab_mask_kernel
//   1 CTA (128 threads, 4 Wave32s) per 4096-row slab!
//   Emits uint8_t d_active_slab_mask[num_slabs] (256 B @ 1M) for Wave-77B
//   CompactActiveSlabPlan. Lazy child-block refinement rejects false-positive
//   super-blocks and exits immediately on the first surviving (q, child_blk)!
// ============================================================================
template <bool USE_SUPER4096>
__global__ __launch_bounds__(128)
void dsa_sid64_prefill_slab_mask_kernel(
    const float* __restrict__ d_iq,
    const float* __restrict__ d_iw_scaled,
    const int8_t* __restrict__ d_centroids_i8,
    const Sid64Meta8* __restrict__ d_meta8,
    const int8_t* __restrict__ d_super_cent_i8,
    const Sid64Meta8* __restrict__ d_super_meta8,
    const float* __restrict__ d_tau,
    const uint32_t* __restrict__ d_vis_limit,
    int M,
    int past_len,
    int topk,
    int built_blocks,
    int num_blocks,
    int num_slabs,
    int eval_format,
    float tau_rel_margin,
    int refine_children,
    uint8_t* __restrict__ d_active_slab_mask)
{
    const int slab = static_cast<int>(blockIdx.x);
    if (slab >= num_slabs) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tok_lo = slab << kSlabShift;
    const int tok_hi = tok_lo + kSlabRows;
    const int blk_lo = slab * kChildrenPerSuper;

    const bool is_fp16_q = (eval_format == kEvalWmmaFp16 || eval_format == kEvalBf16Fused);
    const bool is_bf16_o = (eval_format == kEvalBf16Fused);
    const float k_rel_err   = is_fp16_q ? (1.0f / 2048.0f) : 0.0f;
    const float k_abs_err   = is_fp16_q ? (1.0f / 8388608.0f) : 0.0f;
    const float max_k_norm  = is_fp16_q ? kMaxWmmaFp16KNorm : FLT_MAX;
    const float out_rel_err = is_bf16_o ? (1.0f / 256.0f) : 0.0f;
    const float out_abs_err = is_bf16_o ? kMinNormalF32 : 0.0f;

    __shared__ W80QSubLds    s_qsub;
    __shared__ W80Block64Lds s_blk;
    __shared__ uint32_t      s_children_loaded;
    __shared__ uint32_t      s_keep_slab;
    __shared__ uint32_t      s_any_vis;

    // Fast-path preamble: check sink pin, incomplete/vaulted slab, causal overlap, or dense query.
    if (tid == 0) {
        s_children_loaded = 0u;
        s_keep_slab = 0u;
        s_any_vis = 0u;
        if (slab == 0 || blk_lo + kChildrenPerSuper > built_blocks || blk_lo + kChildrenPerSuper > num_blocks) {
            s_keep_slab = 1u;
        } else if (USE_SUPER4096) {
            const Sid64Meta8 sm = d_super_meta8[slab];
            const float sc = w80_fp16_bits_to_f32(sm.c_scale_f16);
            const float r  = w80_fp16_bits_to_f32(sm.radius_f16);
            const float mn = w80_fp16_bits_to_f32(sm.max_norm_f16);
            if (((sm.flags_count & (kSid64FlagVaultedInf | kSid64FlagMutable)) != 0u) ||
                ((sm.flags_count & kSid64CountMask) != 64u) ||
                !isfinite(sc) || sc < 0.0f || !isfinite(r) || r < 0.0f ||
                !isfinite(mn) || mn < 0.0f || mn > max_k_norm) {
                s_keep_slab = 1u;
            }
        }
    }
    __syncthreads();

    // Check causal visibility across all M queries (parallel reduction).
    uint32_t local_keep = 0u, local_vis = 0u;
    for (int q = tid; q < M; q += 128) {
        const uint32_t vq = (d_vis_limit != nullptr)
            ? d_vis_limit[q] : static_cast<uint32_t>(past_len + q + 1);
        if (vq > static_cast<uint32_t>(tok_lo)) {
            local_vis = 1u;
            if (static_cast<uint32_t>(tok_hi) > vq || topk <= 0 || vq <= static_cast<uint32_t>(topk)) {
                local_keep = 1u;
            }
        }
    }
    if (local_vis != 0u) atomicOr(&s_any_vis, 1u);
    if (local_keep != 0u) atomicOr(&s_keep_slab, 1u);
    __syncthreads();

    if (s_any_vis == 0u) {
        if (tid == 0) d_active_slab_mask[slab] = 0u;
        return;
    }
    if (s_keep_slab != 0u) {
        if (tid == 0) d_active_slab_mask[slab] = 1u;
        return;
    }

    // Load super-block centroid into VGPRs if USE_SUPER4096 is active.
    float sup_sc = 0.0f, sup_rad = INFINITY, sup_mn = INFINITY, sup_c8n = 0.0f;
    float sup_cf[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (USE_SUPER4096) {
        const Sid64Meta8 sm = d_super_meta8[slab];
        sup_sc  = w80_fp16_bits_to_f32(sm.c_scale_f16);
        sup_rad = w80_fp16_bits_to_f32(sm.radius_f16);
        sup_mn  = w80_fp16_bits_to_f32(sm.max_norm_f16);
        const char4 raw = *reinterpret_cast<const char4*>(
            d_super_cent_i8 + static_cast<size_t>(slab) * kSid64HeadDim + lane * 4);
        sup_cf[0] = static_cast<float>(raw.x);
        sup_cf[1] = static_cast<float>(raw.y);
        sup_cf[2] = static_cast<float>(raw.z);
        sup_cf[3] = static_cast<float>(raw.w);
        const float n2 = w80_warp_sum(
            fmaf(sup_cf[0], sup_cf[0], fmaf(sup_cf[1], sup_cf[1], fmaf(sup_cf[2], sup_cf[2], sup_cf[3] * sup_cf[3]))));
        sup_c8n = sqrtf(n2) * (1.0f + kRelGuardF32);
    }

    for (int q_base = 0; q_base < M; q_base += kSubQueries) {
        w80_load_qsub_128(
            s_qsub, d_iq, d_iw_scaled, d_tau, d_vis_limit,
            M, past_len, topk, q_base, eval_format, tau_rel_margin, tid);
        __syncthreads();

        bool need_children = true;
        if constexpr (USE_SUPER4096) {
            need_children = false;
            const float c_hn = sup_sc * sup_c8n;
            const float k_ne = sup_mn * (1.0f + 1.0e-5f);
            uint32_t hit = 0u;
            for (int qi = warp; qi < kSubQueries; qi += 4) {
                if (s_qsub.q_active[qi] == 0u || s_qsub.vis[qi] <= static_cast<uint32_t>(tok_lo)) continue;
                if (s_qsub.q_bad[qi] != 0u || s_qsub.q_dense[qi] != 0u) { hit = 1u; continue; }
                const int d0 = lane * 4;
                float qd[kSid64Heads];
                #pragma unroll
                for (int h = 0; h < kSid64Heads; ++h) {
                    const float p = fmaf(static_cast<float>(s_qsub.q16[qi][h][d0 + 0]), sup_cf[0],
                                    fmaf(static_cast<float>(s_qsub.q16[qi][h][d0 + 1]), sup_cf[1],
                                    fmaf(static_cast<float>(s_qsub.q16[qi][h][d0 + 2]), sup_cf[2],
                                         static_cast<float>(s_qsub.q16[qi][h][d0 + 3]) * sup_cf[3])));
                    qd[h] = w80_warp_sum(p) * (sup_sc * s_qsub.q_sc_pre[qi][h]);
                }
                if (lane == 0) {
                    const uint32_t pm_all = s_qsub.pos_mask[qi];
                    const uint32_t nm_all = s_qsub.neg_mask[qi];
                    float ub_ph = 0.0f, sum_ta = 0.0f, extra_e = 0.0f;
                    float ed[kSid64Heads];
                    bool bad = false;
                    #pragma unroll
                    for (int h = 0; h < kSid64Heads; ++h) {
                        const float sc_p = sup_sc * s_qsub.q_sc_pre[qi][h];
                        const float we = sc_p * (kGamma128Rtz * (s_qsub.q16_norm[qi][h] * sup_c8n) + 128.0f * kMinNormalF32);
                        const float eh = (we + s_qsub.q_fp16_err[qi][h] * c_hn) * (1.0f + kRelGuardF32) + 16.0f * kMinNormalF32;
                        ed[h] = eh;
                        const float wh = s_qsub.w_eval[qi][h];
                        const float aw = fabsf(wh);
                        const float qn = s_qsub.q_norm[qi][h];
                        const float delta = qn * sup_rad + eh;
                        if (wh > 0.0f) ub_ph = fmaf(wh, fmaxf(0.0f, fminf(qd[h] + delta, qn * sup_mn)), ub_ph);
                        else if (wh < 0.0f) ub_ph = fmaf(wh, fmaxf(0.0f, qd[h] - delta), ub_ph);
                        sum_ta = fmaf(aw, fabsf(qd[h]) + delta, sum_ta);
                        const float s1 = qn * k_ne;
                        const float qu_s1 = s_qsub.q_unc_l2[qi][h] * k_ne;
                        const float s1_gpu = fmaf(s1 + qu_s1, 1.0f + k_rel_err,
                                                  k_abs_err * (s_qsub.q_l1[qi][h] + s_qsub.q_unc_l1[qi][h]));
                        if (!isfinite(qd[h]) || !isfinite(eh) || !isfinite(s1_gpu) ||
                            s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) bad = true;
                        extra_e = fmaf(aw, fmaf(k_rel_err, s1, k_abs_err * s_qsub.q_l1[qi][h]) +
                                           fmaf(qu_s1, 1.0f + k_rel_err, k_abs_err * s_qsub.q_unc_l1[qi][h]) +
                                           fmaf(kGamma128Rtz, s1_gpu, 128.0f * kMinNormalF32) +
                                           16.0f * kUnitRoundoffF32 * s1_gpu, extra_e);
                    }
                    if (bad) {
                        hit = 1u;
                    } else {
                        float ub_sub = -INFINITY;
                        for (uint32_t pm = 0u; pm < 16u; ++pm) {
                            if ((pm & ~pm_all) != 0u) continue;
                            float bn = INFINITY;
                            for (uint32_t nm = 0u; nm < 16u; ++nm) {
                                if ((nm & ~nm_all) != 0u) continue;
                                const uint32_t mk = pm | nm;
                                float val = 0.0f;
                                if (mk != 0u) {
                                    float dc = 0.0f, es = 0.0f;
                                    #pragma unroll
                                    for (int h = 0; h < kSid64Heads; ++h) {
                                        if (mk & (1u << h)) {
                                            dc = fmaf(s_qsub.w_eval[qi][h], qd[h], dc);
                                            es = fmaf(fabsf(s_qsub.w_eval[qi][h]), ed[h], es);
                                        }
                                    }
                                    const float sn = s_qsub.abs_norm[qi][mk];
                                    val = fminf(dc + sn * sup_rad + es, sn * sup_mn);
                                }
                                if (val < bn) bn = val;
                            }
                            if (bn > ub_sub) ub_sub = bn;
                        }
                        float ub = fminf(ub_sub, ub_ph);
                        ub += kRelGuardF32 * fmaf(s_qsub.awqn_sum[qi], sup_mn, sum_ta) +
                              fmaf(extra_e, 1.0f + 1.0e-5f, 16.0f * kMinNormalF32 + 1.0e-6f);
                        if (out_rel_err > 0.0f || out_abs_err > 0.0f) {
                            ub += fmaf(fabsf(ub), out_rel_err, out_abs_err);
                        }
                        if (!isfinite(ub) || fabsf(ub) > kMaxSafeF32Score) hit = 1u;
                        else {
                            ub = w80_step_f32_ulps(ub, 2);
                            if (!isfinite(ub) || ub >= s_qsub.tau[qi]) hit = 1u;
                        }
                    }
                }
            }
            if (hit != 0u) atomicOr(&s_keep_slab, 1u);
            __syncthreads();
            if (s_keep_slab != 0u) {
                if (refine_children == 0) {
                    if (tid == 0) d_active_slab_mask[slab] = 1u;
                    return;
                }
                need_children = true;
                if (tid == 0) s_keep_slab = 0u;
                __syncthreads();
            }
        }

        if (need_children) {
            if (s_children_loaded == 0u) {
                w80_load_blocks64_128(
                    s_blk, d_centroids_i8, d_meta8, blk_lo, built_blocks, num_blocks, max_k_norm, tid);
                if (tid == 0) s_children_loaded = 1u;
                __syncthreads();
            }
            uint32_t mlo = 0u, mhi = 0u;
            w80_eval_qsub_x_blocks64_wmma(
                s_qsub, s_blk, blk_lo, num_blocks, kSid64BlockSize,
                k_rel_err, k_abs_err, out_rel_err, out_abs_err, warp, lane, mlo, mhi);
            if (lane == 0 && (mlo != 0u || mhi != 0u)) atomicOr(&s_keep_slab, 1u);
            __syncthreads();
            if (s_keep_slab != 0u) {
                if (tid == 0) d_active_slab_mask[slab] = 1u;
                return;
            }
        }
    }

    if (tid == 0) d_active_slab_mask[slab] = 0u;
}

// ============================================================================
// Kernel 5: dsa_sid64_remap_compact_topk_kernel
//   Remaps compact key indices returned by OpusK2 V2_INLINE on Mode-B compacted
//   d_vram_idx_slab_ back to original sequence positions:
//     orig = d_slab_orig_base[c >> 12] + (c & 4095u)
// ============================================================================
__global__ __launch_bounds__(256)
void dsa_sid64_remap_compact_topk_kernel(
    int32_t* __restrict__ d_topk_idx,
    const int32_t* __restrict__ d_topk_counts,
    const uint32_t* __restrict__ d_slab_orig_base,
    int num_orig_slabs,
    int M,
    int topk_stride)
{
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M) return;
    const int cnt = (d_topk_counts != nullptr) ? min(topk_stride, max(0, d_topk_counts[row])) : topk_stride;
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= cnt) return;
    int32_t* slot = d_topk_idx + static_cast<size_t>(row) * static_cast<size_t>(topk_stride) + col;
    const int32_t c = *slot;
    if (c < 0) return;
    const uint32_t cu = static_cast<uint32_t>(c);
    const uint32_t sb = cu >> kSlabShift;
    if (sb < static_cast<uint32_t>(num_orig_slabs)) {
        *slot = static_cast<int32_t>(d_slab_orig_base[sb] + (cu & kSlabMask));
    }
}

} // namespace

// ============================================================================
// Host Launchers (0 Memset/Memcpy, 0 sync)
// ============================================================================

int launch_w80_sid64_build_super4096(
    const int8_t* d_centroids_i8,
    const Sid64Meta8* d_meta8,
    int8_t* d_super_cent_i8,
    Sid64Meta8* d_super_meta8,
    int first_slab,
    int num_slabs,
    int built_blocks,
    StreamHandle stream)
{
    if (!d_centroids_i8 || !d_meta8 || !d_super_cent_i8 || !d_super_meta8 ||
        first_slab < 0 || num_slabs <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        dsa_sid64_build_super4096_kernel,
        dim3(static_cast<unsigned>(num_slabs)),
        dim3(128u),
        0,
        stream,
        d_centroids_i8, d_meta8, d_super_cent_i8, d_super_meta8,
        first_slab, num_slabs, built_blocks);
    return static_cast<int>(hipGetLastError());
}

int launch_w80_sid64_prefill_pigeonhole_tau(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_idx_k_cold,
    const uint8_t* d_idx_k_hot,
    const int8_t* d_centroids_i8,
    const Sid64Meta8* d_meta8,
    int built_blocks,
    int hot_prefix_end,
    int total_tokens,
    int past_len,
    const uint32_t* d_vis_limit,
    int M,
    int topk,
    int eval_format,
    int seed_mode,
    float* d_tau_out,
    StreamHandle stream)
{
    if (!d_iq || !d_iw_scaled || (!d_idx_k_cold && !d_idx_k_hot) || !d_tau_out || M <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const unsigned grid_tiles = static_cast<unsigned>((M + 7) / 8);
    hipLaunchKernelGGL(
        dsa_sid64_prefill_pigeonhole_tau_kernel,
        dim3(grid_tiles),
        dim3(256u),
        0,
        stream,
        d_iq, d_iw_scaled, d_idx_k_cold, d_idx_k_hot,
        d_centroids_i8, d_meta8, built_blocks,
        hot_prefix_end, total_tokens, past_len, d_vis_limit,
        M, topk, eval_format, seed_mode, d_tau_out);
    return static_cast<int>(hipGetLastError());
}

int launch_w80_sid64_prefill_tile_screen(
    const W80PrefillScreenParams& p,
    int emit_block_size,
    int32_t* d_active_blocks,
    int32_t* d_active_count,
    int32_t* d_overflow_flag,
    int max_active_blocks,
    int row_stride,
    DsaSidPruneView* out_view,
    StreamHandle stream)
{
    if (!p.d_iq || !p.d_iw_scaled || !p.d_centroids_i8 || !p.d_meta8 ||
        !d_active_blocks || p.M <= 0 || p.num_blocks <= 0 ||
        max_active_blocks <= 0 || row_stride < max_active_blocks) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (emit_block_size != 64 && emit_block_size != 128 && emit_block_size != 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool use_super = (p.d_super_cent_i8 != nullptr && p.d_super_meta8 != nullptr && p.num_slabs > 0);
    const int tiles = (p.M + kTileQueries - 1) / kTileQueries;

    auto dispatch = [&]<int EMIT_BS, bool USE_SUP>() {
        hipLaunchKernelGGL(
            (dsa_sid64_prefill_tile_screen_kernel<EMIT_BS, USE_SUP>),
            dim3(static_cast<unsigned>(tiles)),
            dim3(128u),
            0,
            stream,
            p.d_iq, p.d_iw_scaled, p.d_centroids_i8, p.d_meta8,
            p.d_super_cent_i8, p.d_super_meta8, p.d_tau, p.d_vis_limit,
            p.M, p.past_len, p.topk, p.built_blocks, p.num_blocks, p.num_slabs,
            p.eval_format, p.tau_rel_margin,
            d_active_blocks, d_active_count, d_overflow_flag,
            max_active_blocks, row_stride);
    };

    if (emit_block_size == 128) {
        if (use_super) dispatch.template operator()<128, true>();
        else           dispatch.template operator()<128, false>();
    } else if (emit_block_size == 256) {
        if (use_super) dispatch.template operator()<256, true>();
        else           dispatch.template operator()<256, false>();
    } else {
        if (use_super) dispatch.template operator()<64, true>();
        else           dispatch.template operator()<64, false>();
    }

    if (out_view != nullptr) {
        out_view->d_active_blocks   = d_active_blocks;
        out_view->d_active_count    = d_active_count;
        out_view->max_active_blocks = max_active_blocks;
        out_view->row_stride        = row_stride;
        out_view->sid_block_size    = emit_block_size;
    }
    return static_cast<int>(hipGetLastError());
}

int launch_w80_sid64_prefill_slab_mask(
    const W80PrefillScreenParams& p,
    bool refine_children,
    uint8_t* d_active_slab_mask,
    StreamHandle stream)
{
    if (!p.d_iq || !p.d_iw_scaled || !p.d_centroids_i8 || !p.d_meta8 ||
        !d_active_slab_mask || p.M <= 0 || p.num_blocks <= 0 || p.num_slabs <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool use_super = (p.d_super_cent_i8 != nullptr && p.d_super_meta8 != nullptr);
    if (use_super) {
        hipLaunchKernelGGL(
            (dsa_sid64_prefill_slab_mask_kernel<true>),
            dim3(static_cast<unsigned>(p.num_slabs)),
            dim3(128u),
            0,
            stream,
            p.d_iq, p.d_iw_scaled, p.d_centroids_i8, p.d_meta8,
            p.d_super_cent_i8, p.d_super_meta8, p.d_tau, p.d_vis_limit,
            p.M, p.past_len, p.topk, p.built_blocks, p.num_blocks, p.num_slabs,
            p.eval_format, p.tau_rel_margin, refine_children ? 1 : 0,
            d_active_slab_mask);
    } else {
        hipLaunchKernelGGL(
            (dsa_sid64_prefill_slab_mask_kernel<false>),
            dim3(static_cast<unsigned>(p.num_slabs)),
            dim3(128u),
            0,
            stream,
            p.d_iq, p.d_iw_scaled, p.d_centroids_i8, p.d_meta8,
            nullptr, nullptr, p.d_tau, p.d_vis_limit,
            p.M, p.past_len, p.topk, p.built_blocks, p.num_blocks, p.num_slabs,
            p.eval_format, p.tau_rel_margin, refine_children ? 1 : 0,
            d_active_slab_mask);
    }
    return static_cast<int>(hipGetLastError());
}

int launch_w80_sid64_remap_compact_topk(
    int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const uint32_t* d_slab_orig_base,
    int num_orig_slabs,
    int M,
    int topk_stride,
    StreamHandle stream)
{
    if (!d_topk_idx || !d_slab_orig_base || num_orig_slabs <= 0 || M <= 0 || topk_stride <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned>((topk_stride + 255) / 256), static_cast<unsigned>(M));
    hipLaunchKernelGGL(
        dsa_sid64_remap_compact_topk_kernel,
        grid,
        dim3(256u),
        0,
        stream,
        d_topk_idx, d_topk_counts, d_slab_orig_base, num_orig_slabs, M, topk_stride);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// Wave-83 Track 3: Pure-GPU 1-Pass Box64 Builder & 32-Lane Slab Mask Emitter
//   - 136 B/block (128 B packed min|max nibbles + 8 B Box64Meta8): 0 B new VRAM!
//   - Zero Cauchy-Schwarz L2-ball slack on multi-template WHT-128 blocks!
//   - 0 Arg::Opaque, 0 __device__ globals, 0 Memset/Memcpy, 0 live VOPD!
// ============================================================================

namespace {

__global__ __launch_bounds__(256)
void dsa_box64_build_bulk_kernel(
    const uint8_t* __restrict__ d_idx_k_cold,
    const uint8_t* __restrict__ d_idx_k_hot,
    int hot_prefix_end,
    uint8_t* __restrict__ d_box_minmax,
    Box64Meta8* __restrict__ d_box_meta8,
    int first_block,
    int num_blocks,
    int total_tokens)
{
    if (static_cast<int>(blockIdx.x) >= num_blocks) return;
    constexpr int B = kSid64BlockSize;
    constexpr int D = kSid64HeadDim;
    const int blk_idx = first_block + static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    const int g = lane >> 3;
    const int g_off = 64 + g * 2;
    const int tok_lo = blk_idx * B;
    const int tok_hi = min(tok_lo + B, total_tokens);
    const int valid_cnt = (tok_hi > tok_lo) ? (tok_hi - tok_lo) : 0;

    uint8_t* dst = d_box_minmax + static_cast<size_t>(blk_idx) * D;
    if (valid_cnt < B) {
        if (tid < D) dst[tid] = 0xF0u;
        if (tid == 0) {
            const uint16_t sfl = (blk_idx == 0) ? kBoxFlagSinkPin : 0u;
            d_box_meta8[blk_idx] = Box64Meta8{{0u, kBoxFlagMutable, sfl, 0u}};
        }
        return;
    }

    __shared__ float s_min[8][D];
    __shared__ float s_max[8][D];
    __shared__ float s_gmax[8][4];
    __shared__ uint32_t s_bad;
    __shared__ float s_mg[4];
    __shared__ uint16_t s_mg_bits[4];

    if (tid == 0) s_bad = 0u;
    __syncthreads();

    float lo0 = FLT_MAX, lo1 = FLT_MAX, lo2 = FLT_MAX, lo3 = FLT_MAX;
    float hi0 = -FLT_MAX, hi1 = -FLT_MAX, hi2 = -FLT_MAX, hi3 = -FLT_MAX;
    float gm = 0.0f;
    uint32_t local_bad = 0u;

    for (int j = tok_lo + warp; j < tok_hi; j += 8) {
        const uint8_t* kr = w80_resolve_i4_row(j, d_idx_k_cold, d_idx_k_hot, hot_prefix_end);
        const uint16_t packed = w80_load_u16_aligned(kr + lane * 2);
        const uint16_t h_sc = w80_load_u16_aligned(kr + g_off);
        const float g_sc = w80_fp16_bits_to_f32(h_sc);
        if (!isfinite(g_sc) || g_sc < 0.0f || g_sc > 65504.0f) {
            local_bad = 1u;
        } else {
            gm = fmaxf(gm, g_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
            lo0 = fminf(lo0, k0); hi0 = fmaxf(hi0, k0);
            lo1 = fminf(lo1, k1); hi1 = fmaxf(hi1, k1);
            lo2 = fminf(lo2, k2); hi2 = fmaxf(hi2, k2);
            lo3 = fminf(lo3, k3); hi3 = fmaxf(hi3, k3);
        }
    }
    s_min[warp][d0 + 0] = lo0; s_min[warp][d0 + 1] = lo1; s_min[warp][d0 + 2] = lo2; s_min[warp][d0 + 3] = lo3;
    s_max[warp][d0 + 0] = hi0; s_max[warp][d0 + 1] = hi1; s_max[warp][d0 + 2] = hi2; s_max[warp][d0 + 3] = hi3;
    // Reduce group max across 8 lanes in each group (lane & 7).
    gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, 4));
    gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, 2));
    gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, 1));
    if ((lane & 7) == 0) s_gmax[warp][g] = gm;
    if (local_bad != 0u) atomicOr(&s_bad, 1u);
    __syncthreads();

    if (tid < 4) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_gmax[w][tid]);
        const uint16_t hb = w80_f32_to_fp16_ceil_bits(m);
        const float mf = w80_fp16_bits_to_f32(hb);
        if (!isfinite(mf) || mf < 0.0f || (hb & 0x8000u) != 0u) {
            atomicOr(&s_bad, 1u);
            s_mg_bits[tid] = 0u;
            s_mg[tid] = 0.0f;
        } else {
            s_mg_bits[tid] = hb;
            s_mg[tid] = mf;
        }
    }
    __syncthreads();

    if (tid < D) {
        if (s_bad != 0u) {
            dst[tid] = 0xF0u;
        } else {
            float mn = s_min[0][tid];
            float mx = s_max[0][tid];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                mn = fminf(mn, s_min[w][tid]);
                mx = fmaxf(mx, s_max[w][tid]);
            }
            uint8_t pk = 0xF0u;
            if (!w83_box64_pack_outward_nibbles(mn, mx, s_mg[tid >> 5], pk)) {
                atomicOr(&s_bad, 1u);
            }
            dst[tid] = pk;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint16_t f0 = (s_bad != 0u) ? kBoxFlagVaultedInf : 0u;
        const uint16_t f2 = (blk_idx == 0) ? kBoxFlagSinkPin : 0u;
        const uint16_t f3 = kBoxFlagBuilt;
        d_box_meta8[blk_idx] = Box64Meta8{{
            static_cast<uint16_t>(s_mg_bits[0] | f0),
            static_cast<uint16_t>(s_mg_bits[1]),
            static_cast<uint16_t>(s_mg_bits[2] | f2),
            static_cast<uint16_t>(s_mg_bits[3] | f3)
        }};
    }
}

__global__ __launch_bounds__(128)
void dsa_box64_prefill_slab_mask_kernel(
    const float* __restrict__ d_iq,
    const float* __restrict__ d_iw_scaled,
    const uint8_t* __restrict__ d_box_minmax,
    const Box64Meta8* __restrict__ d_box_meta8,
    const float* __restrict__ d_tau,
    const uint32_t* __restrict__ d_vis_limit,
    int M,
    int past_len,
    int topk,
    int built_blocks,
    int num_blocks,
    int num_slabs,
    int eval_format,
    uint8_t* __restrict__ d_active_slab_mask)
{
    const int slab = static_cast<int>(blockIdx.x);
    if (slab >= num_slabs) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    const int g = lane >> 3;
    const int tok_lo = slab << kSlabShift;
    const int tok_hi = tok_lo + kSlabRows;
    const int blk_lo = slab * kChildrenPerSuper;

    const bool is_fp16_q = (eval_format == kEvalWmmaFp16 || eval_format == kEvalBf16Fused);
    const bool is_bf16_o = (eval_format == kEvalBf16Fused);
    const float k_rel_err   = is_fp16_q ? (1.0f / 2048.0f) : 0.0f;
    const float k_abs_err   = is_fp16_q ? (1.0f / 8388608.0f) : 0.0f;
    const float max_k_norm  = is_fp16_q ? kMaxWmmaFp16KNorm : FLT_MAX;
    const float out_rel_err = is_bf16_o ? (1.0f / 256.0f) : 0.0f;
    const float out_abs_err = is_bf16_o ? kMinNormalF32 : 0.0f;

    __shared__ uint32_t s_any_vis;
    __shared__ uint32_t s_keep_slab;
    __shared__ W80QSubLds s_qsub;
    // LDS <= 20 KiB for high WGP occupancy: stream child box bounds directly into VGPRs per wave.
    if (tid == 0) {
        s_any_vis = 0u;
        s_keep_slab = (slab == 0 || blk_lo + kChildrenPerSuper > built_blocks || blk_lo + kChildrenPerSuper > num_blocks) ? 1u : 0u;
    }
    __syncthreads();

    uint32_t lv = 0u, lk = 0u;
    for (int q = tid; q < M; q += 128) {
        const uint32_t vq = (d_vis_limit != nullptr) ? d_vis_limit[q] : static_cast<uint32_t>(past_len + q + 1);
        if (vq > static_cast<uint32_t>(tok_lo)) {
            lv = 1u;
            if (static_cast<uint32_t>(tok_hi) > vq || topk <= 0 || vq <= static_cast<uint32_t>(topk)) lk = 1u;
        }
    }
    if (lv != 0u) atomicOr(&s_any_vis, 1u);
    if (lk != 0u) atomicOr(&s_keep_slab, 1u);
    __syncthreads();

    if (s_any_vis == 0u) { if (tid == 0) d_active_slab_mask[slab] = 0u; return; }
    if (s_keep_slab != 0u) { if (tid == 0) d_active_slab_mask[slab] = 1u; return; }

    for (int q_base = 0; q_base < M; q_base += kSubQueries) {
        w80_load_qsub_128(
            s_qsub, d_iq, d_iw_scaled, d_tau, d_vis_limit,
            M, past_len, topk, q_base, eval_format, 0.0f, tid);
        __syncthreads();

        // Each wave scans 16 of the 64 child blocks in this 4096-row slab using ALL 32 lanes!
        uint32_t hit = 0u;
        for (int bl = warp; bl < kChildrenPerSuper && hit == 0u; bl += 4) {
            const int b = blk_lo + bl;
            const Box64Meta8 meta = d_box_meta8[b];
            const bool valid_b = w83_box64_is_valid_full(meta) &&
                                 ((meta.g_scale_flags[2] & kBoxFlagSinkPin) == 0u);
            if (!valid_b) { hit = 1u; break; }
            const float mg_g = w80_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(d_box_minmax + static_cast<size_t>(b) * kSid64HeadDim + d0);
            float klo[4], khi[4];
            float kn2 = 0.0f;
            uint32_t bad_b = (!isfinite(mg_g) || mg_g < 0.0f) ? 1u : 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t pb = (raw4 >> (i * 8)) & 0xFFu;
                const uint32_t lo_n = pb & 0xFu;
                const uint32_t hi_n = (pb >> 4) & 0xFu;
                if (lo_n > hi_n) bad_b = 1u;
                klo[i] = (static_cast<float>(lo_n) - 7.5f) * mg_g;
                khi[i] = (static_cast<float>(hi_n) - 7.5f) * mg_g;
                const float am = fmaxf(fabsf(klo[i]), fabsf(khi[i]));
                kn2 = fmaf(am, am, kn2);
            }
            kn2 = w80_warp_sum(kn2);
            const float k_norm = isfinite(kn2) ? (sqrtf(kn2) * (1.0f + kRelGuardF32)) : INFINITY;
            if (__ballot_sync(0xFFFFFFFFu, bad_b != 0u) != 0u || !isfinite(k_norm) || k_norm > max_k_norm) {
                hit = 1u;
                break;
            }
            const float k_ne = k_norm * (1.0f + 1.0e-5f);
            const int b_tok_lo = b * kSid64BlockSize;
            for (int qi = 0; qi < kSubQueries; ++qi) {
                if (s_qsub.q_active[qi] == 0u || s_qsub.vis[qi] <= static_cast<uint32_t>(b_tok_lo)) continue;
                if (s_qsub.q_bad[qi] != 0u || s_qsub.q_dense[qi] != 0u) { hit = 1u; break; }
                const float q_sc_pre_arr[4] = {
                    s_qsub.q_sc_pre[qi][0], s_qsub.q_sc_pre[qi][1],
                    s_qsub.q_sc_pre[qi][2], s_qsub.q_sc_pre[qi][3]};
                float ub = 0.0f, sum_aw = 0.0f, extra_e = 0.0f;
                bool bad_q = false;
                #pragma unroll
                for (int h = 0; h < kSid64Heads; ++h) {
                    const float wh = s_qsub.w_eval[qi][h];
                    if (wh == 0.0f) continue;
                    const float aw = fabsf(wh);
                    const float sc_p = q_sc_pre_arr[h];
                    float du = 0.0f, dl = 0.0f, sa = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float qv = static_cast<float>(s_qsub.q16[qi][h][d0 + i]) * sc_p;
                        const float t0 = qv * klo[i];
                        const float t1 = qv * khi[i];
                        du += fmaxf(t0, t1);
                        dl += fminf(t0, t1);
                        sa += fmaxf(fabsf(t0), fabsf(t1));
                    }
                    du = w80_warp_sum(du);
                    dl = w80_warp_sum(dl);
                    sa = w80_warp_sum(sa);
                    const float s1 = s_qsub.q_norm[qi][h] * k_ne;
                    const float qu_s1 = s_qsub.q_unc_l2[qi][h] * k_ne;
                    const float fp16_e = s_qsub.q_fp16_err[qi][h] * k_ne;
                    const float s1_gpu = fmaf(s1 + qu_s1, 1.0f + k_rel_err,
                                              k_abs_err * (s_qsub.q_l1[qi][h] + s_qsub.q_unc_l1[qi][h]));
                    if (!isfinite(du) || !isfinite(dl) || !isfinite(sa) || !isfinite(s1_gpu) ||
                        s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
                        bad_q = true;
                        break;
                    }
                    const float de = fmaf(kGamma128Rtz, sa, fp16_e + 128.0f * kMinNormalF32);
                    const float vh = (wh > 0.0f) ? fmaxf(0.0f, du + de) : fmaxf(0.0f, dl - de);
                    ub = fmaf(wh, vh, ub);
                    sum_aw = fmaf(aw, vh, sum_aw);
                    extra_e = fmaf(aw, fmaf(k_rel_err, s1, k_abs_err * s_qsub.q_l1[qi][h]) +
                                       fmaf(qu_s1, 1.0f + k_rel_err, k_abs_err * s_qsub.q_unc_l1[qi][h]) +
                                       fmaf(kGamma128Rtz, s1_gpu, 128.0f * kMinNormalF32) +
                                       16.0f * kUnitRoundoffF32 * s1_gpu, extra_e);
                }
                if (bad_q) { hit = 1u; break; }
                ub += kRelGuardF32 * fmaf(s_qsub.awqn_sum[qi], k_norm, sum_aw) +
                      fmaf(extra_e, 1.0f + 1.0e-5f, 16.0f * kMinNormalF32 + 1.0e-6f);
                if (out_rel_err > 0.0f || out_abs_err > 0.0f) {
                    ub += fmaf(fabsf(ub), out_rel_err, out_abs_err);
                }
                if (!isfinite(ub) || fabsf(ub) > kMaxSafeF32Score) { hit = 1u; break; }
                ub = w80_step_f32_ulps(ub, 2);
                if (!isfinite(ub) || ub >= s_qsub.tau[qi]) { hit = 1u; break; }
            }
        }
        if (lane == 0 && hit != 0u) atomicOr(&s_keep_slab, 1u);
        __syncthreads();
        if (s_keep_slab != 0u) {
            if (tid == 0) d_active_slab_mask[slab] = 1u;
            return;
        }
    }

    if (tid == 0) d_active_slab_mask[slab] = 0u;
}

} // namespace

int launch_w83_box64_build_bulk(
    const uint8_t* d_idx_k_cold,
    const uint8_t* d_idx_k_hot,
    int hot_prefix_end,
    uint8_t* d_box_minmax,
    Box64Meta8* d_box_meta8,
    int first_block,
    int num_blocks,
    int total_tokens,
    StreamHandle stream)
{
    if ((!d_idx_k_cold && !d_idx_k_hot) || !d_box_minmax || !d_box_meta8 ||
        first_block < 0 || num_blocks <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        dsa_box64_build_bulk_kernel,
        dim3(static_cast<unsigned>(num_blocks)),
        dim3(256u),
        0,
        stream,
        d_idx_k_cold, d_idx_k_hot, hot_prefix_end,
        d_box_minmax, d_box_meta8,
        first_block, num_blocks, total_tokens);
    return static_cast<int>(hipGetLastError());
}

int launch_w83_box64_prefill_slab_mask(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_box_minmax,
    const Box64Meta8* d_box_meta8,
    const float* d_tau,
    const uint32_t* d_vis_limit,
    int M,
    int past_len,
    int topk,
    int built_blocks,
    int num_blocks,
    int num_slabs,
    int eval_format,
    uint8_t* d_active_slab_mask,
    StreamHandle stream)
{
    if (!d_iq || !d_iw_scaled || !d_box_minmax || !d_box_meta8 || !d_active_slab_mask ||
        M <= 0 || num_blocks <= 0 || num_slabs <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipLaunchKernelGGL(
        dsa_box64_prefill_slab_mask_kernel,
        dim3(static_cast<unsigned>(num_slabs)),
        dim3(128u),
        0,
        stream,
        d_iq, d_iw_scaled, d_box_minmax, d_box_meta8,
        d_tau, d_vis_limit, M, past_len, topk,
        built_blocks, num_blocks, num_slabs, eval_format,
        d_active_slab_mask);
    return static_cast<int>(hipGetLastError());
}

} // namespace w80_prefill_sid
} // namespace nemochonk
} // namespace hf
