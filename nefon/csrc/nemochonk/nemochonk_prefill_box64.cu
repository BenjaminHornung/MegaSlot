#include "nemochonk_prefill_box64.cuh"

#include <cfloat>
#include <cstdint>

#if W85_BOX64_HAS_HIP

namespace hf {
namespace nemochonk {
namespace w85_prefill_box64 {
namespace {

__device__ __forceinline__ float b64_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float b64_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t b64_warp_prefix_incl_u32(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ uint16_t b64_load_u16_safe(const uint8_t* p) {
    uint16_t v = 0u;
    v = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return v;
}

__device__ __forceinline__ const uint8_t* b64_resolve_i4_row(
    int tok,
    const uint8_t* d_cold,
    const uint8_t* d_hot,
    int hot_prefix_end)
{
    if (d_hot != nullptr && tok < hot_prefix_end) {
        return d_hot + static_cast<size_t>(tok) * static_cast<size_t>(kRowBytesI4);
    }
    return d_cold + static_cast<size_t>(tok) * static_cast<size_t>(kRowBytesI4);
}

// ============================================================================
// Kernel 1: 1-pass Box64 builder (136 B/blk: 128 B minmax + 8 B Box64Meta8)
// ============================================================================
__global__ __launch_bounds__(256)
void dsa_w85_box64_build_bulk_kernel(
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
    constexpr int B = kBlockSize;
    constexpr int D = kHeadDim;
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

    __shared__ float    s_min[8][D];
    __shared__ float    s_max[8][D];
    __shared__ float    s_gmax[8][4];
    __shared__ uint32_t s_bad;
    __shared__ float    s_mg[4];
    __shared__ uint16_t s_mg_bits[4];

    if (tid == 0) s_bad = 0u;
    __syncthreads();

    float lo0 = FLT_MAX, lo1 = FLT_MAX, lo2 = FLT_MAX, lo3 = FLT_MAX;
    float hi0 = -FLT_MAX, hi1 = -FLT_MAX, hi2 = -FLT_MAX, hi3 = -FLT_MAX;
    float gm = 0.0f;
    uint32_t local_bad = 0u;

    for (int j = tok_lo + warp; j < tok_hi; j += 8) {
        const uint8_t* kr = b64_resolve_i4_row(j, d_idx_k_cold, d_idx_k_hot, hot_prefix_end);
        const uint16_t packed = b64_load_u16_safe(kr + lane * 2);
        const uint16_t h_sc = b64_load_u16_safe(kr + g_off);
        const float g_sc = b64_fp16_bits_to_f32(h_sc);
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
        const uint16_t hb = b64_f32_to_fp16_ceil_bits(m);
        const float mf = b64_fp16_bits_to_f32(hb);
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
            if (!b64_pack_outward_nibbles(mn, mx, s_mg[tid >> 5], pk)) {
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

// ============================================================================
// Shared LDS sub-tile loader for 16 queries (128 threads, 4 Wave32s, <=20 KiB)
// ============================================================================
struct alignas(16) W85QSubLds {
    _Float16 q16[kSubQueries][kHeads][kHeadDim]; // 16,384 B
    float    q_sc_pre[kSubQueries][kHeads];      //    256 B
    float    w_eval[kSubQueries][kHeads];        //    256 B
    float    q_norm[kSubQueries][kHeads];        //    256 B
    float    q16_norm[kSubQueries][kHeads];      //    256 B
    float    q_fp16_err[kSubQueries][kHeads];    //    256 B
    float    q_l1[kSubQueries][kHeads];          //    256 B
    float    q_unc_l1[kSubQueries][kHeads];      //    256 B
    float    q_unc_l2[kSubQueries][kHeads];      //    256 B
    float    awqn_sum[kSubQueries];              //     64 B
    float    tau[kSubQueries];                   //     64 B
    uint32_t vis[kSubQueries];                   //     64 B
    uint8_t  q_active[kSubQueries];              //     16 B
    uint8_t  q_bad[kSubQueries];                 //     16 B
    uint8_t  q_dense[kSubQueries];               //     16 B
    uint8_t  pad[16];                            //     16 B
};

__device__ void w85_load_qsub_128(
    W85QSubLds& qs,
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const float* __restrict__ d_tau,
    const uint32_t* __restrict__ d_vis_limit,
    int M,
    int past_len,
    int topk,
    int q_base,
    int eval_format,
    int tid)
{
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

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
        const float eff_tau = tau_fin ? raw_tau : -FLT_MAX;
        const bool dense = (topk <= 0) || (vis_q <= static_cast<uint32_t>(topk)) || (eff_tau <= -FLT_MAX);
        if (lane == 0) {
            qs.vis[qi] = vis_q;
            qs.tau[qi] = eff_tau;
            qs.q_dense[qi] = dense ? 1u : 0u;
        }

        uint32_t bad_q = fmt_ok ? 0u : 1u;
        if (!tau_fin && d_tau != nullptr) bad_q = 1u;
        float awqn = 0.0f;

#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float* src = iq + (static_cast<size_t>(qg) * kHeads + h) * kHeadDim + d0;
            const float4 qv = *reinterpret_cast<const float4*>(src);
            float qr0 = qv.x, qr1 = qv.y, qr2 = qv.z, qr3 = qv.w;
            const float wh = iw_scaled[static_cast<size_t>(qg) * kHeads + h];
            if (__ballot_sync(0xFFFFFFFFu,
                    !isfinite(qr0) || !isfinite(qr1) || !isfinite(qr2) || !isfinite(qr3) ||
                    !isfinite(wh)) != 0u) {
                bad_q = 1u;
            }

            float qe0 = 0.0f, qe1 = 0.0f, qe2 = 0.0f, qe3 = 0.0f;
            float qu0 = 0.0f, qu1 = 0.0f, qu2 = 0.0f, qu3 = 0.0f;
            float q_sc_pre = 1.0f;
            float w_h_eval = wh;
            float fp16_err = 0.0f;

            if (is_fp16_q) {
                float am = fmaxf(fmaxf(fabsf(qr0), fabsf(qr1)), fmaxf(fabsf(qr2), fabsf(qr3)));
                am = b64_warp_max(am);
                const bool scaled = isfinite(am) && (am > 1e-6f);
                const float q_sc = scaled ? (am * (1.0f / 16.0f)) : 1.0f;
                const float inv_q = (q_sc > 0.0f && isfinite(q_sc)) ? (1.0f / q_sc) : 1.0f;
                w_h_eval = wh * q_sc;
                if (!isfinite(inv_q) || !isfinite(w_h_eval)) bad_q = 1u;
                auto proc_f16 = [&](float r, float& qe, float& qu, _Float16& dst16) {
                    const float xm = r * inv_q;
                    const float v16 = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(xm));
                    qe = v16;
                    dst16 = static_cast<_Float16>(v16);
                    if (!isfinite(xm) || !isfinite(v16)) {
                        bad_q = 1u;
                    } else if (scaled) {
                        const float vlo = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(b64_step_f32_ulps(xm, -kRcpUlpBracket)));
                        const float vhi = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(b64_step_f32_ulps(xm,  kRcpUlpBracket)));
                        if (!isfinite(vlo) || !isfinite(vhi)) bad_q = 1u;
                        else qu = fmaxf(fabsf(vhi - v16), fabsf(v16 - vlo));
                    }
                };
                proc_f16(qr0, qe0, qu0, qs.q16[qi][h][d0 + 0]);
                proc_f16(qr1, qe1, qu1, qs.q16[qi][h][d0 + 1]);
                proc_f16(qr2, qe2, qu2, qs.q16[qi][h][d0 + 2]);
                proc_f16(qr3, qe3, qu3, qs.q16[qi][h][d0 + 3]);
            } else {
                if (k2_qmax > 0) {
                    float amg = fmaxf(fmaxf(fabsf(qr0), fabsf(qr1)), fmaxf(fabsf(qr2), fabsf(qr3)));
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
                    auto proc_k2 = [&](float r, float& qe, float& qu) {
                        if (inv_sc > 0.0f && isfinite(inv_sc)) {
                            const float xm = r * inv_sc;
                            const int32_t qint = qk2(xm);
                            const float qf = static_cast<float>(qint) * q_sc;
                            qe = qf;
                            if (!isfinite(xm) || !isfinite(qf)) {
                                bad_q = 1u;
                            } else {
                                const int32_t qlo = qk2(b64_step_f32_ulps(xm, -kRcpUlpBracket));
                                const int32_t qhi = qk2(b64_step_f32_ulps(xm,  kRcpUlpBracket));
                                const float dlo = fabsf(static_cast<float>(qlo - qint) * q_sc);
                                const float dhi = fabsf(static_cast<float>(qhi - qint) * q_sc);
                                const float drep = fabsf(qf) * 6.0e-8f;
                                qu = fmaxf(fmaxf(dlo, dhi), drep);
                            }
                        }
                    };
                    proc_k2(qr0, qe0, qu0);
                    proc_k2(qr1, qe1, qu1);
                    proc_k2(qr2, qe2, qu2);
                    proc_k2(qr3, qe3, qu3);
                } else {
                    qe0 = qr0; qe1 = qr1; qe2 = qr2; qe3 = qr3;
                }
                float am_ev = fmaxf(fmaxf(fabsf(qe0), fabsf(qe1)), fmaxf(fabsf(qe2), fabsf(qe3)));
                am_ev = b64_warp_max(am_ev);
                const bool scaled_pre = isfinite(am_ev) && (am_ev > 1e-6f);
                q_sc_pre = scaled_pre ? (am_ev * (1.0f / 16.0f)) : 1.0f;
                const float inv_pre = 1.0f / q_sc_pre;
                auto pack_pre = [&](float qe, _Float16& dst16) -> float {
                    const float q16 = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(qe * inv_pre));
                    dst16 = static_cast<_Float16>(q16);
                    if (!isfinite(q16)) bad_q = 1u;
                    return fmaf(-q16, q_sc_pre, qe);
                };
                const float df0 = pack_pre(qe0, qs.q16[qi][h][d0 + 0]);
                const float df1 = pack_pre(qe1, qs.q16[qi][h][d0 + 1]);
                const float df2 = pack_pre(qe2, qs.q16[qi][h][d0 + 2]);
                const float df3 = pack_pre(qe3, qs.q16[qi][h][d0 + 3]);
                const float dq2 = b64_warp_sum(fmaf(df0, df0, fmaf(df1, df1, fmaf(df2, df2, df3 * df3))));
                fp16_err = isfinite(dq2)
                    ? (sqrtf(dq2) * (1.0f + kRelGuardF32) + 1e-7f * am_ev + 16.0f * kMinNormalF32)
                    : INFINITY;
                if (!isfinite(fp16_err)) bad_q = 1u;
            }

            const float qv16_0 = static_cast<float>(qs.q16[qi][h][d0 + 0]);
            const float qv16_1 = static_cast<float>(qs.q16[qi][h][d0 + 1]);
            const float qv16_2 = static_cast<float>(qs.q16[qi][h][d0 + 2]);
            const float qv16_3 = static_cast<float>(qs.q16[qi][h][d0 + 3]);
            const float n2 = b64_warp_sum(fmaf(qe0, qe0, fmaf(qe1, qe1, fmaf(qe2, qe2, qe3 * qe3))));
            const float n16_2 = b64_warp_sum(fmaf(qv16_0, qv16_0, fmaf(qv16_1, qv16_1, fmaf(qv16_2, qv16_2, qv16_3 * qv16_3))));
            const float l1 = b64_warp_sum(fabsf(qe0) + fabsf(qe1) + fabsf(qe2) + fabsf(qe3));
            const float ul1 = b64_warp_sum(qu0 + qu1 + qu2 + qu3);
            const float u2 = b64_warp_sum(fmaf(qu0, qu0, fmaf(qu1, qu1, fmaf(qu2, qu2, qu3 * qu3))));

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
        if (lane == 0) {
            qs.q_bad[qi] = (bad_q != 0u || !isfinite(awqn)) ? 1u : 0u;
            qs.awqn_sum[qi] = awqn;
        }
    }
}

// Evaluates exact 0-FN Box64 upper bound for one query `qi` vs one block's decoded
// per-lane bounds (klo[4], khi[4], k_norm, k_ne). Returns true if MUST KEEP (fail-closed or ub >= tau).
__device__ __forceinline__ bool w85_box64_ub_keeps_query(
    const W85QSubLds& qs,
    int qi,
    int d0,
    float klo0, float klo1, float klo2, float klo3,
    float khi0, float khi1, float khi2, float khi3,
    float k_norm,
    float k_ne,
    float k_rel_err,
    float k_abs_err,
    float out_rel_err,
    float out_abs_err)
{
    if (qs.q_bad[qi] != 0u || qs.q_dense[qi] != 0u) return true;

    const float sc0 = qs.q_sc_pre[qi][0];
    const float sc1 = qs.q_sc_pre[qi][1];
    const float sc2 = qs.q_sc_pre[qi][2];
    const float sc3 = qs.q_sc_pre[qi][3];

    float ub = 0.0f, sum_aw = 0.0f, extra_e = 0.0f;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        const float wh = qs.w_eval[qi][h];
        if (wh == 0.0f) continue;
        const float aw = fabsf(wh);
        const float sc_p = (h == 0) ? sc0 : ((h == 1) ? sc1 : ((h == 2) ? sc2 : sc3));

        const float qv0 = static_cast<float>(qs.q16[qi][h][d0 + 0]) * sc_p;
        const float qv1 = static_cast<float>(qs.q16[qi][h][d0 + 1]) * sc_p;
        const float qv2 = static_cast<float>(qs.q16[qi][h][d0 + 2]) * sc_p;
        const float qv3 = static_cast<float>(qs.q16[qi][h][d0 + 3]) * sc_p;

        const float t0a = qv0 * klo0, t0b = qv0 * khi0;
        const float t1a = qv1 * klo1, t1b = qv1 * khi1;
        const float t2a = qv2 * klo2, t2b = qv2 * khi2;
        const float t3a = qv3 * klo3, t3b = qv3 * khi3;

        float du = fmaxf(t0a, t0b) + fmaxf(t1a, t1b) + fmaxf(t2a, t2b) + fmaxf(t3a, t3b);
        float dl = fminf(t0a, t0b) + fminf(t1a, t1b) + fminf(t2a, t2b) + fminf(t3a, t3b);
        float sa = fmaxf(fabsf(t0a), fabsf(t0b)) + fmaxf(fabsf(t1a), fabsf(t1b)) +
                   fmaxf(fabsf(t2a), fabsf(t2b)) + fmaxf(fabsf(t3a), fabsf(t3b));
        du = b64_warp_sum(du);
        dl = b64_warp_sum(dl);
        sa = b64_warp_sum(sa);

        const float s1 = qs.q_norm[qi][h] * k_ne;
        const float qu_s1 = qs.q_unc_l2[qi][h] * k_ne;
        const float fp16_e = qs.q_fp16_err[qi][h] * k_ne;
        const float s1_gpu = fmaf(s1 + qu_s1, 1.0f + k_rel_err,
                                  k_abs_err * (qs.q_l1[qi][h] + qs.q_unc_l1[qi][h]));
        if (!isfinite(du) || !isfinite(dl) || !isfinite(sa) || !isfinite(s1_gpu) ||
            s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
            return true;
        }
        const float de = fmaf(kGamma128Rtz, sa, fp16_e + 128.0f * kMinNormalF32);
        const float vh = (wh > 0.0f) ? fmaxf(0.0f, du + de) : fmaxf(0.0f, dl - de);
        ub = fmaf(wh, vh, ub);
        sum_aw = fmaf(aw, vh, sum_aw);
        extra_e = fmaf(aw,
                       fmaf(k_rel_err, s1, k_abs_err * qs.q_l1[qi][h]) +
                       fmaf(qu_s1, 1.0f + k_rel_err, k_abs_err * qs.q_unc_l1[qi][h]) +
                       fmaf(kGamma128Rtz, s1_gpu, 128.0f * kMinNormalF32) +
                       16.0f * kUnitRoundoffF32 * s1_gpu,
                       extra_e);
    }
    ub += kRelGuardF32 * fmaf(qs.awqn_sum[qi], k_norm, sum_aw) +
          fmaf(extra_e, 1.0f + 1.0e-5f, 16.0f * kMinNormalF32 + 1.0e-6f);
    if (out_rel_err > 0.0f || out_abs_err > 0.0f) {
        ub += fmaf(fabsf(ub), out_rel_err, out_abs_err);
    }
    if (!isfinite(ub) || fabsf(ub) > kMaxSafeF32Score) return true;
    ub = b64_step_f32_ulps(ub, 2);
    return (!isfinite(ub) || ub >= qs.tau[qi]);
}

// ============================================================================
// Kernel 2: Certified 0-FN pigeonhole tau_k (8 queries/CTA share 16-key tile)
//   seed_mode == 0: deterministic sink[128] U recent[1536] U far[1408] (HBM)
//   seed_mode == 1: contiguous recent window [vis_min - 3072, vis_min) (PCIe)
// ============================================================================
__global__ __launch_bounds__(256)
void dsa_w85_box64_pigeonhole_tau_kernel(
    const float* __restrict__ d_iq,
    const float* __restrict__ d_iw_scaled,
    const uint8_t* __restrict__ d_idx_k_cold,
    const uint8_t* __restrict__ d_idx_k_hot,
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
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0 = lane * 4;
    const int g_off = 64 + (lane >> 3) * 2;
    const int m = static_cast<int>(blockIdx.x) * 8 + warp;

    const bool is_fp16_q = (eval_format == kEvalWmmaFp16 || eval_format == kEvalBf16Fused);
    const bool is_bf16_o = (eval_format == kEvalBf16Fused);
    const int32_t k2_qmax = (eval_format == kEvalOpusK2Q12) ? 2047
                          : ((eval_format == kEvalOpusK2Q8) ? 127 : 0);

    __shared__ uint16_t s_hist[8][kHistBins]; // 32 KiB
    __shared__ alignas(16) float s_k[16][kHeadDim]; // 8 KiB
    __shared__ uint32_t s_tile_vis_min;
    __shared__ uint32_t s_tile_any_ok;
    __shared__ uint32_t s_k_bad;

    for (int i = lane; i < kHistBins; i += 32) s_hist[warp][i] = 0u;
    if (threadIdx.x == 0) {
        s_tile_vis_min = 0xFFFFFFFFu;
        s_tile_any_ok = 0u;
        s_k_bad = 0u;
    }
    __syncthreads();

    if (topk <= 0) {
        if (m < M && lane == 0) d_tau_out[m] = -FLT_MAX;
        return;
    }

    bool my_ok = false;
    float q0x = 0.f, q0y = 0.f, q0z = 0.f, q0w = 0.f;
    float q1x = 0.f, q1y = 0.f, q1z = 0.f, q1w = 0.f;
    float q2x = 0.f, q2y = 0.f, q2z = 0.f, q2w = 0.f;
    float q3x = 0.f, q3y = 0.f, q3z = 0.f, q3w = 0.f;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f;

    if (m < M) {
        const uint32_t vis_q = (d_vis_limit != nullptr)
            ? d_vis_limit[m]
            : static_cast<uint32_t>(past_len + m + 1);
        const uint32_t my_vis = (total_tokens > 0 && vis_q > static_cast<uint32_t>(total_tokens))
            ? static_cast<uint32_t>(total_tokens) : vis_q;
        if (my_vis > static_cast<uint32_t>(topk)) {
            uint32_t q_bad = 0u;
            const float* qp = d_iq + static_cast<size_t>(m) * (kHeads * kHeadDim);
            auto load_head = [&](int h, float& ox, float& oy, float& oz, float& ow, float& wout) {
                wout = d_iw_scaled[static_cast<size_t>(m) * kHeads + h];
                if (!isfinite(wout)) q_bad = 1u;
                const float4 r = *reinterpret_cast<const float4*>(qp + h * kHeadDim + d0);
                if (!isfinite(r.x) || !isfinite(r.y) || !isfinite(r.z) || !isfinite(r.w)) q_bad = 1u;
                if (is_fp16_q) {
                    const float am = b64_warp_max(fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)),
                                                        fmaxf(fabsf(r.z), fabsf(r.w))));
                    const float q_sc = (isfinite(am) && am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
                    const float inv_q = (q_sc > 0.0f && isfinite(q_sc)) ? (1.0f / q_sc) : 1.0f;
                    wout *= q_sc;
                    if (!isfinite(wout)) q_bad = 1u;
                    ox = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(r.x * inv_q));
                    oy = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(r.y * inv_q));
                    oz = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(r.z * inv_q));
                    ow = b64_fp16_bits_to_f32(b64_f32_to_fp16_bits(r.w * inv_q));
                } else if (k2_qmax > 0) {
                    float amg = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 4));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 2));
                    amg = fmaxf(amg, __shfl_xor_sync(0xFFFFFFFFu, amg, 1));
                    const float qmax_f = static_cast<float>(k2_qmax);
                    const float q_sc = (isfinite(amg) && amg > 0.0f) ? (amg * (1.0f / qmax_f)) : 0.0f;
                    const float inv_sc = (q_sc > 0.0f && isfinite(q_sc)) ? (1.0f / q_sc) : 0.0f;
                    auto qk = [&](float v) {
                        if (inv_sc <= 0.0f || !isfinite(inv_sc)) return 0.0f;
                        return fminf(fmaxf(rintf(v * inv_sc), -qmax_f), qmax_f) * q_sc;
                    };
                    ox = qk(r.x); oy = qk(r.y); oz = qk(r.z); ow = qk(r.w);
                } else {
                    ox = r.x; oy = r.y; oz = r.z; ow = r.w;
                }
            };
            load_head(0, q0x, q0y, q0z, q0w, w0);
            load_head(1, q1x, q1y, q1z, q1w, w1);
            load_head(2, q2x, q2y, q2z, q2w, w2);
            load_head(3, q3x, q3y, q3z, q3w, w3);
            if (__ballot_sync(0xFFFFFFFFu, q_bad != 0u) == 0u) {
                my_ok = true;
                if (lane == 0) {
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
    // W108-F: Mode-A (seed_mode == 0, HBM) samples up to 8,192 distinct visible keys
    // (128 sink + 2,048 local + 6,016 far) when tile_vis_min >= 16,384 -> lifts 0-FN
    // pigeonhole tau_k from 33rd pct (2048/3072) to 75th pct (2048/8192) on HBM.
    const uint32_t s_cnt = b64_pigeonhole_sample_count(tile_vis_min, seed_mode);
    const uint32_t rec_base = (tile_vis_min > s_cnt) ? (tile_vis_min - s_cnt) : 0u;
    uint32_t my_score_bad = 0u;

    for (uint32_t i0 = 0u; i0 < s_cnt; i0 += 16u) {
        const uint32_t b_cnt = min(16u, s_cnt - i0);
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t ki = static_cast<uint32_t>(warp) + ks * 8u;
            if (ki < b_cnt) {
                const uint32_t idx = i0 + ki;
                const uint32_t tok = (seed_mode == 1)
                    ? (rec_base + idx)
                    : b64_pigeonhole_offset_mode_a(idx, tile_vis_min, s_cnt);
                const uint8_t* kr = b64_resolve_i4_row(static_cast<int>(tok), d_idx_k_cold, d_idx_k_hot, hot_prefix_end);
                const uint16_t packed = b64_load_u16_safe(kr + lane * 2);
                const uint16_t h_sc = b64_load_u16_safe(kr + g_off);
                const float g_sc = b64_fp16_bits_to_f32(h_sc);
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
                const float d_0 = b64_warp_sum(fmaf(q0x, kv.x, fmaf(q0y, kv.y, fmaf(q0z, kv.z, q0w * kv.w))));
                const float d_1 = b64_warp_sum(fmaf(q1x, kv.x, fmaf(q1y, kv.y, fmaf(q1z, kv.z, q1w * kv.w))));
                const float d_2 = b64_warp_sum(fmaf(q2x, kv.x, fmaf(q2y, kv.y, fmaf(q2z, kv.z, q2w * kv.w))));
                const float d_3 = b64_warp_sum(fmaf(q3x, kv.x, fmaf(q3y, kv.y, fmaf(q3z, kv.z, q3w * kv.w))));
                if (lane == 0) {
                    const float tot = fmaf(w0, fmaxf(0.0f, d_0),
                                      fmaf(w1, fmaxf(0.0f, d_1),
                                      fmaf(w2, fmaxf(0.0f, d_2),
                                           w3 * fmaxf(0.0f, d_3))));
                    if (!isfinite(tot)) my_score_bad = 1u;
                    else {
                        const uint32_t bin = b64_f32_to_sortable_u32(tot) >> 21;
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

    const int rev_base = lane * 64;
    uint32_t local_sum = 0u;
    for (int i = 0; i < 64; ++i) {
        local_sum += static_cast<uint32_t>(s_hist[warp][2047 - (rev_base + i)]);
    }
    const uint32_t v = b64_warp_prefix_incl_u32(local_sum, lane);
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
        const float lb = b64_hist_bin_lower_bound_f32(cut);
        const float rel_g = is_bf16_o ? (1.0f / 256.0f + 1.0e-4f) : 1.0e-4f;
        d_tau_out[m] = (lb <= -FLT_MAX) ? -FLT_MAX : (lb - fabsf(lb) * rel_g - 1.0e-5f);
    }
}

// ============================================================================
// Kernel 3 (Mode A): 64-query tile Box64 screener -> strictly ascending EMIT_BS
// ============================================================================
template <int EMIT_BLOCK_SIZE>
__global__ __launch_bounds__(128)
void dsa_w85_box64_prefill_tile_screen_kernel(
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
    int eval_format,
    int32_t* __restrict__ d_active_blocks,
    int32_t* __restrict__ d_active_count,
    int32_t* __restrict__ d_overflow_flag,
    int max_active_blocks,
    int row_stride)
{
    static_assert(EMIT_BLOCK_SIZE == 64 || EMIT_BLOCK_SIZE == 128 || EMIT_BLOCK_SIZE == 256,
                  "EMIT_BLOCK_SIZE must be 64, 128, or 256");
    constexpr int kGrp64 = EMIT_BLOCK_SIZE / kBlockSize;

    const int tile = static_cast<int>(blockIdx.x);
    const int q_tile_base = tile * kTileQueries;
    if (q_tile_base >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;
    const int g    = lane >> 3;

    const bool is_fp16_q = (eval_format == kEvalWmmaFp16 || eval_format == kEvalBf16Fused);
    const bool is_bf16_o = (eval_format == kEvalBf16Fused);
    const float k_rel_err   = is_fp16_q ? (1.0f / 2048.0f) : 0.0f;
    const float k_abs_err   = is_fp16_q ? (1.0f / 8388608.0f) : 0.0f;
    const float max_k_norm  = is_fp16_q ? kMaxWmmaFp16KNorm : FLT_MAX;
    const float out_rel_err = is_bf16_o ? (1.0f / 256.0f) : 0.0f;
    const float out_abs_err = is_bf16_o ? kMinNormalF32 : 0.0f;

    __shared__ W85QSubLds s_qsub;
    __shared__ uint32_t   s_keep_bits[kChunkBitWords]; // 2 KiB -> 1M tokens/pass
    __shared__ uint32_t   s_warp_tot[4];
    __shared__ uint32_t   s_out_cnt;

    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    int32_t* row_out = d_active_blocks + static_cast<size_t>(tile) * static_cast<size_t>(row_stride);

    for (int chunk_b0 = 0; chunk_b0 < num_blocks; chunk_b0 += kChunkBlocks) {
        const int chunk_blks = min(kChunkBlocks, num_blocks - chunk_b0);
        const int chunk_words = (chunk_blks + 31) >> 5;
        for (int i = tid; i < kChunkBitWords; i += 128) s_keep_bits[i] = 0u;
        __syncthreads();

        for (int q_sub = 0; q_sub < kTileQueries; q_sub += kSubQueries) {
            if (q_tile_base + q_sub >= M) break;
            w85_load_qsub_128(
                s_qsub, d_iq, d_iw_scaled, d_tau, d_vis_limit,
                M, past_len, topk, q_tile_base + q_sub, eval_format, tid);
            __syncthreads();

            // Determine max visible block and fail-closed dense/bad prefix via 1-warp parallel scan
            // (W112-C: 1 ds_load/lane + 4 shuffles instead of 16 serial unrolled ds_loads!).
            uint32_t sub_max_vis = 0u;
            uint32_t sub_force_keep_vis = 0u;
            if (lane < kSubQueries && s_qsub.q_active[lane] != 0u) {
                sub_max_vis = s_qsub.vis[lane];
                if (s_qsub.q_bad[lane] != 0u || s_qsub.q_dense[lane] != 0u) {
                    sub_force_keep_vis = sub_max_vis;
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sub_max_vis = max(sub_max_vis, __shfl_xor_sync(0xFFFFFFFFu, sub_max_vis, off));
                sub_force_keep_vis = max(sub_force_keep_vis, __shfl_xor_sync(0xFFFFFFFFu, sub_force_keep_vis, off));
            }
            sub_max_vis = __shfl_sync(0xFFFFFFFFu, sub_max_vis, 0);
            sub_force_keep_vis = __shfl_sync(0xFFFFFFFFu, sub_force_keep_vis, 0);
            const int sub_blk_lim = min(chunk_blks, max(0, static_cast<int>((sub_max_vis + 63u) >> 6) - chunk_b0));
            const int sub_force_blks = min(sub_blk_lim, max(0, static_cast<int>((sub_force_keep_vis + 63u) >> 6) - chunk_b0));
            if (sub_force_blks > 0) {
                const int full_words = sub_force_blks >> 5;
                for (int wi = tid; wi < full_words; wi += 128) s_keep_bits[wi] = 0xFFFFFFFFu;
                const int rem_bits = sub_force_blks & 31;
                if (rem_bits > 0 && tid == 0) {
                    s_keep_bits[full_words] |= (1u << rem_bits) - 1u;
                }
                __syncthreads();
            }

            for (int bl_loc = sub_force_blks + warp; bl_loc < sub_blk_lim; bl_loc += 4) {
                const uint32_t w_idx = static_cast<uint32_t>(bl_loc >> 5);
                const uint32_t bit = 1u << (bl_loc & 31);
                if ((s_keep_bits[w_idx] & bit) != 0u) continue; // already kept by earlier sub-tile!

                const int b = chunk_b0 + bl_loc;
                const int b_tok_lo = b * kBlockSize;
                bool keep = (b == 0 || b >= built_blocks);

                if (!keep) {
                    const Box64Meta8 meta = d_box_meta8[b];
                    if (!b64_is_valid_full(meta) || (meta.g_scale_flags[2] & kBoxFlagSinkPin) != 0u) {
                        keep = true;
                    } else {
                        const float mg_g = b64_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
                        const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(
                            d_box_minmax + static_cast<size_t>(b) * kHeadDim + d0);
                        uint32_t bad_b = (!isfinite(mg_g) || mg_g < 0.0f) ? 1u : 0u;
                        const uint32_t l0 = raw4 & 0xFu,         h0 = (raw4 >> 4)  & 0xFu;
                        const uint32_t l1 = (raw4 >> 8) & 0xFu,  h1 = (raw4 >> 12) & 0xFu;
                        const uint32_t l2 = (raw4 >> 16) & 0xFu, h2 = (raw4 >> 20) & 0xFu;
                        const uint32_t l3 = (raw4 >> 24) & 0xFu, h3 = (raw4 >> 28) & 0xFu;
                        if (l0 > h0 || l1 > h1 || l2 > h2 || l3 > h3) bad_b = 1u;
                        const float klo0 = (static_cast<float>(l0) - 7.5f) * mg_g;
                        const float khi0 = (static_cast<float>(h0) - 7.5f) * mg_g;
                        const float klo1 = (static_cast<float>(l1) - 7.5f) * mg_g;
                        const float khi1 = (static_cast<float>(h1) - 7.5f) * mg_g;
                        const float klo2 = (static_cast<float>(l2) - 7.5f) * mg_g;
                        const float khi2 = (static_cast<float>(h2) - 7.5f) * mg_g;
                        const float klo3 = (static_cast<float>(l3) - 7.5f) * mg_g;
                        const float khi3 = (static_cast<float>(h3) - 7.5f) * mg_g;
                        const float a0 = fmaxf(fabsf(klo0), fabsf(khi0));
                        const float a1 = fmaxf(fabsf(klo1), fabsf(khi1));
                        const float a2 = fmaxf(fabsf(klo2), fabsf(khi2));
                        const float a3 = fmaxf(fabsf(klo3), fabsf(khi3));
                        const float kn2 = b64_warp_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3))));
                        const float k_norm = isfinite(kn2) ? (sqrtf(kn2) * (1.0f + kRelGuardF32)) : INFINITY;
                        if (__ballot_sync(0xFFFFFFFFu, bad_b != 0u) != 0u || !isfinite(k_norm) || k_norm > max_k_norm) {
                            keep = true;
                        } else {
                            const float k_ne = k_norm * (1.0f + 1.0e-5f);
                            for (int qi = 0; qi < kSubQueries && !keep; ++qi) {
                                if (s_qsub.q_active[qi] == 0u || s_qsub.vis[qi] <= static_cast<uint32_t>(b_tok_lo)) continue;
                                keep = w85_box64_ub_keeps_query(
                                    s_qsub, qi, d0,
                                    klo0, klo1, klo2, klo3,
                                    khi0, khi1, khi2, khi3,
                                    k_norm, k_ne, k_rel_err, k_abs_err, out_rel_err, out_abs_err);
                            }
                        }
                    }
                }
                if (keep && lane == 0) {
                    atomicOr(&s_keep_bits[w_idx], bit);
                }
            }
            __syncthreads();
        }

        const int emit_per_word = 32 / kGrp64;
        constexpr uint32_t kGrpMask = (kGrp64 == 1) ? 1u : ((kGrp64 == 2) ? 3u : 15u);
        for (int w_base = 0; w_base < chunk_words; w_base += 128) {
            const int wi = w_base + tid;
            uint32_t emask = 0u;
            uint32_t pop = 0u;
            if (wi < chunk_words) {
                const uint32_t bits = s_keep_bits[wi];
#pragma unroll
                for (int e = 0; e < emit_per_word; ++e) {
                    if ((bits & (kGrpMask << (e * kGrp64))) != 0u) emask |= (1u << e);
                }
                pop = static_cast<uint32_t>(__popc(emask));
            }
            const uint32_t wincl = b64_warp_prefix_incl_u32(pop, lane);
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
// Kernel 4 (Mode B / Key-Outer): 4096-row slab mask via Box64 exact bounds
// ============================================================================
__global__ __launch_bounds__(128)
void dsa_w85_box64_prefill_slab_mask_kernel(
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

    __shared__ uint32_t   s_any_vis;
    __shared__ uint32_t   s_keep_slab;
    __shared__ W85QSubLds s_qsub;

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
        w85_load_qsub_128(
            s_qsub, d_iq, d_iw_scaled, d_tau, d_vis_limit,
            M, past_len, topk, q_base, eval_format, tid);
        __syncthreads();

        // W112-C: instant 1-ballot early-out when any active query in s_qsub is fail-closed/dense on this slab.
        uint32_t hit = 0u;
        {
            const bool bad_or_dense =
                (lane < kSubQueries) && (s_qsub.q_active[lane] != 0u) &&
                (s_qsub.q_bad[lane] != 0u || s_qsub.q_dense[lane] != 0u) &&
                (s_qsub.vis[lane] > static_cast<uint32_t>(tok_lo));
            if (__ballot_sync(0xFFFFFFFFu, bad_or_dense) != 0u) {
                hit = 1u;
            }
        }
        if (hit == 0u) {
        for (int bl = warp; bl < kChildrenPerSuper && hit == 0u; bl += 4) {
            const int b = blk_lo + bl;
            const Box64Meta8 meta = d_box_meta8[b];
            if (!b64_is_valid_full(meta) || (meta.g_scale_flags[2] & kBoxFlagSinkPin) != 0u) {
                hit = 1u;
                break;
            }
            const float mg_g = b64_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
            const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(
                d_box_minmax + static_cast<size_t>(b) * kHeadDim + d0);
            uint32_t bad_b = (!isfinite(mg_g) || mg_g < 0.0f) ? 1u : 0u;
            const uint32_t l0 = raw4 & 0xFu,         h0 = (raw4 >> 4)  & 0xFu;
            const uint32_t l1 = (raw4 >> 8) & 0xFu,  h1 = (raw4 >> 12) & 0xFu;
            const uint32_t l2 = (raw4 >> 16) & 0xFu, h2 = (raw4 >> 20) & 0xFu;
            const uint32_t l3 = (raw4 >> 24) & 0xFu, h3 = (raw4 >> 28) & 0xFu;
            if (l0 > h0 || l1 > h1 || l2 > h2 || l3 > h3) bad_b = 1u;
            const float klo0 = (static_cast<float>(l0) - 7.5f) * mg_g;
            const float khi0 = (static_cast<float>(h0) - 7.5f) * mg_g;
            const float klo1 = (static_cast<float>(l1) - 7.5f) * mg_g;
            const float khi1 = (static_cast<float>(h1) - 7.5f) * mg_g;
            const float klo2 = (static_cast<float>(l2) - 7.5f) * mg_g;
            const float khi2 = (static_cast<float>(h2) - 7.5f) * mg_g;
            const float klo3 = (static_cast<float>(l3) - 7.5f) * mg_g;
            const float khi3 = (static_cast<float>(h3) - 7.5f) * mg_g;
            const float a0 = fmaxf(fabsf(klo0), fabsf(khi0));
            const float a1 = fmaxf(fabsf(klo1), fabsf(khi1));
            const float a2 = fmaxf(fabsf(klo2), fabsf(khi2));
            const float a3 = fmaxf(fabsf(klo3), fabsf(khi3));
            const float kn2 = b64_warp_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3))));
            const float k_norm = isfinite(kn2) ? (sqrtf(kn2) * (1.0f + kRelGuardF32)) : INFINITY;
            if (__ballot_sync(0xFFFFFFFFu, bad_b != 0u) != 0u || !isfinite(k_norm) || k_norm > max_k_norm) {
                hit = 1u;
                break;
            }
            const float k_ne = k_norm * (1.0f + 1.0e-5f);
            const int b_tok_lo = b * kBlockSize;
            for (int qi = 0; qi < kSubQueries; ++qi) {
                if (s_qsub.q_active[qi] == 0u || s_qsub.vis[qi] <= static_cast<uint32_t>(b_tok_lo)) continue;
                if (w85_box64_ub_keeps_query(
                        s_qsub, qi, d0,
                        klo0, klo1, klo2, klo3,
                        khi0, khi1, khi2, khi3,
                        k_norm, k_ne, k_rel_err, k_abs_err, out_rel_err, out_abs_err)) {
                    hit = 1u;
                    break;
                }
            }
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

int launch_w85_box64_build_bulk(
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
        dsa_w85_box64_build_bulk_kernel,
        dim3(static_cast<unsigned>(num_blocks)),
        dim3(256u),
        0,
        stream,
        d_idx_k_cold, d_idx_k_hot, hot_prefix_end,
        d_box_minmax, d_box_meta8,
        first_block, num_blocks, total_tokens);
    return static_cast<int>(hipGetLastError());
}

int launch_w85_box64_pigeonhole_tau(
    const float* d_iq,
    const float* d_iw_scaled,
    const uint8_t* d_idx_k_cold,
    const uint8_t* d_idx_k_hot,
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
        dsa_w85_box64_pigeonhole_tau_kernel,
        dim3(grid_tiles),
        dim3(256u),
        0,
        stream,
        d_iq, d_iw_scaled, d_idx_k_cold, d_idx_k_hot,
        hot_prefix_end, total_tokens, past_len, d_vis_limit,
        M, topk, eval_format, seed_mode, d_tau_out);
    return static_cast<int>(hipGetLastError());
}

int launch_w85_box64_prefill_tile_screen(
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
    int eval_format,
    int emit_block_size,
    int32_t* d_active_blocks,
    int32_t* d_active_count,
    int32_t* d_overflow_flag,
    int max_active_blocks,
    int row_stride,
    DsaSidPruneView* out_view,
    StreamHandle stream)
{
    if (!d_iq || !d_iw_scaled || !d_box_minmax || !d_box_meta8 ||
        !d_active_blocks || M <= 0 || num_blocks <= 0 ||
        max_active_blocks <= 0 || row_stride < max_active_blocks) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (emit_block_size != 64 && emit_block_size != 128 && emit_block_size != 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int tiles = (M + kTileQueries - 1) / kTileQueries;
    auto dispatch = [&]<int EMIT_BS>() {
        hipLaunchKernelGGL(
            (dsa_w85_box64_prefill_tile_screen_kernel<EMIT_BS>),
            dim3(static_cast<unsigned>(tiles)),
            dim3(128u),
            0,
            stream,
            d_iq, d_iw_scaled, d_box_minmax, d_box_meta8,
            d_tau, d_vis_limit, M, past_len, topk,
            built_blocks, num_blocks, eval_format,
            d_active_blocks, d_active_count, d_overflow_flag,
            max_active_blocks, row_stride);
    };
    if (emit_block_size == 128) dispatch.template operator()<128>();
    else if (emit_block_size == 256) dispatch.template operator()<256>();
    else dispatch.template operator()<64>();

    if (out_view != nullptr) {
        out_view->d_active_blocks   = d_active_blocks;
        out_view->d_active_count    = d_active_count;
        out_view->max_active_blocks = max_active_blocks;
        out_view->row_stride        = row_stride;
        out_view->sid_block_size    = emit_block_size;
    }
    return static_cast<int>(hipGetLastError());
}

int launch_w85_box64_prefill_slab_mask(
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
        dsa_w85_box64_prefill_slab_mask_kernel,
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

} // namespace w85_prefill_box64
} // namespace nemochonk
} // namespace hf

#endif // W85_BOX64_HAS_HIP
