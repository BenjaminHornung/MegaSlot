#include "nemochonk_gdp_wy_shadow.cuh"
#include "nemochonk_gdp_fp64_exp.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hf {
namespace nemochonk {

#if HF_GDP_WY_SHADOW_HAS_GPU

namespace {

// ============================================================================
// Wave32-Safe (width=32, ROCm #6384 safe) Helpers & Core v6 Math
// ============================================================================

__device__ __forceinline__ float wy_sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x)))
                       : (__expf(x) / (1.0f + __expf(x)));
}

__device__ __forceinline__ float wy_silu_safe(float x) noexcept {
    return x * wy_sigmoid_safe(x);
}

__device__ __forceinline__ float wy_softplus_safe(float x) noexcept {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || defined(__HIPCC__)
inline constexpr uint64_t kWyWarpMask = 0xFFFFFFFFULL;
#else
inline constexpr uint32_t kWyWarpMask = 0xFFFFFFFFu;
#endif

__device__ __forceinline__ float wy_warp_allreduce_sum_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kWyWarpMask, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ double wy_shfl_xor_f64(double v, int off) noexcept {
    const int lo = __double2loint(v);
    const int hi = __double2hiint(v);
    const int nlo = __shfl_xor_sync(kWyWarpMask, lo, off, 32);
    const int nhi = __shfl_xor_sync(kWyWarpMask, hi, off, 32);
    return __hiloint2double(nhi, nlo);
}

__device__ __forceinline__ double wy_half_warp_allreduce_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += wy_shfl_xor_f64(v, off);
    }
    return v;
}

__device__ __forceinline__ int wy_read_slot(const int32_t* d_idx) noexcept {
    return (d_idx != nullptr) ? (*d_idx & 1) : 0;
}

// ============================================================================
// Kernel 1: Per-Head Prep + Optional Fused Conv1d+SiLU + FP64 Block-WY Inversion
// Grid: (H_V), Block: 256 (8 Wave32 warps).
// Reads committed slot READ-ONLY; writes conv_shadow (if conv_w != nullptr),
// Kn, Qn, W, U, T_wy_f64, G_cum_f64, alpha_cum_f64, beta_f64.
// Strictly CTA-uniform barriers (LLVM #207883 safe). Zero cooperative launch.
// ============================================================================

template <bool EXACT_EXP_DECAY = false>
__global__ __launch_bounds__(256)
void gdp_wy_shadow_prep_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_slot0,
    float* __restrict__ conv_slot1,
    const int32_t* __restrict__ d_committed_idx,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* __restrict__ Kn_buf,
    float* __restrict__ W_buf,
    float* __restrict__ U_buf,
    float* __restrict__ Qn_buf,
    double* __restrict__ T_wy_f64_buf,
    double* __restrict__ G_cum_f64_buf,
    double* __restrict__ alpha_cum_f64_buf,
    double* __restrict__ beta_f64_buf,
    float* __restrict__ d_cache_kn_f32,
    double* __restrict__ d_cache_g_cum_f64,
    float* __restrict__ d_qkv_raw_hist,
    int M, int max_m, int H_QK, int H_V)
{
    constexpr int DK = kGdpWyShadowDk;          // 128
    constexpr int DV = kGdpWyShadowDv;          // 64
    constexpr int R  = kGdpWyShadowR;           // 3
    constexpr int MAX_M = kGdpWyShadowMaxM;     // 11
    constexpr int MAX_N = kGdpWyShadowMaxRank;  // 33

    const int h = blockIdx.x;
    if (h >= H_V) return;

    const int N_cur = M * R;
    const int N_cap = max_m * R;
    const int h_qk = (h * H_QK) / H_V;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t q_dim = size_t(H_QK) * size_t(DK);
    const size_t k_dim = size_t(H_QK) * size_t(R) * size_t(DK);
    const size_t v_dim = size_t(H_V) * size_t(R) * size_t(DV);
    const size_t C = q_dim + k_dim + v_dim;

    const int src_slot = wy_read_slot(d_committed_idx);
    const int dst_slot = src_slot ^ 1;
    const bool do_conv = (conv_w != nullptr && conv_slot0 != nullptr && conv_slot1 != nullptr &&
                          H_QK == H_V);
    const bool save_raw = (do_conv && d_qkv_raw_hist != nullptr && d_qkv_raw_hist != qkv_in);
    const bool fused_gates = (a_log != nullptr);

    // LDS budget (M<=17, N<=51; T_wy lives in global T_wy_f64_buf to stay <= 48 KiB on gfx1100):
    //   s_a_row[51]  f64    =    408 B (+8 B alignas(16) pad -> 416 B)
    //   s_G[51]      f64    =    408 B (+8 B alignas(16) pad -> 416 B)
    //   s_b[51]      f64    =    408 B (+8 B alignas(16) pad -> 416 B)
    //   s_q[17][128] f32    =  8,704 B
    //   s_k[51][128] f32    = 26,112 B
    //   s_v[51][64]  f32    = 13,056 B
    //   Total               = 49,120 B (47.97 KiB <= 48 KiB)
    __shared__ alignas(16) double s_a_row[MAX_N];
    __shared__ alignas(16) double s_G[MAX_N];
    __shared__ alignas(16) double s_b[MAX_N];
    __shared__ alignas(16) float  s_q[MAX_M][DK];
    __shared__ alignas(16) float  s_k[MAX_N][DK];
    __shared__ alignas(16) float  s_v[MAX_N][DV];

    // 1. Cumulative log-decay G_cum and beta in FP64 (strictly <= 0 -> exp never overflows).
    if (tid == 0) {
        const float a_log_h = fused_gates ? a_log[h] : 0.0f;
        const float dt_bias_h = (fused_gates && dt_bias != nullptr) ? dt_bias[h] : 0.0f;
        double acc = 0.0;
        for (int t = 0; t < M; ++t) {
            float g_t = decay_in[size_t(t) * size_t(H_V) + size_t(h)];
            if (fused_gates) {
                g_t = -gdp_alog_exp_f32<EXACT_EXP_DECAY>(a_log_h) * wy_softplus_safe(g_t + dt_bias_h);
                if (has_lower_bound) g_t = fmaxf(g_t, lower_bound);
                if (decay_shift != 0.0f) g_t = fminf(g_t + decay_shift, 0.0f);
            }
            acc += double(g_t);
            alpha_cum_f64_buf[size_t(h) * size_t(max_m) + size_t(t)] = exp(acc);
#pragma unroll
            for (int u = 0; u < R; ++u) {
                s_G[t * R + u] = acc;
            }
        }
    }
    if (tid < N_cur) {
        const int t = tid / R;
        const int u = tid - t * R;
        float b_val = beta_in[(size_t(t) * size_t(H_V) + size_t(h)) * size_t(R) + size_t(u)];
        if (fused_gates) b_val = wy_sigmoid_safe(b_val);
        s_b[tid] = double(b_val);
    }

    // 2. Conv1d+SiLU (optional fused mode) + L2-normalization of Q/K + V staging.
    if (do_conv) {
        const float* c_src = (src_slot == 0) ? conv_slot0 : conv_slot1;
        float* c_dst = (dst_slot == 0) ? conv_slot0 : conv_slot1;

        // Warps 0..3 handle Q (warp 0) and K[0..2] (warps 1..3), 4 channels per lane (float4).
        if (warp <= R) {
            const int qk_c_base = (warp == 0)
                ? (h * DK + (lane << 2))
                : (int(q_dim) + (h * R + (warp - 1)) * DK + (lane << 2));
            const float4* wp = reinterpret_cast<const float4*>(conv_w + size_t(qk_c_base) * 4ULL);
            const float4 wa = wp[0], wb = wp[1], wc = wp[2], wd = wp[3];
            const float4 w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
            const float4 w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
            const float4 w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
            const float4 w3 = make_float4(wa.w, wb.w, wc.w, wd.w);
            const float4* sp = reinterpret_cast<const float4*>(c_src + size_t(qk_c_base) * 3ULL);
            const float4 sa = sp[0], sb = sp[1], sc = sp[2];
            float4 h0 = make_float4(sa.x, sa.w, sb.z, sc.y);
            float4 h1 = make_float4(sa.y, sb.x, sb.w, sc.z);
            float4 h2 = make_float4(sa.z, sb.y, sc.x, sc.w);

            for (int t = 0; t < M; ++t) {
                const float4 x = *reinterpret_cast<const float4*>(qkv_in + size_t(t) * C + size_t(qk_c_base));
                if (save_raw) {
                    *reinterpret_cast<float4*>(d_qkv_raw_hist + size_t(t) * C + size_t(qk_c_base)) = x;
                }
                const float4 y = make_float4(
                    wy_silu_safe(fmaf(w0.x, h0.x, fmaf(w1.x, h1.x, fmaf(w2.x, h2.x, w3.x * x.x)))),
                    wy_silu_safe(fmaf(w0.y, h0.y, fmaf(w1.y, h1.y, fmaf(w2.y, h2.y, w3.y * x.y)))),
                    wy_silu_safe(fmaf(w0.z, h0.z, fmaf(w1.z, h1.z, fmaf(w2.z, h2.z, w3.z * x.z)))),
                    wy_silu_safe(fmaf(w0.w, h0.w, fmaf(w1.w, h1.w, fmaf(w2.w, h2.w, w3.w * x.w)))));
                h0 = h1; h1 = h2; h2 = x;
                float sq = wy_warp_allreduce_sum_f32(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
                float inv = rsqrtf(sq + kGdpWyShadowNormEps);
                if (warp == 0) inv *= kGdpWyShadowInvSqrtDk;
                float* dst = (warp == 0) ? (&s_q[t][lane << 2]) : (&s_k[t * R + (warp - 1)][lane << 2]);
                *reinterpret_cast<float4*>(dst) = make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
            }
            float4* dp = reinterpret_cast<float4*>(c_dst + size_t(qk_c_base) * 3ULL);
            dp[0] = make_float4(h0.x, h1.x, h2.x, h0.y);
            dp[1] = make_float4(h1.y, h2.y, h0.z, h1.z);
            dp[2] = make_float4(h2.z, h0.w, h1.w, h2.w);
        }

        // Threads 0..R*DV-1 (0..191) handle V channels (1 channel per thread).
        if (tid < R * DV) {
            const int u = tid / DV;
            const int d = tid - u * DV;
            const int vc = int(q_dim + k_dim) + (h * R + u) * DV + d;
            const float4 vw = *reinterpret_cast<const float4*>(conv_w + size_t(vc) * 4ULL);
            const float* vs = c_src + size_t(vc) * 3ULL;
            float vh0 = vs[0], vh1 = vs[1], vh2 = vs[2];
            for (int t = 0; t < M; ++t) {
                const float x = qkv_in[size_t(t) * C + size_t(vc)];
                if (save_raw) d_qkv_raw_hist[size_t(t) * C + size_t(vc)] = x;
                s_v[t * R + u][d] = wy_silu_safe(fmaf(vw.x, vh0, fmaf(vw.y, vh1, fmaf(vw.z, vh2, vw.w * x))));
                vh0 = vh1; vh1 = vh2; vh2 = x;
            }
            float* vd = c_dst + size_t(vc) * 3ULL;
            vd[0] = vh0; vd[1] = vh1; vd[2] = vh2;
        }
    } else {
        const int tot_vecs = M * (1 + R);
        for (int idx = warp; idx < tot_vecs; idx += 8) {
            const int t = idx >> 2;
            const int vec = idx & 3;
            const float* row = qkv_in + size_t(t) * C;
            const float* src = (vec == 0)
                ? (row + size_t(h_qk) * size_t(DK) + (lane << 2))
                : (row + q_dim + (size_t(h_qk) * size_t(R) + size_t(vec - 1)) * size_t(DK) + (lane << 2));
            const float4 v = *reinterpret_cast<const float4*>(src);
            float sq = wy_warp_allreduce_sum_f32(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            float inv = rsqrtf(sq + kGdpWyShadowNormEps);
            if (vec == 0) inv *= kGdpWyShadowInvSqrtDk;
            float* dst = (vec == 0) ? (&s_q[t][lane << 2]) : (&s_k[t * R + (vec - 1)][lane << 2]);
            *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
        const int tot_v = N_cur * DV;
        for (int idx = tid; idx < tot_v; idx += 256) {
            const int i = idx / DV;
            const int d = idx - i * DV;
            const int t = i / R;
            const int u = i - t * R;
            const float* row = qkv_in + size_t(t) * C;
            s_v[i][d] = row[q_dim + k_dim + (size_t(h) * size_t(R) + size_t(u)) * size_t(DV) + size_t(d)];
        }
    }
    __syncthreads();

    // 3. Persist Qn, Kn, G_cum, beta.
    float* Qn_dst = Qn_buf + size_t(h) * size_t(max_m) * size_t(DK);
    float* Kn_dst = Kn_buf + size_t(h) * size_t(N_cap) * size_t(DK);
    float* W_dst  = W_buf  + size_t(h) * size_t(N_cap) * size_t(DK);
    float* U_dst  = U_buf  + size_t(h) * size_t(N_cap) * size_t(DV);
    double* T_dst = T_wy_f64_buf + size_t(h) * size_t(N_cap) * size_t(N_cap);
    double* G_dst = G_cum_f64_buf + size_t(h) * size_t(N_cap);
    double* B_dst = beta_f64_buf + size_t(h) * size_t(N_cap);
    float* c_kn_dst = (d_cache_kn_f32 != nullptr) ? (d_cache_kn_f32 + size_t(h) * size_t(N_cap) * size_t(DK)) : nullptr;
    double* c_g_dst = (d_cache_g_cum_f64 != nullptr) ? (d_cache_g_cum_f64 + size_t(h) * size_t(N_cap)) : nullptr;

    for (int i = tid; i < (M * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(Qn_dst)[i] = reinterpret_cast<const float4*>(&s_q[0][0])[i];
    }
    for (int i = tid; i < (N_cur * DK) / 4; i += 256) {
        const float4 kv = reinterpret_cast<const float4*>(&s_k[0][0])[i];
        reinterpret_cast<float4*>(Kn_dst)[i] = kv;
        if (c_kn_dst != nullptr) reinterpret_cast<float4*>(c_kn_dst)[i] = kv;
    }
    if (tid < N_cur) {
        G_dst[tid] = s_G[tid];
        B_dst[tid] = s_b[tid];
        if (c_g_dst != nullptr) c_g_dst[tid] = s_G[tid];
    }

    // 4. Build unit lower-triangular I + A in FP64 directly in T_dst (stride N_cap).
    const int tot_pairs = N_cur * N_cur;
    for (int idx = tid; idx < tot_pairs; idx += 256) {
        const int i = idx / N_cur;
        const int j = idx - i * N_cur;
        double val = 0.0;
        if (i == j) {
            val = 1.0;
        } else if (i > j) {
            double dot = 0.0;
            const float* ki = &s_k[i][0];
            const float* kj = &s_k[j][0];
#pragma unroll
            for (int d = 0; d < DK; ++d) {
                dot = fma(double(ki[d]), double(kj[d]), dot);
            }
            val = s_b[i] * exp(s_G[i] - s_G[j]) * dot;
        }
        T_dst[size_t(i) * size_t(N_cap) + size_t(j)] = val;
    }
    __syncthreads();

    // 5. Exact in-place unit lower-triangular inversion T = (I + A)^(-1) in FP64 in T_dst.
    //    Strictly CTA-uniform barrier outside threadIdx checks.
    for (int i = 1; i < N_cur; ++i) {
        if (tid < i) s_a_row[tid] = T_dst[size_t(i) * size_t(N_cap) + size_t(tid)];
        __syncthreads();
        if (tid < i) {
            const int j = tid;
            double sum = 0.0;
            for (int k = j; k < i; ++k) {
                sum = fma(s_a_row[k], T_dst[size_t(k) * size_t(N_cap) + size_t(j)], sum);
            }
            T_dst[size_t(i) * size_t(N_cap) + size_t(j)] = -sum;
        }
        __syncthreads();
    }

    // 6. Compute W[i, d] = sum_{j<=i} T[i,j] * beta[j] * exp(G[j]) * Kn[j, d] (FP64 accum -> FP32)
    //    and U[i, d] = sum_{j<=i} T[i,j] * beta[j] * V[j, d] (FP64 accum -> FP32).
    //    Note: s_k is still needed unscaled for dot? No, Kn was already persisted above;
    //    store beta[j] * exp(G[j]) into s_a_row[j] so we don't lose precision scaling s_k in FP32!
    if (tid < N_cur) {
        s_a_row[tid] = s_b[tid] * exp(s_G[tid]);
    }
    __syncthreads();

    for (int idx = tid; idx < N_cur * DK; idx += 256) {
        const int i = idx / DK;
        const int d = idx - i * DK;
        double acc = 0.0;
        for (int j = 0; j <= i; ++j) {
            acc = fma(T_dst[size_t(i) * size_t(N_cap) + size_t(j)] * s_a_row[j], double(s_k[j][d]), acc);
        }
        W_dst[size_t(i) * size_t(DK) + size_t(d)] = float(acc);
    }
    for (int idx = tid; idx < N_cur * DV; idx += 256) {
        const int i = idx / DV;
        const int d = idx - i * DV;
        double acc = 0.0;
        for (int j = 0; j <= i; ++j) {
            acc = fma(T_dst[size_t(i) * size_t(N_cap) + size_t(j)] * s_b[j], double(s_v[j][d]), acc);
        }
        U_dst[size_t(i) * size_t(DV) + size_t(d)] = float(acc);
    }
}

// ============================================================================
// Kernel 2: Fused Verify Apply (Read-Only S_committed -> S_shadow + O_0..O_{M-1})
// Grid: (H_V * 4 = 96 CTAs, saturates all 96 CUs on gfx1100!), Block: 256 (Wave32).
// Computes:
//   - DV[j] = U[j] - W[j] * S_0^T  (in-place into U_dv_buf + optional commit cache)
//   - O[m]  = exp(G[p_m]) * (S_0 * Qn[m]) + sum_{j<=p_m} exp(G[p_m]-G[j])*(Qn[m]^T Kn[j])*DV[j]
//   - S_M   = exp(G_end) * S_0 + sum_{j<N_cur} exp(G_end-G[j]) * DV[j] * Kn[j]^T  -> S_shadow ONLY!
// ============================================================================

__global__ __launch_bounds__(256)
void gdp_wy_shadow_verify_apply_kernel(
    const float* __restrict__ W_buf,
    float* __restrict__ U_dv_buf,
    const float* __restrict__ Kn_buf,
    const float* __restrict__ Qn_buf,
    const double* __restrict__ G_cum_f64_buf,
    float* __restrict__ ssm_slot0,
    float* __restrict__ ssm_slot1,
    const int32_t* __restrict__ d_committed_idx,
    float* __restrict__ out_f32,
    float* __restrict__ d_cache_dv_f32,
    int M, int max_m, int H_V)
{
    constexpr int DK = kGdpWyShadowDk;          // 128
    constexpr int DV = kGdpWyShadowDv;          // 64
    constexpr int R  = kGdpWyShadowR;           // 3
    constexpr int MAX_M = kGdpWyShadowMaxM;     // 11
    constexpr int MAX_N = kGdpWyShadowMaxRank;  // 33
    constexpr int ROWS_PER_CTA = 16;            // DV_SPLITS = 4

    const int h = blockIdx.x >> 2;
    const int s = blockIdx.x & 3;
    if (h >= H_V) return;

    const int i_base = s * ROWS_PER_CTA;
    const int tid = threadIdx.x;
    const int row_local = tid >> 4; // 0..15
    const int ln = tid & 15;        // 0..15
    const int c0 = ln << 3;         // 0..120 (8 DK elements per thread)
    const int dv_row = i_base + row_local;
    const int N_cur = M * R;
    const int N_cap = max_m * R;

    const int src_slot = wy_read_slot(d_committed_idx);
    const int dst_slot = src_slot ^ 1;
    const float* S0_base = (src_slot == 0) ? ssm_slot0 : ssm_slot1;
    float* SM_base = (dst_slot == 0) ? ssm_slot0 : ssm_slot1;
    const size_t elem_off = (size_t(h) * size_t(DV) + size_t(dv_row)) * size_t(DK) + size_t(c0);

    // Load S_committed READ-ONLY into registers (never mutates S0_base!).
    const float4 s0 = *reinterpret_cast<const float4*>(S0_base + elem_off);
    const float4 s1 = *reinterpret_cast<const float4*>(S0_base + elem_off + 4);

    const float* W_ptr  = W_buf + size_t(h) * size_t(N_cap) * size_t(DK);
    float* U_ptr        = U_dv_buf + size_t(h) * size_t(N_cap) * size_t(DV);
    const float* Kn_ptr = Kn_buf + size_t(h) * size_t(N_cap) * size_t(DK);
    const float* Qn_ptr = Qn_buf + size_t(h) * size_t(max_m) * size_t(DK);
    const double* G_ptr = G_cum_f64_buf + size_t(h) * size_t(N_cap);
    float* c_dv_ptr = (d_cache_dv_f32 != nullptr) ? (d_cache_dv_f32 + size_t(h) * size_t(N_cap) * size_t(DV)) : nullptr;

    // LDS: s_wk (16,896 B) + s_q (5,632 B) + s_dv (2,112 B) + s_G (264 B) + s_attn (1,452 B) = 26,356 B (25.7 KiB)
    __shared__ alignas(16) float  s_wk[MAX_N][DK];
    __shared__ alignas(16) float  s_q[MAX_M][DK];
    __shared__ alignas(16) float  s_dv[MAX_N][ROWS_PER_CTA];
    __shared__ alignas(16) double s_G[MAX_N];
    __shared__ alignas(16) float  s_attn[MAX_M][MAX_N];

    for (int i = tid; i < (N_cur * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_wk[0][0])[i] = reinterpret_cast<const float4*>(W_ptr)[i];
    }
    for (int i = tid; i < (M * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_q[0][0])[i] = reinterpret_cast<const float4*>(Qn_ptr)[i];
    }
    if (tid < N_cur) s_G[tid] = G_ptr[tid];
    __syncthreads();

    // 1. DV[j, dv_row] = U[j, dv_row] - dot_f64(W[j], S_0[dv_row]).
    for (int j = 0; j < N_cur; ++j) {
        const float4 wa = *reinterpret_cast<const float4*>(&s_wk[j][c0]);
        const float4 wb = *reinterpret_cast<const float4*>(&s_wk[j][c0 + 4]);
        double ws = fma(double(s0.x), double(wa.x),
                    fma(double(s0.y), double(wa.y),
                    fma(double(s0.z), double(wa.z), double(s0.w) * double(wa.w))))
                  + fma(double(s1.x), double(wb.x),
                    fma(double(s1.y), double(wb.y),
                    fma(double(s1.z), double(wb.z), double(s1.w) * double(wb.w))));
        ws = wy_half_warp_allreduce_sum_f64(ws);
        if (ln == 0) {
            const float dv_val = float(double(U_ptr[size_t(j) * size_t(DV) + size_t(dv_row)]) - ws);
            s_dv[j][row_local] = dv_val;
            U_ptr[size_t(j) * size_t(DV) + size_t(dv_row)] = dv_val;
            if (c_dv_ptr != nullptr) c_dv_ptr[size_t(j) * size_t(DV) + size_t(dv_row)] = dv_val;
        }
    }
    __syncthreads();

    // 2. Reuse s_wk to load Kn[0..N_cur-1, 0..DK-1].
    for (int i = tid; i < (N_cur * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_wk[0][0])[i] = reinterpret_cast<const float4*>(Kn_ptr)[i];
    }
    __syncthreads();

    // 3. Precompute causal intra-block attention weights exp(G[p_m] - G[j]) * dot_f64(Q_m, K_j).
    const int tot_att = M * N_cur;
    for (int idx = tid; idx < tot_att; idx += 256) {
        const int m = idx / N_cur;
        const int j = idx - m * N_cur;
        const int p_m = m * R + (R - 1);
        float a = 0.0f;
        if (j <= p_m) {
            double dot = 0.0;
            const float* qm = &s_q[m][0];
            const float* kj = &s_wk[j][0];
#pragma unroll
            for (int d = 0; d < DK; ++d) {
                dot = fma(double(qm[d]), double(kj[d]), dot);
            }
            a = float(exp(s_G[p_m] - s_G[j]) * dot);
        }
        s_attn[m][j] = a;
    }
    __syncthreads();

    // 4. Compute O[m, dv_row] = exp(G[p_m]) * dot_f64(S_0, Q_m) + sum_{j<=p_m} s_attn[m,j] * DV[j, dv_row].
    for (int m = 0; m < M; ++m) {
        const int p_m = m * R + (R - 1);
        const float4 qa = *reinterpret_cast<const float4*>(&s_q[m][c0]);
        const float4 qb = *reinterpret_cast<const float4*>(&s_q[m][c0 + 4]);
        double op = fma(double(s0.x), double(qa.x),
                    fma(double(s0.y), double(qa.y),
                    fma(double(s0.z), double(qa.z), double(s0.w) * double(qa.w))))
                  + fma(double(s1.x), double(qb.x),
                    fma(double(s1.y), double(qb.y),
                    fma(double(s1.z), double(qb.z), double(s1.w) * double(qb.w))));
        op = wy_half_warp_allreduce_sum_f64(op);
        if (ln == 0) {
            double o_val = exp(s_G[p_m]) * op;
            for (int j = 0; j <= p_m; ++j) {
                o_val = fma(double(s_attn[m][j]), double(s_dv[j][row_local]), o_val);
            }
            out_f32[(size_t(m) * size_t(H_V) + size_t(h)) * size_t(DV) + size_t(dv_row)] = float(o_val);
        }
    }

    // 5. Write S_M = exp(G_end) * S_0 + sum_{j<N_cur} exp(G_end - G_j) * DV[j] * Kn[j] to S_shadow!
    const double g_end = s_G[N_cur - 1];
    const double eg_end = exp(g_end);
    double d0x = eg_end * double(s0.x);
    double d0y = eg_end * double(s0.y);
    double d0z = eg_end * double(s0.z);
    double d0w = eg_end * double(s0.w);
    double d1x = eg_end * double(s1.x);
    double d1y = eg_end * double(s1.y);
    double d1z = eg_end * double(s1.z);
    double d1w = eg_end * double(s1.w);
    for (int j = 0; j < N_cur; ++j) {
        const double dv_dec = double(s_dv[j][row_local]) * exp(g_end - s_G[j]);
        const float4 ka = *reinterpret_cast<const float4*>(&s_wk[j][c0]);
        const float4 kb = *reinterpret_cast<const float4*>(&s_wk[j][c0 + 4]);
        d0x = fma(dv_dec, double(ka.x), d0x);
        d0y = fma(dv_dec, double(ka.y), d0y);
        d0z = fma(dv_dec, double(ka.z), d0z);
        d0w = fma(dv_dec, double(ka.w), d0w);
        d1x = fma(dv_dec, double(kb.x), d1x);
        d1y = fma(dv_dec, double(kb.y), d1y);
        d1z = fma(dv_dec, double(kb.z), d1z);
        d1w = fma(dv_dec, double(kb.w), d1w);
    }
    *reinterpret_cast<float4*>(SM_base + elem_off)     = make_float4(float(d0x), float(d0y), float(d0z), float(d0w));
    *reinterpret_cast<float4*>(SM_base + elem_off + 4) = make_float4(float(d1x), float(d1y), float(d1z), float(d1w));
}

// ============================================================================
// Kernel 3: 1-Pass Exact Prefix-3a SSM Commit (Partial Acceptance 1 <= a < M)
// Grid: (H_V * 4 = 96), Block: 256 (Wave32).
// CTA-uniform early exit: 0 writes when a <= 0 (bit-exact NO-OP) or a >= M (0-byte swap).
// Reads S_committed (src_slot) READ-ONLY, writes S_a to S_shadow (dst_slot = src_slot ^ 1).
// ============================================================================

__global__ __launch_bounds__(256)
void gdp_wy_shadow_commit_prefix_kernel(
    const float* __restrict__ Kn_buf,
    const float* __restrict__ DV_buf,
    const double* __restrict__ G_cum_f64_buf,
    float* __restrict__ ssm_slot0,
    float* __restrict__ ssm_slot1,
    const int32_t* __restrict__ d_base_slot_idx,
    const int32_t* __restrict__ d_accept_count,
    int M, int max_m, int H_V)
{
    constexpr int DK = kGdpWyShadowDk;          // 128
    constexpr int DV = kGdpWyShadowDv;          // 64
    constexpr int R  = kGdpWyShadowR;           // 3
    constexpr int MAX_N = kGdpWyShadowMaxRank;  // 33
    constexpr int ROWS_PER_CTA = 16;

    const int a = (d_accept_count != nullptr) ? (*d_accept_count) : 0;
    if (a <= 0 || a >= M) return; // CTA-uniform early exit!

    const int h = blockIdx.x >> 2;
    const int s = blockIdx.x & 3;
    if (h >= H_V) return;

    const int n_a = a * R;
    const int N_cap = max_m * R;
    const int i_base = s * ROWS_PER_CTA;
    const int tid = threadIdx.x;
    const int row_local = tid >> 4;
    const int ln = tid & 15;
    const int c0 = ln << 3;
    const int dv_row = i_base + row_local;

    const int src_slot = wy_read_slot(d_base_slot_idx);
    const int dst_slot = src_slot ^ 1;
    const float* S0_base = (src_slot == 0) ? ssm_slot0 : ssm_slot1;
    float* Sa_base = (dst_slot == 0) ? ssm_slot0 : ssm_slot1;
    const size_t elem_off = (size_t(h) * size_t(DV) + size_t(dv_row)) * size_t(DK) + size_t(c0);

    const float* Kn_ptr = Kn_buf + size_t(h) * size_t(N_cap) * size_t(DK);
    const float* DV_ptr = DV_buf + size_t(h) * size_t(N_cap) * size_t(DV);
    const double* G_ptr = G_cum_f64_buf + size_t(h) * size_t(N_cap);

    __shared__ alignas(16) float  s_kn[MAX_N][DK];           // 16,896 B
    __shared__ alignas(16) float  s_dv[MAX_N][ROWS_PER_CTA]; //  2,112 B
    __shared__ alignas(16) double s_dec[MAX_N];              //    264 B (total = 19,272 B = 18.8 KiB)

    for (int i = tid; i < (n_a * DK) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_kn[0][0])[i] = reinterpret_cast<const float4*>(Kn_ptr)[i];
    }
    for (int i = tid; i < n_a * ROWS_PER_CTA; i += 256) {
        const int j = i >> 4;
        const int rr = i & 15;
        s_dv[j][rr] = DV_ptr[size_t(j) * size_t(DV) + size_t(i_base + rr)];
    }
    if (tid < n_a) {
        s_dec[tid] = exp(G_ptr[n_a - 1] - G_ptr[tid]);
    }
    __syncthreads();

    const float4 s0 = *reinterpret_cast<const float4*>(S0_base + elem_off);
    const float4 s1 = *reinterpret_cast<const float4*>(S0_base + elem_off + 4);
    const double eg_end = exp(G_ptr[n_a - 1]);
    double d0x = eg_end * double(s0.x);
    double d0y = eg_end * double(s0.y);
    double d0z = eg_end * double(s0.z);
    double d0w = eg_end * double(s0.w);
    double d1x = eg_end * double(s1.x);
    double d1y = eg_end * double(s1.y);
    double d1z = eg_end * double(s1.z);
    double d1w = eg_end * double(s1.w);
    for (int j = 0; j < n_a; ++j) {
        const double dv_dec = double(s_dv[j][row_local]) * s_dec[j];
        const float4 ka = *reinterpret_cast<const float4*>(&s_kn[j][c0]);
        const float4 kb = *reinterpret_cast<const float4*>(&s_kn[j][c0 + 4]);
        d0x = fma(dv_dec, double(ka.x), d0x);
        d0y = fma(dv_dec, double(ka.y), d0y);
        d0z = fma(dv_dec, double(ka.z), d0z);
        d0w = fma(dv_dec, double(ka.w), d0w);
        d1x = fma(dv_dec, double(kb.x), d1x);
        d1y = fma(dv_dec, double(kb.y), d1y);
        d1z = fma(dv_dec, double(kb.z), d1z);
        d1w = fma(dv_dec, double(kb.w), d1w);
    }
    *reinterpret_cast<float4*>(Sa_base + elem_off)     = make_float4(float(d0x), float(d0y), float(d0z), float(d0w));
    *reinterpret_cast<float4*>(Sa_base + elem_off + 4) = make_float4(float(d1x), float(d1y), float(d1z), float(d1w));
}

// ============================================================================
// Kernel 4: Exact Conv1d Ring Window Shift Commit (Partial Acceptance 1 <= a < M)
// Grid: (ceil(C / 256)), Block: 256 (Wave32).
// ============================================================================

__global__ __launch_bounds__(256)
void gdp_wy_shadow_commit_conv_kernel(
    float* __restrict__ conv_slot0,
    float* __restrict__ conv_slot1,
    const float* __restrict__ qkv_raw_hist,
    const int32_t* __restrict__ d_base_slot_idx,
    const int32_t* __restrict__ d_accept_count,
    int M, int C, int conv_state_len)
{
    const int a = (d_accept_count != nullptr) ? (*d_accept_count) : 0;
    if (a <= 0 || a >= M) return;

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const int src_slot = wy_read_slot(d_base_slot_idx);
    const int dst_slot = src_slot ^ 1;
    const float* c_src = (src_slot == 0) ? conv_slot0 : conv_slot1;
    float* c_dst = (dst_slot == 0) ? conv_slot0 : conv_slot1;
    for (int t = 0; t < conv_state_len; ++t) {
        const int idx = a + t;
        c_dst[size_t(c) * size_t(conv_state_len) + size_t(t)] =
            (idx < conv_state_len)
                ? c_src[size_t(c) * size_t(conv_state_len) + size_t(idx)]
                : qkv_raw_hist[size_t(idx - conv_state_len) * size_t(C) + size_t(c)];
    }
}

// ============================================================================
// Kernel 5: O(1) Ping-Pong Committed Slot Pointer Flip (HIP-Graph-Safe)
// Grid: 1, Block: 32 (single Wave32).
// ============================================================================

__global__ __launch_bounds__(32)
void gdp_wy_shadow_flip_slot_kernel(
    const int32_t* __restrict__ d_base_slot_idx,
    const int32_t* __restrict__ d_accept_count,
    int32_t* __restrict__ d_committed_idx,
    int force_flip)
{
    if (threadIdx.x == 0 && d_committed_idx != nullptr) {
        const int base = (d_base_slot_idx != nullptr) ? (*d_base_slot_idx & 1) : 0;
        const bool do_flip = (force_flip > 0) ||
                             ((force_flip < 0) && (d_accept_count != nullptr) && (*d_accept_count > 0));
        *d_committed_idx = do_flip ? (base ^ 1) : base;
    }
}

// ============================================================================
// Kernel 6: In-Graph Device-Side Shadow WY Scalar Setup & Hidden Copy (Opt 2C)
// Grid: 1, Block: 256 (Wave32).
// Reads base = (*d_committed_idx & 1), computes exact n_acc in [0..K] on device:
//   - d_accepted_flags != nullptr (sampled T > 0 path, W19-5): n_acc = number of
//     contiguous `accepted != 0` flag bytes starting at row 0 (draft rows 0..K-1) with
//     flag[row] = d_accepted_flags[row * accepted_stride_bytes] (the low byte of the
//     int32 GpuSampleRowOut::accepted on little-endian GPUs: zero header coupling).
//   - else greedy: n_acc from the (d_argmax, d_toks) prefix match (unchanged).
// Commits a = n_acc + 1 into *d_accept_count, writes *d_old_idx = base, optionally syncs
// *d_gdp_ring_slot = base ^ 1, and copies d_verify_hiddens[n_acc] -> d_last_trunk_hidden
// (float4 vectorized).
// Does NOT modify d_committed_idx yet; layer commit kernels read d_old_idx and
// d_accept_count, then gdp_wy_shadow_flip_slot_kernel flips d_committed_idx = base ^ 1.
// The caller must order the sampler that writes d_accepted_flags BEFORE this kernel
// (same stream / earlier graph node), otherwise stale flags would be counted.
// ============================================================================

__global__ __launch_bounds__(256)
void nemochonk_verify_commit_wy_scalars_kernel(
    const int32_t* __restrict__ d_committed_idx,
    int32_t* __restrict__ d_old_idx,
    int32_t* __restrict__ d_accept_count,
    int32_t* __restrict__ d_gdp_ring_slot,
    const int32_t* __restrict__ d_argmax,
    const int32_t* __restrict__ d_toks,
    const float* __restrict__ d_verify_hiddens,
    float* __restrict__ d_last_trunk_hidden,
    int K,
    int H,
    const uint8_t* __restrict__ d_accepted_flags,
    int accepted_stride_bytes)
{
    __shared__ int s_n_acc;
    // Sampled path: the <= K flag bytes are independent loads, so the whole block
    // prefetches them into LDS (one memory round trip instead of a dependent K-long
    // scalar chain on thread 0) before thread 0 counts the contiguous prefix.
    __shared__ uint8_t s_flags[kGdpWyShadowMaxK];
    const bool use_flags = (d_accepted_flags != nullptr && accepted_stride_bytes > 0);
    int k_flags = 0;
    if (use_flags) {
        k_flags = (K <= 0) ? 0 : ((K < kGdpWyShadowMaxK) ? K : kGdpWyShadowMaxK);
        if (threadIdx.x < static_cast<uint32_t>(k_flags)) {
            s_flags[threadIdx.x] =
                d_accepted_flags[size_t(threadIdx.x) * size_t(accepted_stride_bytes)];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int base = (d_committed_idx != nullptr) ? (*d_committed_idx & 1) : 0;
        int n_acc = 0;
        int a = 1;
        if (use_flags) {
            while (n_acc < k_flags && s_flags[n_acc] != 0u) {
                ++n_acc;
            }
            a = n_acc + 1;
        } else if (d_argmax != nullptr && d_toks != nullptr) {
            while (n_acc < K && d_argmax[n_acc] == d_toks[1 + n_acc]) {
                ++n_acc;
            }
            a = n_acc + 1;
        } else if (d_accept_count != nullptr) {
            a = *d_accept_count;
            n_acc = (a > 0) ? (a - 1) : 0;
            if (n_acc > K) n_acc = K;
        }
        s_n_acc = n_acc;
        if (d_old_idx != nullptr) {
            *d_old_idx = base;
        }
        if (d_accept_count != nullptr) {
            *d_accept_count = a;
        }
        if (d_gdp_ring_slot != nullptr && d_gdp_ring_slot != d_committed_idx) {
            *d_gdp_ring_slot = (a > 0) ? (base ^ 1) : base;
        }
    }
    __syncthreads();
    if (d_verify_hiddens != nullptr && d_last_trunk_hidden != nullptr && H > 0) {
        const float* src = d_verify_hiddens + size_t(s_n_acc) * size_t(H);
        if (((H & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d_last_trunk_hidden) & 15u) == 0u)) {
            const float4* s4 = reinterpret_cast<const float4*>(src);
            float4* d4 = reinterpret_cast<float4*>(d_last_trunk_hidden);
            const int H4 = H >> 2;
            for (int i = threadIdx.x; i < H4; i += 256) {
                d4[i] = s4[i];
            }
        } else {
            for (int i = threadIdx.x; i < H; i += 256) {
                d_last_trunk_hidden[i] = src[i];
            }
        }
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

bool launch_gdp_wy_shadow_verify_layer(
    const GdpWyShadowLayerArgs& args,
    GdpWyShadowStream_t stream) noexcept
{
    if (args.M <= 0 || args.M > args.max_m || args.max_m > kGdpWyShadowMaxM) return false;
    if (args.H_QK <= 0 || args.H_V <= 0 || args.DK != kGdpWyShadowDk ||
        args.DV != kGdpWyShadowDv || args.R != kGdpWyShadowR) return false;
    if (args.ssm_slot0 == nullptr || args.ssm_slot1 == nullptr ||
        args.ssm_slot0 == args.ssm_slot1 ||
        args.qkv_in == nullptr || args.decay_in == nullptr ||
        args.beta_in == nullptr || args.out_f32 == nullptr ||
        args.d_layer_wy == nullptr) return false;

    const GdpWyShadowLayerLayout lay =
        compute_gdp_wy_shadow_layer_layout(args.max_m, args.H_V, args.DK, args.DV, args.R);
    if (args.layer_wy_bytes < lay.total_bytes) return false;

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(args.ssm_slot0) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(args.ssm_slot1) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(args.qkv_in) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(args.d_layer_wy) & 15u) == 0u);
    if (!aligned16) return false;

    const bool use_conv = (args.conv_w != nullptr);
    if (use_conv) {
        if (args.conv_k != kGdpWyShadowConvK || args.H_QK != args.H_V ||
            args.conv_slot0 == nullptr || args.conv_slot1 == nullptr ||
            args.conv_slot0 == args.conv_slot1) return false;
        if (((reinterpret_cast<uintptr_t>(args.conv_w) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(args.conv_slot0) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(args.conv_slot1) & 15u) != 0u)) return false;
    }

    uint8_t* p = static_cast<uint8_t*>(args.d_layer_wy);
    float* Kn_buf       = reinterpret_cast<float*>(p + lay.off_kn_f32);
    float* W_buf        = reinterpret_cast<float*>(p + lay.off_w_f32);
    float* U_dv_buf     = reinterpret_cast<float*>(p + lay.off_u_dv_f32);
    float* Qn_buf       = reinterpret_cast<float*>(p + lay.off_qn_f32);
    double* T_wy_buf    = reinterpret_cast<double*>(p + lay.off_t_wy_f64);
    double* G_cum_buf   = reinterpret_cast<double*>(p + lay.off_g_cum_f64);
    double* alpha_buf   = reinterpret_cast<double*>(p + lay.off_alpha_cum_f64);
    double* beta_buf    = reinterpret_cast<double*>(p + lay.off_beta_f64);

    if (gdp_fp64_exp_decay_enabled()) {
        gdp_wy_shadow_prep_kernel<true><<<static_cast<unsigned int>(args.H_V), 256, 0, stream>>>(
            args.qkv_in, args.conv_w,
            args.conv_slot0, args.conv_slot1,
            args.d_committed_idx,
            args.decay_in, args.beta_in, args.a_log, args.dt_bias,
            args.has_lower_bound ? 1 : 0, args.lower_bound, args.decay_shift,
            Kn_buf, W_buf, U_dv_buf, Qn_buf,
            T_wy_buf, G_cum_buf, alpha_buf, beta_buf,
            args.d_cache_kn_f32, args.d_cache_g_cum_f64, args.d_qkv_raw_hist,
            args.M, args.max_m, args.H_QK, args.H_V);
    } else {
        gdp_wy_shadow_prep_kernel<false><<<static_cast<unsigned int>(args.H_V), 256, 0, stream>>>(
            args.qkv_in, args.conv_w,
            args.conv_slot0, args.conv_slot1,
            args.d_committed_idx,
            args.decay_in, args.beta_in, args.a_log, args.dt_bias,
            args.has_lower_bound ? 1 : 0, args.lower_bound, args.decay_shift,
            Kn_buf, W_buf, U_dv_buf, Qn_buf,
            T_wy_buf, G_cum_buf, alpha_buf, beta_buf,
            args.d_cache_kn_f32, args.d_cache_g_cum_f64, args.d_qkv_raw_hist,
            args.M, args.max_m, args.H_QK, args.H_V);
    }

    gdp_wy_shadow_verify_apply_kernel<<<static_cast<unsigned int>(args.H_V * 4), 256, 0, stream>>>(
        W_buf, U_dv_buf, Kn_buf, Qn_buf, G_cum_buf,
        args.ssm_slot0, args.ssm_slot1,
        args.d_committed_idx, args.out_f32, args.d_cache_dv_f32,
        args.M, args.max_m, args.H_V);
    return true;
}

bool launch_gdp_wy_shadow_commit_layer(
    const GdpWyShadowCommitArgs& args,
    GdpWyShadowStream_t stream) noexcept
{
    if (args.M <= 0 || args.M > args.max_m || args.max_m > kGdpWyShadowMaxM) return false;
    if (args.H_V <= 0 || args.DK != kGdpWyShadowDk || args.DV != kGdpWyShadowDv || args.R != kGdpWyShadowR) return false;
    if (args.ssm_slot0 == nullptr || args.ssm_slot1 == nullptr ||
        args.ssm_slot0 == args.ssm_slot1 ||
        args.d_cache_kn_f32 == nullptr || args.d_cache_dv_f32 == nullptr ||
        args.d_cache_g_cum_f64 == nullptr || args.d_accept_count == nullptr) return false;

    gdp_wy_shadow_commit_prefix_kernel<<<static_cast<unsigned int>(args.H_V * 4), 256, 0, stream>>>(
        args.d_cache_kn_f32, args.d_cache_dv_f32, args.d_cache_g_cum_f64,
        args.ssm_slot0, args.ssm_slot1,
        args.d_base_slot_idx, args.d_accept_count,
        args.M, args.max_m, args.H_V);

    if (args.conv_slot0 != nullptr && args.conv_slot1 != nullptr &&
        args.conv_slot0 != args.conv_slot1 && args.d_qkv_raw_hist != nullptr &&
        args.conv_k > 1 && args.C > 0) {
        const unsigned int blocks = static_cast<unsigned int>((args.C + 255) / 256);
        gdp_wy_shadow_commit_conv_kernel<<<blocks, 256, 0, stream>>>(
            args.conv_slot0, args.conv_slot1,
            args.d_qkv_raw_hist, args.d_base_slot_idx, args.d_accept_count,
            args.M, args.C, args.conv_k - 1);
    }
    return true;
}

bool launch_gdp_wy_shadow_commit_layer_host_a(
    const GdpWyShadowCommitArgs& args,
    int accept_count,
    int32_t* d_committed_idx,
    GdpWyShadowStream_t stream) noexcept
{
    if (accept_count <= 0) {
        return true; // Exact NO-OP: 0 launches, 0 bytes written!
    }
    if (accept_count >= args.M) {
        if (d_committed_idx != nullptr) {
            gdp_wy_shadow_flip_slot_kernel<<<1, 32, 0, stream>>>(
                args.d_base_slot_idx, args.d_accept_count, d_committed_idx, /*force_flip=*/1);
        }
        return true; // O(1) pointer swap: 0 state bytes copied!
    }
    if (!launch_gdp_wy_shadow_commit_layer(args, stream)) return false;
    if (d_committed_idx != nullptr) {
        gdp_wy_shadow_flip_slot_kernel<<<1, 32, 0, stream>>>(
            args.d_base_slot_idx, args.d_accept_count, d_committed_idx, /*force_flip=*/1);
    }
    return true;
}

bool launch_gdp_wy_shadow_commit_ingraph(
    const GdpWyShadowInGraphCommitArgs& args,
    GdpWyShadowStream_t stream) noexcept
{
    if (args.M <= 0 || args.M > args.max_m || args.max_m > kGdpWyShadowMaxM) return false;
    if (args.K < 0 || args.K > args.M - 1) return false;
    if (args.num_layers < 0) return false;
    if (args.d_committed_idx == nullptr || args.d_old_idx == nullptr ||
        args.d_accept_count == nullptr) return false;
    if (args.num_layers > 0) {
        if (args.H_V <= 0 || args.DK != kGdpWyShadowDk ||
            args.DV != kGdpWyShadowDv || args.R != kGdpWyShadowR) return false;
        if (args.ssm_slot0 == nullptr || args.ssm_slot1 == nullptr ||
            args.ssm_slot0 == args.ssm_slot1 ||
            args.d_commit_cache_base == nullptr || args.commit_layer_bytes == 0 ||
            args.ssm_layer_elems == 0) return false;
    }
    // Sampled path must be well-formed: a flag pointer without a positive stride would
    // otherwise silently count the wrong (greedy) prefix -> fail closed, nothing launched.
    if (args.d_accepted_flags != nullptr && args.accepted_stride_bytes <= 0) return false;

    // 1. Capture base slot, compute n_acc and a = n_acc + 1 on-device, and copy trunk hidden.
    nemochonk_verify_commit_wy_scalars_kernel<<<1, 256, 0, stream>>>(
        args.d_committed_idx,
        args.d_old_idx,
        args.d_accept_count,
        args.d_gdp_ring_slot,
        args.d_argmax,
        args.d_toks,
        args.d_verify_hiddens,
        args.d_last_trunk_hidden,
        args.K,
        args.H,
        args.d_accepted_flags,
        args.accepted_stride_bytes);

    // 2. Device-side prefix-3a commit for all GDP layers (kernels early-exit with 0 writes when a == M).
    const bool do_conv =
        (args.conv_slot0 != nullptr && args.conv_slot1 != nullptr &&
         args.conv_slot0 != args.conv_slot1 && args.d_qkv_raw_hist_base != nullptr &&
         args.conv_k > 1 && args.C > 0 && args.conv_layer_elems > 0);
    const unsigned int conv_blocks = do_conv
        ? static_cast<unsigned int>((args.C + 255) / 256)
        : 0u;

    for (int g = 0; g < args.num_layers; ++g) {
        float* ssm_s0 = args.ssm_slot0 + size_t(g) * args.ssm_layer_elems;
        float* ssm_s1 = args.ssm_slot1 + size_t(g) * args.ssm_layer_elems;
        const uint8_t* cc_base = args.d_commit_cache_base + size_t(g) * args.commit_layer_bytes;
        const float* d_kn = reinterpret_cast<const float*>(cc_base + args.off_kn_f32);
        const float* d_dv = reinterpret_cast<const float*>(cc_base + args.off_dv_f32);
        const double* d_g = reinterpret_cast<const double*>(cc_base + args.off_g_cum_f64);

        gdp_wy_shadow_commit_prefix_kernel<<<static_cast<unsigned int>(args.H_V * 4), 256, 0, stream>>>(
            d_kn, d_dv, d_g,
            ssm_s0, ssm_s1,
            args.d_old_idx, args.d_accept_count,
            args.M, args.max_m, args.H_V);

        if (do_conv) {
            float* conv_s0 = args.conv_slot0 + size_t(g) * args.conv_layer_elems;
            float* conv_s1 = args.conv_slot1 + size_t(g) * args.conv_layer_elems;
            const float* d_raw = args.d_qkv_raw_hist_base + size_t(g) * args.qkv_raw_stride_elems;
            gdp_wy_shadow_commit_conv_kernel<<<conv_blocks, 256, 0, stream>>>(
                conv_s0, conv_s1,
                d_raw, args.d_old_idx, args.d_accept_count,
                args.M, args.C, args.conv_k - 1);
        }
    }

    // 3. Flip committed slot via base ^ 1 (never (base + n_acc) % 2!).
    gdp_wy_shadow_flip_slot_kernel<<<1, 32, 0, stream>>>(
        args.d_old_idx, args.d_accept_count, args.d_committed_idx, /*force_flip=*/-1);
    return true;
}

void launch_gdp_wy_shadow_flip_slot(
    const int32_t* d_base_slot_idx,
    const int32_t* d_accept_count,
    int32_t* d_committed_idx,
    GdpWyShadowStream_t stream) noexcept
{
    if (d_committed_idx == nullptr) return;
    gdp_wy_shadow_flip_slot_kernel<<<1, 32, 0, stream>>>(
        d_base_slot_idx, d_accept_count, d_committed_idx, /*force_flip=*/-1);
}

#endif // HF_GDP_WY_SHADOW_HAS_GPU

} // namespace nemochonk
} // namespace hf
