// ============================================================================
// WAVE-147-B: Standalone gfx1100 Wave32 HIP Kernel TU
//   1. w147b_gdp_hybrid_verlet_slow79_kernel  (V22-A Hybrid Symplectic
//      Stormer-Verlet Slow-79 + Dissipative Fast-689, 0 B extra VRAM)
//   2. w147b_moe_entropy_dynk_topk_kernel     (H161A Entropy-Gated Dynamic-K
//      K in {6, 8, 10} MoE Router TopK, E=512, M in [1..16], single launch)
//
// Targets gfx1100 with STRICTLY 0 VGPR spills, 0 SGPR spills, 0 B private seg.
// Pure additive standalone TU — ZERO overlap with nemochonk_kernels.cu or
// nemochonk_engine.cu. All flags default "0" in settings_registry.hpp.
// ============================================================================

#include "nemochonk_w147_b_verlet_and_dynk_router.hpp"

#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w147b {

namespace {

__device__ __forceinline__ float w147b_wave32_sum_f32(float v) noexcept {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float w147b_wave32_max_f32(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int w147b_wave32_or_i32(int v) noexcept {
    v |= __shfl_xor(v, 16, 32);
    v |= __shfl_xor(v, 8, 32);
    v |= __shfl_xor(v, 4, 32);
    v |= __shfl_xor(v, 2, 32);
    v |= __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float w147b_grad_v_i(
    const float* __restrict__ q,
    int i,
    int pair_dim,
    const float* __restrict__ omega_sq,
    float omega_sq_default,
    float kappa,
    float lambda) noexcept
{
    const float qi = q[i];
    const float w2 = omega_sq ? omega_sq[i] : omega_sq_default;
    float g = w2 * qi + lambda * qi * qi * qi;
    if (i > 0)            g += kappa * (qi - q[i - 1]);
    if (i + 1 < pair_dim) g += kappa * (qi - q[i + 1]);
    return g;
}

}  // namespace

// ----------------------------------------------------------------------------
// Kernel 1: V22-A Hybrid Symplectic Stormer-Verlet Slow-79 + Dissipative Fast-689
//
// Launch geometry: <<<num_heads, 128>>> (1 CTA per head; 0 B LDS, 0 B extra VRAM).
// All parameters are flat 1-level pointers or scalars (known_accesses == true).
// Kernel basename contains "gdp_" for QueueAffinity::Main routing.
//
// Slow-79 heads (96-B anchor mask bit == 1):
//   q = state[h * 2*d + 0 .. d-1], p = state[h * 2*d + d .. 2*d-1]
//   p_{n+1/2} = p_n - (h/2) * grad_V(q_n) + (h/2) * u_k
//   q_{n+1}   = q_n + h * p_{n+1/2}
//   p_{n+1}   = p_{n+1/2} - (h/2) * grad_V(q_{n+1}) + (h/2) * u_k
//
// Fast-689 heads (96-B anchor mask bit == 0):
//   S_{n+1}[r, c] = alpha_h * S_n[r, c] + beta_h * v[h, r] * k[h, c]
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void w147b_gdp_hybrid_verlet_slow79_kernel(
    float* __restrict__          state,
    const uint32_t* __restrict__ anchor_mask_words,  // 24 x uint32_t = 96 B
    const float* __restrict__    slow_u_drive,       // optional [num_heads, pair_dim]
    const float* __restrict__    fast_v,             // optional [num_heads, dv]
    const float* __restrict__    fast_k,             // optional [num_heads, dk]
    const float* __restrict__    fast_alpha,         // optional [num_heads]
    const float* __restrict__    fast_beta,          // optional [num_heads]
    const float* __restrict__    omega_sq,           // optional [pair_dim]
    float verlet_h,
    float verlet_kappa,
    float verlet_lambda,
    float omega_sq_default,
    float scalar_alpha,
    float scalar_beta,
    int   num_heads,
    int   dv,
    int   dk)
{
    const int h = static_cast<int>(blockIdx.x);
    if (h >= num_heads) return;

    const int tid        = static_cast<int>(threadIdx.x);
    const int bdim       = static_cast<int>(blockDim.x);
    const int head_elems = dv * dk;
    const int pair_dim   = head_elems >> 1;

    float* s = state + static_cast<size_t>(h) * static_cast<size_t>(head_elems);

    const bool is_slow =
        (h < kGdpTotalHeads) &&
        (((anchor_mask_words[h >> 5] >> (h & 31)) & 1u) != 0u);

    if (is_slow) {
        float* q = s;
        float* p = s + pair_dim;
        const float* u_ptr = slow_u_drive
            ? (slow_u_drive + static_cast<size_t>(h) * static_cast<size_t>(pair_dim))
            : nullptr;
        const float half_h = 0.5f * verlet_h;

        // Stage 1: Half-Kick (reads q_n, writes p_{n+1/2}).
        for (int i = tid; i < pair_dim; i += bdim) {
            const float g0 = w147b_grad_v_i(
                q, i, pair_dim, omega_sq, omega_sq_default, verlet_kappa, verlet_lambda);
            const float u = u_ptr ? u_ptr[i] : 0.0f;
            p[i] = p[i] - half_h * g0 + half_h * u;
        }
        __threadfence_block();
        __syncthreads();

        // Stage 2: Full-Drift (reads p_{n+1/2}, writes q_{n+1}).
        for (int i = tid; i < pair_dim; i += bdim) {
            q[i] = q[i] + verlet_h * p[i];
        }
        __threadfence_block();
        __syncthreads();

        // Stage 3: Half-Kick (reads q_{n+1}, writes p_{n+1}).
        for (int i = tid; i < pair_dim; i += bdim) {
            const float g1 = w147b_grad_v_i(
                q, i, pair_dim, omega_sq, omega_sq_default, verlet_kappa, verlet_lambda);
            const float u = u_ptr ? u_ptr[i] : 0.0f;
            p[i] = p[i] - half_h * g1 + half_h * u;
        }
    } else {
        const float a = fast_alpha ? fast_alpha[h] : scalar_alpha;
        const float b = fast_beta  ? fast_beta[h]  : scalar_beta;
        const float* vh = fast_v ? (fast_v + static_cast<size_t>(h) * static_cast<size_t>(dv)) : nullptr;
        const float* kh = fast_k ? (fast_k + static_cast<size_t>(h) * static_cast<size_t>(dk)) : nullptr;

        for (int idx = tid; idx < head_elems; idx += bdim) {
            const int r = idx / dk;
            const int c = idx - r * dk;
            const float vr = vh ? (b * vh[r]) : 0.0f;
            const float kc = kh ? kh[c] : 0.0f;
            s[idx] = a * s[idx] + vr * kc;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: H161A Entropy-Gated Dynamic-K (K in {6, 8, 10}) MoE Router TopK
//
// Launch geometry: <<<M, 32>>> (1 Wave32 per token, M in [1..16], single launch).
// E = 512 experts -> 16 experts/lane kept strictly in registers (unrolled:
// ZERO private segment, ZERO LDS, ZERO extra HBM pass!).
//
// Computes exact softmax Shannon entropy using the single-pass identity:
//   H(p) = ln(Z) - (sum_e (x_e - m) * exp(x_e - m)) / Z
// via Wave32 __shfl_xor reductions.
// Always emits top-10 sorted indices (smaller expert index breaks ties);
// masks inactive slots [K_m..9] to (-1, 0.0f); renormalizes active weights
// to sum to 1.0f. Fail-closed to K_m = 10 on any NaN/Inf/invalid threshold.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32, 8)
void w147b_moe_entropy_dynk_topk_kernel(
    const float* __restrict__ logits,          // [M, 512]
    int                       M,
    float                     tau_low,
    float                     tau_high,
    int32_t* __restrict__     out_idx,         // [M, 10]
    float* __restrict__       out_weights,     // [M, 10]
    int32_t* __restrict__     out_active_k,    // [M]
    float* __restrict__       out_entropy,     // optional [M]
    int32_t* __restrict__     out_fail_closed) // optional [M]
{
    const int m    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    const float* row = logits + static_cast<size_t>(m) * kMoeNumExperts;

    // 16 experts/lane loaded ONCE from HBM (zero extra HBM pass).
    float l0  = row[lane +   0];
    float l1  = row[lane +  32];
    float l2  = row[lane +  64];
    float l3  = row[lane +  96];
    float l4  = row[lane + 128];
    float l5  = row[lane + 160];
    float l6  = row[lane + 192];
    float l7  = row[lane + 224];
    float l8  = row[lane + 256];
    float l9  = row[lane + 288];
    float l10 = row[lane + 320];
    float l11 = row[lane + 352];
    float l12 = row[lane + 384];
    float l13 = row[lane + 416];
    float l14 = row[lane + 448];
    float l15 = row[lane + 480];

    // Bitmask of finite entries per lane (bit r == 1 iff lane+32*r is finite).
    uint32_t fin_mask = 0u;
    float lmax = -FLT_MAX;
    bool has_fin = false;
    bool has_bad = false;

#define W147B_CHECK_MAX(REG, BIT)                     \
    do {                                              \
        if (isfinite(REG)) {                          \
            fin_mask |= (1u << (BIT));                \
            if (!has_fin || (REG) > lmax) lmax = REG; \
            has_fin = true;                           \
        } else {                                      \
            has_bad = true;                           \
        }                                             \
    } while (0)

    W147B_CHECK_MAX(l0,  0); W147B_CHECK_MAX(l1,  1);
    W147B_CHECK_MAX(l2,  2); W147B_CHECK_MAX(l3,  3);
    W147B_CHECK_MAX(l4,  4); W147B_CHECK_MAX(l5,  5);
    W147B_CHECK_MAX(l6,  6); W147B_CHECK_MAX(l7,  7);
    W147B_CHECK_MAX(l8,  8); W147B_CHECK_MAX(l9,  9);
    W147B_CHECK_MAX(l10, 10); W147B_CHECK_MAX(l11, 11);
    W147B_CHECK_MAX(l12, 12); W147B_CHECK_MAX(l13, 13);
    W147B_CHECK_MAX(l14, 14); W147B_CHECK_MAX(l15, 15);
#undef W147B_CHECK_MAX

    const int any_bad_wave = w147b_wave32_or_i32(has_bad ? 1 : 0);
    const int any_fin_wave = w147b_wave32_or_i32(has_fin ? 1 : 0);
    const float mval = w147b_wave32_max_f32(has_fin ? lmax : -FLT_MAX);

    // Count finite experts and accumulate Z and sum((x - m) * exp(x - m)).
    float z_loc = 0.0f;
    float s_loc = 0.0f;
    int fin_loc = 0;

#define W147B_ACC_ENT(REG, BIT)                \
    do {                                       \
        if ((fin_mask & (1u << (BIT))) != 0u) {\
            const float s = (REG) - mval;      \
            const float ev = expf(s);          \
            z_loc += ev;                       \
            s_loc += s * ev;                   \
            ++fin_loc;                         \
        }                                      \
    } while (0)

    if (any_fin_wave != 0) {
        W147B_ACC_ENT(l0,  0); W147B_ACC_ENT(l1,  1);
        W147B_ACC_ENT(l2,  2); W147B_ACC_ENT(l3,  3);
        W147B_ACC_ENT(l4,  4); W147B_ACC_ENT(l5,  5);
        W147B_ACC_ENT(l6,  6); W147B_ACC_ENT(l7,  7);
        W147B_ACC_ENT(l8,  8); W147B_ACC_ENT(l9,  9);
        W147B_ACC_ENT(l10, 10); W147B_ACC_ENT(l11, 11);
        W147B_ACC_ENT(l12, 12); W147B_ACC_ENT(l13, 13);
        W147B_ACC_ENT(l14, 14); W147B_ACC_ENT(l15, 15);
    }
#undef W147B_ACC_ENT

    const float z_sum = w147b_wave32_sum_f32(z_loc);
    const float s_sum = w147b_wave32_sum_f32(s_loc);
    // Sum finite counts across wave using integer shfl_xor.
    int fin_total = fin_loc;
    fin_total += __shfl_xor(fin_total, 16, 32);
    fin_total += __shfl_xor(fin_total, 8, 32);
    fin_total += __shfl_xor(fin_total, 4, 32);
    fin_total += __shfl_xor(fin_total, 2, 32);
    fin_total += __shfl_xor(fin_total, 1, 32);

    bool fail_closed = (any_bad_wave != 0) || (any_fin_wave == 0);
    float entropy = static_cast<float>(kMaxEntropyE512Nats);
    if (!fail_closed && z_sum > 0.0f && isfinite(z_sum) && isfinite(s_sum)) {
        entropy = logf(z_sum) - (s_sum / z_sum);
        if (entropy < 0.0f) entropy = 0.0f;
        if (!isfinite(entropy)) {
            entropy = static_cast<float>(kMaxEntropyE512Nats);
            fail_closed = true;
        }
    } else if (any_fin_wave != 0 && z_sum > 0.0f && isfinite(z_sum) && isfinite(s_sum)) {
        // Record finite-subset entropy even when fail-closed was triggered by NaN/Inf.
        entropy = logf(z_sum) - (s_sum / z_sum);
        if (entropy < 0.0f) entropy = 0.0f;
        if (!isfinite(entropy)) entropy = static_cast<float>(kMaxEntropyE512Nats);
    } else {
        fail_closed = true;
    }

    int km = kMoeTopKMax;
    if (!fail_closed && isfinite(tau_low) && isfinite(tau_high) &&
        tau_low >= 0.0f && tau_high >= tau_low &&
        tau_low < static_cast<float>(kMaxEntropyE512Nats)) {
        if (entropy < tau_low) {
            km = kMoeTopKMin;
        } else if (entropy < tau_high) {
            km = kMoeTopKMid;
        } else {
            km = kMoeTopKMax;
        }
    }

    // Exact Top-10 selection with Wave32 argmax butterfly (0 LDS, 0 scratch).
    // Deterministic tie-break: finite > non-finite; higher logit wins; lower idx breaks ties.
    uint32_t used_mask = 0u;
    float top_ref = 0.0f;
    float top_denom = 0.0f;

    int32_t* idx_dst = out_idx + static_cast<size_t>(m) * kMoeTopKMax;
    float*   w_dst   = out_weights + static_cast<size_t>(m) * kMoeTopKMax;

    const bool use_softmax = (fin_total >= km);

    for (int slot = 0; slot < kMoeTopKMax; ++slot) {
        float bv = -FLT_MAX;
        int   bi = -1;
        int   bf = 0;

#define W147B_CONSIDER(REG, BIT)                                            \
        do {                                                                \
            if ((used_mask & (1u << (BIT))) == 0u) {                        \
                const int cf = ((fin_mask & (1u << (BIT))) != 0u) ? 1 : 0;  \
                const int ci = lane + ((BIT) << 5);                         \
                const float cv = cf ? (REG) : -FLT_MAX;                     \
                bool take = false;                                          \
                if (bi < 0) take = true;                                    \
                else if (cf > bf) take = true;                              \
                else if (cf == bf && cf == 1 &&                             \
                         (cv > bv || (cv == bv && ci < bi))) take = true;   \
                else if (cf == bf && cf == 0 && ci < bi) take = true;       \
                if (take) { bv = cv; bi = ci; bf = cf; }                    \
            }                                                               \
        } while (0)

        W147B_CONSIDER(l0,  0); W147B_CONSIDER(l1,  1);
        W147B_CONSIDER(l2,  2); W147B_CONSIDER(l3,  3);
        W147B_CONSIDER(l4,  4); W147B_CONSIDER(l5,  5);
        W147B_CONSIDER(l6,  6); W147B_CONSIDER(l7,  7);
        W147B_CONSIDER(l8,  8); W147B_CONSIDER(l9,  9);
        W147B_CONSIDER(l10, 10); W147B_CONSIDER(l11, 11);
        W147B_CONSIDER(l12, 12); W147B_CONSIDER(l13, 13);
        W147B_CONSIDER(l14, 14); W147B_CONSIDER(l15, 15);
#undef W147B_CONSIDER

        // 5-stage Wave32 argmax reduction.
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int   oi = __shfl_xor(bi, off, 32);
            const int   of = __shfl_xor(bf, off, 32);
            bool take = false;
            if (bi < 0 && oi >= 0) take = true;
            else if (oi >= 0 && of > bf) take = true;
            else if (oi >= 0 && of == bf && of == 1 &&
                     (ov > bv || (ov == bv && oi < bi))) take = true;
            else if (oi >= 0 && of == bf && of == 0 && oi < bi) take = true;
            if (take) { bv = ov; bi = oi; bf = of; }
        }

        if (bi >= 0 && (bi & 31) == lane) {
            used_mask |= (1u << (bi >> 5));
        }

        if (lane == 0) {
            if (slot < km) {
                idx_dst[slot] = bi;
                if (use_softmax) {
                    if (slot == 0) top_ref = bv;
                    const float ev = expf(bv - top_ref);
                    w_dst[slot] = ev;
                    top_denom += ev;
                } else {
                    w_dst[slot] = 1.0f / static_cast<float>(km);
                }
            } else {
                idx_dst[slot] = -1;
                w_dst[slot]   = 0.0f;
            }
        }
    }

    if (lane == 0) {
        if (use_softmax) {
            if (top_denom > 0.0f && isfinite(top_denom)) {
                const float inv_d = 1.0f / top_denom;
                for (int slot = 0; slot < km; ++slot) {
                    w_dst[slot] *= inv_d;
                }
            } else {
                const float u = 1.0f / static_cast<float>(km);
                for (int slot = 0; slot < km; ++slot) {
                    w_dst[slot] = u;
                }
            }
        }
        out_active_k[m] = km;
        if (out_entropy)     out_entropy[m]     = entropy;
        if (out_fail_closed) out_fail_closed[m] = fail_closed ? 1 : 0;
    }
}

}  // namespace w147b
}  // namespace nemochonk
}  // namespace hf
