#pragma once
// ============================================================================
// W8-10 / PF-2 "GO": C* = 16 (N = 48) T-only 2-kernel GDP-H3 Block-WY WMMA
// (Split-FP16-3) for Core v6 (H_QK = H_V = 24, d_k = 128, d_v = 64, R = 3).
//
// Math (exact, see pf2_gdp_wy_prefill_report.md / pf2_gdp_wy_prefill.lean):
//   Micro-steps i = 3t + u, cumulative log-decay G_i = sum_{s<=t} g_s <= 0,
//   cocycle c(i,j) = exp(G_i - G_j) in (0, 1] for j <= i.
//   A[i][j] = beta_i c(i,j) (k_i . k_j)  (j < i),   T = (I + A)^-1  (unit lower tri),
//   W = T diag(beta e^G) K,   U = T diag(beta) V,
//   Delta = U - W S0^T,       S_C = e^{G_end} S0 + diag(c(N-1,.)) Delta)^T K,
//   O    = diag(e^{G_{3t+2}}) Q S0^T + (Gamma . (Q K^T)) Delta,  Gamma[t][j] = c(3t+2, j) 1[j <= 3t+2].
//   |T_ij| <= beta_max <= 2 and ||w_i|| <= beta_max unconditionally (Householder contraction):
//   zero exponential blow-up; chunk error drifts at most linearly (g = 0).
//
// Stage 1 (one CTA per (chunk, head), 768 CTAs @ M = 512): closed-form 3x3 per-token
//   diagonal block inverse D_t = (I + A_tt)^-1, M = D A_off, 4 levels of 2x2 block Schur
//   merges in token space (2 -> 4 -> 8 -> 16 tokens) giving U = (I + M)^-1, T = U D.
//   Writes ONLY the FP32 48x48 T (9 KiB / slot, 6.75 MiB / layer, 7.58x < 51.14 MiB legacy).
// Stage 2+3 fused (one CTA per (head, 16-row d_v tile), 96 CTAs): builds Y = K_sc S0^T,
//   U, Delta = U - T Y in LDS, keeps the S0^T tile resident in VGPRs (8 x wmma_fv8), Split-FP16-3
//   WMMA (A_hi B_hi + A_hi B_lo + A_lo B_hi, ~22-bit mantissa) for every GEMM, zero U/W HBM
//   round-trip. O_intra multiplies P by the exact causal cocycle Gamma[t][j] = e^{G_{3t+2} - G_j}
//   in (0, 1] directly (NEVER via e^{G_{3t+2} - G_end} which overflows FP16/FP32 on fast-decay heads),
//   and Step 14 applies c_dec[j] = e^{G_end - G_j} in (0, 1] to K: (K^T diag(c_dec)) Delta.
//
// This header: exact constants, portable Split-FP16 helpers, pure C++20 CPU reference
// (golden sequential recurrence, Stage-1 T, fused Stage-2+3 with simulated WMMA), and
// HIP launcher declarations (inline CPU stubs when compiled without HIP).
// ============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define HF_GDP_WY_WMMA_HAS_HIP 1
#include <hip/hip_runtime.h>
using GdpWyWmmaStream_t = hipStream_t;
#else
#define HF_GDP_WY_WMMA_HAS_HIP 0
using GdpWyWmmaStream_t = void*;
#endif

namespace hf {
namespace nemochonk {
namespace gdp_wy_wmma {

// ============================================================================
// Exact Core-v6 geometry (HEAD 751c3f4) and PF-2 C* = 16 constants
// ============================================================================

inline constexpr int kChunkC   = 16;                        // C*: tokens per chunk
inline constexpr int kStepsN   = 3 * kChunkC;               // N = 48 micro-steps per chunk
inline constexpr int kHeads    = 24;                        // H_QK = H_V
inline constexpr int kDk       = 128;
inline constexpr int kDv       = 64;
inline constexpr int kR        = 3;
inline constexpr int kDvRowsPerCta = 16;                    // 4 d_v tiles per head
inline constexpr int kDvTiles  = kDv / kDvRowsPerCta;       // 4
inline constexpr int kBlockThreads = 256;                   // 8 x Wave32
inline constexpr int kDefaultChunkTokens = 512;             // engine default max_chunk_
inline constexpr int kChunksPerLayer = kDefaultChunkTokens / kChunkC;  // 32
inline constexpr int kStage1GridCtas  = kChunksPerLayer * kHeads;     // 768
inline constexpr int kStage23GridCtas = kHeads * kDvTiles;            // 96
inline constexpr int kGpuMaxChunks   = 1 << 20;                       // launcher sanity bound

inline constexpr size_t kTSlotFloats = size_t(kStepsN) * size_t(kStepsN);          // 2,304
inline constexpr size_t kTSlotBytes   = kTSlotFloats * sizeof(float);              // 9,216 B (9 KiB)
inline constexpr size_t kTSlotBytesF16 = kTSlotFloats * sizeof(uint16_t);          // 4,608 B (4.5 KiB, W20-3 FP16 T|GP)
inline constexpr size_t kScratchSlotsPerLayer = size_t(kChunksPerLayer) * size_t(kHeads);  // 768
// T-only FP32 scratch: 768 slots x 9 KiB = 7,077,888 B = 6.75 MiB per layer (caller-allocated contract).
inline constexpr size_t kScratchBytesPerLayer = kScratchSlotsPerLayer * kTSlotBytes;
// W20-3 FP16 T|GP storage inside T_scratch: 768 slots x 4.5 KiB = 3,538,944 B = 3.375 MiB per layer.
inline constexpr size_t kScratchBytesF16PerLayer = kScratchSlotsPerLayer * kTSlotBytesF16;
// Legacy gdp_wy_scratch_bytes(512, 24, 128, 64, 3) (nemochonk_kernels.cu, HEAD 751c3f4):
// W [768 x 48 x 128] + U [768 x 48 x 64] + Kn [768 x 48 x 128] + Qn [768 x 16 x 128] + G [768 x 48] FP32.
inline constexpr size_t kLegacyScratchBytesPerLayer =
    size_t(768) * (size_t(kStepsN) * 128 * 4 + size_t(kStepsN) * 64 * 4 +
                   size_t(kStepsN) * 128 * 4 + size_t(kChunkC) * 128 * 4 + size_t(kStepsN) * 4);
inline constexpr double kScratchReductionX =
    double(kLegacyScratchBytesPerLayer) / double(kScratchBytesPerLayer);   // 7.58x
static_assert(kScratchBytesPerLayer == 7'077'888ULL, "T-only scratch must be exactly 6.75 MiB per layer");
static_assert(kLegacyScratchBytesPerLayer == 53'624'832ULL, "legacy scratch must be exactly 51.14 MiB per layer");
static_assert(kScratchReductionX > 7.5 && kScratchReductionX < 7.6, "scratch reduction must round to 7.6x");

inline constexpr float kInvSqrtDk = 0.08838834764831845f;   // 1 / sqrt(128)
inline constexpr float kNormEps   = 1e-6f;

inline constexpr size_t gdp_wy_wmma_num_chunks(int M) noexcept {
    return M > 0 ? size_t((M + kChunkC - 1) / kChunkC) : size_t(0);
}

// Exact triangular index inverses, immune to sqrtf rounding.
#if HF_GDP_WY_WMMA_HAS_HIP
__host__ __device__ inline void tri_strict_lower_idx(int idx, int& i, int& j) noexcept {
    int r = int((1.0f + sqrtf(float(1 + 8 * idx))) * 0.5f);
    if (r * (r - 1) / 2 > idx) --r;
    else if ((r + 1) * r / 2 <= idx) ++r;
    i = r;
    j = idx - r * (r - 1) / 2;
}

__host__ __device__ inline void tri_lower_idx(int b, int& t, int& s) noexcept {
    int r = int((sqrtf(float(1 + 8 * b)) - 1.0f) * 0.5f);
    if (r * (r + 1) / 2 > b) --r;
    else if ((r + 1) * (r + 2) / 2 <= b) ++r;
    t = r;
    s = b - r * (r + 1) / 2;
}
#else
inline void tri_strict_lower_idx(int idx, int& i, int& j) noexcept {
    int r = int((1.0f + std::sqrt(float(1 + 8 * idx))) * 0.5f);
    if (r * (r - 1) / 2 > idx) --r;
    else if ((r + 1) * r / 2 <= idx) ++r;
    i = r;
    j = idx - r * (r - 1) / 2;
}

inline void tri_lower_idx(int b, int& t, int& s) noexcept {
    int r = int((std::sqrt(float(1 + 8 * b)) - 1.0f) * 0.5f);
    if (r * (r + 1) / 2 > b) --r;
    else if ((r + 1) * (r + 2) / 2 <= b) ++r;
    t = r;
    s = b - r * (r + 1) / 2;
}
#endif

// Bytes of 16 B aligned FP32 T scratch required for M tokens of one layer.
inline constexpr size_t gdp_wy_wmma_scratch_bytes(int M, int H_V) noexcept {
    if (M <= 0 || H_V <= 0) return 0;
    return gdp_wy_wmma_num_chunks(M) * size_t(H_V) * kTSlotBytes;
}

// NEFON_GDP_WY_AFFINE_SCAN=1 uses only the space after the packed half T|GP.
// The first group takes the actual input state, so it needs no Phi storage.
inline constexpr int kAffineChunks = 256;
inline constexpr int kAffineTokens = kAffineChunks * kChunkC;
inline constexpr size_t kAffineMapFloats = size_t(kDk + kDv) * kDk;
inline constexpr int affine_groups(int chunks) noexcept {
    return (chunks + kAffineChunks - 1) / kAffineChunks;
}
inline constexpr size_t affine_floats_per_head(int chunks) noexcept {
    return 2 * size_t(affine_groups(chunks)) * kAffineMapFloats +
           size_t(std::max(0, chunks - kAffineChunks)) * kChunkC * kDk;
}

// Limit the live scan to 64 groups. Smaller scratch runs in head stripes or
// shorter windows with the previous window's final state as the next seed.
struct AffinePlan {
    int chunks = 0;
    int heads = 0;
};
inline constexpr AffinePlan affine_plan(int chunks, int heads, size_t bytes) noexcept {
    if (chunks <= kAffineChunks || chunks > kGpuMaxChunks || heads <= 0) return {};
    const size_t packed = size_t(chunks) * heads * kTSlotBytesF16;
    if (bytes <= packed) return {};
    const size_t available = (bytes - packed) / sizeof(float);
    int n = std::min(chunks, 64 * kAffineChunks);
    while (n > kAffineChunks && affine_floats_per_head(n) > available)
        n = kAffineChunks + (n - kAffineChunks) / 2;
    if (n <= kAffineChunks) return {};
    return {n, int(std::min(size_t(heads), available / affine_floats_per_head(n)))};
}

// ============================================================================
// Split-FP16: x = hi + lo (two IEEE binary16 values, ~22-bit effective mantissa).
// Products are formed as A_hi B_hi + A_hi B_lo + A_lo B_hi (3 FP16->FP32 WMMAs).
// ============================================================================

struct SplitFp16Pair {
    uint16_t hi;
    uint16_t lo;
};

// Portable float -> binary16 round-to-nearest-even (subnormals and ties handled).
inline uint16_t f32_to_f16_bits_rne(float x) noexcept {
    const uint32_t u    = std::bit_cast<uint32_t>(x);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t man        = u & 0x7FFFFFu;
    if (exp == 0xFFu) {   // inf / NaN
        return uint16_t(sign | 0x7C00u | (man != 0u ? (0x200u | (man >> 13)) : 0u));
    }
    const int32_t e = int32_t(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7C00u);            // overflow -> inf
    if (e <= 0) {                                             // binary16 subnormal / zero
        if (e < -10) return sign;                             // < 2^-25 -> 0
        man |= 0x800000u;
        const uint32_t shift = uint32_t(14 - e);              // 14..24
        uint32_t mant        = man >> shift;
        const uint32_t rem   = man & ((uint32_t(1) << shift) - 1u);
        const uint32_t half  = uint32_t(1) << (shift - 1);
        if (rem > half || (rem == half && (mant & 1u) != 0u)) ++mant;   // RNE (carry -> min normal)
        return uint16_t(sign | mant);
    }
    uint32_t mant = (man >> 13) | (uint32_t(e) << 10);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) ++mant;  // RNE (carry -> exponent)
    return uint16_t(sign | mant);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp  = uint32_t(h >> 10) & 0x1Fu;
    uint32_t man        = h & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return std::bit_cast<float>(sign);
        uint32_t e = 127 - 15 + 1;
        while ((man & 0x400u) == 0u) { man <<= 1; --e; }
        return std::bit_cast<float>(sign | (e << 23) | ((man & 0x3FFu) << 13));
    }
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7F800000u | (man << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (man << 13));
}

// hi = f16(clamp(x, +-65504)), lo = f16(clamp(x - hi, +-65504)).
// Bit-identical to raw RNE split for |x| <= 65504; exact to 11 bits up to |x| <= 131008;
// prevents (+inf) + (-inf) = NaN in Split-FP16-3 WMMA for outlier values > 65504.
inline constexpr float kF16MaxFinite = 65504.0f;

inline SplitFp16Pair split_fp16(float x) noexcept {
    SplitFp16Pair p;
    const float xc = std::min(std::max(x, -kF16MaxFinite), kF16MaxFinite);
    p.hi = f32_to_f16_bits_rne(xc);
    const float rc = std::min(std::max(x - f16_bits_to_f32(p.hi), -kF16MaxFinite), kF16MaxFinite);
    p.lo = f32_to_f16_bits_rne(rc);
    return p;
}

// ============================================================================
// Simulated 16x16x16 FP16->FP32 WMMA GEMM (CPU): C[M][N] += A[M][K] . B[K][N]
// row-major. kSplitFp16 = false: exact products in Real (FP64 golden / FP32 repo).
// kSplitFp16 = true: both operands rounded once to (hi, lo) binary16 pairs, products
// formed per 16-wide K tile as hi*hi + hi*lo + lo*hi accumulated in Real (= float
// mirrors the v_wmma_f32_16x16x16_f16_w32 FP32 accumulator chain).
// ============================================================================

template <typename Real, bool kSplitFp16>
void wy_gemm_cpu(const Real* A, const Real* B, Real* C, int M, int N, int K) {
    const size_t ak = size_t(M) * size_t(K);
    const size_t bk = size_t(K) * size_t(N);
    if constexpr (kSplitFp16) {
        std::vector<Real> ah(ak), al(ak), bh(bk), bl(bk);
        for (size_t i = 0; i < ak; ++i) {
            const SplitFp16Pair p = split_fp16(static_cast<float>(A[i]));
            ah[i] = Real(f16_bits_to_f32(p.hi));
            al[i] = Real(f16_bits_to_f32(p.lo));
        }
        for (size_t i = 0; i < bk; ++i) {
            const SplitFp16Pair p = split_fp16(static_cast<float>(B[i]));
            bh[i] = Real(f16_bits_to_f32(p.hi));
            bl[i] = Real(f16_bits_to_f32(p.lo));
        }
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                Real acc = C[size_t(m) * size_t(N) + size_t(n)];
                for (int k0 = 0; k0 < K; k0 += 16) {
                    for (int p = 0; p < 3; ++p) {
                        const Real* a = (p == 2) ? al.data() : ah.data();
                        const Real* b = (p == 1) ? bl.data() : bh.data();
                        for (int k = k0; k < k0 + 16; ++k) {
                            acc = std::fma(a[size_t(m) * size_t(K) + size_t(k)],
                                           b[size_t(k) * size_t(N) + size_t(n)], acc);
                        }
                    }
                }
                C[size_t(m) * size_t(N) + size_t(n)] = acc;
            }
        }
    } else {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                Real acc = C[size_t(m) * size_t(N) + size_t(n)];
                for (int k = 0; k < K; ++k) {
                    acc = std::fma(A[size_t(m) * size_t(K) + size_t(k)],
                                   B[size_t(k) * size_t(N) + size_t(n)], acc);
                }
                C[size_t(m) * size_t(N) + size_t(n)] = acc;
            }
        }
    }
}

// ============================================================================
// Golden sequential GDP-H3 recurrence (exact repo formula, nemochonk_kernels.cu):
//   S <- e^{g_t} S;  for u in 0..R-1:  S <- S (I - beta_{t,u} k k^T) + beta_{t,u} v k^T;
//   o_t = S q_t.
// Inputs are already normalized: q [L][dk] (unit x 1/sqrt(dk)), k [L][R][dk] (unit),
// v [L][R][dv], g [L] <= 0 (log-decay), beta [L][R], S0 [dv][dk]. O [L][dv], S_out [dv][dk].
// ============================================================================

template <typename Real = double>
void gdp_h3_sequential_fp64_ref(
    const Real* q, const Real* k, const Real* v, const Real* g, const Real* beta,
    const Real* S0, Real* O, Real* S_out, int L, int dk = kDk, int dv = kDv, int R = kR)
{
    const size_t sd = size_t(dv) * size_t(dk);
    std::vector<Real> S(S0, S0 + sd);
    std::vector<Real> vpred(size_t(dv), Real(0));
    for (int t = 0; t < L; ++t) {
        const Real alpha = std::exp(g[t]);
        for (size_t i = 0; i < sd; ++i) S[i] *= alpha;
        for (int u = 0; u < R; ++u) {
            const Real* ku = k + (size_t(t) * size_t(R) + size_t(u)) * size_t(dk);
            const Real* vu = v + (size_t(t) * size_t(R) + size_t(u)) * size_t(dv);
            const Real bu = beta[size_t(t) * size_t(R) + size_t(u)];
            for (int r = 0; r < dv; ++r) {
                Real acc = Real(0);
                const Real* srow = S.data() + size_t(r) * size_t(dk);
                for (int d = 0; d < dk; ++d) acc = std::fma(srow[d], ku[d], acc);
                vpred[size_t(r)] = bu * (vu[r] - acc);
            }
            for (int r = 0; r < dv; ++r) {
                Real* srow = S.data() + size_t(r) * size_t(dk);
                const Real dvv = vpred[size_t(r)];
                for (int d = 0; d < dk; ++d) srow[d] = std::fma(dvv, ku[d], srow[d]);
            }
        }
        const Real* qt = q + size_t(t) * size_t(dk);
        for (int r = 0; r < dv; ++r) {
            Real acc = Real(0);
            const Real* srow = S.data() + size_t(r) * size_t(dk);
            for (int d = 0; d < dk; ++d) acc = std::fma(srow[d], qt[d], acc);
            O[size_t(t) * size_t(dv) + size_t(r)] = acc;
        }
    }
    std::copy(S.begin(), S.end(), S_out);
}

// ============================================================================
// Stage 1 (CPU mirror of gdp_wy_stage1_T_c16_kernel): exact 48x48 unit
// lower-triangular T = (I + A)^-1 via closed-form 3x3 per-token diagonal block
// inverses D_t, M = D A_off, 4 levels of 2x2 block Schur merges (token pairs ->
// quads -> octets -> 16) and T = U D.
//   k_n   [48][dk] L2-normalized keys of the chunk (rows j >= 3L are ignored),
//   g_c   [L]      log-decay (<= 0), beta_c [48] = sigmoid(beta_raw),
//   T     [48][48] output (identity rows/cols for padding j >= 3L).
// ============================================================================

template <typename Real>
void gdp_wy_stage1_compute_T_cpu(
    const Real* k_n, const Real* g_c, const Real* beta_c, Real* T, int L = kChunkC, int dk = kDk)
{
    constexpr int N = kStepsN;
    constexpr int R = kR;
    const int n_cur = L * R;
    std::vector<Real> G(size_t(N), Real(0)), B(size_t(N), Real(0));
    std::vector<Real> A(size_t(N) * size_t(N), Real(0)), D(size_t(N) * size_t(N), Real(0));
    std::vector<Real> P(size_t(N) * size_t(N), Real(0));

    Real g_acc = Real(0);
    for (int t = 0; t < L; ++t) {
        g_acc += g_c[t];
        for (int u = 0; u < R; ++u) {
            G[size_t(t * R + u)] = g_acc;
            B[size_t(t * R + u)] = beta_c[size_t(t * R + u)];
        }
    }
    for (int j = n_cur; j < N; ++j) G[size_t(j)] = (n_cur > 0) ? G[size_t(n_cur - 1)] : Real(0);

    // Strictly lower A[i][j] = beta_i exp(G_i - G_j) (k_i . k_j); unit diagonal.
    for (int i = 0; i < N; ++i) {
        A[size_t(i) * size_t(N) + size_t(i)] = Real(1);
        for (int j = 0; j < i; ++j) {
            Real dot = Real(0);
            if (i < n_cur && j < n_cur) {
                const Real* ki = k_n + size_t(i) * size_t(dk);
                const Real* kj = k_n + size_t(j) * size_t(dk);
                for (int d = 0; d < dk; ++d) dot = std::fma(ki[d], kj[d], dot);
            }
            const Real Bij = (i < n_cur && j < n_cur) ? B[size_t(i)] * std::exp(G[size_t(i)] - G[size_t(j)]) : Real(0);
            A[size_t(i) * size_t(N) + size_t(j)] = Bij * dot;
        }
    }

    // Closed-form 3x3 per-token inverse: [[1,0,0],[-a10,1,0],[a21 a10 - a20, -a21, 1]].
    for (int t = 0; t < kChunkC; ++t) {
        const int b = t * R;
        const Real a10 = A[size_t(b + 1) * size_t(N) + size_t(b)];
        const Real a20 = A[size_t(b + 2) * size_t(N) + size_t(b)];
        const Real a21 = A[size_t(b + 2) * size_t(N) + size_t(b + 1)];
        D[size_t(b) * size_t(N) + size_t(b)] = Real(1);
        D[size_t(b + 1) * size_t(N) + size_t(b)] = -a10;
        D[size_t(b + 1) * size_t(N) + size_t(b + 1)] = Real(1);
        D[size_t(b + 2) * size_t(N) + size_t(b)] = std::fma(a21, a10, -a20);
        D[size_t(b + 2) * size_t(N) + size_t(b + 1)] = -a21;
        D[size_t(b + 2) * size_t(N) + size_t(b + 2)] = Real(1);
    }

    // M = D A_off (strictly block-lower 3x3 token blocks), in place in A; U = I on the diagonal blocks.
    {
        std::vector<Real> M(size_t(N) * size_t(N), Real(0));
        for (int t = 1; t < kChunkC; ++t) {
            for (int s = 0; s < t; ++s) {
                for (int r = 0; r < R; ++r) {
                    for (int c = 0; c < R; ++c) {
                        Real acc = Real(0);
                        for (int m = 0; m < R; ++m) {
                            acc = std::fma(D[size_t(t * R + r) * size_t(N) + size_t(t * R + m)],
                                           A[size_t((t * R + m) * size_t(N)) + size_t(s * R + c)], acc);
                        }
                        M[size_t((t * R + r) * size_t(N)) + size_t(s * R + c)] = acc;
                    }
                }
            }
        }
        std::fill(A.begin(), A.end(), Real(0));
        for (int i = 0; i < N; ++i) A[size_t(i) * size_t(N) + size_t(i)] = Real(1);
        for (size_t i = 0; i < M.size(); ++i) A[i] += M[i];
    }

    // 2x2 block Schur merges over token ranges [p, q): U_RL = -U_R M_RL U_L (U_R/U_L already include their sub-merges).
    auto block3 = [](int r0, int c0) { return size_t(r0) * size_t(N) + size_t(c0); };
    for (int width = 2; width <= kChunkC; width <<= 1) {
        for (int p = 0; p + width <= kChunkC; p += width) {
            const int mid = p + width / 2;
            const int q   = p + width;
            // P[i][j] = sum_m M[i][m] U[m][j],  i in [3 mid, 3 q), j in [3 p, 3 mid), m in [3 p, 3 mid)
            for (int i = 3 * mid; i < 3 * q; ++i) {
                for (int j = 3 * p; j < 3 * mid; ++j) {
                    Real acc = Real(0);
                    for (int m = 3 * p; m < 3 * mid; ++m) {
                        acc = std::fma(A[block3(i, m)], A[block3(m, j)], acc);
                    }
                    P[block3(i, j)] = acc;
                }
            }
            // U[i][j] = -sum_m U[i][m] P[m][j],  m in [3 mid, 3 q)
            for (int i = 3 * mid; i < 3 * q; ++i) {
                for (int j = 3 * p; j < 3 * mid; ++j) {
                    Real acc = Real(0);
                    for (int m = 3 * mid; m < 3 * q; ++m) {
                        acc = std::fma(A[block3(i, m)], P[block3(m, j)], acc);
                    }
                    A[block3(i, j)] = -acc;
                }
            }
        }
    }

    // T = U D (block-diagonal D on the right).
    for (int t = 0; t < kChunkC; ++t) {
        for (int s = 0; s <= t; ++s) {
            Real blk[R * R];
            for (int r = 0; r < R; ++r) {
                for (int c = 0; c < R; ++c) {
                    Real acc = Real(0);
                    for (int m = 0; m < R; ++m) {
                        acc = std::fma(A[size_t((t * R + r) * size_t(N)) + size_t(s * R + m)],
                                       D[size_t((s * R + m) * size_t(N)) + size_t(s * R + c)], acc);
                    }
                    blk[r * R + c] = acc;
                }
            }
            for (int r = 0; r < R; ++r) {
                for (int c = 0; c < R; ++c) {
                    T[size_t((t * R + r) * size_t(N)) + size_t(s * R + c)] = blk[r * R + c];
                }
            }
        }
        for (int s = t + 1; s < kChunkC; ++s) {
            for (int r = 0; r < R; ++r) {
                for (int c = 0; c < R; ++c) T[size_t((t * R + r) * size_t(N)) + size_t(s * R + c)] = Real(0);
            }
        }
    }
}

// ============================================================================
// Fused Stage 2+3 (CPU mirror of gdp_wy_stage23_fused_wmma_c16_kernel, all 64 d_v
// rows at once since the 4 d_v CTAs are independent): per chunk of 16 tokens
//   Y      = K_sc S^T              (K_sc = diag(beta e^G) K, row scaling after the GEMM)
//   U      = T diag(beta) V
//   Delta  = U - T Y               (= U - W S^T, stored un-decayed so Gamma in (0,1])
//   O_inter = diag(e^{G_{3t+2}}) Q S^T
//   P      = Q K^T,  GP = Gamma . P with Gamma[t][j] = e^{G_{3t+2} - G_j} 1[j <= 3t+2] in (0, 1]
//   O      = O_inter + GP Delta            (zero blow-up / zero underflow even for fast-decay heads)
//   S      = e^{G_end} S + (diag(e^{G_end - G}) K)^T Delta
// q [L][dk], k [L][R][dk], v [L][R][dv], g [L], beta [L][R], T_all [nc][48][48],
// S0 [dv][dk] -> O [L][dv], S_out [dv][dk].
// ============================================================================

template <typename Real, bool kSplitFp16>
void gdp_wy_stage23_fused_cpu(
    const Real* q, const Real* k, const Real* v, const Real* g, const Real* beta,
    const Real* T_all, const Real* S0, Real* O, Real* S_out, int L,
    int dk = kDk, int dv = kDv, int R = kR)
{
    constexpr int C  = kChunkC;
    constexpr int N  = kStepsN;
    const size_t nn  = size_t(N) * size_t(N);
    const int nc     = int(gdp_wy_wmma_num_chunks(L));
    std::vector<Real> S(S0, S0 + size_t(dv) * size_t(dk));
    std::vector<Real> K(size_t(N) * size_t(dk)), Q(size_t(C) * size_t(dk)), V(size_t(N) * size_t(dv));
    std::vector<Real> ST(size_t(dk) * size_t(dv)), KT(size_t(dk) * size_t(N));
    std::vector<Real> G(size_t(N), Real(0)), B(size_t(N), Real(0)), bg(size_t(N), Real(0)), cdec(size_t(N), Real(0)), egp(size_t(C), Real(0));
    std::vector<Real> Y(size_t(N) * size_t(dv)), Vs(size_t(N) * size_t(dv)), U(size_t(N) * size_t(dv));
    std::vector<Real> TY(size_t(N) * size_t(dv)), Ddec(size_t(N) * size_t(dv)), DT(size_t(dv) * size_t(N));
    std::vector<Real> P(size_t(C) * size_t(N)), GP(size_t(C) * size_t(N));
    std::vector<Real> Oint(size_t(C) * size_t(dv)), Ointra(size_t(C) * size_t(dv)), dS(size_t(dv) * size_t(dk));

    for (int b = 0; b < nc; ++b) {
        const int m0 = b * C;
        const int Lc = std::min(C, L - m0);
        const int n_cur = Lc * R;
        const Real* Tb = T_all + size_t(b) * nn;

        std::fill(K.begin(), K.end(), Real(0));
        std::fill(Q.begin(), Q.end(), Real(0));
        std::fill(V.begin(), V.end(), Real(0));
        Real g_acc = Real(0);
        for (int t = 0; t < Lc; ++t) {
            g_acc += g[m0 + t];
            std::copy(q + size_t(m0 + t) * size_t(dk), q + size_t(m0 + t + 1) * size_t(dk), Q.begin() + size_t(t) * size_t(dk));
            for (int u = 0; u < R; ++u) {
                const int j = t * R + u;
                std::copy(k + (size_t(m0 + t) * size_t(R) + size_t(u)) * size_t(dk),
                          k + (size_t(m0 + t) * size_t(R) + size_t(u) + 1) * size_t(dk), K.begin() + size_t(j) * size_t(dk));
                std::copy(v + (size_t(m0 + t) * size_t(R) + size_t(u)) * size_t(dv),
                          v + (size_t(m0 + t) * size_t(R) + size_t(u) + 1) * size_t(dv), V.begin() + size_t(j) * size_t(dv));
                G[size_t(j)] = g_acc;
                B[size_t(j)] = beta[size_t(m0 + t) * size_t(R) + size_t(u)];
            }
        }
        for (int j = n_cur; j < N; ++j) {
            G[size_t(j)] = G[size_t(n_cur - 1)];
            B[size_t(j)] = Real(0);
        }
        const Real g_end = G[size_t(n_cur - 1)];
        const Real ge   = std::exp(g_end);
        for (int j = 0; j < N; ++j) {
            bg[size_t(j)]   = B[size_t(j)] * std::exp(std::min(G[size_t(j)], Real(0)));
            cdec[size_t(j)] = std::exp(std::min(g_end - G[size_t(j)], Real(0)));
        }
        for (int t = 0; t < C; ++t) egp[size_t(t)] = std::exp(std::min(G[size_t(t * R + R - 1)], Real(0)));
        for (int r = 0; r < dv; ++r) {
            for (int d = 0; d < dk; ++d) ST[size_t(d) * size_t(dv) + size_t(r)] = S[size_t(r) * size_t(dk) + size_t(d)];
        }
        for (int j = 0; j < N; ++j) {
            for (int d = 0; d < dk; ++d) KT[size_t(d) * size_t(N) + size_t(j)] = K[size_t(j) * size_t(dk) + size_t(d)];
        }

        // Y = K S^T, rows scaled by beta_j e^{G_j}.
        std::fill(Y.begin(), Y.end(), Real(0));
        wy_gemm_cpu<Real, kSplitFp16>(K.data(), ST.data(), Y.data(), N, dv, dk);
        for (int j = 0; j < N; ++j) {
            for (int r = 0; r < dv; ++r) Y[size_t(j) * size_t(dv) + size_t(r)] *= bg[size_t(j)];
        }
        // U = T diag(beta) V.
        for (size_t i = 0; i < V.size(); ++i) Vs[i] = V[i] * B[i / size_t(dv)];
        std::fill(U.begin(), U.end(), Real(0));
        wy_gemm_cpu<Real, kSplitFp16>(Tb, Vs.data(), U.data(), N, dv, N);
        // Delta = U - T Y (un-decayed so Gamma[t][j] = exp(G_{3t+2} - G_j) stays in (0, 1]).
        std::fill(TY.begin(), TY.end(), Real(0));
        wy_gemm_cpu<Real, kSplitFp16>(Tb, Y.data(), TY.data(), N, dv, N);
        for (int j = 0; j < N; ++j) {
            for (int r = 0; r < dv; ++r) {
                const size_t i = size_t(j) * size_t(dv) + size_t(r);
                Ddec[i] = U[i] - TY[i];
                DT[size_t(r) * size_t(N) + size_t(j)] = Ddec[i];
            }
        }
        // O_inter = diag(e^{G_{3t+2}}) Q S^T.
        std::fill(Oint.begin(), Oint.end(), Real(0));
        wy_gemm_cpu<Real, kSplitFp16>(Q.data(), ST.data(), Oint.data(), C, dv, dk);
        for (int t = 0; t < C; ++t) {
            for (int r = 0; r < dv; ++r) Oint[size_t(t) * size_t(dv) + size_t(r)] *= egp[size_t(t)];
        }
        // P = Q K^T ; GP = Gamma . P with Gamma[t][j] = e^{G_{3t+2} - G_j} 1[j <= 3t+2] in (0, 1].
        std::fill(P.begin(), P.end(), Real(0));
        wy_gemm_cpu<Real, kSplitFp16>(Q.data(), KT.data(), P.data(), C, N, dk);
        for (int t = 0; t < C; ++t) {
            const Real g_t = G[size_t(t * R + R - 1)];
            for (int j = 0; j < N; ++j) {
                const Real gam = (j <= t * R + R - 1) ? std::exp(std::min(g_t - G[size_t(j)], Real(0))) : Real(0);
                GP[size_t(t) * size_t(N) + size_t(j)] = gam * P[size_t(t) * size_t(N) + size_t(j)];
            }
        }
        std::fill(Ointra.begin(), Ointra.end(), Real(0));
        wy_gemm_cpu<Real, kSplitFp16>(GP.data(), Ddec.data(), Ointra.data(), C, dv, N);
        for (int t = 0; t < Lc; ++t) {
            for (int r = 0; r < dv; ++r) {
                O[size_t(m0 + t) * size_t(dv) + size_t(r)] =
                    Oint[size_t(t) * size_t(dv) + size_t(r)] + Ointra[size_t(t) * size_t(dv) + size_t(r)];
            }
        }
        // S = e^{G_end} S + Delta^T (diag(e^{G_end - G}) K)  (both factors unconditionally bounded).
        for (int j = 0; j < N; ++j) {
            const Real cj = cdec[size_t(j)];
            for (int d = 0; d < dk; ++d) K[size_t(j) * size_t(dk) + size_t(d)] *= cj;
        }
        std::fill(dS.begin(), dS.end(), Real(0));
        wy_gemm_cpu<Real, kSplitFp16>(DT.data(), K.data(), dS.data(), dv, dk, N);
        for (size_t i = 0; i < S.size(); ++i) S[i] = std::fma(S[i], ge, dS[i]);
    }
    std::copy(S.begin(), S.end(), S_out);
}

// Split-FP16-3 WMMA simulation with FP32 accumulation (the GPU kernel's numerics).
inline void gdp_wy_stage23_fused_split_fp16_cpu(
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    const float* T_all, const float* S0, float* O, float* S_out, int L,
    int dk = kDk, int dv = kDv, int R = kR)
{
    gdp_wy_stage23_fused_cpu<float, true>(q, k, v, g, beta, T_all, S0, O, S_out, L, dk, dv, R);
}

// ============================================================================
// HIP launcher API (defined in nefon/csrc/nemochonk/nemochonk_gdp_wy_wmma.cu).
// Both kernels share one argument block; the caller owns the T scratch
// (>= gdp_wy_wmma_scratch_bytes(M, H_V) bytes, 16 B aligned) and runs Stage 1
// then Stage 2+3 on the same stream.
// ============================================================================

struct GdpWyWmmaArgs {
    const float* qkv_convolved = nullptr;  // [M][H_QK*DK + H_QK*R*DK + H_V*R*DV] (convolved + SiLU)
    const float* g_f32         = nullptr;  // [M][H_V] log-decay g_t <= 0 (alpha_t = exp(g_t))
    const float* beta_f32      = nullptr;  // [M][H_V][R] sigmoid(beta_raw) in (0, 1)
    float*       T_scratch     = nullptr;  // >= gdp_wy_wmma_scratch_bytes(M, H_V) bytes, 16 B aligned
    size_t       scratch_bytes = 0;
    float*       state_f32     = nullptr;  // [H_V][DV][DK] in/out (FP32)
    float*       out_f32       = nullptr;  // [M][H_V][DV]
    int M    = 0;
    int H_QK = kHeads;
    int H_V  = kHeads;
    int DK   = kDk;
    int DV   = kDv;
};

// Optional W20-3 fully fused entrypoint arguments: fuses causal depthwise conv1d (k=4) + SiLU
// and decay/beta gate computation directly into Stage 1 and Stage 2+3, eliminating the
// 4.32 GiB/1K FP32 R+W round-trip on d_buf_qkv_. Optionally applies Mamba-2 z-gate + RMSNorm
// when z_gate_f32 != nullptr.
struct GdpWyWmmaFusedArgs {
    const float* qkv_raw        = nullptr;  // [M][C] pre-conv1d projection (immutable)
    const float* conv_w_f32     = nullptr;  // [C][4] depthwise conv1d weights
    float*       conv_state_f32 = nullptr;  // [C][3] rolling conv state (in/out if update_conv_state)
    const float* decay_raw      = nullptr;  // [M][H_V]
    const float* beta_raw       = nullptr;  // [M][H_V][R]
    const float* a_log          = nullptr;  // [H_V]
    const float* dt_bias        = nullptr;  // [H_V] (nullable)
    bool         has_decay_lower_bound = false;
    float        decay_lower_bound     = 0.0f;
    float        decay_shift           = 0.0f;
    float        gdp_cder_ratio        = 1.0f;
    const float* z_gate_f32     = nullptr;  // [M][H_V][DV] (nullable; if set, fuses gate+RMSNorm)
    const float* o_norm_w       = nullptr;  // [H_V][DV] (nullable; used when z_gate_f32 != nullptr)
    float        norm_eps       = kNormEps;
    bool         update_conv_state = true;
    float*       T_scratch      = nullptr;  // >= gdp_wy_wmma_scratch_bytes(M, H_V) bytes, 16 B aligned
    size_t       scratch_bytes  = 0;
    float*       state_f32      = nullptr;  // [H_V][DV][DK] in/out (FP32)
    float*       out_f32        = nullptr;  // [M][H_V][DV]
    int M    = 0;
    int H_QK = kHeads;
    int H_V  = kHeads;
    int DK   = kDk;
    int DV   = kDv;
};

// Wave-80 Pillar 1-D: Fused conv1d_silu_k4 + compute_gates + BF16/FP32 QKV BT=32 (N=96)
// Block-WY GDP-H3 prefill. Keeps per-(head, chunk) scratch slot unchanged at 89,600 B while
// cutting QKV HBM 4.00x (35.43 -> 8.86 GB/SB) and eliminating 128 kernel launches/SB.
inline constexpr size_t kBt32SlotBytes = 89600ULL;

struct GdpWyWmmaBt32FusedArgs {
    const uint16_t* qkv_bf16          = nullptr; // [M][C] raw BF16 QKV (when qkv_is_bf16)
    const float*    qkv_f32           = nullptr; // [M][C] FP32 QKV (raw if fuse_conv_gates else convolved)
    const float*    conv_w_f32        = nullptr; // [C][4] depthwise conv1d weights
    float*          conv_state_f32    = nullptr; // [C][3] rolling conv state (updated in-place if update_conv_state)
    const float*    decay_or_g_f32    = nullptr; // [M][H_V] decay_raw if fuse_conv_gates else g_f32
    const float*    beta_in_f32       = nullptr; // [M][H_V][R] beta_raw if fuse_conv_gates else beta_sig
    const float*    a_log_f32         = nullptr; // [H_V] (required if fuse_conv_gates)
    const float*    dt_bias_f32       = nullptr; // [H_V] optional (nullptr = 0 bias)
    float           decay_lower_bound = 0.0f;
    float           decay_shift       = 0.0f;
    float           gdp_cder_ratio    = 1.0f;
    bool            has_lower_bound   = false;
    bool            qkv_is_bf16       = true;
    bool            fuse_conv_gates   = true;
    bool            update_conv_state = true;
    float*          T_scratch         = nullptr; // >= kBt32SlotBytes (89,600 B), 16 B aligned
    size_t          scratch_bytes     = 0;
    float*          state_f32         = nullptr; // [H_V][DV][DK] in/out (FP32)
    float*          out_f32           = nullptr; // [M][H_V][DV]
    int             M                 = 0;       // >= 32, M % 16 == 0
    int             H_QK              = kHeads;
    int             H_V               = kHeads;
    int             DK                = kDk;
    int             DV                = kDv;
};

#if HF_GDP_WY_WMMA_HAS_HIP

// Stage 1: grid (ceil(M/16), H_V) x 256 threads; writes FP16 T|GP (4.5 KiB/slot) into T_scratch.
bool launch_gdp_wy_stage1_T(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept;
// Stage 2+3 fused: NEFON_GDP_WY_AFFINE_SCAN=1 takes priority for >256 chunks
// (also on both fused launchers). Otherwise uses the existing parallel chunked
// scan when NEFON_GDP_WY_PAR_SCAN!=0 and M>=512,
// otherwise single-pass grid (H_V * 4) x 256 threads. S0 resident in VGPRs, Split-FP16-3 WMMA.
bool launch_gdp_wy_stage23_fused_wmma(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept;
// Wave-100 P04 (Wall #3A): Compact 1,064-insn from_prep C*=16 path for already-convolved QKV + g + beta.
// 0-ULP mathematically identical to stage1_T + stage23_fused_wmma while avoiding the bloated 3,486-insn kernel.
bool launch_gdp_wy_wmma_c16_from_prep(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept;
// Optional additive fused conv1d_silu_k4 + compute_gates + WY-WMMA Stage1+Stage23 (+ optional norm).
bool launch_gdp_wy_fused_conv_gates_c16(const GdpWyWmmaFusedArgs& args, GdpWyWmmaStream_t stream) noexcept;
// Same fused path with QKV input supplied as packed BF16 [M][C] (uint16 bit pattern, 16 B aligned).
// BF16 values are widened losslessly to FP32 before conv1d/SiLU, so results are bit-identical to
// passing the same numeric values via args.qkv_raw (which is ignored here).
bool launch_gdp_wy_fused_conv_gates_c16_bf16(
    const GdpWyWmmaFusedArgs& args, const void* qkv_bf16, GdpWyWmmaStream_t stream) noexcept;
// Wave-64 Track 1: opt-in Full-WMMA BT=32 (N=96) Block-WY GDP-H3 prefill (M>=32, M%16==0).
bool launch_gdp_wy_wmma_bt32(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept;
bool launch_gdp_wy_wmma_bt32(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* T_scratch,
    size_t scratch_bytes,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    GdpWyWmmaStream_t stream) noexcept;
// W92-P1: Standalone FP16 QKV BT=32 Block-WY prefill (zero bt32_fused_bf16 recompute).
// Consumes packed FP16 [M][C] QKV (16 B aligned; q_dim/k_dim/C multiples of 4) and accumulates in FP32/WMMA.
bool launch_gdp_wy_wmma_bt32_fp16(
    const GdpWyWmmaArgs& args, const void* qkv_fp16, GdpWyWmmaStream_t stream) noexcept;
bool launch_gdp_wy_wmma_bt32_fp16(
    const void* qkv_fp16,
    const float* g_f32,
    const float* beta_f32,
    float* T_scratch,
    size_t scratch_bytes,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    GdpWyWmmaStream_t stream) noexcept;
// Wave-80 Pillar 1-D (implemented in nemochonk_gdp_wy_bt32_bf16.cu): fused conv1d+SiLU+gates
// + BF16/FP32 QKV BT=32 (N=96) Block-WY GDP-H3 prefill (M>=32, M%16==0).
bool launch_gdp_wy_wmma_bt32_fused(
    const GdpWyWmmaBt32FusedArgs& args, GdpWyWmmaStream_t stream) noexcept;

#else

// CPU-only stubs (no HIP device runtime linked): never launch, always report failure.
inline bool launch_gdp_wy_stage1_T(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_stage23_fused_wmma(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_fused_conv_gates_c16(const GdpWyWmmaFusedArgs& args, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_fused_conv_gates_c16_bf16(
    const GdpWyWmmaFusedArgs& args, const void* qkv_bf16, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)qkv_bf16;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_wmma_bt32(const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_wmma_bt32(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* T_scratch,
    size_t scratch_bytes,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    GdpWyWmmaStream_t stream) noexcept {
    (void)qkv_convolved;
    (void)g_f32;
    (void)beta_f32;
    (void)T_scratch;
    (void)scratch_bytes;
    (void)state_f32;
    (void)out_f32;
    (void)M;
    (void)H_QK;
    (void)H_V;
    (void)DK;
    (void)DV;
    (void)num_householder;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_wmma_bt32_fp16(
    const GdpWyWmmaArgs& args, const void* qkv_fp16, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)qkv_fp16;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_wmma_bt32_fp16(
    const void* qkv_fp16,
    const float* g_f32,
    const float* beta_f32,
    float* T_scratch,
    size_t scratch_bytes,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    GdpWyWmmaStream_t stream) noexcept {
    (void)qkv_fp16;
    (void)g_f32;
    (void)beta_f32;
    (void)T_scratch;
    (void)scratch_bytes;
    (void)state_f32;
    (void)out_f32;
    (void)M;
    (void)H_QK;
    (void)H_V;
    (void)DK;
    (void)DV;
    (void)num_householder;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_wmma_bt32_fused(
    const GdpWyWmmaBt32FusedArgs& args, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)stream;
    return false;
}

inline bool launch_gdp_wy_wmma_c16_from_prep(
    const GdpWyWmmaArgs& args, GdpWyWmmaStream_t stream) noexcept {
    (void)args;
    (void)stream;
    return false;
}

#endif  // HF_GDP_WY_WMMA_HAS_HIP

}  // namespace gdp_wy_wmma
}  // namespace nemochonk
}  // namespace hf
