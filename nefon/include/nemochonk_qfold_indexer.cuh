#pragma once

// ============================================================================
// Wave-28 #5: Q-FOLD-EXACT -- 4->1 Head-Folded Linear DSA Indexer
//             + Exact Certified Top-B Rescore for Core v7 512E-QAD
// ============================================================================
// Sources:
//   * `Linear Indexer` (arXiv:2612.38694, submitted 2026-12-23, ICLR 2027):
//     the DSA Lightning Indexer score
//         I(m, j) = sum_{h} w_{m,h} * ReLU(q_{m,h} . k_j)
//     becomes LINEAR once the head-wise ReLU is dropped, so all weighted query
//     heads fold into ONE vector computed once per query:
//         q_fold_m = sum_h w_{m,h} * q_{m,h},     L(m, j) = q_fold_m . k_j
//     Published: V4-Flash @256K indexer = 33.3% of prefill GPU busy time;
//     H20 direct mode 10.4x indexer speedup / 1.39x end-to-end TTFT;
//     V3.2 @128K 1.73x TTFT; candidate recall 81.0% @B=512 (91.3% attention
//     mass) and 99.0% @B=2048 (99.5% mass); B=4096 marginal.
//   * `DS-Web-1` Invention #1 `Q-FOLD-EXACT`
//     (C:\AI\scratch\ds41_web_scout1_speed_moe_rdna3.md, Part 3 Invention 1).
//
// Core v7 512E-QAD specialization (H = 4, NOT the paper's H = 64):
//   * 4 indexer query heads, D = 128, top_k = 2048.
//   * Keys are the engine's exact 72 B/tok WHT-128 INT4 `idx_k` rows:
//       bytes  0..63 : 128 unsigned 4-bit nibbles u_{j,d} in [0..15]
//       bytes 64..71 : 4 x IEEE-754 binary16 group-32 scales g_sc_{j,g}
//       dequantized  : k_{j,d} = (u_{j,d} - 7.5f) * g_sc_{j, d>>5}
//   * Stage 2 score is BIT-IDENTICAL to
//     `opus_k2::ref_score_quant_q_iu4_72b_cpu(q_bits = 12, ...)`
//     (this header calls that function verbatim -- 0 ULP by construction).
//   * WHT-128 is linear, so the engine's query rotation commutes with folding:
//     WHT(q_fold) = sum_h w_h WHT(q_h). Folding therefore needs NO weight
//     changes and no new model state.
//
// Why 4->1 still pays on gfx1100 even though H = 4 (not 64):
//   Stage-1 score FLOPs drop exactly 4x (4 query-head dot products -> 1), and
//   the Q12 3-plane `iu4` WMMA / `v_dot8_i32_iu4` issue count drops 4x with it.
//   With B = 4096 exact rescore at 128K the combined work is
//     (1/4) + (4 * 4096/65536) = 0.25 + 0.25 = 0.50 of the dense 4-head scan
//   for the score term, i.e. a 2x Stage-1+2 FLOP cut; with B = 2048 it is
//   0.25 + 0.125 = 0.375 (2.67x). The bigger practical win is VOLUME: the
//   exact 4-head ReLU rescore touches B rows instead of S rows, so the
//   `dsa = 37.4 ms/1K` bucket is attacked on both FLOPs and score traffic.
//   Projected (scout1 Invention 1): dsa 37.4 -> ~15-22 ms/1K, total prefill
//   221.1 -> ~199-209 ms/1K => ~4,800-5,050 tok/s (baseline 4,551).
//   [E] -- estimate; Wave-29 must A/B this on real gfx1100 hardware.
//
// TWO MODES, both provided here:
//
//   (0) Head set. The fold may use all 4 heads (paper-faithful) or only the
//       w_h > 0 heads. Since w_h * ReLU(a_h) <= 0 for w_h < 0, dropping the
//       negative heads keeps every bound below valid AND fixes the one regime
//       where plain folding collapses: a large-norm head with a negative
//       weight makes L chase `a_h << 0` while the exact score wants the
//       opposite. Measured here (`outlier+mixed-sign`, 128K): plain fold gives
//       ~1.5-8.8% Top-2048 recall at B = 2048..8192; the positive fold is the
//       only workable Fast-Linear configuration for that regime.
//
//   (1) Fast Linear Mode  -- paper-faithful. Top-B by the folded linear score
//       L(m, j) only, then exact 4-head ReLU Q12 rescore of the B candidates.
//       Approximate (ReLU is NOT mathematically removable); gate on recall.
//
//   (2) Certified Recall Mode -- Q-FOLD-EXACT's own contribution. Adds a
//       provable per-key residual envelope so the shortlist is a guaranteed
//       SUPERSET of the exact Top-K: ZERO false negatives.
//
//       Let a_h = q_h . k_j (dequantized Q12 query, dequantized INT4 key),
//           W   = sum_h w_h,   L = q_fold . k_j = sum_h w_h a_h,
//           S   = sum_h w_h ReLU(a_h)                 <-- the exact score.
//
//       Bound A (mean-centred, 1-Lipschitz ReLU). With any reference vector r
//       and b = r . k_j, |ReLU(b + e) - ReLU(b)| <= |e| gives
//           S <= W * ReLU(b) + (sum_h |w_h| * ||q_h - r||_2) * ||k_j||_2.
//       Choosing r = q_fold / W makes b = L / W and W * ReLU(L/W) collapse to
//           relu_term(L, W) = (W > 0) ? max(0, L) : (W < 0) ? min(0, L) : 0,
//       so  S <= relu_term(L, W) + Delta_q * ||k_j||_2,
//           Delta_q = sum_h |w_h| * ||q_h - q_fold/W||_2.      (exact, any sign)
//
//       Bound B (positive-part Cauchy-Schwarz). ReLU(x) - x = ReLU(-x), so
//           S = L + sum_h w_h ReLU(-a_h) <= L + (sum_{h: w_h > 0} w_h ||q_h||_2) * ||k_j||_2,
//       i.e.  S <= L + C_q^+ * ||k_j||_2.                      (exact, any sign)
//
//       Both hold for ALL head-weight signs, so UB = min(A, B) is valid and
//       strictly tighter than either. Bound A wins on correlated heads
//       (small ||q_h - q_fold/W||), Bound B wins on anti-correlated/outlier
//       heads where q_fold nearly cancels. The adversarial head distributions
//       in test_qfold_indexer_cpu.cpp exercise both regimes.
//
//       ||k_j||_2 is EXACT from the 72 B row with integer-only arithmetic:
//           v2i[g] = 4*sum_u2[g] - 60*sum_u[g] + 7200 = 4 * sum (u - 7.5)^2
//           ||k_g||_2 = 0.5 * |g_sc[g]| * sqrt(v2i[g]),  ||k||_2 = sqrt(sum_g ||k_g||_2^2)
//       (`opus_k2_twostage_upper_score_l2_cpu` stores 2x this as `k_l2[g]`;
//        the factor 2 there comes from its `2u - 15` formulation. The engine's
//        existing 8 B/key FP16 `k_l2` norm cache can be reused directly by
//        halving it -- see `qfold_key_l2_from_cached_kl2()`.)
//
//       Stage-1 is itself run in `iu4`, so the quantization of q_fold also has
//       to be covered. The per-group residual q_fold[g] - dequant(q_fold_u4[g])
//       is known EXACTLY at fold time, so its L2 norm df[g] is stored and
//           |L_exact - L_iu4| <= sum_g df[g] * ||k_g||_2 =: E_fold
//       is added to L before the envelope. That is far tighter than the L1
//       bound `opus_k2_max_q_err_bound_for_key_cpu` uses (sqrt(32) vs 32).
//
//       Certificate: shortlist = { j : UB(m, j) >= tau_lb(m) } where tau_lb is
//       ANY lower bound on the K-th largest exact score (e.g. the K-th exact
//       score of the Fast-Linear shortlist -- a valid bound since any K
//       distinct keys give one). Every excluded key has
//       S <= UB < tau_lb <= true K-th score, hence cannot be in the Top-K.
//       => 100.0% exact Top-K, 0 false negatives, verified per query.
//
// Design invariants:
//   * Header-only, C++20, namespace hf::nemochonk::qfold.
//   * Compiles clean under plain g++ -std=c++20 -O3 -Wall -Wextra -Werror
//     (no HIP) AND under hipcc/clang++ --offload-arch=gfx1100.
//   * Kernels are `static __global__` inside `qfold::kernels` so the header
//     stays multi-TU safe; wave32 only, 0/0 VGPR/SGPR spills, no `flat_load`
//     (SGPR-base `raw_buffer_load` via __builtin_amdgcn_make_buffer_rsrc).
//   * Reuses opus_k2's exact packing/scoring helpers -- NO duplicated score
//     math, so Stage-2 parity is structural, not tested-in.
//   * Adds NO new model weights and NO new per-layer state.
// ============================================================================

#include "nemochonk_opus_k2_int4_scan.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#define NEFON_QFOLD_HAS_HIP 1
#else
#define NEFON_QFOLD_HAS_HIP 0
#endif

#if NEFON_QFOLD_HAS_HIP
#include <hip/hip_runtime.h>
#endif

namespace hf {
namespace nemochonk {
namespace qfold {

namespace k2 = ::hf::nemochonk::opus_k2;

// ============================================================================
// Constants
// ============================================================================

inline constexpr int      kFoldHeads   = 1;                    // 4 -> 1 !
inline constexpr int      kIdxHeads    = k2::kIdxHeads;         // 4
inline constexpr int      kIdxDim      = k2::kIdxDim;           // 128
inline constexpr int      kIdxGroupSize= k2::kIdxGroupSize;     // 32
inline constexpr int      kIdxNumGroups= k2::kIdxNumGroups;     // 4
inline constexpr int      kIdxKTiles   = k2::kIdxKTiles;        // 8
inline constexpr int      kQBlockRows  = k2::kQBlockRows;       // 16
inline constexpr int      kWaveSize    = k2::kWaveSize;         // 32
inline constexpr int      kWavesPerWg  = k2::kWavesPerWg;       // 4
inline constexpr int      kBlockThreads= k2::kBlockThreads;     // 128
inline constexpr size_t   kIdxKRowBytes= k2::kIdxKRowBytesI4;   // 72
inline constexpr size_t   kIdxKNibbleBytes = k2::kIdxKNibbleBytes; // 64
inline constexpr int      kDefaultTopK = k2::kDefaultTopK;      // 2048

// Folded (1-head) packed query block sizes -- exactly 1/4 of the 4-head block.
inline constexpr int kFoldQ8BytesPerQBlock  = kFoldHeads * kIdxKTiles * kQBlockRows * 16; // 2,048 B
inline constexpr int kFoldQ12Plane0Bytes    = kFoldQ8BytesPerQBlock;                      // 2,048 B
inline constexpr int kFoldQ12Plane1Bytes    = kFoldHeads * kIdxKTiles * kQBlockRows * 8;  // 1,024 B
inline constexpr int kFoldQ12BytesPerQBlock = kFoldQ12Plane0Bytes + kFoldQ12Plane1Bytes;  // 3,072 B

static_assert(kFoldQ8BytesPerQBlock  * 4 == k2::kQ8BytesPerQBlock,  "fold Q8 block must be 1/4 of 4-head block");
static_assert(kFoldQ12BytesPerQBlock * 4 == k2::kQ12BytesPerQBlock, "fold Q12 block must be 1/4 of 4-head block");

// Shortlist sizes from the paper's recall table + scout1 Invention 1.
inline constexpr uint32_t kDefaultShortlistB = 4096u;   // 12.8x fewer rescore rows @128K
inline constexpr uint32_t kSafeShortlistB    = 6144u;   // quality-gated fallback
inline constexpr uint32_t kMaxShortlistB     = 65536u;

// Relative/absolute safety slack folded into every certified envelope term.
// Covers FP32 fmaf ordering between the CPU mirror, the WMMA kernel and the
// real-arithmetic bound derivation (same 1e-4 precedent as
// opus_k2_twostage_upper_score_l2_cpu's `e_g * (1.0f + 1e-4f)`).
inline constexpr float kSlackRel = 1e-4f;
inline constexpr float kSlackAbs = 1e-6f;

enum class QFoldMode : int {
    kFastLinear = 0,   // paper-faithful top-B by L, approximate
    kCertified  = 1,   // UB >= tau_lb superset, 0 false negatives
};

// Which heads enter the fold. kPositiveOnly drops the w_h < 0 heads, which is
// REQUIRED for usable recall whenever a large-norm head carries a negative
// weight (see qfold_fold_query_row_cpu and test case `outlier+mixed-sign`).
// All Core v7 envelope bounds stay valid under either choice.
enum class QFoldHeadSet : int {
    kAllHeads     = 0,
    kPositiveOnly = 1,
};

// ============================================================================
// Packed folded-query offsets (mirror of opus_k2::qn_q*_offset with h fixed 0)
// ============================================================================

inline constexpr size_t qf_q8_offset(size_t qb, int k, int r) noexcept {
    return qb * static_cast<size_t>(kFoldQ8BytesPerQBlock) +
           (static_cast<size_t>(k) * static_cast<size_t>(kQBlockRows) + static_cast<size_t>(r)) * 16ULL;
}

inline constexpr size_t qf_q12_p0_offset(size_t qb, int k, int r) noexcept {
    return qb * static_cast<size_t>(kFoldQ12BytesPerQBlock) +
           (static_cast<size_t>(k) * static_cast<size_t>(kQBlockRows) + static_cast<size_t>(r)) * 16ULL;
}

inline constexpr size_t qf_q12_p1_offset(size_t qb, int k, int r) noexcept {
    return qb * static_cast<size_t>(kFoldQ12BytesPerQBlock) +
           static_cast<size_t>(kFoldQ12Plane0Bytes) +
           (static_cast<size_t>(k) * static_cast<size_t>(kQBlockRows) + static_cast<size_t>(r)) * 8ULL;
}

inline constexpr size_t qf_qn_bytes_for_blocks(size_t n_qblocks, int q_bits) noexcept {
    return n_qblocks * static_cast<size_t>((q_bits == 8) ? kFoldQ8BytesPerQBlock : kFoldQ12BytesPerQBlock);
}

// ============================================================================
// Per-query folded metadata (host + device identical POD)
// ============================================================================

// 16 B / query, fully coalesced as float4.
struct alignas(16) QFoldQMeta {
    float w_sum   = 0.0f;   // sum_h w_h
    float delta_q = 0.0f;   // sum_h |w_h| * ||q_h - q_fold/W||_2        (Bound A)
    float c_q_pos = 0.0f;   // sum_{h: w_h > 0} w_h * ||q_h||_2          (Bound B)
    float l_abs   = 0.0f;   // sum_h |w_h| * ||q_h||_2  (diagnostic / r = 0 fallback)
};
static_assert(sizeof(QFoldQMeta) == 16, "QFoldQMeta must be 16 bytes");

// Exact per-group L2 norm of the q_fold INT4 quantization residual, 16 B/query.
struct alignas(16) QFoldResidual {
    float df[kIdxNumGroups] = {0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(QFoldResidual) == 16, "QFoldResidual must be 16 bytes");

using Cand = k2::OpusK2Cand;   // {uint32_t key; float score;} -- 8 B

// ============================================================================
// Small shared numerics
// ============================================================================

// Monotone upward rounding of a non-negative slack term.
NEFON_OPUS_K2_HD float qfold_slack_up(float x) noexcept {
    if (!(x > 0.0f)) return kSlackAbs;
    return x * (1.0f + kSlackRel) + kSlackAbs;
}

// W * ReLU(L / W), evaluated without the division (see Bound A above).
NEFON_OPUS_K2_HD float qfold_relu_term(float L, float w_sum) noexcept {
    if (w_sum > 0.0f) return (L > 0.0f) ? L : 0.0f;
    if (w_sum < 0.0f) return (L < 0.0f) ? L : 0.0f;
    return 0.0f;
}

// Forward declaration -- defined below next to the per-key L2 cache helpers.
NEFON_OPUS_K2_HD float qfold_certified_upper_core(
    float w_sum, float delta_q, float c_q_pos,
    const float df[kIdxNumGroups],
    float l_iu4,
    const float kg[kIdxNumGroups],
    float knorm) noexcept;

// Deterministic candidate ordering: score DESC, key ASC (engine-wide convention).
inline bool qfold_cand_better(const Cand& a, const Cand& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    return a.key < b.key;
}

// ============================================================================
// Exact key L2 norms from a 72 B idx_k row (integer-exact, CPU mirror)
// ============================================================================

// out_kg[g] = ||k_{j, group g}||_2 = 0.5 * |g_sc[g]| * sqrt(4*sum_u2 - 60*sum_u + 7200)
// Returns ||k_j||_2 = sqrt(sum_g out_kg[g]^2).
inline float qfold_key_group_l2_cpu(
    const uint8_t row_72b[k2::kIdxKRowBytesI4],
    float         out_kg[kIdxNumGroups]) noexcept
{
    float acc = 0.0f;
    for (int g = 0; g < kIdxNumGroups; ++g) {
        const uint16_t sc_bits = k2::load_u16_le_cpu(
            row_72b + kIdxKNibbleBytes + static_cast<size_t>(g) * 2ULL);
        const float g_sc = k2::f16_bits_to_f32_cpu(sc_bits);
        uint32_t sum_u = 0u, sum_u2 = 0u;
        for (int i = 0; i < kIdxGroupSize; ++i) {
            const int d = g * kIdxGroupSize + i;
            const uint32_t u = (static_cast<uint32_t>(row_72b[d >> 1]) >> ((d & 1) * 4)) & 0xFu;
            sum_u  += u;
            sum_u2 += u * u;
        }
        // 4 * sum (u - 7.5)^2; minimum 32 (all u in {7, 8}).
        const int32_t v2i = 4 * static_cast<int32_t>(sum_u2) -
                            60 * static_cast<int32_t>(sum_u) + 7200;
        const float kg = 0.5f * std::fabs(g_sc) *
                         std::sqrt(static_cast<float>(v2i > 32 ? v2i : 32));
        out_kg[g] = kg;
        acc = std::fmaf(kg, kg, acc);
    }
    return std::sqrt(acc);
}

// Bridge to the engine's existing 8 B/key FP16 `k_l2` cache, which stores the
// `||2u - 15||_2` form used by opus_k2_twostage_upper_score_l2_cpu (= 2x ours).
NEFON_OPUS_K2_HD float qfold_key_l2_from_cached_kl2(float cached_kl2_g) noexcept {
    return 0.5f * cached_kl2_g;
}

// ============================================================================
// Stage 1: 4 -> 1 head fold (exact CPU reference)
// ============================================================================
//
// Folds the 4 weighted Q12-dequantized query heads into one vector, packs it
// into the `iu4` WMMA layout, and emits the complete certified envelope state.
//
// CRITICAL: the fold is built from the DEQUANTIZED Q12 queries
// (q_deq[h][d] = q_int[h][d] * q_sc[h][g]) -- exactly the vectors the Stage-2
// reference `ref_score_quant_q_iu4_72b_cpu(q_bits = 12, ...)` effectively dots
// against the key. Folding raw FP32 queries instead would make the certified
// envelope bound the FP32 scorer, not the Q12 scorer the engine actually runs.
//
// `q_half_sc_base` / `q_bias_base` must already have been filled for this row
// by opus_k2::prep_query_row_i4_cpu (or the GPU prep kernel) with the SAME
// q_bits, because this routine reconstructs q_deq from the packed nibbles.
inline void qfold_fold_query_row_cpu(
    const uint8_t* qn4_base,          // packed 4-head queries (opus_k2 layout)
    const float*   q_half_sc_base,    // [M, 4, 4] = 0.5 * q_sc
    size_t         q_idx,
    int            q_bits,            // 8 or 12 (must match qn4_base)
    const float*   w_scaled_row,      // [4] signed scaled head weights
    int            fold_q_bits,       // 8 or 12 for the folded query
    bool           fold_positive_only,// true => fold only the w_h > 0 heads
    uint8_t*       qf_qn_base,        // out: folded packed nibbles
    float*         qf_half_sc_base,   // out: [M, 4] = 0.5 * qf_sc
    int32_t*       qf_bias_base,      // out: [M, 4] = -15 * qfsum
    QFoldQMeta*    qf_meta_base,      // out: [M]
    QFoldResidual* qf_resid_base,     // out: [M]
    float*         qf_fold_f32_out)   // optional out: [M, 128] folded FP32 query
    noexcept
{
    const size_t qb4 = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r   = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));

    // ---- 1. Reconstruct q_deq[4][128] bit-exactly from the packed nibbles ----
    float q_deq[kIdxHeads][kIdxDim];
    for (int h = 0; h < kIdxHeads; ++h) {
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const size_t meta_idx =
                (q_idx * static_cast<size_t>(kIdxHeads) + static_cast<size_t>(h)) *
                static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
            const float q_sc = 2.0f * q_half_sc_base[meta_idx];
            for (int sub = 0; sub < 2; ++sub) {
                const int k = g * 2 + sub;
                uint32_t hi[2], md[2], lo[2];
                if (q_bits == 8) {
                    const uint8_t* p = qn4_base + k2::qn_q8_offset(qb4, h, k, r);
                    hi[0] = k2::load_u32_le_cpu(p + 0);
                    hi[1] = k2::load_u32_le_cpu(p + 4);
                    md[0] = 0u; md[1] = 0u;
                    lo[0] = k2::load_u32_le_cpu(p + 8);
                    lo[1] = k2::load_u32_le_cpu(p + 12);
                } else {
                    const uint8_t* p0 = qn4_base + k2::qn_q12_p0_offset(qb4, h, k, r);
                    const uint8_t* p1 = qn4_base + k2::qn_q12_p1_offset(qb4, h, k, r);
                    hi[0] = k2::load_u32_le_cpu(p0 + 0);
                    hi[1] = k2::load_u32_le_cpu(p0 + 4);
                    md[0] = k2::load_u32_le_cpu(p0 + 8);
                    md[1] = k2::load_u32_le_cpu(p0 + 12);
                    lo[0] = k2::load_u32_le_cpu(p1 + 0);
                    lo[1] = k2::load_u32_le_cpu(p1 + 4);
                }
                for (int wi = 0; wi < 2; ++wi) {
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t sh = static_cast<uint32_t>(j * 4);
                        int32_t n_hi = static_cast<int32_t>((hi[wi] >> sh) & 0xFu);
                        if (n_hi >= 8) n_hi -= 16;
                        const int32_t n_md = static_cast<int32_t>((md[wi] >> sh) & 0xFu);
                        const int32_t n_lo = static_cast<int32_t>((lo[wi] >> sh) & 0xFu);
                        const int32_t qi = (q_bits == 8)
                            ? ((n_hi << 4) + n_lo)
                            : ((n_hi << 8) + (n_md << 4) + n_lo);
                        const int d = g * kIdxGroupSize + sub * 16 + wi * 8 + j;
                        q_deq[h][d] = static_cast<float>(qi) * q_sc;
                    }
                }
            }
        }
    }

    // ---- 2. q_fold = sum_h w_eff_h * q_deq_h (FP32, exact fold) ----
    // `fold_positive_only` drops the w_h < 0 heads. Those heads contribute
    // w_h * ReLU(a_h) <= 0 to the exact score, so S <= sum_{h: w_h>0} w_h ReLU(a_h)
    // and the whole Bound A / Bound B derivation goes through verbatim with
    // w_eff = max(0, w_h): W becomes W+ > 0, Delta_q becomes Delta_q+, and
    // C_q^+ is unchanged because it only ever summed the positive heads.
    // This matters a lot -- a large-norm head carrying a NEGATIVE weight makes
    // the plain fold chase `a_h` very negative, while the exact score wants
    // `a_h <= 0` AND the positive heads large: two different objectives.
    // Measured on the `outlier+mixed-sign` distribution of
    // test_qfold_indexer_cpu.cpp this is the difference between ~2% and
    // usable Top-2048 recall.
    float w_eff[kIdxHeads];
    for (int h = 0; h < kIdxHeads; ++h) {
        const float wv = w_scaled_row[h];
        w_eff[h] = (fold_positive_only && !(wv > 0.0f)) ? 0.0f : wv;
    }
    float q_fold[kIdxDim];
    for (int d = 0; d < kIdxDim; ++d) {
        float acc = 0.0f;
        for (int h = 0; h < kIdxHeads; ++h) {
            acc = std::fmaf(w_eff[h], q_deq[h][d], acc);
        }
        q_fold[d] = acc;
    }
    if (qf_fold_f32_out != nullptr) {
        std::memcpy(qf_fold_f32_out, q_fold, sizeof(q_fold));
    }

    // ---- 3. Certified envelope scalars (Bound A reference r = q_fold / W) ----
    float w_sum = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) w_sum += w_eff[h];

    const bool  have_r = std::isfinite(w_sum) && (w_sum != 0.0f);
    const float inv_w  = have_r ? (1.0f / w_sum) : 0.0f;

    float delta_q = 0.0f, c_q_pos = 0.0f, l_abs = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        double dev2 = 0.0, nrm2 = 0.0;
        for (int d = 0; d < kIdxDim; ++d) {
            const double qv = static_cast<double>(q_deq[h][d]);
            const double rv = have_r ? static_cast<double>(q_fold[d]) * static_cast<double>(inv_w) : 0.0;
            const double dv = qv - rv;
            dev2 += dv * dv;
            nrm2 += qv * qv;
        }
        const float dev = static_cast<float>(std::sqrt(dev2));
        const float nrm = static_cast<float>(std::sqrt(nrm2));
        const float aw  = std::fabs(w_eff[h]);
        delta_q = std::fmaf(aw, dev, delta_q);
        l_abs   = std::fmaf(aw, nrm, l_abs);
        if (w_scaled_row[h] > 0.0f) c_q_pos = std::fmaf(w_scaled_row[h], nrm, c_q_pos);
    }
    // r = q_fold / W is only usable when W != 0; otherwise Bound A degenerates to
    // r = 0 (relu_term == 0 and delta_q == l_abs), which this already encodes.
    if (!have_r) delta_q = l_abs;

    QFoldQMeta meta;
    meta.w_sum   = w_sum;
    meta.delta_q = delta_q;
    meta.c_q_pos = c_q_pos;
    meta.l_abs   = l_abs;
    qf_meta_base[q_idx] = meta;

    // ---- 4. Quantize + pack q_fold into the 1-head `iu4` WMMA layout ----
    const size_t qbf = q_idx / static_cast<size_t>(kQBlockRows);
    const int32_t qf_max   = (fold_q_bits == 8) ? 127 : 2047;
    const float   inv_qmax = 1.0f / static_cast<float>(qf_max);

    QFoldResidual resid;
    for (int g = 0; g < kIdxNumGroups; ++g) {
        const int d0 = g * kIdxGroupSize;
        float amax = 0.0f;
        for (int i = 0; i < kIdxGroupSize; ++i) {
            const float v = q_fold[d0 + i];
            const float a = std::isfinite(v) ? std::fabs(v) : 0.0f;
            if (a > amax) amax = a;
        }
        const float qf_sc  = (amax > 0.0f) ? (amax * inv_qmax) : 0.0f;
        const float inv_sc = (qf_sc > 0.0f) ? (1.0f / qf_sc) : 0.0f;
        qf_half_sc_base[q_idx * static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g)] =
            0.5f * qf_sc;

        int32_t qfsum = 0;
        double  res2  = 0.0;
        for (int sub = 0; sub < 2; ++sub) {
            const int k = g * 2 + sub;
            uint32_t hi0 = 0u, hi1 = 0u, mid0 = 0u, mid1 = 0u, lo0 = 0u, lo1 = 0u;
            for (int i = 0; i < 16; ++i) {
                const int   d  = d0 + sub * 16 + i;
                const float vf = q_fold[d];
                int32_t qi = 0;
                if (inv_sc > 0.0f && std::isfinite(vf)) {
                    const float scaled = std::rintf(vf * inv_sc);
                    if (scaled >= static_cast<float>(qf_max))       qi = qf_max;
                    else if (scaled <= static_cast<float>(-qf_max)) qi = -qf_max;
                    else qi = static_cast<int32_t>(scaled);
                }
                qfsum += qi;
                const double rdiff = static_cast<double>(vf) -
                                     static_cast<double>(qi) * static_cast<double>(qf_sc);
                res2 += rdiff * rdiff;

                const uint32_t sh   = static_cast<uint32_t>((i & 7) * 4);
                const uint32_t bits = static_cast<uint32_t>(qi);
                if (fold_q_bits == 8) {
                    const uint32_t nb_hi = (bits >> 4) & 0xFu;
                    const uint32_t nb_lo = bits & 0xFu;
                    if (i < 8) { hi0 |= nb_hi << sh; lo0 |= nb_lo << sh; }
                    else       { hi1 |= nb_hi << sh; lo1 |= nb_lo << sh; }
                } else {
                    const uint32_t nb_hi  = (bits >> 8) & 0xFu;
                    const uint32_t nb_mid = (bits >> 4) & 0xFu;
                    const uint32_t nb_lo  = bits & 0xFu;
                    if (i < 8) { hi0  |= nb_hi << sh; mid0 |= nb_mid << sh; lo0 |= nb_lo << sh; }
                    else       { hi1  |= nb_hi << sh; mid1 |= nb_mid << sh; lo1 |= nb_lo << sh; }
                }
            }
            if (fold_q_bits == 8) {
                uint8_t* p = qf_qn_base + qf_q8_offset(qbf, k, r);
                k2::store_u32_le_cpu(p +  0, hi0);
                k2::store_u32_le_cpu(p +  4, hi1);
                k2::store_u32_le_cpu(p +  8, lo0);
                k2::store_u32_le_cpu(p + 12, lo1);
            } else {
                uint8_t* p0 = qf_qn_base + qf_q12_p0_offset(qbf, k, r);
                uint8_t* p1 = qf_qn_base + qf_q12_p1_offset(qbf, k, r);
                k2::store_u32_le_cpu(p0 +  0, hi0);
                k2::store_u32_le_cpu(p0 +  4, hi1);
                k2::store_u32_le_cpu(p0 +  8, mid0);
                k2::store_u32_le_cpu(p0 + 12, mid1);
                k2::store_u32_le_cpu(p1 +  0, lo0);
                k2::store_u32_le_cpu(p1 +  4, lo1);
            }
        }
        qf_bias_base[q_idx * static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g)] = -15 * qfsum;
        resid.df[g] = static_cast<float>(std::sqrt(res2));
    }
    qf_resid_base[q_idx] = resid;
}

// Convenience wrapper: prep the 4-head query rows with opus_k2 AND fold them.
// `qn4`/`q_half_sc4`/`q_bias4` are the standard opus_k2 prep outputs (needed by
// the Stage-2 exact rescore); the qf_* outputs drive Stage 1.
inline void qfold_prep_and_fold_cpu(
    const float*   iq,                // [M, 4, 128] FP32 WHT-128 indexer queries
    const float*   iw_scaled,         // [M, 4]
    int            M,
    int            q_bits,
    int            fold_q_bits,
    bool           fold_positive_only,
    uint8_t*       qn4,
    float*         q_half_sc4,
    int32_t*       q_bias4,
    uint8_t*       qf_qn,
    float*         qf_half_sc,
    int32_t*       qf_bias,
    QFoldQMeta*    qf_meta,
    QFoldResidual* qf_resid,
    float*         qf_fold_f32) noexcept
{
    for (int m = 0; m < M; ++m) {
        k2::prep_query_row_i4_cpu(
            iq + static_cast<size_t>(m) * kIdxHeads * kIdxDim,
            static_cast<size_t>(m), q_bits, qn4, q_half_sc4, q_bias4);
    }
    for (int m = 0; m < M; ++m) {
        qfold_fold_query_row_cpu(
            qn4, q_half_sc4, static_cast<size_t>(m), q_bits,
            iw_scaled + static_cast<size_t>(m) * kIdxHeads,
            fold_q_bits, fold_positive_only,
            qf_qn, qf_half_sc, qf_bias, qf_meta, qf_resid,
            (qf_fold_f32 != nullptr) ? (qf_fold_f32 + static_cast<size_t>(m) * kIdxDim) : nullptr);
    }
}

// ============================================================================
// Stage 1: folded linear proxy score L(m, j) -- exact CPU mirror of the kernel
// ============================================================================
//
// Identical Horner `iu4` integer pipeline as opus_k2's 4-head scorer, but with
// ONE head and NO ReLU and NO head weight (the weights are already inside
// q_fold). 1/4 of the WMMA issue count, 1/4 of the LDS query footprint.
inline float qfold_linear_score_cpu(
    size_t         q_idx,
    int            fold_q_bits,
    const uint8_t* qf_qn_base,
    const float*   qf_half_sc_base,
    const int32_t* qf_bias_base,
    const uint8_t  row_72b[k2::kIdxKRowBytesI4]) noexcept
{
    const size_t qb = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r  = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));

    const uint32_t sc01 = k2::load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 0);
    const uint32_t sc23 = k2::load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 4);
    const float g_sc[4] = {
        k2::f16_bits_to_f32_cpu(static_cast<uint16_t>(sc01 & 0xFFFFu)),
        k2::f16_bits_to_f32_cpu(static_cast<uint16_t>(sc01 >> 16)),
        k2::f16_bits_to_f32_cpu(static_cast<uint16_t>(sc23 & 0xFFFFu)),
        k2::f16_bits_to_f32_cpu(static_cast<uint16_t>(sc23 >> 16)),
    };

    float acc = 0.0f;
    for (int g = 0; g < kIdxNumGroups; ++g) {
        const size_t meta_idx = q_idx * static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
        int32_t c_hi = 0, c_mid = 0, c_lo = 0;
        for (int sub = 0; sub < 2; ++sub) {
            const int k = g * 2 + sub;
            const uint32_t k0 = k2::load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 0);
            const uint32_t k1 = k2::load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 4);
            if (fold_q_bits == 8) {
                const uint8_t* p = qf_qn_base + qf_q8_offset(qb, k, r);
                c_hi += k2::iu4_dot16_cpu(k0, k1, k2::load_u32_le_cpu(p + 0), k2::load_u32_le_cpu(p + 4), true);
                c_lo += k2::iu4_dot16_cpu(k0, k1, k2::load_u32_le_cpu(p + 8), k2::load_u32_le_cpu(p + 12), false);
            } else {
                const uint8_t* p0 = qf_qn_base + qf_q12_p0_offset(qb, k, r);
                const uint8_t* p1 = qf_qn_base + qf_q12_p1_offset(qb, k, r);
                c_hi  += k2::iu4_dot16_cpu(k0, k1, k2::load_u32_le_cpu(p0 + 0),  k2::load_u32_le_cpu(p0 + 4),  true);
                c_mid += k2::iu4_dot16_cpu(k0, k1, k2::load_u32_le_cpu(p0 + 8),  k2::load_u32_le_cpu(p0 + 12), false);
                c_lo  += k2::iu4_dot16_cpu(k0, k1, k2::load_u32_le_cpu(p1 + 0),  k2::load_u32_le_cpu(p1 + 4),  false);
            }
        }
        int32_t c = 0;
        if (fold_q_bits == 8) {
            c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_lo;
        } else {
            c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_mid;
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4) + c_lo;
        }
        c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + qf_bias_base[meta_idx];
        const float c_scaled = static_cast<float>(c) * qf_half_sc_base[meta_idx];
        acc = std::fmaf(c_scaled, g_sc[g], acc);
    }
    return acc;
}

// Unquantized FP32 folded linear score -- used to measure the iu4 fold error.
inline float qfold_linear_score_fp32_cpu(
    const float   q_fold[kIdxDim],
    const uint8_t row_72b[k2::kIdxKRowBytesI4]) noexcept
{
    float total = 0.0f;
    for (int g = 0; g < kIdxNumGroups; ++g) {
        const float g_sc = k2::f16_bits_to_f32_cpu(
            k2::load_u16_le_cpu(row_72b + kIdxKNibbleBytes + static_cast<size_t>(g) * 2ULL));
        const int base = g * kIdxGroupSize;
        float gdot = 0.0f;
        for (int i = 0; i < kIdxGroupSize; ++i) {
            const int d = base + i;
            const uint32_t u = (static_cast<uint32_t>(row_72b[d >> 1]) >> ((d & 1) * 4)) & 0xFu;
            gdot = std::fmaf(q_fold[d], (static_cast<float>(u) - 7.5f), gdot);
        }
        total = std::fmaf(gdot, g_sc, total);
    }
    return total;
}

// ============================================================================
// Stage 2: exact 4-head ReLU Q12 score (0 ULP -- literally opus_k2's scorer)
// ============================================================================

inline float qfold_exact_cpu(
    size_t         q_idx,
    int            q_bits,
    const uint8_t* qn4_base,
    const float*   q_half_sc_base,
    const int32_t* q_bias_base,
    const float*   w_scaled_row,
    const uint8_t  row_72b[k2::kIdxKRowBytesI4]) noexcept
{
    return k2::ref_score_quant_q_iu4_72b_cpu(
        q_idx, q_bits, qn4_base, q_half_sc_base, q_bias_base, w_scaled_row, row_72b);
}

// ============================================================================
// Certified Recall Mode: provable upper bound on the exact 4-head ReLU score
// ============================================================================
//
//   UB(m, j) = min( relu_term(L_hi, W) + Delta_q * ||k_j||_2 ,     (Bound A)
//                   L_hi               + C_q^+   * ||k_j||_2 )     (Bound B)
//   L_hi     = L_iu4 + E_fold,   E_fold = sum_g df[g] * ||k_{j,g}||_2
//
// Both bounds are monotone non-decreasing in L, so substituting the upward
// L envelope L_hi is safe. Returns +inf (fail-closed) on non-finite inputs.
inline float qfold_certified_upper_cpu(
    const QFoldQMeta&    meta,
    const QFoldResidual& resid,
    float                l_iu4,
    const uint8_t        row_72b[k2::kIdxKRowBytesI4],
    bool*                out_bad = nullptr) noexcept
{
    float kg[kIdxNumGroups];
    const float knorm = qfold_key_group_l2_cpu(row_72b, kg);

    bool bad = !std::isfinite(l_iu4) || !std::isfinite(knorm) ||
               !std::isfinite(meta.w_sum) || !std::isfinite(meta.delta_q) ||
               !std::isfinite(meta.c_q_pos);

    float e_fold = 0.0f;
    for (int g = 0; g < kIdxNumGroups; ++g) {
        if (!std::isfinite(resid.df[g]) || !std::isfinite(kg[g]) || resid.df[g] < 0.0f) {
            bad = true;
            break;
        }
        e_fold = std::fmaf(resid.df[g], kg[g], e_fold);
    }
    if (bad) {
        if (out_bad != nullptr) *out_bad = true;
        return std::numeric_limits<float>::infinity();
    }

    (void)e_fold;  // recomputed identically inside qfold_certified_upper_core
    const float ub = qfold_certified_upper_core(
        meta.w_sum, meta.delta_q, meta.c_q_pos, resid.df, l_iu4, kg, knorm);

    if (!std::isfinite(ub)) {
        if (out_bad != nullptr) *out_bad = true;
        return std::numeric_limits<float>::infinity();
    }
    if (out_bad != nullptr) *out_bad = false;
    return ub;
}

// ============================================================================
// Full host-side pipelines (deterministic reference for Wave-29 GPU parity)
// ============================================================================

struct QFoldScanResult {
    std::vector<Cand> topk;              // exactly min(topk, n_valid) entries, score DESC / key ASC
    uint32_t          n_screened  = 0;   // keys that entered Stage 1
    uint32_t          n_rescored  = 0;   // keys that got the exact 4-head Stage 2
    uint32_t          n_shortlist = 0;   // |C_B| actually produced
    float             tau_lb      = -std::numeric_limits<float>::infinity();
    float             ub_excluded_max = -std::numeric_limits<float>::infinity();
    bool              certified   = false; // true => provably the exact Top-K
    bool              bad         = false; // envelope fail-closed somewhere
};

// Ground truth: exact 4-head ReLU Q12 score over EVERY visible key.
inline QFoldScanResult qfold_exact_scan_cpu(
    size_t         q_idx,
    int            q_bits,
    const uint8_t* qn4_base,
    const float*   q_half_sc_base,
    const int32_t* q_bias_base,
    const float*   w_scaled_row,
    const uint8_t* idx_k_i4,
    uint32_t       key_base,
    uint32_t       n_keys,
    int            topk)
{
    QFoldScanResult out;
    std::vector<Cand> all;
    all.reserve(n_keys);
    for (uint32_t t = 0; t < n_keys; ++t) {
        const uint32_t j = key_base + t;
        const float s = qfold_exact_cpu(
            q_idx, q_bits, qn4_base, q_half_sc_base, q_bias_base, w_scaled_row,
            idx_k_i4 + static_cast<size_t>(j) * kIdxKRowBytes);
        all.push_back(Cand{j, s});
    }
    out.n_screened = n_keys;
    out.n_rescored = n_keys;
    out.n_shortlist = n_keys;
    const size_t want = std::min<size_t>(static_cast<size_t>(topk), all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<ptrdiff_t>(want), all.end(), qfold_cand_better);
    out.topk.assign(all.begin(), all.begin() + static_cast<ptrdiff_t>(want));
    out.certified = true;
    return out;
}

// Fast Linear Mode (paper-faithful): top-B by the folded linear score L, then
// exact 4-head ReLU Q12 rescore of just those B rows -> final top-K.
// Also reports whether the fixed-B shortlist happened to be certifiable
// (UB of the best EXCLUDED key < the K-th exact score of the shortlist).
inline QFoldScanResult qfold_linear_rescore_cpu(
    size_t               q_idx,
    int                  q_bits,
    int                  fold_q_bits,
    const uint8_t*       qn4_base,
    const float*         q_half_sc_base,
    const int32_t*       q_bias_base,
    const uint8_t*       qf_qn_base,
    const float*         qf_half_sc_base,
    const int32_t*       qf_bias_base,
    const QFoldQMeta&    meta,
    const QFoldResidual& resid,
    const float*         w_scaled_row,
    const uint8_t*       idx_k_i4,
    uint32_t             key_base,
    uint32_t             n_keys,
    int                  topk,
    uint32_t             shortlist_b,
    bool                 want_certificate = true)
{
    QFoldScanResult out;
    const uint32_t B = std::min<uint32_t>(std::max<uint32_t>(shortlist_b, static_cast<uint32_t>(topk)), n_keys);

    // ---- Stage 1: linear screen ----
    std::vector<Cand> lin;
    lin.reserve(n_keys);
    for (uint32_t t = 0; t < n_keys; ++t) {
        const uint32_t j = key_base + t;
        const float l = qfold_linear_score_cpu(
            q_idx, fold_q_bits, qf_qn_base, qf_half_sc_base, qf_bias_base,
            idx_k_i4 + static_cast<size_t>(j) * kIdxKRowBytes);
        lin.push_back(Cand{j, l});
    }
    out.n_screened = n_keys;
    std::partial_sort(lin.begin(), lin.begin() + static_cast<ptrdiff_t>(B), lin.end(), qfold_cand_better);

    // ---- Stage 2: exact 4-head ReLU Q12 rescore on the shortlist only ----
    std::vector<Cand> resc;
    resc.reserve(B);
    for (uint32_t i = 0; i < B; ++i) {
        const uint32_t j = lin[i].key;
        const float s = qfold_exact_cpu(
            q_idx, q_bits, qn4_base, q_half_sc_base, q_bias_base, w_scaled_row,
            idx_k_i4 + static_cast<size_t>(j) * kIdxKRowBytes);
        resc.push_back(Cand{j, s});
    }
    out.n_rescored  = B;
    out.n_shortlist = B;

    const size_t want = std::min<size_t>(static_cast<size_t>(topk), resc.size());
    std::partial_sort(resc.begin(), resc.begin() + static_cast<ptrdiff_t>(want), resc.end(), qfold_cand_better);
    out.topk.assign(resc.begin(), resc.begin() + static_cast<ptrdiff_t>(want));
    out.tau_lb = out.topk.empty() ? -std::numeric_limits<float>::infinity() : out.topk.back().score;

    // ---- Optional certificate over the EXCLUDED keys ----
    if (want_certificate && B < n_keys) {
        float worst = -std::numeric_limits<float>::infinity();
        bool  bad   = false;
        for (uint32_t i = B; i < n_keys; ++i) {
            bool b = false;
            const uint32_t j = lin[i].key;
            const float ub = qfold_certified_upper_cpu(
                meta, resid, lin[i].score,
                idx_k_i4 + static_cast<size_t>(j) * kIdxKRowBytes, &b);
            if (b) { bad = true; break; }
            if (ub > worst) worst = ub;
        }
        out.bad = bad;
        out.ub_excluded_max = worst;
        out.certified = (!bad) && (worst < out.tau_lb);
    } else if (B >= n_keys) {
        out.certified = true;
        out.ub_excluded_max = -std::numeric_limits<float>::infinity();
    }
    return out;
}

// Certified Recall Mode: 0 false negatives, BY CONSTRUCTION.
//
//   1. Fast-Linear shortlist of size `warm_b` -> exact rescore -> tau_lb =
//      its K-th exact score. Any K distinct keys yield a valid lower bound on
//      the true K-th largest, so tau_lb <= true tau.
//   2. One cheap folded `iu4` pass over ALL keys computing UB(m, j); keep every
//      key with UB >= tau_lb. Excluded keys satisfy S <= UB < tau_lb <= true tau
//      and therefore CANNOT be in the exact Top-K.
//   3. Exact 4-head ReLU Q12 rescore of the (already warm) shortlist union.
//
// Result is bit-identical to qfold_exact_scan_cpu's Top-K while rescoring only
// |C| << S rows. `out.certified` is always true unless the envelope
// fail-closed (`out.bad`), in which case the caller must use the dense path.
inline QFoldScanResult qfold_certified_scan_cpu(
    size_t               q_idx,
    int                  q_bits,
    int                  fold_q_bits,
    const uint8_t*       qn4_base,
    const float*         q_half_sc_base,
    const int32_t*       q_bias_base,
    const uint8_t*       qf_qn_base,
    const float*         qf_half_sc_base,
    const int32_t*       qf_bias_base,
    const QFoldQMeta&    meta,
    const QFoldResidual& resid,
    const float*         w_scaled_row,
    const uint8_t*       idx_k_i4,
    uint32_t             key_base,
    uint32_t             n_keys,
    int                  topk,
    uint32_t             warm_b)
{
    QFoldScanResult out;
    const uint32_t B = std::min<uint32_t>(std::max<uint32_t>(warm_b, static_cast<uint32_t>(topk)), n_keys);

    // ---- Stage 1 pass: folded linear score for every key (kept for reuse) ----
    std::vector<float> lin(n_keys);
    std::vector<Cand>  lin_c;
    lin_c.reserve(n_keys);
    for (uint32_t t = 0; t < n_keys; ++t) {
        const uint32_t j = key_base + t;
        const float l = qfold_linear_score_cpu(
            q_idx, fold_q_bits, qf_qn_base, qf_half_sc_base, qf_bias_base,
            idx_k_i4 + static_cast<size_t>(j) * kIdxKRowBytes);
        lin[t] = l;
        lin_c.push_back(Cand{j, l});
    }
    out.n_screened = n_keys;

    // ---- Warm tau_lb from the top-B linear shortlist ----
    std::partial_sort(lin_c.begin(), lin_c.begin() + static_cast<ptrdiff_t>(B), lin_c.end(), qfold_cand_better);
    std::vector<Cand> warm;
    warm.reserve(B);
    for (uint32_t i = 0; i < B; ++i) {
        const uint32_t j = lin_c[i].key;
        warm.push_back(Cand{j, qfold_exact_cpu(
            q_idx, q_bits, qn4_base, q_half_sc_base, q_bias_base, w_scaled_row,
            idx_k_i4 + static_cast<size_t>(j) * kIdxKRowBytes)});
    }
    const size_t want = std::min<size_t>(static_cast<size_t>(topk), warm.size());
    std::partial_sort(warm.begin(), warm.begin() + static_cast<ptrdiff_t>(want), warm.end(), qfold_cand_better);
    const float tau_lb = (want == 0) ? -std::numeric_limits<float>::infinity()
                                     : warm[want - 1].score;
    out.tau_lb = tau_lb;

    // ---- Certified superset screen ----
    std::vector<uint8_t> in_warm(n_keys, 0u);
    for (uint32_t i = 0; i < B; ++i) in_warm[lin_c[i].key - key_base] = 1u;

    std::vector<Cand> final_set(warm.begin(), warm.end());
    bool bad = false;
    for (uint32_t t = 0; t < n_keys && !bad; ++t) {
        if (in_warm[t]) continue;                       // already exactly scored
        const uint32_t j = key_base + t;
        const uint8_t* row = idx_k_i4 + static_cast<size_t>(j) * kIdxKRowBytes;
        bool b = false;
        const float ub = qfold_certified_upper_cpu(meta, resid, lin[t], row, &b);
        if (b) { bad = true; break; }
        if (!(ub >= tau_lb)) continue;                  // provably not in Top-K
        final_set.push_back(Cand{j, qfold_exact_cpu(
            q_idx, q_bits, qn4_base, q_half_sc_base, q_bias_base, w_scaled_row, row)});
    }
    out.bad = bad;
    out.n_shortlist = static_cast<uint32_t>(final_set.size());
    out.n_rescored  = static_cast<uint32_t>(final_set.size());
    if (bad) {
        out.certified = false;
        return out;
    }

    const size_t fwant = std::min<size_t>(static_cast<size_t>(topk), final_set.size());
    std::partial_sort(final_set.begin(), final_set.begin() + static_cast<ptrdiff_t>(fwant),
                      final_set.end(), qfold_cand_better);
    out.topk.assign(final_set.begin(), final_set.begin() + static_cast<ptrdiff_t>(fwant));
    out.certified = true;
    return out;
}

// ============================================================================
// Per-key group L2 norm cache (8 B/key, 4 x FP16) -- the envelope's only extra
// per-key state. Mirrors the engine's existing `k_l2` cache (which stores 2x
// these values); see qfold_key_l2_from_cached_kl2().
// ============================================================================

inline void qfold_build_key_l2_cache_cpu(
    const uint8_t* idx_k_i4,
    uint32_t       key_base,
    uint32_t       n_keys,
    uint16_t*      out_f16)   // [n_keys, 4]
    noexcept
{
    for (uint32_t t = 0; t < n_keys; ++t) {
        float kg[kIdxNumGroups];
        (void)qfold_key_group_l2_cpu(
            idx_k_i4 + static_cast<size_t>(key_base + t) * kIdxKRowBytes, kg);
        for (int g = 0; g < kIdxNumGroups; ++g) {
            // Round UP to binary16 so the cached norm stays a valid upper bound.
            uint16_t h = k2::f32_to_f16_bits_cpu(kg[g]);
            if (k2::f16_bits_to_f32_cpu(h) < kg[g] && (h & 0x7C00u) != 0x7C00u) ++h;
            out_f16[static_cast<size_t>(t) * kIdxNumGroups + static_cast<size_t>(g)] = h;
        }
    }
}

// Core certified envelope, given the per-group key norms (host or device).
//   kg[g]  = ||k_{j, group g}||_2   (upper bound ok)
//   knorm  = ||k_j||_2              (upper bound ok)
NEFON_OPUS_K2_HD float qfold_certified_upper_core(
    float w_sum, float delta_q, float c_q_pos,
    const float df[kIdxNumGroups],
    float l_iu4,
    const float kg[kIdxNumGroups],
    float knorm) noexcept
{
    float e_fold = 0.0f;
    for (int g = 0; g < kIdxNumGroups; ++g) {
#if defined(__HIP_DEVICE_COMPILE__)
        e_fold = __builtin_fmaf(df[g], kg[g], e_fold);
#else
        e_fold = std::fmaf(df[g], kg[g], e_fold);
#endif
    }
    const float l_abs_sl = (l_iu4 < 0.0f ? -l_iu4 : l_iu4) * kSlackRel;
    const float l_hi = l_iu4 + qfold_slack_up(e_fold) + qfold_slack_up(l_abs_sl);
    const float ub_a = qfold_relu_term(l_hi, w_sum) + qfold_slack_up(delta_q * knorm);
    const float ub_b = l_hi + qfold_slack_up(c_q_pos * knorm);
    return (ub_a < ub_b) ? ub_a : ub_b;
}

// ============================================================================
// Real gfx1100 HIP kernels (wave32, iu4 WMMA / v_dot8, SGPR-base buffer loads)
// ============================================================================

#if NEFON_QFOLD_HAS_HIP

#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__))
#define NEFON_QFOLD_RDNA3_WMMA 1
#else
#define NEFON_QFOLD_RDNA3_WMMA 0
#endif

#if defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b128) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define NEFON_QFOLD_HAS_BUF_RSRC 1
#else
#define NEFON_QFOLD_HAS_BUF_RSRC 0
#endif

namespace kernels {

using qf_i2    = int32_t  __attribute__((ext_vector_type(2)));
using qf_i8    = int32_t  __attribute__((ext_vector_type(8)));
using qf_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using qf_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

// ---- SGPR-base raw_buffer_load resource (0 flat_load in the key sweep) ------
#if NEFON_QFOLD_HAS_BUF_RSRC
using qf_gptr_u8 = const uint8_t __attribute__((address_space(1)))*;
struct QFBufRsrc { __amdgpu_buffer_rsrc_t rsrc; };

__device__ __forceinline__ QFBufRsrc qf_make_buf_rsrc(const uint8_t* p) {
    const uint64_t a  = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    const qf_gptr_u8 gp = reinterpret_cast<qf_gptr_u8>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    QFBufRsrc out;
    out.rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint8_t __attribute__((address_space(1)))*>(gp),
        0, 0xFFFFFFFFu, 0x31004000u);
    return out;
}
__device__ __forceinline__ uint2 qf_buf_ld_b64(QFBufRsrc r, uint32_t off) {
    const qf_u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(r.rsrc, off, 0, 0);
    return make_uint2(v.x, v.y);
}
__device__ __forceinline__ uint4 qf_buf_ld_b128(QFBufRsrc r, uint32_t off) {
    const qf_u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r.rsrc, off, 0, 0);
    return make_uint4(v.x, v.y, v.z, v.w);
}
#else
struct alignas(8) QFU4A8 { uint32_t x, y, z, w; };
struct QFBufRsrc { const uint8_t* ptr; };
__device__ __forceinline__ QFBufRsrc qf_make_buf_rsrc(const uint8_t* p) { return QFBufRsrc{p}; }
__device__ __forceinline__ uint2 qf_buf_ld_b64(QFBufRsrc r, uint32_t off) {
    return *reinterpret_cast<const uint2*>(r.ptr + off);
}
__device__ __forceinline__ uint4 qf_buf_ld_b128(QFBufRsrc r, uint32_t off) {
    const QFU4A8 v = *reinterpret_cast<const QFU4A8*>(r.ptr + off);
    return make_uint4(v.x, v.y, v.z, v.w);
}
#endif

__device__ __forceinline__ float qf_f16_bits_to_f32(uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ uint32_t qf_read_u32_from_lane(uint32_t v, int lane) {
#if NEFON_QFOLD_RDNA3_WMMA
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(lane << 2, static_cast<int>(v)));
#else
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), lane, 32));
#endif
}

__device__ __forceinline__ float qf_read_f32_from_lane(float v, int lane) {
    return __uint_as_float(qf_read_u32_from_lane(__float_as_uint(v), lane));
}

// ---- iu4 scalar fallback (also the non-RDNA3 WMMA emulation path) ----------
__device__ __forceinline__ int32_t qf_iu4_dot16_scalar(
    uint32_t k0, uint32_t k1, uint32_t q0, uint32_t q1, bool q_signed)
{
    int32_t acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t sh = static_cast<uint32_t>(i * 4);
        const int32_t ku0 = static_cast<int32_t>((k0 >> sh) & 0xFu);
        const int32_t ku1 = static_cast<int32_t>((k1 >> sh) & 0xFu);
        int32_t qv0 = static_cast<int32_t>((q0 >> sh) & 0xFu);
        int32_t qv1 = static_cast<int32_t>((q1 >> sh) & 0xFu);
        if (q_signed) {
            if (qv0 >= 8) qv0 -= 16;
            if (qv1 >= 8) qv1 -= 16;
        }
        acc += ku0 * qv0 + ku1 * qv1;
    }
    return acc;
}

// v_dot8_i32_iu4 (2 issues = 16 int4 MACs) -- used by the M=1/decode fold path.
template <bool Q_SIGNED>
__device__ __forceinline__ int32_t qf_iu4_dot16(uint32_t k0, uint32_t k1, uint32_t q0, uint32_t q1) {
#if NEFON_QFOLD_RDNA3_WMMA && __has_builtin(__builtin_amdgcn_sudot8)
    const int32_t c0 = __builtin_amdgcn_sudot8(
        false, static_cast<int32_t>(k0), Q_SIGNED, static_cast<int32_t>(q0), 0, false);
    return __builtin_amdgcn_sudot8(
        false, static_cast<int32_t>(k1), Q_SIGNED, static_cast<int32_t>(q1), c0, false);
#else
    return qf_iu4_dot16_scalar(k0, k1, q0, q1, Q_SIGNED);
#endif
}

// v_wmma_i32_16x16x16_iu4_w32: A = 16 keys, B = 16 query rows, C = int32 x 8.
template <bool Q_SIGNED>
__device__ __forceinline__ qf_i8 qf_wmma_iu4(qf_i2 fk, qf_i2 fq, qf_i8 c) {
#if NEFON_QFOLD_RDNA3_WMMA
    // Clean compiler builtin (W31-4B): the experimental inline-asm in-place
    // variant is disabled by default; builtin is the verified exact form.
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, fk, Q_SIGNED, fq, c, false);
#else
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int hi16 = lane >> 4;
    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int src_k = (v << 1) | hi16;
        const uint32_t k0 = static_cast<uint32_t>(__shfl(fk[0], src_k, 32));
        const uint32_t k1 = static_cast<uint32_t>(__shfl(fk[1], src_k, 32));
        c[v] += qf_iu4_dot16_scalar(
            k0, k1, static_cast<uint32_t>(fq[0]), static_cast<uint32_t>(fq[1]), Q_SIGNED);
    }
    return c;
#endif
}

// ---- LDS layout of ONE folded (1-head) 16-query block ----------------------
template <int FB> inline constexpr int kFoldNibbleLds = (FB == 8) ? kFoldQ8BytesPerQBlock
                                                                  : kFoldQ12BytesPerQBlock;
inline constexpr int kFoldMetaBytes  = kIdxNumGroups * kQBlockRows * 8;   // 512 B (half_sc, bias)
inline constexpr int kFoldQMetaBytes = kQBlockRows * 16;                  // 256 B (QFoldQMeta)
inline constexpr int kFoldDfBytes    = kQBlockRows * 16;                  // 256 B (df[4])
inline constexpr int kFoldTauBytes   = kQBlockRows * 4;                   //  64 B
template <int FB> inline constexpr int kFoldBlockLds =
    kFoldNibbleLds<FB> + kFoldMetaBytes + kFoldQMetaBytes + kFoldDfBytes + kFoldTauBytes;

struct alignas(8) QFMeta { float half_sc; int32_t bias; };

// ---- LDS layout of ONE exact 4-head 16-query block (Stage-2 fused rescore) --
template <int QB> inline constexpr int kExactNibbleLds = (QB == 8) ? k2::kQ8BytesPerQBlock
                                                                   : k2::kQ12BytesPerQBlock;
inline constexpr int kExactMetaBytes = kIdxHeads * kIdxNumGroups * kQBlockRows * 8;  // 2,048 B
inline constexpr int kExactWBytes    = kIdxHeads * kQBlockRows * 4;                  //   256 B
template <int QB> inline constexpr int kExactBlockLds =
    kExactNibbleLds<QB> + kExactMetaBytes + kExactWBytes;

// ============================================================================
// Kernel 1: qfold_fold_queries_kernel
//   Grid (M, 1, 1), Block (128, 1, 1) -- wave w owns group-32 w, lane owns 1 dim.
//   [M, 4, 128] iq + [M, 4] w  ->  q_fold[M, 128] (FP32, optional)
//                                + folded INT4 nibbles + per-group scales/bias
//                                + exact per-group fold residual L2 (df)
//                                + per-query envelope scalars (QFoldQMeta).
// ============================================================================
template <int Q_BITS, int FOLD_Q_BITS, bool FOLD_POSITIVE_ONLY>
__global__ __launch_bounds__(128, 8)
void qfold_fold_queries_kernel(
    const float*   __restrict__ iq,
    const float*   __restrict__ iw_scaled,
    int                         M,
    float*         __restrict__ q_fold_f32,     // optional [M, 128]
    uint8_t*       __restrict__ qf_qn,
    float*         __restrict__ qf_half_sc,     // [M, 4]
    int32_t*       __restrict__ qf_bias,        // [M, 4]
    QFoldQMeta*    __restrict__ qf_meta,        // [M]
    QFoldResidual* __restrict__ qf_resid)       // [M]
{
    __shared__ float s_fold[kIdxDim];
    __shared__ float s_red[kIdxHeads][2][kWavesPerWg];

    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int g    = tid >> 5;            // wave index == group-32 index
    const int lane = tid & 31;
    const int d    = g * kIdxGroupSize + lane;
    if (m >= M) return;

    const float w0 = iw_scaled[static_cast<size_t>(m) * kIdxHeads + 0];
    const float w1 = iw_scaled[static_cast<size_t>(m) * kIdxHeads + 1];
    const float w2 = iw_scaled[static_cast<size_t>(m) * kIdxHeads + 2];
    const float w3 = iw_scaled[static_cast<size_t>(m) * kIdxHeads + 3];
    // FOLD_POSITIVE_ONLY drops the w_h < 0 heads (see qfold_fold_query_row_cpu).
    const float wr[kIdxHeads] = {w0, w1, w2, w3};
    const float wh[kIdxHeads] = {
        (FOLD_POSITIVE_ONLY && !(w0 > 0.0f)) ? 0.0f : w0,
        (FOLD_POSITIVE_ONLY && !(w1 > 0.0f)) ? 0.0f : w1,
        (FOLD_POSITIVE_ONLY && !(w2 > 0.0f)) ? 0.0f : w2,
        (FOLD_POSITIVE_ONLY && !(w3 > 0.0f)) ? 0.0f : w3,
    };
    const float w_sum = ((wh[0] + wh[1]) + (wh[2] + wh[3]));

    constexpr int32_t kQMax    = (Q_BITS == 8) ? 127 : 2047;
    constexpr float   kInvQMax = 1.0f / static_cast<float>(kQMax);

    // ---- Dequantized Q-heads (bit-identical to opus_k2_prep_q_i4_kernel) ----
    float q_deq[kIdxHeads];
    float fold = 0.0f;
    #pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        float v = iq[(static_cast<size_t>(m) * kIdxHeads + static_cast<size_t>(h)) * kIdxDim +
                     static_cast<size_t>(d)];
        if (!isfinite(v)) v = 0.0f;
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float q_sc   = (amax > 0.0f) ? (amax * kInvQMax) : 0.0f;
        const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
        int32_t qi = 0;
        if (inv_sc > 0.0f) {
            const float s = rintf(v * inv_sc);
            qi = (s >= static_cast<float>(kQMax))  ? kQMax
               : (s <= static_cast<float>(-kQMax)) ? -kQMax
                                                   : static_cast<int32_t>(s);
        }
        q_deq[h] = static_cast<float>(qi) * q_sc;
        fold     = fmaf(wh[h], q_deq[h], fold);
    }
    s_fold[d] = fold;
    if (q_fold_f32 != nullptr) q_fold_f32[static_cast<size_t>(m) * kIdxDim + static_cast<size_t>(d)] = fold;
    __syncthreads();

    // ---- Envelope scalars: ||q_h||_2 and ||q_h - q_fold/W||_2 over 128 dims --
    const bool  have_r = isfinite(w_sum) && (w_sum != 0.0f);
    const float r_d    = have_r ? (s_fold[d] / w_sum) : 0.0f;
    #pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float dv = q_deq[h] - r_d;
        float n2 = q_deq[h] * q_deq[h];
        float d2 = dv * dv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            n2 += __shfl_xor(n2, off, 32);
            d2 += __shfl_xor(d2, off, 32);
        }
        if (lane == 0) { s_red[h][0][g] = n2; s_red[h][1][g] = d2; }
    }
    __syncthreads();
    if (tid == 0) {
        QFoldQMeta mt;
        mt.w_sum = w_sum;
        float delta_q = 0.0f, c_q_pos = 0.0f, l_abs = 0.0f;
        #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float n2 = 0.0f, d2 = 0.0f;
            #pragma unroll
            for (int gg = 0; gg < kWavesPerWg; ++gg) { n2 += s_red[h][0][gg]; d2 += s_red[h][1][gg]; }
            const float nrm = sqrtf(fmaxf(n2, 0.0f));
            const float dev = have_r ? sqrtf(fmaxf(d2, 0.0f)) : nrm;
            const float aw  = fabsf(wh[h]);
            delta_q = fmaf(aw, dev, delta_q);
            l_abs   = fmaf(aw, nrm, l_abs);
            if (wr[h] > 0.0f) c_q_pos = fmaf(wr[h], nrm, c_q_pos);
        }
        mt.delta_q = delta_q;
        mt.c_q_pos = c_q_pos;
        mt.l_abs   = l_abs;
        qf_meta[m] = mt;
    }

    // ---- Quantize + pack q_fold into the 1-head iu4 WMMA layout -------------
    constexpr int32_t kFMax    = (FOLD_Q_BITS == 8) ? 127 : 2047;
    constexpr float   kFInvMax = 1.0f / static_cast<float>(kFMax);

    const float fv = s_fold[d];
    float famax = isfinite(fv) ? fabsf(fv) : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) famax = fmaxf(famax, __shfl_xor(famax, off, 32));
    const float f_sc   = (famax > 0.0f) ? (famax * kFInvMax) : 0.0f;
    const float f_inv  = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
    int32_t fqi = 0;
    if (f_inv > 0.0f && isfinite(fv)) {
        const float s = rintf(fv * f_inv);
        fqi = (s >= static_cast<float>(kFMax))  ? kFMax
            : (s <= static_cast<float>(-kFMax)) ? -kFMax
                                                : static_cast<int32_t>(s);
    }
    const float rdiff = fv - static_cast<float>(fqi) * f_sc;
    float res2 = isfinite(rdiff) ? (rdiff * rdiff) : 0.0f;
    int32_t fsum = fqi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        res2 += __shfl_xor(res2, off, 32);
        fsum += __shfl_xor(fsum, off, 32);
    }
    if (lane == 0) {
        const size_t mi = static_cast<size_t>(m) * kIdxNumGroups + static_cast<size_t>(g);
        qf_half_sc[mi] = 0.5f * f_sc;
        qf_bias[mi]    = -15 * fsum;
        qf_resid[m].df[g] = sqrtf(fmaxf(res2, 0.0f));
    }

    // Nibble assembly: 8 lanes OR-reduce into one uint32 (shift = (i & 7) * 4).
    const int      sub   = lane >> 4;                 // ktile = 2 * g + sub
    const int      i16   = lane & 15;
    const int      word  = i16 >> 3;                  // 0 or 1
    const uint32_t shift = static_cast<uint32_t>((i16 & 7) * 4);
    const uint32_t bits  = static_cast<uint32_t>(fqi);
    uint32_t n_hi = ((bits >> ((FOLD_Q_BITS == 8) ? 4u : 8u)) & 0xFu) << shift;
    uint32_t n_md = (FOLD_Q_BITS == 8) ? 0u : (((bits >> 4) & 0xFu) << shift);
    uint32_t n_lo = (bits & 0xFu) << shift;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        n_hi |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(n_hi), off, 32));
        n_md |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(n_md), off, 32));
        n_lo |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(n_lo), off, 32));
    }
    if ((i16 & 7) == 0) {
        const size_t qb = static_cast<size_t>(m) / static_cast<size_t>(kQBlockRows);
        const int    r  = m & (kQBlockRows - 1);
        const int    kt = g * 2 + sub;
        const uint32_t wo = static_cast<uint32_t>(word) * 4u;
        if constexpr (FOLD_Q_BITS == 8) {
            uint8_t* p = qf_qn + qf_q8_offset(qb, kt, r);
            *reinterpret_cast<uint32_t*>(p + wo)      = n_hi;
            *reinterpret_cast<uint32_t*>(p + 8u + wo) = n_lo;
        } else {
            uint8_t* p0 = qf_qn + qf_q12_p0_offset(qb, kt, r);
            uint8_t* p1 = qf_qn + qf_q12_p1_offset(qb, kt, r);
            *reinterpret_cast<uint32_t*>(p0 + wo)      = n_hi;
            *reinterpret_cast<uint32_t*>(p0 + 8u + wo) = n_md;
            *reinterpret_cast<uint32_t*>(p1 + wo)      = n_lo;
        }
    }
}

// ============================================================================
// Shared device helpers for Kernel 2
// ============================================================================

struct QFKeyTile {
    uint2 sc_u2;                 // 4 x FP16 group scales
    uint2 kl_u2;                 // 4 x FP16 group L2 norms (certified mode)
    uint2 k_u2[kIdxKTiles];      // 128 nibbles = 8 x 8 B
};

__device__ __forceinline__ void qf_load_key_tile(
    QFKeyTile& kt, QFBufRsrc k_rsrc, QFBufRsrc kl_rsrc,
    uint32_t k_abs, bool k_valid, bool want_kl)
{
    if (k_valid) {
        const uint32_t off = k_abs * static_cast<uint32_t>(kIdxKRowBytes);
        const uint2 sc = qf_buf_ld_b64(k_rsrc, off + static_cast<uint32_t>(kIdxKNibbleBytes));
        const uint4 a0 = qf_buf_ld_b128(k_rsrc, off +  0u);
        const uint4 a1 = qf_buf_ld_b128(k_rsrc, off + 16u);
        const uint4 a2 = qf_buf_ld_b128(k_rsrc, off + 32u);
        const uint4 a3 = qf_buf_ld_b128(k_rsrc, off + 48u);
        kt.sc_u2   = sc;
        kt.k_u2[0] = make_uint2(a0.x, a0.y);
        kt.k_u2[1] = make_uint2(a0.z, a0.w);
        kt.k_u2[2] = make_uint2(a1.x, a1.y);
        kt.k_u2[3] = make_uint2(a1.z, a1.w);
        kt.k_u2[4] = make_uint2(a2.x, a2.y);
        kt.k_u2[5] = make_uint2(a2.z, a2.w);
        kt.k_u2[6] = make_uint2(a3.x, a3.y);
        kt.k_u2[7] = make_uint2(a3.z, a3.w);
        kt.kl_u2   = want_kl ? qf_buf_ld_b64(kl_rsrc, k_abs * 8u) : make_uint2(0u, 0u);
    } else {
        kt.sc_u2 = make_uint2(0u, 0u);
        kt.kl_u2 = make_uint2(0u, 0u);
        #pragma unroll
        for (int k = 0; k < kIdxKTiles; ++k) kt.k_u2[k] = make_uint2(0u, 0u);
    }
}

// Stage 1: folded 1-head linear score L for 16 queries x 16 keys (one WMMA tile).
// out_l[v] is the score of (query = row, key = (v << 1) | hi16).
template <int FOLD_Q_BITS>
__device__ __forceinline__ void qf_wmma_linear_tile(
    const uint8_t* s_qf, const QFKeyTile& kt, int row, int hi16, float (&out_l)[8])
{
    const uint8_t* s_p0 = s_qf;
    const uint8_t* s_p1 = s_qf + kFoldQ12Plane0Bytes;
    const QFMeta*  s_mt = reinterpret_cast<const QFMeta*>(s_qf + kFoldNibbleLds<FOLD_Q_BITS>);

    #pragma unroll
    for (int v = 0; v < 8; ++v) out_l[v] = 0.0f;

    #pragma unroll
    for (int g = 0; g < kIdxNumGroups; ++g) {
        qf_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
        const int k0 = g * 2;
        const qf_i2 fk0 = {static_cast<int32_t>(kt.k_u2[k0].x),     static_cast<int32_t>(kt.k_u2[k0].y)};
        const qf_i2 fk1 = {static_cast<int32_t>(kt.k_u2[k0 + 1].x), static_cast<int32_t>(kt.k_u2[k0 + 1].y)};
        const int o0 = (k0 * kQBlockRows + row) * 16;
        const int o1 = o0 + kQBlockRows * 16;

        const uint4 qv0 = *reinterpret_cast<const uint4*>(s_p0 + o0);
        const uint4 qv1 = *reinterpret_cast<const uint4*>(s_p0 + o1);
        const qf_i2 fh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
        const qf_i2 fh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
        c = qf_wmma_iu4<true>(fk0, fh0, c);
        c = qf_wmma_iu4<true>(fk1, fh1, c);
        #pragma unroll
        for (int v = 0; v < 8; ++v) c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);

        const qf_i2 fm0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
        const qf_i2 fm1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
        c = qf_wmma_iu4<false>(fk0, fm0, c);
        c = qf_wmma_iu4<false>(fk1, fm1, c);

        if constexpr (FOLD_Q_BITS == 12) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
            const int p1o = (k0 * kQBlockRows + row) * 8;
            const uint2 ql0 = *reinterpret_cast<const uint2*>(s_p1 + p1o);
            const uint2 ql1 = *reinterpret_cast<const uint2*>(s_p1 + p1o + kQBlockRows * 8);
            const qf_i2 fl0 = {static_cast<int32_t>(ql0.x), static_cast<int32_t>(ql0.y)};
            const qf_i2 fl1 = {static_cast<int32_t>(ql1.x), static_cast<int32_t>(ql1.y)};
            c = qf_wmma_iu4<false>(fk0, fl0, c);
            c = qf_wmma_iu4<false>(fk1, fl1, c);
        }

        const QFMeta mt = s_mt[g * kQBlockRows + row];
        const uint32_t sc_word = (g < 2) ? kt.sc_u2.x : kt.sc_u2.y;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int32_t cv = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 1) + mt.bias;
            const uint32_t sp = qf_read_u32_from_lane(sc_word, (v << 1) | hi16);
            const uint16_t sb = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
            out_l[v] = fmaf(static_cast<float>(cv) * mt.half_sc, qf_f16_bits_to_f32(sb), out_l[v]);
        }
    }
}

// ============================================================================
// W31-4 / ROCm-hrx-system#3582: bank-colored (vgpr%4) gfx11 WMMA linear tile
//   Pins every v_wmma_i32_16x16x16_iu4 operand so {A, B, C, C+1} occupy distinct
//   VGPR banks 0/1/2/3 (C%4=0, C+1%4=1 for odd-k chain; C%4=1, C+1%4=2 for
//   even-k chain; A even-k = bank 0, A odd-k = bank 2, all B = bank 3):
//     C_odd  = v[0:7]   (bank 0, C+1 bank 1)  <- k1 chain (A pairs v[34:35] etc)
//     C_even = v[9:16]  (bank 1, C+1 bank 2)  <- k0 chain (A pairs v[32:33] etc)
//     A nibbles: 4x16B buffer_load_b128 -> v[32:35], v[36:39], v[40:43], v[44:47]
//     B queries: 6x8B ds_load_b64        -> v[51:52], v[55:56], v[59:60],
//                                          v[63:64], v[67:68], v[71:72] (bank 3)
//   Horner k0/k1 chains are accumulated independently and summed at the end;
//   integer WMMA accumulation is exact (values < 2^20, no overflow) so this is
//   bit-identical to the chained form, with 0% C4 bank collisions.
// ============================================================================
// W31-4B: disabled by default. Opt-in via -DNEFON_QFOLD_ENABLE_BANKCOLOR only
// after offline verification; the default path uses clean builtin WMMA.
#if defined(NEFON_QFOLD_ENABLE_BANKCOLOR) && NEFON_QFOLD_RDNA3_WMMA && NEFON_QFOLD_HAS_BUF_RSRC && !defined(NEFON_DISABLE_WMMA_BANK_COLOR)
#define NEFON_QFOLD_BANKCOLOR 1
#else
#define NEFON_QFOLD_BANKCOLOR 0
#endif

#if NEFON_QFOLD_BANKCOLOR
using qf_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

struct QFKeyTileCol {
    qf_u32x4 c[4];   // 4 x 16B nibble chunks pinned to v[32:47]
    uint2    sc;     // 4 x FP16 group scales
};

__device__ __forceinline__ void qf_load_key_tile_col(
    QFKeyTileCol& kt, QFBufRsrc k_rsrc, uint32_t k_abs, bool k_valid)
{
    if (k_valid) {
        const uint32_t off = k_abs * static_cast<uint32_t>(kIdxKRowBytes);
        kt.sc = qf_buf_ld_b64(k_rsrc, off + static_cast<uint32_t>(kIdxKNibbleBytes));
        asm volatile("buffer_load_b128 %0, %1, %2, 0 offen"
            : "={v[32:35]}"(kt.c[0]) : "v"(off), "s"(k_rsrc.rsrc));
        asm volatile("buffer_load_b128 %0, %1, %2, 0 offen offset:16"
            : "={v[36:39]}"(kt.c[1]) : "v"(off), "s"(k_rsrc.rsrc));
        asm volatile("buffer_load_b128 %0, %1, %2, 0 offen offset:32"
            : "={v[40:43]}"(kt.c[2]) : "v"(off), "s"(k_rsrc.rsrc));
        asm volatile("buffer_load_b128 %0, %1, %2, 0 offen offset:48"
            : "={v[44:47]}"(kt.c[3]) : "v"(off), "s"(k_rsrc.rsrc));
    } else {
        kt.sc = make_uint2(0u, 0u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kt.c[i] = qf_u32x4{0u, 0u, 0u, 0u};
        }
    }
}

// One bank-colored Q12 group (k0/k1 split Horner chains, zero-init, shifts,
// and ((ce+co)<<1)+bias combine) in a single inline-asm block: keeps C in
// v[0:7]/v[9:16] without per-group copy-in/out, all WMMAs 0% C4 collisions.
#define QF_COL_ASM_BODY \
    "v_mov_b32_e32 v9, 0\n\t" \
    "v_mov_b32_e32 v10, 0\n\t" \
    "v_mov_b32_e32 v11, 0\n\t" \
    "v_mov_b32_e32 v12, 0\n\t" \
    "v_mov_b32_e32 v13, 0\n\t" \
    "v_mov_b32_e32 v14, 0\n\t" \
    "v_mov_b32_e32 v15, 0\n\t" \
    "v_mov_b32_e32 v16, 0\n\t" \
    "v_mov_b32_e32 v0, 0\n\t" \
    "v_mov_b32_e32 v1, 0\n\t" \
    "v_mov_b32_e32 v2, 0\n\t" \
    "v_mov_b32_e32 v3, 0\n\t" \
    "v_mov_b32_e32 v4, 0\n\t" \
    "v_mov_b32_e32 v5, 0\n\t" \
    "v_mov_b32_e32 v6, 0\n\t" \
    "v_mov_b32_e32 v7, 0\n\t" \
    "v_wmma_i32_16x16x16_iu4 v[9:16], %11, %13, v[9:16] neg_lo:[0,1,0]\n\t" \
    "v_wmma_i32_16x16x16_iu4 v[0:7], %12, %14, v[0:7] neg_lo:[0,1,0]\n\t" \
    "v_lshlrev_b32_e32 v9, 4, v9\n\t" \
    "v_lshlrev_b32_e32 v10, 4, v10\n\t" \
    "v_lshlrev_b32_e32 v11, 4, v11\n\t" \
    "v_lshlrev_b32_e32 v12, 4, v12\n\t" \
    "v_lshlrev_b32_e32 v13, 4, v13\n\t" \
    "v_lshlrev_b32_e32 v14, 4, v14\n\t" \
    "v_lshlrev_b32_e32 v15, 4, v15\n\t" \
    "v_lshlrev_b32_e32 v16, 4, v16\n\t" \
    "v_lshlrev_b32_e32 v0, 4, v0\n\t" \
    "v_lshlrev_b32_e32 v1, 4, v1\n\t" \
    "v_lshlrev_b32_e32 v2, 4, v2\n\t" \
    "v_lshlrev_b32_e32 v3, 4, v3\n\t" \
    "v_lshlrev_b32_e32 v4, 4, v4\n\t" \
    "v_lshlrev_b32_e32 v5, 4, v5\n\t" \
    "v_lshlrev_b32_e32 v6, 4, v6\n\t" \
    "v_lshlrev_b32_e32 v7, 4, v7\n\t" \
    "v_wmma_i32_16x16x16_iu4 v[9:16], %11, %15, v[9:16]\n\t" \
    "v_wmma_i32_16x16x16_iu4 v[0:7], %12, %16, v[0:7]\n\t" \
    "v_lshlrev_b32_e32 v9, 4, v9\n\t" \
    "v_lshlrev_b32_e32 v10, 4, v10\n\t" \
    "v_lshlrev_b32_e32 v11, 4, v11\n\t" \
    "v_lshlrev_b32_e32 v12, 4, v12\n\t" \
    "v_lshlrev_b32_e32 v13, 4, v13\n\t" \
    "v_lshlrev_b32_e32 v14, 4, v14\n\t" \
    "v_lshlrev_b32_e32 v15, 4, v15\n\t" \
    "v_lshlrev_b32_e32 v16, 4, v16\n\t" \
    "v_lshlrev_b32_e32 v0, 4, v0\n\t" \
    "v_lshlrev_b32_e32 v1, 4, v1\n\t" \
    "v_lshlrev_b32_e32 v2, 4, v2\n\t" \
    "v_lshlrev_b32_e32 v3, 4, v3\n\t" \
    "v_lshlrev_b32_e32 v4, 4, v4\n\t" \
    "v_lshlrev_b32_e32 v5, 4, v5\n\t" \
    "v_lshlrev_b32_e32 v6, 4, v6\n\t" \
    "v_lshlrev_b32_e32 v7, 4, v7\n\t" \
    "v_wmma_i32_16x16x16_iu4 v[9:16], %11, %17, v[9:16]\n\t" \
    "v_wmma_i32_16x16x16_iu4 v[0:7], %12, %18, v[0:7]\n\t" \
    "v_add_nc_u32_e32 %0, v0, v9\n\t" \
    "v_lshlrev_b32_e32 %0, 1, %0\n\t" \
    "v_add_nc_u32_e32 %0, %0, %10\n\t" \
    "v_add_nc_u32_e32 %1, v1, v10\n\t" \
    "v_lshlrev_b32_e32 %1, 1, %1\n\t" \
    "v_add_nc_u32_e32 %1, %1, %10\n\t" \
    "v_add_nc_u32_e32 %2, v2, v11\n\t" \
    "v_lshlrev_b32_e32 %2, 1, %2\n\t" \
    "v_add_nc_u32_e32 %2, %2, %10\n\t" \
    "v_add_nc_u32_e32 %3, v3, v12\n\t" \
    "v_lshlrev_b32_e32 %3, 1, %3\n\t" \
    "v_add_nc_u32_e32 %3, %3, %10\n\t" \
    "v_add_nc_u32_e32 %4, v4, v13\n\t" \
    "v_lshlrev_b32_e32 %4, 1, %4\n\t" \
    "v_add_nc_u32_e32 %4, %4, %10\n\t" \
    "v_add_nc_u32_e32 %5, v5, v14\n\t" \
    "v_lshlrev_b32_e32 %5, 1, %5\n\t" \
    "v_add_nc_u32_e32 %5, %5, %10\n\t" \
    "v_add_nc_u32_e32 %6, v6, v15\n\t" \
    "v_lshlrev_b32_e32 %6, 1, %6\n\t" \
    "v_add_nc_u32_e32 %6, %6, %10\n\t" \
    "v_add_nc_u32_e32 %7, v7, v16\n\t" \
    "v_lshlrev_b32_e32 %7, 1, %7\n\t" \
    "v_add_nc_u32_e32 %7, %7, %10\n\t"

template <bool G_ODD>
__device__ __forceinline__ void qf_col_finish_group(
    float half_sc, uint32_t sc_word, int hi16,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3,
    int32_t c4, int32_t c5, int32_t c6, int32_t c7,
    float (&out_l)[8])
{
#define QF_COL_FIN(IDX, CV) do { \
        const uint32_t sp = qf_read_u32_from_lane(sc_word, ((IDX) << 1) | hi16); \
        const uint16_t sb = static_cast<uint16_t>(G_ODD ? (sp >> 16) : (sp & 0xFFFFu)); \
        out_l[IDX] = fmaf(static_cast<float>(CV) * half_sc, qf_f16_bits_to_f32(sb), out_l[IDX]); \
    } while (0)
    QF_COL_FIN(0, c0);
    QF_COL_FIN(1, c1);
    QF_COL_FIN(2, c2);
    QF_COL_FIN(3, c3);
    QF_COL_FIN(4, c4);
    QF_COL_FIN(5, c5);
    QF_COL_FIN(6, c6);
    QF_COL_FIN(7, c7);
#undef QF_COL_FIN
}

template <int FOLD_Q_BITS>
__device__ __forceinline__ void qf_wmma_linear_tile_col(
    const uint8_t* s_qf, const QFKeyTileCol& kt, int row, int hi16, float (&out_l)[8])
{
    static_assert(FOLD_Q_BITS == 12, "bank-colored straight-line tile is Q12 only");
    const uint8_t* s_p0 = s_qf;
    const uint8_t* s_p1 = s_qf + kFoldQ12Plane0Bytes;
    const QFMeta*  s_mt = reinterpret_cast<const QFMeta*>(s_qf + kFoldNibbleLds<FOLD_Q_BITS>);
    #pragma unroll
    for (int v = 0; v < 8; ++v) out_l[v] = 0.0f;

    const uint32_t p0_row = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(s_p0)) +
                            static_cast<uint32_t>(row * 16);
    const uint32_t p1_row = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(s_p1)) +
                            static_cast<uint32_t>(row * 8);

#define QF_LIN_COL_GROUP(G, AE_C, AO_C) \
    do { \
        const uint32_t a0 = p0_row + static_cast<uint32_t>((G) * 512); \
        const uint32_t a1 = p1_row + static_cast<uint32_t>((G) * 256); \
        qf_i2 bh0, bh1, bm0, bm1, bl0, bl1; \
        asm volatile("ds_load_b64 %0, %1 offset:0"   : "={v[51:52]}"(bh0) : "v"(a0)); \
        asm volatile("ds_load_b64 %0, %1 offset:256" : "={v[55:56]}"(bh1) : "v"(a0)); \
        asm volatile("ds_load_b64 %0, %1 offset:8"   : "={v[59:60]}"(bm0) : "v"(a0)); \
        asm volatile("ds_load_b64 %0, %1 offset:264" : "={v[63:64]}"(bm1) : "v"(a0)); \
        asm volatile("ds_load_b64 %0, %1 offset:0"   : "={v[67:68]}"(bl0) : "v"(a1)); \
        asm volatile("ds_load_b64 %0, %1 offset:128" : "={v[71:72]}"(bl1) : "v"(a1)); \
        const qf_i2 ae = {static_cast<int32_t>(kt.c[G][0]), static_cast<int32_t>(kt.c[G][1])}; \
        const qf_i2 ao = {static_cast<int32_t>(kt.c[G][2]), static_cast<int32_t>(kt.c[G][3])}; \
        const QFMeta mt = s_mt[(G) * kQBlockRows + row]; \
        const uint32_t sc_word = ((G) < 2) ? kt.sc.x : kt.sc.y; \
        int32_t c0_, c1_, c2_, c3_, c4_, c5_, c6_, c7_; \
        qf_i8 dE_, dO_; \
        asm volatile(QF_COL_ASM_BODY \
            : "=&v"(c0_), "=&v"(c1_), "=&v"(c2_), "=&v"(c3_), \
              "=&v"(c4_), "=&v"(c5_), "=&v"(c6_), "=&v"(c7_), \
              "={v[9:16]}"(dE_), "={v[0:7]}"(dO_) \
            : "v"(mt.bias), \
              "{" AE_C "}"(ae), "{" AO_C "}"(ao), \
              "{v[51:52]}"(bh0), "{v[55:56]}"(bh1), \
              "{v[59:60]}"(bm0), "{v[63:64]}"(bm1), \
              "{v[67:68]}"(bl0), "{v[71:72]}"(bl1)); \
        qf_col_finish_group<(((G) & 1) != 0)>( \
            mt.half_sc, sc_word, hi16, c0_, c1_, c2_, c3_, c4_, c5_, c6_, c7_, out_l); \
    } while (0)

    QF_LIN_COL_GROUP(0, "v[32:33]", "v[34:35]");
    QF_LIN_COL_GROUP(1, "v[36:37]", "v[38:39]");
    QF_LIN_COL_GROUP(2, "v[40:41]", "v[42:43]");
    QF_LIN_COL_GROUP(3, "v[44:45]", "v[46:47]");
#undef QF_LIN_COL_GROUP
}
#undef QF_COL_ASM_BODY
#endif  // NEFON_QFOLD_BANKCOLOR

// Stage 2: exact 4-head ReLU Q12 score -- bit-identical to
// opus_k2::ref_score_quant_q_iu4_72b_cpu / k2_wmma_score_tile_loaded.
template <int Q_BITS>
__device__ __forceinline__ void qf_wmma_exact_tile(
    const uint8_t* s_q4, const QFKeyTile& kt, int row, int hi16, float (&sum)[8])
{
    #pragma unroll
    for (int v = 0; v < 8; ++v) sum[v] = 0.0f;

    const uint8_t* s_p0 = s_q4;
    const uint8_t* s_p1 = s_q4 + k2::kQ12Plane0Bytes;
    const QFMeta*  s_mt = reinterpret_cast<const QFMeta*>(s_q4 + kExactNibbleLds<Q_BITS>);
    const float*   s_w  = reinterpret_cast<const float*>(s_q4 + kExactNibbleLds<Q_BITS> + kExactMetaBytes);

    #pragma clang loop unroll(disable)
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h[8];
        #pragma unroll
        for (int v = 0; v < 8; ++v) acc_h[v] = 0.0f;

        #pragma unroll
        for (int g = 0; g < kIdxNumGroups; ++g) {
            qf_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
            const int k0 = g * 2;
            const qf_i2 fk0 = {static_cast<int32_t>(kt.k_u2[k0].x),     static_cast<int32_t>(kt.k_u2[k0].y)};
            const qf_i2 fk1 = {static_cast<int32_t>(kt.k_u2[k0 + 1].x), static_cast<int32_t>(kt.k_u2[k0 + 1].y)};
            const int o0 = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 16;
            const int o1 = o0 + kQBlockRows * 16;

            const uint4 qv0 = *reinterpret_cast<const uint4*>(s_p0 + o0);
            const uint4 qv1 = *reinterpret_cast<const uint4*>(s_p0 + o1);
            const qf_i2 fh0 = {static_cast<int32_t>(qv0.x), static_cast<int32_t>(qv0.y)};
            const qf_i2 fh1 = {static_cast<int32_t>(qv1.x), static_cast<int32_t>(qv1.y)};
            c = qf_wmma_iu4<true>(fk0, fh0, c);
            c = qf_wmma_iu4<true>(fk1, fh1, c);
            #pragma unroll
            for (int v = 0; v < 8; ++v) c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
            const qf_i2 fm0 = {static_cast<int32_t>(qv0.z), static_cast<int32_t>(qv0.w)};
            const qf_i2 fm1 = {static_cast<int32_t>(qv1.z), static_cast<int32_t>(qv1.w)};
            c = qf_wmma_iu4<false>(fk0, fm0, c);
            c = qf_wmma_iu4<false>(fk1, fm1, c);

            if constexpr (Q_BITS == 12) {
                #pragma unroll
                for (int v = 0; v < 8; ++v) c[v] = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 4);
                const int p1o = ((h * kIdxKTiles + k0) * kQBlockRows + row) * 8;
                const uint2 ql0 = *reinterpret_cast<const uint2*>(s_p1 + p1o);
                const uint2 ql1 = *reinterpret_cast<const uint2*>(s_p1 + p1o + kQBlockRows * 8);
                const qf_i2 fl0 = {static_cast<int32_t>(ql0.x), static_cast<int32_t>(ql0.y)};
                const qf_i2 fl1 = {static_cast<int32_t>(ql1.x), static_cast<int32_t>(ql1.y)};
                c = qf_wmma_iu4<false>(fk0, fl0, c);
                c = qf_wmma_iu4<false>(fk1, fl1, c);
            }

            const QFMeta mt = s_mt[(h * kIdxNumGroups + g) * kQBlockRows + row];
            const uint32_t sc_word = (g < 2) ? kt.sc_u2.x : kt.sc_u2.y;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int32_t cv = static_cast<int32_t>(static_cast<uint32_t>(c[v]) << 1) + mt.bias;
                const uint32_t sp = qf_read_u32_from_lane(sc_word, (v << 1) | hi16);
                const uint16_t sb = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
                acc_h[v] = fmaf(static_cast<float>(cv) * mt.half_sc, qf_f16_bits_to_f32(sb), acc_h[v]);
            }
        }

        const float w = s_w[h * kQBlockRows + row];
        #pragma unroll
        for (int v = 0; v < 8; ++v) sum[v] = fmaf(w, fmaxf(0.0f, acc_h[v]), sum[v]);
    }
}

// ============================================================================
// Kernel 2: qfold_stage1_screen_and_rescore_kernel
//   Grid  (n_qblocks * wgs_per_qb, 1, 1), Block (128, 1, 1) = 4 x wave32.
//   Each workgroup owns ONE 16-query block and a strided slice of the key range.
//   Stage 1 scans the 72 B/tok idx_k rows against the FOLDED query (1 head ->
//   4x fewer WMMA issues, 4x less query LDS), applies the warm-tau / block
//   top-B threshold, and -- when FUSED_RESCORE -- immediately runs the exact
//   4-head ReLU Q12 rescore on the key tile that is ALREADY in registers, so
//   surviving candidates cost zero extra key traffic (the paper's refined mode
//   re-gathers B x 72 B; fused mode does not).
//
//   CERTIFIED = true additionally applies the provable envelope
//     UB = min(relu_term(L + E_fold, W) + Delta_q*||k||, L + E_fold + C_q^+*||k||)
//   using the 8 B/key FP16 group-L2 cache, so the emitted set is a guaranteed
//   superset of the exact Top-K (0 false negatives) for tau <= true K-th score.
//
//   FUSED_RESCORE pays off when the per-tile survival probability is low
//   (small M_q, decode, or tight tau). At M_q = 16 and B/S ~= 6% nearly every
//   16-key tile survives for SOME query, so prefill should use
//   FUSED_RESCORE = false and a separate gather-rescore pass. [E]
// ============================================================================
template <int Q_BITS, int FOLD_Q_BITS, bool CAUSAL, bool CERTIFIED, bool FUSED_RESCORE>
__global__ __launch_bounds__(128, 4)
void qfold_stage1_screen_and_rescore_kernel(
    const uint8_t*       __restrict__ qf_qn,
    const float*         __restrict__ qf_half_sc,
    const int32_t*       __restrict__ qf_bias,
    const QFoldQMeta*    __restrict__ qf_meta,
    const QFoldResidual* __restrict__ qf_resid,
    const uint8_t*       __restrict__ qn4,        // Stage-2 (null unless FUSED_RESCORE)
    const float*         __restrict__ q_half_sc4,
    const int32_t*       __restrict__ q_bias4,
    const float*         __restrict__ w_scaled,   // [M, 4]
    const uint8_t*       __restrict__ idx_k_i4,   // [*, 72]
    const uint8_t*       __restrict__ k_l2_f16,   // [*, 4] FP16 (null unless CERTIFIED)
    const float*         __restrict__ tau,        // [M] screen threshold (null => -FLT_MAX)
    const uint32_t*      __restrict__ vis_limit,  // optional [M]
    int                               M,
    int                               past_len,
    uint32_t                          key_base,
    uint32_t                          n_keys,
    uint32_t                          cand_cap,
    uint32_t                          wgs_per_qb,
    Cand*                __restrict__ cands,      // [M, cand_cap]
    uint32_t*            __restrict__ cand_cnt,   // [M]
    uint32_t*            __restrict__ overflow)   // [1]
{
    __shared__ __align__(16) uint8_t s_qf[kFoldBlockLds<FOLD_Q_BITS>];
    __shared__ __align__(16) uint8_t s_q4[FUSED_RESCORE ? kExactBlockLds<Q_BITS> : 16];

    const uint32_t gid  = static_cast<uint32_t>(blockIdx.x);
    const int      tid  = static_cast<int>(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;
    const uint32_t qb   = gid / wgs_per_qb;
    const uint32_t slot = (gid % wgs_per_qb) * static_cast<uint32_t>(kWavesPerWg) +
                          static_cast<uint32_t>(wave);
    const uint32_t n_slots = wgs_per_qb * static_cast<uint32_t>(kWavesPerWg);

    // ---- Stage folded query block (3,072 B nibbles + 1,088 B meta) into LDS --
    {
        constexpr int kNib = kFoldNibbleLds<FOLD_Q_BITS>;
        for (int b = tid * 4; b < kNib; b += kBlockThreads * 4) {
            *reinterpret_cast<uint32_t*>(s_qf + b) =
                *reinterpret_cast<const uint32_t*>(
                    qf_qn + static_cast<size_t>(qb) * static_cast<size_t>(kNib) + static_cast<size_t>(b));
        }
        if (tid < kIdxNumGroups * kQBlockRows) {
            const int g  = tid / kQBlockRows;
            const int rr = tid % kQBlockRows;
            const int qi = static_cast<int>(qb) * kQBlockRows + rr;
            QFMeta mt{0.0f, 0};
            if (qi < M) {
                const size_t mi = static_cast<size_t>(qi) * kIdxNumGroups + static_cast<size_t>(g);
                mt.half_sc = qf_half_sc[mi];
                mt.bias    = qf_bias[mi];
            }
            reinterpret_cast<QFMeta*>(s_qf + kFoldNibbleLds<FOLD_Q_BITS>)[g * kQBlockRows + rr] = mt;
        }
        if (tid < kQBlockRows) {
            const int qi = static_cast<int>(qb) * kQBlockRows + tid;
            QFoldQMeta    mt{};
            QFoldResidual rs{};
            float         tv = -FLT_MAX;
            if (qi < M) {
                mt = qf_meta[qi];
                rs = qf_resid[qi];
                if (tau != nullptr) tv = tau[qi];
            }
            reinterpret_cast<QFoldQMeta*>(
                s_qf + kFoldNibbleLds<FOLD_Q_BITS> + kFoldMetaBytes)[tid] = mt;
            reinterpret_cast<QFoldResidual*>(
                s_qf + kFoldNibbleLds<FOLD_Q_BITS> + kFoldMetaBytes + kFoldQMetaBytes)[tid] = rs;
            reinterpret_cast<float*>(
                s_qf + kFoldNibbleLds<FOLD_Q_BITS> + kFoldMetaBytes + kFoldQMetaBytes + kFoldDfBytes)[tid] = tv;
        }
    }

    // ---- Stage exact 4-head query block for the fused rescore ---------------
    if constexpr (FUSED_RESCORE) {
        constexpr int kNib4 = kExactNibbleLds<Q_BITS>;
        for (int b = tid * 4; b < kNib4; b += kBlockThreads * 4) {
            *reinterpret_cast<uint32_t*>(s_q4 + b) =
                *reinterpret_cast<const uint32_t*>(
                    qn4 + static_cast<size_t>(qb) * static_cast<size_t>(kNib4) + static_cast<size_t>(b));
        }
        if (tid < kIdxHeads * kIdxNumGroups * kQBlockRows / 4) {
            for (int s = 0; s < 4; ++s) {
                const int idx = tid * 4 + s;
                const int hg  = idx / kQBlockRows;
                const int rr  = idx % kQBlockRows;
                const int qi  = static_cast<int>(qb) * kQBlockRows + rr;
                QFMeta mt{0.0f, 0};
                if (qi < M) {
                    const size_t mi = (static_cast<size_t>(qi) * kIdxHeads +
                                       static_cast<size_t>(hg / kIdxNumGroups)) * kIdxNumGroups +
                                      static_cast<size_t>(hg % kIdxNumGroups);
                    mt.half_sc = q_half_sc4[mi];
                    mt.bias    = q_bias4[mi];
                }
                reinterpret_cast<QFMeta*>(s_q4 + kNib4)[idx] = mt;
            }
        }
        if (tid < kIdxHeads * kQBlockRows) {
            const int h  = tid / kQBlockRows;
            const int rr = tid % kQBlockRows;
            const int qi = static_cast<int>(qb) * kQBlockRows + rr;
            reinterpret_cast<float*>(s_q4 + kNib4 + kExactMetaBytes)[h * kQBlockRows + rr] =
                (qi < M) ? w_scaled[static_cast<size_t>(qi) * kIdxHeads + static_cast<size_t>(h)] : 0.0f;
        }
    }
    __syncthreads();

    const int      q_i     = static_cast<int>(qb) * kQBlockRows + row;
    const bool     q_live  = (q_i < M);
    const uint32_t q_u     = static_cast<uint32_t>(q_i);
    const uint32_t key_end = key_base + n_keys;
    const uint32_t vis = q_live
        ? (CAUSAL ? ((vis_limit != nullptr) ? vis_limit[q_u]
                                            : static_cast<uint32_t>(past_len + q_i + 1))
                  : key_end)
        : key_base;

    const QFoldQMeta    qm = reinterpret_cast<const QFoldQMeta*>(
        s_qf + kFoldNibbleLds<FOLD_Q_BITS> + kFoldMetaBytes)[row];
    const QFoldResidual qr = reinterpret_cast<const QFoldResidual*>(
        s_qf + kFoldNibbleLds<FOLD_Q_BITS> + kFoldMetaBytes + kFoldQMetaBytes)[row];
    const float tau_q = reinterpret_cast<const float*>(
        s_qf + kFoldNibbleLds<FOLD_Q_BITS> + kFoldMetaBytes + kFoldQMetaBytes + kFoldDfBytes)[row];

    const QFBufRsrc k_rsrc  = qf_make_buf_rsrc(idx_k_i4);
    const QFBufRsrc kl_rsrc = qf_make_buf_rsrc(CERTIFIED ? k_l2_f16 : idx_k_i4);
    const uint32_t  n_tiles = (n_keys + 15u) >> 4;

    for (uint32_t t = slot; t < n_tiles; t += n_slots) {
        const uint32_t k_abs   = key_base + (t << 4) + static_cast<uint32_t>(row);
        const bool     k_valid = (k_abs < key_end);

        QFKeyTile kt;
#if NEFON_QFOLD_BANKCOLOR
        QFKeyTileCol ktc;
        if constexpr (!CERTIFIED && !FUSED_RESCORE && FOLD_Q_BITS == 12) {
            qf_load_key_tile_col(ktc, k_rsrc, k_abs, k_valid);
        } else {
            qf_load_key_tile(kt, k_rsrc, kl_rsrc, k_abs, k_valid, CERTIFIED);
        }
#else
        qf_load_key_tile(kt, k_rsrc, kl_rsrc, k_abs, k_valid, CERTIFIED);
#endif

        float lin[8];
#if NEFON_QFOLD_BANKCOLOR
        if constexpr (!CERTIFIED && !FUSED_RESCORE && FOLD_Q_BITS == 12) {
            qf_wmma_linear_tile_col<12>(s_qf, ktc, row, hi16, lin);
        } else {
            qf_wmma_linear_tile<FOLD_Q_BITS>(s_qf, kt, row, hi16, lin);
        }
#else
        qf_wmma_linear_tile<FOLD_Q_BITS>(s_qf, kt, row, hi16, lin);
#endif

        // Per-(query, key) screen decision. `lin` is overwritten in place with
        // the screen value (saves 8 VGPRs vs keeping both arrays live).
        uint32_t pass_mask = 0u;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const uint32_t kk = key_base + (t << 4) + static_cast<uint32_t>((v << 1) | hi16);
            const bool live = q_live && (kk < key_end) && (!CAUSAL || kk < vis);
            float sv = lin[v];
            if constexpr (CERTIFIED) {
                const uint32_t kl0 = qf_read_u32_from_lane(kt.kl_u2.x, (v << 1) | hi16);
                const uint32_t kl1 = qf_read_u32_from_lane(kt.kl_u2.y, (v << 1) | hi16);
                float kg[kIdxNumGroups];
                kg[0] = qf_f16_bits_to_f32(static_cast<uint16_t>(kl0 & 0xFFFFu));
                kg[1] = qf_f16_bits_to_f32(static_cast<uint16_t>(kl0 >> 16));
                kg[2] = qf_f16_bits_to_f32(static_cast<uint16_t>(kl1 & 0xFFFFu));
                kg[3] = qf_f16_bits_to_f32(static_cast<uint16_t>(kl1 >> 16));
                float n2 = 0.0f;
                #pragma unroll
                for (int g = 0; g < kIdxNumGroups; ++g) n2 = fmaf(kg[g], kg[g], n2);
                sv = qfold_certified_upper_core(
                    qm.w_sum, qm.delta_q, qm.c_q_pos, qr.df, lin[v], kg, sqrtf(n2));
            }
            lin[v] = sv;
            if (live && isfinite(sv) && sv >= tau_q) pass_mask |= (1u << v);
        }

        // Exact 4-head Q12 rescore of the already-resident key tile. Wave-wide
        // ballot: the WMMA tile is 16 queries x 16 keys, so the rescore runs
        // only when at least one pair in the whole tile survived the screen.
        if constexpr (FUSED_RESCORE) {
            if (__builtin_amdgcn_ballot_w32(pass_mask != 0u) != 0u) {
                float ex[8];
                qf_wmma_exact_tile<Q_BITS>(s_q4, kt, row, hi16, ex);
                #pragma unroll
                for (int v = 0; v < 8; ++v) lin[v] = ex[v];
            }
        }

        if (pass_mask == 0u) continue;
        const uint32_t n_pass = static_cast<uint32_t>(__builtin_popcount(pass_mask));
        const uint32_t base   = atomicAdd(cand_cnt + q_u, n_pass);
        if (base + n_pass > cand_cap) {
            if (overflow != nullptr) atomicExch(overflow, 1u);
            continue;
        }
        uint32_t w = 0u;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            if ((pass_mask & (1u << v)) == 0u) continue;
            const uint32_t kk = key_base + (t << 4) + static_cast<uint32_t>((v << 1) | hi16);
            Cand c;
            c.key   = kk;
            c.score = lin[v];
            cands[static_cast<size_t>(q_u) * cand_cap + base + w] = c;
            ++w;
        }
    }
}

// ============================================================================
// Kernel 2b (W31-4): qfold_stage1_mq_screen_kernel
//   Grid  (n_qgroups * wgs_per_group, 1, 1), Block (128, 1, 1) = 4 x wave32.
//   Each CTA owns MQ_BLOCKS (1/2/4) ADJACENT 16-query blocks (M_Q = 16/32/64),
//   loads each folded-linear key tile ONCE into registers and scores it
//   against all MQ_BLOCKS query blocks -> 2x/4x fewer global/L2/MALL key reads,
//   with a single inlined 24-WMMA linear-tile site (keeps I-cache + VGPRs low).
//   Fast path only: uncertified, unfused (CERTIFIED/FUSED stay on Kernel 2).
// ============================================================================
template <int Q_BITS, int FOLD_Q_BITS, bool CAUSAL, int MQ_BLOCKS>
__global__ __launch_bounds__(128, 4)
void qfold_stage1_mq_screen_kernel(
    const uint8_t*  __restrict__ qf_qn,
    const float*    __restrict__ qf_half_sc,
    const int32_t*  __restrict__ qf_bias,
    const float*    __restrict__ tau,
    const uint32_t* __restrict__ vis_limit,
    const uint8_t*  __restrict__ idx_k_i4,
    int                          M,
    int                          past_len,
    uint32_t                     key_base,
    uint32_t                     n_keys,
    uint32_t                     cand_cap,
    uint32_t                     wgs_per_group,
    Cand*           __restrict__ cands,
    uint32_t*       __restrict__ cand_cnt,
    uint32_t*       __restrict__ overflow)
{
    static_assert(MQ_BLOCKS >= 2 && MQ_BLOCKS <= 4, "MQ_BLOCKS must be 2 or 4");
    static_assert(FOLD_Q_BITS == 12, "MQ kernel is Q12 folded-query only");
    constexpr int kNib   = kFoldNibbleLds<FOLD_Q_BITS>;
    constexpr int kBlkLds = kNib + kFoldMetaBytes;   // 3,584 B (Q12: nibbles + QFMeta)
    __shared__ __align__(16) uint8_t s_qf[MQ_BLOCKS * kBlkLds];
    __shared__ float s_tau[MQ_BLOCKS * kQBlockRows];

    const uint32_t gid   = static_cast<uint32_t>(blockIdx.x);
    const int      tid   = static_cast<int>(threadIdx.x);
    const int      wave  = tid >> 5;
    const int      lane  = tid & 31;
    const int      row   = lane & 15;
    const int      hi16  = lane >> 4;
    const uint32_t group = gid / wgs_per_group;
    const uint32_t wg_sl = gid % wgs_per_group;
    const uint32_t slot  = wg_sl * static_cast<uint32_t>(kWavesPerWg) + static_cast<uint32_t>(wave);
    const uint32_t n_slots = wgs_per_group * static_cast<uint32_t>(kWavesPerWg);
    const uint32_t total_qblocks =
        (static_cast<uint32_t>(M) + static_cast<uint32_t>(kQBlockRows) - 1u) /
        static_cast<uint32_t>(kQBlockRows);
    const uint32_t qb0 = group * static_cast<uint32_t>(MQ_BLOCKS);
    if (qb0 >= total_qblocks) return;

    // Cooperative load: MQ_BLOCKS folded query blocks (nibbles + QFMeta) + tau.
    #pragma clang loop unroll(disable)
    for (int b = 0; b < MQ_BLOCKS; ++b) {
        const uint32_t qb = qb0 + static_cast<uint32_t>(b);
        uint8_t* dst_q = s_qf + b * kBlkLds;
        const bool qb_ok = (qb < total_qblocks);
        const uint8_t* src_qn = qb_ok
            ? (qf_qn + static_cast<size_t>(qb) * static_cast<size_t>(kNib)) : nullptr;
        #pragma unroll
        for (int off = 0; off < kNib; off += kBlockThreads * 4) {
            const int bpos = off + tid * 4;
            *reinterpret_cast<uint32_t*>(dst_q + bpos) = qb_ok
                ? *reinterpret_cast<const uint32_t*>(src_qn + bpos) : 0u;
        }
        if (tid < kIdxNumGroups * kQBlockRows) {
            const int g  = tid / kQBlockRows;
            const int rr = tid % kQBlockRows;
            const int qi = static_cast<int>(qb) * kQBlockRows + rr;
            QFMeta mt{0.0f, 0};
            if (qi < M) {
                const size_t mi = static_cast<size_t>(qi) * kIdxNumGroups + static_cast<size_t>(g);
                mt.half_sc = qf_half_sc[mi];
                mt.bias    = qf_bias[mi];
            }
            reinterpret_cast<QFMeta*>(dst_q + kNib)[g * kQBlockRows + rr] = mt;
        }
        if (tid < kQBlockRows) {
            const int qi = static_cast<int>(qb) * kQBlockRows + tid;
            s_tau[b * kQBlockRows + tid] = (qi < M && tau != nullptr) ? tau[qi] : -FLT_MAX;
        }
    }
    __syncthreads();

    const uint32_t key_end = key_base + n_keys;
    const QFBufRsrc k_rsrc = qf_make_buf_rsrc(idx_k_i4);
    const uint32_t n_tiles = (n_keys + 15u) >> 4;

    for (uint32_t t = slot; t < n_tiles; t += n_slots) {
        const uint32_t tile_abs = key_base + (t << 4);
        const uint32_t k_abs    = tile_abs + static_cast<uint32_t>(row);
        const bool     k_valid  = (k_abs < key_end);

#if NEFON_QFOLD_BANKCOLOR
        QFKeyTileCol ktc;
        qf_load_key_tile_col(ktc, k_rsrc, k_abs, k_valid);
#else
        QFKeyTile kt;
        qf_load_key_tile(kt, k_rsrc, k_rsrc, k_abs, k_valid, false);
#endif

        #pragma clang loop unroll(disable)
        for (int b = 0; b < MQ_BLOCKS; ++b) {
            const int qi0 = (static_cast<int>(qb0) + b) * kQBlockRows;
            if (qi0 >= M) break;
            const int      q_i    = qi0 + row;
            const bool     q_live = (q_i < M);
            const uint32_t q_u    = static_cast<uint32_t>(q_i);
            const uint32_t vis = CAUSAL
                ? (q_live
                    ? ((vis_limit != nullptr) ? vis_limit[q_u]
                                              : static_cast<uint32_t>(past_len + q_i + 1))
                    : key_base)
                : key_end;
            const float tau_q = s_tau[b * kQBlockRows + row];

            float lin[8];
#if NEFON_QFOLD_BANKCOLOR
            qf_wmma_linear_tile_col<FOLD_Q_BITS>(s_qf + b * kBlkLds, ktc, row, hi16, lin);
#else
            qf_wmma_linear_tile<FOLD_Q_BITS>(s_qf + b * kBlkLds, kt, row, hi16, lin);
#endif

            uint32_t pass_mask = 0u;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t kk = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                const bool live = q_live && (kk < key_end) && (!CAUSAL || kk < vis);
                const float sv = lin[v];
                if (live && isfinite(sv) && sv >= tau_q) pass_mask |= (1u << v);
            }
            if (pass_mask == 0u) continue;
            const uint32_t n_pass = static_cast<uint32_t>(__builtin_popcount(pass_mask));
            const uint32_t base   = atomicAdd(cand_cnt + q_u, n_pass);
            if (base + n_pass > cand_cap) {
                if (overflow != nullptr) atomicExch(overflow, 1u);
                continue;
            }
            uint32_t w = 0u;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                if ((pass_mask & (1u << v)) == 0u) continue;
                const uint32_t kk = tile_abs + static_cast<uint32_t>((v << 1) | hi16);
                Cand c;
                c.key   = kk;
                c.score = lin[v];
                cands[static_cast<size_t>(q_u) * cand_cap + base + w] = c;
                ++w;
            }
        }
    }
}

// ============================================================================
// Kernel 3: qfold_stage2_gather_rescore_kernel
//   Grid (M * ceil(cand_cap/16)), Block (128). Gathers the Stage-1 shortlist
//   rows (B x 72 B) and overwrites each candidate's score with the exact
//   4-head ReLU Q12 value. This is the paper's "refined mode" rescore and the
//   right choice for 16-query prefill blocks (see FUSED_RESCORE note above).
// ============================================================================
template <int Q_BITS>
__global__ __launch_bounds__(128, 4)
void qfold_stage2_gather_rescore_kernel(
    const uint8_t*  __restrict__ qn4,
    const float*    __restrict__ q_half_sc4,
    const int32_t*  __restrict__ q_bias4,
    const float*    __restrict__ w_scaled,
    const uint8_t*  __restrict__ idx_k_i4,
    const uint32_t* __restrict__ cand_cnt,
    int                          M,
    uint32_t                     cand_cap,
    uint32_t                     tiles_per_q,
    Cand*           __restrict__ cands)
{
    __shared__ __align__(16) uint8_t s_q4[kExactBlockLds<Q_BITS>];

    const uint32_t gid = static_cast<uint32_t>(blockIdx.x);
    const int      tid = static_cast<int>(threadIdx.x);
    const int      lane = tid & 31;
    const int      wave = tid >> 5;
    const int      row  = lane & 15;
    const int      hi16 = lane >> 4;
    const uint32_t qb   = gid / tiles_per_q;
    const uint32_t tile0 = gid % tiles_per_q;

    constexpr int kNib4 = kExactNibbleLds<Q_BITS>;
    for (int b = tid * 4; b < kNib4; b += kBlockThreads * 4) {
        *reinterpret_cast<uint32_t*>(s_q4 + b) =
            *reinterpret_cast<const uint32_t*>(
                qn4 + static_cast<size_t>(qb) * static_cast<size_t>(kNib4) + static_cast<size_t>(b));
    }
    if (tid < kIdxHeads * kIdxNumGroups * kQBlockRows / 4) {
        for (int s = 0; s < 4; ++s) {
            const int idx = tid * 4 + s;
            const int hg  = idx / kQBlockRows;
            const int rr  = idx % kQBlockRows;
            const int qi  = static_cast<int>(qb) * kQBlockRows + rr;
            QFMeta mt{0.0f, 0};
            if (qi < M) {
                const size_t mi = (static_cast<size_t>(qi) * kIdxHeads +
                                   static_cast<size_t>(hg / kIdxNumGroups)) * kIdxNumGroups +
                                  static_cast<size_t>(hg % kIdxNumGroups);
                mt.half_sc = q_half_sc4[mi];
                mt.bias    = q_bias4[mi];
            }
            reinterpret_cast<QFMeta*>(s_q4 + kNib4)[idx] = mt;
        }
    }
    if (tid < kIdxHeads * kQBlockRows) {
        const int h  = tid / kQBlockRows;
        const int rr = tid % kQBlockRows;
        const int qi = static_cast<int>(qb) * kQBlockRows + rr;
        reinterpret_cast<float*>(s_q4 + kNib4 + kExactMetaBytes)[h * kQBlockRows + rr] =
            (qi < M) ? w_scaled[static_cast<size_t>(qi) * kIdxHeads + static_cast<size_t>(h)] : 0.0f;
    }
    __syncthreads();

    // Wave `wave` handles candidate slot block (tile0 * 4 + wave) of query `row`.
    const int      q_i = static_cast<int>(qb) * kQBlockRows + row;
    if (q_i >= M) return;
    const uint32_t q_u = static_cast<uint32_t>(q_i);
    const uint32_t cnt = cand_cnt[q_u];
    const uint32_t slot_base = (tile0 * static_cast<uint32_t>(kWavesPerWg) +
                                static_cast<uint32_t>(wave)) * 16u;
    if (slot_base >= cnt) return;

    // Each lane pulls the key row for candidate slot (slot_base + row).
    const uint32_t ci = slot_base + static_cast<uint32_t>(row);
    const bool     ci_ok = (ci < cnt) && (ci < cand_cap);
    const uint32_t k_abs = ci_ok ? cands[static_cast<size_t>(q_u) * cand_cap + ci].key : 0u;

    const QFBufRsrc k_rsrc = qf_make_buf_rsrc(idx_k_i4);
    QFKeyTile kt;
    qf_load_key_tile(kt, k_rsrc, k_rsrc, k_abs, ci_ok, false);

    float ex[8];
    qf_wmma_exact_tile<Q_BITS>(s_q4, kt, row, hi16, ex);

    #pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint32_t cj = slot_base + static_cast<uint32_t>((v << 1) | hi16);
        if (cj < cnt && cj < cand_cap) {
            cands[static_cast<size_t>(q_u) * cand_cap + cj].score = ex[v];
        }
    }
}

}  // namespace kernels

// ============================================================================
// Host launchers
// ============================================================================

inline constexpr uint32_t qfold_n_qblocks(int M) noexcept {
    return (static_cast<uint32_t>(M) + static_cast<uint32_t>(kQBlockRows) - 1u) /
           static_cast<uint32_t>(kQBlockRows);
}

inline hipError_t launch_qfold_fold_queries(
    const float* d_iq, const float* d_iw_scaled, int M,
    int q_bits, int fold_q_bits, bool fold_positive_only,
    float* d_q_fold_f32, uint8_t* d_qf_qn, float* d_qf_half_sc, int32_t* d_qf_bias,
    QFoldQMeta* d_qf_meta, QFoldResidual* d_qf_resid, hipStream_t stream)
{
    if (M <= 0) return hipSuccess;
    const dim3 grid(static_cast<unsigned>(M)), block(kBlockThreads);
    #define NEFON_QFOLD_FOLD_LAUNCH(QB, FB, POS)                                      \
        kernels::qfold_fold_queries_kernel<QB, FB, POS><<<grid, block, 0, stream>>>(   \
            d_iq, d_iw_scaled, M, d_q_fold_f32, d_qf_qn, d_qf_half_sc, d_qf_bias,      \
            d_qf_meta, d_qf_resid)

    if (q_bits == 12 && fold_q_bits == 12) {
        if (fold_positive_only) NEFON_QFOLD_FOLD_LAUNCH(12, 12, true);
        else                    NEFON_QFOLD_FOLD_LAUNCH(12, 12, false);
    } else if (q_bits == 12 && fold_q_bits == 8) {
        if (fold_positive_only) NEFON_QFOLD_FOLD_LAUNCH(12, 8, true);
        else                    NEFON_QFOLD_FOLD_LAUNCH(12, 8, false);
    } else if (q_bits == 8 && fold_q_bits == 8) {
        if (fold_positive_only) NEFON_QFOLD_FOLD_LAUNCH(8, 8, true);
        else                    NEFON_QFOLD_FOLD_LAUNCH(8, 8, false);
    } else {
        return hipErrorInvalidValue;
    }
    #undef NEFON_QFOLD_FOLD_LAUNCH
    return hipGetLastError();
}

struct QFoldLaunchParams {
    const uint8_t*       qf_qn      = nullptr;
    const float*         qf_half_sc = nullptr;
    const int32_t*       qf_bias    = nullptr;
    const QFoldQMeta*    qf_meta    = nullptr;
    const QFoldResidual* qf_resid   = nullptr;
    const uint8_t*       qn4        = nullptr;
    const float*         q_half_sc4 = nullptr;
    const int32_t*       q_bias4    = nullptr;
    const float*         w_scaled   = nullptr;
    const uint8_t*       idx_k_i4   = nullptr;
    const uint8_t*       k_l2_f16   = nullptr;
    const float*         tau        = nullptr;
    const uint32_t*      vis_limit  = nullptr;
    int                  M          = 0;
    int                  past_len   = 0;
    uint32_t             key_base   = 0u;
    uint32_t             n_keys     = 0u;
    uint32_t             cand_cap   = kDefaultShortlistB;
    uint32_t             wgs_per_qb = 16u;
    int                  q_bits     = 12;
    int                  fold_q_bits= 12;
    bool                 causal     = true;
    bool                 certified  = false;
    bool                 fused_rescore = false;
    int                  mq_blocks  = 1;   // 1 = classic 16q kernel; 2/4 = multi-qblock kernel
    Cand*                cands      = nullptr;
    uint32_t*            cand_cnt   = nullptr;
    uint32_t*            overflow   = nullptr;
};

inline hipError_t launch_qfold_stage1(const QFoldLaunchParams& p, hipStream_t stream) {
    if (p.M <= 0 || p.n_keys == 0u || p.wgs_per_qb == 0u) return hipSuccess;
    if (p.q_bits != 12 || p.fold_q_bits != 12) return hipErrorInvalidValue;
    const uint32_t n_qb = qfold_n_qblocks(p.M);
    if (p.mq_blocks > 1) {
        if (p.certified || p.fused_rescore) return hipErrorInvalidValue;
        const uint32_t mb = static_cast<uint32_t>(p.mq_blocks);
        const uint32_t n_groups = (n_qb + mb - 1u) / mb;
        const dim3 grid(n_groups * p.wgs_per_qb), block(kBlockThreads);
        #define NEFON_QFOLD_MQ_LAUNCH(CAU, MB)                                              \
            kernels::qfold_stage1_mq_screen_kernel<12, 12, CAU, MB><<<grid, block, 0, stream>>>( \
                p.qf_qn, p.qf_half_sc, p.qf_bias, p.tau, p.vis_limit, p.idx_k_i4,             \
                p.M, p.past_len, p.key_base, p.n_keys, p.cand_cap, p.wgs_per_qb,              \
                p.cands, p.cand_cnt, p.overflow)
        if (p.mq_blocks == 2) {
            if (p.causal) NEFON_QFOLD_MQ_LAUNCH(true, 2);
            else          NEFON_QFOLD_MQ_LAUNCH(false, 2);
        } else if (p.mq_blocks == 4) {
            if (p.causal) NEFON_QFOLD_MQ_LAUNCH(true, 4);
            else          NEFON_QFOLD_MQ_LAUNCH(false, 4);
        } else {
            return hipErrorInvalidValue;
        }
        #undef NEFON_QFOLD_MQ_LAUNCH
        return hipGetLastError();
    }
    const dim3 grid(n_qb * p.wgs_per_qb), block(kBlockThreads);

    #define NEFON_QFOLD_LAUNCH(CAU, CERT, FUSE)                                              \
        kernels::qfold_stage1_screen_and_rescore_kernel<12, 12, CAU, CERT, FUSE>             \
            <<<grid, block, 0, stream>>>(                                                    \
                p.qf_qn, p.qf_half_sc, p.qf_bias, p.qf_meta, p.qf_resid,                     \
                p.qn4, p.q_half_sc4, p.q_bias4, p.w_scaled, p.idx_k_i4, p.k_l2_f16,          \
                p.tau, p.vis_limit, p.M, p.past_len, p.key_base, p.n_keys,                   \
                p.cand_cap, p.wgs_per_qb, p.cands, p.cand_cnt, p.overflow)

    if (p.causal) {
        if (p.certified) {
            if (p.fused_rescore) NEFON_QFOLD_LAUNCH(true, true, true);
            else                 NEFON_QFOLD_LAUNCH(true, true, false);
        } else {
            if (p.fused_rescore) NEFON_QFOLD_LAUNCH(true, false, true);
            else                 NEFON_QFOLD_LAUNCH(true, false, false);
        }
    } else {
        if (p.certified) {
            if (p.fused_rescore) NEFON_QFOLD_LAUNCH(false, true, true);
            else                 NEFON_QFOLD_LAUNCH(false, true, false);
        } else {
            if (p.fused_rescore) NEFON_QFOLD_LAUNCH(false, false, true);
            else                 NEFON_QFOLD_LAUNCH(false, false, false);
        }
    }
    #undef NEFON_QFOLD_LAUNCH
    return hipGetLastError();
}

inline hipError_t launch_qfold_stage2_gather_rescore(
    const uint8_t* d_qn4, const float* d_q_half_sc4, const int32_t* d_q_bias4,
    const float* d_w_scaled, const uint8_t* d_idx_k_i4, const uint32_t* d_cand_cnt,
    int M, uint32_t cand_cap, Cand* d_cands, int q_bits, hipStream_t stream)
{
    if (M <= 0 || cand_cap == 0u) return hipSuccess;
    if (q_bits != 12) return hipErrorInvalidValue;
    const uint32_t tiles_per_q =
        (cand_cap + 16u * static_cast<uint32_t>(kWavesPerWg) - 1u) /
        (16u * static_cast<uint32_t>(kWavesPerWg));
    const dim3 grid(qfold_n_qblocks(M) * tiles_per_q), block(kBlockThreads);
    kernels::qfold_stage2_gather_rescore_kernel<12><<<grid, block, 0, stream>>>(
        d_qn4, d_q_half_sc4, d_q_bias4, d_w_scaled, d_idx_k_i4, d_cand_cnt,
        M, cand_cap, tiles_per_q, d_cands);
    return hipGetLastError();
}

#endif  // NEFON_QFOLD_HAS_HIP

}  // namespace qfold
}  // namespace nemochonk
}  // namespace hf
