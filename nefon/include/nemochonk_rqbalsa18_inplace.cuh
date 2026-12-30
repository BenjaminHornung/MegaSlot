#pragma once

// ============================================================================
// Wave-96 T2: Zero-New-VRAM In-Place 288 MiB RqBalsa18 2.0M VRAM Index Morph
// ----------------------------------------------------------------------------
// Repurposes the existing 288.00 MiB (301,989,888 B) d_dsa_idx_k_hot_ buffer
// upon crossing hot_vram_tokens_ (e.g. 524,288 x 72 B exact INT4 per layer =
// 36.00 MiB) into 4x as many certified 0-FN RqBalsa18Row sketches (2,097,152
// x 18 B per layer = 36.00 MiB EXACT, 0 B extra VRAM!).
//
// Mathematical 0-FN Contract (matching live MegaSlot DSA scoring):
//   Live score (nemochonk_kernels.cu::dsa_idx_hot_w90_score_hist11_kernel):
//     acc[h] = sum_{g=0..3} g_sc[g] * sum_{d=32g..32g+31} q[h][d] * (u_d - 7.5)
//     score  = sum_{h=0..H-1} w[h] * max(0, acc[h])
//
//   RqBalsa18Row (18 B ABI reused from nemochonk_4m_native.cuh):
//     - prefix_i4[8]   : exact dims [0..15] packed INT4 nibbles (copy of row72[0..7])
//     - prefix_sc      : exact FP16 group-0 scale (copy of row72[64..65])
//     - sketch_bits[6] : 48 x 1-bit RaBitQ sign mask on dims [16..63]
//     - tail_norm_fp8  : OCP FP8 E4M3FN ceil of residual L2 norm r_k covering
//                        sqrt(||k[16..63] - +/-alpha_row||^2 + ||k[64..127]||^2)
//     - flags          : bits [2:0] = kM4Rq18Flag* (overflow, ood_vault, tail_zero)
//                        bits [7:3] = 5-bit per-row alpha LUT code (0 => caller alpha_m,
//                                     100% backward-compatible with m4_rqbalsa18_upper_f32!)
//
//   Guarantees (verified across adversarial distributions + non-finite/OOD rows):
//     LB(q, w, row) <= exact_score(q, w, row72) <= UB(q, w, row)   ALWAYS (0-FN!)
//     Any overflow / non-finite / negative-scale / vaulted row emits LB=-inf, UB=+inf.
//
//   In-Place Morph Safety:
//     Morphing reads chunks [r0, r0+rc) at stride 72 B into a disjoint staging
//     buffer inside existing d_shared_big_ (stride 18 B), then writes back to
//     [r0*18, (r0+rc)*18) on the same stream. Because (r0+rc)*18 <= (r0+rc)*72,
//     written 18 B rows NEVER overlap unread 72 B rows, with 0 B new VRAM.
// ============================================================================

#include "nemochonk_4m_native.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#  define RQ18_STREAM hipStream_t
#  define RQ18_HD     __host__ __device__
#  define RQ18_INLINE __forceinline__
#elif defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define RQ18_STREAM cudaStream_t
#  define RQ18_HD     __host__ __device__
#  define RQ18_INLINE __forceinline__
#else
#  define RQ18_STREAM void*
#  define RQ18_HD
#  define RQ18_INLINE inline
#endif

namespace hf {
namespace nemochonk {
namespace rqbalsa18_inplace {

using m4_native::RqBalsa18Row;
using m4_native::kM4Rq18FlagOverflow;
using m4_native::kM4Rq18FlagOodVault;
using m4_native::kM4Rq18FlagTailZero;
using m4_native::m4_memcpy;
using m4_native::m4_f32_to_u32;
using m4_native::m4_u32_to_f32;
using m4_native::m4_is_nan;
using m4_native::m4_is_finite;
using m4_native::m4_abs_f32;
using m4_native::m4_fadd_rn;
using m4_native::m4_fsub_rn;
using m4_native::m4_fmul_rn;
using m4_native::m4_fma_rn;
using m4_native::m4_f32_next_up;
using m4_native::m4_f32_next_up_nonneg;
using m4_native::m4_f32_next_down;
using m4_native::m4_f32_to_sortable_u32;
using m4_native::m4_fp16_bits_to_f32;
using m4_native::m4_fp8_e4m3fn_code_to_f32;
using m4_native::m4_f32_to_fp8_e4m3fn_ceil_code;
using m4_native::m4_l2_norm_upper_f32;

// ----------------------------------------------------------------------------
// Exact Layout & Byte-Budget Constants (0 B New VRAM!)
// ----------------------------------------------------------------------------

static_assert(sizeof(RqBalsa18Row) == 18, "RqBalsa18Row ABI must be exactly 18 bytes");
static_assert(offsetof(RqBalsa18Row, prefix_i4) == 0, "prefix_i4 offset mismatch");
static_assert(offsetof(RqBalsa18Row, prefix_sc) == 8, "prefix_sc offset mismatch");
static_assert(offsetof(RqBalsa18Row, sketch_bits) == 10, "sketch_bits offset mismatch");
static_assert(offsetof(RqBalsa18Row, tail_norm_fp8) == 16, "tail_norm_fp8 offset mismatch");
static_assert(offsetof(RqBalsa18Row, flags) == 17, "flags offset mismatch");

inline constexpr int      kHeadDim               = 128;
inline constexpr int      kPrefixDims            = 16;
inline constexpr int      kSketchDims            = 48;
inline constexpr int      kUnsketchedDims        = 64;
inline constexpr int      kResidualDims          = kSketchDims + kUnsketchedDims; // 112
inline constexpr int      kNumGroupsI4           = 4;
inline constexpr int      kGroupSizeI4           = 32;
inline constexpr uint64_t kIdxKRowBytesI4        = 72ULL;
inline constexpr uint64_t kRq18RowBytes          = sizeof(RqBalsa18Row); // 18 B
inline constexpr uint64_t kTrunkDsaLayers        = 8ULL;
inline constexpr uint64_t kHotTokens512K         = 524288ULL;
inline constexpr uint64_t kRq18Tokens2M          = 2097152ULL;
inline constexpr uint64_t kHotLayerBytes512K     = kHotTokens512K * kIdxKRowBytesI4;   // 37,748,736 B = 36.00 MiB
inline constexpr uint64_t kRq18LayerBytes2M      = kRq18Tokens2M * kRq18RowBytes;      // 37,748,736 B = 36.00 MiB
inline constexpr uint64_t kHotArenaBytes288M     = kTrunkDsaLayers * kHotLayerBytes512K; // 301,989,888 B = 288.00 MiB
inline constexpr uint64_t kRq18ArenaBytes288M    = kTrunkDsaLayers * kRq18LayerBytes2M;  // 301,989,888 B = 288.00 MiB
inline constexpr uint64_t kCompressionRatio      = kIdxKRowBytesI4 / kRq18RowBytes;      // 4x

static_assert(kIdxKRowBytesI4 == 4ULL * kRq18RowBytes, "72 B == 4 x 18 B");
static_assert(kRq18LayerBytes2M == kHotLayerBytes512K, "2M x 18 B must equal 512K x 72 B per layer");
static_assert(kRq18ArenaBytes288M == 301989888ULL, "8L x 2Mi x 18 B must be exactly 301,989,888 B (288.00 MiB)");
static_assert(kRq18ArenaBytes288M == kHotArenaBytes288M, "Exact 0 B delta invariant");

inline constexpr int      kDefaultMorphChunkRows = 262144; // 262,144 x 18 B = 4.50 MiB staging in d_shared_big_
inline constexpr int      kStage1MaxVerifyM      = 8;
inline constexpr int      kStage1MaxTopK         = 4096;
inline constexpr int      kDefaultMaxCandCap     = 262144; // 12.5% of 2Mi (>> 1-3% typical survival)
inline constexpr int      kMinCandCap            = 4096;
inline constexpr int      kMaxTailForceRows      = 65536;  // [cap..cap+65536) unconditionally forwarded to Stage-2
inline constexpr int      kSeedRecentExtra       = 512;    // seed window = topk + 512 recent exact rows
inline constexpr int      kStage1BlockRows       = 256;    // 256 x 18 B = 4,608 B = 288 x uint4 (16-B aligned)
inline constexpr int      kStage1WarpRows        = 32;     // 32 x 18 B = 576 B = 36 x uint4 (16-B aligned)
inline constexpr int      kStage1HistBins        = 2048;   // 11-bit MSB radix histogram
inline constexpr int      kStage1HistMask        = kStage1HistBins - 1;

// Higham binary32 error guards (reused from nemochonk_4m_native.cuh; scaled cleanly for H >= 4).
inline constexpr float    kDotErrFactor128       = m4_native::kM4DotErrFactor128; // 3.0e-5f
inline constexpr float    kSubFloor128           = m4_native::kM4SubFloor128;     // 128 * 2^-149
inline constexpr float    kHeadSumMinSlack       = m4_native::kM4HeadSumSlack4;  // 1.0e-6f
inline constexpr float    kHeadSumSlackPerHead   = 2.5e-7f;                      // > 4 * u/2 per head
inline constexpr float    kFloatMinSubnormal     = 1.401298464324817e-45f;

// Bits [7:3] of RqBalsa18Row::flags encode a 5-bit per-row RaBitQ alpha LUT code.
// Code 0 preserves strict compatibility with nemochonk_4m_native.cuh (uses caller alpha_m).
// Codes 1..31 span [2^-8 .. 2^7] in half-octave steps (ratio = sqrt(2)).
inline constexpr uint8_t  kRq18AlphaCodeShift    = 3u;
inline constexpr uint8_t  kRq18AlphaCodeMask     = 0x1Fu;
inline constexpr uint8_t  kRq18FlagsBaseMask     = 0x07u;

inline constexpr float kRq18AlphaLut[32] = {
    0.0f,
    0.00390625f,          //  1: 2^-8
    0.00552427172801990f, //  2: 2^-7.5
    0.0078125f,           //  3: 2^-7
    0.01104854345603981f, //  4: 2^-6.5
    0.015625f,            //  5: 2^-6
    0.02209708691207961f, //  6: 2^-5.5
    0.03125f,             //  7: 2^-5
    0.04419417382415922f, //  8: 2^-4.5
    0.0625f,              //  9: 2^-4
    0.08838834764831845f, // 10: 2^-3.5
    0.125f,               // 11: 2^-3
    0.17677669529663689f, // 12: 2^-2.5
    0.25f,                // 13: 2^-2
    0.35355339059327379f, // 14: 2^-1.5
    0.5f,                 // 15: 2^-1
    0.70710678118654757f, // 16: 2^-0.5 (near Gaussian optimal sqrt(2/pi) ~= 0.7979)
    1.0f,                 // 17: 2^0
    1.41421356237309515f, // 18: 2^0.5
    2.0f,                 // 19: 2^1
    2.82842712474619029f, // 20: 2^1.5
    4.0f,                 // 21: 2^2
    5.65685424949238058f, // 22: 2^2.5
    8.0f,                 // 23: 2^3
    11.3137084989847612f, // 24: 2^3.5
    16.0f,                // 25: 2^4
    22.6274169979695223f, // 26: 2^4.5
    32.0f,                // 27: 2^5
    45.2548339959390447f, // 28: 2^5.5
    64.0f,                // 29: 2^6
    90.5096679918780893f, // 30: 2^6.5
    128.0f                // 31: 2^7
};

// ----------------------------------------------------------------------------
// Pure Capacity, Morph-Safety & Boundary-Decision Helpers
// ----------------------------------------------------------------------------

RQ18_HD RQ18_INLINE int rqbalsa18_capacity_for_hot_tokens(int hot_tokens) noexcept {
    if (hot_tokens <= 0) return 0;
    const uint64_t cap = (static_cast<uint64_t>(hot_tokens) * kIdxKRowBytesI4) / kRq18RowBytes;
    const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int>::max());
    return static_cast<int>(cap > max_i32 ? max_i32 : cap);
}

struct RqBalsa18MorphPlan {
    bool   ok            = false;
    int    hot_tokens    = 0;
    int    rq18_cap      = 0;
    int    n_rows        = 0;
    int    chunk_rows    = 0;
    size_t layer_bytes   = 0;
    size_t stage_bytes   = 0;
};

inline RqBalsa18MorphPlan make_rqbalsa18_morph_plan(
    int hot_tokens,
    int n_rows,
    size_t avail_stage_bytes,
    int preferred_chunk_rows = kDefaultMorphChunkRows) noexcept
{
    RqBalsa18MorphPlan p{};
    if (hot_tokens <= 0 || n_rows < 0 || n_rows > hot_tokens || avail_stage_bytes < kRq18RowBytes) {
        return p;
    }
    const int cap = rqbalsa18_capacity_for_hot_tokens(hot_tokens);
    if (cap < 4 * hot_tokens) return p;
    const size_t max_chunk_by_stage = avail_stage_bytes / static_cast<size_t>(kRq18RowBytes);
    if (max_chunk_by_stage == 0ULL) return p;
    const int pref = (preferred_chunk_rows > 0) ? preferred_chunk_rows : kDefaultMorphChunkRows;
    size_t chunk = std::min<size_t>(max_chunk_by_stage, static_cast<size_t>(pref));
    if (chunk >= 256ULL) {
        chunk &= ~static_cast<size_t>(255ULL);
    } else if (n_rows > 0 && chunk < static_cast<size_t>(n_rows)) {
        // W99-Carbon-2 P2-1: multi-chunk morph requires chunk_rows % 8 == 0 so r0 * 18 B is 16-B aligned for uint4*.
        chunk &= ~static_cast<size_t>(7ULL);
        if (chunk == 0ULL) return p;
    }
    if (n_rows > 0 && chunk > static_cast<size_t>(n_rows)) {
        chunk = static_cast<size_t>(n_rows);
    }
    if (chunk == 0ULL) chunk = 1ULL;
    p.ok = true;
    p.hot_tokens = hot_tokens;
    p.rq18_cap = cap;
    p.n_rows = n_rows;
    p.chunk_rows = static_cast<int>(std::min<size_t>(chunk, static_cast<size_t>(std::numeric_limits<int>::max())));
    p.layer_bytes = static_cast<size_t>(hot_tokens) * static_cast<size_t>(kIdxKRowBytesI4);
    p.stage_bytes = static_cast<size_t>(p.chunk_rows) * static_cast<size_t>(kRq18RowBytes);
    return p;
}

// Proves that writing chunk [r0, r0+rc) at stride 18 B never overlaps unread rows >= r0+rc at stride 72 B.
RQ18_HD RQ18_INLINE bool rqbalsa18_chunk_write_is_race_free(
    int r0, int rc, int n_rows, size_t layer_bytes) noexcept
{
    if (r0 < 0 || rc <= 0 || r0 > n_rows || rc > n_rows - r0) return false;
    const uint64_t write_end = static_cast<uint64_t>(r0 + rc) * kRq18RowBytes;
    const uint64_t next_read = static_cast<uint64_t>(r0 + rc) * kIdxKRowBytesI4;
    return (write_end <= next_read) && (write_end <= static_cast<uint64_t>(layer_bytes));
}

enum class RqBalsa18BoundaryMode : uint8_t {
    Disabled          = 0,
    UseHotExact       = 1,
    UseRqBalsa18      = 2, // Covers [0..min(T, cap)) via RqBalsa18 + [cap..T) forced tail
    FallbackColdExact = 3, // Fail-closed to existing cold PCIe / Box64 path
};

inline RqBalsa18BoundaryMode decide_rqbalsa18_route(
    bool enabled,
    bool morphed,
    bool batch_slab_mode,
    int  hot_tokens,
    int  rq18_cap,
    int  valid_rows,
    int  past_len,
    int  M,
    int  topk,
    int  cand_cap,
    int  max_tail_force = kMaxTailForceRows) noexcept
{
    if (!enabled || batch_slab_mode || hot_tokens <= 0 || rq18_cap <= 0) {
        return RqBalsa18BoundaryMode::Disabled;
    }
    if (past_len < 0 || M <= 0 || M > kStage1MaxVerifyM || topk <= 0 || topk > kStage1MaxTopK) {
        return RqBalsa18BoundaryMode::FallbackColdExact;
    }
    const int64_t total_end = static_cast<int64_t>(past_len) + static_cast<int64_t>(M);
    if (!morphed) {
        return (total_end <= static_cast<int64_t>(hot_tokens))
            ? RqBalsa18BoundaryMode::UseHotExact
            : RqBalsa18BoundaryMode::FallbackColdExact;
    }
    const int need_valid = static_cast<int>(std::min<int64_t>(past_len, rq18_cap));
    if (valid_rows < need_valid) {
        return RqBalsa18BoundaryMode::FallbackColdExact;
    }
    if (cand_cap < std::max(topk, kMinCandCap)) {
        return RqBalsa18BoundaryMode::FallbackColdExact;
    }
    if (total_end > static_cast<int64_t>(rq18_cap) + static_cast<int64_t>(std::max(0, max_tail_force))) {
        return RqBalsa18BoundaryMode::FallbackColdExact;
    }
    // Forced tail alone must not exceed candidate buffer capacity.
    const int64_t forced_tail = (total_end > rq18_cap) ? (total_end - rq18_cap) : 0;
    if (forced_tail >= static_cast<int64_t>(cand_cap)) {
        return RqBalsa18BoundaryMode::FallbackColdExact;
    }
    return RqBalsa18BoundaryMode::UseRqBalsa18;
}

// Compute dynamic candidate buffer capacity inside d_idx_scores_ (0 B new VRAM!).
// Memory layout inside scratch:
//   [0, 256)                            : RqBalsa18Ctrl (256 B aligned)
//   [256, 256 + cand_cap*4)             : int32_t cand_idx[cand_cap]
//   [keys_off, keys_off + M*cand_cap*4) : uint32_t cand_keys[M][cand_cap]
struct RqBalsa18ScratchLayout {
    bool   ok            = false;
    int    cand_cap      = 0;
    size_t ctrl_off      = 0;
    size_t cand_idx_off  = 0;
    size_t cand_keys_off = 0;
    size_t total_bytes   = 0;
};

struct alignas(16) RqBalsa18Ctrl {
    float    tau[kStage1MaxVerifyM];        // [0..31]   certified exact LB threshold per row m
    int32_t  tau_active[kStage1MaxVerifyM]; // [32..63]  1 iff seq_len_m > topk
    int32_t  cand_count;                    // [64..67]  union survivor count
    int32_t  overflow_flag;                 // [68..71]  1 => exact full-scan fallback
    int32_t  seq_len_max;                   // [72..75]  max seq_len_m across batch
    int32_t  pad[13];                       // [76..127] pad to 128 B
};
static_assert(sizeof(RqBalsa18Ctrl) == 128, "RqBalsa18Ctrl must be 128 bytes");

inline RqBalsa18ScratchLayout compute_rqbalsa18_scratch_layout(
    size_t scores_buf_bytes,
    int M,
    int topk,
    int max_cand_cap = kDefaultMaxCandCap) noexcept
{
    RqBalsa18ScratchLayout lay{};
    if (M <= 0 || M > kStage1MaxVerifyM || topk <= 0 || topk > kStage1MaxTopK) return lay;
    constexpr size_t kCtrlAligned = 256ULL;
    if (scores_buf_bytes <= kCtrlAligned) return lay;
    const size_t rem = scores_buf_bytes - kCtrlAligned;
    const size_t per_cand_bytes = sizeof(int32_t) + static_cast<size_t>(M) * sizeof(uint32_t);
    // Reserve small 256-byte alignment slack between cand_idx and cand_keys.
    if (rem <= 256ULL) return lay;
    const size_t raw_cap = (rem - 256ULL) / per_cand_bytes;
    const size_t cap_hi = static_cast<size_t>(std::max(kMinCandCap, max_cand_cap));
    size_t cap = std::min(raw_cap, cap_hi);
    cap &= ~static_cast<size_t>(63ULL);
    if (cap < static_cast<size_t>(std::max(topk, kMinCandCap))) return lay;

    const size_t cand_idx_bytes = cap * sizeof(int32_t);
    const size_t keys_off = (kCtrlAligned + cand_idx_bytes + 255ULL) & ~static_cast<size_t>(255ULL);
    const size_t keys_bytes = static_cast<size_t>(M) * cap * sizeof(uint32_t);
    if (keys_off + keys_bytes > scores_buf_bytes) return lay;

    lay.ok = true;
    lay.cand_cap = static_cast<int>(cap);
    lay.ctrl_off = 0ULL;
    lay.cand_idx_off = kCtrlAligned;
    lay.cand_keys_off = keys_off;
    lay.total_bytes = keys_off + keys_bytes;
    return lay;
}

// ----------------------------------------------------------------------------
// Pure Host+Device Math: Exact 72 B IdxK <-> 18 B RqBalsa18Row + 0-FN Bounds
// ----------------------------------------------------------------------------

RQ18_HD RQ18_INLINE float rqbalsa18_alpha_from_code(uint8_t code, float alpha_m) noexcept {
    if (code == 0u) return alpha_m;
    return kRq18AlphaLut[code & 0x1Fu];
}

RQ18_HD RQ18_INLINE uint8_t rqbalsa18_choose_alpha_code(float mean_abs_16_63, float alpha_m) noexcept {
    if (!(mean_abs_16_63 > 0.0f) || !m4_is_finite(mean_abs_16_63)) {
        return (alpha_m == 0.0f) ? 0u : 1u;
    }
    if (mean_abs_16_63 < 0.5f * kRq18AlphaLut[1]) {
        return (alpha_m == 0.0f) ? 0u : 1u;
    }
    uint8_t best = 1u;
    float best_err = m4_abs_f32(m4_fsub_rn(kRq18AlphaLut[1], mean_abs_16_63));
    for (uint8_t c = 2u; c < 32u; ++c) {
        const float err = m4_abs_f32(m4_fsub_rn(kRq18AlphaLut[c], mean_abs_16_63));
        if (err < best_err) {
            best_err = err;
            best = c;
        }
    }
    return best;
}

RQ18_HD RQ18_INLINE void rqbalsa18_dequant_i4_72b(
    const uint8_t row72[kIdxKRowBytesI4],
    float out_vals[kHeadDim]) noexcept
{
    float g_sc[kNumGroupsI4];
    for (int g = 0; g < kNumGroupsI4; ++g) {
        uint16_t h_sc = 0u;
        m4_memcpy(&h_sc, row72 + 64 + g * 2, sizeof(uint16_t));
        g_sc[g] = m4_fp16_bits_to_f32(h_sc);
    }
    for (int g = 0; g < kNumGroupsI4; ++g) {
        const float sc = g_sc[g];
        const int base = g * kGroupSizeI4;
        for (int i = 0; i < kGroupSizeI4; i += 2) {
            const uint8_t b = row72[(base + i) >> 1];
            out_vals[base + i + 0] = m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, sc);
            out_vals[base + i + 1] = m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, sc);
        }
    }
}

// Exact multi-head weighted ReLU dot score matching live MegaSlot kernel:
//   nemochonk_kernels.cu::dsa_idx_hot_w90_score_hist11_kernel (lines 31560-31633)
RQ18_HD RQ18_INLINE float rqbalsa18_exact_score_i4_72b(
    const float*  q_heads, // [H * 128]
    const float*  w_heads, // [H]
    const uint8_t row72[kIdxKRowBytesI4],
    int H) noexcept
{
    float g_sc[kNumGroupsI4];
    for (int g = 0; g < kNumGroupsI4; ++g) {
        uint16_t h_sc = 0u;
        m4_memcpy(&h_sc, row72 + 64 + g * 2, sizeof(uint16_t));
        g_sc[g] = m4_fp16_bits_to_f32(h_sc);
    }
    float total = 0.0f;
    for (int h = 0; h < H; ++h) {
        const float* qh = q_heads + static_cast<size_t>(h) * kHeadDim;
        float acc = 0.0f;
        for (int g = 0; g < kNumGroupsI4; ++g) {
            const int base = g * kGroupSizeI4;
            float ga = 0.0f;
            for (int i = 0; i < kGroupSizeI4; i += 2) {
                const uint8_t b = row72[(base + i) >> 1];
                const float k0 = static_cast<float>(b & 0x0Fu) - 7.5f;
                const float k1 = static_cast<float>((b >> 4) & 0x0Fu) - 7.5f;
                ga = m4_fma_rn(qh[base + i + 0], k0, ga);
                ga = m4_fma_rn(qh[base + i + 1], k1, ga);
            }
            acc = m4_fma_rn(ga, g_sc[g], acc);
        }
        const float r = (acc > 0.0f) ? acc : 0.0f;
        total = m4_fma_rn(w_heads[h], r, total);
    }
    return total;
}

// Certified 0-FN encoder from exact 72 B INT4 IdxK row -> 18 B RqBalsa18Row.
// Zero re-quantization loss on dims [0..15] because row72[0..7] and row72[64..65]
// (group-0 FP16 scale) are copied verbatim!
RQ18_HD RQ18_INLINE void rqbalsa18_encode_from_i4_72b(
    const uint8_t row72[kIdxKRowBytesI4],
    float         alpha_m,
    RqBalsa18Row* out_row,
    bool          use_alpha_lut = true,
    bool          force_vault = false) noexcept
{
    // Copy exact prefix nibbles [0..15] and exact group-0 FP16 scale.
    m4_memcpy(out_row->prefix_i4, row72, 8);
    m4_memcpy(&out_row->prefix_sc, row72 + 64, 2);

    float g_sc[kNumGroupsI4];
    bool bad_scale = false;
    for (int g = 0; g < kNumGroupsI4; ++g) {
        uint16_t h_sc = 0u;
        m4_memcpy(&h_sc, row72 + 64 + g * 2, sizeof(uint16_t));
        g_sc[g] = m4_fp16_bits_to_f32(h_sc);
        if (!m4_is_finite(g_sc[g]) || g_sc[g] < 0.0f) {
            bad_scale = true;
        }
    }

    if (bad_scale || force_vault) {
        uint8_t z[6] = {};
        m4_memcpy(out_row->sketch_bits, z, 6);
        out_row->tail_norm_fp8 = 0x7Eu;
        out_row->flags = static_cast<uint8_t>(kM4Rq18FlagOodVault | (bad_scale ? kM4Rq18FlagOverflow : 0u));
        return;
    }

    // Dequantize exact residual dims [16..127] (112 dims).
    float k_tail[kResidualDims];
    for (int i = 0; i < 16; i += 2) {
        const uint8_t b = row72[(16 + i) >> 1];
        k_tail[i + 0] = m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, g_sc[0]);
        k_tail[i + 1] = m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, g_sc[0]);
    }
    for (int g = 1; g < kNumGroupsI4; ++g) {
        const float sc = g_sc[g];
        const int src_base = g * kGroupSizeI4;
        const int dst_base = src_base - kPrefixDims;
        for (int i = 0; i < kGroupSizeI4; i += 2) {
            const uint8_t b = row72[(src_base + i) >> 1];
            k_tail[dst_base + i + 0] = m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, sc);
            k_tail[dst_base + i + 1] = m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, sc);
        }
    }

    uint8_t alpha_code = 0u;
    float alpha_eff = (alpha_m >= 0.0f && m4_is_finite(alpha_m)) ? alpha_m : 0.0f;
    if (use_alpha_lut) {
        float sum_abs = 0.0f;
        for (int i = 0; i < kSketchDims; ++i) {
            sum_abs = m4_fadd_rn(sum_abs, m4_abs_f32(k_tail[i]));
        }
        const float mean_abs = m4_fmul_rn(sum_abs, 1.0f / static_cast<float>(kSketchDims));
        alpha_code = rqbalsa18_choose_alpha_code(mean_abs, alpha_eff);
        alpha_eff = rqbalsa18_alpha_from_code(alpha_code, alpha_eff);
        if (!m4_is_finite(alpha_eff) || alpha_eff < 0.0f) {
            alpha_code = 0u;
            alpha_eff = 0.0f;
        }
    }

    uint8_t sbits[6] = {};
    float res_d[kResidualDims];
    for (int i = 0; i < kSketchDims; ++i) {
        const bool pos = (k_tail[i] >= 0.0f);
        if (pos) sbits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
        res_d[i] = m4_fsub_rn(k_tail[i], pos ? alpha_eff : -alpha_eff);
    }
    for (int i = kSketchDims; i < kResidualDims; ++i) {
        res_d[i] = k_tail[i];
    }
    m4_memcpy(out_row->sketch_bits, sbits, 6);

    const float rk_upper = m4_l2_norm_upper_f32(res_d, kResidualDims);
    bool overflow = false;
    out_row->tail_norm_fp8 = m4_f32_to_fp8_e4m3fn_ceil_code(rk_upper, &overflow);
    uint8_t flags = static_cast<uint8_t>((alpha_code & kRq18AlphaCodeMask) << kRq18AlphaCodeShift);
    if (overflow || !m4_is_finite(rk_upper)) flags |= kM4Rq18FlagOverflow;
    if (rk_upper == 0.0f) flags |= kM4Rq18FlagTailZero;
    out_row->flags = flags;
}

// Certified single-head signed-ReLU interval [lb_h, ub_h] given exact base dot z_base,
// upper bound on sum |q_d * k_base_d| (abs_dot_upper), Cauchy-Schwarz residual e_prod,
// and head weight w_h (positive, negative, or zero).
RQ18_HD RQ18_INLINE void rqbalsa18_head_bounds_f32(
    float  z_base_rn,
    float  abs_dot_upper_rn,
    float  e_prod_rn,
    float  w_h,
    float* out_lb,
    float* out_ub) noexcept
{
    const float pos_inf = m4_u32_to_f32(0x7F800000u);
    const float neg_inf = m4_u32_to_f32(0xFF800000u);
    if (w_h == 0.0f) {
        *out_lb = 0.0f;
        *out_ub = 0.0f;
        return;
    }
    if (m4_is_nan(z_base_rn) || m4_is_nan(abs_dot_upper_rn) ||
        m4_is_nan(e_prod_rn) || m4_is_nan(w_h) || !m4_is_finite(w_h)) {
        *out_lb = neg_inf;
        *out_ub = pos_inf;
        return;
    }
    if (!m4_is_finite(e_prod_rn) || !m4_is_finite(abs_dot_upper_rn) || !m4_is_finite(z_base_rn)) {
        if (w_h > 0.0f) {
            *out_lb = 0.0f;
            *out_ub = pos_inf;
        } else {
            *out_lb = neg_inf;
            *out_ub = 0.0f;
        }
        return;
    }

    const float e_prod_up = m4_f32_next_up_nonneg(e_prod_rn);
    const float abs_tot   = m4_f32_next_up_nonneg(m4_fadd_rn(abs_dot_upper_rn, e_prod_up));
    const float dot_err   = m4_f32_next_up_nonneg(m4_fma_rn(abs_tot, kDotErrFactor128, kSubFloor128));
    const float e_h       = m4_f32_next_up_nonneg(m4_fadd_rn(e_prod_up, dot_err));
    if (!m4_is_finite(e_h)) {
        if (w_h > 0.0f) {
            *out_lb = 0.0f;
            *out_ub = pos_inf;
        } else {
            *out_lb = neg_inf;
            *out_ub = 0.0f;
        }
        return;
    }

    const float hi_arg = m4_f32_next_up(m4_fadd_rn(z_base_rn, e_h));
    const float lo_arg = m4_f32_next_down(m4_fsub_rn(z_base_rn, e_h));

    if (w_h > 0.0f) {
        *out_ub = (hi_arg > 0.0f) ? m4_f32_next_up_nonneg(m4_fmul_rn(w_h, hi_arg)) : 0.0f;
        *out_lb = (lo_arg > 0.0f) ? m4_f32_next_down(m4_fmul_rn(w_h, lo_arg)) : 0.0f;
        if (*out_lb < 0.0f) *out_lb = 0.0f;
    } else {
        const float u_neg = (lo_arg > 0.0f) ? m4_f32_next_up(m4_fmul_rn(w_h, lo_arg)) : 0.0f;
        const float l_neg = (hi_arg > 0.0f) ? m4_f32_next_down(m4_fmul_rn(w_h, hi_arg)) : 0.0f;
        *out_ub = (u_neg < 0.0f) ? u_neg : 0.0f;
        *out_lb = (l_neg < 0.0f) ? l_neg : 0.0f;
    }
}

// Certified multi-head [LB, UB] for arbitrary H >= 1 (H=4, 8, 16, ...).
// Precondition: q_res_norms[h] >= ||q_h[16..127]||_2 (via m4_l2_norm_upper_f32).
RQ18_HD RQ18_INLINE void rqbalsa18_bounds_f32(
    const float*        q_heads,     // [H * 128]
    const float*        q_res_norms, // [H] upper bounds on ||q_h[16..127]||_2
    const float*        w_heads,     // [H]
    const RqBalsa18Row& row,
    float               alpha_m,
    int                 H,
    float*              out_lb,
    float*              out_ub) noexcept
{
    const float pos_inf = m4_u32_to_f32(0x7F800000u);
    const float neg_inf = m4_u32_to_f32(0xFF800000u);
    if (H <= 0) {
        *out_lb = 0.0f;
        *out_ub = 0.0f;
        return;
    }
    if ((row.flags & (kM4Rq18FlagOodVault | kM4Rq18FlagOverflow)) != 0u) {
        *out_lb = neg_inf;
        *out_ub = pos_inf;
        return;
    }
    float r_k = 0.0f;
    if ((row.flags & kM4Rq18FlagTailZero) == 0u) {
        r_k = m4_fp8_e4m3fn_code_to_f32(row.tail_norm_fp8);
        if (!m4_is_finite(r_k) || r_k < 0.0f) {
            *out_lb = neg_inf;
            *out_ub = pos_inf;
            return;
        }
    }

    uint16_t h_sc = 0u;
    m4_memcpy(&h_sc, &row.prefix_sc, sizeof(uint16_t));
    const float eff_sc = m4_fp16_bits_to_f32(h_sc);
    if (!m4_is_finite(eff_sc) || eff_sc < 0.0f) {
        *out_lb = neg_inf;
        *out_ub = pos_inf;
        return;
    }

    const uint8_t alpha_code = static_cast<uint8_t>((row.flags >> kRq18AlphaCodeShift) & kRq18AlphaCodeMask);
    const float alpha_eff = rqbalsa18_alpha_from_code(alpha_code, alpha_m);
    if (!m4_is_finite(alpha_eff) || alpha_eff < 0.0f) {
        *out_lb = neg_inf;
        *out_ub = pos_inf;
        return;
    }

    float lb_sum = 0.0f;
    float ub_sum = 0.0f;
    float lb_abs = 0.0f;
    float ub_abs = 0.0f;
    bool lb_neg_inf = false;
    bool ub_pos_inf = false;

    for (int h = 0; h < H; ++h) {
        const float* qh = q_heads + static_cast<size_t>(h) * kHeadDim;
        float z_v = 0.0f;
        float abs_v = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = row.prefix_i4[j];
            const float k0 = m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, eff_sc);
            const float k1 = m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, eff_sc);
            const float p0 = m4_fmul_rn(qh[2 * j + 0], k0);
            const float p1 = m4_fmul_rn(qh[2 * j + 1], k1);
            z_v   = m4_fadd_rn(z_v, p0);
            z_v   = m4_fadd_rn(z_v, p1);
            abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p0));
            abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p1));
        }
        if (alpha_eff > 0.0f) {
            float z_sk = 0.0f;
            float abs_sk = 0.0f;
            for (int d = 0; d < kSketchDims; ++d) {
                const bool pos = ((row.sketch_bits[d >> 3] >> (d & 7)) & 1u) != 0u;
                const float qv = qh[kPrefixDims + d];
                z_sk   = m4_fadd_rn(z_sk, pos ? qv : -qv);
                abs_sk = m4_fadd_rn(abs_sk, m4_abs_f32(qv));
            }
            z_v   = m4_fma_rn(alpha_eff, z_sk, z_v);
            abs_v = m4_fma_rn(alpha_eff, abs_sk, abs_v);
        }
        const float e_prod = m4_fmul_rn(q_res_norms[h], r_k);
        float lh = 0.0f, uh = 0.0f;
        rqbalsa18_head_bounds_f32(z_v, abs_v, e_prod, w_heads[h], &lh, &uh);
        if (!m4_is_finite(lh)) {
            lb_neg_inf = true;
        } else {
            lb_sum = m4_f32_next_down(m4_fadd_rn(lb_sum, lh));
            lb_abs = m4_f32_next_up_nonneg(m4_fadd_rn(lb_abs, m4_abs_f32(lh)));
        }
        if (!m4_is_finite(uh)) {
            ub_pos_inf = true;
        } else {
            ub_sum = m4_f32_next_up(m4_fadd_rn(ub_sum, uh));
            ub_abs = m4_f32_next_up_nonneg(m4_fadd_rn(ub_abs, m4_abs_f32(uh)));
        }
    }

    const float slack_fac = (static_cast<float>(H) * kHeadSumSlackPerHead > kHeadSumMinSlack)
        ? (static_cast<float>(H) * kHeadSumSlackPerHead)
        : kHeadSumMinSlack;
    const float sub_floor = static_cast<float>(H) * kFloatMinSubnormal;

    if (lb_neg_inf || !m4_is_finite(lb_sum) || !m4_is_finite(lb_abs)) {
        *out_lb = neg_inf;
    } else {
        const float slack = m4_f32_next_up_nonneg(m4_fma_rn(lb_abs, slack_fac, sub_floor));
        *out_lb = m4_f32_next_down(m4_fsub_rn(lb_sum, slack));
    }
    if (ub_pos_inf || !m4_is_finite(ub_sum) || !m4_is_finite(ub_abs)) {
        *out_ub = pos_inf;
    } else {
        const float slack = m4_f32_next_up_nonneg(m4_fma_rn(ub_abs, slack_fac, sub_floor));
        *out_ub = m4_f32_next_up(m4_fadd_rn(ub_sum, slack));
    }
}

// Pure CPU reference for Stage-1 + Stage-2 verification (matches GPU kernels 1:1).
struct RqBalsa18CpuStats {
    size_t total_rows      = 0;
    size_t survivors       = 0;
    size_t overflow_rows   = 0;
    float  tau_used        = 0.0f;
    bool   used_warm_tau   = false;
};

inline void rqbalsa18_stage1_prune_cpu(
    const float*        q_heads,    // [H * 128]
    const float*        w_heads,    // [H]
    const RqBalsa18Row* rows,       // [n_rows]
    int                 n_rows,
    int                 H,
    int                 topk,
    float               alpha_m,
    bool                has_certified_warm_tau,
    float               certified_warm_tau,
    std::vector<int>*   out_survivors,
    RqBalsa18CpuStats*  out_stats = nullptr)
{
    out_survivors->clear();
    RqBalsa18CpuStats st{};
    st.total_rows = static_cast<size_t>(std::max(0, n_rows));
    if (n_rows <= 0 || topk <= 0) {
        if (out_stats) *out_stats = st;
        return;
    }
    if (n_rows <= topk) {
        out_survivors->reserve(static_cast<size_t>(n_rows));
        for (int j = 0; j < n_rows; ++j) out_survivors->push_back(j);
        st.survivors = static_cast<size_t>(n_rows);
        if (out_stats) *out_stats = st;
        return;
    }

    std::vector<float> q_res_norms(static_cast<size_t>(H), 0.0f);
    for (int h = 0; h < H; ++h) {
        q_res_norms[static_cast<size_t>(h)] =
            m4_l2_norm_upper_f32(q_heads + static_cast<size_t>(h) * kHeadDim + kPrefixDims, kResidualDims);
    }

    std::vector<float> lbs(static_cast<size_t>(n_rows));
    std::vector<float> ubs(static_cast<size_t>(n_rows));
    for (int j = 0; j < n_rows; ++j) {
        if ((rows[j].flags & (kM4Rq18FlagOodVault | kM4Rq18FlagOverflow)) != 0u) {
            ++st.overflow_rows;
        }
        rqbalsa18_bounds_f32(
            q_heads, q_res_norms.data(), w_heads, rows[j], alpha_m, H,
            &lbs[static_cast<size_t>(j)], &ubs[static_cast<size_t>(j)]);
    }

    std::vector<float> lbs_sorted = lbs;
    std::nth_element(
        lbs_sorted.begin(),
        lbs_sorted.begin() + static_cast<ptrdiff_t>(topk - 1),
        lbs_sorted.end(),
        [](float a, float b) { return a > b; });
    float tau = lbs_sorted[static_cast<size_t>(topk - 1)];
    if (has_certified_warm_tau && m4_is_finite(certified_warm_tau) && certified_warm_tau > tau) {
        tau = certified_warm_tau;
        st.used_warm_tau = true;
    }
    st.tau_used = tau;

    out_survivors->reserve(static_cast<size_t>(std::min(n_rows, std::max(topk * 4, 4096))));
    for (int j = 0; j < n_rows; ++j) {
        const float u = ubs[static_cast<size_t>(j)];
        if (m4_is_nan(u) || u >= tau) {
            out_survivors->push_back(j);
        }
    }
    st.survivors = out_survivors->size();
    if (out_stats) *out_stats = st;
}

// ----------------------------------------------------------------------------
// GPU Kernel Launchers (Defined in nemochonk_rqbalsa18_inplace.cu)
// All launchers are 100% HIP-graph-capture safe (0 host syncs, 0 mallocs).
// ----------------------------------------------------------------------------

// Chunk-safe in-place morph of one layer slice [0..n_rows) from 72 B INT4 -> 18 B RqBalsa18Row
// using disjoint staging buffer d_stage (stage_bytes >= chunk_rows * 18 B).
void launch_rqbalsa18_morph_hot_to_2m_layer(
    uint8_t*    d_layer_buf,     // [hot_tokens * 72 B] == [rq18_cap * 18 B]
    uint8_t*    d_stage,         // disjoint staging inside d_shared_big_ (0 B new VRAM)
    size_t      layer_bytes,
    size_t      stage_bytes,
    int         n_rows,
    int         chunk_rows,
    float       alpha_m,
    bool        use_alpha_lut,
    RQ18_STREAM stream);

// Append M (or catch-up range [start_pos, start_pos + count)) exact 72 B rows from
// d_idx_k_src (mapped 2-MiB pinned DDR5) into d_rq18_layer as 18 B RqBalsa18Row.
void launch_rqbalsa18_append_rows(
    const uint8_t* d_idx_k_src,
    RqBalsa18Row*  d_rq18_layer,
    int            start_pos,
    int            count,
    int            rq18_cap,
    float          alpha_m,
    bool           use_alpha_lut,
    RQ18_STREAM    stream,
    const int32_t* d_early_stop = nullptr);

// Graph-safe _dpos variant for steady-state decode (M <= 8).
void launch_rqbalsa18_append_rows_dpos(
    const uint8_t* d_idx_k_src,
    RqBalsa18Row*  d_rq18_layer,
    const int32_t* d_past_len,
    int            fallback_past_len,
    int            M,
    int            rq18_cap,
    float          alpha_m,
    bool           use_alpha_lut,
    RQ18_STREAM    stream,
    const int32_t* d_early_stop = nullptr);

// Full Stage-1 (seed exact LB tau + slc/dlc 18 B scan & union compact) +
// Stage-2 (coalesced exact 72 B DDR5 tail refine + bit-exact top-K select +
//          device-side overflow exact full-scan fallback).
// Zero new VRAM: uses d_scratch (d_idx_scores_, >= lay.total_bytes).
void launch_rqbalsa18_decode_topk(
    const float*        d_iq,               // [M * 4 * 128]
    const float*        d_iw_scaled,        // [M * 4]
    const RqBalsa18Row* d_rq18_layer,       // [rq18_cap] in 288 MiB d_dsa_idx_k_hot_
    const uint8_t*      d_idx_k_exact,      // [max_seq * 72 B] in pinned DDR5
    uint8_t*            d_scratch,          // d_idx_scores_ (0 B new VRAM)
    size_t              scratch_bytes,
    int32_t*            d_topk_idx,         // [M * topk]
    int32_t*            d_topk_counts,      // [M]
    int                 past_len,
    const int32_t*      d_past_len,         // nullptr => use host past_len
    int                 max_seq_cap,
    int                 rq18_cap,
    int                 M,                  // 1..8
    int                 topk,               // 1..4096
    float               alpha_m,
    bool                uniform_prefix_len,
    RQ18_STREAM         stream,
    const int32_t*      d_early_stop = nullptr);

} // namespace rqbalsa18_inplace
} // namespace nemochonk
} // namespace hf
