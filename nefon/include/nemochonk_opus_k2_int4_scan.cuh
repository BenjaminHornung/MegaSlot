#pragma once

// ============================================================================
// Opus 5.6 Top-12 #4: K2 INT4-WMMA DSA Prefill Scan + Warm Threshold
// ============================================================================
// Production RDNA3 (gfx1100/1101/1102/1150) Wave32 port of Opus 5.6's K2
// exact INT4-WMMA indexer prefill scorer + warm-threshold candidate filter,
// adapted zero-copy to the engine's exact 72 B/tok WHT-128 group-32 mid-riser
// INT4 idx_k layout (nemochonk_kernels.cuh::dsa_idx_k_row_bytes_i4(128) = 72):
//   - Bytes  0..63: 128 unsigned 4-bit nibbles u_{j,d} in [0..15]
//                   (byte d/2, low nibble for even d, high nibble for odd d)
//   - Bytes 64..71: 4 x IEEE-754 binary16 group-32 scales g_sc_{j,g}, g=0..3
//   - Dequantized key: k_{j,d} = (u_{j,d} - 7.5f) * g_sc_{j, d >> 5}
//   - Engine score:
//       dot(m, h, j) = sum_{g=0..3} g_sc_{j,g} * sum_{d=32g..32g+31} q_{m,h,d} * (u_{j,d} - 7.5)
//       score(m, j)  = sum_{h=0..3} w_{m,h} * max(0, dot(m, h, j))
//
// Exact mid-riser integer arithmetic via v_wmma_i32_16x16x16_iu4_w32:
//   2 * sum_{d=32g..32g+31} q_int[d] * (u[d] - 7.5)
//     = 2 * sum_{d=32g..32g+31} q_int[d] * u[d] - 15 * qsum[m, h, g]
//   - Q_BITS = 12 (default): q_int in [-2047..2047], 3-slice Horner iu4 WMMA
//       q_int = 256 * q_hi(int4) + 16 * q_mid(uint4) + q_lo(uint4)
//       -> < 1e-3 relative parity vs unquantized FP32 q!
//       -> 81.92 effective TOPS on RX 7900 XTX (245.76 TOPS raw iu4 rate)
//   - Q_BITS =  8 (Opus K2 fast mode): q_int in [-127..127], 2-slice iu4 WMMA
//       q_int = 16 * q_hi(int4) + q_lo(uint4)
//       -> bit-exact vs INT8-quantized q reference!
//       -> 122.88 effective TOPS on RX 7900 XTX
//   - Every group-32 integer value satisfies |2*I - 15*qsum| <= 982,560 < 2^20
//     (far below INT32_MAX and 2^24, so int32->float conversion is exact!).
//
// Design invariants:
//   - Strictly NO __global__ or __device__ definitions in this header.
//   - Zero-copy key reads using 8-byte aligned uint2 loads (72 % 16 == 8!).
//   - Scratch layout strictly <= 8 MiB (reuses existing d_idx_scores_).
//   - Default env gate NEFON_DSA_OPUS_K2_SCAN=0 (opt-in, zero default change).
//   - W28-5 Q-FOLD-EXACT 4->1 fast path is gated by NEFON_DSA_QFOLD_SCAN=0
//     (opt-in; see opus_k2_qfold_*_env below). 0 => bit-identical legacy Q12
//     path and 0 B auxiliary scratch.
//   - Self-contained C++20 header: compiles cleanly under hipcc and plain g++
//     with -Wall -Wextra -Werror.
// ============================================================================

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define NEFON_OPUS_K2_HAS_HIP 1
#else
#define NEFON_OPUS_K2_HAS_HIP 0
#endif

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define NEFON_OPUS_K2_HD __host__ __device__ inline
#else
#define NEFON_OPUS_K2_HD inline
#endif

namespace hf {
namespace nemochonk {
namespace opus_k2 {

#if NEFON_OPUS_K2_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

// ============================================================================
// Constants & POD Types
// ============================================================================

inline constexpr int      kIdxHeads             = 4;
inline constexpr int      kIdxDim               = 128;
inline constexpr int      kIdxGroupSize         = 32;
inline constexpr int      kIdxNumGroups         = kIdxDim / kIdxGroupSize;    // 4
inline constexpr int      kIdxKTiles            = kIdxDim / 16;               // 8
inline constexpr size_t   kIdxKNibbleBytes      = static_cast<size_t>(kIdxDim / 2);          // 64
inline constexpr size_t   kIdxKScaleBytes       = static_cast<size_t>(kIdxNumGroups) * 2ULL; // 8
inline constexpr size_t   kIdxKRowBytesI4       = kIdxKNibbleBytes + kIdxKScaleBytes;        // 72
inline constexpr int      kQBlockRows           = 16;
inline constexpr int      kKeyTileRows          = 16;
inline constexpr int      kWaveSize             = 32;
inline constexpr int      kWavesPerWg           = 4;
inline constexpr int      kBlockThreads         = kWaveSize * kWavesPerWg;      // 128
inline constexpr int      kDefaultQBits         = 12;
inline constexpr int      kDefaultTopK          = 2048;
inline constexpr size_t   kMaxScratchBytes      = 8ULL << 20;                 // 8 MiB hard cap
inline constexpr uint32_t kDefaultMaxQTile      = 64u;                        // matches engine M_Q=64
inline constexpr uint32_t kDefaultCandCap       = 16128u;                     // 7.93 MiB <= 8 MiB @ M_Q=64, Q12
inline constexpr uint32_t kMaxAutoCandCap       = 16128u;                     // larger => caller uses dense scan
inline constexpr int      kMaxWarmSample        = 8192;                       // strided tau sample cap (power of 2)
inline constexpr float    kWarmRankZ            = 4.0f;                       // sigma slack of the estimated tau rank
inline constexpr size_t   kScratchAlign         = 256ULL;
inline constexpr int      kQ8BytesPerQBlock     = kIdxHeads * kIdxKTiles * kQBlockRows * 16;  // 8,192 B
inline constexpr int      kQ12Plane0Bytes       = kQ8BytesPerQBlock;                          // 8,192 B
inline constexpr int      kQ12Plane1Bytes       = kIdxHeads * kIdxKTiles * kQBlockRows * 8;   // 4,096 B
inline constexpr int      kQ12BytesPerQBlock    = kQ12Plane0Bytes + kQ12Plane1Bytes;          // 12,288 B

static_assert(kIdxKRowBytesI4 == 72ULL, "idx_k INT4 row must be exactly 72 bytes");
static_assert(kQ8BytesPerQBlock == 8192, "q8 block must be 8 KiB");
static_assert(kQ12BytesPerQBlock == 12288, "q12 block must be 12 KiB");

struct alignas(8) OpusK2Cand {
    uint32_t key;
    float    score;
};
static_assert(sizeof(OpusK2Cand) == 8, "OpusK2Cand must be 8 bytes");

struct OpusK2ScratchLayout {
    size_t max_queries      = 0;   // rounded up to multiple of 16
    size_t cand_cap         = 0;   // candidate slots per query row
    int    q_bits           = kDefaultQBits;

    size_t qn_offset        = 0;
    size_t qn_bytes         = 0;
    size_t q_half_sc_offset = 0;
    size_t q_half_sc_bytes  = 0;
    size_t q_bias_offset    = 0;
    size_t q_bias_bytes     = 0;
    size_t w_offset         = 0;
    size_t w_bytes          = 0;
    size_t tau_offset       = 0;
    size_t tau_bytes        = 0;
    size_t vis_offset       = 0;
    size_t vis_bytes        = 0;
    size_t cand_cnt_offset  = 0;
    size_t cand_cnt_bytes   = 0;
    size_t tie_cnt_offset   = 0;
    size_t tie_cnt_bytes    = 0;
    size_t overflow_offset  = 0;
    size_t overflow_bytes   = 0;
    size_t cands_offset     = 0;
    size_t cands_bytes      = 0;

    size_t total_bytes      = 0;
    bool   valid            = false;
    bool   fits_8mib        = false;
};

struct OpusK2ScanParams {
    const float*    d_iq         = nullptr; // [M, 4, 128] FP32 WHT-128 indexer queries
    const float*    d_iw_scaled  = nullptr; // [M, 4] signed scaled head weights
    const uint8_t*  d_idx_k_i4   = nullptr; // [key_base + n_keys, 72] packed INT4 idx_k cache
    const float*    d_warm_tau   = nullptr; // Optional [M] lower-bound threshold per query (null => -FLT_MAX)
    const uint32_t* d_vis_limit  = nullptr; // Optional [M] exclusive causal key limit (null => past_len+m+1)
    const int32_t*  d_seed_keys  = nullptr; // Optional [M, seed_k] (or [1, seed_k] if seed_row_stride==0) seed indices
    int             seed_k       = 0;       // Valid when d_seed_keys != nullptr
    int             seed_row_stride = -1;   // <0 => seed_k (per-query); 0 => broadcast row 0
    bool            seed_union_recent = false; // Union d_seed_keys (< win_lo) with recent [win_lo, vis)
    int             recent_window_k = 0;    // 0 => topk; >= topk scores recent window when warm tau computed
    int             strided_sample_k = 0;   // >0 => WMMA strided sample across [key_base, vis) (e.g. 4096)
    // <= 0: tau_sample is the topk-th largest sample score (guaranteed bound, but keeps ~n*topk/sample keys!).
    //  > 0: tau_sample is the opus_k2_sample_rank()-th largest sample score (estimate, keeps ~topk + slack keys).
    //       Exactness is then certified per row by cand_cnt[m] >= topk; failing rows need the overflow rescue.
    float           strided_rank_z = 0.0f;
    int             topk         = kDefaultTopK;

    int             M            = 0;       // Number of queries in this launch (up to 2048 w/ large scratch)
    int             past_len     = 0;       // Used when causal=true && d_vis_limit==nullptr
    uint32_t        key_base     = 0;       // First absolute key index inside d_idx_k_i4 to scan
    uint32_t        n_keys       = 0;       // Number of keys starting at key_base to scan
    uint32_t        cand_cap     = kDefaultCandCap;
    int             q_bits       = kDefaultQBits; // 8 or 12
    bool            causal       = true;
    bool            emit_dense_scores = false;    // Optional dense output into d_dense_scores
    float*          d_dense_scores    = nullptr;  // [M, score_stride] when emit_dense_scores=true
    size_t          score_stride      = 0;
    float           tau_margin        = 0.0f;     // Optional subtracted safety margin on tau
    bool            allow_large_scratch = false;  // Allow total_bytes > 8 MiB when scratch_bytes >= total_bytes

    // --- Sprint-2C: certified 0-FN SID active-block pruning ------------------
    // Optional ascending list of SID block ids that survived the Dual-Page /
    // GPU-SID 0-FN block screen. When set (and the DSA-Indexer v2 path is taken)
    // Stage-1 scans only those blocks instead of the dense [key_base, key_base +
    // n_keys) window; Stage-2 is unaffected because it rescores Stage-1
    // survivors. Ignored by every other scan path.
    //
    // Contract (violations cost work, never correctness):
    //   * entries are STRICTLY ASCENDING -- the causal early-out breaks on the
    //     first fully-invisible strip and relies on monotone key order;
    //   * sid_block_size is a power of two and >= 64, so one SID block is a whole
    //     number of 64-key Stage-1 strips (256 keys = exactly 4 strips);
    //   * key_base is a multiple of sid_block_size;
    //   * block ids are absolute (block b covers keys [b*sid_block_size,
    //     (b+1)*sid_block_size)) and lie inside the scanned window.
    // Any failed precondition makes the launcher keep the dense scan, and a
    // below-window entry only costs a redundant strip.
    //
    // Skipping must be certified 0-FN upstream: the block screen has to prove
    // that no key inside a dropped block can beat tau, or candidates are lost.
    const int32_t*  d_active_blocks = nullptr; // [n_active_blocks] ascending block ids
    int             n_active_blocks = 0;       // 0 / nullptr => dense scan (bit-identical)
    // Optional device-side exact entry count (e.g. the engine's
    // d_sid_gpu_active_count_). When set, n_active_blocks only has to be a host
    // upper bound (the live block count) and the kernel clamps its step slice to
    // min(n_active_blocks, *d_active_count) -- so the 0-FN block screen and this
    // scan stay on one stream with no D2H synchronisation between them.
    const int32_t*  d_active_count  = nullptr; // [1] device int32, <= n_active_blocks
    int             sid_block_size  = 256;     // keys per SID block (matches sid_gpu_block_size_)

    // --- Wave-80 Pillar 3: Mode-B compact slab remap + forced V2_INLINE ------
    // Optional compact-to-original 4096-row slab base map:
    //   orig_key = d_slab_orig_base[c >> 12] + (c & 4095u)
    // nullptr => contiguous indexing (bit-identical to legacy behavior).
    const uint32_t* d_slab_orig_base  = nullptr; // [num_compact_slabs] strictly ascending orig_row_base
    int             num_compact_slabs = 0;
    bool            force_v2_inline   = false;   // true => force OpusK2 V2_INLINE Q12 path

    // Caller-owned scratch buffer (reuses existing <= 8 MiB d_idx_scores_).
    void*           d_scratch      = nullptr;
    size_t          scratch_bytes  = 0;
    // Optional output copies (may be null; counts/overflow always live inside scratch too).
    OpusK2Cand*     d_out_cands    = nullptr; // Override candidate output (null => scratch cands slot)
    uint32_t*       d_out_cnt      = nullptr; // Optional [M] copy destination (null => scratch slot)
    uint32_t*       d_out_overflow = nullptr; // Optional [1] copy destination (null => scratch slot)
};

// ============================================================================
// Env Gate & Scratch Budget Calculators
// ============================================================================

inline bool opus_k2_parse_bool_str(const char* raw, bool default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    auto eq_ci = [&](std::string_view target) noexcept -> bool {
        size_t i = 0;
        while (raw[i] != '\0' && i < target.size()) {
            const unsigned char c = static_cast<unsigned char>(raw[i]);
            if (std::tolower(c) != target[i]) return false;
            ++i;
        }
        return raw[i] == '\0' && i == target.size();
    };
    if (eq_ci("1") || eq_ci("true") || eq_ci("on") || eq_ci("yes")) return true;
    if (eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no")) return false;
    return default_val;
}

// Default OFF (0). Opt-in via NEFON_DSA_OPUS_K2_SCAN=1.
inline bool opus_k2_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_SCAN"), false);
}

// Default OFF (0). Opt-in via NEFON_DSA_OPUS_K2_STRICT_FALLBACK=1 (sync-checks overflow for dense retry).
inline bool opus_k2_strict_fallback_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_STRICT_FALLBACK"), false);
}

// Minimum key count for certified 0-FN two-stage Q_BITS=8 screen -> exact Q_BITS=12 rescore.
inline constexpr uint32_t kTwoStageMinKeys = 8192u;

// Default ON (1). Opt-out via NEFON_DSA_OPUS_K2_TWOSTAGE=0.
// When Q_BITS=12 and warm-tau (!emit_dense_scores) runs on n_keys >= kTwoStageMinKeys,
// Stage 1 screens in LDS with exact balanced Q_BITS=8 + certified per-(query,group) x
// per-(key,group) L2 Cauchy-Schwarz error bound (0-FN, ~17-25x tighter than L1 on
// kurtotic/outlier WHT-128 keys), and surviving (q, k) pairs are rescored inline from
// L1-hot Q12 + key tile (1 kernel launch, 0 extra HBM reads, 0 extra candidate overflow,
// 0-ULP bit-identical to single-stage Q_BITS=12).
inline bool opus_k2_twostage_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_TWOSTAGE"), true);
}

// Minimum query count for DSA-Indexer v2 (MQ=64 key-sharing Stage-1 + decoupled Stage-2 Q12).
inline constexpr int kOpusK2V2MinQueries = 16;

// Default OFF (0). Opt-in via NEFON_DSA_OPUS_K2_V2=1 (Sprint-1B Part 2):
//   - Stage 1 (MQ=64, 256 threads = 8 warps = 4 qblocks x 2 key-subtiles):
//     cooperatively loads each 32-key strip ONCE into double-buffered LDS (4x lower
//     key HBM traffic and 4x fewer k_l2 norm computations vs legacy twostage), runs
//     pure Q8+k_l2 WMMA with ZERO inline Q12 rescore, and writes surviving (q, k)
//     pairs into caller-owned d_cands (0 MiB extra VRAM!).
//   - Stage 2 (1 Wave32 per query row, LDS-cached 912 B qn12/meta/w):
//     reads survivors coalesced at 100% lane utilization, computes exact 0-ULP
//     Q12 scores matching k2_wmma_score_tile_loaded<12>, and compacts keepers
//     in-place into d_cands with exact cand_cnt / overflow semantics (0-FN).
inline bool opus_k2_v2_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_V2"), false);
}

// ============================================================================
// W52 Lever B2: single-kernel inline-Q12 DSA indexer (MQ=32)   [default OFF]
// ============================================================================
// Opt-in via NEFON_DSA_OPUS_K2_V2_INLINE=1 (only consulted when the V2 path is
// already selected). It replaces the V2 Stage-1 + Stage-2 pair with ONE kernel:
//
//   * MQ = 32 queries/CTA (2 q-blocks) and 128 keys/strip (kV2iKeySubtiles = 8,
//     a power of two, so the SID spb_shift/spb_mask contract still holds
//     exactly -- a 256-key SID block is exactly 2 logical 128-key steps).
//   * Both Q12 nibble planes (p0 = [hi|mid], p1 = [lo], 12,288 B) plus the Q12
//     meta/w tables live in LDS, so the exact Q12 score is computed in-place by
//     the UNCHANGED k2_wmma_score_tile_loaded<12>() -- the key tile is simply
//     rebuilt into a K2KeyTile from the LDS strip, which is bit-for-bit the same
//     data k2_load_key_tile_rsrc() would have fetched from HBM.
//   * Because the scores are exact, Stage 2 disappears entirely: the 72 B
//     scattered per-candidate idx_k re-reads (240-430 GB @ 138K) are gone, and
//     out_cands/cand_cnt already hold the compacted, exactly-scored keeper set.
//
// Equivalence to V2 (Stage 1 + Stage 2) is structural rather than statistical:
// V2's Stage-1 Q8+k_l2 screen is a certified 0-FN SUPERSET filter whose only
// job is to decide which (q, k) pairs reach Stage 2, and Stage 2 then applies
// `keep = (s12 > tq) || (k_abs < tie_win_end && s12 == tq)` to the exact Q12
// score. The inline kernel evaluates that identical rule on the identical
// score for every visible key, so it yields the same keeper set and the same
// cand_cnt / overflow_flag semantics, with the 0-ULP tie rule intact.
//
// Stage 1's Inf/NaN escapes (bad_mask / nan_mask) are therefore not carried
// over: they exist only to FORCE such a key into Stage 2, which then decides it
// by the exact Q12 score. The score itself stays finite -- fmaxf(0.0f, acc_h)
// maps a NaN head accumulator to 0.0f -- so that decision is a real comparison
// in both paths and the inline kernel just reaches it one step earlier.
// Query-side badness (non-finite w, or a Q12 scale outside the safe normal FP32
// range) still routes the whole row to the exact overflow rescue, as V2 does.
//
// NOTE: the Q8 pre-screen is deliberately NOT carried over. Once the Q12 planes
// are resident in LDS the screen is pure overhead: its warp-wide ballot is taken
// over a 16-query x 16-key tile, and at realistic tau densities (~1.5% of keys
// per query) the probability that a tile contains no survivor at all is
// (1 - 0.015)^256 ~ 2e-6, i.e. the gate admits essentially every tile while
// still paying 4 of the 6 k2_wmma_iu4 calls the exact Q12 pass needs.
inline bool opus_k2_v2_inline_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_V2_INLINE"), false);
}

// ============================================================================
// W92-P2: Q8 Upper-Bound Screen + Lazy L1 0-ULP Q12 Rescore inside V2_INLINE
// ============================================================================
// Default OFF (0). Opt-in via NEFON_DSA_OPUS_K2_V2_INLINE_Q8R=1 (active only on
// the V2_INLINE Q12 path; 0 behavior change when 0).
// Cuts s_q LDS (29,184 -> 21,504 B) so total static LDS drops 64,012 -> 58,380 B
// (57.01 KiB, fitting 2 CTAs/WGP on gfx1100 128 KiB/WGP), cuts iu4 WMMAs
// 96 -> 64/tile, removes all 16 inner sched_barrier(0), halves gp=1 sc loads,
// and lazily rescores only UB >= tau survivors (exact 0-ULP Q12, fail-closed
// on Inf/NaN).
inline bool opus_k2_v2_inline_q8r_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R"), false);
}

// ============================================================================
// W53C Lever L6(a): Pigeonhole-certified deterministic 0-FN tau_exact seeding
// ============================================================================
// Default OFF (0). Opt-in via NEFON_DSA_OPUS_K2_PIGEONHOLE_TAU=1.
//
// Production today seeds the warm threshold from a 4,096-key UNIFORM strided
// sample and then takes the opus_k2_sample_rank() order statistic with
// kWarmRankZ = 4.0 sigma of binomial slack (nemochonk_kernels.cu sets
// strided_rank_z = kWarmRankZ). That rank is an *estimate*, not a bound: it
// deliberately walks down to a lower score than the true s_(topk) so that rows
// whose candidate count falls short are rescued by the overflow fallback.
//
// With this gate the warm pass instead scores a deterministic structured subset
//     S_0(q) = [0 .. 127]                     (128 attention-sink keys)
//            u [span-1536 .. span-1)          (1,536 local causal keys)
//            u 1,408 strided far keys in [128 .. span-1537)
// of exactly kPigeonSampleK = 3,072 DISTINCT valid keys, and takes the EXACT
// topk-th largest score inside S_0 (rank_z = 0 => opus_k2_sample_rank() returns
// topk verbatim, tau_margin = 0).
//
// 0-FN proof (probability 1.000000, no statistical slack):
//   S_0(q) is a subset of [0, v_q) and its 3,072 offsets are pairwise distinct
//   (see opus_k2_pigeonhole_offset below), so at least topk distinct VALID keys
//   have exact Q12 score >= tau_exact(q) = s_(topk)(S_0(q)). The true topk-th
//   largest score over ALL valid keys is therefore >= tau_exact(q), i.e. no key
//   of the true top-topk set can ever be pruned. The same argument holds when
//   the hist pass drops some samples as non-causal: it only certifies tau when
//   s_valid_cnt >= topk, and those survivors are still distinct valid keys.
//
// It is also 25% cheaper (3,072 vs 4,096 scored keys) and tightens tau on
// sink/local-heavy heads, which is where the uniform sample underestimates.
inline bool opus_k2_pigeonhole_tau_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_PIGEONHOLE_TAU"), false);
}

// ============================================================================
// Wave-28 #5 (W29-B3): Q-FOLD-EXACT 4->1 linear-indexer fast-path gates
// ============================================================================
// Default OFF (0). Opt-in via NEFON_DSA_QFOLD_SCAN=1: enables the 2-stage
// Q-FOLD-EXACT candidate path inside launch_opus_k2_int4_wmma_dsa_scan when
// q_bits == 12, H == 4, candidate mode (!emit_dense_scores), the strided-sample
// warm-topk path, and n_keys >= NEFON_DSA_QFOLD_MIN_K. Per-query head alignment
// rho = ||sum_{w>0} w_h q_h|| / sum_{w>0} w_h ||q_h|| is checked per 16-query
// Stage-1 block: when EVERY valid row of the block is below
// NEFON_DSA_QFOLD_MIN_RHO (default 0.65), the block is routed to the exact
// 4-head Q12 rescue (i.i.d./anti-correlated heads where ReLU head cancellation
// breaks the linear proxy). NEFON_DSA_QFOLD_MIN_RHO <= 0 disables the gate
// kernel entirely (0 extra launches, 0 rejected rows). When
// NEFON_DSA_QFOLD_SCAN=0 (default) the launcher is bit-identical to the legacy
// Q12 path and allocates 0 B.
inline constexpr int   kQFoldDefaultTopkB = 4096;
inline constexpr int   kQFoldMinTopkB     = 2048;
inline constexpr int   kQFoldMaxTopkB     = 8192;
inline constexpr int   kQFoldDefaultMinK  = 8192;
inline constexpr float kQFoldDefaultMinRho = 0.65f;
inline constexpr int   kQFoldSampleKMin    = 1024;
inline constexpr int   kQFoldSampleKMax    = 8192;
inline constexpr uint32_t kQFoldAutoSampleKThreshold = 196608u;
inline constexpr int   kQFoldDefaultMq     = 32;

inline bool opus_k2_qfold_scan_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_QFOLD_SCAN"), false);
}

inline int opus_k2_qfold_parse_int_env(const char* name, int def, int lo, int hi) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return def;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw) return def;
    long c = v;
    if (c < static_cast<long>(lo)) c = static_cast<long>(lo);
    if (c > static_cast<long>(hi)) c = static_cast<long>(hi);
    return static_cast<int>(c);
}

// Stage-1 folded-linear candidate budget B before exact Stage-2 Q12 rescore.
// Default 4096, clamped [2048, 8192] (kPositiveOnly fold, ~99.96% recall).
inline int opus_k2_qfold_topk_b_env() noexcept {
    return opus_k2_qfold_parse_int_env(
        "NEFON_DSA_QFOLD_TOPK_B", kQFoldDefaultTopkB, kQFoldMinTopkB, kQFoldMaxTopkB);
}

// Minimum scanned key count for the Q-fold path (default 8192); below this the
// launcher keeps the legacy single-stage Q12 scan.
inline int opus_k2_qfold_min_k_env() noexcept {
    return opus_k2_qfold_parse_int_env("NEFON_DSA_QFOLD_MIN_K", kQFoldDefaultMinK, 0, 1 << 24);
}

// W31-4: QFOLD-only Stage-0 sample-size override (default 0 = auto).
// > 0 clamps to [1024, 8192] and overrides the Q-fold sample budget; 0 keeps
// the Q-fold auto policy (4096 up to 196,608 keys, 8192 above). Legacy
// non-QFOLD callers keep opus_k2_pick_sample_k() unchanged.
inline int opus_k2_qfold_sample_k_env() noexcept {
    const int v = opus_k2_qfold_parse_int_env(
        "NEFON_DSA_QFOLD_SAMPLE_K", 0, 0, kQFoldSampleKMax);
    if (v <= 0) return 0;
    return (v < kQFoldSampleKMin) ? kQFoldSampleKMin : v;
}

inline int opus_k2_pick_qfold_sample_k(uint32_t n_keys) noexcept {
    const int ov = opus_k2_qfold_sample_k_env();
    if (ov > 0) return ov;
    return (n_keys > kQFoldAutoSampleKThreshold) ? 8192 : 4096;
}

// W31-4: Stage-1 multi-qblock (key-tile amortization) gate.
// 16 = classic 1-qblock kernel (clean kill-switch), 32 = 2 adjacent 16-query
// blocks per key-tile load (default), 64 = 4 blocks. Invalid/0 uses default.
inline int opus_k2_qfold_mq_env() noexcept {
    const int v = opus_k2_qfold_parse_int_env("NEFON_DSA_QFOLD_MQ", 0, 0, 1 << 20);
    if (v <= 0) return kQFoldDefaultMq;
    if (v <= 16) return 16;
    if (v <= 32) return 32;
    return 64;
}

inline float opus_k2_qfold_parse_float_env(const char* name, float def, float lo, float hi) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return def;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || !(v == v)) return def;
    float c = v;
    if (c < lo) c = lo;
    if (c > hi) c = hi;
    return c;
}

// Per-query head-alignment gate for the Q-fold fast path:
//   rho = ||sum_{w_h>0} w_h q_h||_2 / sum_{w_h>0} w_h ||q_h||_2
// Default 0.65, clamped [0, 1]. i.i.d. 4-head Gaussian queries measure
// rho ~ 0.42..0.58 (exact StreamIndex parity RNG max 0.580; ReLU cancellation
// makes fast-linear recall only ~85-92%, so they MUST fall back to exact
// 4-head Q12); aligned heads (cos ~0.95) measure rho ~ 0.96. A 16-query
// Stage-1 block is routed to exact Q12 (tau = +FLT_MAX => 0 candidates =>
// exact Q12 overflow-block rescue) only when ALL its valid rows are below
// rho_min; the exact rescue itself is 16-query-block granular, so this avoids
// per-row rejection amplification on real signed-weight Core v7 queries.
// A value <= 0 skips the gate kernel entirely.
inline float opus_k2_qfold_min_rho_env() noexcept {
    return opus_k2_qfold_parse_float_env(
        "NEFON_DSA_QFOLD_MIN_RHO", kQFoldDefaultMinRho, 0.0f, 1.0f);
}

// Balanced round-to-nearest base-16 projection of q12 in [-2047, 2047] to q8 in [-128, 127].
// Residual r = q12 - 16 * q8 lies in [-8, 7] for q12 in [-2047, 2039] and [8, 15] for [2040, 2047].
// Exact signed-hi (int4 [-8..7]) + unsigned-lo (uint4 [0..15]) encoding holds all q8 in [-128, 127].
NEFON_OPUS_K2_HD int32_t opus_k2_q12_to_q8_round(int32_t q12) noexcept {
    const int32_t x = q12 + 8;
    const int32_t q = (x >= 0) ? (x >> 4) : -(((-x) + 15) >> 4);
    return (q > 127) ? 127 : ((q < -128) ? -128 : q);
}

// Certified per-(head,group) error coefficient E_{h,g} multiplying |g_sc[k, g]| such that
// |dot12(m,h,k) - dot8(m,h,k)| <= sum_{g=0..3} E_{h,g} * |g_sc[k, g]| (including FP32 dot rounding).
// Returns negative sentinel (-1.0f) when scale is outside the safe normal FP32 range (fail-closed).
NEFON_OPUS_K2_HD float opus_k2_twostage_group_err_coeff(uint32_t sum_abs_r, float q_half_sc12) noexcept {
    const float qhs8 = 16.0f * q_half_sc12;
    const float e_hg = (15.0f * static_cast<float>(sum_abs_r) + 16.0f) * q_half_sc12;
    if (!(q_half_sc12 >= 0.0f) || !(qhs8 >= 0.0f) || !(e_hg >= 0.0f)) return -1.0f;
    if (q_half_sc12 == 0.0f) return 0.0f;
    if (q_half_sc12 < 1e-28f || q_half_sc12 > 1e18f) return -1.0f;
    if (!std::isfinite(qhs8) || !std::isfinite(e_hg)) return -1.0f;
    return e_hg;
}

// Certified per-(head,group) L2 error coefficient multiplying |g_sc[k,g]| * ||2u[k,g] - 15||_2.
// Because 2u - 15 is always an odd integer in {-15, -13, ..., 13, 15}, ||2u[k,g] - 15||_2 >= sqrt(32)
// for every possible 32-nibble key group, so +2.83f (> 16 / sqrt(32)) absorbs all FP32 dot, group,
// and mixed-sign-head rounding/cancellation (>34x margin) with zero separate FP-error term.
// Returns negative sentinel (-1.0f) when scale is outside the safe normal FP32 range (fail-closed).
NEFON_OPUS_K2_HD float opus_k2_twostage_group_l2_coeff(uint32_t sum_sq_r, float q_half_sc12) noexcept {
    const float qhs8 = 16.0f * q_half_sc12;
    const float e_hg = (sqrtf(static_cast<float>(sum_sq_r)) + 2.83f) * q_half_sc12;
    if (!(q_half_sc12 >= 0.0f) || !(qhs8 >= 0.0f) || !(e_hg >= 0.0f)) return -1.0f;
    if (q_half_sc12 == 0.0f) return 0.0f;
    if (q_half_sc12 < 1e-28f || q_half_sc12 > 1e18f) return -1.0f;
    if (!std::isfinite(qhs8) || !std::isfinite(e_hg)) return -1.0f;
    return e_hg;
}

// Rounds a non-negative float strictly toward +inf to IEEE BF16 bits (fail-closed +inf on NaN/Inf).
NEFON_OPUS_K2_HD uint16_t opus_k2_q8r_f32_nonneg_to_bf16_up(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u = __float_as_uint(x);
#else
    const uint32_t u = std::bit_cast<uint32_t>(x);
#endif
    if ((u & 0x7F800000u) == 0x7F800000u) return 0x7F80u;
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16);
}

// Exact certified Q8 upper bound for W92-P2:
//   score_q12 <= score_q8 + sum_{g=0..3} E_g * kl_h[g] + (|score_q8| + et) * 2^-23
// Including (|score_q8| + et) * 2^-23 closes both FP32 addition rounding and
// cancellation around score_q8 + et == 0, while leaving exact (0, 0) at 0.0f.
// Any Inf/NaN key scale yields kl_h == 0x7F80 (+inf), forcing et/ub non-finite
// (including 0.0f * +inf == NaN) so the caller fails closed into Q12 rescore.
NEFON_OPUS_K2_HD float opus_k2_q8r_screen_ub(
    float    sum_q8,
    float    eg0,
    float    eg1,
    float    eg2,
    float    eg3,
    uint32_t kl01,
    uint32_t kl23) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    const float kl0 = __uint_as_float(kl01 << 16);
    const float kl1 = __uint_as_float(kl01 & 0xFFFF0000u);
    const float kl2 = __uint_as_float(kl23 << 16);
    const float kl3 = __uint_as_float(kl23 & 0xFFFF0000u);
    float et = fmaf(eg0, kl0, 0.0f);
    et = fmaf(eg1, kl1, et);
    et = fmaf(eg2, kl2, et);
    et = fmaf(eg3, kl3, et);
    const float ub_raw = sum_q8 + et;
    const float pad = (fabsf(sum_q8) + et) * 1.1920929e-7f;
    return ub_raw + pad;
#else
    const float kl0 = std::bit_cast<float>(kl01 << 16);
    const float kl1 = std::bit_cast<float>(kl01 & 0xFFFF0000u);
    const float kl2 = std::bit_cast<float>(kl23 << 16);
    const float kl3 = std::bit_cast<float>(kl23 & 0xFFFF0000u);
    float et = std::fmaf(eg0, kl0, 0.0f);
    et = std::fmaf(eg1, kl1, et);
    et = std::fmaf(eg2, kl2, et);
    et = std::fmaf(eg3, kl3, et);
    const float ub_raw = sum_q8 + et;
    const float pad = (std::fabs(sum_q8) + et) * 1.1920929e-7f;
    return ub_raw + pad;
#endif
}

NEFON_OPUS_K2_HD bool opus_k2_q8r_should_rescore(
    float    ub,
    float    tq,
    uint32_t orig_key,
    uint32_t tie_win_end) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    const bool finite_ub = isfinite(ub);
#else
    const bool finite_ub = std::isfinite(ub);
#endif
    return !finite_ub || ub > tq || (orig_key < tie_win_end && ub == tq);
}

// i-th stratified sample offset in [0, span): one key per stratum, strictly increasing (=> distinct).
// The hashed in-stratum jitter avoids aliasing with periodic prompts (e.g. repeated filler text).
NEFON_OPUS_K2_HD uint32_t opus_k2_sample_offset(uint32_t i, uint32_t span, uint32_t s_cnt) noexcept {
    if (span <= s_cnt) return i;
    uint32_t lo = 0u, hi = 0u;
    if ((s_cnt & (s_cnt - 1u)) == 0u) {
        uint32_t sh = 0u;
        while ((1u << sh) < s_cnt) ++sh;
        lo = static_cast<uint32_t>((static_cast<uint64_t>(i) * span) >> sh);
        hi = static_cast<uint32_t>((static_cast<uint64_t>(i + 1u) * span) >> sh);
    } else {
        lo = static_cast<uint32_t>((static_cast<uint64_t>(i) * span) / s_cnt);
        hi = static_cast<uint32_t>((static_cast<uint64_t>(i + 1u) * span) / s_cnt);
    }
    uint32_t x = i * 0x9E3779B1u + 0x7F4A7C15u;
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return lo + static_cast<uint32_t>((static_cast<uint64_t>(x) * (hi - lo)) >> 32);
}

// Sample rank whose score is, with ~z sigma confidence, <= the true topk-th largest of `span` scores.
// Hypergeometric mean/variance; equals topk (exact) when the sample covers the whole span.
NEFON_OPUS_K2_HD uint32_t opus_k2_sample_rank(uint32_t topk, uint32_t s_cnt, uint32_t span, float z) noexcept {
    if (z <= 0.0f || s_cnt >= span) return topk;
    const float q    = static_cast<float>(topk) / static_cast<float>(span);
    const float f    = static_cast<float>(s_cnt) / static_cast<float>(span);
    const float mean = static_cast<float>(s_cnt) * q;
    const float var  = mean * (1.0f - q) * (1.0f - f);
    const uint32_t r = static_cast<uint32_t>(mean + z * sqrtf(var > 0.0f ? var : 0.0f)) + 2u;
    return (r < s_cnt) ? r : s_cnt;
}

// W53C L6(a) band layout of the pigeonhole sample S_0 (see
// opus_k2_pigeonhole_tau_env_enabled above for the 0-FN proof).
inline constexpr uint32_t kPigeonSinkKeys  = 128u;    // band A: [0, 128)
inline constexpr uint32_t kPigeonLocalKeys = 1536u;   // band B: [span-1536, span)
inline constexpr uint32_t kPigeonFarKeys   = 1408u;   // band C: strided over the rest
inline constexpr uint32_t kPigeonHeadSpan  = kPigeonSinkKeys + kPigeonLocalKeys;  // 1664
inline constexpr uint32_t kPigeonSampleK   = kPigeonHeadSpan + kPigeonFarKeys;    // 3072

// Maps sample index i in [0, s_cnt) to its key offset in [0, span). The map is
// INJECTIVE, which is exactly what the pigeonhole bound needs:
//   * span <= s_cnt  -> identity: S_0 is every valid key (exact and tightest).
//   * s_cnt != 3072  -> uniform fallback (still injective, just not structured).
//   * otherwise span >= 3073, so far_sz = span - 1664 >= 1409 > kPigeonFarKeys:
//       band A -> [0, 128)                       band B -> [span-1536, span)
//       band C -> [128, 128 + far_sz) and strictly increasing, because
//                 floor((j+1)*far_sz/1408) - floor(j*far_sz/1408) >= 1 whenever
//                 far_sz >= 1408, and its max 128 + floor(1407*far_sz/1408)
//                 is < 128 + far_sz = span - 1536, so C never touches A or B.
NEFON_OPUS_K2_HD uint32_t opus_k2_pigeonhole_offset(uint32_t i, uint32_t span, uint32_t s_cnt) noexcept {
    if (span <= s_cnt) return i;
    if (s_cnt != kPigeonSampleK) return opus_k2_sample_offset(i, span, s_cnt);
    if (i < kPigeonSinkKeys) return i;
    if (i < kPigeonHeadSpan) return span - kPigeonLocalKeys + (i - kPigeonSinkKeys);
    const uint32_t far_sz = span - kPigeonHeadSpan;
    const uint32_t j      = i - kPigeonHeadSpan;
    return kPigeonSinkKeys + static_cast<uint32_t>(
        (static_cast<uint64_t>(j) * static_cast<uint64_t>(far_sz)) /
        static_cast<uint64_t>(kPigeonFarKeys));
}

// Default ON (1). Opt-out via NEFON_DSA_OPUS_K2_SAMPLE_4K=0.
// Caps strided warm-tau sample_k at 4096 for n_keys <= 262144 to remove the
// 131,072-key cliff (8192 -> 4096 halves tau pass cost; cand_cap auto-adjusts).
inline bool opus_k2_sample_4k_env_enabled() noexcept {
    return opus_k2_parse_bool_str(std::getenv("NEFON_DSA_OPUS_K2_SAMPLE_4K"), true);
}

inline int opus_k2_pick_sample_k(uint32_t n_keys) noexcept {
    if (opus_k2_sample_4k_env_enabled() && n_keys <= 262144u) {
        return 4096;
    }
    return (n_keys > 131072u) ? 8192 : 4096;
}

// Candidate slots per row: expected survivors + 5 sigma + topk admitted ties.
// Returns 0 when that exceeds kMaxAutoCandCap (multi-million contexts => use the dense scan).
inline uint32_t opus_k2_pick_cand_cap(uint32_t n_keys, int topk, int sample_k) noexcept {
    if (topk <= 0 || sample_k < topk || n_keys <= static_cast<uint32_t>(topk)) return 0u;
    const uint32_t tk = static_cast<uint32_t>(topk);
    const uint32_t s  = std::min(static_cast<uint32_t>(sample_k), n_keys);
    const double   r  = static_cast<double>(opus_k2_sample_rank(tk, s, n_keys, kWarmRankZ));
    const double   up = static_cast<double>(n_keys) / static_cast<double>(s);
    const double need = up * (r + 5.0 * std::sqrt(r)) + static_cast<double>(tk);
    if (need > static_cast<double>(kMaxAutoCandCap)) return 0u;
    const uint32_t cap = (static_cast<uint32_t>(need) + 255u) & ~255u;
    // The sample scores (4 B) alias the candidate rows (8 B/slot).
    return std::min(kMaxAutoCandCap, std::max(cap, s / 2u));
}

inline constexpr size_t align_up(size_t n, size_t a) noexcept {
    return (n + (a - 1ULL)) & ~(a - 1ULL);
}

inline constexpr bool opus_k2_valid_q_bits(int q_bits) noexcept {
    return q_bits == 8 || q_bits == 12;
}

inline constexpr size_t opus_k2_qn_bytes_for_blocks(size_t n_qblocks, int q_bits) noexcept {
    return n_qblocks * static_cast<size_t>(q_bits == 8 ? kQ8BytesPerQBlock : kQ12BytesPerQBlock);
}

inline constexpr OpusK2ScratchLayout compute_opus_k2_scratch_layout(
    size_t max_queries,
    size_t cand_cap,
    int    q_bits = kDefaultQBits) noexcept
{
    OpusK2ScratchLayout L{};
    L.q_bits = q_bits;
    if (max_queries == 0 || !opus_k2_valid_q_bits(q_bits)) {
        return L;
    }
    const size_t n_qblocks = (max_queries + static_cast<size_t>(kQBlockRows) - 1ULL) /
                             static_cast<size_t>(kQBlockRows);
    const size_t aligned_q = n_qblocks * static_cast<size_t>(kQBlockRows);
    L.max_queries = aligned_q;
    L.cand_cap    = cand_cap;

    size_t cur = 0;
    L.qn_offset        = cur;
    L.qn_bytes         = opus_k2_qn_bytes_for_blocks(n_qblocks, q_bits);
    cur = align_up(cur + L.qn_bytes, kScratchAlign);

    L.q_half_sc_offset = cur;
    L.q_half_sc_bytes  = aligned_q * static_cast<size_t>(kIdxHeads * kIdxNumGroups) * sizeof(float);
    cur = align_up(cur + L.q_half_sc_bytes, kScratchAlign);

    L.q_bias_offset    = cur;
    L.q_bias_bytes     = aligned_q * static_cast<size_t>(kIdxHeads * kIdxNumGroups) * sizeof(int32_t);
    cur = align_up(cur + L.q_bias_bytes, kScratchAlign);

    L.w_offset         = cur;
    L.w_bytes          = aligned_q * static_cast<size_t>(kIdxHeads) * sizeof(float);
    cur = align_up(cur + L.w_bytes, kScratchAlign);

    L.tau_offset       = cur;
    L.tau_bytes        = aligned_q * sizeof(float);
    cur = align_up(cur + L.tau_bytes, kScratchAlign);

    L.vis_offset       = cur;
    L.vis_bytes        = aligned_q * sizeof(uint32_t);
    cur = align_up(cur + L.vis_bytes, kScratchAlign);

    L.cand_cnt_offset  = cur;
    L.cand_cnt_bytes   = aligned_q * sizeof(uint32_t);
    cur = align_up(cur + L.cand_cnt_bytes, kScratchAlign);

    L.tie_cnt_offset   = cur;
    L.tie_cnt_bytes    = aligned_q * sizeof(uint32_t);
    cur = align_up(cur + L.tie_cnt_bytes, kScratchAlign);

    L.overflow_offset  = cur;
    L.overflow_bytes   = sizeof(uint32_t);
    cur = align_up(cur + L.overflow_bytes, kScratchAlign);

    L.cands_offset     = cur;
    if (cand_cap > 0 && aligned_q > (std::numeric_limits<size_t>::max() / sizeof(OpusK2Cand)) / cand_cap) {
        return OpusK2ScratchLayout{};
    }
    L.cands_bytes      = aligned_q * cand_cap * sizeof(OpusK2Cand);
    cur = align_up(cur + L.cands_bytes, kScratchAlign);

    L.total_bytes = cur;
    L.valid       = true;
    L.fits_8mib   = (cur <= kMaxScratchBytes);
    return L;
}

inline constexpr size_t opus_k2_scratch_bytes(
    size_t max_queries,
    size_t cand_cap,
    int    q_bits = kDefaultQBits) noexcept
{
    return compute_opus_k2_scratch_layout(max_queries, cand_cap, q_bits).total_bytes;
}

// Sanity check default layout fits strictly inside existing 8 MiB d_idx_scores_.
static_assert(compute_opus_k2_scratch_layout(kDefaultMaxQTile, kDefaultCandCap, 12).valid);
static_assert(compute_opus_k2_scratch_layout(kDefaultMaxQTile, kDefaultCandCap, 12).fits_8mib);
static_assert(compute_opus_k2_scratch_layout(kDefaultMaxQTile, kDefaultCandCap, 8).fits_8mib);

// ============================================================================
// Portable IEEE-754 Binary16 <-> Binary32 Helpers (Exact, Zero UB)
// ============================================================================

inline float f16_bits_to_f32_cpu(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp        = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant       = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits       = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal -> normalize
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

inline uint16_t f32_to_f16_bits_cpu(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant       = bits & 0x007FFFFFu;
    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        uint32_t sub = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0u;
            const int32_t nexp = exp + 1;
            if (nexp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(nexp) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

// ============================================================================
// Exact Engine 72 B/tok Key Helpers & Query Packing (CPU Reference)
// ============================================================================

inline uint32_t load_u32_le_cpu(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

inline uint16_t load_u16_le_cpu(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(uint16_t));
    return v;
}

inline void store_u32_le_cpu(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(uint32_t));
}

// Exact mirror of nemochonk_kernels.cu::dsa_idx_k_quant_store_i4_kernel's row layout:
// Quantizes a normalized WHT-128 key[128] into 72 bytes (64 B nibbles + 8 B 4xFP16 scales).
inline void pack_idx_k_row_i4_72b_cpu(const float key_wht[kIdxDim], uint8_t row_dst[kIdxKRowBytesI4]) noexcept {
    std::memset(row_dst, 0, kIdxKRowBytesI4);
    for (int g = 0; g < kIdxNumGroups; ++g) {
        const int base = g * kIdxGroupSize;
        float amax = 0.0f;
        for (int i = 0; i < kIdxGroupSize; ++i) {
            const float a = std::fabs(key_wht[base + i]);
            if (a > amax) amax = a;
        }
        const float raw_sc = (amax > 0.0f) ? (amax * (1.0f / 7.5f)) : 0.0f;
        const uint16_t h_sc = f32_to_f16_bits_cpu(raw_sc);
        const float sc_f = f16_bits_to_f32_cpu(h_sc);
        const float inv_sc = (amax > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        std::memcpy(row_dst + kIdxKNibbleBytes + static_cast<size_t>(g) * 2ULL, &h_sc, sizeof(uint16_t));
        for (int i = 0; i < kIdxGroupSize; ++i) {
            const int d = base + i;
            int u = static_cast<int>(std::floor(key_wht[d] * inv_sc + 8.0f));
            u = std::max(0, std::min(15, u));
            row_dst[d >> 1] |= static_cast<uint8_t>(u << ((d & 1) * 4));
        }
    }
}

// Exact unquantized FP32-Q engine scorer on a 72 B/tok INT4 idx_k row.
inline float ref_score_fp32_q_i4_72b(
    const float   q_f32[kIdxHeads * kIdxDim],
    const float   w_scaled[kIdxHeads],
    const uint8_t row_72b[kIdxKRowBytesI4]) noexcept
{
    float total = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_f32 + h * kIdxDim;
        float dot = 0.0f;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const float g_sc = f16_bits_to_f32_cpu(
                load_u16_le_cpu(row_72b + kIdxKNibbleBytes + static_cast<size_t>(g) * 2ULL));
            const int base = g * kIdxGroupSize;
            float gdot = 0.0f;
            for (int i = 0; i < kIdxGroupSize; ++i) {
                const int d = base + i;
                const uint32_t u = (static_cast<uint32_t>(row_72b[d >> 1]) >> ((d & 1) * 4)) & 0xFu;
                const float kv = (static_cast<float>(u) - 7.5f) * g_sc;
                gdot = std::fmaf(qh[d], kv, gdot);
            }
            dot += gdot;
        }
        total = std::fmaf(w_scaled[h], (dot > 0.0f ? dot : 0.0f), total);
    }
    return total;
}

// Exact offset calculation for packed query slices inside a buffer of q-blocks.
inline constexpr size_t qn_q8_offset(size_t qb, int h, int k, int r) noexcept {
    return qb * static_cast<size_t>(kQ8BytesPerQBlock) +
           (static_cast<size_t>(h * kIdxKTiles + k) * static_cast<size_t>(kQBlockRows) + static_cast<size_t>(r)) * 16ULL;
}

inline constexpr size_t qn_q12_p0_offset(size_t qb, int h, int k, int r) noexcept {
    return qb * static_cast<size_t>(kQ12BytesPerQBlock) +
           (static_cast<size_t>(h * kIdxKTiles + k) * static_cast<size_t>(kQBlockRows) + static_cast<size_t>(r)) * 16ULL;
}

inline constexpr size_t qn_q12_p1_offset(size_t qb, int h, int k, int r) noexcept {
    return qb * static_cast<size_t>(kQ12BytesPerQBlock) +
           static_cast<size_t>(kQ12Plane0Bytes) +
           (static_cast<size_t>(h * kIdxKTiles + k) * static_cast<size_t>(kQBlockRows) + static_cast<size_t>(r)) * 8ULL;
}

// Exact CPU mirror of opus_k2_prep_q_i4_kernel<Q_BITS>:
// Packs one query row q_idx in [0, M) into the WG-friendly tiled qn layout.
// Note: q_half_sc = 0.5f * q_sc, q_bias = -15 * sum_{d in g} q_int[d].
inline void prep_query_row_i4_cpu(
    const float* q_f32,          // [4, 128]
    size_t       q_idx,
    int          q_bits,         // 8 or 12
    uint8_t*     qn_base,
    float*       q_half_sc_base, // [aligned_q, 4, 4]
    int32_t*     q_bias_base) noexcept
{
    const size_t qb = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r  = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));
    const int32_t q_max = (q_bits == 8) ? 127 : 2047;
    const float inv_qmax = 1.0f / static_cast<float>(q_max);

    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_f32 + h * kIdxDim;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const int d0 = g * kIdxGroupSize;
            float amax = 0.0f;
            for (int i = 0; i < kIdxGroupSize; ++i) {
                const float v = qh[d0 + i];
                const float a = std::isfinite(v) ? std::fabs(v) : 0.0f;
                if (a > amax) amax = a;
            }
            const float q_sc = (amax > 0.0f) ? (amax * inv_qmax) : 0.0f;
            const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            const size_t meta_idx = (q_idx * static_cast<size_t>(kIdxHeads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
            q_half_sc_base[meta_idx] = 0.5f * q_sc;

            int32_t qsum = 0;
            for (int sub = 0; sub < 2; ++sub) {
                const int k = g * 2 + sub;
                uint32_t hi0 = 0u, hi1 = 0u;
                uint32_t mid0 = 0u, mid1 = 0u;
                uint32_t lo0 = 0u, lo1 = 0u;
                for (int i = 0; i < 16; ++i) {
                    const float vf = qh[d0 + sub * 16 + i];
                    int32_t qi = 0;
                    if (inv_sc > 0.0f && std::isfinite(vf)) {
                        const float scaled = std::rintf(vf * inv_sc);
                        if (scaled >= static_cast<float>(q_max)) qi = q_max;
                        else if (scaled <= static_cast<float>(-q_max)) qi = -q_max;
                        else qi = static_cast<int32_t>(scaled);
                    }
                    qsum += qi;
                    const uint32_t shift = static_cast<uint32_t>((i & 7) * 4);
                    const uint32_t bits = static_cast<uint32_t>(qi);
                    if (q_bits == 8) {
                        const uint32_t nb_hi = (bits >> 4) & 0xFu;
                        const uint32_t nb_lo = bits & 0xFu;
                        if (i < 8) { hi0 |= nb_hi << shift; lo0 |= nb_lo << shift; }
                        else       { hi1 |= nb_hi << shift; lo1 |= nb_lo << shift; }
                    } else {
                        const uint32_t nb_hi  = (bits >> 8) & 0xFu;
                        const uint32_t nb_mid = (bits >> 4) & 0xFu;
                        const uint32_t nb_lo  = bits & 0xFu;
                        if (i < 8) {
                            hi0  |= nb_hi  << shift;
                            mid0 |= nb_mid << shift;
                            lo0  |= nb_lo  << shift;
                        } else {
                            hi1  |= nb_hi  << shift;
                            mid1 |= nb_mid << shift;
                            lo1  |= nb_lo  << shift;
                        }
                    }
                }
                if (q_bits == 8) {
                    uint8_t* p = qn_base + qn_q8_offset(qb, h, k, r);
                    store_u32_le_cpu(p +  0, hi0);
                    store_u32_le_cpu(p +  4, hi1);
                    store_u32_le_cpu(p +  8, lo0);
                    store_u32_le_cpu(p + 12, lo1);
                } else {
                    uint8_t* p0 = qn_base + qn_q12_p0_offset(qb, h, k, r);
                    uint8_t* p1 = qn_base + qn_q12_p1_offset(qb, h, k, r);
                    store_u32_le_cpu(p0 +  0, hi0);
                    store_u32_le_cpu(p0 +  4, hi1);
                    store_u32_le_cpu(p0 +  8, mid0);
                    store_u32_le_cpu(p0 + 12, mid1);
                    store_u32_le_cpu(p1 +  0, lo0);
                    store_u32_le_cpu(p1 +  4, lo1);
                }
            }
            q_bias_base[meta_idx] = -15 * qsum;
        }
    }
}

// Exact integer dot product of one 16-element iu4 WMMA tile (unsigned k nibbles x signed/unsigned q nibbles).
inline int32_t iu4_dot16_cpu(
    uint32_t k0, uint32_t k1,
    uint32_t q0, uint32_t q1,
    bool q_signed) noexcept
{
    int32_t acc = 0;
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

// Bit-exact CPU mirror of the GPU kernel's Horner iu4 WMMA score for one (query, key) pair.
inline float ref_score_quant_q_iu4_72b_cpu(
    size_t         q_idx,
    int            q_bits,
    const uint8_t* qn_base,
    const float*   q_half_sc_base,
    const int32_t* q_bias_base,
    const float*   w_scaled_row,   // [4]
    const uint8_t  row_72b[kIdxKRowBytesI4]) noexcept
{
    const size_t qb = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r  = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));

    const uint32_t sc01 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 0);
    const uint32_t sc23 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 4);
    const float g_sc[4] = {
        f16_bits_to_f32_cpu(static_cast<uint16_t>(sc01 & 0xFFFFu)),
        f16_bits_to_f32_cpu(static_cast<uint16_t>(sc01 >> 16)),
        f16_bits_to_f32_cpu(static_cast<uint16_t>(sc23 & 0xFFFFu)),
        f16_bits_to_f32_cpu(static_cast<uint16_t>(sc23 >> 16)),
    };

    float sum = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc_h = 0.0f;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const size_t meta_idx = (q_idx * static_cast<size_t>(kIdxHeads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
            int32_t c_hi = 0, c_mid = 0, c_lo = 0;
            for (int sub = 0; sub < 2; ++sub) {
                const int k = g * 2 + sub;
                const uint32_t k0 = load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 0);
                const uint32_t k1 = load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 4);
                if (q_bits == 8) {
                    const uint8_t* p = qn_base + qn_q8_offset(qb, h, k, r);
                    c_hi += iu4_dot16_cpu(k0, k1, load_u32_le_cpu(p + 0), load_u32_le_cpu(p + 4), true);
                    c_lo += iu4_dot16_cpu(k0, k1, load_u32_le_cpu(p + 8), load_u32_le_cpu(p + 12), false);
                } else {
                    const uint8_t* p0 = qn_base + qn_q12_p0_offset(qb, h, k, r);
                    const uint8_t* p1 = qn_base + qn_q12_p1_offset(qb, h, k, r);
                    c_hi  += iu4_dot16_cpu(k0, k1, load_u32_le_cpu(p0 + 0), load_u32_le_cpu(p0 + 4), true);
                    c_mid += iu4_dot16_cpu(k0, k1, load_u32_le_cpu(p0 + 8), load_u32_le_cpu(p0 + 12), false);
                    c_lo  += iu4_dot16_cpu(k0, k1, load_u32_le_cpu(p1 + 0), load_u32_le_cpu(p1 + 4), false);
                }
            }
            int32_t c = 0;
            if (q_bits == 8) {
                c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_lo;
            } else {
                c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_mid;
                c = static_cast<int32_t>(static_cast<uint32_t>(c) << 4) + c_lo;
            }
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + q_bias_base[meta_idx];
            const float c_scaled = static_cast<float>(c) * q_half_sc_base[meta_idx];
            acc_h = std::fmaf(c_scaled, g_sc[g], acc_h);
        }
        sum = std::fmaf(w_scaled_row[h], (acc_h > 0.0f ? acc_h : 0.0f), sum);
    }
    return sum;
}

// Strict 0-FN warm threshold lower bound from any seed subset of key indices.
// Returns -FLT_MAX (fail-closed) when fewer than `topk` distinct valid keys are provided.
// When `seed_k >= topk` distinct valid keys are present, returns the `topk`-th largest score
// (which equals the minimum score when `seed_k == topk`).
inline float opus_k2_warm_tau_from_seeds_cpu(
    size_t          q_idx,
    int             q_bits,
    const uint8_t*  qn_base,
    const float*    q_half_sc_base,
    const int32_t*  q_bias_base,
    const float*    w_scaled_row,
    const uint8_t*  idx_k_i4,
    uint32_t        key_base,
    uint32_t        n_keys,
    uint32_t        vis_limit,
    bool            causal,
    const int32_t*  seed_keys,
    int             seed_k,
    int             topk,
    float*          scratch_scores,   // caller-supplied buffer of size >= seed_k
    uint32_t*       scratch_valid_ids // caller-supplied buffer of size >= seed_k (for dedup)
) noexcept {
    if (seed_keys == nullptr || seed_k < topk || topk <= 0) {
        return -std::numeric_limits<float>::max();
    }
    const uint32_t key_end = key_base + n_keys;
    int valid_cnt = 0;
    for (int i = 0; i < seed_k; ++i) {
        const int32_t sk = seed_keys[i];
        if (sk < 0) continue;
        const uint32_t uk = static_cast<uint32_t>(sk);
        if (uk < key_base || uk >= key_end) continue;
        if (causal && uk >= vis_limit) continue;
        scratch_valid_ids[valid_cnt++] = uk;
    }
    if (valid_cnt < topk) return -std::numeric_limits<float>::max();

    std::sort(scratch_valid_ids, scratch_valid_ids + valid_cnt);
    const auto new_end = std::unique(scratch_valid_ids, scratch_valid_ids + valid_cnt);
    valid_cnt = static_cast<int>(new_end - scratch_valid_ids);
    if (valid_cnt < topk) return -std::numeric_limits<float>::max();

    for (int i = 0; i < valid_cnt; ++i) {
        const uint8_t* row = idx_k_i4 + static_cast<size_t>(scratch_valid_ids[i]) * kIdxKRowBytesI4;
        scratch_scores[i] = ref_score_quant_q_iu4_72b_cpu(
            q_idx, q_bits, qn_base, q_half_sc_base, q_bias_base, w_scaled_row, row);
    }
    std::nth_element(scratch_scores, scratch_scores + (topk - 1), scratch_scores + valid_cnt, std::greater<float>());
    return scratch_scores[topk - 1];
}

// Exact 0-FN strided sample lower bound across [key_base, vis_limit):
// Picks S_sample = min(span, sample_k) strictly increasing distinct keys
// key_i = key_base + (i * span) / S_sample and returns the topk-th largest score.
// Fails closed to -FLT_MAX when span < topk or sample_k < topk.
inline float opus_k2_warm_tau_strided_sample_cpu(
    size_t          q_idx,
    int             q_bits,
    const uint8_t*  qn_base,
    const float*    q_half_sc_base,
    const int32_t*  q_bias_base,
    const float*    w_scaled_row,
    const uint8_t*  idx_k_i4,
    uint32_t        key_base,
    uint32_t        n_keys,
    uint32_t        vis_limit,
    bool            causal,
    int             sample_k,
    int             topk,
    float*          scratch_scores) noexcept
{
    if (topk <= 0 || sample_k < topk || scratch_scores == nullptr) {
        return -std::numeric_limits<float>::max();
    }
    const uint32_t key_end = key_base + n_keys;
    const uint32_t hi = (causal && vis_limit < key_end) ? vis_limit : key_end;
    if (hi <= key_base) return -std::numeric_limits<float>::max();
    const uint32_t span = hi - key_base;
    if (span < static_cast<uint32_t>(topk)) return -std::numeric_limits<float>::max();
    const uint32_t s_cnt = (span < static_cast<uint32_t>(sample_k)) ? span : static_cast<uint32_t>(sample_k);
    for (uint32_t i = 0u; i < s_cnt; ++i) {
        const uint32_t uk = key_base + static_cast<uint32_t>(
            (static_cast<uint64_t>(i) * static_cast<uint64_t>(span)) / static_cast<uint64_t>(s_cnt));
        const uint8_t* row = idx_k_i4 + static_cast<size_t>(uk) * kIdxKRowBytesI4;
        const float sc = ref_score_quant_q_iu4_72b_cpu(
            q_idx, q_bits, qn_base, q_half_sc_base, q_bias_base, w_scaled_row, row);
        if (!std::isfinite(sc)) return -std::numeric_limits<float>::max();
        scratch_scores[i] = sc;
    }
    std::nth_element(scratch_scores, scratch_scores + (topk - 1), scratch_scores + s_cnt, std::greater<float>());
    return scratch_scores[topk - 1];
}

// Analytical Cauchy-Schwarz / L1 worst-case quantization error bound for one (query, key)
// between unquantized FP32 q and quantized q_int (q_bits = 8 or 12).
// |score_fp32(q,k) - score_iu4(q_int,k)| <= sum_h |w_h| * sum_g (32 * 0.5 * q_sc * 7.5 * g_sc).
inline float opus_k2_max_q_err_bound_for_key_cpu(
    size_t         q_idx,
    const float*   q_half_sc_base,
    const float*   w_scaled_row,
    const uint8_t  row_72b[kIdxKRowBytesI4]) noexcept
{
    float g_sc[kIdxNumGroups];
    for (int g = 0; g < kIdxNumGroups; ++g) {
        g_sc[g] = f16_bits_to_f32_cpu(
            load_u16_le_cpu(row_72b + kIdxKNibbleBytes + static_cast<size_t>(g) * 2ULL));
    }
    float bound = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        float h_err = 0.0f;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const size_t meta_idx = (q_idx * static_cast<size_t>(kIdxHeads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
            // q_half_sc = 0.5 * q_sc; 32 dims * 7.5 max |u-7.5| = 240.0f.
            h_err += 240.0f * q_half_sc_base[meta_idx] * g_sc[g];
        }
        bound += std::fabs(w_scaled_row[h]) * h_err;
    }
    return bound;
}

// Exact CPU mirror of opus_k2_twostage_q8_scan_kernel's certified Stage-1 Q8 upper bound
// on ref_score_quant_q_iu4_72b_cpu(q_bits=12, ...).
// Guarantees upper_score >= exact_score_q12 (or returns +inf / sets out_bad=true on extreme scales).
inline float opus_k2_twostage_upper_score_cpu(
    size_t         q_idx,
    const uint8_t* qn12_base,
    const float*   q_half_sc12_base,
    const float*   w_scaled_row,
    const uint8_t  row_72b[kIdxKRowBytesI4],
    bool*          out_bad = nullptr) noexcept
{
    const size_t qb = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r  = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));

    const uint32_t sc01 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 0);
    const uint32_t sc23 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 4);
    const uint16_t sc_h[4] = {
        static_cast<uint16_t>(sc01 & 0xFFFFu),
        static_cast<uint16_t>(sc01 >> 16),
        static_cast<uint16_t>(sc23 & 0xFFFFu),
        static_cast<uint16_t>(sc23 >> 16),
    };
    float g_sc[4];
    for (int g = 0; g < kIdxNumGroups; ++g) {
        if ((sc_h[g] & 0x7C00u) == 0x7C00u) {
            if (out_bad != nullptr) *out_bad = true;
            return std::numeric_limits<float>::infinity();
        }
        g_sc[g] = f16_bits_to_f32_cpu(sc_h[g]);
    }

    bool bad_q = false;
    float sum = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float wh = w_scaled_row[h];
        if (!std::isfinite(wh) || (wh != 0.0f && (std::fabs(wh) < 1e-28f || std::fabs(wh) > 1e8f))) {
            bad_q = true;
            continue;
        }
        if (wh == 0.0f) continue;

        float acc_h = 0.0f;
        float err_h = 0.0f;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const size_t meta_idx = (q_idx * static_cast<size_t>(kIdxHeads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
            const float qhs12 = q_half_sc12_base[meta_idx];
            int32_t c_hi = 0, c_lo = 0, sum_q8 = 0;
            uint32_t sum_abs_r = 0u;
            for (int sub = 0; sub < 2; ++sub) {
                const int k = g * 2 + sub;
                const uint32_t k0 = load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 0);
                const uint32_t k1 = load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 4);
                const uint8_t* p0 = qn12_base + qn_q12_p0_offset(qb, h, k, r);
                const uint8_t* p1 = qn12_base + qn_q12_p1_offset(qb, h, k, r);
                uint32_t hi_w[2] = {load_u32_le_cpu(p0 + 0), load_u32_le_cpu(p0 + 4)};
                uint32_t md_w[2] = {load_u32_le_cpu(p0 + 8), load_u32_le_cpu(p0 + 12)};
                uint32_t lo_w[2] = {load_u32_le_cpu(p1 + 0), load_u32_le_cpu(p1 + 4)};
                uint32_t q8_hi[2] = {0u, 0u};
                uint32_t q8_lo[2] = {0u, 0u};
                for (int wi = 0; wi < 2; ++wi) {
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t sh = static_cast<uint32_t>(j * 4);
                        int32_t n_hi = static_cast<int32_t>((hi_w[wi] >> sh) & 0xFu);
                        if (n_hi >= 8) n_hi -= 16;
                        const int32_t n_mid = static_cast<int32_t>((md_w[wi] >> sh) & 0xFu);
                        const int32_t n_lo  = static_cast<int32_t>((lo_w[wi] >> sh) & 0xFu);
                        const int32_t q12 = (n_hi << 8) + (n_mid << 4) + n_lo;
                        const int32_t q8  = opus_k2_q12_to_q8_round(q12);
                        const int32_t rv  = q12 - q8 * 16;
                        sum_q8 += q8;
                        sum_abs_r += static_cast<uint32_t>(rv < 0 ? -rv : rv);
                        const uint32_t qb8 = static_cast<uint32_t>(q8);
                        q8_hi[wi] |= ((qb8 >> 4) & 0xFu) << sh;
                        q8_lo[wi] |= (qb8 & 0xFu) << sh;
                    }
                }
                c_hi += iu4_dot16_cpu(k0, k1, q8_hi[0], q8_hi[1], true);
                c_lo += iu4_dot16_cpu(k0, k1, q8_lo[0], q8_lo[1], false);
            }
            const float e_hg = opus_k2_twostage_group_err_coeff(sum_abs_r, qhs12);
            if (e_hg < 0.0f) {
                bad_q = true;
                break;
            }
            int32_t c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_lo;
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + (-15 * sum_q8);
            const float c_scaled = static_cast<float>(c) * (16.0f * qhs12);
            acc_h = std::fmaf(c_scaled, g_sc[g], acc_h);
            err_h = std::fmaf(e_hg, std::fabs(g_sc[g]), err_h);
        }
        if (bad_q) break;
        const float eh = err_h * (1.0f + 1e-5f);
        const float eff_d = (wh > 0.0f) ? (acc_h + eh) : (acc_h - eh);
        const float term = wh * (eff_d > 0.0f ? eff_d : 0.0f);
        sum += term + 1e-5f * std::fabs(term);
    }
    if (bad_q || !std::isfinite(sum)) {
        if (out_bad != nullptr) *out_bad = true;
        return std::numeric_limits<float>::infinity();
    }
    if (out_bad != nullptr) *out_bad = false;
    return sum;
}

// Exact CPU mirror of the fused Q8+sumG-kL2 Stage-1 screen upper bound on
// ref_score_quant_q_iu4_72b_cpu(q_bits=12, ...).
// Uses S_12(q,k) <= S_8(q,k) + sum_g E_{q,g} * (|g_sc[k,g]| * ||2u[k,g]-15||_2),
// valid for ALL head weight signs (positive, zero, and negative) and 100% 0-FN.
inline float opus_k2_twostage_upper_score_l2_cpu(
    size_t         q_idx,
    const uint8_t* qn12_base,
    const float*   q_half_sc12_base,
    const float*   w_scaled_row,
    const uint8_t  row_72b[kIdxKRowBytesI4],
    bool*          out_bad = nullptr) noexcept
{
    const size_t qb = q_idx / static_cast<size_t>(kQBlockRows);
    const int    r  = static_cast<int>(q_idx % static_cast<size_t>(kQBlockRows));

    const uint32_t sc01 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 0);
    const uint32_t sc23 = load_u32_le_cpu(row_72b + kIdxKNibbleBytes + 4);
    const uint16_t sc_h[4] = {
        static_cast<uint16_t>(sc01 & 0xFFFFu),
        static_cast<uint16_t>(sc01 >> 16),
        static_cast<uint16_t>(sc23 & 0xFFFFu),
        static_cast<uint16_t>(sc23 >> 16),
    };
    float g_sc[4];
    float k_l2[4];
    for (int g = 0; g < kIdxNumGroups; ++g) {
        if ((sc_h[g] & 0x7C00u) == 0x7C00u) {
            if (out_bad != nullptr) *out_bad = true;
            return std::numeric_limits<float>::infinity();
        }
        g_sc[g] = f16_bits_to_f32_cpu(sc_h[g]);
        uint32_t sum_u = 0u, sum_u2 = 0u;
        for (int i = 0; i < kIdxGroupSize; ++i) {
            const int d = g * kIdxGroupSize + i;
            const uint32_t u = (static_cast<uint32_t>(row_72b[d >> 1]) >> ((d & 1) * 4)) & 0xFu;
            sum_u  += u;
            sum_u2 += u * u;
        }
        const int32_t v2i = 4 * static_cast<int32_t>(sum_u2) - 60 * static_cast<int32_t>(sum_u) + 7200;
        k_l2[g] = std::fabs(g_sc[g]) * std::sqrt(static_cast<float>(v2i > 32 ? v2i : 32));
    }

    bool bad_q = false;
    float sum8 = 0.0f;
    float e_g[kIdxNumGroups] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < kIdxHeads; ++h) {
        const float wh = w_scaled_row[h];
        if (!std::isfinite(wh) || (wh != 0.0f && (std::fabs(wh) < 1e-28f || std::fabs(wh) > 1e8f))) {
            bad_q = true;
            continue;
        }
        float acc_h = 0.0f;
        for (int g = 0; g < kIdxNumGroups; ++g) {
            const size_t meta_idx = (q_idx * static_cast<size_t>(kIdxHeads) + static_cast<size_t>(h)) *
                                    static_cast<size_t>(kIdxNumGroups) + static_cast<size_t>(g);
            const float qhs12 = q_half_sc12_base[meta_idx];
            int32_t c_hi = 0, c_lo = 0, sum_q8 = 0;
            uint32_t sum_sq_r = 0u;
            for (int sub = 0; sub < 2; ++sub) {
                const int k = g * 2 + sub;
                const uint32_t k0 = load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 0);
                const uint32_t k1 = load_u32_le_cpu(row_72b + static_cast<size_t>(k) * 8ULL + 4);
                const uint8_t* p0 = qn12_base + qn_q12_p0_offset(qb, h, k, r);
                const uint8_t* p1 = qn12_base + qn_q12_p1_offset(qb, h, k, r);
                uint32_t hi_w[2] = {load_u32_le_cpu(p0 + 0), load_u32_le_cpu(p0 + 4)};
                uint32_t md_w[2] = {load_u32_le_cpu(p0 + 8), load_u32_le_cpu(p0 + 12)};
                uint32_t lo_w[2] = {load_u32_le_cpu(p1 + 0), load_u32_le_cpu(p1 + 4)};
                uint32_t q8_hi[2] = {0u, 0u};
                uint32_t q8_lo[2] = {0u, 0u};
                for (int wi = 0; wi < 2; ++wi) {
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t sh = static_cast<uint32_t>(j * 4);
                        int32_t n_hi = static_cast<int32_t>((hi_w[wi] >> sh) & 0xFu);
                        if (n_hi >= 8) n_hi -= 16;
                        const int32_t n_mid = static_cast<int32_t>((md_w[wi] >> sh) & 0xFu);
                        const int32_t n_lo  = static_cast<int32_t>((lo_w[wi] >> sh) & 0xFu);
                        const int32_t q12 = (n_hi << 8) + (n_mid << 4) + n_lo;
                        const int32_t q8  = opus_k2_q12_to_q8_round(q12);
                        const int32_t rv  = q12 - q8 * 16;
                        sum_q8 += q8;
                        sum_sq_r += static_cast<uint32_t>(rv * rv);
                        const uint32_t qb8 = static_cast<uint32_t>(q8);
                        q8_hi[wi] |= ((qb8 >> 4) & 0xFu) << sh;
                        q8_lo[wi] |= (qb8 & 0xFu) << sh;
                    }
                }
                c_hi += iu4_dot16_cpu(k0, k1, q8_hi[0], q8_hi[1], true);
                c_lo += iu4_dot16_cpu(k0, k1, q8_lo[0], q8_lo[1], false);
            }
            const float e_hg = opus_k2_twostage_group_l2_coeff(sum_sq_r, qhs12);
            const float we   = std::fabs(wh) * e_hg;
            if (e_hg < 0.0f || (wh != 0.0f && qhs12 != 0.0f && (we < 1e-28f || !std::isfinite(we)))) {
                bad_q = true;
                break;
            }
            e_g[g] += we;
            if (wh == 0.0f) continue;
            int32_t c = static_cast<int32_t>(static_cast<uint32_t>(c_hi) << 4) + c_lo;
            c = static_cast<int32_t>(static_cast<uint32_t>(c) << 1) + (-15 * sum_q8);
            const float c_scaled = static_cast<float>(c) * (16.0f * qhs12);
            acc_h = std::fmaf(c_scaled, g_sc[g], acc_h);
        }
        if (bad_q) break;
        sum8 = std::fmaf(wh, (acc_h > 0.0f ? acc_h : 0.0f), sum8);
    }
    float err_tot = 0.0f;
    for (int g = 0; g < kIdxNumGroups; ++g) {
        const float eg_safe = e_g[g] * (1.0f + 1e-4f);
        if (!std::isfinite(eg_safe) || eg_safe < 0.0f) bad_q = true;
        err_tot = std::fmaf(eg_safe, k_l2[g], err_tot);
    }
    const float ub = sum8 + err_tot;
    if (bad_q || !std::isfinite(ub)) {
        if (out_bad != nullptr) *out_bad = true;
        return std::numeric_limits<float>::infinity();
    }
    if (out_bad != nullptr) *out_bad = false;
    return ub;
}

// ============================================================================
// Host Launcher Declarations (implemented in nemochonk_opus_k2_int4_scan.cu)
// ============================================================================
// Returns 0 on success, negative value on invalid arguments / scratch too small,
// or positive HIP error code on device error.

int launch_opus_k2_prep_q_i4(
    const float*    d_iq,
    const float*    d_iw_scaled,
    int             M,
    int             q_bits,
    uint8_t*        d_qn,
    float*          d_q_half_sc,
    int32_t*        d_q_bias,
    float*          d_w_copy,
    StreamHandle    stream,
    uint32_t*       d_cand_cnt_zero = nullptr,
    uint32_t*       d_overflow_zero = nullptr,
    uint32_t*       d_tie_cnt_zero = nullptr);

int launch_opus_k2_warm_tau_from_indices(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_tau_out,
    StreamHandle    stream);

// Scores the most recent `window_k` (0 => topk) visible causal keys per query m:
//   - window_k == topk: exact WMMA min over [vis - topk, vis) (0 extra mem, 100% 0-FN)
//   - window_k >  topk: 11-bit MSB histogram topk-th bin lower bound over [vis - window_k, vis)
// Fails closed to -FLT_MAX if fewer than `topk` valid finite keys exist.
int launch_opus_k2_warm_tau_recent_window(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_tau_out,
    StreamHandle    stream,
    int             window_k = 0);

// Unions `d_seed_keys` (distinct keys, e.g. previous tile's Top-K output;
// seed_row_stride==0 broadcasts row 0 across all M queries) with recent
// [vis - recent_window_k, vis), deduplicating strictly by filtering seed keys
// to `< win_lo`, and outputs the 11-bit MSB topk-th bin floor (100% 0-FN!).
int launch_opus_k2_warm_tau_seeded_union(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    int             recent_window_k,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_tau_out,
    StreamHandle    stream);

// Fast WMMA warm-tau estimator (bit-identical to opus_k2_int4_wmma_scan_kernel!):
//   - Computes tau_prev[q] = min over seed_keys (when non-null, seed_k == topk)
//     OR min over recent [vis - topk, vis) (when seed_keys == null && use_recent_min).
//   - Computes tau_sample[q] = exact topk-th largest score over S_sample = min(span, sample_k)
//     strictly increasing distinct strided keys in [key_base, vis), using d_sample_scores
//     (size >= M * sample_k * sizeof(float), safely aliased onto d_cands before scan).
//   - Writes tau_out[q] = max(tau_prev[q], tau_sample[q]) (- tau_margin if != -FLT_MAX).
// rank_z <= 0: 0-FN guaranteed by pigeonhole principle + bit-exact WMMA scorer.
// rank_z  > 0: tau_sample uses opus_k2_sample_rank() (see OpusK2ScanParams::strided_rank_z);
//              callers must certify rows via cand_cnt >= topk and rescue the rest.
int launch_opus_k2_warm_tau_seeded_strided_wmma(
    const uint8_t*  d_qn,
    const float*    d_q_half_sc,
    const int32_t*  d_q_bias,
    const float*    d_w_copy,
    const uint8_t*  d_idx_k_i4,
    const int32_t*  d_seed_keys,
    const uint32_t* d_vis_limit,
    int             M,
    int             past_len,
    uint32_t        key_base,
    uint32_t        n_keys,
    int             seed_k,
    int             seed_row_stride,
    bool            use_recent_min,
    int             sample_k,
    int             topk,
    int             q_bits,
    bool            causal,
    float           tau_margin,
    float*          d_sample_scores,
    float*          d_tau_out,
    StreamHandle    stream,
    float           rank_z = 0.0f);

// Fast 1-CTA-per-query 11-bit MSB radix Top-K over candidate pairs cands[M, cand_cap].
// Deterministic ascending key-index tie-breaking. Handles vis_len <= topk identically
// to dsa_idx_dense_counts_kernel. When mark_overflow_rows=true, rows with
// cand_cnt[m] > cand_cap or cand_cnt[m] < min(vis_len, topk) set *d_overflow=1 and
// stamp d_cand_cnt[m]=0xFFFFFFFFu for zero-sync GPU row rescue.
int launch_opus_k2_select_topk_from_cands(
    const OpusK2Cand* d_cands,
    uint32_t*         d_cand_cnt,
    uint32_t*         d_overflow,
    uint32_t          cand_cap,
    int               topk,
    int               past_len,
    int               M,
    int32_t*          d_topk_idx,
    int32_t*          d_topk_counts,
    StreamHandle      stream,
    const uint32_t*   d_vis_limit = nullptr,
    bool              mark_overflow_rows = false);

// Zero-host-sync exact per-row rescue kernel: returns immediately when *d_overflow == 0
// or d_cand_cnt[m] != 0xFFFFFFFFu. Otherwise computes exact 0-FN Top-K for row m
// directly from d_idx_k_i4 with bit-exact scoring matching opus_k2_int4_wmma_scan_kernel.
int launch_opus_k2_overflow_row_fallback(
    const uint8_t*    d_qn,
    const float*      d_q_half_sc,
    const int32_t*    d_q_bias,
    const float*      d_w_copy,
    const uint8_t*    d_idx_k_i4,
    const uint32_t*   d_vis_limit,
    OpusK2Cand*       d_cands,
    const uint32_t*   d_cand_cnt,
    const uint32_t*   d_overflow,
    uint32_t          cand_cap,
    int               M,
    int               past_len,
    uint32_t          key_base,
    uint32_t          n_keys,
    int               topk,
    int               q_bits,
    bool              causal,
    int32_t*          d_topk_idx,
    int32_t*          d_topk_counts,
    StreamHandle      stream,
    const uint32_t*   d_slab_orig_base = nullptr,
    uint32_t          num_compact_slabs = 0u);

int launch_opus_k2_int4_wmma_dsa_scan(
    const OpusK2ScanParams& params,
    StreamHandle            stream);

} // namespace opus_k2
} // namespace nemochonk
} // namespace hf
