#pragma once
// ============================================================================
// Wave-125-A: 17 MiB Box64 in XTX VRAM for the spilled B=4 DSA indexer
//   (NEFON_B4_VRAM_BOX64_INDEX, default "0" = OFF -> legacy linear scan bit-identical).
//
//   4 slots x 262,144 tokens x 8 DSA layers = 1,048,576 tokens -> 16,384 x 64-token
//   blocks per layer x 136 B (128 B outward-rounded INT4 min/max + 8 B Box64Meta8,
//   the certified Wave-85 layout from nemochonk_prefill_box64.cuh) = 17,825,792 B
//   = exactly 17.00 MiB of box storage, allocated only when the flag is "1".
//
//   Per spilled (slot, layer, run) verify/decode scan the engine launches, in-stream
//   (HIP-graph safe: fixed grids, 0 host syncs, 0 Memset/Memcpy nodes, all ranges
//   derived on device from *d_past_len):
//     K1 rebuild  : re-build the 64-token blocks touching [eff_past-63, eff_past+M)
//                   plus any catch-up gap below the device watermark `valid`,
//     K2 tau      : exact-score a contiguous recent sample window (>= topk tokens),
//     K3 select   : per row tau_m = lower bound of the sample's topk-th score
//                   (pigeonhole: subset of the visible keys => tau_m <= s_(k), 0-FN),
//     K4 screen   : VRAM-only Box64 pass; a block is dropped only if
//                   ub_m(block) < tau_m for EVERY row (outward 0-FN upper bound),
//     K5 finalize : adaptive <15 % skip bypass, overflow / too-long fail-closed,
//     scan        : the UNTOUCHED dsa_idx_stream_decode_i4_fast_kernel with the
//                   active-block list (reads only surviving tiles over PCIe).
//
//   Zero stale boxes: per-(layer, slot) watermark `valid_full_blocks` is lowered by
//   the host on every slot reset / re-arm / truncation / rollback / restore hook (same
//   hooks as Wave-115) and extended only by kernels that (re)built those exact blocks
//   from the current rows; blocks >= valid, block 0, partial tails and any block with
//   a non-Built / Mutable / VaultedInf / SinkPin meta are ALWAYS included.
//
//   Everything below `---- pure host logic ----` is constexpr C++20 (CPU-testable).
// ============================================================================

#include "nemochonk_prefill_box64.cuh"  // Box64Meta8, kBlockSize, flags, b64_* helpers

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <vector>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#define W125_B4_BOX64_HAS_HIP 1
#else
#define W125_B4_BOX64_HAS_HIP 0
#endif

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define W125_B4_HD __host__ __device__ __forceinline__
#else
#define W125_B4_HD inline
#endif

namespace hf {
namespace nemochonk {
namespace w125 {

// ---------------------------------------------------------------------------
// Constants (Box64 layout constants are re-exported from w85_prefill_box64)
// ---------------------------------------------------------------------------
namespace b64 = hf::nemochonk::w85_prefill_box64;

inline constexpr int      kBlockSize          = b64::kBlockSize;        // 64
inline constexpr int      kHeadDim            = b64::kHeadDim;          // 128
inline constexpr int      kHeads              = b64::kHeads;            // 4
inline constexpr int      kRowBytesI4         = b64::kRowBytesI4;       // 72
inline constexpr int      kBoxBytes           = 8 + b64::kHeadDim;      // 136 = Box64Meta8 + minmax
static_assert(kBlockSize == 64 && kHeadDim == 128 && kHeads == 4 && kRowBytesI4 == 72,
              "Wave-125-A Box64 layout must match the certified Wave-85 layout");

inline constexpr int      kMaxRunM            = 8;       // FIXED_M ceiling of dsa_idx_stream_decode_i4_fast_kernel
inline constexpr int      kMaxSlots           = 4;       // B=4
inline constexpr int      kMaxSlotTokens      = 262144;  // hard operator slot ceiling (effective_slot_cap)
inline constexpr int      kMaxBlocksPerSlot   = kMaxSlotTokens / kBlockSize;  // 4,096
inline constexpr int      kDefaultTauTokens   = 4096;    // recent-window sample: 2 x topk(2048)
inline constexpr int      kMinTauTokens       = 1024;
inline constexpr int      kMaxTauTokens       = 16384;
inline constexpr int      kHistBins           = b64::kHistBins;
inline constexpr int      kHistShift          = 21;      // sortable-u32 >> 21 -> 11 bins bits
static_assert(kHistBins == (1 << (32 - kHistShift)));
inline constexpr int      kRebuildCtas        = 64;      // fixed grid of K1 (each CTA strides 64 blocks)
inline constexpr int      kScreenBlocksPerCta = 16;
inline constexpr int      kScreenCtas         = (kMaxBlocksPerSlot + kScreenBlocksPerCta - 1) / kScreenBlocksPerCta; // 256
inline constexpr int      kMinSkipPct         = 15;      // adaptive bypass threshold (= b64::kMinSkipPct)
inline constexpr int      kActiveListSlack    = 64;      // d_active_blocks capacity = max_blocks + slack
inline constexpr int      kMaxProbeBackoff    = 64;      // exponential probe backoff ceiling (steps) for zero-skip regimes
inline constexpr size_t   kBoxBudgetBytes     = 17ull * 1024ull * 1024ull;  // 17.00 MiB hard ceiling for the box storage

// ---------------------------------------------------------------------------
// Device-side control words (one per (indexer layer, slot)); written by the host
// (H2D push of a LOWERED watermark, eager paths only) and by K3 (publish K1 rebuild).
// ---------------------------------------------------------------------------
struct alignas(16) W125Box64Ctrl {
    int32_t valid_full_blocks;   // leading full blocks whose boxes reflect the current rows
    int32_t probe_backoff;       // > 0: K2/K4 skip the tau+screen for this many scans (device-only state)
    int32_t bypass_streak;       // consecutive <15 % -skip bypass decisions (drives the exponential backoff)
    int32_t pad2;
};
static_assert(sizeof(W125Box64Ctrl) == 16, "W125Box64Ctrl must stay 16 B / 16 B aligned");

// Device counters (atomicAdd from K5), folded into /api/stats by an async D2H poll.
struct alignas(16) W125Box64DevStats {
    unsigned long long scans;          // pruned scan sequences launched (finalize kernel ran)
    unsigned long long blocks_total;   // sum over scans of blocks in the scan range
    unsigned long long blocks_active;  // sum over scans of emitted active blocks (== total when fallback)
    unsigned long long fb_overflow;    // active list overflow -> exact linear scan
    unsigned long long fb_bypass;      // <15 % skippable -> exact linear scan
    unsigned long long fb_toolong;     // eff_past + M > 262,144 -> exact linear scan
    unsigned long long pad[2];
};

// Host-side /api/stats snapshot (lock-free; counters are absolute, never re-summed).
struct B4VramBox64Telemetry {
    bool     enabled          = false;
    uint64_t bytes            = 0;   // total VRAM allocated by this feature (boxes + scratch)
    uint64_t box_bytes        = 0;   // of which the 136 B / block box storage (17.00 MiB at B=4 x 262K)
    uint64_t scans            = 0;   // pruned scan launches (host count, exact)
    uint64_t fallbacks        = 0;   // host-side fallbacks + device-side overflow/bypass/too-long
    uint64_t fb_overflow = 0;
    uint64_t fb_bypass = 0;
    uint64_t fb_toolong = 0;
    uint64_t dev_scans = 0;
    uint64_t blocks_total     = 0;   // device counters (lagging <= poll interval)
    uint64_t blocks_active    = 0;
    uint64_t builds_host      = 0;   // host-driven bulk builds (prefill / restore / append)
    uint64_t rebuild_tokens   = 0;   // tau sample window size in tokens
};

// Reason the host refused the pruned path for an otherwise eligible spilled run.
enum class B4Box64Fallback : uint8_t {
    none = 0,
    disabled,        // flag OFF / init failed (never counted: legacy is the intended path)
    geometry,        // idx_h/idx_d/row bytes / topk / tau window mismatch
    too_long,        // live scan length > 262,144 tokens (box index would overflow)
    no_state,        // slot / layer / ctrl pointer missing
    count
};
inline constexpr const char* kB4Box64FallbackStr[] = {
    "none", "disabled", "geometry", "too_long", "no_state"};
inline constexpr int kB4Box64FallbackCount = static_cast<int>(B4Box64Fallback::count);

// ---------------------------------------------------------------------------
// Scratch buffers (one set; reused sequentially by every (slot, layer, run) of a step
// on the single capture stream, exactly like d_idx_scores_ itself).
// ---------------------------------------------------------------------------
struct W125Box64Scratch {
    uint32_t* tau_hist   = nullptr;  // [kMaxRunM][kHistBins] u32 bins (64 KiB), zeroed by K1
    float*    d_tau      = nullptr;  // [kMaxRunM]
    int32_t*  d_active   = nullptr;  // [kMaxBlocksPerSlot + kActiveListSlack]
    int32_t*  d_num_act  = nullptr;  // [1]
    int32_t*  d_ovf      = nullptr;  // [1]
    W125Box64DevStats* d_stats = nullptr;  // [1]
};

inline constexpr size_t tau_hist_words() noexcept { return static_cast<size_t>(kMaxRunM) * kHistBins; }
inline constexpr size_t active_list_capacity() noexcept {
    return static_cast<size_t>(kMaxBlocksPerSlot) + kActiveListSlack;
}

// ---------------------------------------------------------------------------
// ---- pure host logic (constexpr; unit-tested on CPU) -----------------------
// ---------------------------------------------------------------------------

// 8 layers x 4 slots x 4,096 blocks x 136 B = 17,825,792 B = 17.00 MiB.
[[nodiscard]] constexpr size_t box64_vram_bytes(int layers, int slots, int blocks_per_slot) noexcept {
    if (layers <= 0 || slots <= 0 || blocks_per_slot <= 0) return 0u;
    return static_cast<size_t>(layers) * static_cast<size_t>(slots) *
           static_cast<size_t>(blocks_per_slot) * static_cast<size_t>(kBoxBytes);
}

[[nodiscard]] constexpr size_t align16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

[[nodiscard]] constexpr size_t scratch_vram_bytes() noexcept {
    return align16(tau_hist_words() * sizeof(uint32_t)) +
           align16(static_cast<size_t>(kMaxRunM) * sizeof(float)) +
           align16(active_list_capacity() * sizeof(int32_t)) +
           align16(sizeof(int32_t)) +
           align16(sizeof(int32_t)) +
           align16(sizeof(W125Box64DevStats));
}

// Exact Box64 budget check: the box storage must fit the 17.00 MiB ceiling for the
// full B=4 x 262,144 layout (the B=4 operator cap), or the feature stays OFF.
[[nodiscard]] constexpr bool box64_fits_budget(int layers, int slots, int blocks_per_slot) noexcept {
    const size_t b = box64_vram_bytes(layers, slots, blocks_per_slot);
    return b > 0u && b <= kBoxBudgetBytes;
}

[[nodiscard]] constexpr int clamp_tau_tokens(int requested, int topk) noexcept {
    int v = (requested <= 0) ? kDefaultTauTokens : requested;
    v = std::clamp(v, kMinTauTokens, kMaxTauTokens);
    // The sample must be able to hold > topk distinct visible keys for tau to exist
    // (strictly above topk, rounded up to a multiple of 64 so K2's fixed tile grid covers it).
    if (topk > 0 && v <= topk) v = std::min(kMaxTauTokens, (topk + kBlockSize) & ~(kBlockSize - 1));
    return std::max(kMinTauTokens, v);
}

// Rows [start_tok, end_tok) were just written by a host-driven path (prefill /
// restore / append). Full blocks below end_tok are buildable from committed rows.
// Always starts at min(valid, start_tok >> 6) so a watermark lowered by an
// invalidation hook is re-filled (never leaves a gap of unbuilt trusted blocks).
struct BuildPlan {
    int first_block;
    int num_blocks;
    int total_tokens;
    int new_valid;
};

[[nodiscard]] constexpr BuildPlan plan_host_build(int valid, int start_tok, int end_tok, int max_blocks) noexcept {
    BuildPlan p{0, 0, 0, std::clamp(valid, 0, std::max(0, max_blocks))};
    if (end_tok <= 0 || max_blocks <= 0 || start_tok < 0) return p;
    const int last_full = std::min(max_blocks, end_tok / kBlockSize);
    const int first = std::clamp(std::min(p.new_valid, start_tok / kBlockSize), 0, max_blocks);
    p.first_block  = first;
    p.total_tokens = end_tok;
    p.num_blocks   = std::max(0, last_full - first);
    p.new_valid    = std::max(p.new_valid, last_full);
    return p;
}

// Slot rows [keep_rows, ...) are about to change: drop every full block touching them.
[[nodiscard]] constexpr int invalidate_valid(int valid, int keep_rows) noexcept {
    if (keep_rows <= 0) return 0;
    return std::max(0, std::min(valid, keep_rows / kBlockSize));
}

// Device-side plan of K1 (mirror of the kernel; same formula on host for tests).
//   eff_past = *d_past_len = row_last_pos of the run's first row; rows [0, eff_past + M)
//   exist (committed [0, eff_past) + this step's quant-store rows [eff_past, eff_past+M)).
struct TailPlan {
    int first;         // first block to rebuild (<= valid: contiguous with the trusted prefix)
    int last_excl;     // exclusive end: full blocks + the partial tail block (re-marked Mutable)
    int full_upto;     // blocks fully below eff_past + M
    int total_tokens;  // eff_past + M
    int new_valid;     // max(valid, full_upto)
};

W125_B4_HD TailPlan plan_tail_rebuild(int valid, int eff_past, int M, int max_blocks) noexcept {
    TailPlan p{0, 0, 0, 0, 0};
    const int v = valid < 0 ? 0 : valid;
    const int ep = eff_past < 0 ? 0 : eff_past;
    const int mm = M < 0 ? 0 : M;
    const int mb = max_blocks < 0 ? 0 : max_blocks;
    const int total = ep + mm;
    const int full_upto = (total / kBlockSize) < mb ? (total / kBlockSize) : mb;
    const int tail_first_raw = (ep / kBlockSize) - 1;          // block of the last committed row - 1 (safety)
    const int tail_first = tail_first_raw < 0 ? 0 : tail_first_raw;
    const int first = v < tail_first ? v : tail_first;
    int last = full_upto + 1;                                   // + the partial tail block
    if (last > mb) last = mb;
    p.first = first;
    p.last_excl = last > first ? last : first;
    p.full_upto = full_upto;
    p.total_tokens = total;
    p.new_valid = v > full_upto ? v : full_upto;
    return p;
}

// Recent-window sample of K2/K3: the `tau_tokens` rows immediately below vis_min
// (= eff_past + 1, visible to EVERY row of the run). Returns {window_lo, count}.
struct TauWindow { int lo; int cnt; };
W125_B4_HD TauWindow plan_tau_window(int vis_min, int tau_tokens) noexcept {
    TauWindow w{0, 0};
    if (vis_min <= 0) return w;
    const int s = tau_tokens <= 0 ? kDefaultTauTokens : tau_tokens;
    int lo = vis_min - s;
    if (lo < 0) lo = 0;
    lo = (lo + 1) & ~1;  // round UP to even: 16 B-aligned uint4 tile bases (72 B x even row) and cnt <= tau_tokens
    if (lo > vis_min) lo = vis_min;
    w.lo = lo;
    w.cnt = vis_min - lo;
    return w;
}

W125_B4_HD bool box_must_keep(int block, int valid_full_blocks, const b64::Box64Meta8& meta) noexcept {
    return block == 0 || block >= valid_full_blocks || !b64::b64_is_valid_full(meta) ||
           (meta.g_scale_flags[2] & b64::kBoxFlagSinkPin) != 0u;
}

// Adaptive <15 % bypass (same rule as w85_box64_should_keep_active): keep the active
// list only if at least kMinSkipPct of the blocks are skipped.
//
// Exponential probe backoff for zero-skip regimes (Wave-108-F analogue, device-only state):
//   normal scan, bypassed (0-FN exact linear)      -> streak += 1, backoff = min(2^(streak-1), 64)
//   normal scan, pruned                            -> streak = 0, backoff = 0
//   scan that ran while backoff > 0 (tau+screen skipped, exact linear) -> backoff -= 1
// so repeated bypasses probe at 1, 2, 4, 8, 16, 32, 64, 64, ... step intervals (<= 64-step
// recovery once the regime prunes again). K1 (watermark + tail rebuild) always runs.
W125_B4_HD int next_probe_backoff(int backoff, int& streak, bool bypassed) noexcept {
    int b = backoff < 0 ? 0 : backoff;
    int st = streak < 0 ? 0 : streak;
    if (b > 0) {
        streak = st;
        return b - 1;
    }
    if (bypassed) {
        st = (st + 1) < kMaxProbeBackoff ? (st + 1) : kMaxProbeBackoff;
        streak = st;
        // 2^(streak-1) capped at kMaxProbeBackoff (64): 1, 2, 4, 8, 16, 32, 64, 64, ...
        int nb = 1;
        for (int i = 1; i < st && nb < kMaxProbeBackoff; ++i) nb = nb * 2;
        return nb < kMaxProbeBackoff ? nb : kMaxProbeBackoff;
    }
    streak = 0;
    return 0;
}
W125_B4_HD bool should_keep_active(long long active, long long total) noexcept {
    if (total <= 0 || active < 0 || active >= total) return false;
    const long long skipped = total - active;
    return (skipped * 100LL) >= (total * static_cast<long long>(kMinSkipPct));
}

// Eligibility of one spilled run for the pruned path (pure; identical at capture & replay).
struct EligibilityInput {
    bool enabled        = false;  // flag ON and allocation succeeded
    bool idx_is_host    = false;  // spilled tier (idx rows live in host memory)
    bool idx_int4       = true;
    int  idx_h          = 4;
    int  idx_d          = 128;
    int  row_bytes      = 72;
    int  run_m          = 1;      // rows of this run
    int  topk           = 2048;
    int  live_scan_len  = 0;      // rows the scan will read (bucket upper bound under capture)
    int  tau_tokens     = kDefaultTauTokens;
    int  slot           = 0;      // logical slot id of the run
    int  layer          = 0;      // indexer layer ordinal
    int  num_layers     = 8;
    bool has_state      = true;   // box / ctrl / scratch pointers present
};
[[nodiscard]] constexpr B4Box64Fallback check_eligibility(const EligibilityInput& in) noexcept {
    if (!in.enabled) return B4Box64Fallback::disabled;
    if (!in.idx_is_host || !in.idx_int4 || in.idx_h != kHeads || in.idx_d != kHeadDim ||
        in.row_bytes != kRowBytesI4 || in.topk <= 0 || in.run_m <= 0 || in.run_m > kMaxRunM ||
        in.tau_tokens <= in.topk) {
        return B4Box64Fallback::geometry;
    }
    if (in.live_scan_len <= 0 || in.live_scan_len > kMaxSlotTokens) return B4Box64Fallback::too_long;
    if (in.slot < 0 || in.slot >= kMaxSlots || in.layer < 0 || in.layer >= in.num_layers || !in.has_state) {
        return B4Box64Fallback::no_state;
    }
    return B4Box64Fallback::none;
}

// ---------------------------------------------------------------------------
// ---- portable FP helpers (host: std::, device: builtins) -------------------
// ---------------------------------------------------------------------------
W125_B4_HD float w125_fmaf(float a, float b, float c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}
W125_B4_HD float w125_fmax(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return fmaxf(a, b);
#else
    return std::fmaxf(a, b);
#endif
}
W125_B4_HD float w125_fmin(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return fminf(a, b);
#else
    return std::fminf(a, b);
#endif
}
W125_B4_HD float w125_fabs(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return fabsf(a);
#else
    return std::fabs(a);
#endif
}
W125_B4_HD float w125_sqrt(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return sqrtf(a);
#else
    return std::sqrt(a);
#endif
}
W125_B4_HD bool w125_isfinite(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isfinite(a);
#else
    return std::isfinite(a);
#endif
}

// Exact-F32 Box64 upper bound (Wave-85 certified error model, kEvalExactF32
// specialization of w85_box64_compute_ub_0fn / w85_box64_ub_keeps_query):
//   ub >= exact_score(q, k_t) for every k_t inside the box [k_lo, k_hi] for ANY
//   fp32 summation order (gamma_128 with round-toward-zero unit round-off), the
//   fast kernel's ReLU-weighted head sum, 1.6e-5 relative guard and 2 upward ULPs.
// Lane part: the 4 dims [d0, d0+4) of one lane. Returns false => keep (fail closed).
W125_B4_HD void ub_lane_partials(
    float q0, float q1, float q2, float q3,
    float klo0, float klo1, float klo2, float klo3,
    float khi0, float khi1, float khi2, float khi3,
    float& du, float& dl, float& sa) noexcept
{
    const float t0a = q0 * klo0, t0b = q0 * khi0;
    const float t1a = q1 * klo1, t1b = q1 * khi1;
    const float t2a = q2 * klo2, t2b = q2 * khi2;
    const float t3a = q3 * klo3, t3b = q3 * khi3;
    du = w125_fmax(t0a, t0b) + w125_fmax(t1a, t1b) + w125_fmax(t2a, t2b) + w125_fmax(t3a, t3b);
    dl = w125_fmin(t0a, t0b) + w125_fmin(t1a, t1b) + w125_fmin(t2a, t2b) + w125_fmin(t3a, t3b);
    sa = w125_fmax(w125_fabs(t0a), w125_fabs(t0b)) + w125_fmax(w125_fabs(t1a), w125_fabs(t1b)) +
         w125_fmax(w125_fabs(t2a), w125_fabs(t2b)) + w125_fmax(w125_fabs(t3a), w125_fabs(t3b));
}

// Scalar part for one head after the warp reduction. Accumulates ub / sum_aw / extra.
// Returns false when the bound cannot be certified (caller must keep the block).
W125_B4_HD bool ub_head_accumulate(
    float wh, float du, float dl, float sa,
    float q_norm_h, float k_ne, float k_norm,
    float& ub, float& sum_aw, float& extra) noexcept
{
    if (wh == 0.0f) return true;
    const float aw = w125_fabs(wh);
    const float s1 = q_norm_h * k_ne;                 // q_unc == 0 for ExactF32
    const float s1_gpu = s1;                           // fmaf(s1 + 0, 1 + 0, 0) == s1
    if (!w125_isfinite(du) || !w125_isfinite(dl) || !w125_isfinite(sa) ||
        !w125_isfinite(s1_gpu) || s1_gpu > b64::kMaxSafeF32Dot || aw * s1_gpu > b64::kMaxSafeF32Dot) {
        return false;
    }
    const float de = w125_fmaf(b64::kGamma128Rtz, sa, 128.0f * b64::kMinNormalF32);  // fp16_e == 0
    const float vh = (wh > 0.0f) ? w125_fmax(0.0f, du + de) : w125_fmax(0.0f, dl - de);
    ub    = w125_fmaf(wh, vh, ub);
    sum_aw = w125_fmaf(aw, vh, sum_aw);
    // k_e == 0, qu_e == 0 (ExactF32): extra += aw * (gamma * s1_gpu + 128 min_normal + 16 u s1_gpu)
    const float a_e = w125_fmaf(b64::kGamma128Rtz, s1_gpu, 128.0f * b64::kMinNormalF32);
    const float s_e = 16.0f * b64::kUnitRoundoffF32 * s1_gpu;
    extra = w125_fmaf(aw, a_e + s_e, extra);
    (void)k_norm;
    return true;
}

W125_B4_HD float ub_finish(float ub, float sum_aw, float extra, float awqn_sum, float k_norm) noexcept {
    ub += b64::kRelGuardF32 * w125_fmaf(awqn_sum, k_norm, sum_aw) +
          w125_fmaf(extra, 1.0f + 1.0e-5f, 16.0f * b64::kMinNormalF32 + 1.0e-6f);
    if (!w125_isfinite(ub) || w125_fabs(ub) > b64::kMaxSafeF32Score) return b64::kMaxSafeF32Score;  // keep
    return b64::b64_step_f32_ulps(ub, 2);
}

// Decoded per-dim box corners (identical arithmetic to the certified CPU path).
W125_B4_HD void decode_box_dim(uint8_t p, float sc, float& k_lo, float& k_hi, bool& ok) noexcept {
    const uint32_t lo_n = p & 0xFu;
    const uint32_t hi_n = (p >> 4) & 0xFu;
    if (lo_n > hi_n) { ok = false; return; }
    k_lo = (static_cast<float>(lo_n) - 7.5f) * sc;
    k_hi = (static_cast<float>(hi_n) - 7.5f) * sc;
}

W125_B4_HD float tau_from_bin_lower_bound(float lb) noexcept {
    if (!(lb > -b64::kMaxSafeF32Score) || !w125_isfinite(lb)) return -b64::kMaxSafeF32Score;
    return lb - w125_fabs(lb) * 1.0e-4f - 1.0e-5f;
}

// ---------------------------------------------------------------------------
// ---- host-only reference scan (CPU oracle for tests; same decisions as K2-K5)
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

// Exact fp32 score of one INT4 row, evaluated in the fast kernel's order:
// lane-local fmaf chain over 4 dims, xor-tree warp sum (lane 0 view), ReLU head
// sum as nested fmaf. Bit-identical to the GPU expression by construction.
inline float score_row_kernel_order(const float* q4, const float* w4, const uint8_t* kr) noexcept {
    float g_sc[4];
    for (int g = 0; g < 4; ++g) {
        uint16_t hs = 0u;
        std::memcpy(&hs, kr + 64 + g * 2, sizeof(uint16_t));
        g_sc[g] = b64::b64_fp16_bits_to_f32(hs);
    }
    float heads[kHeads];
    for (int h = 0; h < kHeads; ++h) {
        const float* qh = q4 + h * kHeadDim;
        float lane[32];
        float nxt[32];
        for (int lane_i = 0; lane_i < 32; ++lane_i) {
            const int d0 = lane_i * 4;
            const float g = g_sc[d0 >> 5];
            float k[4];
            for (int i = 0; i < 4; ++i) {
                const uint8_t byte = kr[(d0 + i) >> 1];
                const uint32_t nib = ((d0 + i) & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                k[i] = (static_cast<float>(nib) - 7.5f) * g;
            }
            // fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)))
            lane[lane_i] = std::fmaf(qh[d0 + 0], k[0],
                             std::fmaf(qh[d0 + 1], k[1],
                             std::fmaf(qh[d0 + 2], k[2], qh[d0 + 3] * k[3])));
        }
        // b64_warp_sum (xor) / warp_reduce_sum (down): identical lane-0 view of the 16,8,4,2,1 tree.
        for (int off = 16; off > 0; off >>= 1) {
            for (int i = 0; i < 32; ++i) nxt[i] = lane[i] + lane[i ^ off];
            for (int i = 0; i < 32; ++i) lane[i] = nxt[i];
        }
        heads[h] = lane[0] > 0.0f ? lane[0] : 0.0f;
    }
    // fmaf(w0, r0, fmaf(w1, r1, fmaf(w2, r2, w3 * r3)))
    return std::fmaf(w4[0], heads[0],
           std::fmaf(w4[1], heads[1],
           std::fmaf(w4[2], heads[2], w4[3] * heads[3])));
}

// Serial (any-order) CPU oracle of the Box64 ExactF32 upper bound: same formula
// as ub_lane_partials / ub_head_accumulate / ub_finish, evaluated dim by dim.
inline float ub_exact_f32_serial(const float* q4, const float* w4,
                                 const uint8_t* packed_minmax, const b64::Box64Meta8& meta,
                                 bool allow_sink_flag, bool& out_ok) noexcept {
    out_ok = false;
    if (!b64::b64_is_valid_full(meta)) return std::numeric_limits<float>::infinity();
    if (!allow_sink_flag && (meta.g_scale_flags[2] & b64::kBoxFlagSinkPin) != 0u) {
        return std::numeric_limits<float>::infinity();
    }
    float mg[4];
    for (int g = 0; g < 4; ++g) {
        mg[g] = b64::b64_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & b64::kBoxScaleMask));
        if (!std::isfinite(mg[g]) || mg[g] < 0.0f) return std::numeric_limits<float>::infinity();
    }
    float k_lo[kHeadDim], k_hi[kHeadDim];
    float kn2 = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        bool ok = true;
        decode_box_dim(packed_minmax[d], mg[d >> 5], k_lo[d], k_hi[d], ok);
        if (!ok) return std::numeric_limits<float>::infinity();
        const float m = std::max(std::fabs(k_lo[d]), std::fabs(k_hi[d]));
        kn2 += m * m;
    }
    if (!std::isfinite(kn2)) return std::numeric_limits<float>::infinity();
    const float k_norm = std::sqrt(kn2) * (1.0f + b64::kRelGuardF32);
    if (k_norm > 3.402823466e+38f) return std::numeric_limits<float>::infinity();
    const float k_ne = k_norm * (1.0f + 1.0e-5f);

    float ub = 0.0f, sum_aw = 0.0f, extra = 0.0f, awqn = 0.0f;
    float q_norm[kHeads];
    for (int h = 0; h < kHeads; ++h) {
        double n2 = 0.0;
        for (int d = 0; d < kHeadDim; ++d) n2 += static_cast<double>(q4[h * kHeadDim + d]) * static_cast<double>(q4[h * kHeadDim + d]);
        q_norm[h] = std::sqrt(n2) * (1.0f + b64::kRelGuardF32);
        awqn += std::fabs(w4[h]) * q_norm[h];
    }
    for (int h = 0; h < kHeads; ++h) {
        const float wh = w4[h];
        if (wh == 0.0f) continue;
        float du = 0.0f, dl = 0.0f, sa = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
            const float qv = q4[h * kHeadDim + d];
            const float t0 = qv * k_lo[d];
            const float t1 = qv * k_hi[d];
            du += std::max(t0, t1);
            dl += std::min(t0, t1);
            sa += std::max(std::fabs(t0), std::fabs(t1));
        }
        if (!ub_head_accumulate(wh, du, dl, sa, q_norm[h], k_ne, k_norm, ub, sum_aw, extra)) {
            return std::numeric_limits<float>::infinity();
        }
    }
    const float r = ub_finish(ub, sum_aw, extra, awqn, k_norm);
    out_ok = std::isfinite(r);
    return r;
}

#endif  // host-only

// ---------------------------------------------------------------------------
// ---- HIP launchers (defined in csrc/nemochonk/nemochonk_w125_b4_vram_box64.cu)
// ---------------------------------------------------------------------------
#if W125_B4_BOX64_HAS_HIP
// Full pruned sequence K1..K5 + the untouched active-block scan + merge for one
// spilled (slot, layer, run). Returns true when the sequence was launched.
// `idx_slot_base` = first physical row of the slot in this layer's idx pool (the
// same pointer the legacy linear scan receives). 0 syncs, 0 memcpy/memset nodes.
bool launch_w125_b4_box64_pruned_scan(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_slot_base,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int max_seq_cap,
    int M,
    int topk,
    int tau_tokens,
    int max_blocks,
    uint8_t* d_box_minmax_slot,
    b64::Box64Meta8* d_box_meta_slot,
    W125Box64Ctrl* d_ctrl,
    const W125Box64Scratch& scratch,
    b64::StreamHandle stream);
#endif

}  // namespace w125
}  // namespace nemochonk
}  // namespace hf
