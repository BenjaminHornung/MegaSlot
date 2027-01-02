#pragma once
// ============================================================================
// Wave-142-E: the last `no_plan` closure (`routed_up` 3072x768) + mixed-bitrate
// multi-output fusion verdict (`dsa_3out` 5b+8b+8b and friends).
//
// Gate: NEFON_B4_EXL3_MIXED_MULTI_M12 (bool, default "0" => bit-identical to 5c32991).
// Header-only, pure C++20, no HIP/CUDA dependency.  Namespace hf::nemochonk::w142e.
//
// ---------------------------------------------------------------------------
// 1. `no_plan` forensics at 5c32991 (live Wave-141, Watchdog #49)
// ---------------------------------------------------------------------------
// `b4_exl3_single_m12_fallback_reasons.no_plan` counts every M in [9,12] single-output
// EXL3 call whose `w137c::solve()` (gate OFF) / `w140d::solve_single_expand()` (gate ON)
// returns an empty plan.  With the live production env
// (`NEFON_B4_EXL3_SINGLE_M12_FUSED=1`, `NEFON_B4_EXL3_FUSED_EXPAND_MULTI=1`,
//  `NEFON_TRELLIS_VERIFY_DOT2_M16=1`, `NEFON_EXL3_DOT2_MCAP12_M9_12=1`,
//  `NEFON_EXL3_M58_SMEM_CAP=32` => cap = 32256 B) the whitelist of
// `w140d::extra_shape_ok` already admits 11 of the 13 Core v7.5-S EXL3 (N, K, bits)
// tuples, so the ONLY remaining rejects are:
//
//   * routed_up  N=3072, K=768  (trunk 8 bpw: 28 instances/step; MTP 4 bpw: 1/step)
//        reject reason: ShapeId-free `kShape`/`kBits` -- `extra_shape_ok(3072, 768)` is
//        false on purpose because `w137c::solve()` derives its split count from the
//        W137-C decode rule `decode_grid(N, K, 328)` = 8 => width = 768/8 = 96, and a
//        96-column split breaks the ordered kernel's LDS window:
//            k_start mod 128 = 96, window `slice_K = ((96+127)>>7)<<7 = 128`
//            => 96 + 96 = 192 > 128  (the split straddles two WHT-128 blocks).
//   * lm_head   N=147456, K=3072 (6 bpw, 1 instance/step)
//        reject reason: `kShape`; `decode_grid(147456, 3072)` = 1 => the legacy dispatch
//        is the K1 fast kernel (2 launches, identical to the M<=8 lm_head path) and the
//        live logits path is the tiered INT8 654/854 head, not this EXL3 tensor.
//
// 364 = 28 x 13 exactly: the live 11.50 % is 28 in-band verify steps' worth of
// `routed_up` rejections (see `instances_per_step()` / `live_no_plan_model()`).
//
// The root cause of the routed_up miss is NOT the split width per se -- it is that
// `w137c::solve()` uses the power-of-two decode rule while the legacy kernel it must
// reproduce uses `pick_exl3_kblk_divisor()`, i.e. an exact DIVISOR of K/128.  For
// K = 768 (6 blocks) the two rules disagree:
//      decode rule : grid = 8  -> width 96  (not 128-aligned -> unplannable)
//      legacy rule : grid = 3  -> width 256 (128-aligned    -> plannable)
// `moe_trellis_verify.cu::launch_exl3_linear_f32` computes the legacy k_grid as
//      nw_cta = exl3_pick_m4_nw_cta(24, M, true, true)         = 4   (M in [9,12])
//      base_ctas = (3072 >> 4) / 4 = 48
//      nw_cta < 8 branch of exl3_pick_fused_sk_kgrid:
//          base8 = 48 / 2 = 24, small_or_short = (24<=12)||(6<=12) = true
//          target = get_hip_splitk_target_ctas(256, 2) = 192
//          wave_kg_cap = 6 / 2 = 3   => pick_exl3_kblk_divisor(48, 6, 192, 3) = 3
//      exl3_bump_kgrid_for_smem(3, 6, 12, ...) = 3 (slice 256 -> 6144 B <= 32256 B)
// so the ordered kernel with grid = 3 reproduces the legacy split schedule exactly
// (kb_per = 2, slice_K = 256, k_start = ks*16 16-col units, in-order last-CTA reduce).
// This planner therefore takes the legacy split count as an INPUT (`legacy_k_grid`),
// computed by the caller with the production helpers, and only validates the
// window/ULP preconditions.  That keeps this header pure and env-free.
//
// ---------------------------------------------------------------------------
// 2. Mixed-bitrate multi-output fusion verdict
// ---------------------------------------------------------------------------
// Live `dsa_3out` = {wq 5b N=4096, wk 8b N=256, wv 8b N=256}, K=3072.  Because
// `NEFON_EXL3_MULTI_LDS_WHT=1`, `w140d::try_multi_mixed_collapse()` returns early and
// `launch_exl3_multi_linear_f32`'s W32-2 partition emits
//      {wq 5b}            -> launch_exl3_linear_f32        (1 launch)
//      {wk 8b, wv 8b}     -> exl3_multi_splitk_f32_lds_kernel<8, count=2> (1 launch)
// = 2 launches x 8 DSA layers = 16 launches/step instead of 8.
//
// A single fused launch is possible in principle -- each CTA already owns one
// `out_idx`, so a per-CTA `bits` is CTA-uniform and keeps VGPR flat (a runtime
// `if (b == 5) ... else if (b == 8) ...` around the dec loop allocates the union of
// two textually identical arms, i.e. the same VGPR/SGPR/LDS as one arm) -- but it is
// NOT 0-ULP with the current ABI, because `k_grid` is a single kernel argument while
// each group's legacy split count differs:
//      {wq 5b, N=4096}  : legacy single-out k_grid (launch_exl3_linear_f32)  = 8
//      {wk, wv 8b}      : legacy multi (cum_blk128 = 4) k_grid             = 24
// A fused launch must pick ONE split count, which re-tiles every output's K range and
// therefore changes each output's partial-sum tree and in-order reduce.  Forcing a
// common k_grid (e.g. the fused-bundle rule, ~8) is a different arithmetic path, not
// a fusion of the existing ones.  `classify_mixed()` therefore:
//      * returns kFuse0Ulp  only when every member's legacy split count is equal AND
//        every member's width is 128-aligned (then one k_grid reproduces all trees);
//      * otherwise returns the exact fail-closed reason (kSplitMismatch today), which
//        is what the live 5b+8b+8b bundle hits.
// Per-output split counts (`gridDim.y = max k_grid`, idle CTAs skip) would restore
// 0-ULP but then each CTA still reads its own window, so "read x once / LDS-WHT-in
// once" is not achieved either -- the two goals are mutually exclusive whenever the
// per-group split counts differ.  That is the honest verdict of this wave.
// ============================================================================
#include "env_compat.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "nemochonk_w140_d_exl3_fused_expand.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf::nemochonk::w142e {

inline bool enabled() {
    static const bool on = [] {
        const char* s = env::get("NEFON_B4_EXL3_MIXED_MULTI_M12");
        return s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T');
    }();
    return on;
}

// ---------------------------------------------------------------------------
// Telemetry (atomics, header-exposed, relaxed; never on a device path).
// ---------------------------------------------------------------------------
// Pillar 1: M in [9,12] single-out calls served by the widened routed_up closure.
inline std::atomic<std::uint64_t> w142e_closure_calls{0};
// Legacy launches the closure avoided (WHT-in + prefill budget = 2, or 3 when the
// prefill path splits into in-f16 + prefill + ... ; `launches_saved` is the caller's
// exact `legacy_single_launches()` mirror).
inline std::atomic<std::uint64_t> w142e_closure_launches_saved{0};
// Pillar 1: closure candidates rejected by the planner (fail-closed), by reason.
inline std::atomic<std::uint64_t> w142e_closure_rejected{0};
// Pillar 2: mixed-(bits, K) bundles observed on the M in [9,12] band.
inline std::atomic<std::uint64_t> w142e_mixed_bundles_seen{0};
// Pillar 2: of those, bundles that WOULD collapse to 1 launch if `k_grid` were
// per-output (0-ULP provable) -- i.e. the savings a future per-output-split kernel buys.
inline std::atomic<std::uint64_t> w142e_mixed_savable_launches{0};
// Pillar 2: bundles that fail closed because the per-group split counts differ
// (the live 5b+8b+8b case) and no 0-ULP single-k_grid launch exists.
inline std::atomic<std::uint64_t> w142e_mixed_split_mismatch{0};

inline void note_closure(std::uint64_t saved) {
    w142e_closure_calls.fetch_add(1, std::memory_order_relaxed);
    w142e_closure_launches_saved.fetch_add(saved, std::memory_order_relaxed);
}

inline void note_closure_reject() { w142e_closure_rejected.fetch_add(1, std::memory_order_relaxed); }

inline void note_mixed_bundle(int legacy_launches, int fused_launches, bool split_mismatch) {
    w142e_mixed_bundles_seen.fetch_add(1, std::memory_order_relaxed);
    if (fused_launches < legacy_launches) {
        w142e_mixed_savable_launches.fetch_add(
            static_cast<std::uint64_t>(legacy_launches - fused_launches), std::memory_order_relaxed);
    }
    if (split_mismatch) w142e_mixed_split_mismatch.fetch_add(1, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Pillar 1 model: shape / instance inventory (forensics, constexpr).
// ---------------------------------------------------------------------------
struct ShapeEntry {
    int n;
    int k;
    int bits;
    int per_step;
    const char* name;
};

// The 13 Core v7.5-S trunk EXL3 tuples (exl3_manifest.json) + the 10 MTP tuples.
inline constexpr ShapeEntry kCoreV75sShapes[] = {
    {256, 3072, 8, 16, "dsa_kv_256x3072_8b"},
    {768, 3072, 8, 28, "routed_down_768x3072_8b"},
    {1536, 3072, 4, 32, "gdp_wo_gate_1536x3072_4b"},
    {3072, 768, 8, 28, "routed_up_3072x768_8b"},
    {3072, 1536, 4, 32, "gdp_wo_3072x1536_4b"},
    {3072, 3072, 4, 32, "gdp_wq_3072x3072_4b"},
    {3072, 4096, 5, 36, "dsa_wo_shexp_w2_3072x4096_5b"},
    {3072, 12288, 5, 4, "dense_w2_3072x12288_5b"},
    {4096, 3072, 5, 36, "dsa_wq_shexp_w1_4096x3072_5b"},
    {4608, 3072, 4, 32, "gdp_wv_4608x3072_4b"},
    {9216, 3072, 4, 32, "gdp_wk_9216x3072_4b"},
    {12288, 3072, 5, 4, "dense_w1_12288x3072_5b"},
    {147456, 3072, 6, 1, "lm_head_147456x3072_6b"},
};

inline constexpr int kCoreV75sShapeCount =
    static_cast<int>(sizeof(kCoreV75sShapes) / sizeof(kCoreV75sShapes[0]));

// Instances of this (N, K) tuple in one steady-state verify step, or 0 when unknown.
constexpr int instances_per_step(int n, int k) noexcept {
    for (int i = 0; i < kCoreV75sShapeCount; ++i) {
        if (kCoreV75sShapes[i].n == n && kCoreV75sShapes[i].k == k) return kCoreV75sShapes[i].per_step;
    }
    return 0;
}

// Live Watchdog #49 counters (Wave-141, 5c32991).
inline constexpr std::uint64_t kLiveNoPlan = 364;
inline constexpr std::uint64_t kLiveAttempts = 3165;
inline constexpr int kLiveRoutedUpPerStep = 28;  // one per trunk MoE layer
inline constexpr int kLiveWindowSteps = 13;      // 364 / 28 exactly

constexpr bool live_model_consistent() noexcept {
    return static_cast<std::uint64_t>(kLiveRoutedUpPerStep) * static_cast<std::uint64_t>(kLiveWindowSteps)
        == kLiveNoPlan;
}

// `no_plan` events an in-band step still spends when only the closable shapes are
// left in the whitelist's blind spot: routed_up (28) + lm_head (1, but the live logits
// path is the tiered INT8 head, so it contributes 0 on the EXL3 path).
constexpr int residual_no_plan_per_step(bool closure_on, bool lm_head_on_exl3) noexcept {
    int n = 28;
    if (lm_head_on_exl3) n += 1;
    if (closure_on) n -= 28;
    return n < 0 ? 0 : n;
}

// ---------------------------------------------------------------------------
// Pillar 1: the ordered-kernel LDS window.  `width` is the legacy split width.
// The kernel stages kb_per = ceil(width/128) whole WHT-128 blocks starting at
// kb_start = (ks*width)>>7, uses slice_K = kb_per << 7 and then dots the `width`
// columns at offset start_mod = (ks*width) mod 128.  The window is exact iff
//      start_mod + width <= slice_K      for every ks.
// With width = 64*q: start_mod = 64*((ks*q) mod 2) in {0, 64} and slice_K >= width,
// so `width % 64 == 0` is exactly the sufficient condition (and it is what W140-D
// already gates on).  96 % 64 = 32 => the W137-C decode rule (grid 8 for K = 768)
// can never fit: start_mod 96 + 96 = 192 > slice_K 128.
// ---------------------------------------------------------------------------
constexpr bool window_exact(int width) noexcept { return width > 0 && (width % 64) == 0; }

// W137-C decode rule (power of two), kept for the "why did the gate reject" mirror.
constexpr int decode_grid(int n, int k, int target = 328) noexcept {
    int grid = 1;
    while ((n / 64) * grid < target && grid < 16 && k / (32 * grid) >= 4) grid *= 2;
    return grid;
}

enum class ClosureReject : std::uint8_t {
    kNone = 0,
    kNotActive,
    kNotAligned,
    kMBand,
    kBits,
    kShape,          // outside the closure whitelist
    kGrid,           // legacy_k_grid <= 1 (single-CTA / K1 path: nothing to fuse)
    kGridDiv,        // legacy_k_grid does not divide K/128
    kWidth,          // width not 128-aligned -> LDS window straddles a WHT block
    kDivScratch,     // partials scratch too small
    kLds,            // LDS window does not fit the per-M cap
};

using Plan = hf::nemochonk::w137c::Plan;

// The closure whitelist: the routed_up family that W140-D deliberately left out.
// bits 2..6 and 8 (the ordered kernel has B=8 instantiations since W140-D).
constexpr bool closure_shape_ok(int n, int k) noexcept { return n == 3072 && k == 768; }

// Shapes that are provably NOT closable inside this wave's file set, with the exact
// reason, so the planner (and the CPU test) can fail closed loudly.
constexpr ClosureReject non_closable_reason(int n, int k) noexcept {
    if (closure_shape_ok(n, k)) return ClosureReject::kNone;
    if (n == 147456 && k == 3072) return ClosureReject::kGrid;  // decode_grid == 1 (K1 head)
    return ClosureReject::kShape;
}

// Planner.  `legacy_k_grid` MUST be the split count the production decode kernel would
// use for this (M, w) -- the caller computes it with
// `exl3_pick_m4_nw_cta` / `exl3_pick_fused_sk_kgrid` / `exl3_bump_kgrid_for_smem`.
constexpr Plan plan_closure(int m, int n, int k, int bits, int legacy_k_grid, std::size_t cap,
                            std::size_t scratch, bool aligned, bool active) noexcept {
    if (!active || !aligned) return {};
    if (!exl3_dot2_m16::mcap12_band(m)) return {};
    if (!((bits >= 2 && bits <= 6) || bits == 8)) return {};
    if (!closure_shape_ok(n, k)) return {};
    if (legacy_k_grid <= 1) return {};
    if ((k & 127) != 0 || (k >> 7) % legacy_k_grid != 0) return {};
    const int width = k / legacy_k_grid;
    if (!window_exact(width)) return {};
    if (scratch < sizeof(float) * static_cast<std::size_t>(legacy_k_grid) *
                       static_cast<std::size_t>(m) * static_cast<std::size_t>(n)) return {};
    const int slice = width;  // 128-aligned by construction
    if (cap > exl3_dot2_m16::kWideSplitKDynamicBytes) cap = exl3_dot2_m16::kWideSplitKDynamicBytes;
    for (int groups : {1, 2}) {
        const std::size_t bytes = 2u * static_cast<std::size_t>(slice) *
                                  static_cast<std::size_t>((m + groups - 1) / groups);
        if (bytes <= cap) return {legacy_k_grid, groups, slice, bytes};
    }
    return {};
}

// Forensic mirror of plan_closure(): the exact first rejection reason.
constexpr ClosureReject diagnose_closure(int m, int n, int k, int bits, int legacy_k_grid,
                                         std::size_t cap, std::size_t scratch, bool aligned,
                                         bool active) noexcept {
    if (!active) return ClosureReject::kNotActive;
    if (!aligned) return ClosureReject::kNotAligned;
    if (!exl3_dot2_m16::mcap12_band(m)) return ClosureReject::kMBand;
    if (!((bits >= 2 && bits <= 6) || bits == 8)) return ClosureReject::kBits;
    if (!closure_shape_ok(n, k)) return non_closable_reason(n, k);
    if (legacy_k_grid <= 1) return ClosureReject::kGrid;
    if ((k & 127) != 0 || (k >> 7) % legacy_k_grid != 0) return ClosureReject::kGridDiv;
    const int width = k / legacy_k_grid;
    if (!window_exact(width)) return ClosureReject::kWidth;
    if (scratch < sizeof(float) * static_cast<std::size_t>(legacy_k_grid) *
                       static_cast<std::size_t>(m) * static_cast<std::size_t>(n))
        return ClosureReject::kDivScratch;
    const int slice = width;
    const std::size_t cap_eff = (cap > exl3_dot2_m16::kWideSplitKDynamicBytes)
        ? exl3_dot2_m16::kWideSplitKDynamicBytes : cap;
    for (int groups : {1, 2}) {
        const std::size_t bytes = 2u * static_cast<std::size_t>(slice) *
                                  static_cast<std::size_t>((m + groups - 1) / groups);
        if (bytes <= cap_eff) return ClosureReject::kNone;
    }
    return ClosureReject::kLds;
}

// Legacy launches the M in [9,12] miss spends on this shape -- the path the closure
// replaces.  On a `no_plan` verdict `launch_exl3_matrix_linear` skips its decode branch
// and falls into the prefill branch (`nemochonk_quant.cu`): one
// `nemochonk_wht128_in_f32_to_f16_kernel` launch followed by one
// `launch_exl3_linear_prerotated` launch whose `fused_reduce` last-CTA epilogue folds the
// reduce for N <= 24576 (= routed_up N 3072), so the miss costs 2 launches -- and, more
// importantly, the PREFILL (BM=256 WMMA) arithmetic instead of the decode dot2 chain.
constexpr int closure_legacy_launches(int n, int k) noexcept {
    (void)n; (void)k;
    return 2;
}

// ---------------------------------------------------------------------------
// Pillar 2: mixed-(bits, K) multi-output bundle.
// ---------------------------------------------------------------------------
enum class MixedVerdict : std::uint8_t {
    kNotApplicable = 0,     // uniform bundle: already one launch (mode-2 fusion)
    kCountOutOfRange,       // count outside 2..4
    kMBand,                 // M outside [9, 12]
    kF16Out,                // fp16 output member
    kStride,                // y_row_stride not 0 / own N
    kSplitMismatch,         // per-group legacy split counts differ -> NO 0-ULP fusion
    kFuse0Ulp,              // equal split counts + 128-aligned widths -> 1 launch, 0-ULP
};

constexpr const char* verdict_name(MixedVerdict v) noexcept {
    switch (v) {
        case MixedVerdict::kNotApplicable:  return "not_applicable";
        case MixedVerdict::kCountOutOfRange:return "count_out_of_range";
        case MixedVerdict::kMBand:          return "m_band";
        case MixedVerdict::kF16Out:         return "f16_out";
        case MixedVerdict::kStride:         return "row_stride";
        case MixedVerdict::kSplitMismatch:  return "split_mismatch";
        case MixedVerdict::kFuse0Ulp:       return "fuse_0ulp";
    }
    return "?";
}

constexpr bool uniform_bundle(const int* bits, const int* kin, int count) noexcept {
    return hf::nemochonk::w140d::uniform_bundle(bits, kin, count);
}

// Launches the live W32-2 partition spends on this bundle.
//   * uniform bundle                     -> 1
//   * mixed, NEFON_EXL3_MULTI_LDS_WHT=1  -> one launch per group (singletons via
//                                           launch_exl3_linear_f32, >=2 via the multi kernel)
//   * mixed, NEFON_EXL3_MULTI_LDS_WHT=0  -> 3 per singleton (WHT-in + split-K + reduce),
//                                           1 per >=2 group
constexpr int partition_launches(const int* bits, const int* kin, int count,
                                 bool multi_lds_wht) noexcept {
    if (uniform_bundle(bits, kin, count)) return 1;
    hf::nemochonk::w140d::Group groups[4]{};
    const int ng = hf::nemochonk::w140d::plan_partition(bits, kin, count, groups);
    int n = 0;
    for (int g = 0; g < ng; ++g) n += (groups[g].count >= 2 || multi_lds_wht) ? 1 : 3;
    return n;
}

// A mixed bundle is 0-ULP fusable in ONE launch iff every member's legacy decode split
// count is identical and every resulting width is 128-aligned (then a single `k_grid`
// re-tiles every output exactly like its own launch did, and the in-order last-CTA
// reduce reproduces each partial-sum tree).
constexpr bool splits_uniform(const int* k_grid, const int* kin, int count) noexcept {
    if (count < 2) return true;
    for (int i = 0; i < count; ++i) {
        if (k_grid[i] <= 0) return false;
        if (kin[i] % k_grid[i] != 0) return false;
        if (!window_exact(kin[i] / k_grid[i])) return false;
        if (i > 0 && k_grid[i] != k_grid[0]) return false;
    }
    return true;
}

constexpr MixedVerdict classify_mixed(int count, const int* bits, const int* kin,
                                      const int* k_grid, const int* out_n, const int* row_stride,
                                      int m, bool any_f16, bool gate_on) noexcept {
    if (count < 2 || count > 4) return MixedVerdict::kCountOutOfRange;
    if (uniform_bundle(bits, kin, count)) return MixedVerdict::kNotApplicable;
    if (!gate_on) return MixedVerdict::kSplitMismatch;   // gate OFF: legacy partition untouched
    if (!exl3_dot2_m16::mcap12_band(m)) return MixedVerdict::kMBand;
    if (any_f16) return MixedVerdict::kF16Out;
    for (int i = 0; i < count; ++i) {
        // The fused epilogue writes each output at its own row stride; anything other
        // than "dense, own N" keeps the legacy partition.
        if (row_stride[i] != 0 && row_stride[i] != out_n[i]) return MixedVerdict::kStride;
    }
    return splits_uniform(k_grid, kin, count) ? MixedVerdict::kFuse0Ulp : MixedVerdict::kSplitMismatch;
}

// The live Core v7.5-S `dsa_3out` bundle, for the CPU test and the live model.
inline constexpr int kDsa3OutBits[3] = {5, 8, 8};
inline constexpr int kDsa3OutK[3] = {3072, 3072, 3072};
inline constexpr int kDsa3OutN[3] = {4096, 256, 256};
// Legacy decode split counts: wq 5b N=4096 via launch_exl3_linear_f32 (k_grid 8 at M=12),
// {wk, wv} 8b via the W32-2 uniform group (cum_blk128 = 4 -> k_grid 24).
inline constexpr int kDsa3OutLegacyGrid[3] = {8, 24, 24};
inline constexpr int kDsa3OutLayers = 8;

constexpr int dsa_3out_launches(bool multi_lds_wht) noexcept {
    return partition_launches(kDsa3OutBits, kDsa3OutK, 3, multi_lds_wht) * kDsa3OutLayers;
}

}  // namespace hf::nemochonk::w142e

// ---------------------------------------------------------------------------
// CPU 0-ULP oracle (host-only).  Same scalar arithmetic as the W137-C / W139-A /
// W140-D parity tests, generalised to (a) a legacy divisor split count and
// (b) multi-output bundles with per-output split counts and arbitrary CTA arrival
// orders in the last-CTA epilogue.
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)
#include <cmath>
#include <cstddef>
#include <vector>

namespace hf::nemochonk::w142e::oracle {

// Fast Walsh-Hadamard transform of one 128-wide block, in place (the same butterfly
// permutation the kernels apply to every 128 columns of the staged row).
inline void rotate128(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = i; j < i + len; ++j) {
                const float a = v[j];
                const float b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
        }
    }
}

inline float dot(const float* a, const float* w, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s = fmaf(a[i], w[i], s);
    return s;
}

// Full-row staging (the standalone WHT-in kernel): every 128-block rotated once.
inline std::vector<float> staged_rows(const std::vector<float>& x, int m, int k) {
    std::vector<float> staged = x;
    for (int i = 0; i < m * k; i += 128) rotate128(staged.data() + i);
    return staged;
}

// Reference: per-output split-K where output `o` is split into `grid` equal,
// 128-aligned windows and every window is rotated from the unstaged row (the ordered
// kernel's per-split LDS-WHT-in).  Partial sums land in `arrival` order but are reduced
// in ascending split index, i.e. the deterministic last-CTA epilogue.
inline std::vector<float> gemv_ordered(const std::vector<float>& x, const std::vector<float>& wcol,
                                       int m, int k, int grid, int row_groups,
                                       const std::vector<int>& arrival) {
    const int rows = (m + row_groups - 1) / row_groups;
    const int width = k / grid;
    // The kernel stages kb_per = ceil(width/128) whole WHT-128 blocks: slice_K = kb_per << 7.
    const int slice = ((width + 127) >> 7) << 7;
    std::vector<float> lds(static_cast<std::size_t>(rows) * static_cast<std::size_t>(slice));
    std::vector<float> partials(static_cast<std::size_t>(grid) * static_cast<std::size_t>(rows));
    std::vector<float> out(static_cast<std::size_t>(m), 0.0f);
    for (int first = 0; first < m; first += rows) {
        const int count = std::min(rows, m - first);
        for (const int s : arrival) {
            // A fused launch sizes gridDim.y for the deepest member; CTAs above a
            // member's own split count are idle for it (0-ULP per-output split counts).
            if (s < 0 || s >= grid) continue;
            const int start = s * width;
            const int block = start & ~127;
            if (!(block + slice <= k && start + width <= block + slice)) return {};
            for (int r = 0; r < count; ++r) {
                float* row = lds.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(slice);
                std::copy_n(x.data() + static_cast<std::size_t>(first + r) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(block),
                            slice, row);
                for (int i = 0; i < slice; i += 128) rotate128(row + i);
                partials[static_cast<std::size_t>(s) * static_cast<std::size_t>(count) +
                         static_cast<std::size_t>(r)] =
                    dot(row + (start - block), wcol.data() + static_cast<std::size_t>(start), width);
            }
        }
        for (int r = 0; r < count; ++r) {
            float got = 0.0f;
            for (int s = 0; s < grid; ++s) {
                got += partials[static_cast<std::size_t>(s) * static_cast<std::size_t>(count) +
                                static_cast<std::size_t>(r)];
            }
            out[static_cast<std::size_t>(first + r)] = got;
        }
    }
    return out;
}

// Legacy reference the ordered kernel replaces: WHT-in over the whole row, then the
// split-K dot over the pre-rotated staging, then the in-order reduce.
inline std::vector<float> gemv_legacy(const std::vector<float>& x, const std::vector<float>& wcol,
                                      int m, int k, int grid) {
    const std::vector<float> staged = staged_rows(x, m, k);
    const int width = k / grid;
    std::vector<float> out(static_cast<std::size_t>(m), 0.0f);
    for (int r = 0; r < m; ++r) {
        float ref = 0.0f;
        for (int s = 0; s < grid; ++s) {
            ref += dot(staged.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k) +
                           static_cast<std::size_t>(s) * static_cast<std::size_t>(width),
                       wcol.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(width),
                       width);
        }
        out[static_cast<std::size_t>(r)] = ref;
    }
    return out;
}

// Multi-output legacy partition: one gemv_legacy per output with that output's own
// split count (the W32-2 / uniform-group launches).
struct Member {
    std::vector<float> wcol;   // [K]
    int grid = 0;
};

inline std::vector<std::vector<float>> multi_legacy_partitioned(
    const std::vector<float>& x, const std::vector<Member>& members, int m, int k,
    int row_groups = 1) {
    std::vector<std::vector<float>> out;
    out.reserve(members.size());
    for (const Member& mem : members) out.push_back(gemv_legacy(x, mem.wcol, m, k, mem.grid));
    (void)row_groups;
    return out;
}

// Hypothetical single fused launch: ONE split count shared by every output (what the
// current kernel ABI allows) -- used by the test to prove that a common k_grid is a
// different arithmetic path, i.e. why split mismatches must fail closed.
inline std::vector<std::vector<float>> multi_fused_common_grid(
    const std::vector<float>& x, const std::vector<Member>& members, int m, int k, int grid,
    const std::vector<int>& arrival) {
    std::vector<std::vector<float>> out;
    out.reserve(members.size());
    for (const Member& mem : members) out.push_back(gemv_ordered(x, mem.wcol, m, k, grid, 1, arrival));
    return out;
}

// Hypothetical single fused launch with PER-OUTPUT split counts (gridDim.y = max grid,
// idle CTAs skip): 0-ULP by construction, but each CTA still streams its own window.
inline std::vector<std::vector<float>> multi_fused_per_output_grid(
    const std::vector<float>& x, const std::vector<Member>& members, int m, int k,
    const std::vector<int>& arrival) {
    std::vector<std::vector<float>> out;
    out.reserve(members.size());
    for (const Member& mem : members) out.push_back(gemv_ordered(x, mem.wcol, m, k, mem.grid, 1, arrival));
    return out;
}

// add_f32_inplace: y[i] += tmp[i] (one fp32 add of the same two operands).
inline void apply_residual(std::vector<float>& y, const std::vector<float>& residual, bool add_to_y) {
    if (!add_to_y) return;
    if (y.size() != residual.size()) return;
    for (std::size_t i = 0; i < y.size(); ++i) y[i] += residual[i];
}

}  // namespace hf::nemochonk::w142e::oracle
#endif  // !__HIP_DEVICE_COMPILE__
