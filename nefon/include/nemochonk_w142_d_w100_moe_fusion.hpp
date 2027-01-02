#pragma once

// ============================================================================
// Wave-142-D (W142-D): W100 B=4 hybrid MoE -- HOT16 + COLD launch/barrier collapse.
//
// Default OFF: NEFON_B4_W100_FUSED_HOT_COLD="0" => 100 % bit-identical 5c32991 dispatch
// (6 launches per MoE layer: grouper, cold-W1, hot16-W1, cold-W2[+W140-B lanes], hot16-W2).
//
// With the flag ON the per-layer MoE launch sequence becomes 4 launches:
//   * PILLAR A (W1): w100_cold_w1_pipe_2n_kernel + w100_moe_hot16_iu8_wmma_kernel<1> are replaced by
//     ONE 1-D partitioned-grid kernel (gridDim.x = cold_ctas + hot_nb * hot_y). blockIdx.x <
//     cold_ctas runs the verbatim cold W1 body with (tile0 = blockIdx.x, tile_step = cold_ctas);
//     the rest runs the verbatim hot16 STAGE=1 body with (nb = j % hot_nb, y_idx = j / hot_nb,
//     step_y = hot_y). Buckets A and B are disjoint by construction (plan->cold_pairs vs
//     plan->hot_pairs, cnt <= 6 vs 7 <= cnt <= 16) and both lanes only STORE a1_rot[pair][*], so the
//     two lanes never touch the same byte => -1 launch/barrier per layer.
//   * PILLAR B (W2): w140b_cold_w2_fused_fast_warm_kernel (or the two legacy cold W2 lanes) +
//     w100_moe_hot16_iu8_wmma_kernel<2> are replaced by ONE 2-D partitioned-grid kernel
//     (gridDim = (n_nb_w2, fast_ctas + warm_ctas + hot_y)). blockIdx.y < fast_ctas -> verbatim fast
//     cold body (slice_mode = 0, MAX_C = 2, step_uk = fast_ctas), < fast_ctas + warm_ctas -> verbatim
//     warm cold body (slice_mode = 1, MAX_C = 6, step_uk = warm_ctas), else the verbatim hot16
//     STAGE=2 body (y_idx = blockIdx.y - fast_ctas - warm_ctas, step_y = hot_y). All three roles write
//     DISJOINT d_partials rows and share the untouched d_done_counters arrival protocol whose
//     per-nb total (num_cold + num_hot) * k_grid already counts every arrival from every role =>
//     -1 launch/barrier per layer (W140-B ON) or -2 (W140-B OFF).
//
// 0-ULP argument ([C] by construction, proven numerically by test_w142_d_w100_moe_fusion_cpu.cpp):
//   * Every work item (cold tile / hot uk / cold-w2 uk / hot-w2 uk) is visited by exactly one CTA
//     with exactly the parameters the legacy launch gave it, and by the same force-inlined device
//     function. Identical inputs + identical instruction sequence + identical ascending-k-tile FMA
//     order => bit-identical d_partials / a1_rot / y_out_f32.
//   * The fused last-CTA reduce (w100_w2_reduce_body_slc) reads d_partials in a FIXED order
//     (k_grid == 4 pairwise (p0+p1)+(p2+p3), else ascending kp) that is independent of CTA arrival
//     order, so packing more CTAs into one launch cannot change a single mantissa bit.
//   * Cross-CTA visibility: the ACQ_REL device-scope fetch_add in nc_exl3_splitk_arrive_last_n plus
//     nc_exl3_epilogue_acquire_fence() already provide publish/consume between CTAs of the SAME
//     launch (cold-W2 split-K relies on it today); adding the hot role to that launch is covered by
//     the identical protocol.
//
// 0 B extra persistent VRAM: no allocation, no memcpy, no sync -- pure kernel launches on
// args.compute_stream (HIP-graph capture safe).
//
// Pure C++20 header: no HIP/CUDA includes, no <regex>, CPU-testable under ASan+UBSan + -Wpedantic.
// ============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w142d {

// ---------------------------------------------------------------------------
// (1) Contract constants. Mirrored from nemochonk_w100_b4_hybrid_moe.cuh @ 5c32991 and tied back to
//     it by static_assert in nemochonk_w100_b4_hybrid_moe.cu (kColdMaxM == kW100ColdMaxM, ...).
// ---------------------------------------------------------------------------
inline constexpr int    kColdMaxM          = 6;      // Bucket A: 1 <= cnt <= 6
inline constexpr int    kColdFastMaxM      = 2;      // Bucket A fast lane (MAX_C = 2, 4 KiB LDS)
inline constexpr int    kHotMinM           = 7;      // Bucket B: 7 <= cnt <= 16
inline constexpr int    kHotMaxM           = 16;     // kW100HotMaxM (one 16x16x16 IU8 WMMA M-tile)
inline constexpr int    kMaxHotGroups      = 64;     // kW100MaxHotGroups
inline constexpr int    kGrpMaxPairs       = 272;    // EXL3_GRP_MAX_PAIRS
inline constexpr int    kThreadsPerCta     = 128;    // all three W100 heavy kernels
inline constexpr int    kWavesPerCta       = kThreadsPerCta / 32;  // 4 (wave32)
inline constexpr int    kW2ColdLanes       = 2;      // fast + warm
inline constexpr int    kW2Roles           = kW2ColdLanes + 1;    // fast + warm + hot16

static_assert(kColdMaxM + 1 == kHotMinM, "Bucket A and Bucket B must partition [1..16] cleanly");
static_assert(kMaxHotGroups * kHotMinM >= kGrpMaxPairs, "hot groups must hold all pairs");
static_assert(kHotMaxM == 16, "hot16 IU8 WMMA covers a single 16-row M tile");

// gfx1100 (RDNA3 Navi31, wave32) resource model.
inline constexpr int    kWavesPerCuGfx1100    = 32;      // 2 SIMDs/CU x <= 16 waves/SIMD
inline constexpr int    kVgprPerSimdGfx1100   = 1024;    // VGPRs per SIMD (dwords)
inline constexpr int    kVgprAllocGranGfx1100 = 8;       // VGPR allocation granularity
inline constexpr size_t kLdsPerCuGfx1100      = 65536ULL;// 64 KiB LDS per CU
inline constexpr size_t kLdsAllocGran         = 128ULL;   // LDS allocation granularity (bytes)
inline constexpr int    kMaxVgprPerThread     = 256;
inline constexpr size_t kColdW1LdsCap         = 32768ULL;// launcher rejects cnt*L*sizeof(half) > 32 KiB

// [M] Measured @ 5c32991 (llvm ELF .note msgpack, --offload-arch=gfx1100, max over instantiations).
// Used by the planner's occupancy gate and by the report; NOT used by the device code.
struct KernelResources {
    int    vgpr;
    int    sgpr;
    size_t static_lds_bytes;
    size_t dynamic_lds_bytes;
    int    vgpr_spills;
    int    sgpr_spills;
};
inline constexpr KernelResources kLegacyColdW1 = {101, 79, 24, 9216, 0, 0};
inline constexpr KernelResources kLegacyHot16W1 = {107, 65, 2240, 0, 0, 0};
inline constexpr KernelResources kLegacyColdW2 = {104, 93, 0, 6144, 0, 0};   // fast 4,096 | warm 6,144 @ FF=2048/k_grid=4
inline constexpr KernelResources kLegacyHot16W2 = {94, 74, 4096, 0, 0, 0};
// [M] Measured on the W142-D fused kernels (same census, --offload-arch=gfx1100, max over the three
// BITS_MODE instantiations). Both are <= the 128 VGPR / 4-CTA budget and spill-free.
inline constexpr KernelResources kFusedW1 = {106, 77, 2264, 9216, 0, 0};
inline constexpr KernelResources kFusedW2 = {105, 93, 4096, 6144, 0, 0};

inline constexpr size_t kHalfBytes = 2;   // sizeof(half) on the device

// ---------------------------------------------------------------------------
// (2) Occupancy model (pure arithmetic replica of the AMDGPU scheduler)
// ---------------------------------------------------------------------------
inline constexpr int align_up_int(int v, int gran) noexcept {
    return gran > 0 ? ((v + gran - 1) / gran) * gran : v;
}
inline constexpr size_t align_up_size(size_t v, size_t gran) noexcept {
    return gran > 0 ? ((v + gran - 1) / gran) * gran : v;
}

struct Occupancy {
    int waves_per_eu_vgpr;   // floor(1024 / align8(vgpr)), capped at 16
    int ctas_per_cu_vgpr;
    int ctas_per_cu_lds;
    int ctas_per_cu_wave;
    int ctas_per_cu;
    int waves_per_cu;
    int pct_occupancy;
};

[[nodiscard]] constexpr Occupancy gfx1100_occupancy(int vgpr_count, size_t lds_bytes_per_cta,
                                                    int threads_per_cta = kThreadsPerCta) noexcept {
    Occupancy o{};
    const int waves_per_cta = (threads_per_cta + 31) / 32;
    const int v_alloc = align_up_int(vgpr_count > 0 ? vgpr_count : 1, kVgprAllocGranGfx1100);
    int w_eu = kVgprPerSimdGfx1100 / v_alloc;
    if (w_eu > 16) w_eu = 16;
    o.waves_per_eu_vgpr = w_eu;
    const int waves_vgpr = w_eu * 2;
    o.ctas_per_cu_vgpr = waves_vgpr / waves_per_cta;
    if (lds_bytes_per_cta > kLdsPerCuGfx1100) {
        o.ctas_per_cu_lds = 0;
    } else {
        const size_t lds_alloc = align_up_size(lds_bytes_per_cta, kLdsAllocGran);
        o.ctas_per_cu_lds = static_cast<int>(kLdsPerCuGfx1100 / (lds_alloc == 0 ? kLdsAllocGran : lds_alloc));
    }
    o.ctas_per_cu_wave = kWavesPerCuGfx1100 / waves_per_cta;
    int c = o.ctas_per_cu_vgpr;
    if (o.ctas_per_cu_lds < c) c = o.ctas_per_cu_lds;
    if (o.ctas_per_cu_wave < c) c = o.ctas_per_cu_wave;
    o.ctas_per_cu = c;
    o.waves_per_cu = c * waves_per_cta;
    o.pct_occupancy = (o.waves_per_cu * 100 + kWavesPerCuGfx1100 / 2) / kWavesPerCuGfx1100;
    return o;
}

// ---------------------------------------------------------------------------
// (3) Launch planners (host side, pure, fail-closed)
// ---------------------------------------------------------------------------
enum class FuseFallback : int {
    None = 0,          // fused launch(es) taken
    Disabled,          // NEFON_B4_W100_FUSED_HOT_COLD = 0          -> legacy launches
    BadDims,           // n_nb / hot_y / cold_ctas <= 0             -> legacy (fail-closed)
    EmptyHotLane,      // hot lane provably empty (cnt <= 6 never)  -> legacy (hot launch returns early)
    HotLaneSkipped,    // NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS dropped the hot launch -> legacy
    ColdLaneEmpty,     // every cold W2 lane dropped                -> legacy
    LdsTooLarge,       // fused per-CTA LDS > lds_limit             -> legacy (fail-closed)
    VgprBudget,        // fused .vgpr_count > the 4-CTA budget      -> legacy (fail-closed)
    Spills,            // fused kernel reports a VGPR/SGPR spill    -> legacy (fail-closed)
    OccupancyRegression, // fused waves/CU < the dominant legacy lane -> legacy (fail-closed)
    WrongArch,         // not gfx1100 / no WMMA                     -> legacy (fail-closed)
};

[[nodiscard]] constexpr const char* fallback_name(FuseFallback r) noexcept {
    switch (r) {
        case FuseFallback::None:                return "none";
        case FuseFallback::Disabled:            return "disabled";
        case FuseFallback::BadDims:             return "bad_dims";
        case FuseFallback::EmptyHotLane:        return "empty_hot_lane";
        case FuseFallback::HotLaneSkipped:      return "hot_lane_skipped";
        case FuseFallback::ColdLaneEmpty:       return "cold_lane_empty";
        case FuseFallback::LdsTooLarge:         return "lds_too_large";
        case FuseFallback::VgprBudget:          return "vgpr_budget";
        case FuseFallback::Spills:              return "spills";
        case FuseFallback::OccupancyRegression: return "occupancy_regression";
        case FuseFallback::WrongArch:           return "wrong_arch";
    }
    return "?";
}

// The [M] resource envelope a fusion must satisfy. Defaults are the measured 5c32991 / W142-D ELF
// numbers; tests drive this struct directly to prove the gate fails closed.
struct FuseBudget {
    size_t        lds_limit;
    int           vgpr_budget;      // 128 = 4 CTAs/SM at 128 threads on gfx1100
    KernelResources fused_measured;
    KernelResources cold_legacy_measured;
    KernelResources hot_legacy_measured;
    bool          enforce_occupancy;
};

[[nodiscard]] constexpr FuseBudget w1_budget() noexcept {
    return FuseBudget{kLdsPerCuGfx1100, 128, kFusedW1, kLegacyColdW1, kLegacyHot16W1, true};
}
[[nodiscard]] constexpr FuseBudget w2_budget() noexcept {
    return FuseBudget{kLdsPerCuGfx1100, 128, kFusedW2, kLegacyColdW2, kLegacyHot16W2, true};
}

// Shared gate: identical for both pillars. Returns FuseFallback::None when the fusion is admissible.
struct GateVerdict {
    Occupancy occ_fused;
    Occupancy occ_cold_legacy;
    Occupancy occ_hot_legacy;
    int       hot_waves_delta;      // occ_fused.waves_per_cu - occ_hot_legacy.waves_per_cu (hot role only)
    bool      dominant_occupancy_ok;
    bool      zero_spills;
    FuseFallback reason;
};

[[nodiscard]] constexpr GateVerdict gate_resources(size_t fused_lds_per_cta, size_t cold_lds_bytes,
                                                   const FuseBudget& b) noexcept {
    GateVerdict v{};
    v.occ_fused = gfx1100_occupancy(b.fused_measured.vgpr, fused_lds_per_cta);
    v.occ_cold_legacy = gfx1100_occupancy(b.cold_legacy_measured.vgpr,
                                          cold_lds_bytes + b.cold_legacy_measured.static_lds_bytes);
    v.occ_hot_legacy = gfx1100_occupancy(b.hot_legacy_measured.vgpr,
                                         b.hot_legacy_measured.static_lds_bytes +
                                             b.hot_legacy_measured.dynamic_lds_bytes);
    v.hot_waves_delta = v.occ_fused.waves_per_cu - v.occ_hot_legacy.waves_per_cu;
    v.dominant_occupancy_ok = v.occ_fused.waves_per_cu >= v.occ_cold_legacy.waves_per_cu;
    v.zero_spills = b.fused_measured.vgpr_spills == 0 && b.fused_measured.sgpr_spills == 0;
    v.reason = FuseFallback::None;
    if (fused_lds_per_cta > b.lds_limit)                       v.reason = FuseFallback::LdsTooLarge;
    else if (b.fused_measured.vgpr > b.vgpr_budget)            v.reason = FuseFallback::VgprBudget;
    else if (!v.zero_spills)                                   v.reason = FuseFallback::Spills;
    else if (b.enforce_occupancy && !v.dominant_occupancy_ok)  v.reason = FuseFallback::OccupancyRegression;
    return v;
}

// --- Pillar A: cold W1 || hot16 W1 ------------------------------------------------------------
struct FusedW1Plan {
    bool   fused;
    int    cold_ctas;            // == legacy w1_ctas (gridDim.x of launch 2)
    int    hot_nb;               // == legacy g_hot_w1.x = FF >> 7
    int    hot_y;                // == legacy g_hot_w1.y = hot_w1_y
    int    hot_ctas;             // hot_nb * hot_y
    int    fused_ctas;           // cold_ctas + hot_ctas (gridDim.x of the fused launch)
    size_t cold_lds_bytes;       // legacy launch-2 dynamic LDS (extern __shared__ half s_x[])
    size_t hot_static_lds_bytes; // hot16 STAGE=1 static LDS (union ComputeSmem / s_epi = 2,240 B)
    size_t fused_lds_per_cta;    // cold_lds_bytes + hot_static_lds_bytes (static and dynamic add up)
    int    vgpr_budget;          // 4-CTA budget on gfx1100 (128 VGPR/thread)
    int    launches_saved;       // 1 when fused
    GateVerdict gate;            // [M] occupancy / spill verdict on the measured ELF
    FuseFallback reason;
};

// `hot_lane_empty` = the W130B dead-bucket verdict (M_tot <= 6 => cnt <= 6 < kHotMinM => num_hot == 0).
[[nodiscard]] constexpr FusedW1Plan solve_w1_plan(int cold_ctas, int n_nb_w1, int hot_y,
                                                  size_t cold_lds_bytes, size_t hot_static_lds_bytes,
                                                  bool enabled, bool hot_lane_skipped,
                                                  const FuseBudget& b = w1_budget()) noexcept {
    FusedW1Plan p{};
    p.cold_ctas = cold_ctas > 0 ? cold_ctas : 0;
    p.hot_nb = n_nb_w1 > 0 ? n_nb_w1 : 0;
    p.hot_y = hot_y > 0 ? hot_y : 0;
    p.hot_ctas = p.hot_nb * p.hot_y;
    p.fused_ctas = p.cold_ctas + p.hot_ctas;
    p.cold_lds_bytes = cold_lds_bytes;
    p.hot_static_lds_bytes = hot_static_lds_bytes;
    p.fused_lds_per_cta = cold_lds_bytes + hot_static_lds_bytes;
    p.vgpr_budget = b.vgpr_budget;
    p.gate = gate_resources(p.fused_lds_per_cta, cold_lds_bytes, b);
    p.fused = false;
    p.launches_saved = 0;

    FuseFallback r = FuseFallback::None;
    if (!enabled)                                   r = FuseFallback::Disabled;
    else if (p.cold_ctas <= 0 || p.hot_nb <= 0)     r = FuseFallback::BadDims;
    else if (hot_lane_skipped)                      r = FuseFallback::HotLaneSkipped;
    else if (p.hot_y <= 0 || p.hot_ctas <= 0)       r = FuseFallback::EmptyHotLane;
    else                                            r = p.gate.reason;
    p.reason = r;
    if (r == FuseFallback::None) {
        p.fused = true;
        p.launches_saved = 1;
    }
    return p;
}

// --- Pillar B: cold W2 (fast + warm) || hot16 W2 ----------------------------------------------
struct FusedW2Plan {
    bool   fused;
    int    grid_x;             // == legacy blockIdx.x dimension = L >> 7
    int    fast_ctas;          // == legacy w2_y_u12 (0 when the W130B dead buckets dropped it)
    int    warm_ctas;          // == legacy w2_y_36  (0 when the W130B dead buckets dropped it)
    int    hot_y;              // == legacy g_hot_w2.y = hot_w2_y
    int    cold_ctas_y;        // fast_ctas + warm_ctas  (legacy cold CTAs live in one or two launches)
    int    fused_ctas_y;       // cold_ctas_y + hot_y   (gridDim.y of the fused launch)
    size_t cold_lds_bytes;     // dynamic LDS of the cold role = max(fast, warm)
    size_t hot_static_lds_bytes; // hot16 STAGE=2 static LDS (union / s_acc[8][128] = 4,096 B)
    size_t fused_lds_per_cta;  // cold_lds_bytes + hot_static_lds_bytes
    int    legacy_launches;    // 3 when both cold lanes + hot run separately, 2/1 when lanes are dropped
    int    launches_saved;
    GateVerdict gate;          // [M] occupancy / spill verdict on the measured ELF
    FuseFallback reason;
};

// `hot_lane_skipped`   = W130B dead buckets dropped the hot16 W2 launch (M_tot <= 6).
// `fast_lane_skipped`  = W130B dead buckets dropped the cold fast lane (M_tot <= 1) -- never fused.
// `warm_lane_skipped`  = W130B dead buckets dropped the cold warm lane (M_tot <= 2).
[[nodiscard]] constexpr FusedW2Plan solve_w2_plan(int n_nb_w2, int fast_ctas, int warm_ctas, int hot_y,
                                                  size_t fast_lds_bytes, size_t warm_lds_bytes,
                                                  size_t hot_static_lds_bytes,
                                                  bool enabled, bool hot_lane_skipped,
                                                  bool fast_lane_skipped, bool warm_lane_skipped,
                                                  bool cold_lanes_already_fused = false,
                                                  const FuseBudget& b = w2_budget()) noexcept {
    FusedW2Plan p{};
    p.grid_x = n_nb_w2 > 0 ? n_nb_w2 : 0;
    // A lane dropped by NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS is not launched at all, so it must not
    // widen the fused grid either.
    p.fast_ctas = (!fast_lane_skipped && fast_ctas > 0) ? fast_ctas : 0;
    p.warm_ctas = (!warm_lane_skipped && warm_ctas > 0) ? warm_ctas : 0;
    p.hot_y = (!hot_lane_skipped && hot_y > 0) ? hot_y : 0;
    p.cold_ctas_y = p.fast_ctas + p.warm_ctas;
    p.fused_ctas_y = p.cold_ctas_y + p.hot_y;
    // Every CTA of ONE launch gets the same dynamic group segment, so the cold role costs
    // max(fast, warm) -- except when one of the two lanes is dropped, where the surviving lane's slab
    // is enough (never pay 12 KiB LDS on an all-fast grid).
    if (p.fast_ctas > 0 && p.warm_ctas > 0) {
        p.cold_lds_bytes = fast_lds_bytes > warm_lds_bytes ? fast_lds_bytes : warm_lds_bytes;
    } else if (p.warm_ctas > 0) {
        p.cold_lds_bytes = warm_lds_bytes;
    } else {
        p.cold_lds_bytes = fast_lds_bytes;
    }
    p.hot_static_lds_bytes = hot_static_lds_bytes;
    p.fused_lds_per_cta = p.cold_lds_bytes + hot_static_lds_bytes;
    p.gate = gate_resources(p.fused_lds_per_cta, p.cold_lds_bytes, b);
    p.fused = false;
    p.legacy_launches = 0;
    p.launches_saved = 0;

    // Legacy launch count for this stage: one per surviving cold lane + the hot launch. With
    // NEFON_B4_W100_FUSED_W2_LANES=1 the two cold lanes are ALREADY one launch, so only one more can
    // be saved there.
    int legacy_cold = 0;
    if (p.fast_ctas > 0) ++legacy_cold;
    if (p.warm_ctas > 0) ++legacy_cold;
    if (cold_lanes_already_fused && legacy_cold > 1) legacy_cold = 1;
    int legacy = legacy_cold;
    if (p.hot_y > 0) ++legacy;
    p.legacy_launches = legacy;

    FuseFallback r = FuseFallback::None;
    if (!enabled)                                   r = FuseFallback::Disabled;
    else if (p.grid_x <= 0)                         r = FuseFallback::BadDims;
    else if (hot_lane_skipped)                      r = FuseFallback::HotLaneSkipped;
    else if (p.hot_y <= 0)                          r = FuseFallback::EmptyHotLane;
    else if (p.cold_ctas_y <= 0)                    r = FuseFallback::ColdLaneEmpty;
    else                                            r = p.gate.reason;
    p.reason = r;
    if (r == FuseFallback::None) {
        p.fused = true;
        p.launches_saved = legacy > 1 ? legacy - 1 : 0;
    }
    return p;
}

// ---------------------------------------------------------------------------
// (4) CTA -> role mapping. Identical work items => 0-ULP.
// ---------------------------------------------------------------------------
enum class W1Lane : int { None = -1, Cold = 0, Hot = 1 };

struct W1CtaMap {
    W1Lane lane;
    int    tile0;      // Cold: == legacy blockIdx.x of w100_cold_w1_pipe_2n_kernel
    int    tile_step;  // Cold: == legacy gridDim.x
    int    nb;         // Hot:  == legacy blockIdx.x of w100_moe_hot16_iu8_wmma_kernel<1>
    int    y_idx;      // Hot:  == legacy blockIdx.y
    int    step_y;     // Hot:  == legacy gridDim.y
};

// Fused 1-D grid: x < cold_ctas -> verbatim cold W1 body, else hot16 STAGE=1 body.
[[nodiscard]] constexpr W1CtaMap map_fused_w1_cta(int block_idx_x, int cold_ctas, int hot_nb,
                                                 int hot_y) noexcept {
    if (block_idx_x < 0) return W1CtaMap{W1Lane::None, 0, 0, 0, 0, 0};
    if (block_idx_x < cold_ctas) {
        return W1CtaMap{W1Lane::Cold, block_idx_x, cold_ctas, 0, 0, 0};
    }
    const int j = block_idx_x - cold_ctas;
    if (hot_nb <= 0 || hot_y <= 0 || j >= hot_nb * hot_y) return W1CtaMap{W1Lane::None, 0, 0, 0, 0, 0};
    return W1CtaMap{W1Lane::Hot, 0, 0, j % hot_nb, j / hot_nb, hot_y};
}

// Legacy reference: launch 2 (cold W1, 1-D) / launch 3 (hot16 W1, 2-D).
[[nodiscard]] constexpr W1CtaMap map_legacy_w1_cta(W1Lane lane, int block_idx_x, int block_idx_y,
                                                   int cold_ctas, int hot_y) noexcept {
    if (lane == W1Lane::Cold && block_idx_x >= 0 && block_idx_x < cold_ctas) {
        return W1CtaMap{W1Lane::Cold, block_idx_x, cold_ctas, 0, 0, 0};
    }
    if (lane == W1Lane::Hot && block_idx_x >= 0 && block_idx_y >= 0 && block_idx_y < hot_y) {
        return W1CtaMap{W1Lane::Hot, 0, 0, block_idx_x, block_idx_y, hot_y};
    }
    return W1CtaMap{W1Lane::None, 0, 0, 0, 0, 0};
}

enum class W2Lane : int { None = -1, Fast = 0, Warm = 1, Hot16 = 2 };

struct W2CtaMap {
    W2Lane lane;
    int    nb;         // == blockIdx.x in every role
    int    y_idx;      // role-local y (0 .. role_ctas-1)
    int    step_uk;    // == the role's legacy gridDim.y
    int    slice_begin;// cold: 0 | num_cold_u12 ; hot: unused
    int    slice_mode; // 0 = fast (MAX_C 2), 1 = warm (MAX_C 6), -1 = hot16
    int    max_c;      // 2 | 6 | kHotMaxM
};

// Fused 2-D grid: gridDim = (n_nb_w2, fast_ctas + warm_ctas + hot_y), blockIdx.x == nb in all roles.
[[nodiscard]] constexpr W2CtaMap map_fused_w2_cta(int block_idx_x, int block_idx_y, int fast_ctas,
                                                  int warm_ctas, int hot_y,
                                                  int num_cold_u12) noexcept {
    const int total_y = fast_ctas + warm_ctas + hot_y;
    if (block_idx_x < 0 || block_idx_y < 0 || block_idx_y >= total_y || fast_ctas < 0 || warm_ctas < 0 ||
        hot_y < 0) {
        return W2CtaMap{W2Lane::None, 0, 0, 0, 0, 0, 0};
    }
    if (block_idx_y < fast_ctas) {
        return W2CtaMap{W2Lane::Fast, block_idx_x, block_idx_y, fast_ctas, 0, 0, kColdFastMaxM};
    }
    if (block_idx_y < fast_ctas + warm_ctas) {
        return W2CtaMap{W2Lane::Warm, block_idx_x, block_idx_y - fast_ctas, warm_ctas, num_cold_u12, 1,
                        kColdMaxM};
    }
    return W2CtaMap{W2Lane::Hot16, block_idx_x, block_idx_y - fast_ctas - warm_ctas, hot_y, 0, -1, kHotMaxM};
}

// Legacy reference: launch 4a (fast) / 4b (warm) / 5 (hot16) as three separate 2-D grids.
[[nodiscard]] constexpr W2CtaMap map_legacy_w2_cta(W2Lane lane, int block_idx_x, int block_idx_y,
                                                   int fast_ctas, int warm_ctas, int hot_y,
                                                   int num_cold_u12) noexcept {
    if (lane == W2Lane::Fast && block_idx_x >= 0 && block_idx_y >= 0 && block_idx_y < fast_ctas) {
        return W2CtaMap{W2Lane::Fast, block_idx_x, block_idx_y, fast_ctas, 0, 0, kColdFastMaxM};
    }
    if (lane == W2Lane::Warm && block_idx_x >= 0 && block_idx_y >= 0 && block_idx_y < warm_ctas) {
        return W2CtaMap{W2Lane::Warm, block_idx_x, block_idx_y, warm_ctas, num_cold_u12, 1, kColdMaxM};
    }
    if (lane == W2Lane::Hot16 && block_idx_x >= 0 && block_idx_y >= 0 && block_idx_y < hot_y) {
        return W2CtaMap{W2Lane::Hot16, block_idx_x, block_idx_y, hot_y, 0, -1, kHotMaxM};
    }
    return W2CtaMap{W2Lane::None, 0, 0, 0, 0, 0, 0};
}

// ---------------------------------------------------------------------------
// (5) Work-item enumeration (the exact per-CTA iteration of every role)
// ---------------------------------------------------------------------------
struct W1Work {      // one visited (cold tile | hot uk)
    W1Lane lane;
    int    id;       // cold: tile = u_raw * n_nb + nb ; hot: uk == hot group index
    int    nb;       // cold: tile % n_nb         ; hot: not used (blockIdx.x of the hot launch)
};

inline int cold_w1_total_tiles(int num_cold, int n_nb_w1) noexcept {
    return num_cold > 0 && n_nb_w1 > 0 ? num_cold * n_nb_w1 : 0;
}

// Cold W1: `for (tile = tile0; tile < num_cold * n_nb; tile += tile_step)`.
inline int enumerate_cold_w1(const W1CtaMap& m, int num_cold, int n_nb_w1, W1Work* out, int cap) noexcept {
    if (m.lane != W1Lane::Cold || out == nullptr || cap < 0 || m.tile_step <= 0) return 0;
    const int total = cold_w1_total_tiles(num_cold, n_nb_w1);
    int n = 0;
    for (int tile = m.tile0; tile < total; tile += m.tile_step) {
        if (n < cap) out[n] = W1Work{W1Lane::Cold, tile, n_nb_w1 > 0 ? tile % n_nb_w1 : 0};
        ++n;
    }
    return n;
}

// Hot16 STAGE==1: k_grid_eff == 1, so every hot group is one work item (`uk == h`).
// `for (uk = y_idx; uk < num_hot; uk += step_y)`.
inline int enumerate_hot_w1(const W1CtaMap& m, int num_hot, int* out, int cap) noexcept {
    if (m.lane != W1Lane::Hot || out == nullptr || cap < 0 || num_hot <= 0 || m.step_y <= 0) return 0;
    int n = 0;
    for (int uk = m.y_idx; uk < num_hot; uk += m.step_y) {
        if (n < cap) out[n] = uk;
        ++n;
    }
    return n;
}

// Hot16 STAGE==2: `for (uk = y_idx; uk < num_hot * k_grid_eff; uk += step_uk)` with
//   kp = uk % k_grid_eff ; h = uk / k_grid_eff.  Encoded exactly like the cold lanes below.
inline int hot_w2_total_uk(int num_hot, int k_grid) noexcept {
    if (num_hot <= 0) return 0;
    return num_hot * (k_grid > 0 ? k_grid : 1);
}

inline int enumerate_hot_w2(const W2CtaMap& m, int num_hot, int k_grid, int* out, int cap) noexcept {
    if (m.lane != W2Lane::Hot16 || out == nullptr || cap < 0 || m.step_uk <= 0) return 0;
    const int kg = k_grid > 0 ? k_grid : 1;
    const int total_uk = hot_w2_total_uk(num_hot, kg);
    int n = 0;
    for (int uk = m.y_idx; uk < total_uk; uk += m.step_uk) {
        const int kp = uk % kg;
        const int h = uk / kg;
        if (n < cap) out[n] = (kp << 20) | (h & 0xFFFFF);
        ++n;
    }
    return n;
}

// Cold W2: `for (uk = y_idx; uk < my_n * k_grid; uk += step_uk)` with
//   my_n   = slice_mode == 0 ? num_cold_u12 : max(0, num_cold - num_cold_u12)
//   kp     = uk % k_grid ;  u_raw = slice_begin + uk / k_grid.
inline int cold_w2_my_n(int slice_mode, int num_cold, int num_cold_u12) noexcept {
    if (slice_mode == 0) return num_cold_u12 > 0 ? num_cold_u12 : 0;
    const int rest = num_cold - num_cold_u12;
    return rest > 0 ? rest : 0;
}

// Encoded work id: kp << 20 | u_raw, so legacy/fused comparisons are order-insensitive and exact.
inline int enumerate_cold_w2(const W2CtaMap& m, int num_cold, int num_cold_u12, int k_grid,
                            int* out, int cap) noexcept {
    if (m.lane == W2Lane::None || out == nullptr || cap < 0 || m.step_uk <= 0) return 0;
    if (m.lane == W2Lane::Hot16) return 0;
    const int my_n = cold_w2_my_n(m.slice_mode, num_cold, num_cold_u12);
    if (my_n <= 0 || k_grid <= 0) return 0;
    const int total_uk = my_n * k_grid;
    int n = 0;
    for (int uk = m.y_idx; uk < total_uk; uk += m.step_uk) {
        const int kp = uk % k_grid;
        const int u_raw = m.slice_begin + uk / k_grid;
        if (n < cap) out[n] = (kp << 20) | (u_raw & 0xFFFFF);
        ++n;
    }
    return n;
}

// ---------------------------------------------------------------------------
// (6) Arrival protocol model (nc_exl3_splitk_arrive_last_n, ACQ_REL fetch_add, overflow-proof guard)
// ---------------------------------------------------------------------------
struct ArrivalResult {
    unsigned int old;
    int          is_last;
};

inline ArrivalResult arrive_last_n(uint32_t* done_slot, int total_arrivals, int n_arr) noexcept {
    if (done_slot == nullptr || n_arr <= 0 || total_arrivals <= 0) return ArrivalResult{0u, 0};
    int is_last = 1;
    unsigned int old = 0u;
    if (total_arrivals > n_arr) {
        const unsigned int n_u = static_cast<unsigned int>(n_arr);
        const unsigned int t_u = static_cast<unsigned int>(total_arrivals);
        old = *done_slot;
        *done_slot = old + n_u;
        is_last = (static_cast<unsigned int>(old - (t_u - n_u)) < n_u) ? 1 : 0;
    }
    if (is_last) *done_slot = 0u;
    return ArrivalResult{old, is_last};
}

// ---------------------------------------------------------------------------
// (7) Launch accounting (telemetry model + guard tests)
// ---------------------------------------------------------------------------
// Legacy launches per MoE layer for one hybrid-MoE call, and what the fused path replaces them with.
struct LaunchCount {
    int grouper;     // always 1 (block 0 produces the plan consumed by the NEXT launch)
    int w1;          // 2 (cold + hot) -> 1 when Pillar A is fused
    int w2;          // 1..3 (fast/warm cold + hot) -> 1 when Pillar B is fused
};

[[nodiscard]] constexpr int total_launches(int grouper, int w1, int w2) noexcept {
    return grouper + w1 + w2;
}

[[nodiscard]] constexpr int launches_saved_per_layer(const FusedW1Plan& a, const FusedW2Plan& b) noexcept {
    return (a.fused ? 1 : 0) + (b.fused ? b.launches_saved : 0);
}

// ---------------------------------------------------------------------------
// (8) Host grid arithmetic of dispatch_w100_impl, mirrored verbatim so tests can pin the production
//     numbers (B=4 / M=12 / K=10 / L=768 / FF=2048 / k_grid=4 / 96 CUs => 768 + 384 cold-W2 CTAs).
//     Pure arithmetic: no allocation, no device query.
// ---------------------------------------------------------------------------
struct LayerGrids {
    int    total_pairs;
    int    n_nb_w1;      // FF >> 7
    int    n_nb_w2;      // L  >> 7
    int    w1_ctas;      // clamp(total_pairs * n_nb_w1, 1, max(192, persist*2))
    int    hot_w1_y;     // clamp(total_pairs / kHotMinM + 1, 1, kMaxHotGroups)
    int    w2_y_u12;
    int    w2_y_36;
    int    hot_w2_y;
    size_t w1_smem;      // max(kColdMaxM * L * 2, kColdMaxM * 128 * 4)
    size_t w2_u12_smem;
    size_t w2_36_smem;
};

[[nodiscard]] constexpr int clampi(int v, int lo, int hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}
[[nodiscard]] constexpr int maxi(int a, int b) noexcept { return a > b ? a : b; }
[[nodiscard]] constexpr size_t maxz(size_t a, size_t b) noexcept { return a > b ? a : b; }

[[nodiscard]] constexpr LayerGrids solve_grids(int M, int K, int L, int FF, int k_grid,
                                               int persist_target_ctas) noexcept {
    LayerGrids g{};
    g.total_pairs = M * K;
    g.n_nb_w1 = FF >> 7;
    g.n_nb_w2 = L >> 7;
    const int n_nb_w2_safe = g.n_nb_w2 > 0 ? g.n_nb_w2 : 1;
    g.w1_smem = maxz(static_cast<size_t>(kColdMaxM) * static_cast<size_t>(L) * kHalfBytes,
                     static_cast<size_t>(kColdMaxM) * 128ULL * sizeof(float));
    g.w1_ctas = clampi(g.total_pairs * g.n_nb_w1, 1, maxi(192, persist_target_ctas * 2));
    g.hot_w1_y = clampi(g.total_pairs / kHotMinM + 1, 1, kMaxHotGroups);
    const int kt_per_w2 = ((FF >> 4) + k_grid - 1) / k_grid;
    g.w2_u12_smem = maxz(4096ULL, static_cast<size_t>(kColdFastMaxM) * static_cast<size_t>(kt_per_w2) *
                                     16ULL * kHalfBytes);
    g.w2_36_smem = maxz(4096ULL, static_cast<size_t>(kColdMaxM) * static_cast<size_t>(kt_per_w2) *
                                    16ULL * kHalfBytes);
    g.w2_y_u12 = clampi(g.total_pairs * k_grid, 1,
                        maxi(16, (persist_target_ctas * 2) / n_nb_w2_safe));
    g.w2_y_36 = clampi((g.total_pairs / 3 + 1) * k_grid, 1,
                       maxi(8, persist_target_ctas / n_nb_w2_safe));
    g.hot_w2_y = clampi((g.total_pairs / kHotMinM + 1) * k_grid, 1, kMaxHotGroups * 4);
    return g;
}

// ---------------------------------------------------------------------------
// (8) Telemetry (host side, relaxed atomics; counted at DISPATCH time)
// ---------------------------------------------------------------------------
inline std::atomic<uint64_t>& w142d_fused_w1_calls() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w142d_fused_w2_calls() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w142d_launches_saved() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w142d_fallbacks() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline uint64_t w142d_fused_w1_calls_snapshot() noexcept { return w142d_fused_w1_calls().load(std::memory_order_relaxed); }
inline uint64_t w142d_fused_w2_calls_snapshot() noexcept { return w142d_fused_w2_calls().load(std::memory_order_relaxed); }
inline uint64_t w142d_launches_saved_snapshot() noexcept { return w142d_launches_saved().load(std::memory_order_relaxed); }
inline uint64_t w142d_fallbacks_snapshot() noexcept { return w142d_fallbacks().load(std::memory_order_relaxed); }
inline void w142d_telemetry_reset() noexcept {
    w142d_fused_w1_calls().store(0, std::memory_order_relaxed);
    w142d_fused_w2_calls().store(0, std::memory_order_relaxed);
    w142d_launches_saved().store(0, std::memory_order_relaxed);
    w142d_fallbacks().store(0, std::memory_order_relaxed);
}

} // namespace w142d
} // namespace nemochonk
} // namespace hf
