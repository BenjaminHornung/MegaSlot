#pragma once

// ============================================================================
// Wave-143-B (W143-B): W100 B=4 hybrid MoE -- PERSISTENT SINGLE-KERNEL MEGA-MoE.
//
// Default OFF: NEFON_B4_W100_PERSISTENT_MEGA_MOE="0" => 100 % bit-identical dispatch of the
// previous wave (NEFON_B4_W100_FUSED_HOT_COLD=1 gives 3 launches/MoE layer, else 6).
//
// With the flag ON, one MoE layer becomes ONE (or TWO) kernel launches:
//
//   variant GrouperW1W2 (3 phases, 1 launch/layer):  grouper -> grid barrier -> W1 -> grid barrier -> W2
//   variant W1W2        (2 phases, 2 launches/layer): legacy grouper launch, then W1 -> grid barrier -> W2
//
// Both variants keep ONE grid whose CTA count is provably <= the gfx1100 co-resident capacity, so the
// device-side release/acquire barrier can never deadlock (section 3 is the proof, section 5 the model).
//
// 84 -> 28 launches and 84 -> 28 graph barriers per decode step @ 28 MoE layers with variant
// GrouperW1W2 (84 -> 56 with variant W1W2). 0 B extra persistent VRAM: the 8-byte barrier state lives
// in the provably dead tail of the ALREADY ALLOCATED d_done_counters slab (EXL3_W2_DONE_STRIDE == 32
// uint32 per nb, of which only word 0 is ever touched -> words 16/17 of the last nb's 128 B line are
// dead bytes, zeroed once at pool init and NEVER host-reset => HIP-graph replay safe by construction).
//
// -- Why 0-ULP -----------------------------------------------------------------------------------
// Every phase calls the SAME `__forceinline__` device body the previous wave called, on the SAME work
// item set: the cold W1 pipe body (tile_begin/tile_step), the hot16 IU8-V_WMMA body (nb/y_idx/step_y)
// and the cold W2 lane body (slice_mode/y_idx/step_uk) are already parameterised by wave-142-D. A
// persistent CTA only re-stride those loops (stride = number of resident CTAs instead of gridDim);
// the union of visited (u_raw, nb, uk, kp) work items over the grid is IDENTICAL, so every d_partials
// float is computed once, by the same instruction sequence, in the same ascending-k order, and the
// fused last-CTA reduce reads them in a fixed arrival-order-independent order.
//
// -- HONEST BOUNDARY ----------------------------------------------------------------------------
// [C]/[SIM] co-residency is proven here from the compiled ELF's exact (vgpr, sgpr, lds, private_seg)
// plus the gfx1100 resource model. [M] the ELF numbers below are measured from the .cu.o of THIS
// wave (see w143_b_persistent_mega_moe.md); [GPU] numbers (barrier latency, L2/MALL warm-start gain,
// end-to-end tokens/s) are NOT RUN in this wave -- there is no GPU in the verification environment.
// The barrier is load-bearing for correctness (d_partials is aliased with the phase-0/1 x_rot buffer,
// exactly as the legacy kernel boundary already relies on), which is why the proof is spelled out and
// why a bounded-spin fail-safe exists: a mis-modelled occupancy degrades to wrong numbers, never to a
// hang.
//
// Pure C++20 header: no HIP/CUDA includes, no <regex>, no allocation, host-testable under
// ASan+UBSan + -Wall -Wextra -Werror -Wpedantic.
// ============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w143b {

// ---------------------------------------------------------------------------
// (1) Contract constants (mirrors of nemochonk_w100_b4_hybrid_moe.cuh and the W140-B/W142-D bodies,
//     tied back by static_assert in nemochonk_w100_b4_hybrid_moe.cu).
// ---------------------------------------------------------------------------
inline constexpr int    kColdMaxM       = 6;      // Bucket A: 1 <= cnt <= 6
inline constexpr int    kColdFastMaxM   = 2;      // Bucket A fast lane (MAX_C = 2)
inline constexpr int    kHotMinM        = 7;      // Bucket B: 7 <= cnt <= 16
inline constexpr int    kHotMaxM        = 16;     // one 16x16x16 IU8 WMMA M-tile
inline constexpr int    kMaxHotGroups   = 64;     // kW100MaxHotGroups
inline constexpr int    kGrpMaxPairs    = 272;    // EXL3_GRP_MAX_PAIRS
inline constexpr int    kThreadsPerCta  = 128;    // every W100 heavy kernel
inline constexpr int    kWavesPerCta    = kThreadsPerCta / 32;   // 4 waves @ wave32

static_assert(kColdMaxM + 1 == kHotMinM, "Bucket A and Bucket B must partition [1..16] cleanly");
static_assert(kWavesPerCta == 4, "the 4-wave CTA is the unit of the occupancy model");

// d_done_counters slab geometry (nemochonk_moe_pool_internal.cuh: EXL3_W2_DONE_STRIDE).
inline constexpr int    kDoneCounterStride = 32;         // uint32 words per nb (128 B, zero false sharing)
inline constexpr int    kDoneCounterLiveWord = 0;        // the ONLY word the arrival protocol touches
// Barrier home: words 16/17 of the LAST nb's 128 B line. Byte offset 64/68 => the second 64 B L2
// sector of that line, so the barrier shares no sector with ANY live arrival counter.
inline constexpr int    kBarrierArrivalsWord = 16;
inline constexpr int    kBarrierGenerationWord = 17;
inline constexpr int    kBarrierWordsPerSlot = 18;       // <= kDoneCounterStride

static_assert(kBarrierArrivalsWord > kDoneCounterLiveWord, "barrier must not shadow the live counter");
static_assert(kBarrierGenerationWord == kBarrierArrivalsWord + 1, "barrier words must be adjacent");
static_assert(kBarrierWordsPerSlot <= kDoneCounterStride, "barrier words must fit inside one nb slot");
static_assert((kBarrierArrivalsWord * 4) >= 64, "barrier must start in the 2nd 64 B L2 sector");

// Bounded-spin fail-safe: worst-case legitimate barrier wait is the slowest-CTA lag (tens of us,
// i.e. ~1e4 spin iterations of an L2-scoped atomic load). 2^20 iterations (~77 ms @ 1.7 GHz) is
// >= 100x that margin and still bounds a mis-modelled launch to a finite stall instead of a hang.
inline constexpr uint32_t kSpinBoundIterations = 1u << 20;

// ---------------------------------------------------------------------------
// (2) gfx1100 (RDNA3 Navi31, wave32) resource model.
//
//   * 96 CUs, 2 SIMD32 per CU, <= 16 waves per SIMD (32 waves per CU).
//   * 16,384 VGPR dwords (64 KiB) per SIMD; a wave32 pins 32 dwords per VGPR/thread, so
//         waves_per_simd = min(16, floor(16,384 / (32 * align8(vgpr)))) = min(16, floor(512 / align8(vgpr)))
//     which reproduces the published RDNA occupancy table (32 -> 16, 40 -> 12, 48 -> 10, 64 -> 8,
//     80 -> 6, 96 -> 5, 128 -> 4, 168 -> 3, 256 -> 2).
//   * 64 KiB LDS per CU, 128 B allocation granularity, static + dynamic LDS both count per CTA.
//
// NOTE (honest correction): nemochonk_w142_d_w100_moe_fusion.hpp models the VGPR axis as
// "1024 dwords per SIMD", i.e. 4x too many waves per SIMD, which is why it reports 16 waves/CU for a
// ~106 VGPR kernel. The physically correct value is 8 waves/CU == 2 CTAs/CU at 128 threads, and that
// is the number this header's co-residency proof uses. The 4 CTAs/CU (384 resident CTAs) figure only
// exists at <= 64 VGPR/thread, which no W100 kernel reaches -- so W143-B's persistent grid is capped
// at 2 CTAs/CU (192 CTAs), not 4 CTAs/CU.
// ---------------------------------------------------------------------------
inline constexpr int    kCusGfx1100        = 96;
inline constexpr int    kSimdsPerCu        = 2;
inline constexpr int    kMaxWavesPerSimd   = 16;
inline constexpr int    kMaxWavesPerCu     = kSimdsPerCu * kMaxWavesPerSimd;   // 32
inline constexpr int    kVgprDwordsPerSimd = 16384;                            // 64 KiB / SIMD
inline constexpr int    kVgprDwordsPerWave = 32;                               // 32 lanes
inline constexpr int    kVgprAllocGranule  = 8;
inline constexpr int    kMaxVgprPerThread  = 256;
inline constexpr size_t kLdsPerCu          = 65536ULL;
inline constexpr size_t kLdsAllocGranule   = 128ULL;

inline constexpr int align_up_int(int v, int gran) noexcept {
    return gran > 0 ? ((v + gran - 1) / gran) * gran : v;
}
inline constexpr size_t align_up_size(size_t v, size_t gran) noexcept {
    return gran > 0 ? ((v + gran - 1) / gran) * gran : v;
}

// [M] Per-kernel resources as reported by the gfx1100 ELF of THIS wave
// (llvm-readobj --notes: .vgpr_count / .sgpr_count / .sgpr_spill_count / .vgpr_spill_count /
//  .group_segment_fixed_size / .private_segment_fixed_size; dynamic LDS = the launch parameter).
struct KernelResources {
    int    vgpr;
    int    sgpr;
    size_t static_lds;
    size_t dynamic_lds;
    int    vgpr_spills;
    int    sgpr_spills;
    size_t private_seg;
};

inline constexpr KernelResources kResGrouperSerial   = {39, 22, 3264, 0, 0, 0, 0};   // 32 threads
inline constexpr KernelResources kResGrouperParallel = {14, 44, 9540, 0, 0, 0, 0};   // 32 threads
inline constexpr KernelResources kResColdW1Legacy    = {101, 82, 24, 9216, 0, 0, 0};
inline constexpr KernelResources kResHot16W1Legacy   = {107, 65, 2240, 0, 0, 0, 0};
inline constexpr KernelResources kResColdW2Legacy    = {104, 93, 0, 6144, 0, 0, 0};
inline constexpr KernelResources kResHot16W2Legacy   = {94, 74, 4096, 0, 0, 0, 0};
inline constexpr KernelResources kResW142dFusedW1    = {106, 81, 2264, 9216, 0, 0, 0};
inline constexpr KernelResources kResW142dFusedW2    = {105, 97, 4096, 6144, 0, 0, 0};
// [M] The two W143-B persistent kernels, per BITS_MODE instantiation, measured from the patched
// gfx1100 ELF (llvm-readobj --notes of nemochonk_w100_b4_hybrid_moe.cu.o, production flags).
// `dynamic_lds` is the launch-time slab (max of the cold-W1 / cold-W2 / hot16 slabs = 9,216 B at
// L=768, FF=2048); static LDS is what the ELF reports:
//   W1W2  : 2,264 (hot16 W1 union) + 4,096 (hot16 W2 union) + 24 (cold W1 s_xsum) = 6,368 B
//   Full  : + 9,540 (parallel grouper scratch) + 3,260 (serial grouper scratch)     = 19,168 B
// (both grouper scratch sets are allocated even though only one branch runs: AMDGCN has one static
//  group segment per CTA). BITS_MODE 215 inlines both trellis paths and costs 9 more VGPR and 2 SGPR
// spill/reload ops, so the planner refuses it and the layer stays on the legacy launches.
struct MeasuredModes {
    KernelResources mode2;
    KernelResources mode15;
    KernelResources mode215;
};
inline constexpr MeasuredModes kResPersistentW1W2Modes = {
    {112, 102, 6368, 9216, 0, 0, 0},
    {112, 104, 6368, 9216, 0, 0, 0},
    {121, 107, 6368, 9216, 0, 2, 0},
};
inline constexpr MeasuredModes kResPersistentFullModes = {
    {112, 107, 19168, 9216, 0, 0, 0},
    {112, 107, 19168, 9216, 0, 0, 0},
    {121, 107, 19168, 9216, 0, 2, 0},
};
// Worst case across modes (used as the conservative default and by the CPU test).
inline constexpr KernelResources kResPersistentW1W2 = {112, 102, 6368, 9216, 0, 0, 0};
inline constexpr KernelResources kResPersistentFull = {112, 107, 19168, 9216, 0, 0, 0};

// Resources of the instantiation the launcher is about to run (w1_mode == w2_mode == mode).
[[nodiscard]] constexpr KernelResources select_mode_resources(const MeasuredModes& m,
                                                              int bits_mode) noexcept {
    return bits_mode == 2 ? m.mode2 : (bits_mode == 15 ? m.mode15 : m.mode215);
}

// ---------------------------------------------------------------------------
// (3) Co-residency model: how many of these CTAs can the 96 CUs hold SIMULTANEOUSLY.
// ---------------------------------------------------------------------------
struct Occupancy {
    int waves_per_simd_vgpr;   // min(16, floor(512 / align8(vgpr)))
    int waves_per_cu_vgpr;     // 2 * waves_per_simd_vgpr
    int ctas_per_cu_vgpr;      // waves_per_cu_vgpr / kWavesPerCta
    int ctas_per_cu_lds;       // 64 KiB / align128(static + dynamic)
    int ctas_per_cu_wave;      // 32 / kWavesPerCta
    int ctas_per_cu;           // min of the three
    int waves_per_cu;
    int pct_occupancy;
};

[[nodiscard]] constexpr Occupancy gfx1100_occupancy(const KernelResources& r,
                                                    int threads_per_cta = kThreadsPerCta) noexcept {
    Occupancy o{};
    const int waves_per_cta = (threads_per_cta + 31) / 32;
    const int vgpr = r.vgpr > 0 ? r.vgpr : 1;
    const int v_alloc = align_up_int(vgpr, kVgprAllocGranule);
    const int dwords_per_wave = kVgprDwordsPerWave * v_alloc;
    int waves_per_simd = kVgprDwordsPerSimd / dwords_per_wave;
    if (waves_per_simd > kMaxWavesPerSimd) waves_per_simd = kMaxWavesPerSimd;
    o.waves_per_simd_vgpr = waves_per_simd;
    o.waves_per_cu_vgpr = waves_per_simd * kSimdsPerCu;
    o.ctas_per_cu_vgpr = waves_per_cta > 0 ? o.waves_per_cu_vgpr / waves_per_cta : 0;
    const size_t lds_total = r.static_lds + r.dynamic_lds;
    if (lds_total > kLdsPerCu) {
        o.ctas_per_cu_lds = 0;
    } else {
        const size_t lds_alloc = align_up_size(lds_total, kLdsAllocGranule);
        o.ctas_per_cu_lds = static_cast<int>(kLdsPerCu / (lds_alloc == 0 ? kLdsAllocGranule : lds_alloc));
    }
    o.ctas_per_cu_wave = waves_per_cta > 0 ? kMaxWavesPerCu / waves_per_cta : 0;
    int c = o.ctas_per_cu_vgpr;
    if (o.ctas_per_cu_lds < c) c = o.ctas_per_cu_lds;
    if (o.ctas_per_cu_wave < c) c = o.ctas_per_cu_wave;
    o.ctas_per_cu = c;
    o.waves_per_cu = c * waves_per_cta;
    o.pct_occupancy = (o.waves_per_cu * 100 + kMaxWavesPerCu / 2) / kMaxWavesPerCu;
    return o;
}

// Maximum number of CTAs of this kernel that are guaranteed resident on the whole GPU.
[[nodiscard]] constexpr int gfx1100_resident_ctas(const KernelResources& r,
                                                  int threads_per_cta = kThreadsPerCta) noexcept {
    const Occupancy o = gfx1100_occupancy(r, threads_per_cta);
    return o.ctas_per_cu * kCusGfx1100;
}

// ---------------------------------------------------------------------------
// (4) Launch planner (host side, pure, fail-closed).
// ---------------------------------------------------------------------------
enum class PersistentVariant : int {
    None = -1,
    W1W2 = 0,          // grouper launch (legacy) + ONE persistent W1->barrier->W2 launch
    GrouperW1W2 = 1,   // ONE persistent launch: grouper->barrier->W1->barrier->W2
};

[[nodiscard]] constexpr const char* variant_name(PersistentVariant v) noexcept {
    switch (v) {
        case PersistentVariant::None:        return "none";
        case PersistentVariant::W1W2:        return "w1w2";
        case PersistentVariant::GrouperW1W2: return "grouper_w1w2";
    }
    return "?";
}

[[nodiscard]] constexpr int variant_phases(PersistentVariant v) noexcept {
    switch (v) {
        case PersistentVariant::None:        return 0;
        case PersistentVariant::W1W2:        return 2;
        case PersistentVariant::GrouperW1W2: return 3;
    }
    return 0;
}

// Barriers executed inside ONE persistent launch = phases - 1.
[[nodiscard]] constexpr int variant_barriers(PersistentVariant v) noexcept {
    const int p = variant_phases(v);
    return p > 0 ? p - 1 : 0;
}

enum class PersistentFallback : int {
    None = 0,
    Disabled,               // NEFON_B4_W100_PERSISTENT_MEGA_MOE = 0
    WrongArch,              // not gfx1100 / no WMMA
    BadDims,                // n_nb / grid / k_grid <= 0
    HotLaneSkipped,         // NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS dropped hot W1/W2
    LdsTooLarge,            // static+dynamic LDS > 64 KiB (or < 2 CTAs/CU worth)
    VgprBudget,             // measured VGPR > the 2-CTA/CU budget (128)
    Spills,                 // measured VGPR or SGPR spill
    PrivateSegment,         // private_segment_fixed_size != 0 (scratch traffic)
    CoResidencyInsufficient,// grid_ctas would exceed the guaranteed resident capacity
    BarrierSlotUnavailable, // n_nb_w2 < 1 (no dead word to host the barrier)
    GrouperFoldRejected,    // variant GrouperW1W2 inadmissible -> fall back to W1W2
    ModeMismatch,           // w1_mode != w2_mode: one kernel instantiates ONE BITS_MODE -> legacy
};

[[nodiscard]] constexpr const char* fallback_name(PersistentFallback r) noexcept {
    switch (r) {
        case PersistentFallback::None:                    return "none";
        case PersistentFallback::Disabled:                return "disabled";
        case PersistentFallback::WrongArch:               return "wrong_arch";
        case PersistentFallback::BadDims:                 return "bad_dims";
        case PersistentFallback::HotLaneSkipped:          return "hot_lane_skipped";
        case PersistentFallback::LdsTooLarge:             return "lds_too_large";
        case PersistentFallback::VgprBudget:              return "vgpr_budget";
        case PersistentFallback::Spills:                  return "spills";
        case PersistentFallback::PrivateSegment:          return "private_segment";
        case PersistentFallback::CoResidencyInsufficient: return "coresidency_insufficient";
        case PersistentFallback::BarrierSlotUnavailable:  return "barrier_slot_unavailable";
        case PersistentFallback::GrouperFoldRejected:     return "grouper_fold_rejected";
        case PersistentFallback::ModeMismatch:            return "mode_mismatch";
    }
    return "?";
}

// Input: the exact grid numbers dispatch_w100_impl already computes for the legacy launches.
// Output: which variant to run, the persistent grid shape, and the co-residency proof for it.
struct PersistentPlan {
    bool              fused;              // true => run the persistent launch(es) instead of legacy stages
    PersistentVariant variant;
    PersistentFallback reason;

    // Persistent grid: gridDim = (grid_x, grid_y), grid_x == n_nb_w2 == L >> 7 so that the cold W2
    // body's blockIdx.x still IS nb (verbatim body, zero refactor).
    int grid_x;
    int grid_y;
    int grid_ctas;

    // Work geometry taken from the legacy planner (identical work items).
    int n_nb_w1;            // FF >> 7
    int n_nb_w2;            // L  >> 7
    int hot_w1_y;           // legacy hot16 W1 gridDim.y
    int w2_fast_ctas;       // legacy w2_y_u12
    int w2_warm_ctas;       // legacy w2_y_36
    int hot_w2_y;           // legacy hot16 W2 gridDim.y
    int grouper_ctas;       // 1 + total_pairs * (L >> 7), variant GrouperW1W2 only

    // Co-residency proof inputs / outputs ([M] ELF + [C] model).
    KernelResources res;         // measured resources of the selected persistent kernel
    Occupancy       occ;
    int             resident_ctas;   // 96 * ctas_per_cu (guaranteed simultaneous residency)
    int             safety_margin;   // resident_ctas - grid_ctas (>= 0)
    size_t          lds_per_cta;     // static + dynamic
    int             barrier_words;   // 8 B in the dead tail of d_done_counters

    // Launch accounting for this layer.
    int legacy_launches;   // what the flag-off path would issue (3 with W142-D, else 6)
    int fused_launches;    // 1 (GrouperW1W2) or 2 (grouped W1W2 = legacy grouper + persistent)
    int launches_saved;
    int barriers_saved;
};

[[nodiscard]] constexpr int clampi(int v, int lo, int hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}
[[nodiscard]] constexpr int maxi(int a, int b) noexcept { return a > b ? a : b; }
[[nodiscard]] constexpr int mini(int a, int b) noexcept { return a < b ? a : b; }

// Admissibility of ONE persistent kernel variant.
[[nodiscard]] constexpr PersistentFallback gate_variant(const KernelResources& r,
                                                       int grid_ctas) noexcept {
    const Occupancy o = gfx1100_occupancy(r);
    if (r.static_lds + r.dynamic_lds > kLdsPerCu) return PersistentFallback::LdsTooLarge;
    // 2 CTAs/CU (the launch_bounds contract) needs <= 32 KiB LDS per CTA.
    if (r.static_lds + r.dynamic_lds > kLdsPerCu / 2) return PersistentFallback::LdsTooLarge;
    if (r.vgpr <= 0 || r.vgpr > kMaxVgprPerThread) return PersistentFallback::VgprBudget;
    if (o.ctas_per_cu < 2) return PersistentFallback::VgprBudget;
    if (r.vgpr_spills != 0 || r.sgpr_spills != 0) return PersistentFallback::Spills;
    if (r.private_seg != 0) return PersistentFallback::PrivateSegment;
    if (grid_ctas > o.ctas_per_cu * kCusGfx1100) return PersistentFallback::CoResidencyInsufficient;
    return PersistentFallback::None;
}

struct PlanInput {
    bool enabled;
    bool arch_ok;            // gfx1100 + WMMA available
    int  n_nb_w1;            // FF >> 7
    int  n_nb_w2;            // L  >> 7
    int  hot_w1_y;
    int  w2_fast_ctas;
    int  w2_warm_ctas;
    int  hot_w2_y;
    int  grouper_ctas;       // 1 + total_pairs * (L >> 7)
    bool hot_lane_skipped;   // W130B dead-bucket verdict
    bool grouper_fold_ok;    // caller admits the grouper refactor (threads<32 guard + wave barriers only)
    bool mode_mismatch;      // w1_mode != w2_mode: the single persistent kernel cannot honour both
    int  legacy_launches;    // 3 (W142-D ON) or 6
    // [M] measured resources
    KernelResources res_w1w2;
    KernelResources res_full;
};

// Grid shape: x is pinned to n_nb_w2 (cold W2 body reads blockIdx.x as nb); y is the largest value
// that keeps the grid inside the guaranteed resident capacity.
[[nodiscard]] constexpr int solve_grid_y(int n_nb_w2, int resident_ctas) noexcept {
    if (n_nb_w2 <= 0 || resident_ctas <= 0) return 0;
    const int y = resident_ctas / n_nb_w2;
    return y > 0 ? y : 0;
}

[[nodiscard]] constexpr PersistentPlan solve_persistent_plan(const PlanInput& in) noexcept {
    PersistentPlan p{};
    p.fused = false;
    p.variant = PersistentVariant::None;
    p.reason = PersistentFallback::None;
    p.n_nb_w1 = in.n_nb_w1;
    p.n_nb_w2 = in.n_nb_w2;
    p.hot_w1_y = in.hot_w1_y;
    p.w2_fast_ctas = in.w2_fast_ctas;
    p.w2_warm_ctas = in.w2_warm_ctas;
    p.hot_w2_y = in.hot_w2_y;
    p.grouper_ctas = in.grouper_ctas;
    p.legacy_launches = in.legacy_launches;
    p.fused_launches = 0;
    p.launches_saved = 0;
    p.barriers_saved = 0;
    p.barrier_words = 2;
    p.safety_margin = 0;

    if (!in.enabled) { p.reason = PersistentFallback::Disabled; return p; }
    if (!in.arch_ok) { p.reason = PersistentFallback::WrongArch; return p; }
    if (in.n_nb_w1 <= 0 || in.n_nb_w2 <= 0 || in.hot_w1_y <= 0 || in.hot_w2_y <= 0 ||
        in.w2_fast_ctas <= 0 || in.w2_warm_ctas < 0 || in.grouper_ctas <= 0) {
        p.reason = PersistentFallback::BadDims;
        return p;
    }
    if (in.hot_lane_skipped) { p.reason = PersistentFallback::HotLaneSkipped; return p; }
    if (in.mode_mismatch) { p.reason = PersistentFallback::ModeMismatch; return p; }

    // --- candidate A: GrouperW1W2 (3 phases, 1 launch) -------------------------------------
    PersistentPlan a{};
    a = p;
    a.variant = PersistentVariant::GrouperW1W2;
    a.res = in.res_full;
    a.occ = gfx1100_occupancy(in.res_full);
    a.resident_ctas = a.occ.ctas_per_cu * kCusGfx1100;
    a.lds_per_cta = in.res_full.static_lds + in.res_full.dynamic_lds;
    a.grid_x = in.n_nb_w2;
    a.grid_y = solve_grid_y(in.n_nb_w2, a.resident_ctas);
    a.grid_ctas = a.grid_x * a.grid_y;
    a.safety_margin = a.resident_ctas - a.grid_ctas;
    PersistentFallback ra = gate_variant(in.res_full, a.grid_ctas);
    if (ra == PersistentFallback::None && !in.grouper_fold_ok) ra = PersistentFallback::GrouperFoldRejected;
    if (ra == PersistentFallback::None) {
        a.fused = true;
        a.fused_launches = 1;
        a.launches_saved = in.legacy_launches > 1 ? in.legacy_launches - 1 : 0;
        a.barriers_saved = a.launches_saved;
        a.reason = PersistentFallback::None;
        return a;
    }
    const PersistentFallback rejected_a = ra;

    // --- candidate B: W1W2 (2 phases + the legacy grouper launch) --------------------------
    PersistentPlan b{};
    b = p;
    b.variant = PersistentVariant::W1W2;
    b.res = in.res_w1w2;
    b.occ = gfx1100_occupancy(in.res_w1w2);
    b.resident_ctas = b.occ.ctas_per_cu * kCusGfx1100;
    b.lds_per_cta = in.res_w1w2.static_lds + in.res_w1w2.dynamic_lds;
    b.grid_x = in.n_nb_w2;
    b.grid_y = solve_grid_y(in.n_nb_w2, b.resident_ctas);
    b.grid_ctas = b.grid_x * b.grid_y;
    b.safety_margin = b.resident_ctas - b.grid_ctas;
    const PersistentFallback rb = gate_variant(in.res_w1w2, b.grid_ctas);
    if (rb == PersistentFallback::None) {
        b.fused = true;
        b.fused_launches = 2;   // legacy grouper + persistent W1->W2
        b.launches_saved = in.legacy_launches > 2 ? in.legacy_launches - 2 : 0;
        b.barriers_saved = b.launches_saved;
        b.reason = PersistentFallback::None;
        return b;
    }

    // --- neither variant admissible: fail closed, but keep the diagnosis ------------------
    p.fused = false;
    p.variant = PersistentVariant::None;
    p.res = in.res_w1w2;
    p.occ = b.occ;
    p.resident_ctas = b.resident_ctas;
    p.lds_per_cta = b.lds_per_cta;
    p.grid_x = b.grid_x;
    p.grid_y = b.grid_y;
    p.grid_ctas = b.grid_ctas;
    p.reason = (rejected_a != PersistentFallback::GrouperFoldRejected) ? rejected_a : rb;
    return p;
}

// ---------------------------------------------------------------------------
// (5) The barrier: 8 B, generation-stamped, sense-reversing, HIP-graph-replay safe.
//
//   word 0 (arrivals)   : fetch_add(1) per CTA, reset to 0 by the LAST arriver
//   word 1 (generation) : bumped by the LAST arriver, spun on by everybody else
//
//   last = (old == n_cta - 1);  last:  arrivals := 0 (relaxed)  then  generation := g + 1 (release)
//   waiter: spin until generation != g with acquire semantics, then proceed
//
// Release/acquire pairing makes "arrivals == 0 at entry of barrier k+1" a consequence of "observed
// generation == g+1", so the two words never need a host reset: across replay r and r+1 the counter
// simply keeps advancing (2 * r generations for variant W1W2, 2 barriers/layer; layer boundaries are
// separate launches of the same captured graph and are serialised by the stream).
// ---------------------------------------------------------------------------

// Word index (relative to d_done_counters) hosting the barrier for a given n_nb_w2.
[[nodiscard]] constexpr int barrier_word_index(int n_nb_w2, int which) noexcept {
    return (n_nb_w2 > 0 ? n_nb_w2 - 1 : 0) * kDoneCounterStride + which;
}

// Byte offset inside the d_done_counters slab (host arithmetic for the pointer the launcher passes).
[[nodiscard]] constexpr size_t barrier_byte_offset(int n_nb_w2, int which) noexcept {
    return static_cast<size_t>(barrier_word_index(n_nb_w2, which)) * sizeof(uint32_t);
}

// Proof helper: does the barrier (8 B at words 16/17 of the last slot) overlap ANY live counter?
[[nodiscard]] constexpr bool barrier_collides_with_live(int n_nb_w2) noexcept {
    if (n_nb_w2 <= 0) return true;
    const int live_last = (n_nb_w2 - 1) * kDoneCounterStride + kDoneCounterLiveWord;
    const int a = barrier_word_index(n_nb_w2, kBarrierArrivalsWord);
    const int g = barrier_word_index(n_nb_w2, kBarrierGenerationWord);
    const int hi = n_nb_w2 * kDoneCounterStride;
    if (a < 0 || g < 0 || g >= hi) return true;             // must stay inside the slab
    return (a == live_last) || (g == live_last);
}

// Distance (bytes) between the barrier words and the nearest live counter -> L2 sector proof.
[[nodiscard]] constexpr int barrier_gap_to_live_bytes(int n_nb_w2) noexcept {
    if (n_nb_w2 <= 0) return -1;
    const int a = barrier_word_index(n_nb_w2, kBarrierArrivalsWord);
    const int live_last = (n_nb_w2 - 1) * kDoneCounterStride + kDoneCounterLiveWord;
    const int d = (a - live_last) * 4;
    return d < 0 ? -d : d;
}

struct BarrierOutcome {
    bool     is_last;
    bool     timed_out;
    uint32_t generation_seen;   // the generation this CTA entered on
    uint32_t generation_after;  // the generation after the barrier completed
};

// Step-accurate single-CTA view of the device barrier, used by the CPU replay harness. Models the
// device's memory words persistently (they are NEVER host-reset between graph replays).
class GridBarrierModel {
public:
    GridBarrierModel(int n_cta, uint32_t arrivals, uint32_t generation) noexcept
        : n_cta_(n_cta), arrivals_(arrivals), generation_(generation) {}

    [[nodiscard]] uint32_t arrivals() const noexcept { return arrivals_; }
    [[nodiscard]] uint32_t generation() const noexcept { return generation_; }
    [[nodiscard]] int n_cta() const noexcept { return n_cta_; }
    [[nodiscard]] uint64_t crossings() const noexcept { return crossings_; }
    [[nodiscard]] uint64_t timeouts() const noexcept { return timeouts_; }
    [[nodiscard]] bool poisoned_at_entry() const noexcept { return arrivals_ != 0; }

    // One CTA enters the barrier. `lag_spins` = how many spin iterations this CTA would have to wait
    // (the CPU harness derives it from the arrival schedule). Returns the outcome; on `timed_out`
    // the device would break out of the spin (fail-safe) instead of hanging.
    BarrierOutcome arrive(int n_arrivals_expected, uint64_t lag_spins) noexcept {
        BarrierOutcome out{};
        out.is_last = false;
        out.timed_out = false;
        const uint32_t g = generation_;
        out.generation_seen = g;
        if (n_arrivals_expected <= 0) return out;
        const uint32_t old = arrivals_;
        arrivals_ = old + 1u;
        if (old == static_cast<uint32_t>(n_arrivals_expected - 1)) {
            out.is_last = true;
            arrivals_ = 0u;              // relaxed store ...
            generation_ = g + 1u;        // ... release store: publishes both
            ++crossings_;
            out.generation_after = generation_;
            return out;
        }
        // Waiter path: the harness tells us how long the wait is; the device spins until it sees a
        // generation change, bounded by kSpinBoundIterations.
        if (lag_spins > static_cast<uint64_t>(kSpinBoundIterations)) {
            out.timed_out = true;
            ++timeouts_;
        }
        out.generation_after = generation_;
        return out;
    }

    // Release a waiting CTA once the last arriver has published; returns the generation it observes.
    // (In the device this is the spin exit condition; on the CPU it is a deterministic step.)
    [[nodiscard]] bool released(uint32_t entered_generation) const noexcept {
        return generation_ != entered_generation;
    }

private:
    int      n_cta_;
    uint32_t arrivals_;
    uint32_t generation_;
    uint64_t crossings_ = 0;
    uint64_t timeouts_ = 0;
};

// ---------------------------------------------------------------------------
// (6) Work-item enumeration: the union over the persistent grid MUST equal the union over the legacy
//     grid, item for item, for the 0-ULP argument to hold. Encoded ids are order-insensitive.
// ---------------------------------------------------------------------------
inline constexpr int kW1HotItemStride = 1 << 20;

struct WorkSummary {
    int cold_tiles;     // cold W1 tiles / cold W2 uk items
    int hot_items;      // hot16 items (W1: uk occurrences, W2: uk occurrences)
};

// Phase 1 (W1) work of one persistent CTA. `cta` in [0, grid_total), stride = grid_total.
//   cold: tile = cta, cta + grid_total, ... < n_u * n_nb_w1        (cold body loops internally)
//   hot : for each (nb, y) with i = cta + m*grid_total < n_nb_w1 * hot_y ->
//         uk = y, y + hot_y, ... < num_hot                      (hot body loops internally)
[[nodiscard]] constexpr WorkSummary w1_work_of_cta(int cta, int grid_total, int num_cold,
                                                   int n_nb_w1, int num_hot, int hot_y) noexcept {
    WorkSummary w{0, 0};
    if (cta < 0 || grid_total <= 0 || n_nb_w1 <= 0 || hot_y <= 0) return w;
    const int cold_total = num_cold > 0 ? num_cold * n_nb_w1 : 0;
    for (int t = cta; t < cold_total; t += grid_total) ++w.cold_tiles;
    const int hot_grid = n_nb_w1 * hot_y;
    for (int i = cta; i < hot_grid; i += grid_total) {
        const int y = i / n_nb_w1;
        for (int uk = y; uk < num_hot; uk += hot_y) ++w.hot_items;
    }
    return w;
}

// Total W1 work over the whole persistent grid (== the legacy total, by construction).
[[nodiscard]] constexpr WorkSummary w1_work_total(int grid_total, int num_cold, int n_nb_w1,
                                                  int num_hot, int hot_y) noexcept {
    WorkSummary t{0, 0};
    for (int c = 0; c < grid_total; ++c) {
        const WorkSummary w = w1_work_of_cta(c, grid_total, num_cold, n_nb_w1, num_hot, hot_y);
        t.cold_tiles += w.cold_tiles;
        t.hot_items += w.hot_items;
    }
    return t;
}

// Phase 2 (W2) work of ONE persistent CTA, i.e. of one (nb = blockIdx.x, by = blockIdx.y) pair: the
// role list [fast | warm | hot] is strided by grid_y, and every role keeps its legacy step_uk so the
// visited (u_raw, kp) / (h, kp) sets are unchanged. Multiply by n_nb_w2 for the whole grid (the
// legacy launches had one grid per role with gridDim.x == n_nb_w2).
[[nodiscard]] constexpr WorkSummary w2_work_of_cta(int by, int grid_y, int num_cold, int num_cold_u12,
                                                   int num_hot, int k_grid,
                                                   int fast_ctas, int warm_ctas, int hot_y) noexcept {
    WorkSummary w{0, 0};
    if (by < 0 || grid_y <= 0 || k_grid <= 0) return w;
    const int role_total = fast_ctas + warm_ctas + hot_y;
    const int my_fast_n = num_cold_u12 > 0 ? num_cold_u12 : 0;
    const int rest = num_cold - num_cold_u12;
    const int my_warm_n = rest > 0 ? rest : 0;
    for (int j = by; j < role_total; j += grid_y) {
        if (j < fast_ctas) {
            const int y = j;
            for (int uk = y; uk < my_fast_n * k_grid; uk += fast_ctas) ++w.cold_tiles;
        } else if (j < fast_ctas + warm_ctas) {
            const int y = j - fast_ctas;
            for (int uk = y; uk < my_warm_n * k_grid; uk += warm_ctas) ++w.cold_tiles;
        } else {
            const int y = j - fast_ctas - warm_ctas;
            for (int uk = y; uk < num_hot * k_grid; uk += hot_y) ++w.hot_items;
        }
    }
    return w;
}

// Whole-grid W2 work: n_nb_w2 identical (nb) role lists.
[[nodiscard]] constexpr WorkSummary w2_work_total(int n_nb_w2, int grid_y, int num_cold,
                                                   int num_cold_u12, int num_hot, int k_grid,
                                                   int fast_ctas, int warm_ctas, int hot_y) noexcept {
    WorkSummary t{0, 0};
    if (n_nb_w2 <= 0) return t;
    for (int by = 0; by < grid_y; ++by) {
        const WorkSummary w = w2_work_of_cta(by, grid_y, num_cold, num_cold_u12, num_hot, k_grid,
                                             fast_ctas, warm_ctas, hot_y);
        t.cold_tiles += w.cold_tiles;
        t.hot_items += w.hot_items;
    }
    t.cold_tiles *= n_nb_w2;
    t.hot_items *= n_nb_w2;
    return t;
}

// ---------------------------------------------------------------------------
// (7) Launch / barrier accounting.
// ---------------------------------------------------------------------------
struct LaunchCount {
    int grouper;
    int w1;
    int w2;
};

[[nodiscard]] constexpr int total_launches(const LaunchCount& c) noexcept {
    return c.grouper + c.w1 + c.w2;
}

// Legacy (flag off): 6 launches/layer (grouper, cold W1, hot16 W1, fast W2, warm W2, hot16 W2).
// W140-B on: 5 (fast+warm fused). W142-D on: 3. W143-B: 2 (variant W1W2) or 1 (variant GrouperW1W2).
[[nodiscard]] constexpr LaunchCount legacy_launches(bool w142d_on, bool w140b_on) noexcept {
    if (w142d_on) return LaunchCount{1, 1, 1};
    return LaunchCount{1, 2, w140b_on ? 2 : 3};
}

[[nodiscard]] constexpr int launches_per_step(int per_layer, int layers) noexcept {
    return per_layer * layers;
}

// Barriers per step == launches per step for a serial dependency chain.
[[nodiscard]] constexpr int launches_saved_per_step(int before, int after, int layers) noexcept {
    const int d = (before - after) * layers;
    return d > 0 ? d : 0;
}

// ---------------------------------------------------------------------------
// (8) Telemetry (host side, relaxed atomics; counted at DISPATCH time).
// ---------------------------------------------------------------------------
inline std::atomic<uint64_t>& w143b_persistent_calls() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w143b_launches_saved() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w143b_barriers_saved() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w143b_fallbacks() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline uint64_t w143b_persistent_calls_snapshot() noexcept {
    return w143b_persistent_calls().load(std::memory_order_relaxed);
}
inline uint64_t w143b_launches_saved_snapshot() noexcept {
    return w143b_launches_saved().load(std::memory_order_relaxed);
}
inline uint64_t w143b_barriers_saved_snapshot() noexcept {
    return w143b_barriers_saved().load(std::memory_order_relaxed);
}
inline uint64_t w143b_fallbacks_snapshot() noexcept {
    return w143b_fallbacks().load(std::memory_order_relaxed);
}
inline void w143b_telemetry_reset() noexcept {
    w143b_persistent_calls().store(0, std::memory_order_relaxed);
    w143b_launches_saved().store(0, std::memory_order_relaxed);
    w143b_barriers_saved().store(0, std::memory_order_relaxed);
    w143b_fallbacks().store(0, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// (9) Multi-replay invariant harness (the "HIP-graph replay" contract, CPU-verified).
//
// One captured graph replays `replays` times with ZERO host resets. Each replay runs `barriers`
// device barriers over the SAME two words. Invariants checked at every step:
//   R1  exactly one last arriver per barrier
//   R2  arrivals returns to 0 after every barrier
//   R3  the generation advances by exactly 1 per barrier and by exactly `barriers` per replay
//   R4  every CTA observes a generation it has never seen before (no stale generation)
//   R5  no spin exceeds kSpinBoundIterations (no timeout / no hang)
//   R6  the barrier words stay inside the dead tail of d_done_counters
// ---------------------------------------------------------------------------
struct ReplayVerify {
    bool ok;
    uint64_t barriers_run;
    uint64_t last_arrivals;
    uint32_t final_generation;
    uint64_t timeouts;
    uint32_t first_stale_generation;
    int  stale_hits;
    uint64_t max_wait_spins;
};

// `order_seed` permutes the CTA arrival order (0 = identity, 1 = reverse, else an LCG shuffle inside
// the caller). `straggler_lag` is the number of spin iterations the last arriver lags the first.
[[nodiscard]] inline ReplayVerify verify_replays(int n_cta, int replays, int barriers_per_replay,
                                                 uint32_t initial_generation, uint32_t initial_arrivals,
                                                 uint64_t straggler_lag, bool reverse_order) noexcept {
    ReplayVerify v{};
    v.ok = true;
    v.barriers_run = 0;
    v.last_arrivals = 0;
    v.final_generation = initial_generation;
    v.timeouts = 0;
    v.first_stale_generation = 0;
    v.stale_hits = 0;
    v.max_wait_spins = 0;

    GridBarrierModel m(n_cta, initial_arrivals, initial_generation);
    if (m.poisoned_at_entry()) {   // precondition violated before the first replay
        v.ok = false;
        return v;
    }
    // Per-CTA "highest generation observed" watermark, to detect stale-generation loops.
    std::vector<uint32_t> seen;
    seen.assign(static_cast<size_t>(n_cta), initial_generation);

    std::vector<uint32_t> entered;
    entered.assign(static_cast<size_t>(n_cta), 0u);

    for (int r = 0; r < replays; ++r) {
        for (int b = 0; b < barriers_per_replay; ++b) {
            const uint32_t before = m.generation();
            int last_count = 0;
            for (int step = 0; step < n_cta; ++step) {
                const int cta = reverse_order ? (n_cta - 1 - step) : step;
                const bool is_last_expected = (step == n_cta - 1);
                const uint64_t lag = is_last_expected ? 0 : straggler_lag;
                const BarrierOutcome o = m.arrive(n_cta, lag);
                if (o.is_last != is_last_expected) v.ok = false;              // R1
                if (o.is_last) ++last_count;
                if (o.timed_out) { v.ok = false; ++v.timeouts; }              // R5
                if (o.generation_seen != before) v.ok = false;                // every CTA enters on g
                if (lag > v.max_wait_spins) v.max_wait_spins = lag;
                entered[static_cast<size_t>(cta)] = o.generation_seen;
            }
            if (last_count != 1) v.ok = false;                                // R1
            if (m.arrivals() != 0) v.ok = false;                              // R2
            if (m.generation() != before + 1) v.ok = false;                   // R3
            // R4: every CTA is released exactly once and observes a strictly newer generation.
            for (int cta = 0; cta < n_cta; ++cta) {
                if (!m.released(entered[static_cast<size_t>(cta)])) v.ok = false;
                const uint32_t observed = m.generation();
                if (observed <= seen[static_cast<size_t>(cta)]) {
                    ++v.stale_hits;
                    if (v.first_stale_generation == 0) v.first_stale_generation = observed;
                    v.ok = false;
                }
                seen[static_cast<size_t>(cta)] = observed;
            }
            ++v.barriers_run;
        }
    }
    v.last_arrivals = m.arrivals();
    v.final_generation = m.generation();
    if (v.last_arrivals != 0) v.ok = false;                                  // R2
    if (v.final_generation != initial_generation + static_cast<uint32_t>(replays) *
                                                       static_cast<uint32_t>(barriers_per_replay)) {
        v.ok = false;                                                        // R3
    }
    for (int n = 0; n < 8; ++n) {
        if (barrier_collides_with_live(n + 1) || barrier_gap_to_live_bytes(n + 1) < 4) v.ok = false;  // R6
    }
    return v;
}

} // namespace w143b
} // namespace nemochonk
} // namespace hf
