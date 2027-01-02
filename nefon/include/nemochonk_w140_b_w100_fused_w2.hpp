#pragma once

// Wave-140-B (W140-B): W100 B=4 hybrid MoE -- FUSED cold-W2 lanes (Default OFF:
// NEFON_B4_W100_FUSED_W2_LANES="0" => 100 % bit-identical ac22eaa dispatch, 6 launches/layer).
//
// With the flag ON, Bucket-A W2 launches 4a (fast lane, cnt in {1,2}, 4,096 B dynamic LDS) and
// 4b (warm lane, cnt in {3..6}, 12,288 B dynamic LDS) of dispatch_w100_impl are replaced by ONE
// partitioned-grid kernel launch (fast_ctas + warm_ctas CTAs along blockIdx.y), i.e. 168 -> 140
// launches/step for the 28-layer MoE stack. 0 B extra VRAM, 0 extra allocations, HIP-graph
// capture-safe (pure kernel launch on args.compute_stream, no sync / memcpy / malloc).
//
// 0-ULP argument (all [C] by construction, see nefon/csrc/nemochonk/nemochonk_w100_b4_hybrid_moe.cu):
//   * Both legacy lanes read the same d_a1_rot, write DISJOINT d_partials rows (fast: u_raw in
//     [0, num_cold_u12), warm: u_raw in [num_cold_u12, num_cold)) and there is NO data dependency
//     between launch 4a and 4b. Only the grid geometry differs (gridDim.y 128 vs 64 @ B=4/M=12/K=10).
//   * The fused kernel maps blockIdx.y < fast_ctas -> the verbatim slice_mode=0/MAX_C=2 body with
//     y_idx = blockIdx.y, step_uk = fast_ctas; blockIdx.y >= fast_ctas -> the verbatim
//     slice_mode=1/MAX_C=6 body with y_idx = blockIdx.y - fast_ctas, step_uk = warm_ctas. Every
//     work item uk (-> kp, u_raw, cnt, pids, k_start, k_end, nt0) is therefore visited by exactly
//     the same lane role with the same parameters and the same force-inline device functions, so
//     every d_partials float is produced by the identical instruction sequence (ascending k-tile
//     FMA order) => byte-identical partials.
//   * Arrival protocol unchanged: every CTA arrives once with its my_arr (number of visited uk) on
//     d_done_counters[nb * EXL3_W2_DONE_STRIDE] via ACQ_REL fetch_add + device acquire fence; the
//     per-nb arrival total is (num_cold + num_hot) * k_grid regardless of how the CTAs are packed
//     into launches, and the fused last-CTA reduce (w100_w2_reduce_body_slc) sums identical partials
//     in the identical slot/kp order => byte-identical y_out_f32. Within one launch the same
//     device-scope atomics/fences already provided fast->fast visibility in legacy, so fast<->warm
//     intra-launch visibility is covered by the identical protocol (the hot-W2 launch 5 still runs
//     after this launch and still contributes num_hot * k_grid arrivals exactly as before).
//
// Pure header: C++20, zero HIP/CUDA includes (CPU-testable under ASan/UBSan + -Wpedantic).

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w140b {

// ---------------------------------------------------------------------------
// (1) Contract constants (must equal nemochonk_w100_b4_hybrid_moe.cuh @ ac22eaa; asserted in tests)
// ---------------------------------------------------------------------------
inline constexpr int    kColdFastMaxM     = 2;    // cnt in {1,2} -> fast lane (MAX_C = 2)
inline constexpr int    kColdMaxM         = 6;    // cnt in {1..6} -> Bucket A
inline constexpr int    kThreadsPerCta    = 128;  // w100_cold_w2_splitk_2n_kernel block size
inline constexpr int    kWavesPerCta      = kThreadsPerCta / 32;   // 4 (wave32)
inline constexpr size_t kLdsPerCuGfx1100  = 65536ULL;               // 64 KiB LDS per CU (RDNA3)
inline constexpr size_t kLdsMinLane       = 4096ULL;                // max(4096, MAX_C * kt_per * 16 * 2)

// gfx1100 occupancy model (RDNA3, wave32, WGP/CU): 2 SIMDs/CU, <= 16 waves/SIMD (=> 32 waves/CU),
// 1,024 VGPRs per SIMD allocated in units of 8, LDS allocated per CTA in 128 B units out of 64 KiB.
inline constexpr int    kWavesPerCuGfx1100    = 32;
inline constexpr int    kVgprPerSimdGfx1100   = 1024;
inline constexpr int    kVgprAllocGranGfx1100 = 8;

[[nodiscard]] constexpr int align_up_int(int v, int gran) noexcept {
    return (v + gran - 1) / gran * gran;
}

struct Occupancy {
    int waves_per_eu_vgpr;    // floor(1024 / align8(vgpr_count)), capped at 16
    int ctas_per_cu_vgpr;     // min(2 * waves_per_eu_vgpr, 32) / waves_per_cta
    int ctas_per_cu_lds;      // floor(65536 / align128(lds_bytes))   (0 if lds_bytes > 64 KiB)
    int ctas_per_cu_wave;     // floor(32 / waves_per_cta)
    int ctas_per_cu;          // min of the three
    int waves_per_cu;         // ctas_per_cu * waves_per_cta (<= 32)
    int pct_occupancy;        // round(100 * waves_per_cu / 32)
};

// Theoretical resident-CTA occupancy of a 128-thread (4-wave) kernel on gfx1100. Pure arithmetic
// model of the AMDGPU scheduler (VGPR file, LDS file, wave slots); it is [C] on the inputs
// (vgpr_count = compiler .vgpr_count, lds = group_segment_fixed_size + dynamic bytes).
[[nodiscard]] constexpr Occupancy gfx1100_occupancy(int vgpr_count, size_t lds_bytes_per_cta,
                                                    int threads_per_cta = kThreadsPerCta) noexcept {
    Occupancy o{};
    const int waves_per_cta = (threads_per_cta + 31) / 32;
    const int v_alloc = align_up_int(vgpr_count > 0 ? vgpr_count : 1, kVgprAllocGranGfx1100);
    int w_eu = kVgprPerSimdGfx1100 / v_alloc;
    if (w_eu > 16) w_eu = 16;                       // hardware cap 16 waves/SIMD
    o.waves_per_eu_vgpr = w_eu;
    const int waves_vgpr = w_eu * 2;                // 2 SIMDs per CU
    o.ctas_per_cu_vgpr = waves_vgpr / waves_per_cta;
    if (lds_bytes_per_cta > kLdsPerCuGfx1100) {
        o.ctas_per_cu_lds = 0;
    } else {
        const size_t lds_alloc = ((lds_bytes_per_cta + 127ULL) / 128ULL) * 128ULL;
        o.ctas_per_cu_lds = static_cast<int>(kLdsPerCuGfx1100 / (lds_alloc == 0 ? 128ULL : lds_alloc));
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
// (2) Launch planner (host side, pure, fail-closed)
// ---------------------------------------------------------------------------
enum class FusedW2Fallback : int {
    None = 0,          // fused launch is taken
    Disabled,          // flag off                                  -> legacy 2 launches
    EmptyFastLane,     // fast_ctas <= 0                            -> legacy (fail-closed)
    EmptyWarmLane,     // warm_ctas <= 0                            -> legacy (fail-closed)
    WarmLaneSkipped,   // NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS: M <= 2 -> warm launch provably
                       // empty -> do NOT pay 12 KiB LDS on an all-fast grid; legacy fast-only path
    BadGridX,          // n_nb_w2 <= 0
    LdsTooLarge,       // max(fast, warm) LDS > lds_limit (64 KiB)  -> legacy (fail-closed)
};

struct W100FusedW2Plan {
    bool   fused;            // true -> ONE fused launch; false -> legacy launches 4a (+4b) unchanged
    int    grid_x;           // n_nb_w2 = L >> 7 (blockIdx.x == nb, identical to legacy)
    int    fast_ctas_y;      // == legacy w2_y_u12 (gridDim.y of launch 4a)
    int    warm_ctas_y;      // == legacy w2_y_36  (gridDim.y of launch 4b)
    int    fused_ctas_y;     // fast_ctas_y + warm_ctas_y (gridDim.y of the fused launch)
    size_t fast_lds_bytes;   // dynamic LDS of legacy 4a
    size_t warm_lds_bytes;   // dynamic LDS of legacy 4b
    size_t fused_lds_bytes;  // max(fast, warm): every CTA of ONE launch gets the same group segment
    int    launches_saved;   // 1 when fused, else 0
    FusedW2Fallback reason;
};

// Fail-closed planner. `enabled` = NEFON_B4_W100_FUSED_W2_LANES, `warm_lane_skipped` = the W130B
// dead-bucket verdict for the warm lane (M <= 2), `lds_limit` = 64 KiB on gfx1100.
[[nodiscard]] constexpr W100FusedW2Plan solve_plan(int fast_ctas, int warm_ctas,
                                                   size_t fast_lds_bytes, size_t warm_lds_bytes,
                                                   bool enabled, int n_nb_w2, bool warm_lane_skipped,
                                                   size_t lds_limit = kLdsPerCuGfx1100) noexcept {
    W100FusedW2Plan p{};
    p.grid_x = n_nb_w2;
    p.fast_ctas_y = fast_ctas;
    p.warm_ctas_y = warm_ctas;
    p.fast_lds_bytes = fast_lds_bytes;
    p.warm_lds_bytes = warm_lds_bytes;
    p.fused_lds_bytes = fast_lds_bytes > warm_lds_bytes ? fast_lds_bytes : warm_lds_bytes;
    p.fused = false;
    p.launches_saved = 0;

    FusedW2Fallback r = FusedW2Fallback::None;
    if (!enabled)                               r = FusedW2Fallback::Disabled;
    else if (warm_lane_skipped)                 r = FusedW2Fallback::WarmLaneSkipped;
    else if (fast_ctas <= 0)                    r = FusedW2Fallback::EmptyFastLane;
    else if (warm_ctas <= 0)                    r = FusedW2Fallback::EmptyWarmLane;
    else if (n_nb_w2 <= 0)                      r = FusedW2Fallback::BadGridX;
    else if (p.fused_lds_bytes > lds_limit)     r = FusedW2Fallback::LdsTooLarge;
    p.reason = r;
    p.fused_ctas_y = (fast_ctas > 0 && warm_ctas > 0) ? (fast_ctas + warm_ctas) : 0;
    if (r == FusedW2Fallback::None) {
        p.fused = true;
        p.launches_saved = 1;
    }
    return p;
}

[[nodiscard]] constexpr const char* fallback_name(FusedW2Fallback r) noexcept {
    switch (r) {
        case FusedW2Fallback::None:            return "none";
        case FusedW2Fallback::Disabled:        return "disabled";
        case FusedW2Fallback::EmptyFastLane:   return "empty_fast_lane";
        case FusedW2Fallback::EmptyWarmLane:   return "empty_warm_lane";
        case FusedW2Fallback::WarmLaneSkipped: return "warm_lane_skipped";
        case FusedW2Fallback::BadGridX:        return "bad_grid_x";
        case FusedW2Fallback::LdsTooLarge:     return "lds_too_large";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// (3) CTA -> lane mapping (the kernel's actual partitioning; identical work items => 0-ULP)
// ---------------------------------------------------------------------------
enum class W2Lane : int { None = -1, Fast = 0, Warm = 1 };

struct CtaMap {
    W2Lane lane;
    int    y_idx;        // == legacy blockIdx.y within that lane's launch
    int    step_uk;      // == legacy gridDim.y within that lane's launch
    int    slice_begin;  // 0 | num_cold_u12   (kernel: slice_mode == 0 ? 0 : plan->num_cold_u12)
    int    slice_mode;   // 0 = fast, 1 = warm
    int    max_c;        // 2 = fast, 6 = warm (template MAX_C of the verbatim body)
};

// Fused launch: blockIdx.y in [0, fast_ctas) -> fast body, [fast_ctas, fast_ctas + warm_ctas) -> warm.
[[nodiscard]] constexpr CtaMap map_fused_cta(int block_idx_y, int fast_ctas, int warm_ctas,
                                             int num_cold_u12) noexcept {
    if (block_idx_y < 0 || block_idx_y >= fast_ctas + warm_ctas) {
        return CtaMap{W2Lane::None, 0, 0, 0, 0, 0};
    }
    if (block_idx_y < fast_ctas) {
        return CtaMap{W2Lane::Fast, block_idx_y, fast_ctas, 0, 0, kColdFastMaxM};
    }
    return CtaMap{W2Lane::Warm, block_idx_y - fast_ctas, warm_ctas, num_cold_u12, 1, kColdMaxM};
}

// Legacy reference: launch 4a (fast) / 4b (warm) as two separate gridDim.y strides.
[[nodiscard]] constexpr CtaMap map_legacy_cta(W2Lane lane, int block_idx_y, int fast_ctas, int warm_ctas,
                                              int num_cold_u12) noexcept {
    if (lane == W2Lane::Fast && block_idx_y >= 0 && block_idx_y < fast_ctas) {
        return CtaMap{W2Lane::Fast, block_idx_y, fast_ctas, 0, 0, kColdFastMaxM};
    }
    if (lane == W2Lane::Warm && block_idx_y >= 0 && block_idx_y < warm_ctas) {
        return CtaMap{W2Lane::Warm, block_idx_y, warm_ctas, num_cold_u12, 1, kColdMaxM};
    }
    return CtaMap{W2Lane::None, 0, 0, 0, 0, 0};
}

// Kernel prologue (verbatim): my_n per slice.
[[nodiscard]] constexpr int lane_my_n(int slice_mode, int num_cold, int num_cold_u12) noexcept {
    return (slice_mode == 0) ? num_cold_u12 : (num_cold - num_cold_u12 > 0 ? num_cold - num_cold_u12 : 0);
}

// Kernel: total_arr_fused = (num_cold + num_hot) * k_grid  (arrivals expected on EVERY nb counter).
[[nodiscard]] constexpr int total_arrivals(int num_cold, int num_hot, int k_grid) noexcept {
    return (num_cold + num_hot) * k_grid;
}

// One visited uk of the persistent `for (uk = y_idx; uk < total_uk; uk += step_uk)` loop.
struct WorkItem {
    int uk;
    int kp;      // uk % k_grid
    int u_raw;   // slice_begin + uk / k_grid  -> plan->cold_idx[u_raw]

    bool operator==(const WorkItem&) const = default;   // C++20 (schedule-equivalence tests)
};

// Enumerates the uk loop of a CTA exactly as the kernel does (my_arr = return value).
// `out` must have capacity for the maximum possible visits; returns the visit count (my_arr) and
// fills the first `my_arr` entries. Returns 0 for the early-return cases (my_n <= 0, invalid map).
constexpr int enumerate_lane_work(const CtaMap& m, int k_grid, int num_cold, int num_cold_u12,
                                  WorkItem* out, int cap) noexcept {
    if (m.lane == W2Lane::None || k_grid <= 0 || out == nullptr || cap < 0) return 0;
    const int my_n = lane_my_n(m.slice_mode, num_cold, num_cold_u12);
    if (my_n <= 0) return 0;                       // kernel: `if (my_n <= 0) return;`
    const int total_uk = my_n * k_grid;
    int n = 0;
    for (int uk = m.y_idx; uk < total_uk; uk += m.step_uk) {
        if (n < cap) {
            out[n] = WorkItem{uk, uk % k_grid, m.slice_begin + uk / k_grid};
        }
        ++n;
    }
    return n;
}

// Maximum visits any CTA of the fast/warm lane can have given the grid (for buffer sizing).
[[nodiscard]] constexpr int max_visits(int slice_mode, int step_uk, int k_grid, int num_cold,
                                       int num_cold_u12) noexcept {
    if (step_uk <= 0) return 0;
    const int total_uk = lane_my_n(slice_mode, num_cold, num_cold_u12) * k_grid;
    return total_uk > 0 ? (total_uk + step_uk - 1) / step_uk : 0;
}

// ---------------------------------------------------------------------------
// (4) Arrival protocol model (nc_exl3_splitk_arrive_last_n, ACQ_REL fetch_add, overflow-proof guard)
// ---------------------------------------------------------------------------
struct ArrivalResult {
    unsigned int old;   // value observed by fetch_add
    int          is_last;
};

// Exact CPU replica of the device function for one CTA arrival (done_slot is read+written in place).
inline ArrivalResult arrive_last_n(uint32_t* done_slot, int total_arrivals, int n_arr) noexcept {
    if (done_slot == nullptr || n_arr <= 0 || total_arrivals <= 0) return ArrivalResult{0u, 0};
    int is_last = 1;
    unsigned int old = 0u;
    if (total_arrivals > n_arr) {
        const unsigned int n_u = static_cast<unsigned int>(n_arr);
        const unsigned int t_u = static_cast<unsigned int>(total_arrivals);
        old = *done_slot;
        *done_slot = old + n_u;                                    // fetch_add
        is_last = (static_cast<unsigned int>(old - (t_u - n_u)) < n_u) ? 1 : 0;
    }
    if (is_last) *done_slot = 0u;                                  // reset for next layer/step
    return ArrivalResult{old, is_last};
}

// ---------------------------------------------------------------------------
// (5) Telemetry (host-side, relaxed atomics). Counted at DISPATCH time: under HIP graph capture that
//     is capture time (one per captured node), under eager execution it is per launch.
// ---------------------------------------------------------------------------
inline std::atomic<uint64_t>& w140b_w100_fused_w2_calls() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w140b_w100_fused_w2_launches_saved() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline std::atomic<uint64_t>& w140b_w100_fused_w2_fallbacks() noexcept {
    static std::atomic<uint64_t> v{0};
    return v;
}
inline uint64_t w140b_w100_fused_w2_calls_snapshot() noexcept { return w140b_w100_fused_w2_calls().load(std::memory_order_relaxed); }
inline uint64_t w140b_w100_fused_w2_launches_saved_snapshot() noexcept { return w140b_w100_fused_w2_launches_saved().load(std::memory_order_relaxed); }
inline uint64_t w140b_w100_fused_w2_fallbacks_snapshot() noexcept { return w140b_w100_fused_w2_fallbacks().load(std::memory_order_relaxed); }
inline void w140b_w100_fused_w2_telemetry_reset() noexcept {
    w140b_w100_fused_w2_calls().store(0, std::memory_order_relaxed);
    w140b_w100_fused_w2_launches_saved().store(0, std::memory_order_relaxed);
    w140b_w100_fused_w2_fallbacks().store(0, std::memory_order_relaxed);
}

} // namespace w140b
} // namespace nemochonk
} // namespace hf
