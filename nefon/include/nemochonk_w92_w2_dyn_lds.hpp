#pragma once

// Wave-92 Track 2 (NEFON_EXL3_MOE_W2_W92_DYN_LDS, range 0..3, default "0"):
//   bit 0 (1): isolated W2 cnt==1 do_a1_lds=true at DEPTH=2 (0 extra LDS; keeps cnt==1 BIAS_FREE=false)
//   bit 1 (2): graph-safe per-nb self-resetting atomic dynamic next_uk work-stealing across persistent CTAs
//   0 = off (100% legacy baseline), 1 = cnt1_a1_lds_depth2_only, 2 = dyn_next_uk_worksteal_only, 3 = both.
//
// Self-resetting protocol (0 hipMemsetAsync nodes, 0 extra launches, 0 unbounded spin loops):
//   Per output column block nb in [0, L >> 7), a dedicated cache-line padded counter pair lives at:
//     dyn_slot  = dyn_counters[nb * kW92W2DynCounterStride + 0]   (next_uk ticket)
//     exit_slot = dyn_counters[nb * kW92W2DynCounterStride + 1]   (finished-CTA arrival count)
//   Invariant across consecutive replay steps t, t+1, ...:
//     - Precondition:  dyn_slot == 0 && exit_slot == 0 before kernel launch t.
//     - Case num_u <= 0: no CTA touches dyn_slot or exit_slot -> both stay 0.
//     - Case num_u > 0:  every launched CTA (nb, by) for by in [0, S) executes:
//         1. Repeatedly claims uk = fetch_add_relaxed(dyn_slot, 1) while uk < total_uk = num_u * k_grid.
//            Every uk in [0, total_uk) is claimed EXACTLY ONCE; excess CTAs observe uk >= total_uk
//            on their first fetch and exit immediately without touching partials or done_counters.
//         2. After exiting the loop (no further dyn_slot access by this CTA), executes
//              old = fetch_add_acq_rel(exit_slot, 1).
//            The unique S-th exiting CTA (old == S - 1) observes all prior CTAs' dyn_slot ops via
//            acq_rel synchronization and stores dyn_slot = 0, exit_slot = 0 before returning.
//     - Postcondition: dyn_slot == 0 && exit_slot == 0 at kernel exit (ready for step t+1).
//   Note: done_counters (work-item completion for fused reduce) remains strictly separate from exit_slot,
//   so late-arriving idle CTAs can NEVER race with done_counters, partials, or y_out_f32, and the winning
//   work CTA can NEVER reset dyn_slot prematurely while another CTA is still claiming its ticket.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NC_W92_HD __host__ __device__ __forceinline__
#else
#define NC_W92_HD inline
#endif

namespace hf::nemochonk::w92 {

inline constexpr const char* kW92W2DynLdsEnvName = "NEFON_EXL3_MOE_W2_W92_DYN_LDS";
inline constexpr int kW92W2DynLdsMin = 0;
inline constexpr int kW92W2DynLdsMax = 3;
inline constexpr int kW92W2DynLdsBitCnt1Lds = 1;
inline constexpr int kW92W2DynLdsBitDynSteal = 2;

inline constexpr int kW92W2DynCounterStride = 32; // 128 B/block (matches EXL3_W2_DONE_STRIDE)
inline constexpr int kW92W2DynOffNextUk = 0;
inline constexpr int kW92W2DynOffExitCnt = 1;

NC_W92_HD constexpr int clamp_w92_w2_dyn_lds_mode(int raw) noexcept {
    if (raw < kW92W2DynLdsMin) return kW92W2DynLdsMin;
    if (raw > kW92W2DynLdsMax) return kW92W2DynLdsMax;
    return raw;
}

inline int parse_w92_w2_dyn_lds_str(const char* s) noexcept {
    if (!s || !s[0]) return 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s) return 0;
    if (v < kW92W2DynLdsMin) return kW92W2DynLdsMin;
    if (v > kW92W2DynLdsMax) return kW92W2DynLdsMax;
    return static_cast<int>(v);
}

NC_W92_HD constexpr bool w92_w2_use_cnt1_lds(int mode, bool use_a1_lds) noexcept {
    const int m = clamp_w92_w2_dyn_lds_mode(mode);
    return ((m & kW92W2DynLdsBitCnt1Lds) != 0) && use_a1_lds;
}

NC_W92_HD constexpr bool w92_w2_use_dyn_steal(
    int mode, bool persistent, bool has_dyn_counters) noexcept
{
    const int m = clamp_w92_w2_dyn_lds_mode(mode);
    return ((m & kW92W2DynLdsBitDynSteal) != 0) && persistent && has_dyn_counters;
}

// Bytes needed to stage a single cnt==1 expert activation slice [k_start*16 .. k_end*16) in FP16.
// For Core v7.5-S (FF=4096): k_grid2=8 -> n_kt=32 -> 1,024 B; k_grid2=4 -> n_kt=64 -> 2,048 B.
// Both fit strictly inside the existing FUSED_REDUCE s_acc LDS (8 * 128 * 4 = 4,096 B) -> 0 B extra LDS!
NC_W92_HD constexpr size_t w92_w2_cnt1_a1_lds_bytes(int k_start, int k_end) noexcept {
    return (k_end > k_start)
        ? (static_cast<size_t>(k_end - k_start) * 16ULL * 2ULL)
        : 0ULL;
}

NC_W92_HD constexpr bool w92_w2_cnt1_fits_existing_lds(
    int k_start, int k_end, size_t existing_smem_bytes) noexcept
{
    return w92_w2_cnt1_a1_lds_bytes(k_start, k_end) <= existing_smem_bytes;
}

// Generic exit-and-self-reset step shared between GPU kernels and CPU/thread stress tests.
// Returns true for the unique final exiting CTA (which zeroes both dyn_slot and exit_slot).
template <typename FetchAddAcqRelFn, typename StoreRelaxedFn>
NC_W92_HD bool w92_w2_dyn_exit_and_reset(
    uint32_t* dyn_slot,
    uint32_t* exit_slot,
    uint32_t total_ctas,
    FetchAddAcqRelFn&& fetch_add_acq_rel,
    StoreRelaxedFn&& store_relaxed) noexcept
{
    if (!dyn_slot || !exit_slot || total_ctas == 0u) return false;
    const uint32_t old = fetch_add_acq_rel(exit_slot, 1u);
    if (old == total_ctas - 1u) {
        store_relaxed(dyn_slot, 0u);
        store_relaxed(exit_slot, 0u);
        return true;
    }
    return false;
}

} // namespace hf::nemochonk::w92

#undef NC_W92_HD
