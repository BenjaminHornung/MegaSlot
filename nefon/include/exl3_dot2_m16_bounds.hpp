#pragma once
// Wave-102 Patch 01 — D6 BN `moe_trellis_verify.cu:572` `use_hip_dot2` M <= 16 Unblock Helper.
//
// Zero external dependencies (C++20 / HIP-friendly constexpr helpers).
// Gates `NEFON_TRELLIS_VERIFY_DOT2_M16` (default OFF / 0) for `exl3_transposed_mma_fast_kernel`
// and the W124 split-K and multi-output paths.

#include <cstddef>
#include <cstdint>

namespace hf::exl3_dot2_m16 {

inline constexpr int kLegacyMaxM = 8;
inline constexpr int kUnblockedMaxM = 16;
inline constexpr int kTileOutCols = 128;
inline constexpr std::size_t kGfx1100CuLdsBytes = 65536u;  // 64 KiB/CU (128 KiB/WGP)
// Static reduction state reaches 272 B on gfx1100. Round up to two 256 B blocks.
inline constexpr std::size_t kWideSplitKDynamicBytes = kGfx1100CuLdsBytes / 2 - 512;

[[nodiscard]] constexpr int max_dot2_m(bool dot2_m16_enabled) noexcept {
    return dot2_m16_enabled ? kUnblockedMaxM : kLegacyMaxM;
}

[[nodiscard]] constexpr bool use_hip_dot2_for_m(
    int hip_mmode,
    int M,
    bool dot2_m16_enabled) noexcept {
    return (hip_mmode > 0) && (M >= 2) && (M <= max_dot2_m(dot2_m16_enabled));
}

// Returns template HIP_M_CAP for `exl3_transposed_mma_fast_kernel`:
//   - 0 when !use_hip_dot2
//   - exact legacy {2,3,4,5/8,6/8,7/8,8} for M in [2..8]
//   - single minimal instantiation MCAP=16 for M in [9..16] when dot2_m16_enabled
//   - 0 (fail-closed to WMMA) for M > 16 or M in [9..16] when !dot2_m16_enabled
[[nodiscard]] constexpr int select_fast_kernel_mcap(
    int M,
    bool use_hip_dot2,
    bool exact_mcap567,
    bool dot2_m16_enabled) noexcept {
    if (!use_hip_dot2 || M < 2) return 0;
    if (M <= 2) return 2;
    if (M == 3) return 3;
    if (M == 4) return 4;
    if (M == 5) return exact_mcap567 ? 5 : 8;
    if (M == 6) return exact_mcap567 ? 6 : 8;
    if (M == 7) return exact_mcap567 ? 7 : 8;
    if (M == 8) return 8;
    if (M <= kUnblockedMaxM && dot2_m16_enabled) return kUnblockedMaxM;
    return 0;
}

// Wave-130A: exact HIP_M_CAP=12 for the B=4 K=2 verify band M in [9, 12].
//
// W124-A2 unblocked M=9..16 with a single MCAP=16 instantiation. For M=12 (B=4, K=2 -> 4 x 3
// rows, the m=1 verify M on every step) that leaves 4 dead accumulator rows per thread in
// exl3_hip_dot2_mcap_loop_pre (the chunk-4 activation loop guards on `r < M_CAP`, NOT `r < M`,
// so dead rows still issue dot2_f16_acc FMAs and hold 2 x 4 VGPRs). Selecting MCAP=12 for
// M in [9,12] removes those dead rows. Bit-exact by construction: every row r < M owns an
// independent accumulator d0[r]/d2[r] with an identical per-kt dot2_f16_acc chain, and the
// weight tile ping-pong (2-tile for M_CAP >= 4) is a function of kt only, so the per-row FMA
// order is invariant to M_CAP (see W64-CliffB comment in moe_trellis_verify_internal.cuh).
// Default OFF: the legacy 4-argument selector above is untouched (test_w124_a2 pins MCAP=16).
inline constexpr int kMcap12 = 12;
inline constexpr int kMcap12MinM = 9;
inline constexpr int kMcap12MaxM = 12;

[[nodiscard]] constexpr int wide_w86_mcap(int M, int mode, bool enabled) noexcept {
    if (!enabled || mode <= 0 || M < 7 || M > 16) return 0;
    return M <= 8 ? 8 : M <= 12 ? 12 : 16;
}

// Wide layout in dwords: [kt][row pair][tid_in_g][row parity][half2 index].
[[nodiscard]] constexpr int wide_w86_offset(int tid, int row) noexcept {
    return (row / 2) * 16 + tid * 4 + (row & 1) * 2;
}

[[nodiscard]] constexpr bool mcap12_band(int M) noexcept {
    return M >= kMcap12MinM && M <= kMcap12MaxM;
}

// Wave-130A selector: identical to select_fast_kernel_mcap() unless
// (mcap12_enabled && dot2_m16_enabled && M in [9, 12]) -> kMcap12.
[[nodiscard]] constexpr int select_fast_kernel_mcap_mcap12(
    int M,
    bool use_hip_dot2,
    bool exact_mcap567,
    bool dot2_m16_enabled,
    bool mcap12_enabled) noexcept {
    if (mcap12_enabled && dot2_m16_enabled && use_hip_dot2 && mcap12_band(M)) return kMcap12;
    return select_fast_kernel_mcap(M, use_hip_dot2, exact_mcap567, dot2_m16_enabled);
}

// Wave-130A split-K selector (exl3_multi_splitk_f32_lds_kernel / exl3_splitk_f32_lds_kernel
// both dispatch through exl3_dispatch_hip_mcap): M in [9,12] -> 12 when enabled, else legacy 16.
[[nodiscard]] constexpr int select_splitk_mcap_mcap12(int M, bool use_hip_dot2, bool mcap12_enabled) noexcept {
    if (!use_hip_dot2) return 0;
    if (M > 8) return (mcap12_enabled && mcap12_band(M)) ? kMcap12 : kUnblockedMaxM;
    return select_fast_kernel_mcap(M, use_hip_dot2, true, true);
}

[[nodiscard]] constexpr std::size_t fused_out_lds_bytes(int mcap) noexcept {
    return (mcap > 0)
        ? (static_cast<std::size_t>(mcap) * static_cast<std::size_t>(kTileOutCols) * sizeof(float))
        : 0u;
}

// Verifies every array/LDS/row bound for `exl3_transposed_mma_fast_kernel<..., HIP_M_CAP=mcap>`.
[[nodiscard]] constexpr bool validate_mcap_bounds(
    int M,
    int mcap,
    int nw_cta,
    std::size_t lds_limit_bytes = kGfx1100CuLdsBytes) noexcept {
    if (mcap <= 0) return true;
    if (M < 2 || M > mcap || mcap > kUnblockedMaxM) return false;
    if (nw_cta != 4 && nw_cta != 8) return false;
    if (fused_out_lds_bytes(mcap) > lds_limit_bytes) return false;
    // Chunk-4 activation loop in exl3_hip_dot2_mcap_loop_pre covers [0, mcap) without OOB.
    // Chunk-4 activation loop in exl3_hip_dot2_mcap_loop_pre covers [0, mcap) without OOB.
    // Wave-130A: MCAP=12 is valid only inside its exact dispatch band M in [9, 12].
    if (mcap == kMcap12) return mcap12_band(M);
    return (mcap == 2 || mcap == 3 || mcap == 4 || mcap == 5 ||
            mcap == 6 || mcap == 7 || mcap == 8 || mcap == 16);
}

// Verifies the epilogue warp-stride loop `for (int m = warp_id; m < M; m += nw_cta)` visits
// every row [0..M-1] exactly once with 0 OOB accesses.
[[nodiscard]] constexpr bool verify_epilogue_row_coverage(int M, int nw_cta) noexcept {
    if (M < 1 || M > kUnblockedMaxM || (nw_cta != 4 && nw_cta != 8)) return false;
    bool seen[kUnblockedMaxM] = {};
    for (int w = 0; w < nw_cta; ++w) {
        for (int m = w; m < M; m += nw_cta) {
            if (m < 0 || m >= M || seen[m]) return false;
            seen[m] = true;
        }
    }
    for (int m = 0; m < M; ++m) {
        if (!seen[m]) return false;
    }
    return true;
}

}  // namespace hf::exl3_dot2_m16
