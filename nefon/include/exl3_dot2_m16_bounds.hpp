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
