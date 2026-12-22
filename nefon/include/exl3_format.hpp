#pragma once

#include <cstdint>

namespace hf {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HF_EXL3_HD __host__ __device__
#else
#define HF_EXL3_HD
#endif

// EXL3 bitrate encoding (`k_code`):
//   Integer bitrates:   1, 2, 3, 4, 5, 6, 8  (tile_u16 = 16 * k_code)
//   Half-bit bitrates:  15 (1.5 bpw), 25 (2.5 bpw), 35 (3.5 bpw) — mul1 codebook only
//                       tile_u16 = 24 / 40 / 56, tile_u32 = 12 / 20 / 28, tile_bytes = 48 / 80 / 112.
HF_EXL3_HD constexpr bool exl3_is_half_bit_code(int k_code) noexcept {
    return k_code == 15 || k_code == 25 || k_code == 35;
}

HF_EXL3_HD constexpr bool exl3_is_valid_k_code(int k_code) noexcept {
    return k_code == 1 || k_code == 2 || k_code == 3 || k_code == 4 ||
           k_code == 5 || k_code == 6 || k_code == 8 ||
           k_code == 15 || k_code == 25 || k_code == 35;
}

// Integer floor KA for half-bit code (15->1, 25->2, 35->3), else 0.
HF_EXL3_HD constexpr int exl3_half_ka(int k_code) noexcept {
    return (k_code == 15) ? 1 : ((k_code == 25) ? 2 : ((k_code == 35) ? 3 : 0));
}

// Half-bit units (2 * bpw): 1->2, 1.5->3, 2->4, 2.5->5, 3->6, 3.5->7, 4->8, 5->10, 6->12, 8->16.
HF_EXL3_HD constexpr int exl3_k2_from_code(int k_code) noexcept {
    return exl3_is_half_bit_code(k_code) ? (k_code / 5) : (2 * k_code);
}

// Number of uint16 elements per 16x16 (256-weight) trellis tile.
HF_EXL3_HD constexpr int exl3_tile_u16(int k_code) noexcept {
    return exl3_is_half_bit_code(k_code) ? (8 * (k_code / 5)) : (16 * k_code);
}

// Number of uint32 elements per 16x16 (256-weight) trellis tile.
HF_EXL3_HD constexpr int exl3_tile_u32(int k_code) noexcept {
    return exl3_is_half_bit_code(k_code) ? (4 * (k_code / 5)) : (8 * k_code);
}

// Number of bytes per 16x16 (256-weight) trellis tile.
HF_EXL3_HD constexpr int exl3_tile_bytes(int k_code) noexcept {
    return exl3_tile_u16(k_code) * 2;
}

// Bits per weight as float (e.g., 25 -> 2.5f).
HF_EXL3_HD constexpr float exl3_bpw_from_code(int k_code) noexcept {
    return exl3_is_half_bit_code(k_code)
        ? (0.5f * static_cast<float>(k_code / 5))
        : static_cast<float>(k_code);
}

// Map packed tile last dimension (`tile_u16`) to `k_code`; returns 0 if unsupported/invalid.
HF_EXL3_HD constexpr int exl3_code_from_tile_u16(int tile_u16) noexcept {
    if (tile_u16 == 24) return 15;
    if (tile_u16 == 40) return 25;
    if (tile_u16 == 56) return 35;
    if (tile_u16 > 0 && (tile_u16 % 16) == 0) {
        const int k = tile_u16 / 16;
        return exl3_is_valid_k_code(k) ? k : 0;
    }
    return 0;
}

// Safe 64-bit mask bit for `k_code` (supports 1..8 and 15/25/35 with zero UB).
HF_EXL3_HD constexpr uint64_t exl3_bits_mask_bit(int k_code) noexcept {
    return (k_code >= 0 && k_code < 64) ? (uint64_t{1} << k_code) : uint64_t{0};
}

#undef HF_EXL3_HD

} // namespace hf
