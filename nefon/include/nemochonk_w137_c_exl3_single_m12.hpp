#pragma once
#include "env_compat.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include <atomic>
#include <cstdint>

namespace hf::nemochonk::w137c {

inline bool enabled() {
    static const bool on = [] {
        const char* s = env::get("NEFON_B4_EXL3_SINGLE_M12_FUSED");
        return s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T');
    }();
    return on;
}

inline std::atomic<std::uint64_t> b4_exl3_single_m12_fused_calls{0};
inline std::atomic<std::uint64_t> b4_exl3_single_m12_launches_saved{0};
inline std::atomic<std::uint64_t> b4_exl3_single_m12_fallbacks{0};

struct Plan {
    int grid = 0;
    int row_groups = 0;
    int slice = 0;
    std::size_t lds = 0;
};

// Preserve the decode kernel's K/16 partition, even when a split cuts a WHT block.
// In that case both neighbors rotate the entire boundary block in private LDS.
constexpr Plan solve(int m, int n, int k, int bits, int target, std::size_t cap,
                     std::size_t scratch, bool aligned, bool active) {
    if (!active || !aligned || !exl3_dot2_m16::mcap12_band(m) || bits < 2 || bits > 6 ||
        !((n == 3072 && (k == 1536 || k == 4096 || k == 12288)) ||
          (k == 3072 && (n == 4096 || n == 12288)))) return {};
    int grid = 1;
    while ((n / 64) * grid < target && grid < 16 && k / (32 * grid) >= 4) grid *= 2;
    if (grid == 1 || k % (16 * grid) || scratch < sizeof(float) * grid * m * n) return {};
    const int width = k / grid;
    if (width % 64) return {};
    const int slice = (width + 127) & ~127;
    if (cap > exl3_dot2_m16::kWideSplitKDynamicBytes) cap = exl3_dot2_m16::kWideSplitKDynamicBytes;
    // Tile rows before changing the floating-point reduction tree (dense w1).
    for (int groups : {1, 2}) {
        const std::size_t bytes = 2u * slice * ((m + groups - 1) / groups);
        if (bytes <= cap) return {grid, groups, slice, bytes};
    }
    return {};
}

} // namespace hf::nemochonk::w137c
