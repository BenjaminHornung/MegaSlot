#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hf::nemochonk::wideres_mall_tile {

// RX 7900 XTX (gfx1100) Infinity Cache (MALL) capacity: 96 MiB (6 x 16 MiB).
inline constexpr size_t kMallCapacityBytes = 96ULL << 20;

// Maximum rows per WideRes sub-tile under NEFON_PREFILL_WIDERES_MALL_TILE=1.
// For Core v7.5-S (H=3072, R=3):
//   FP24 (3 B/elem): 2048 * 3072 * 3 * 3 B =  54.00 MiB <= 96.00 MiB MALL
//   FP32 (4 B/elem): 2048 * 3072 * 3 * 4 B =  72.00 MiB <= 96.00 MiB MALL
// vs untiled SB=4096:
//   FP24: 108.00 MiB > 96.00 MiB (cyclical LRU 0%-hit thrash!)
//   FP32: 144.00 MiB > 96.00 MiB
inline constexpr int kWideResMallMaxTileRows = 2048;

inline constexpr size_t wideres_row_bytes(int H, int num_res, bool fp24) noexcept {
    if (H <= 0 || num_res <= 0) return 0ULL;
    const size_t elem_b = fp24 ? 3ULL : 4ULL;
    const size_t h = static_cast<size_t>(H);
    const size_t r = static_cast<size_t>(num_res);
    if (h > (std::numeric_limits<size_t>::max() / r)) return 0ULL;
    const size_t rh = r * h;
    if (rh > (std::numeric_limits<size_t>::max() / elem_b)) return 0ULL;
    return rh * elem_b;
}

inline constexpr size_t wideres_working_set_bytes(
    int rows, int H, int num_res, bool fp24) noexcept {
    if (rows <= 0) return 0ULL;
    const size_t row_b = wideres_row_bytes(H, num_res, fp24);
    if (row_b == 0ULL) return 0ULL;
    const size_t m = static_cast<size_t>(rows);
    if (m > (std::numeric_limits<size_t>::max() / row_b)) {
        return std::numeric_limits<size_t>::max();
    }
    return m * row_b;
}

// Returns 0 when tiling is disabled (caller runs the legacy untiled launch).
// When enabled, returns a positive row cap <= kWideResMallMaxTileRows whose
// WideRes working set fits strictly inside kMallCapacityBytes (96 MiB).
inline constexpr int resolve_wideres_mall_tile_rows(
    int H,
    int num_res,
    bool fp24,
    bool enabled,
    int requested_max_rows = kWideResMallMaxTileRows) noexcept {
    if (!enabled) return 0;
    const size_t row_b = wideres_row_bytes(H, num_res, fp24);
    if (row_b == 0ULL) return 0;
    const int req = (requested_max_rows > 0)
        ? std::min(requested_max_rows, kWideResMallMaxTileRows)
        : kWideResMallMaxTileRows;
    const size_t max_fit_u = kMallCapacityBytes / row_b;
    if (max_fit_u == 0ULL) return 1;
    const int max_fit = (max_fit_u > static_cast<size_t>(req))
        ? req
        : static_cast<int>(max_fit_u);
    if (max_fit >= 64) {
        return max_fit & ~63;
    }
    return max_fit;
}

struct WideResTileRange {
    int row_off = 0;   // starting row in [0, total_rows)
    int rows = 0;      // tile height in [1, max_tile_rows]
    int read_rows = 0; // rows within this tile that also need trailing norm reads [0, rows]
};

// Splits [0, total_rows) into contiguous row-independent tiles of <= max_tile_rows.
// Semantics of read_lim:
//   read_lim < 0  => read all total_rows (tile.read_rows == tile.rows for every tile)
//   read_lim == 0 => write-only / no trailing read (tile.read_rows == 0 for every tile)
//   read_lim > 0  => read only [0, min(read_lim, total_rows))
// When max_tile_rows <= 0 or total_rows <= max_tile_rows, emits exactly one tile.
template <typename Fn>
inline void for_each_wideres_mall_tile(
    int total_rows, int read_lim, int max_tile_rows, Fn&& fn) {
    if (total_rows <= 0) return;
    const int step = (max_tile_rows > 0 && max_tile_rows < total_rows)
        ? max_tile_rows
        : total_rows;
    const int eff_read_lim = (read_lim < 0)
        ? total_rows
        : std::min(read_lim, total_rows);
    for (int off = 0; off < total_rows; off += step) {
        const int rows = std::min(step, total_rows - off);
        const int rem_read = eff_read_lim - off;
        const int read_rows = (rem_read <= 0) ? 0 : std::min(rows, rem_read);
        fn(WideResTileRange{off, rows, read_rows});
    }
}

} // namespace hf::nemochonk::wideres_mall_tile
