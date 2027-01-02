#pragma once
#include "env_compat.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include <atomic>
#include <cstddef>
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

// Wave-139-A: per-reason fallback breakdown (lightweight, fast-path is just the
// existing try/return; only the fallback path increments one reason bucket).
struct FallbackReasons {
    std::atomic<std::uint64_t> limited{0};       // scratch limit active (prefill)
    std::atomic<std::uint64_t> add_to_y{0};       // residual-add requested (gate off)
    std::atomic<std::uint64_t> d_early_stop{0};   // early-stop requested (gate off)
    std::atomic<std::uint64_t> not_ready{0};      // runtime mode/cap/dot2 not ready
    std::atomic<std::uint64_t> no_plan{0};        // solve() empty (shape/align/bits/grid/scratch/lds)
};
inline FallbackReasons b4_exl3_single_m12_fallback_reasons{};

inline void record_fallback(std::atomic<std::uint64_t>& reason) {
    reason.fetch_add(1, std::memory_order_relaxed);
    b4_exl3_single_m12_fallbacks.fetch_add(1, std::memory_order_relaxed);
}

enum class PlanReject : std::uint8_t {
    kNone = 0,
    kNotActive,
    kNotAligned,
    kMBand,
    kBits,
    kShape,
    kGrid,
    kDivScratch, // k_grid divisibility or partials scratch too small
    kWidth,
    kLds,
};

enum class TryFail : std::uint8_t {
    kNone = 0,
    kNotReady, // runtime mode/cap/dot2 gate
    kNoPlan,   // solve() returned empty
};

struct Plan {
    int grid = 0;
    int row_groups = 0;
    int slice = 0;
    std::size_t lds = 0;
};

using ShapePred = bool (*)(int n, int k);

// Preserve the decode kernel's K/16 partition, even when a split cuts a WHT block.
// In that case both neighbors rotate the entire boundary block in private LDS.
// Wave-140-D: `extra` (nullptr = legacy W137-C behaviour, bit-identical) may widen the
// (N, K) whitelist; every other gate (band/grid/divisibility/scratch/width/LDS) is shared.
// 8 bpw is accepted only for an `extra` shape (never for the W137-C set), so the gate-OFF
// planner keeps rejecting bits > 6 exactly as before.
constexpr Plan solve(int m, int n, int k, int bits, int target, std::size_t cap,
                     std::size_t scratch, bool aligned, bool active, ShapePred extra = nullptr) {
    if (!active || !aligned || !exl3_dot2_m16::mcap12_band(m) ||
        !((bits >= 2 && bits <= 6) || (bits == 8 && extra && extra(n, k))) ||
        !((n == 3072 && (k == 1536 || k == 4096 || k == 12288)) ||
          (k == 3072 && (n == 4096 || n == 12288)) || (extra && extra(n, k)))) return {};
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

// Forensic mirror of solve(): returns the exact first rejection reason (or kNone).
// Must agree with solve() — enforced by the W139-A (extra=nullptr) and W140-D CPU tests.
constexpr PlanReject diagnose(int m, int n, int k, int bits, int target, std::size_t cap,
                              std::size_t scratch, bool aligned, bool active, ShapePred extra = nullptr) {
    if (!active) return PlanReject::kNotActive;
    if (!aligned) return PlanReject::kNotAligned;
    if (!exl3_dot2_m16::mcap12_band(m)) return PlanReject::kMBand;
    if (!((bits >= 2 && bits <= 6) || (bits == 8 && extra && extra(n, k)))) return PlanReject::kBits;
    if (!((n == 3072 && (k == 1536 || k == 4096 || k == 12288)) ||
          (k == 3072 && (n == 4096 || n == 12288)) || (extra && extra(n, k)))) return PlanReject::kShape;
    int grid = 1;
    while ((n / 64) * grid < target && grid < 16 && k / (32 * grid) >= 4) grid *= 2;
    if (grid == 1) return PlanReject::kGrid;
    if (k % (16 * grid) || scratch < sizeof(float) * (std::size_t)grid * m * n) return PlanReject::kDivScratch;
    const int width = k / grid;
    if (width % 64) return PlanReject::kWidth;
    const int slice = (width + 127) & ~127;
    if (cap > exl3_dot2_m16::kWideSplitKDynamicBytes) cap = exl3_dot2_m16::kWideSplitKDynamicBytes;
    for (int groups : {1, 2}) {
        const std::size_t bytes = 2u * slice * ((m + groups - 1) / groups);
        if (bytes <= cap) return PlanReject::kNone;
    }
    return PlanReject::kLds;
}

} // namespace hf::nemochonk::w137c
