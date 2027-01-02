#pragma once
// ============================================================================
// Wave-143-F: Elastic-16 Breakthrough Foundation — EXL3 M=13..16 Fused Single-Out
// + Residual + `routed_up` + `HAS_TAIL` Planner & CPU 0-ULP Oracle.
//
// Gate: NEFON_B4_EXL3_M16_FUSED (bool, default "0" => bit-identical to 99e7e6e).
// Pure C++20, header-only, zero HIP/CUDA deps, NO <regex>, namespace hf::nemochonk::w143f.
//
// Key Architectural Insight (verified against 99e7e6e):
//   In `moe_trellis_verify_internal.cuh:2141`, the ordered split-K kernel
//   `exl3_splitk_f32_lds_kernel<..., -12, ...>` enforces `HIP_M_CAP == 12` via
//   `static_assert`, AND already supports row-group tiling via `gridDim.z`
//   (`rows = (M + gridDim.z - 1) / gridDim.z`, disjoint `partials` & `done` slots).
//   For M in [13, 16], choosing `row_groups = 2` produces `rows_per_group` in {7, 8}:
//     * `rows_per_group <= 8 <= 12`  => ZERO extra register pressure (0/0 spills)!
//     * Max dynamic LDS = 2 * 1536 * 8 = 24,576 B <= 32,256 B (7,680 B slack)!
//     * All 12 Core v7.5-S trunk shapes (+ MTP 3072x6144 b4/b6) fit with `row_groups = 2`!
//     * Non-tail calls reuse the 12 existing 0/0-spill `CAP_MODE=-12, HAS_TAIL=false`
//       kernels with ZERO new kernel symbols!
//     * Tail-eligible `N == 3072` calls use `exl3_splitk_f32_lds_m16_tail_kernel<B, NT>`
//       (`HIP_M_CAP = 8`, 8 kernels for B in {4,5,6,8} x NT in {0,1}) with a disjoint
//       row-group join counter in `g_exl3_splitk_done[bank][row_groups * (N>>7) + blk128]`
//       that reduces `row_groups * (N>>7)` winners to EXACTLY `N>>7` (24) arrivals into
//       `WideResTail::arrivals` — matching `graph_tail_fusion.hpp::tb.total` verbatim!
//   Zero change to M <= 12 when gate is OFF or ON.  0 B extra persistent VRAM.
// ============================================================================
#include "env_compat.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include "nemochonk_w141_e_m12_tail_and_routed_up.hpp"
#include "wide_res_tail.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf::nemochonk::w143f {

// ---------------------------------------------------------------------------
// Gate & constants
// ---------------------------------------------------------------------------
inline bool enabled() {
    static const bool on = [] {
        const char* s = env::get("NEFON_B4_EXL3_M16_FUSED");
        return s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T');
    }();
    return on;
}

inline constexpr int kM16MinM = 13;
inline constexpr int kM16MaxM = exl3_dot2_m16::kUnblockedMaxM;  // 16
inline constexpr int kMaxRowCap = 8;                            // rows_per_group <= 8 (<= MCAP=12)
inline constexpr int kMinRowGroups = 2;                         // keeps rows_per_group <= 8 for M=13..16
inline constexpr int kMaxRowGroups = 4;                         // hard cap on gridDim.z tiling
inline constexpr int kMaxBlk128 = 4096;                         // EXL3_SPLITK_MAX_BLK128
inline constexpr std::size_t kScratchMaxBytes = 32ULL << 20;    // 32 MiB
inline constexpr std::size_t kMaxDynamicLdsBytes = exl3_dot2_m16::kWideSplitKDynamicBytes; // 32,256 B
inline constexpr int kTailArgIndex = 16;                        // Exl3SplitkKernelArgs::tail

// ---------------------------------------------------------------------------
// Telemetry (relaxed atomics, header-exposed; never touched on device paths).
// ---------------------------------------------------------------------------
inline std::atomic<std::uint64_t> w143f_m16_fused_calls{0};
inline std::atomic<std::uint64_t> w143f_m16_launches_saved{0};
inline std::atomic<std::uint64_t> w143f_m16_tail_calls{0};
inline std::atomic<std::uint64_t> w143f_m16_routed_up_calls{0};
inline std::atomic<std::uint64_t> w143f_m16_fallbacks{0};
inline std::atomic<std::uint64_t> w143f_m16_no_plan{0};

inline void note_fused_call(std::uint64_t saved, bool used_tail, bool routed_up) noexcept {
    w143f_m16_fused_calls.fetch_add(1, std::memory_order_relaxed);
    w143f_m16_launches_saved.fetch_add(saved, std::memory_order_relaxed);
    if (used_tail) w143f_m16_tail_calls.fetch_add(1, std::memory_order_relaxed);
    if (routed_up) w143f_m16_routed_up_calls.fetch_add(1, std::memory_order_relaxed);
}

inline void note_fallback(bool no_plan) noexcept {
    w143f_m16_fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (no_plan) w143f_m16_no_plan.fetch_add(1, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Shape inventory: all 12 Core v7.5-S trunk EXL3 shapes + MTP 3072x6144.
// (`lm_head` 147456x3072 b6 is listed explicitly as non-closable grid==1.)
// ---------------------------------------------------------------------------
struct ShapeSpec {
    int n;
    int k;
    int bits;
    bool closable;
    bool is_routed_up;
    int per_step;
    const char* name;
};

inline constexpr ShapeSpec kM16Shapes[] = {
    {256, 3072, 8, true, false, 16, "dsa_kv_256x3072_8b"},
    {768, 3072, 8, true, false, 28, "routed_down_768x3072_8b"},
    {3072, 768, 8, true, true, 28, "routed_up_3072x768_8b"},
    {1536, 3072, 4, true, false, 32, "gdp_wo_gate_1536x3072_4b"},
    {3072, 1536, 4, true, false, 32, "gdp_wo_3072x1536_4b"},
    {3072, 3072, 4, true, false, 32, "gdp_wq_3072x3072_4b"},
    {3072, 4096, 5, true, false, 36, "wo_w2_3072x4096_5b"},
    {3072, 12288, 5, true, false, 4, "dense_w2_3072x12288_5b"},
    {4096, 3072, 5, true, false, 36, "wq_w1_4096x3072_5b"},
    {4608, 3072, 4, true, false, 32, "gdp_wv_4608x3072_4b"},
    {9216, 3072, 4, true, false, 32, "gdp_wk_9216x3072_4b"},
    {12288, 3072, 5, true, false, 4, "dense_w1_12288x3072_5b"},
    {3072, 6144, 4, true, false, 1, "mtp_linear_3072x6144_4b"},
    {147456, 3072, 6, false, false, 1, "lm_head_147456x3072_6b"},
};
inline constexpr int kM16ShapeCount = static_cast<int>(sizeof(kM16Shapes) / sizeof(kM16Shapes[0]));
inline constexpr int kCoreTrunkClosableCount = 12;

// ---------------------------------------------------------------------------
// Predicates & grid helpers
// ---------------------------------------------------------------------------
[[nodiscard]] constexpr bool m16_band(int m) noexcept {
    return m >= kM16MinM && m <= kM16MaxM;
}

[[nodiscard]] constexpr bool is_routed_up(int n, int k) noexcept {
    return n == 3072 && k == 768;
}

// W137-C base 5 shapes.
[[nodiscard]] constexpr bool in_w137c_set(int n, int k) noexcept {
    return (n == 3072 && (k == 1536 || k == 4096 || k == 12288)) ||
           (k == 3072 && (n == 4096 || n == 12288));
}

// W140-D expansion shapes (including MTP 3072x6144 and 8-bit shapes).
[[nodiscard]] constexpr bool in_w140d_extra_set(int n, int k) noexcept {
    return (n == 3072 && (k == 6144 || k == 3072)) ||
           (n == 9216 && k == 3072) || (n == 4608 && k == 3072) || (n == 1536 && k == 3072) ||
           (n == 128 && k == 3072) || (n == 512 && k == 3072) ||
           (n == 768 && k == 3072) || (n == 256 && k == 3072);
}

[[nodiscard]] constexpr bool shape_ok(int n, int k) noexcept {
    return in_w137c_set(n, k) || in_w140d_extra_set(n, k) || is_routed_up(n, k);
}

// bpw 2..6 accepted on all closable shapes; bpw 8 accepted on W140-D extra + routed_up.
[[nodiscard]] constexpr bool bits_ok(int n, int k, int bits) noexcept {
    if (bits >= 2 && bits <= 6) return true;
    if (bits == 8) return in_w140d_extra_set(n, k) || is_routed_up(n, k);
    return false;
}

[[nodiscard]] constexpr bool window_exact(int width) noexcept {
    return width > 0 && (width % 64) == 0;
}

[[nodiscard]] constexpr int decode_grid(int n, int k, int target = 328) noexcept {
    if (n < 64 || k < 128) return 1;
    int grid = 1;
    while ((n / 64) * grid < target && grid < 16 && k / (32 * grid) >= 4) grid *= 2;
    return grid;
}

// Disjoint split-K counters: [0, row_groups * (N>>7))
// Disjoint row-group join counters (for HAS_TAIL): [row_groups * (N>>7), (row_groups+1) * (N>>7))
[[nodiscard]] constexpr bool rg_join_counters_ok(int n, int row_groups,
                                                 int max_blk128 = kMaxBlk128) noexcept {
    if (n < 128 || (n & 127) != 0 || row_groups <= 0 || max_blk128 <= 0) return false;
    const std::int64_t blks = n >> 7;
    return (static_cast<std::int64_t>(row_groups) + 1) * blks <= static_cast<std::int64_t>(max_blk128);
}

[[nodiscard]] constexpr int tail_join_counter_slot(int n, int row_groups, int blk128) noexcept {
    return row_groups * (n >> 7) + blk128;
}

[[nodiscard]] constexpr int tail_arrivals_posted(int n) noexcept {
    return (n >= 128 && (n & 127) == 0) ? (n >> 7) : 0;
}

// ---------------------------------------------------------------------------
// Planner (solve_m16 & exact forensic mirror diagnose_m16)
// ---------------------------------------------------------------------------
enum class PlanReject : std::uint8_t {
    kNone = 0,
    kNotActive,
    kNotAligned,
    kMBand,
    kBits,
    kShape,
    kGrid,
    kGridDiv,
    kWidth,
    kScratch,
    kCounters,
    kLds,
};

struct Plan {
    int grid = 0;
    int row_groups = 0;
    int rows_per_group = 0;
    int slice = 0;
    std::size_t lds = 0;
    std::size_t scratch_bytes = 0;
    bool routed_up = false;
    bool tail_eligible = false;
};

[[nodiscard]] constexpr Plan solve_m16(int m, int n, int k, int bits, int target,
                                       std::size_t cap, std::size_t scratch,
                                       bool aligned, bool active,
                                       int legacy_k_grid = 0) noexcept {
    if (!active || !aligned || !m16_band(m)) return {};
    if (!shape_ok(n, k) || !bits_ok(n, k, bits)) return {};

    const bool ru = is_routed_up(n, k);
    int grid = 0;
    if (ru) {
        grid = legacy_k_grid;
        if (grid <= 1) return {};
        if ((k & 127) != 0 || ((k >> 7) % grid) != 0) return {};
    } else {
        grid = decode_grid(n, k, target);
        if (grid <= 1) return {};
        if ((k % (16 * grid)) != 0) return {};
    }

    const int width = k / grid;
    if (!window_exact(width)) return {};
    if (scratch > kScratchMaxBytes) scratch = kScratchMaxBytes;
    const std::size_t need_scratch =
        sizeof(float) * static_cast<std::size_t>(grid) *
        static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    if (scratch < need_scratch) return {};

    const int slice = (width + 127) & ~127;
    if (cap > kMaxDynamicLdsBytes) cap = kMaxDynamicLdsBytes;

    bool any_counter_ok = false;
    for (int groups = kMinRowGroups; groups <= kMaxRowGroups; ++groups) {
        const int rows = (m + groups - 1) / groups;
        if (rows > kMaxRowCap) continue;
        if (!rg_join_counters_ok(n, groups, kMaxBlk128)) continue;
        any_counter_ok = true;
        const std::size_t bytes =
            2u * static_cast<std::size_t>(slice) * static_cast<std::size_t>(rows);
        if (bytes <= cap) {
            const bool tail_ok =
                (n == kWideResTailH) &&
                ((k & 127) == 0) &&
                hf::nemochonk::w141e::ordered_tail_bits(bits);
            return Plan{grid, groups, rows, slice, bytes, need_scratch, ru, tail_ok};
        }
    }
    (void)any_counter_ok;
    return {};
}

[[nodiscard]] constexpr PlanReject diagnose_m16(int m, int n, int k, int bits, int target,
                                                std::size_t cap, std::size_t scratch,
                                                bool aligned, bool active,
                                                int legacy_k_grid = 0) noexcept {
    if (!active) return PlanReject::kNotActive;
    if (!aligned) return PlanReject::kNotAligned;
    if (!m16_band(m)) return PlanReject::kMBand;
    if (!shape_ok(n, k)) return PlanReject::kShape;
    if (!bits_ok(n, k, bits)) return PlanReject::kBits;

    const bool ru = is_routed_up(n, k);
    int grid = 0;
    if (ru) {
        grid = legacy_k_grid;
        if (grid <= 1) return PlanReject::kGrid;
        if ((k & 127) != 0 || ((k >> 7) % grid) != 0) return PlanReject::kGridDiv;
    } else {
        grid = decode_grid(n, k, target);
        if (grid <= 1) return PlanReject::kGrid;
        if ((k % (16 * grid)) != 0) return PlanReject::kGridDiv;
    }

    const int width = k / grid;
    if (!window_exact(width)) return PlanReject::kWidth;
    if (scratch > kScratchMaxBytes) scratch = kScratchMaxBytes;
    const std::size_t need_scratch =
        sizeof(float) * static_cast<std::size_t>(grid) *
        static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    if (scratch < need_scratch) return PlanReject::kScratch;

    const int slice = (width + 127) & ~127;
    if (cap > kMaxDynamicLdsBytes) cap = kMaxDynamicLdsBytes;

    bool any_counter_ok = false;
    for (int groups = kMinRowGroups; groups <= kMaxRowGroups; ++groups) {
        const int rows = (m + groups - 1) / groups;
        if (rows > kMaxRowCap) continue;
        if (!rg_join_counters_ok(n, groups, kMaxBlk128)) continue;
        any_counter_ok = true;
        const std::size_t bytes =
            2u * static_cast<std::size_t>(slice) * static_cast<std::size_t>(rows);
        if (bytes <= cap) return PlanReject::kNone;
    }
    return any_counter_ok ? PlanReject::kLds : PlanReject::kCounters;
}

// ---------------------------------------------------------------------------
// HAS_TAIL eligibility for M in [13, 16] with row-group join barrier.
// ---------------------------------------------------------------------------
struct TailM16Query {
    int m = 0;
    int n = 0;
    int k = 0;
    int row_groups = 0;
    int bits = 0;
    bool add_to_y_possible = false;
    bool tail_fusion_env = false;
    bool gate_on = false;
};

[[nodiscard]] constexpr bool ordered_tail_m16_dispatch(const TailM16Query& q) noexcept {
    if (!q.gate_on || !q.tail_fusion_env) return false;
    if (!m16_band(q.m)) return false;
    if (q.n != kWideResTailH) return false;
    if (q.k < 128 || (q.k & 127) != 0) return false;
    if (q.row_groups < 1 || q.row_groups > kMaxRowGroups) return false;
    if (!rg_join_counters_ok(q.n, q.row_groups, kMaxBlk128)) return false;
    if (!hf::nemochonk::w141e::ordered_tail_bits(q.bits)) return false;
    if (q.add_to_y_possible) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Residual / early-stop dispatch classification (mirrors w139a::classify for M=13..16).
// ---------------------------------------------------------------------------
enum class ResidualDispatch : std::uint8_t {
    kNotBand = 0,
    kFallbackLimited,
    kFallbackAddToY,
    kFallbackEarlyStop,
    kTryPath,
};

[[nodiscard]] constexpr ResidualDispatch classify_m16_dispatch(
    int m, bool gate_on, bool limited, bool add_to_y, bool has_early_stop,
    bool residual_fused) noexcept {
    if (!m16_band(m) || !gate_on) return ResidualDispatch::kNotBand;
    if (limited) return ResidualDispatch::kFallbackLimited;
    if (add_to_y && !residual_fused) return ResidualDispatch::kFallbackAddToY;
    if (has_early_stop && !residual_fused) return ResidualDispatch::kFallbackEarlyStop;
    return ResidualDispatch::kTryPath;
}

// Legacy launches spent on a single-out M=13..16 call missing the fused ordered kernel.
// When `routed_up` misses into prefill, WHT-in + prefill fused-reduce = 2 launches;
// other split-K shapes miss to WHT-in + split-K + reduce = 3 (or 2 when folded / grid==1).
[[nodiscard]] constexpr int legacy_single_launches(int n, int k, bool lora_tail_folded,
                                                   bool routed_up_prefill_folded = true) noexcept {
    if (is_routed_up(n, k)) return routed_up_prefill_folded ? 2 : 3;
    if (decode_grid(n, k) == 1) return 2;
    return lora_tail_folded ? 2 : 3;
}

// Total launches saved per steady-state verify step across all 12 Core v7.5-S trunk shapes.
[[nodiscard]] constexpr int trunk_launches_saved_per_step(bool lora_tail_folded = false) noexcept {
    int saved = 0;
    for (int i = 0; i < kM16ShapeCount; ++i) {
        const ShapeSpec& s = kM16Shapes[i];
        if (!s.closable) continue;
        if (s.n == 3072 && s.k == 6144) continue;  // MTP linear counted separately
        saved += s.per_step * (legacy_single_launches(s.n, s.k, lora_tail_folded, true) - 1);
    }
    return saved;
}

}  // namespace hf::nemochonk::w143f

// ---------------------------------------------------------------------------
// Host-only 0-ULP CPU oracle covering M=13..16 row-group tiling, split-K
// arrival permutations, row-group join barrier arrival count, and residual add.
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)
namespace hf::nemochonk::w143f::oracle {

inline void rotate128(float* a) noexcept {
    for (int d = 1; d < 128; d *= 2) {
        for (int i = 0; i < 128; ++i) {
            if (!(i & d)) {
                const float x = a[i], y = a[i + d];
                a[i] = x + y;
                a[i + d] = x - y;
            }
        }
    }
}

inline float dot(const float* a, const float* w, int count) noexcept {
    float s = 0.0f;
    for (int i = 0; i < count; ++i) s += a[i] * w[i];
    return s;
}

inline std::vector<float> gemv_legacy(const std::vector<float>& x, const std::vector<float>& wcol,
                                      int m, int k, int grid) {
    std::vector<float> staged = x;
    for (int i = 0; i < m * k; i += 128) rotate128(staged.data() + i);
    const int width = k / grid;
    std::vector<float> out(static_cast<std::size_t>(m), 0.0f);
    for (int r = 0; r < m; ++r) {
        float ref = 0.0f;
        for (int s = 0; s < grid; ++s) {
            ref += dot(staged.data() + static_cast<std::size_t>(r) * k + static_cast<std::size_t>(s) * width,
                       wcol.data() + static_cast<std::size_t>(s) * width, width);
        }
        out[static_cast<std::size_t>(r)] = ref;
    }
    return out;
}

inline std::vector<float> gemv_m16_fused(const std::vector<float>& x, const std::vector<float>& wcol,
                                         int m, int k, const Plan& p,
                                         const std::vector<int>& arrival,
                                         int* out_tail_arrivals = nullptr,
                                         int n_for_tail = 0) {
    const int rows = (m + p.row_groups - 1) / p.row_groups;
    const int width = k / p.grid;
    std::vector<float> lds(static_cast<std::size_t>(rows) * static_cast<std::size_t>(p.slice));
    std::vector<float> partials(static_cast<std::size_t>(p.grid) * static_cast<std::size_t>(m));
    std::vector<float> out(static_cast<std::size_t>(m), 0.0f);

    const int n_blks = (n_for_tail >= 128 && (n_for_tail & 127) == 0) ? (n_for_tail >> 7) : 0;
    std::vector<int> rg_join(static_cast<std::size_t>(n_blks), 0);
    int tail_posts = 0;

    for (int rg = 0; rg < p.row_groups; ++rg) {
        const int first = rg * rows;
        if (first >= m) continue;
        const int count = std::min(rows, m - first);
        for (const int s : arrival) {
            const int start = s * width;
            const int block = start & ~127;
            if (!(block + p.slice <= k && start + width <= block + p.slice)) return {};
            for (int r = 0; r < count; ++r) {
                float* row = lds.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(p.slice);
                std::copy_n(x.data() + static_cast<std::size_t>(first + r) * k + block, p.slice, row);
                for (int i = 0; i < p.slice; i += 128) rotate128(row + i);
                partials[static_cast<std::size_t>(first) * p.grid +
                         static_cast<std::size_t>(s) * count + r] =
                    dot(row + (start - block), wcol.data() + start, width);
            }
        }
        for (int r = 0; r < count; ++r) {
            float got = 0.0f;
            for (int s = 0; s < p.grid; ++s) {
                got += partials[static_cast<std::size_t>(first) * p.grid +
                                static_cast<std::size_t>(s) * count + r];
            }
            out[static_cast<std::size_t>(first + r)] = got;
        }
        for (int b = 0; b < n_blks; ++b) {
            if (++rg_join[static_cast<std::size_t>(b)] == p.row_groups) {
                rg_join[static_cast<std::size_t>(b)] = 0;
                ++tail_posts;
            }
        }
    }
    if (out_tail_arrivals) *out_tail_arrivals = tail_posts;
    return out;
}

inline void apply_residual(std::vector<float>& y, const std::vector<float>& residual, bool add_to_y) {
    if (!add_to_y || y.size() != residual.size()) return;
    for (std::size_t i = 0; i < y.size(); ++i) y[i] += residual[i];
}

}  // namespace hf::nemochonk::w143f::oracle
#endif  // !__HIP_DEVICE_COMPILE__
