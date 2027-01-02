#pragma once
// ============================================================================
// Wave-140-D: EXL3 `no_plan` closure + fused multi-out mixed-bundle singleton collapse.
//
// Pillar 1 (single-out): W137-C only accepted 5 unique (N, K) shapes.  Every other
// single-out EXL3 call with M in [9, 12] fell back with PlanReject::kShape (no_plan) to
// the 3-launch legacy (WHT-in + exl3_transposed_mma_fast_kernel split-K + reduce).
// W140-D widens the whitelist to every Core v7.5-S EXL3 single-out shape whose legacy
// dispatch is a split-K (decode_grid > 1); all other solve() gates stay shared, so the
// ordered kernel reproduces the legacy split schedule exactly (0-ULP, as W137-C/W139-A).
//
// Pillar 2 (multi-out): uniform 2/3/4-out bundles are ALREADY one launch (mode-2 full
// fusion).  The only avoidable launches in the multi path are the singletons of a
// mixed-(bits, K) bundle when NEFON_EXL3_MULTI_LDS_WHT=0 (legacy: WHT-in + split-K +
// reduce = 3 launches).  W140-D routes such singletons through the same ordered kernel
// (0-ULP vs. that legacy path) and leaves every uniform sub-bundle on the untouched
// legacy recursion.  With NEFON_EXL3_MULTI_LDS_WHT=1 the legacy singleton is already a
// (non-ordered) 1-launch kernel, so W140-D stays out of the way (bit-identical).
//
// Gate: NEFON_B4_EXL3_FUSED_EXPAND_MULTI (default "0" => bit-identical to db6cfe6).
// Header-only, pure C++20, no HIP/CUDA dependency.  The CPU oracle is host-only.
// ============================================================================
#include "env_compat.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf::nemochonk::w140d {

inline bool enabled() {
    static const bool on = [] {
        const char* s = env::get("NEFON_B4_EXL3_FUSED_EXPAND_MULTI");
        return s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T');
    }();
    return on;
}

// ---------------------------------------------------------------------------
// Telemetry (atomic, header-exposed; relaxed ordering, never on a device path).
// ---------------------------------------------------------------------------
// Pillar 1: ordered 1-launch single-out launches whose shape is OUTSIDE the W137-C set
// (W137-C shapes keep their own b4_exl3_single_m12_* accounting).
inline std::atomic<std::uint64_t> w140d_single_expand_calls{0};
// Pillar 2: mixed bundles collapsed (each: >= 1 singleton moved from the 3-launch legacy
// path to the ordered 1-launch kernel; uniform sub-bundles untouched).
inline std::atomic<std::uint64_t> w140d_multi_fused_calls{0};
// Sum of legacy launches avoided by both pillars (2 per expanded single-out / singleton,
// 1 when the LoRA-tail legacy already folded the reduce).
inline std::atomic<std::uint64_t> w140d_launches_saved{0};
// Pillar 2 only: mixed bundle that could NOT be collapsed (ineligible singleton) and was
// handed back to the legacy whole-bundle path (bit-identical).
inline std::atomic<std::uint64_t> w140d_fallbacks{0};
// Pillar 1 forensics: ordered-path no_plan events with the W140-D gate ON ...
inline std::atomic<std::uint64_t> w140d_single_no_plan{0};
// ... of which decode_grid == 1 (large-N K1 fast path: legacy is WHT-in + K1 = 2 launches,
// identical to the M<=8 lm_head path; not closable by the ordered kernel).
inline std::atomic<std::uint64_t> w140d_grid1_k1_legacy{0};

enum class ShapeId : std::uint8_t {
    kOther = 0,
    // W137-C set (5 unique pairs).
    kW137cGdpWo,      // 3072 x 1536  (GDP o_proj, 4b)
    kW137cWo4096,     // 3072 x 4096  (DSA o_proj 5b, shexp_w2 5b, MTP wo)
    kW137cW1x4096,    // 4096 x 3072  (DSA wq 5b, shexp_w1 5b, MTP wq)
    kW137cDenseW1,    // 12288 x 3072 (dense ffn w1, 5b)
    kW137cDenseW2,    // 3072 x 12288 (dense ffn w2, 5b)
    // W140-D expansion (Core v7.5-S single-out shapes with decode_grid > 1 and a 64-aligned width).
    kMtpLinear,       // 3072 x 6144  (MTP mtp_linear, 6b; kShape in the W137-C planner)
    kGdpWq,           // 3072 x 3072  (GDP wq, 4b)
    kGdpWk,           // 9216 x 3072  (GDP wk, 4b)
    kGdpWv,           // 4608 x 3072  (GDP wv, 4b)
    kGdpWoGate,       // 1536 x 3072  (GDP wo_gate, 4b)
    kKv256,           // 256 x 3072   (DSA/MTP wk+wv, 8b -> ordered B=8)
    kMtpIdxWk,        // 128 x 3072   (MTP indexer wk)
    kIdxWqBGate,      // 512 x 3072   (MTP indexer wq_b, MTP router gate)
    kRoutedDown,      // 768 x 3072   (routed_expert_down_proj 8b -> ordered B=8; the dominant live no_plan)
    // Not closable.
    kRoutedUp,        // 3072 x 768   (routed_expert_up_proj 8b: width 96 -> kWidth)
    kLmHead,          // 147456 x 3072 (decode_grid == 1 -> K1 fast kernel)
    kCount
};
inline constexpr std::size_t kShapeCount = static_cast<std::size_t>(ShapeId::kCount);

struct NoPlanShapes {
    std::atomic<std::uint64_t> by_shape[kShapeCount];
};
inline NoPlanShapes w140d_no_plan_shapes{};

constexpr ShapeId shape_id(int n, int k) noexcept {
    struct Entry { int n; int k; ShapeId id; };
    constexpr Entry table[] = {
        {3072, 1536, ShapeId::kW137cGdpWo},   {3072, 4096, ShapeId::kW137cWo4096},
        {4096, 3072, ShapeId::kW137cW1x4096}, {12288, 3072, ShapeId::kW137cDenseW1},
        {3072, 12288, ShapeId::kW137cDenseW2}, {3072, 6144, ShapeId::kMtpLinear},
        {3072, 3072, ShapeId::kGdpWq},        {9216, 3072, ShapeId::kGdpWk},
        {4608, 3072, ShapeId::kGdpWv},        {1536, 3072, ShapeId::kGdpWoGate},
        {256, 3072, ShapeId::kKv256},         {128, 3072, ShapeId::kMtpIdxWk},
        {512, 3072, ShapeId::kIdxWqBGate},    {3072, 768, ShapeId::kRoutedUp},
        {768, 3072, ShapeId::kRoutedDown},    {147456, 3072, ShapeId::kLmHead},
    };
    for (const Entry& e : table) {
        if (e.n == n && e.k == k) return e.id;
    }
    return ShapeId::kOther;
}

constexpr const char* shape_name(ShapeId id) noexcept {
    switch (id) {
        case ShapeId::kW137cGdpWo:   return "gdp_wo_3072x1536";
        case ShapeId::kW137cWo4096:  return "wo_w2_3072x4096";
        case ShapeId::kW137cW1x4096: return "wq_w1_4096x3072";
        case ShapeId::kW137cDenseW1: return "dense_w1_12288x3072";
        case ShapeId::kW137cDenseW2: return "dense_w2_3072x12288";
        case ShapeId::kMtpLinear:    return "mtp_linear_3072x6144";
        case ShapeId::kGdpWq:        return "gdp_wq_3072x3072";
        case ShapeId::kGdpWk:        return "gdp_wk_9216x3072";
        case ShapeId::kGdpWv:        return "gdp_wv_4608x3072";
        case ShapeId::kGdpWoGate:    return "gdp_wo_gate_1536x3072";
        case ShapeId::kKv256:        return "kv_256x3072";
        case ShapeId::kMtpIdxWk:     return "mtp_idx_wk_128x3072";
        case ShapeId::kIdxWqBGate:   return "idx_wq_b_gate_512x3072";
        case ShapeId::kRoutedUp:     return "routed_up_3072x768";
        case ShapeId::kRoutedDown:   return "routed_down_768x3072";
        case ShapeId::kLmHead:       return "lm_head_147456x3072";
        default:                    return "other";
    }
}

// The 5 unique W137-C pairs (kept in sync with w137c::solve's literal whitelist).
constexpr bool in_w137c_set(int n, int k) noexcept {
    return (n == 3072 && (k == 1536 || k == 4096 || k == 12288)) ||
           (k == 3072 && (n == 4096 || n == 12288));
}

// W140-D whitelist extension (ShapePred for w137c::solve/diagnose).  Every entry is a
// Core v7.5-S EXL3 single-out shape with N % 128 == 0, K % 128 == 0, decode_grid(N, K, 328) > 1
// on gfx1100 (96 CUs) and a 64-aligned split width, so its legacy dispatch at M in [9, 12] is
// WHT-in + split-K + reduce and the ordered kernel reproduces that split schedule exactly.
// 8-bit entries (routed_down 768 x 3072 = the dominant live no_plan source: one call per MoE
// layer per verify step; dsa/mtp wk+wv 256 x 3072) are accepted at bpw 8 only here and add the
// ordered B=8 instantiation (exl3_splitk_f32_lds_kernel<8, 8, true, false, NT, true, ..., -12>).
// Deliberately absent (stay on legacy; ShapeId keeps them for telemetry):
//   - lm_head 147456 x 3072: decode_grid == 1 -> K1 fast kernel (2 launches, same as M<=8).
//   - routed_up 3072 x 768: decode_grid == 8 -> width 96 (not 64-aligned) => kWidth; the
//     legacy kernel tolerates the 96-wide slice (pre-rotated rows), the ordered LDS window
//     cannot (W84 fused split-K keeps it at 2 launches).
constexpr bool extra_shape_ok(int n, int k) noexcept {
    return (n == 3072 && (k == 6144 || k == 3072)) ||
           (n == 9216 && k == 3072) || (n == 4608 && k == 3072) || (n == 1536 && k == 3072) ||
           (n == 128 && k == 3072) || (n == 512 && k == 3072) ||
           (n == 768 && k == 3072) || (n == 256 && k == 3072);
}

// ---------------------------------------------------------------------------
// Pillar 1 planner (delegates to w137c::solve so the grid/LDS/scratch logic is single-sourced).
// ---------------------------------------------------------------------------
using Plan = hf::nemochonk::w137c::Plan;
using PlanReject = hf::nemochonk::w137c::PlanReject;

constexpr Plan solve_single_expand(int m, int n, int k, int bits, int target, std::size_t cap,
                                   std::size_t scratch, bool aligned, bool active) {
    return hf::nemochonk::w137c::solve(m, n, k, bits, target, cap, scratch, aligned, active,
                                       &extra_shape_ok);
}

constexpr PlanReject diagnose_single_expand(int m, int n, int k, int bits, int target,
                                            std::size_t cap, std::size_t scratch, bool aligned,
                                            bool active) {
    return hf::nemochonk::w137c::diagnose(m, n, k, bits, target, cap, scratch, aligned, active,
                                          &extra_shape_ok);
}

// The legacy decode split rule shared by launch_exl3_linear_decode_with_partials
// (n_ctas = N/64, target 328) and w137c::solve.  grid == 1 selects the K1 fast kernel.
constexpr int decode_grid(int n, int k, int target = 328) noexcept {
    int grid = 1;
    while ((n / 64) * grid < target && grid < 16 && k / (32 * grid) >= 4) grid *= 2;
    return grid;
}

constexpr bool is_grid1_k1(int n, int k) noexcept { return decode_grid(n, k) == 1; }

// Legacy launch count of a single-out M in [9, 12] call that misses the ordered path:
// WHT-in + (split-K + reduce | fused LoRA-tail split-K | K1).
constexpr int legacy_single_launches(int n, int k, bool lora_tail_folded) noexcept {
    if (is_grid1_k1(n, k)) return 2;
    return lora_tail_folded ? 2 : 3;
}

inline void note_single_expand(int n, int k, int saved) {
    if (in_w137c_set(n, k)) return;  // accounted by b4_exl3_single_m12_*
    w140d_single_expand_calls.fetch_add(1, std::memory_order_relaxed);
    w140d_launches_saved.fetch_add(static_cast<std::uint64_t>(saved), std::memory_order_relaxed);
}

inline void note_multi_collapse(int saved) {
    w140d_multi_fused_calls.fetch_add(1, std::memory_order_relaxed);
    w140d_launches_saved.fetch_add(static_cast<std::uint64_t>(saved), std::memory_order_relaxed);
}

inline void note_multi_fallback() { w140d_fallbacks.fetch_add(1, std::memory_order_relaxed); }

inline void note_no_plan(int n, int k) {
    w140d_single_no_plan.fetch_add(1, std::memory_order_relaxed);
    w140d_no_plan_shapes.by_shape[static_cast<std::size_t>(shape_id(n, k))]
        .fetch_add(1, std::memory_order_relaxed);
    if (is_grid1_k1(n, k)) w140d_grid1_k1_legacy.fetch_add(1, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Pillar 2 planner: exact mirror of the mixed-(bits, K) partition in
// moe_trellis_verify_multi.cu::launch_exl3_multi_linear_f32 (greedy, first unused index,
// ascending members), so every uniform sub-bundle is relaunched with identical arguments.
// ---------------------------------------------------------------------------
struct Group {
    int idx[4];
    int count;
};

constexpr bool uniform_bundle(const int* bits, const int* kin, int count) noexcept {
    if (count <= 1) return true;
    for (int i = 1; i < count; ++i) {
        if (bits[i] != bits[0] || kin[i] != kin[0]) return false;
    }
    return true;
}

// Returns the group count; `out` receives the groups in launch order.
constexpr int plan_partition(const int* bits, const int* kin, int count, Group* out) noexcept {
    bool used[4] = {false, false, false, false};
    int groups = 0;
    for (int i = 0; i < count; ++i) {
        if (used[i]) continue;
        Group g{{0, 0, 0, 0}, 0};
        const int g_bits = bits[i];
        const int g_k = kin[i];
        for (int j = i; j < count; ++j) {
            if (!used[j] && bits[j] == g_bits && kin[j] == g_k) {
                used[j] = true;
                g.idx[g.count++] = j;
            }
        }
        out[groups++] = g;
    }
    return groups;
}

enum class MultiRoute : std::uint8_t {
    kNotApplicable = 0,  // count outside 2..4, M outside [9, 12], or uniform bundle (already 1 launch)
    kMixedLegacy,        // mixed bundle handed to the untouched legacy path
    kMixedCollapse,      // mixed bundle: singletons -> ordered 1-launch kernel, sub-bundles untouched
};

// Pure decision mirror of launch_exl3_matrix_linear_multi's W140-D hook + try_multi_mixed_collapse.
constexpr MultiRoute classify_multi(int count, bool uniform, int m, bool w137c_on, bool gate_on,
                                    bool multi_lds_wht, bool all_singletons_eligible) noexcept {
    if (count < 2 || count > 4 || uniform) return MultiRoute::kNotApplicable;
    if (!exl3_dot2_m16::mcap12_band(m)) return MultiRoute::kNotApplicable;
    if (!gate_on || !w137c_on) return MultiRoute::kMixedLegacy;
    // Legacy singleton already 1 launch (non-ordered k_grid): collapsing would alter bits.
    if (multi_lds_wht) return MultiRoute::kMixedLegacy;
    return all_singletons_eligible ? MultiRoute::kMixedCollapse : MultiRoute::kMixedLegacy;
}

// Launches the legacy mixed path spends on a singleton (same as legacy_single_launches).
constexpr int legacy_singleton_launches(int n, int k, bool lora_tail_folded) noexcept {
    return legacy_single_launches(n, k, lora_tail_folded);
}

} // namespace hf::nemochonk::w140d

// ---------------------------------------------------------------------------
// CPU 0-ULP oracle (host-only).  Same scalar arithmetic as the W137-C / W139-A parity
// tests, generalized to any plan and to arbitrary CTA arrival orders.
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)
namespace hf::nemochonk::w140d::oracle {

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

// Full-row WHT-128 staging (the standalone WHT-in kernel).
inline std::vector<float> staged_rows(const std::vector<float>& x, int m, int k) {
    std::vector<float> staged = x;
    for (int i = 0; i < m * k; i += 128) rotate128(staged.data() + i);
    return staged;
}

// Legacy: WHT-in + ordered split-K (s ascending) + in-order reduce.
inline std::vector<float> gemv_legacy(const std::vector<float>& x, const std::vector<float>& wcol,
                                      int m, int k, int grid) {
    const std::vector<float> staged = staged_rows(x, m, k);
    const int width = k / grid;
    std::vector<float> out(static_cast<std::size_t>(m), 0.0f);
    for (int r = 0; r < m; ++r) {
        float ref = 0.0f;
        for (int s = 0; s < grid; ++s) {
            ref += dot(staged.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k) +
                           static_cast<std::size_t>(s) * static_cast<std::size_t>(width),
                       wcol.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(width), width);
        }
        out[static_cast<std::size_t>(r)] = ref;
    }
    return out;
}

// Fused ordered plan: row-group tiling (gridDim.z), per-split LDS window WHT, partials
// landing in `arrival` order (a permutation of 0..grid-1), last-CTA reduce in index order.
inline std::vector<float> gemv_fused(const std::vector<float>& x, const std::vector<float>& wcol,
                                     int m, int k, int grid, int row_groups, int slice,
                                     const std::vector<int>& arrival) {
    const int rows = (m + row_groups - 1) / row_groups;
    const int width = k / grid;
    std::vector<float> lds(static_cast<std::size_t>(rows) * static_cast<std::size_t>(slice));
    std::vector<float> partials(static_cast<std::size_t>(grid) * static_cast<std::size_t>(rows));
    std::vector<float> out(static_cast<std::size_t>(m), 0.0f);
    for (int first = 0; first < m; first += rows) {
        const int count = std::min(rows, m - first);
        for (const int s : arrival) {
            const int start = s * width;
            const int block = start & ~127;
            // Window invariant enforced by solve(): k % (16*grid) == 0 && width % 64 == 0.
            if (!(block + slice <= k && start + width <= block + slice)) return {};
            for (int r = 0; r < count; ++r) {
                float* row = lds.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(slice);
                std::copy_n(x.data() + static_cast<std::size_t>(first + r) * static_cast<std::size_t>(k) + static_cast<std::size_t>(block),
                            slice, row);
                for (int i = 0; i < slice; i += 128) rotate128(row + i);
                partials[static_cast<std::size_t>(s) * static_cast<std::size_t>(count) + static_cast<std::size_t>(r)] =
                    dot(row + (start - block), wcol.data() + static_cast<std::size_t>(start), width);
            }
        }
        for (int r = 0; r < count; ++r) {
            float got = 0.0f;
            for (int s = 0; s < grid; ++s) {
                got += partials[static_cast<std::size_t>(s) * static_cast<std::size_t>(count) + static_cast<std::size_t>(r)];
            }
            out[static_cast<std::size_t>(first + r)] = got;
        }
    }
    return out;
}

// add_f32_inplace_kernel: y[i] += tmp[i] (one fp32 add of the same two operands).
inline void apply_residual(std::vector<float>& y, const std::vector<float>& residual, bool add_to_y) {
    if (!add_to_y) return;
    if (y.size() != residual.size()) return;
    for (std::size_t i = 0; i < y.size(); ++i) y[i] += residual[i];
}

} // namespace hf::nemochonk::w140d::oracle
#endif // !__HIP_DEVICE_COMPILE__
