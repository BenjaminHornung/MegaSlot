#pragma once
// ============================================================================
// Wave-141-E: `M = 9..12` residual-tail recovery + `routed_up` split-K scratch release.
//
// Two independent, fail-closed policies that close two `M = 9..12` losses on Wave-140.
// Gate: NEFON_B4_M12_TAIL_AND_ROUTED_UP (bool, default "0" => bit-identical to f75ee64).
// 0 B extra VRAM, 0-ULP, header-only, no HIP/CUDA dependency.
//
// ---------------------------------------------------------------------------
// Pillar 1 (`ordered_tail_dispatch`): the W137-C/W139-A/W140-D ordered 1-launch kernel
//   `nemochonk::w140d::launch_single_m12_ordered` (moe_trellis_verify.cu) hardcodes template
//   argument 10 (`HAS_TAIL`) to `false`, which compiles the Patch-J residual epilogue
//   `wide_res_rows::arrive_and_run` (`moe_trellis_verify_internal.cuh`, guarded by
//   `if constexpr (HAS_TAIL || HAS_LORA)`) out of the `M = 9..12` graph.  Every `N == 3072`
//   single-out projection on the band therefore reaches the residual update as a standalone
//   `wide_res_write_and_dual_read_*` kernel instead of fusing into the projection.
//   At `M <= 8` the identical geometry takes `launch_exl3_splitk_nw8_f32` with
//   `need_tail = exl3_splitk_tail_fusion_enabled() && (N == kWideResTailH)` (HAS_TAIL = true)
//   and `graph_tail_fusion.hpp::tail_producer_caps` recognises `<..., HIP_M_CAP, true, false>`.
//   This policy re-enables exactly that instantiation on the band.
//
//   The tail is inert unless the graph pass patches `WideResTail::arrivals` (first member,
//   `offsets/WideResTail::arrivals == 0`), so launching with `tail_desc = WideResTail{}` is
//   byte-for-byte the `HAS_TAIL = false` arithmetic: 0-ULP by construction.
//
//   Fail-closed conditions (each one would either double-arrive, mix buffers or unsupported bits):
//     * `row_groups != 1`  -> `counter = blk128 + blockIdx.z * (N >> 7)` would make both row
//       groups arrive into the same `tail.total` (2 x `N >> 7` arrivals for `N >> 7` slots).
//     * `n != kWideResTailH` -> `graph_tail_fusion` only fuses `blocks * 128 == kWideResTailH`.
//     * `!mcap12_band(m)` -> outside the ordered kernel's static band.
//     * bpw not in {4,5,6,8} -> no ordered N = 3072 single-out shape in Core v7.5-S uses 2/3 bpw.
//     * `add_to_y_possible` (W139-A residual-add) -> the ordered call then writes a `y_tmp`
//       that no residual update reads; keep the slim kernel until that path is audited.
//     * tail fusion env OFF -> the graph pass never looks, so keep the slim kernel (identical
//       symbol set to Wave-140).
//
// ---------------------------------------------------------------------------
// Pillar 2 (`routed_up_sk_ptr`): `routed_up_sk_scratch_ptr` (nemochonk_engine.cu) returns
//   `nullptr` for `M > 8`, so the 28 trunk-MoE `routed_up` calls (`N = 3072, K = 768`, 8 bpw)
//   cannot reach the fused RMSNorm + split-K path of `launch_exl3_rmsnorm_linear_f32_ex`.
//   With `scratch == nullptr` the `k_grid > 1` branch is skipped and the function ends at the
//   single-CTA LDS check `M * K * sizeof(half) <= exl3_splitk_lds_smem_cap(M, use_hip_dot2)`.
//   At `M = 12` that is `12 * 768 * 2 = 18432` bytes against the 16384 B non-dot2 cap
//   (`use_hip_dot2_for_m` is false because NEFON_TRELLIS_VERIFY_DOT2_M16 defaults off), so the
//   call returns false and the engine falls back to 4 launches
//   (`rmsnorm_f32` + `wht128_in_f32_to_f16` + `exl3_transposed_mma_fast` + `wht128_reduce_out_svh`).
//   `routed_up` also stops being a `TailRole::Producer`, which additionally blocks the
//   MoE-FFN dual-producer fusion (`free_way = false`, graph_tail_fusion.hpp).
//
//   The release is a pure enablement: `launch_exl3_rmsnorm_linear_f32_ex` builds its
//   `ScratchBumpAllocator` with `sb_cap = min(16 MiB, 32 * M * N * sizeof(float))` and bounds
//   every allocation by `max_kg_mem = sb_cap / (M * N * sizeof(float))`, so `sb_cap` is an exact
//   sufficient byte budget.  `routed_up_sk_scratch_bytes` reproduces `sb_cap` bit for bit, so the
//   pointer is released only when the caller-provided `avail_bytes` provably holds the cap.
//   For `M <= 8` the decision is provably identical to Wave-140 (same formula, same `8` cap).
//   Zero extra VRAM: no allocation changes, only the guard's `M` bound moves from 8 to 12.
// ============================================================================
#include "env_compat.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include "nemochonk_w139_a_exl3_m12_residual.hpp"
#include "wide_res_tail.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::w141e {

// Gate. Default OFF: bit-identical to f75ee64 (no new kernel symbol is even referenced).
inline bool enabled() {
    static const bool on = [] {
        const char* s = env::get("NEFON_B4_M12_TAIL_AND_ROUTED_UP");
        return s && (*s == '1' || *s == 'y' || *s == 'Y' || *s == 't' || *s == 'T');
    }();
    return on;
}

// True when the W139-A residual-add gate can route `add_to_y` through the ordered 1-launch
// kernel (it then writes a `y_tmp`, so the producer is not the residual update's input).
inline bool add_to_y_possible() { return hf::nemochonk::w139a::enabled(); }

// ---------------------------------------------------------------------------
// Pillar 1: ordered 1-launch kernel carries the Patch-J residual tail.
// ---------------------------------------------------------------------------
inline constexpr int kOrderedTailMaxM = exl3_dot2_m16::kMcap12MaxM;  // 12

// Index of the `WideResTail` argument inside the 18-argument
// `exl3_splitk_f32_lds_kernel` ABI (`graph_tail_fusion.hpp::ProducerArgs::tail`).
inline constexpr int kOrderedTailArgIndex = 16;

struct OrderedTailQuery {
    int m = 0;                       // rows of the launch (needs mcap12_band)
    int n = 0;                       // out_features, must be kWideResTailH
    int k = 0;                       // in_features, must be 128-aligned (kernel contract)
    int row_groups = 0;              // plan.row_groups == gridDim.z
    int bits = 0;                    // EXL3 bpw
    bool add_to_y_possible = false;  // see add_to_y_possible()
    bool tail_fusion_env = false;    // exl3_splitk_tail_fusion_enabled()
    bool gate_on = false;            // enabled()
};

// The ordered instantiation exists per bpw.  Every Core v7.5-S `N == 3072` single-out EXL3
// shape uses 4/5/6/8 bpw; 2/3 bpw fail closed to the Wave-140 slim instantiation.
inline constexpr bool ordered_tail_bits(int bits) noexcept {
    return bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

constexpr bool ordered_tail_dispatch(const OrderedTailQuery& q) noexcept {
    if (!q.gate_on || !q.tail_fusion_env) return false;
    if (q.n != kWideResTailH || q.row_groups != 1) return false;
    if (!exl3_dot2_m16::mcap12_band(q.m)) return false;
    if (!ordered_tail_bits(q.bits)) return false;
    if (q.add_to_y_possible) return false;
    if (q.k < 128 || (q.k & 127) != 0) return false;
    return true;
}

// Arrivals a single ordered launch posts: one per 128-column block and row group
// (`total_arrivals = k_grid * CTAS_PER_BLK128`, NW_CTA == 8 => CTAS_PER_BLK128 == 1, and the
// epilogue runs once per `blk128` in the last arriving CTA of that block's k_grid slice).
constexpr int ordered_tail_arrivals(int n, int row_groups) noexcept {
    if (n < 128 || (n & 127) != 0 || row_groups <= 0) return 0;
    return (n >> 7) * row_groups;
}

// `tb.total` the graph pass computes for one such producer (`blocks = N >> 7`).
constexpr int ordered_tail_total(int n) noexcept {
    return (n >= 128 && (n & 127) == 0) ? (n >> 7) : 0;
}

// The fusion is only correct when the launch posts exactly `tb.total` arrivals.
constexpr bool ordered_tail_arrivals_match_total(int n, int row_groups) noexcept {
    return ordered_tail_arrivals(n, row_groups) == ordered_tail_total(n);
}

// ---------------------------------------------------------------------------
// Pillar 2: `routed_up` split-K scratch release.
// ---------------------------------------------------------------------------
inline constexpr std::size_t kRoutedUpSkBudgetCapBytes = 16ULL << 20;  // SbCap cap
inline constexpr std::size_t kRoutedUpSkSplitFactor = 32;              // max k_grid
inline constexpr int kRoutedUpSkLegacyMaxM = 8;                        // Wave-140 guard
inline constexpr int kRoutedUpSkM12MaxM = 12;                          // Wave-141-E band

// Exact mirror of `launch_exl3_rmsnorm_linear_f32_ex`'s `sb_cap`:
//   min(16 MiB, 32 * M * N * sizeof(float)).
constexpr std::size_t routed_up_sk_scratch_bytes(int m, int n_out) noexcept {
    if (m <= 0 || n_out <= 0) return 0;
    const std::size_t per = static_cast<std::size_t>(m) * static_cast<std::size_t>(n_out) * sizeof(float);
    if (per == 0) return 0;
    const std::size_t wide = kRoutedUpSkSplitFactor * per;
    return wide < kRoutedUpSkBudgetCapBytes ? wide : kRoutedUpSkBudgetCapBytes;
}

constexpr int routed_up_sk_max_m(bool sk_env_on, bool m12_on) noexcept {
    if (!sk_env_on) return 0;
    return m12_on ? kRoutedUpSkM12MaxM : kRoutedUpSkLegacyMaxM;
}

// Exact mirror of the W141-E `routed_up_sk_scratch_ptr` decision (true == non-null).
constexpr bool routed_up_sk_ptr(const void* base, std::size_t avail_bytes, int m, int n_out,
                                bool sk_env_on, bool m12_on) noexcept {
    const int max_m = routed_up_sk_max_m(sk_env_on, m12_on);
    if (base == nullptr || max_m <= 0 || m <= 0 || m > max_m || n_out <= 0) return false;
    const std::size_t need = routed_up_sk_scratch_bytes(m, n_out);
    return need != 0 && avail_bytes >= need;
}

// Wave-140 guard, reproduced for the regression assertion (must stay bit-identical for M <= 8).
constexpr bool routed_up_sk_ptr_wave140(const void* base, std::size_t avail_bytes, int m,
                                        int n_out, bool sk_env_on) noexcept {
    if (!sk_env_on || base == nullptr || m <= 0 || m > kRoutedUpSkLegacyMaxM || n_out <= 0) return false;
    const std::size_t per = static_cast<std::size_t>(m) * static_cast<std::size_t>(n_out) * sizeof(float);
    const std::size_t max_need = std::min<std::size_t>(16ULL << 20, std::size_t(32) * per);
    return avail_bytes >= max_need;
}

}  // namespace hf::nemochonk::w141e
