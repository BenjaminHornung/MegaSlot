#pragma once

// Wave-67A Track 1: DD3 SuperBatch hoist & Slot-1 tight_fits byte-budget planner.
//
// Pure C++20 header, zero CUDA/HIP dependencies, pure LF.
// Namespace: hf::nemochonk::dd3.
//
// Centralizes exact overflow-checked byte budgets and non-overlap proofs for:
//   1. Step 4 `tight_fits` (Base + Slot 0/1/2/3, BF16 & Auto-INT8):
//      enforces step4_sc_avail >= wh + max(keep_bottom, a1_off + lora_tmp + 256)
//      so routed_out_wide never overlaps a1_rot or wide_lora_tmp.
//   2. DD3 Hoist #3: Dense FFN (blocks [0, 1, 38, 39]) 2x4096 FP16 layout inside
//      d_shared_big_ (x_rot 24 + a1_rot 96 = 120 MiB core, + out 48 = 168 <= 176 MiB;
//      never uses the 192 MiB FP32 d_ffn_inter_ path).
//   3. DD3 Hoist #4: GDP/DSA wo 1x8192 FP16 stash at top of d_shared_big_
//      (GDP [152, 176 MiB), DSA [128, 176 MiB)) coexisting with rd_group=4
//      (sc_all 96 + logits_all 16 = 112 <= 128 MiB) and stream_index guard.
//   4. Opt-in Gate-only / LoRA-safe Step 1 hoist (`NEFON_SB_HOIST_GATE`):
//      keeps 1x(g*S) gate + routed_down base GEMM hoisted even when routed_down LoRA
//      is active (applying LoRA per S-row chunk before run_mixer clobbers sc_all).
//   5. Opt-in Routed-Up 1x8192 hoist (`NEFON_SB_HOIST_ROUTED_UP`):
//      stages Base 2x4096 shexp outputs at shared[80, 128) and [128, 176), leaving
//      shared[0, 80) for routed_up 1x8192 workspace into scratch[0, 96). Explicitly
//      rejects Slot 1 (48 + 136 = 184 MiB > 176 MiB).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hf::nemochonk::dd3 {

inline constexpr size_t kMiB = 1024ULL * 1024ULL;
inline constexpr size_t kAlignBytes = 256ULL;
inline constexpr size_t kCoreSharedBigBytes = 176ULL * kMiB;
inline constexpr size_t kCoreScratchBytes = 96ULL * kMiB;
inline constexpr size_t kMinDenseScratchBytes = 48ULL * kMiB;
inline constexpr size_t kMinWoStashOffset = 128ULL * kMiB;
inline constexpr size_t kMaxWoStashBytes = 48ULL * kMiB;
inline constexpr size_t kMinIdxScoresBytes = 2ULL * kMiB;
inline constexpr size_t kMinStep1ScratchReserve = 16ULL * kMiB;
inline constexpr size_t kMinXrotMoeReserve = 4ULL * kMiB;
inline constexpr size_t kRoutedUp1x8192WsBytes = 80ULL * kMiB;
inline constexpr size_t kRoutedUpHalfOutBytes = 48ULL * kMiB;

struct ByteRange {
    size_t lo = 0;
    size_t hi = 0;

    constexpr bool empty() const noexcept { return lo >= hi; }
};

constexpr bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > (std::numeric_limits<size_t>::max() / b)) return false;
    out = a * b;
    return true;
}

constexpr bool checked_add(size_t a, size_t b, size_t& out) noexcept {
    if (a > (std::numeric_limits<size_t>::max() - b)) return false;
    out = a + b;
    return true;
}

constexpr bool checked_align256(size_t n, size_t& out) noexcept {
    if (n > (std::numeric_limits<size_t>::max() - (kAlignBytes - 1ULL))) return false;
    out = (n + (kAlignBytes - 1ULL)) & ~(kAlignBytes - 1ULL);
    return true;
}

constexpr bool checked_elem_bytes_256(int m, int cols, size_t elem_size, size_t& out) noexcept {
    if (m <= 0 || cols <= 0 || elem_size == 0) return false;
    size_t tmp = 0;
    if (!checked_mul(static_cast<size_t>(m), static_cast<size_t>(cols), tmp)) return false;
    if (!checked_mul(tmp, elem_size, tmp)) return false;
    return checked_align256(tmp, out);
}

constexpr bool checked_lora_tmp_bytes(int m, int max_rank, bool active, size_t& out) noexcept {
    if (!active) {
        out = 0;
        return true;
    }
    if (m <= 0 || max_rank <= 0) return false;
    size_t tmp = 0;
    if (!checked_mul(3ULL, static_cast<size_t>(m), tmp)) return false;
    if (!checked_mul(tmp, static_cast<size_t>(max_rank), tmp)) return false;
    return checked_mul(tmp, sizeof(float), out);
}

constexpr bool ranges_overlap(const ByteRange& a, const ByteRange& b) noexcept {
    if (a.empty() || b.empty()) return false;
    return a.lo < b.hi && b.lo < a.hi;
}

constexpr bool addr_ranges_overlap(uintptr_t a, size_t ab, uintptr_t b, size_t bb) noexcept {
    if (a == 0 || b == 0 || ab == 0 || bb == 0) return false;
    if (a > (std::numeric_limits<uintptr_t>::max() - ab)) return true;
    if (b > (std::numeric_limits<uintptr_t>::max() - bb)) return true;
    return a < (b + bb) && b < (a + ab);
}

template <size_t N>
constexpr bool all_disjoint_within(const std::array<ByteRange, N>& ranges, size_t cap) noexcept {
    for (size_t i = 0; i < N; ++i) {
        if (ranges[i].lo > ranges[i].hi || ranges[i].hi > cap) return false;
        for (size_t j = i + 1; j < N; ++j) {
            if (ranges_overlap(ranges[i], ranges[j])) return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 1. Step 4 tight_fits (Base + Slot 0/1/2/3, BF16 & Auto-INT8)
// ---------------------------------------------------------------------------
struct TightFitsInput {
    bool has_shared_big = false;
    size_t shared_big_bytes = 0;
    size_t step4_sc_avail = 0;
    int m = 0;
    int h = 0;
    int l = 0;
    int sh_ff = 0;
    bool has_shexp_lora_wide = false;
    bool has_any_shexp_lora = false;
    int lora_max_rank = 0;
    bool k3_expected = false;
    int cublas_mode = 0;
};

struct TightFitsPlan {
    bool fits = false;
    size_t xb = 0;
    size_t wh = 0;
    size_t wsh = 0;
    size_t shared_need = 0;
    size_t xrot_moe = 0;
    size_t lora_tmp = 0;
    size_t a1_off = 0;
    size_t keep_bottom = 0;
    size_t a1_plus_tmp = 0;
    size_t scratch_need = 0;
    size_t routed_off = 0;
    ByteRange shared_x_rot{};
    ByteRange shared_ffn_in{};
    ByteRange shared_shexp_inter{};
    ByteRange scratch_a1_rot{};
    ByteRange scratch_lora_tmp{};
    ByteRange scratch_routed_out{};
};

constexpr TightFitsPlan plan_slot_tight_fits(const TightFitsInput& in) noexcept {
    TightFitsPlan p{};
    if (!in.has_shared_big || in.m <= 0 || in.h <= 0 || in.l <= 0 || in.sh_ff <= 0) {
        return p;
    }
    if (!checked_elem_bytes_256(in.m, in.h, 2ULL, p.xb) ||
        !checked_elem_bytes_256(in.m, in.h, 4ULL, p.wh) ||
        !checked_elem_bytes_256(in.m, in.sh_ff, 4ULL, p.wsh) ||
        !checked_elem_bytes_256(in.m, in.l, 2ULL, p.xrot_moe) ||
        !checked_elem_bytes_256(in.m, in.sh_ff, 2ULL, p.a1_off) ||
        !checked_lora_tmp_bytes(in.m, in.lora_max_rank, in.has_any_shexp_lora, p.lora_tmp)) {
        return p;
    }
    if (in.has_shexp_lora_wide) {
        size_t tmp = 0;
        if (!checked_add(p.xb, p.wh, tmp) || !checked_add(tmp, p.wsh, p.shared_need)) return p;
    } else {
        if (!checked_add(p.xb, std::max(p.wh, p.wsh), p.shared_need)) return p;
    }
    size_t xrot_plus_4m = 0;
    size_t lora_plus_256 = 0;
    size_t a1_plus_lora = 0;
    if (!checked_add(p.xrot_moe, kMinXrotMoeReserve, xrot_plus_4m) ||
        !checked_add(p.lora_tmp, kAlignBytes, lora_plus_256) ||
        !checked_add(p.a1_off, p.lora_tmp, a1_plus_lora) ||
        !checked_add(a1_plus_lora, kAlignBytes, p.a1_plus_tmp)) {
        return p;
    }
    p.keep_bottom = std::max(xrot_plus_4m, lora_plus_256);
    if (!checked_add(p.wh, std::max(p.keep_bottom, p.a1_plus_tmp), p.scratch_need)) {
        return p;
    }
    if (p.shared_need > in.shared_big_bytes) return p;
    if (!in.k3_expected && in.cublas_mode != 0) return p;
    if (in.step4_sc_avail < p.scratch_need) return p;

    p.routed_off = (in.step4_sc_avail - p.wh) & ~(kAlignBytes - 1ULL);
    p.shared_x_rot = ByteRange{0, p.xb};
    p.shared_ffn_in = ByteRange{p.xb, p.xb + p.wh};
    if (in.has_shexp_lora_wide) {
        p.shared_shexp_inter = ByteRange{p.xb + p.wh, p.xb + p.wh + p.wsh};
    } else {
        p.shared_shexp_inter = ByteRange{p.xb, p.xb + p.wsh};
    }
    p.scratch_a1_rot = ByteRange{0, p.a1_off};
    p.scratch_lora_tmp = ByteRange{p.a1_off, p.a1_off + p.lora_tmp};
    p.scratch_routed_out = ByteRange{p.routed_off, p.routed_off + p.wh};

    const std::array<ByteRange, 3> shared_live = {
        p.shared_x_rot,
        p.shared_ffn_in,
        in.has_shexp_lora_wide ? p.shared_shexp_inter : ByteRange{0, 0},
    };
    const std::array<ByteRange, 3> scratch_live = {
        p.scratch_a1_rot,
        p.scratch_lora_tmp,
        p.scratch_routed_out,
    };
    if (!all_disjoint_within(shared_live, in.shared_big_bytes) ||
        !all_disjoint_within(scratch_live, in.step4_sc_avail)) {
        return p;
    }
    if (p.routed_off < p.a1_off + p.lora_tmp) return p;
    p.fits = true;
    return p;
}

// ---------------------------------------------------------------------------
// 2. DD3 Hoist #3: Dense FFN (blocks [0, 1, 38, 39]) 2x4096 FP16 or Direct-I8 layout
// ---------------------------------------------------------------------------
struct DenseHoistInput {
    bool enabled = false;
    bool is_dense = false;
    bool phase_is_all = false;
    int m_wide = 0;
    int s = 0;
    int h = 0;
    int hidden_dim = 0;
    bool decensor_valid = false;
    bool kv_prefetch_active = false;
    bool has_dense_lora_wide = false;
    bool w1_is_exl3 = false;
    bool w2_is_exl3 = false;
    bool has_shared_big = false;
    bool has_scratch = false;
    bool opus_k3_enabled = false;
    bool opus_k3_w1_ok = false;
    bool opus_k3_pair_ok = false;
    bool opus_k3_direct_i8_ok = false;   // Wave-80 P1-E1: Direct-I8 layout (x_q_i8 + out in d_shared_big_, a1_rot in d_scratch_bf16_)
    bool shexp_fused_i8_epi_ok = false;  // Wave-80 P1-E1: fused PER_KB INT8 a1 epilogue (0 B W2 quant scratch)
    int w1_in_features = 0;
    int w1_out_features = 0;
    int w2_in_features = 0;
    int w2_out_features = 0;
    size_t shared_big_bytes = 0;
    size_t scratch_bytes = 0;
    uintptr_t shared_base = 0;
    uintptr_t scratch_base = 0;
    uintptr_t next_out1 = 0;
    uintptr_t next_out2 = 0;
    size_t wr_row_bytes = 0;
};

struct DenseHoistPlan {
    bool eligible = false;
    bool use_direct_i8 = false;
    int hoist_m = 4096;
    size_t xb = 0;
    size_t a1b = 0;
    size_t fp16_core_bytes = 0;
    size_t outb = 0;
    size_t i8_total = 0;
    size_t w2_scratch_need = 0;
    size_t shared_used_bytes = 0;
    size_t fp32_inter_bytes = 0;
    bool fp32_inter_exceeds_shared = false;
    ByteRange shared_x_rot{};
    ByteRange shared_a1_rot{};
    ByteRange shared_out{};
    ByteRange shared_x_i8{};
    ByteRange shared_w2_scratch{};
    ByteRange scratch_a1_rot{};
};

constexpr int dense_ffn_fallback_slice_len(int mh, int sub, int s) noexcept {
    if (mh <= 0 || s <= 0 || sub < 0 || sub >= mh) return 0;
    return std::min(s, mh - sub);
}

constexpr int dense_ffn_outer_chunk_len(int m_wide, int off, int s, int hoist_m, bool kv_prefetch_active) noexcept {
    if (m_wide <= 0 || s <= 0 || hoist_m <= 0 || off < 0 || off >= m_wide) return 0;
    const int rem = m_wide - off;
    return (rem >= hoist_m && !kv_prefetch_active) ? hoist_m : std::min(s, rem);
}

constexpr DenseHoistPlan plan_dense_ffn_hoist(const DenseHoistInput& in) noexcept {
    DenseHoistPlan p{};
    constexpr int kHoistM = 4096;
    if (in.h <= 0 || in.hidden_dim <= 0) return p;
    size_t xq_b = 0, sx_b = 0, rsx_b = 0, tmp_i8 = 0;
    size_t w2_xq_b = 0, w2_tmp = 0;
    if (!checked_elem_bytes_256(kHoistM, in.h, 2ULL, p.xb) ||
        !checked_elem_bytes_256(kHoistM, in.hidden_dim, 2ULL, p.a1b) ||
        !checked_elem_bytes_256(kHoistM, in.h, 4ULL, p.outb) ||
        !checked_elem_bytes_256(kHoistM, in.hidden_dim, 4ULL, p.fp32_inter_bytes) ||
        !checked_add(p.xb, p.a1b, p.fp16_core_bytes) ||
        !checked_add(p.fp16_core_bytes, p.outb, p.shared_used_bytes) ||
        !checked_elem_bytes_256(kHoistM, in.h, 1ULL, xq_b) ||
        !checked_elem_bytes_256(kHoistM, 1, sizeof(float), sx_b) ||
        !checked_elem_bytes_256(kHoistM, 1, sizeof(int32_t), rsx_b) ||
        !checked_add(xq_b, sx_b, tmp_i8) ||
        !checked_add(tmp_i8, rsx_b, tmp_i8) ||
        !checked_add(tmp_i8, 4096ULL, p.i8_total) ||
        !checked_elem_bytes_256(kHoistM, in.hidden_dim, 1ULL, w2_xq_b) ||
        !checked_add(w2_xq_b, sx_b, w2_tmp) ||
        !checked_add(w2_tmp, rsx_b, w2_tmp) ||
        !checked_add(w2_tmp, 4096ULL, p.w2_scratch_need)) {
        return p;
    }
    if (in.shexp_fused_i8_epi_ok) {
        p.w2_scratch_need = 0ULL;
    }
    p.hoist_m = kHoistM;
    p.fp32_inter_exceeds_shared = (p.fp32_inter_bytes > in.shared_big_bytes);
    if (!in.enabled || !in.is_dense || !in.phase_is_all ||
        in.m_wide < kHoistM || in.s <= 0 || in.m_wide <= in.s || (in.m_wide % in.s) != 0 ||
        in.decensor_valid || in.kv_prefetch_active || in.has_dense_lora_wide ||
        !in.w1_is_exl3 || !in.w2_is_exl3 ||
        !in.has_shared_big || !in.has_scratch ||
        !in.opus_k3_enabled || !in.opus_k3_w1_ok || !in.opus_k3_pair_ok) {
        return p;
    }
    if (in.w1_in_features != in.h || in.w1_out_features != in.hidden_dim ||
        in.w2_in_features != in.hidden_dim || in.w2_out_features != in.h) {
        return p;
    }
    // Wave-80 P1-E1: Prefer Direct-I8 layout when eligible:
    //   d_shared_big_:   [0, i8_total) x_q_i8 (~12 MiB) | [i8_total, i8_total+outb) out (48 MiB)
    //                    | [i8_total+outb, shared_big_bytes) w2_scratch (>=48 MiB, or 0 B w/ I8 EPI)
    //   d_scratch_bf16_: [0, a1b) a1_rot (96 MiB)
    // Fits cleanly at M_wide=4096 (d_shared_big_ = 132..144 MiB, d_scratch_bf16_ >= 96 MiB).
    if (in.opus_k3_direct_i8_ok) {
        size_t i8_plus_out = 0;
        size_t i8_total_shared = 0;
        if (checked_add(p.i8_total, p.outb, i8_plus_out) &&
            checked_add(i8_plus_out, p.w2_scratch_need, i8_total_shared) &&
            i8_total_shared <= in.shared_big_bytes &&
            p.a1b <= in.scratch_bytes) {
            bool alias_ok = true;
            if (in.shared_base != 0 && in.wr_row_bytes > 0) {
                if (addr_ranges_overlap(in.next_out1, in.wr_row_bytes, in.shared_base, i8_total_shared) ||
                    addr_ranges_overlap(in.next_out2, in.wr_row_bytes, in.shared_base, i8_total_shared)) {
                    alias_ok = false;
                }
            }
            if (alias_ok && in.scratch_base != 0 && in.wr_row_bytes > 0) {
                if (addr_ranges_overlap(in.next_out1, in.wr_row_bytes, in.scratch_base, p.a1b) ||
                    addr_ranges_overlap(in.next_out2, in.wr_row_bytes, in.scratch_base, p.a1b)) {
                    alias_ok = false;
                }
            }
            if (alias_ok) {
                const ByteRange r_x{0, p.i8_total};
                const ByteRange r_out{p.i8_total, i8_plus_out};
                const ByteRange r_w2sc{i8_plus_out, in.shared_big_bytes};
                const ByteRange r_a1{0, p.a1b};
                const std::array<ByteRange, 3> sb_layout = {r_x, r_out, r_w2sc};
                if (all_disjoint_within(sb_layout, in.shared_big_bytes) &&
                    r_a1.hi <= in.scratch_bytes) {
                    p.use_direct_i8 = true;
                    p.shared_used_bytes = i8_plus_out;
                    p.shared_x_i8 = r_x;
                    p.shared_out = r_out;
                    p.shared_w2_scratch = r_w2sc;
                    p.scratch_a1_rot = r_a1;
                    p.eligible = true;
                    return p;
                }
            }
        }
    }
    if (p.shared_used_bytes > in.shared_big_bytes || in.scratch_bytes < kMinDenseScratchBytes) {
        return p;
    }
    if (in.shared_base != 0 && in.wr_row_bytes > 0) {
        if (addr_ranges_overlap(in.next_out1, in.wr_row_bytes, in.shared_base, p.shared_used_bytes) ||
            addr_ranges_overlap(in.next_out2, in.wr_row_bytes, in.shared_base, p.shared_used_bytes)) {
            return p;
        }
    }
    p.shared_x_rot = ByteRange{0, p.xb};
    p.shared_a1_rot = ByteRange{p.xb, p.xb + p.a1b};
    p.shared_out = ByteRange{p.fp16_core_bytes, p.shared_used_bytes};
    const std::array<ByteRange, 3> layout = {p.shared_x_rot, p.shared_a1_rot, p.shared_out};
    if (!all_disjoint_within(layout, in.shared_big_bytes)) return p;
    p.eligible = true;
    return p;
}

// ---------------------------------------------------------------------------
// 3. DD3 Hoist #4: GDP/DSA wo 1x8192 FP16 stash coexisting with rd_group=4
// ---------------------------------------------------------------------------
struct WoHoistInput {
    bool enabled = false;
    int rd_group = 0;
    int m_wide = 0;
    int s = 0;
    int h = 0;
    int num_experts = 0;
    int wo_in_dim = 0;
    bool is_gdp = false;
    bool has_shared_big = false;
    size_t shared_big_bytes = 0;
    size_t scratch_bytes = 0;
    size_t gdp_qkv_bytes = 0;
    bool buf_qkv_aliases_shared = false;
    bool stream_index_enabled = false;
    uintptr_t shared_base = 0;
    uintptr_t dsa_attn_out_addr = 0;
    uintptr_t idx_scores_addr = 0;
    bool has_wo_lora_wide = false;
    bool audit_enabled = false;
    bool kv_prefetch_active = false;
    bool pageable_8m_active = false;
    bool cpu_mqa_active = false;
    bool dsa_idx_cpu_avx512 = false;
    int dsa_stride_kv = 0;
    bool wo_is_exl3 = false;
    bool wo_has_suh_svh = false;
    int wo_in_features = 0;
    int wo_out_features = 0;
};

struct WoHoistPlan {
    bool eligible = false;
    size_t stash_bytes = 0;
    size_t stash_off = 0;
    size_t sc_all_bytes = 0;
    size_t logits_all_bytes = 0;
    size_t y_wo_bytes = 0;
    ByteRange sc_all{};
    ByteRange logits_all{};
    ByteRange y_wo{};
    ByteRange stash{};
};

constexpr WoHoistPlan plan_wo_hoist(const WoHoistInput& in) noexcept {
    WoHoistPlan p{};
    if (in.m_wide <= 0 || in.s <= 0 || in.h <= 0 || in.num_experts <= 0 || in.wo_in_dim <= 0) {
        return p;
    }
    size_t sc_raw = 0;
    size_t log_raw = 0;
    size_t y_raw = 0;
    size_t sc_plus_log = 0;
    size_t dsa_attn_bytes = 0;
    if (!checked_elem_bytes_256(in.m_wide, in.wo_in_dim, 2ULL, p.stash_bytes) ||
        !checked_mul(static_cast<size_t>(in.m_wide), static_cast<size_t>(in.h) * 4ULL, sc_raw) ||
        !checked_mul(static_cast<size_t>(in.m_wide), static_cast<size_t>(in.num_experts) * 4ULL, log_raw) ||
        !checked_mul(static_cast<size_t>(in.m_wide), static_cast<size_t>(in.h) * 4ULL, y_raw) ||
        !checked_add(sc_raw, log_raw, sc_plus_log) ||
        !checked_mul(static_cast<size_t>(in.s), static_cast<size_t>(in.wo_in_dim) * 4ULL, dsa_attn_bytes)) {
        return p;
    }
    p.sc_all_bytes = sc_raw;
    p.logits_all_bytes = log_raw;
    p.y_wo_bytes = y_raw;
    if (in.shared_big_bytes < p.stash_bytes) return p;
    p.stash_off = in.shared_big_bytes - p.stash_bytes;

    const bool shape_8192 = (in.rd_group == 4 && in.m_wide == 8192 && in.s == 2048);
    // Wave-80 P1-E1: extend HOIST_WO to M_wide=4096 (rd_group=2) for DSA wo (32 MiB stash at
    // top of d_shared_big_, e.g. [112, 144 MiB) or [100, 132 MiB)), keeping GDP on GDP_WO_FUSED_I8.
    const bool shape_4096_dsa = (!in.is_gdp && in.rd_group == 2 && in.m_wide == 4096 && in.s == 2048);
    const size_t min_sb_bytes = shape_8192 ? kCoreSharedBigBytes : (96ULL * kMiB);
    const size_t min_stash_off = shape_8192 ? kMinWoStashOffset : (64ULL * kMiB);

    if (!in.enabled || !(shape_8192 || shape_4096_dsa) ||
        !in.has_shared_big || in.shared_big_bytes < min_sb_bytes ||
        p.stash_bytes > kMaxWoStashBytes || p.stash_off < min_stash_off ||
        p.y_wo_bytes > p.stash_off || sc_plus_log > p.stash_off ||
        in.has_wo_lora_wide || in.audit_enabled || in.kv_prefetch_active ||
        (!in.is_gdp && in.pageable_8m_active) || in.cpu_mqa_active || in.dsa_idx_cpu_avx512 ||
        in.dsa_stride_kv != 0 ||
        !in.wo_is_exl3 || !in.wo_has_suh_svh ||
        (in.wo_in_dim & 127) != 0 || (in.h & 127) != 0 ||
        in.wo_in_features != in.wo_in_dim || in.wo_out_features != in.h) {
        return p;
    }
    size_t min_scratch = 0;
    if (!checked_add(p.stash_bytes, 4096ULL, min_scratch) || in.scratch_bytes < min_scratch) {
        return p;
    }
    if (in.is_gdp) {
        if (!in.buf_qkv_aliases_shared || in.gdp_qkv_bytes > p.stash_off) return p;
    } else {
        // Legacy non-stream-index DSA path ignores defer_wo_scratch_lim; reject it!
        if (!in.stream_index_enabled) return p;
        if (in.shared_base == 0 || in.dsa_attn_out_addr == 0 || in.idx_scores_addr == 0) return p;
        if (in.shared_base > (std::numeric_limits<uintptr_t>::max() - p.stash_off)) return p;
        const uintptr_t stash_addr = in.shared_base + p.stash_off;
        if (in.dsa_attn_out_addr > (std::numeric_limits<uintptr_t>::max() - dsa_attn_bytes) ||
            (in.dsa_attn_out_addr + dsa_attn_bytes) > stash_addr) {
            return p;
        }
        if (in.idx_scores_addr > (std::numeric_limits<uintptr_t>::max() - kMinIdxScoresBytes) ||
            (in.idx_scores_addr + kMinIdxScoresBytes) > stash_addr) {
            return p;
        }
    }
    p.sc_all = ByteRange{0, p.sc_all_bytes};
    p.logits_all = ByteRange{p.sc_all_bytes, p.sc_all_bytes + p.logits_all_bytes};
    p.y_wo = ByteRange{0, p.y_wo_bytes};
    p.stash = ByteRange{p.stash_off, p.stash_off + p.stash_bytes};
    const std::array<ByteRange, 3> step1_layout = {p.sc_all, p.logits_all, p.stash};
    const std::array<ByteRange, 2> gemm_layout = {p.y_wo, p.stash};
    if (!all_disjoint_within(step1_layout, in.shared_big_bytes) ||
        !all_disjoint_within(gemm_layout, in.shared_big_bytes)) {
        return p;
    }
    p.eligible = true;
    return p;
}

// ---------------------------------------------------------------------------
// 4. Opt-in Gate-only / LoRA-safe Step 1 hoist (NEFON_SB_HOIST_GATE=1)
// ---------------------------------------------------------------------------
struct GateHoistInput {
    bool enabled = false;
    bool rd_hoist_already_on = false;
    bool has_rd_lora_wide = false;
    bool has_lora_tmp = false;
    int lora_max_rank = 0;
    bool has_row_flags = false;
    int lora_row_think_cap = 0;
    int m_wide = 0;
    int s = 0;
    int max_chunk = 0;
    int h = 0;
    int num_experts = 0;
    bool moe_out_fits_slot = false;
    bool rd_is_exl3 = false;
    bool gate_is_q4 = false;
    bool gate_is_fp8 = false;
    bool rd_gate_fused_exl3 = false;
    bool audit_enabled = false;
    bool has_shared_big = false;
    bool has_scratch = false;
    bool ffn_in_follows_sc_in = false;
    size_t shared_big_bytes = 0;
    size_t step1_sc_avail = 0;
};

struct GateHoistPlan {
    bool eligible = false;
    int group = 1;
    size_t sc_all_bytes = 0;
    size_t logits_all_bytes = 0;
    size_t x_rot_g_bytes = 0;
};

constexpr GateHoistPlan plan_gate_only_hoist(const GateHoistInput& in) noexcept {
    GateHoistPlan p{};
    if (!in.enabled || in.rd_hoist_already_on || !in.has_rd_lora_wide ||
        !in.has_lora_tmp || in.lora_max_rank <= 0 ||
        (in.has_row_flags && in.m_wide > in.lora_row_think_cap) ||
        in.m_wide <= in.s || in.s <= 0 || in.s > in.max_chunk ||
        in.h <= 0 || in.num_experts <= 0 ||
        in.audit_enabled || !in.rd_is_exl3 || in.gate_is_q4 || in.gate_is_fp8 ||
        !in.has_shared_big || !in.has_scratch || !in.ffn_in_follows_sc_in) {
        return p;
    }
    const int max_g = std::min(in.moe_out_fits_slot ? 4 : 3, in.m_wide / in.s);
    for (int g = max_g; g >= 2; --g) {
        size_t sc_bytes = 0;
        size_t log_bytes = 0;
        size_t total_sb = 0;
        size_t x_rot_g = 0;
        size_t sc_need = 0;
        const int rm_g = g * in.s;
        if (!checked_mul(static_cast<size_t>(rm_g), static_cast<size_t>(in.h) * sizeof(float), sc_bytes) ||
            !checked_mul(static_cast<size_t>(rm_g), static_cast<size_t>(in.num_experts) * sizeof(float), log_bytes) ||
            !checked_add(sc_bytes, log_bytes, total_sb) ||
            !checked_elem_bytes_256(rm_g, in.h, in.rd_gate_fused_exl3 ? 4ULL : 2ULL, x_rot_g) ||
            !checked_add(x_rot_g, kMinStep1ScratchReserve, sc_need)) {
            continue;
        }
        if (total_sb <= in.shared_big_bytes && sc_need <= in.step1_sc_avail) {
            p.eligible = true;
            p.group = g;
            p.sc_all_bytes = sc_bytes;
            p.logits_all_bytes = log_bytes;
            p.x_rot_g_bytes = x_rot_g;
            return p;
        }
    }
    return p;
}

// ---------------------------------------------------------------------------
// 5. Opt-in Routed-Up 1x8192 hoist (NEFON_SB_HOIST_ROUTED_UP=1)
// ---------------------------------------------------------------------------
struct RoutedUpHoistInput {
    bool enabled = false;
    bool hoist_tight = false;
    int hoist_chunk = 0;
    int m_wide = 0;
    int s = 0;
    int h = 0;
    int l = 0;
    int sh_ff = 0;
    int num_res = 0;
    bool parallel_out_active = false;
    bool has_shexp_lora_wide = false;
    bool has_any_shexp_lora = false;
    bool orig_lora_active = false;
    bool decensor_valid = false;
    bool has_decensor_loaded = false;
    bool kv_prefetch_active = false;
    int cublas_mode = 0;
    bool opus_k3_enabled = false;
    bool shexp_pair_shape_ok = false;
    bool routed_up_shape_ok = false;
    bool has_shared_big = false;
    bool has_scratch = false;
    bool no_live_aliases = false;
    size_t shared_big_bytes = 0;
    size_t step4_sc_avail = 0;
};

struct RoutedUpHoistPlan {
    bool eligible = false;
    ByteRange shared_ws{};
    ByteRange shared_shexp_half0{};
    ByteRange shared_shexp_half1{};
    ByteRange scratch_routed_out{};
    ByteRange scratch_half_a1{};
};

constexpr RoutedUpHoistPlan plan_routed_up_1x8192(const RoutedUpHoistInput& in) noexcept {
    RoutedUpHoistPlan p{};
    // Slot 1 (has_shexp_lora_wide) needs 48 MiB (half0) + 136 MiB (x_rot + ffn_in + inter) = 184 MiB > 176 MiB.
    if (!in.enabled || !in.hoist_tight || in.hoist_chunk != 4096 ||
        in.m_wide != 8192 || in.h != 3072 || in.l != 768 || in.sh_ff != 4096 ||
        in.s <= 0 || in.num_res <= 0 ||
        in.parallel_out_active || in.has_shexp_lora_wide || in.has_any_shexp_lora ||
        in.orig_lora_active || in.decensor_valid || in.has_decensor_loaded ||
        in.kv_prefetch_active || in.cublas_mode != 0 ||
        !in.opus_k3_enabled || !in.shexp_pair_shape_ok || !in.routed_up_shape_ok ||
        !in.has_shared_big || !in.has_scratch || !in.no_live_aliases ||
        in.shared_big_bytes < kCoreSharedBigBytes || in.step4_sc_avail < kCoreScratchBytes) {
        return p;
    }
    p.shared_ws = ByteRange{0, kRoutedUp1x8192WsBytes};
    p.shared_shexp_half0 = ByteRange{kRoutedUp1x8192WsBytes, kRoutedUp1x8192WsBytes + kRoutedUpHalfOutBytes};
    p.shared_shexp_half1 = ByteRange{
        kRoutedUp1x8192WsBytes + kRoutedUpHalfOutBytes,
        kRoutedUp1x8192WsBytes + 2ULL * kRoutedUpHalfOutBytes};
    p.scratch_routed_out = ByteRange{0, kCoreScratchBytes};
    p.scratch_half_a1 = ByteRange{0, 32ULL * kMiB};

    const std::array<ByteRange, 3> shared_layout = {
        p.shared_ws, p.shared_shexp_half0, p.shared_shexp_half1};
    if (!all_disjoint_within(shared_layout, in.shared_big_bytes)) return p;
    if (p.scratch_routed_out.hi > in.step4_sc_avail) return p;
    p.eligible = true;
    return p;
}

}  // namespace hf::nemochonk::dd3
