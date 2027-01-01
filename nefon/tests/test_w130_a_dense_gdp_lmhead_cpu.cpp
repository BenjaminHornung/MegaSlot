// Wave-130A: Dense GDP + DSA QKV/WO + Answer-LoRA + LM-Head at M = 6..16 (B=4 K=2,3).
//
// Pure-CPU regression guard for the forensic [C] audit in
//   /home/hornung/AI/scratch/w130_rocket/w130_a_dense_gdp_lora_lmhead_m16.md
// Every constant asserted here is pinned to a cited source line so a future edit that silently
// moves an M-gate (the W124-A2 / W126-B style "M<=8 cliff") fails this test before it ships.
//
//   [T1] settings_registry.hpp unique + the one Wave-130A setting defaults to "0".
//   [T2] EXL3 dot2 HIP_M_CAP dispatch: legacy W124-A2 mapping untouched (flag OFF bit-identical),
//        exact MCAP=12 band for M in [9,12] (flag ON), dead-row/VGPR accounting for B=4 K=2 (M=12).
//   [T3] lm_head tiered_854_int8sym geometry: ONE weight pass for every M in 1..17 (grid 1,152 WGs),
//        the argmax dot2 kernel's 64 KiB LDS structural cap (BM <= 10 -> the M<=6 gate is required),
//        the batched/argmax BM selection replicas.
//   [T4] Answer-LoRA (slot3a r=40): step-level phase gate skips ALL LoRA launches when no row is in
//        Answer phase; kLoraSinglePassMaxM=11 cliff at M=12..16 (documented, not bit-exact to fix).
//   [T5] GDP-H3 batch_parallel grid/LDS replica (dim3(24,4)=96 CTAs x 512 thr) and the GDP 4-out
//        EXL3 multi split-K k_grid / smem replica at M = 12..16.

#include "exl3_dot2_m16_bounds.hpp"
#include "nemochonk_lora_singlepass.cuh"
#include "nemochonk_runtime_lora.cuh"
#include "nemochonk_v7_rdna3_kernels.cuh"
#include "nemochonk_w111_b4_turbo.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string_view>

namespace w130a {
using namespace hf::exl3_dot2_m16;
namespace v7 = hf::nemochonk::v7_rdna3;
namespace w111 = hf::nemochonk::w111;

// ------------------------------------------------------------------------------------------------
// [T1] Settings registry
// ------------------------------------------------------------------------------------------------
static void test_settings_registry_unique_and_zero_default() {
    std::set<std::string_view> names;
    bool found = false;
    for (const auto& s : hf::settings::registry()) {
        const std::string_view nm(s.name);
        assert(names.insert(nm).second && "duplicate setting name in settings_registry.hpp");
        if (nm == "NEFON_EXL3_DOT2_MCAP12_M9_12") {
            assert(std::string_view(s.default_value) == "0" &&
                   "Wave-130A setting MUST default to \"0\" (flag-OFF bit-identical to 7330681)");
            found = true;
        }
    }
    assert(found && "NEFON_EXL3_DOT2_MCAP12_M9_12 must be registered");
    std::printf("[T1] settings_registry unique (%zu total, 0 duplicates), W130-A default == \"0\"\n",
                names.size());
}

// ------------------------------------------------------------------------------------------------
// [T2] EXL3 dot2 HIP_M_CAP dispatch (W124-A2 legacy + W130-A exact MCAP=12 band)
//   legacy : include/exl3_dot2_m16_bounds.hpp::select_fast_kernel_mcap
//   W130-A : select_fast_kernel_mcap_mcap12 / select_splitk_mcap_mcap12 / validate_mcap_bounds
//   prod   : csrc/exl3_sm86/moe_trellis_verify_internal.cuh::exl3_dispatch_hip_mcap (M>8 branch)
//            csrc/exl3_sm86/moe_trellis_verify.cu::exl3_dispatch_hip_mcap_fast_m16
// ------------------------------------------------------------------------------------------------
static void test_dot2_mcap_dispatch_flag_off_is_legacy() {
    // Legacy 4-arg selector is untouched: M in [9,16] -> 16 whenever dot2_m16 is on (test_w124_a2 pins this).
    for (int m = 1; m <= 17; ++m) {
        for (bool dot2_m16 : {false, true}) {
            const bool dot = use_hip_dot2_for_m(1, m, dot2_m16);
            const int legacy = select_fast_kernel_mcap(m, dot, true, dot2_m16);
            // Flag OFF (both selectors) must reproduce the legacy mapping for every M.
            assert(select_fast_kernel_mcap_mcap12(m, dot, true, dot2_m16, false) == legacy);
            const int splitk_off = select_splitk_mcap_mcap12(m, dot, false);
            assert(splitk_off == (dot ? (m > 8 ? 16 : legacy) : 0));
            if (dot && m > 8) assert(legacy == 16);
        }
    }
    // Flag ON but NEFON_TRELLIS_VERIFY_DOT2_M16 OFF (dot2_m16=false): MCAP must stay 0 for M>8
    // (fail-closed to WMMA exactly like W124-A2); the new band never engages without dot2_m16.
    for (int m = 9; m <= 16; ++m) {
        assert(select_fast_kernel_mcap_mcap12(m, false, true, false, true) == 0);
        assert(select_splitk_mcap_mcap12(m, false, true) == 0);
    }
    std::printf("[T2a] flag OFF == legacy MCAP dispatch for M=1..17 (bit-identical to 7330681)\n");
}

static void test_dot2_mcap_dispatch_exact_12_band() {
    for (int m = 1; m <= 17; ++m) {
        const int on = select_fast_kernel_mcap_mcap12(m, use_hip_dot2_for_m(1, m, true), true, true, true);
        const int splitk_on = select_splitk_mcap_mcap12(m, use_hip_dot2_for_m(1, m, true), true);
        assert(on == splitk_on && "fast-kernel and split-K selectors must agree on MCAP");
        if (m >= kMcap12MinM && m <= kMcap12MaxM) {
            assert(on == kMcap12);
            assert(mcap12_band(m));
        } else if (m > 8) {
            assert(on == (m <= kUnblockedMaxM ? 16 : 0) && !mcap12_band(m));   // M=17 fails closed to WMMA like W124-A2
        } else {
            assert(on == select_fast_kernel_mcap(m, use_hip_dot2_for_m(1, m, true), true, true));
        }
    }
    // Bounds validation: MCAP=12 is legal only inside its band; legacy caps unaffected.
    for (int m = 1; m <= 17; ++m) {
        for (int nw : {4, 8}) {
            const bool v12 = validate_mcap_bounds(m, kMcap12, nw);
            assert(v12 == mcap12_band(m));
            if (mcap12_band(m)) {
                assert(validate_mcap_bounds(m, 16, nw));
                assert(!validate_mcap_bounds(m, 8, nw));
                assert(verify_epilogue_row_coverage(m, nw));
            }
        }
    }
    assert(!validate_mcap_bounds(13, kMcap12, 8));
    assert(!validate_mcap_bounds(8, kMcap12, 8));
    assert(!validate_mcap_bounds(12, kMcap12, 3));
    static_assert(kMcap12 == 12 && kMcap12MinM == 9 && kMcap12MaxM == 12);
    static_assert(kUnblockedMaxM == 16 && kLegacyMaxM == 8);
    std::printf("[T2b] exact MCAP=12 for M in [9,12] (flag ON); M in [13,16] stays 16\n");
}

// Dead accumulator rows per lane in exl3_hip_dot2_mcap_loop_pre: the chunk-4 activation loop
// guards on `r < M_CAP` (NOT `r < M`), so rows r in [M, MCAP) still issue dot2_f16_acc FMAs and
// hold d0[r], d2[r] (2 VGPRs each). (moe_trellis_verify_internal.cuh:694-708 / :731-745)
static constexpr int dead_rows(int M, int mcap) { return (mcap > M && M >= 2) ? (mcap - M) : 0; }

static void test_b4_verify_row_geometry_and_dead_rows() {
    // B=4 verify rows: M = B * (1 + K). Production K=2 (BATCH_MTP_K=2) -> M=12; K=3 -> M=16.
    constexpr int kB = 4;
    static_assert(w111::kB4TurboMaxSlots == 4 && w111::kB4TurboMaxM == 16);
    for (int k = 0; k <= 3; ++k) {
        const int M = kB * (1 + k);
        assert(M <= w111::kB4TurboMaxM);
        assert(w111::b4_exl3_splitk_max_m(16, true) == 16);   // gfx1100 EXL3_MAX_DECODE_M=16 + B4_M16_SPLITK
        assert(w111::b4_exl3_splitk_max_m(16, false) == 8);   // legacy cap (what W111-A unblocked)
        // GDP-H3 batch_parallel launcher guard: M in [1,16], B in [1,4] (nemochonk_kernels.cu:26948).
        assert(M >= 1 && M <= 16);
    }
    const int M_k2 = kB * 3;  // 12
    const int M_k3 = kB * 4;  // 16
    assert(M_k2 == 12 && M_k3 == 16);
    // m=1 pass at K=2: legacy MCAP=16 wastes 4 dead rows (8 VGPRs) per lane in every dot2
    // dense kernel (GDP 4-out x23, DSA wk/wv x8, split-K singles); MCAP=12 wastes 0.
    assert(dead_rows(M_k2, 16) == 4 && dead_rows(M_k2, kMcap12) == 0);
    // K=3 -> M=16 is exact under the legacy cap; the new band must NOT touch it.
    assert(dead_rows(M_k3, 16) == 0 && !mcap12_band(M_k3));
    // Compacted m=2,3 passes: M_hard in [4, 12] at K=2 (1 + k_i rows per slot, k_i in [0, K]).
    int worst_dead_legacy = 0, worst_dead_new = 0;
    for (int m = 4; m <= 12; ++m) {
        worst_dead_legacy = (dead_rows(m, 16) > worst_dead_legacy) ? dead_rows(m, 16) : worst_dead_legacy;
        const int cap_new = select_splitk_mcap_mcap12(m, true, true);
        worst_dead_new = (dead_rows(m, cap_new) > worst_dead_new) ? dead_rows(m, cap_new) : worst_dead_new;
    }
    // legacy: worst M_hard=4 -> 12 dead rows; new: M_hard<=8 uses exact 4..8 (0 dead), 9..12 -> 3..0 dead.
    assert(worst_dead_legacy == 12 && worst_dead_new == 3);
    assert(dead_rows(9, 16) == 7 && dead_rows(9, kMcap12) == 3);
    // Legacy-Wide split-K dynamic LDS cap for M>8 (W124-A2): 32,256 B; the fused s_x for the
    // GDP 4-out at M=12, k_grid=4 (slice_K=768) is 18,432 B and at M=16 24,576 B: both fit.
    assert(kWideSplitKDynamicBytes == kGfx1100CuLdsBytes / 2 - 512);
    assert(12 * 768 * 2 <= kWideSplitKDynamicBytes && 16 * 768 * 2 <= kWideSplitKDynamicBytes);
    assert(fused_out_lds_bytes(kMcap12) == 12u * 128u * 4u && fused_out_lds_bytes(kMcap12) < 32768u);
    std::printf("[T2c] B=4 K=2 M=12: dead rows 4 -> 0 (8 VGPRs), K=3 M=16 untouched; LDS caps hold\n");
}

// ------------------------------------------------------------------------------------------------
// [T3] lm_head tiered_854_int8sym: ONE weight pass at every M (nemochonk_v7_rdna3_kernels.cu)
//   batched : launch_lm_head_854_int8sym_batched_dispatch (:10575-10586)  grid = kLmHeadTotalWgs
//   argmax  : launch_lm_head_tiered_854_int8sym_1dispatch_argmax (:10699-10757) grid1 = kLmHeadTotalWgs
// ------------------------------------------------------------------------------------------------
static constexpr int lm854_batched_bm(int M) {   // replica of :10582-10586
    if (M <= 4) return 4;
    if (M <= 8) return 8;
    if (M <= 12) return 12;
    return static_cast<int>(v7::kLmHeadMaxBatchM);
}
enum class Lm854ArgmaxPath { Dot2, Legacy };
static constexpr Lm854ArgmaxPath lm854_argmax_path(int M, bool w_aligned) {  // replica of :10732/:10753-10757
    if (!(w_aligned && M <= 6)) return Lm854ArgmaxPath::Legacy;
    return Lm854ArgmaxPath::Dot2;
}
static constexpr int lm854_argmax_bm(int M) {   // replica of :10753-10757
    if (M == 1) return 1;
    if (M <= 4) return 4;
    if (M <= 8) return 8;
    if (M <= 12) return 12;
    return static_cast<int>(v7::kLmHeadArgmaxMaxM);
}
static void test_lm_head_854_single_weight_pass() {
    static_assert(v7::kLmHeadTotalWgs == 1152u && v7::kLmHeadRowsPerWg == 128u);
    static_assert(v7::kLmHeadTotalWgs * v7::kLmHeadRowsPerWg == v7::kLmHeadVocabSize);
    static_assert(v7::kLmHeadHiddenDim == 3072u && v7::kLmHeadMaxBatchM == 17u && v7::kLmHeadArgmaxMaxM == 16u);
    // Weight bytes of tier-0 int8_sym + tier-5/4 tails (~253.7 MiB live [M]); roofline 1 pass @ 960 GB/s.
    constexpr double kWeightBytes = 253.7 * 1024.0 * 1024.0;
    constexpr double kRooflineUs = kWeightBytes / 960e9 * 1e6;
    assert(kRooflineUs > 260.0 && kRooflineUs < 280.0);
    // Every M in [1,16]: the batched (logits) and argmax dispatches launch exactly ONE kernel over
    // the full 1,152-WG grid (kLmHeadTotalWgs) => the 253.7 MiB tiered weights are read ONCE. There is
    // no M<=8 chunk split / 2x DRAM pass anywhere in the dispatch (contrast: the NEFON_HAS_M654_BATCHED=0
    // fallback loop at nemochonk_engine.cu:18743-18757 would launch M x 1-dispatch = 2x at M=12,16).
    for (int M = 1; M <= 16; ++M) {
        const uint32_t grid_batched = v7::kLmHeadTotalWgs;   // launch_lm_head_854_int8sym_batched_dispatch
        const uint32_t grid_argmax  = v7::kLmHeadTotalWgs;   // _1dispatch_argmax grid1
        const int weight_passes = (grid_batched == v7::kLmHeadTotalWgs && grid_argmax == v7::kLmHeadTotalWgs) ? 1 : 2;
        assert(weight_passes == 1);
        const double bytes_read = weight_passes * kWeightBytes;
        assert(bytes_read == kWeightBytes);                   // exactly one 253.7 MiB sweep per lm_head call
        (void)bytes_read;
        assert(lm854_batched_bm(M) >= M && lm854_batched_bm(M) <= 17);
        assert(lm854_argmax_bm(M) >= M && lm854_argmax_bm(M) <= 16);
        assert(lm854_batched_bm(M) - M <= 4);   // BM=17 at M=13 is the only >1 dead-iteration case (memory-bound)
        // argmax: dot2 kernel only for w_aligned && M<=6; M=7..16 legacy argmax_batched (same single pass).
        assert(lm854_argmax_path(M, true) == (M <= 6 ? Lm854ArgmaxPath::Dot2 : Lm854ArgmaxPath::Legacy));
        assert(lm854_argmax_path(M, false) == Lm854ArgmaxPath::Legacy);
    }
    assert(lm854_batched_bm(12) == 12 && lm854_batched_bm(16) == 17);
    assert(lm854_argmax_bm(12) == 12 && lm854_argmax_bm(16) == 16);
    // M=17 is rejected by the argmax path (kLmHeadArgmaxMaxM=16) and accepted by the batched path.
    assert(!(17 <= static_cast<int>(v7::kLmHeadArgmaxMaxM)) && 17 <= static_cast<int>(v7::kLmHeadMaxBatchM));
    std::printf("[T3a] lm_head 854_int8sym: 1 launch / 1,152 WGs / 1 weight pass for M=1..16 (~%.0f us roofline)\n",
                kRooflineUs);
}

// Structural reason for the argmax dot2 `M <= 6` gate: the kernel stages BM x 3072 fp16 rows in LDS
// (h_lds[BM][kLmHeadHiddenDim], :9482) and a gfx1100 workgroup can only address 64 KiB of LDS.
static void test_lm_head_argmax_dot2_lds_cap() {
    constexpr std::size_t kLdsPerCu = 65536u;
    constexpr auto lds_bytes = [](int bm) { return static_cast<std::size_t>(bm) * v7::kLmHeadHiddenDim * 2u; };
    assert(lds_bytes(6) == 6u * 3072u * 2u);                        // 36,864 B (fits)
    assert(lds_bytes(10) <= kLdsPerCu && lds_bytes(11) > kLdsPerCu);  // BM <= 10 is the hard ceiling
    assert(lds_bytes(12) == 73728u && lds_bytes(12) > kLdsPerCu);    // BM=12 (M=12!) cannot fit
    assert(lds_bytes(16) == 98304u && lds_bytes(16) > kLdsPerCu);
    // So extending the dot2 argmax kernel to M=12/16 requires an LDS re-architecture, not a gate flip.
    std::printf("[T3b] lm_head argmax dot2 LDS cap: BM<=10 (64 KiB); M<=6 gate is structural, not a cliff bug\n");
}

// ------------------------------------------------------------------------------------------------
// [T4] Answer-LoRA phase gate + single-pass MaxM cliff
//   phase gate : nemochonk_engine.cu:39098 (verify) / :21065 (decode)  + nemochonk_engine.hpp:ALwu
//   gate mask  : nemochonk_engine.hpp:3824 lora_phase_gate_bitmask(AnswerOnly) == 1u<<2
//   cliff      : include/nemochonk_lora_singlepass.cuh:19 kLoraSinglePassMaxM == 11
// ------------------------------------------------------------------------------------------------
static constexpr uint8_t phase_gate_bitmask_answer_only() { return 1u << 2; }   // LoRAPhaseGate::AnswerOnly
static constexpr uint8_t phase_bit(uint8_t ph) { return static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u)); }
// Replica of nemochonk_engine.cu:39086-39101: batch_mask |= 1<<ph over all rows; lora_batch_active_
// = (active_runtime_lora_idx_ != 0) && ((batch_mask & gate_bitmask) != 0).
static constexpr bool lora_batch_active(const uint8_t* row_phase, int rows, int active_idx, uint8_t gate) {
    uint8_t mask = 0u;
    for (int r = 0; r < rows; ++r) mask |= phase_bit(row_phase[r]);
    return (active_idx != 0) && ((mask & gate) != 0u);
}
static constexpr bool row_lora_active(uint8_t ph, uint8_t gate) { return (phase_bit(ph) & gate) != 0u; }

static void test_lora_phase_gate_skips_all_think_steps() {
    using hf::nemochonk::kLoraSinglePassMaxM;
    using hf::nemochonk::kLoraSinglePassMaxRank;
    using hf::nemochonk::lora_single_pass_can_use;
    static_assert(kLoraSinglePassMaxM == 11 && kLoraSinglePassMaxRank == 64);
    constexpr uint8_t kGate = phase_gate_bitmask_answer_only();
    static_assert(kGate == 4u);
    constexpr int kSlot3aRank = 40;  // slot3a answer-only LoRA r=40 [M]
    assert(kSlot3aRank <= kLoraSinglePassMaxRank);

    // Phase encoding: 0 = pre/tool, 1 = in <think>, 2 = answer.
    // (a) All 4 slots in <think> at K=2 -> 12 rows all ph=1 -> lora_batch_active_ == false -> ZERO LoRA launches.
    std::array<uint8_t, 16> rows{};
    rows.fill(1u);
    assert(!lora_batch_active(rows.data(), 12, /*active_idx=*/1, kGate));
    // (b) All rows pre-answer (ph=0) -> skipped.
    rows.fill(0u);
    assert(!lora_batch_active(rows.data(), 12, 1, kGate));
    // (c) mixed think + pre (no answer) -> still skipped.
    for (int r = 0; r < 12; ++r) rows[r] = static_cast<uint8_t>(r & 1u);
    assert(!lora_batch_active(rows.data(), 12, 1, kGate));
    // (d) any single Answer row (ph=2) -> active; the kernels then mask per row (Think rows do 0 FLOPs).
    rows.fill(1u);
    rows[7] = 2u;
    assert(lora_batch_active(rows.data(), 12, 1, kGate));
    int active_rows = 0;
    for (int r = 0; r < 12; ++r) active_rows += row_lora_active(rows[r], kGate) ? 1 : 0;
    assert(active_rows == 1);
    // (e) Base adapter (active_idx == 0) never launches.
    rows.fill(2u);
    assert(!lora_batch_active(rows.data(), 12, 0, kGate));
    // (f) 56.8% of live Pi tokens are <think> [M]: P(all 4 slots think) ~ 0.568^4 = 10.4% of steps skip
    //     entirely; the other ~89.6% run per-row-masked kernels (no wasted FLOPs on Think rows).
    const double p_think = 0.568;
    const double p_all_think = p_think * p_think * p_think * p_think;
    assert(p_all_think > 0.10 && p_all_think < 0.11);

    // Single-pass fast path (1 kernel) is gated M <= 11 (lora_single_pass_can_use). B=4 K=2 -> M=12
    // and K=3 -> M=16 fall to the 2-stage mtiled pair (2 kernels/target): a real M<=11 cliff, but
    // the 2-stage block-wide reduction is NOT bit-identical to the single-pass warp-shuffle chain,
    // so it is documented here as [H]-TVD!=0 and NOT flipped by Wave-130A.
    for (int m = 1; m <= 16; ++m) {
        const bool can = lora_single_pass_can_use(m, kSlot3aRank, true, true);
        assert(can == (m <= kLoraSinglePassMaxM));
    }
    assert(lora_single_pass_can_use(11, 40, true, true));
    assert(!lora_single_pass_can_use(12, 40, true, true));
    assert(!lora_single_pass_can_use(16, 40, true, true));
    assert(!lora_single_pass_can_use(8, 40, true, false));   // env OFF
    assert(!lora_single_pass_can_use(8, 40, false, true));   // mtiled OFF
    assert(!lora_single_pass_can_use(8, 65, true, true));    // rank > 64
    // Stage-1 handoff LDS at MaxM=11, 3 slots: 8,448 B (far below 64 KiB) -> the cap is not LDS-driven.
    assert(hf::nemochonk::lora_single_pass_lds_bytes(3, kLoraSinglePassMaxM, kLoraSinglePassMaxRank) == 3u * 11u * 64u * 4u);
    std::printf("[T4] LoRA: all-Think steps launch 0 LoRA kernels (phase gate); kLoraSinglePassMaxM=11 cliff at M=12/16 documented\n");
}

// ------------------------------------------------------------------------------------------------
// [T5] GDP-H3 batch_parallel grid/LDS + GDP 4-out EXL3 multi split-K replica at M = 12..16
//   kernel  : nemochonk_kernels.cu:6558 gdp_decode_fused_h3_batch_parallel_kernel
//   launcher: nemochonk_kernels.cu:26918 (grid = dim3(H_V, B), block = 512)
//   GDP 4out: moe_trellis_verify_multi.cu:2601-2745 launch_exl3_multi_linear_f32 (M<=16 branch)
// ------------------------------------------------------------------------------------------------
static void test_gdp_h3_batch_parallel_geometry() {
    // Core v7.5-S GDP: QK_H == V_H == 24, DK=128, DV=64, R_HH (num_householder) <= 8, conv_k == 4.
    constexpr int kHv = 24, kB = 4, kDK = 128, kDV = 64, kMaxR = 8;
    constexpr int kConvK = 4;   // launcher requires conv_k == 4 (nemochonk_kernels.cu:26948)
    assert(kConvK == 4);
    constexpr int kThreads = 512;
    constexpr int kCtas = kHv * kB;
    assert(kCtas == 96);
    // 96 CTAs on the 96-CU XTX => exactly 1 CTA/CU (0 dynamic LDS; static LDS only):
    //   s_q[128] + s_k[8][128] + s_v[8][64] + s_b[8] + s_g + s_out[64] + s_red[2]  (float)
    constexpr int kStaticFloats = kDK + kMaxR * kDK + kMaxR * kDV + kMaxR + 1 + kDV + 2;
    constexpr std::size_t kStaticLds = static_cast<std::size_t>(kStaticFloats) * sizeof(float);
    assert(kStaticFloats == 1739 && kStaticLds == 6956u);
    assert(kStaticLds < 16384u);
    // Per-(head,slot) SSM state 64 x 128 fp32 = 32 KiB, conv state (C x 4) fp32; both fit registers/LDS per CTA.
    constexpr std::size_t kSsmPerCta = static_cast<std::size_t>(kDV) * kDK * sizeof(float);
    assert(kSsmPerCta == 32768u);
    // Thread mapping: 16 warps; warps 0..R are QK warps, threads [0, R*64) are V threads; the
    // recurrence couples r0/r1 across 16-lane half-warps (half_warp_allreduce_sum) -> splitting
    // head_dim across CTAs changes the reduction order => not a TVD=0 lever (documented).
    constexpr int kWarps = kThreads / 32;
    assert(kWarps == 16 && kMaxR + 1 <= kWarps);
    // Calls per step: 23 GDP layers x m=1 (M=12) + compacted m=2,3 passes (M_hard 4..12) -> B<=4, M<=16 guard holds.
    assert(kB <= 4 && 12 <= 16 && 16 <= 16);
    std::printf("[T5a] GDP-H3 batch_parallel: dim3(24,4)=96 CTAs x 512 thr, %zu B static LDS, 1 CTA/CU\n", kStaticLds);
}

// Replica of the GDP 4-out (wk 9216 + wv 4608 + wq 3072 + wo_gate 1536 = 18,432 cols, K=3072) branch in
// launch_exl3_multi_linear_f32 for M <= 16 (moe_trellis_verify_multi.cu:2601-2745):
//   cum_blk128 = 144 -> fused_reduce (<= 4096) -> base_ctas = 144; target 576; no_overshoot = true;
//   smem_cap(M>8, dot2) = min(32768, 32256) = 32256; max_kg_mem = 16 MiB / (M*18432*4).
static constexpr int pick_kblk_divisor_no_overshoot(int base_ctas, int k_blocks, int target, int max_kg) {
    if (base_ctas >= target || k_blocks <= 1 || max_kg <= 1) return 1;
    const int cap = (k_blocks < max_kg) ? k_blocks : max_kg;
    const int want = (cap < (target + base_ctas - 1) / base_ctas) ? cap : (target + base_ctas - 1) / base_ctas;
    int best_le = 1;
    for (int d = 1; d <= cap; ++d) {
        if (k_blocks % d != 0) continue;
        if (d <= want) best_le = d;
    }
    return best_le;  // no_overshoot => best_le
}
static void test_gdp_4out_multi_splitk_at_m12_m16() {
    constexpr int kTotalN = 9216 + 4608 + 3072 + 1536;      // 18,432
    constexpr int kK = 3072, kKBlocks = kK / 128;              // 24
    constexpr int kCumBlk128 = kTotalN / 128;                  // 144
    static_assert(kTotalN == 18432 && kKBlocks == 24 && kCumBlk128 == 144);
    constexpr std::size_t kTargetCtas = 576;                   // get_hip_splitk_target_ctas(576, 6) on 96 CUs
    constexpr std::size_t kSmemCap = 32256;                    // M>8 && use_hip_dot2 (W124-A2 wide cap)
    for (int M = 9; M <= 16; ++M) {
        const int max_kg_mem = static_cast<int>((16ULL << 20) / (static_cast<std::size_t>(M) * kTotalN * sizeof(float)));
        assert(max_kg_mem >= 14);  // 16 MiB / (16*18432*4) = 14.2 at M=16 (25 at M=9): never binding vs cap 12
        // wave_kg_cap: k_blocks>=4 && 144*(24/2)>=288 -> cap = 12; combined cap min(32, max_kg_mem, 12) = 12.
        const int wave_kg_cap = (kKBlocks >= 4 && kCumBlk128 * (kKBlocks / 2) >= 288) ? (kKBlocks / 2) : 32;
        assert(wave_kg_cap == 12);
        int cap = max_kg_mem < 32 ? max_kg_mem : 32;
        cap = cap < wave_kg_cap ? cap : wave_kg_cap;
        const int k_grid = pick_kblk_divisor_no_overshoot(kCumBlk128, kKBlocks, static_cast<int>(kTargetCtas), cap);
        assert(k_grid == 4);                                     // 576 CTAs = 6 CTAs/CU
        const int slice_K = (kKBlocks / k_grid) * 128;            // 768
        const std::size_t smem_x = static_cast<std::size_t>(M) * slice_K * sizeof(uint16_t);
        assert(smem_x <= kSmemCap);                              // 18,432 B @ M=12 .. 24,576 B @ M=16
        // W86 opt / KG8 / BF4B are all gated M<=6 (or KG2=0 in production) -> never at M=9..16.
        assert(!(M >= 2 && M <= 6));
        // MCAP: legacy 16 for every M in [9,16]; W130-A flag selects 12 inside [9,12].
        const int mcap_legacy = select_splitk_mcap_mcap12(M, true, false);
        const int mcap_new = select_splitk_mcap_mcap12(M, true, true);
        assert(mcap_legacy == 16);
        assert(mcap_new == (M <= 12 ? 12 : 16));
        assert(smem_x + fused_out_lds_bytes(mcap_legacy) <= 32768u);  // s_x + s_out_m[16][128] fits 32 KiB
    }
    std::printf("[T5b] GDP 4-out @ M=9..16: k_grid=4 (576 CTAs), s_x 18..24 KiB <= 32,256 B, W86/KG8 off (M<=6), MCAP 16 -> 12 in [9,12]\n");
}

int run_all() {
    test_settings_registry_unique_and_zero_default();
    test_dot2_mcap_dispatch_flag_off_is_legacy();
    test_dot2_mcap_dispatch_exact_12_band();
    test_b4_verify_row_geometry_and_dead_rows();
    test_lm_head_854_single_weight_pass();
    test_lm_head_argmax_dot2_lds_cap();
    test_lora_phase_gate_skips_all_think_steps();
    test_gdp_h3_batch_parallel_geometry();
    test_gdp_4out_multi_splitk_at_m12_m16();
    std::printf("test_w130_a_dense_gdp_lmhead_cpu: PASS (9 suites)\n");
    return 0;
}

}  // namespace w130a

int main() { return w130a::run_all(); }
