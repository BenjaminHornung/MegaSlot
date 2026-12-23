#pragma once

#include "env_compat.hpp"
#include "nemochonk_lora.hpp"
#include "nemochonk_runtime_lora.cuh"

#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {

// Block-1C (W3A-1): 2-Stage Horizontal {wq, wk, wv} + Vertical 3-Slot Fused RDNA3 LoRA
// ("Option A + B").
//
// Why 2-stage instead of single-pass Block-1B:
//   On RX 7900 XTX (gfx1100, 96 CUs / 48 WGPs), single-pass Block-1B launched only
//   1..4 CTAs/target (1..4% CU occupancy at r=64, in_dim=4096) and regressed to
//   33.06 ms/step vs 15-18 ms/step for 2-stage P2-B (64 CTAs in Stage 1).
//
// Option A + B in 2 stages keeps FULL CU saturation while collapsing {wq, wk, wv} x 3 slots:
//   - Stage 1: grid.x = r_q + r_k + r_v (192 CTAs @ r=64 across 96 CUs = 2 CTAs/CU!).
//              Reads shared `x` and processes up to 3 slots sequentially (0 SGPR spills,
//              100% HIP-graph-safe live Slot-2 pointer indirection). Strictly Wave32
//              __shfl_down (ROCm #6384 safe) + ONE CTA-uniform __syncthreads() (LLVM #207883).
//              Writes d_tmp[((t * num_slots + s) * M + m) * max_rank + r] (0.0f if inactive).
//   - Stage 2: grid.x = blocks_q + blocks_k + blocks_v with BT=64 (2 Wave32s = 1 exact 128 B
//              cache line of BF16 B_T[r, o]; 72 CTAs for {4096,256,256}, 128 CTAs for
//              {4096,2048,2048} vs 36/64 at BT=128 or 18/32 at BT=256).
//              Reads L2/K$-resident wave-uniform d_tmp (0 B LDS, 0 barriers) + coalesced
//              transposed B_T[r, o] (unroll-4 over r) and performs EXACTLY ONE
//              y[m * eff_stride + o] += acc[m] RMW per active (m, o).
//
// Scratch footprint (100% L2-resident on 6 MiB RDNA3 L2 / 96 MiB Infinity Cache):
//   - 3 targets x 1 slot x M=7  x R=64 x 4 B =  5,376 B ( 5.25 KiB)
//   - 3 targets x 1 slot x M=11 x R=64 x 4 B =  8,448 B ( 8.25 KiB)
//   - 3 targets x 3 slot x M=11 x R=64 x 4 B = 25,344 B (24.75 KiB)
// Existing engine `d_lora_tmp_` allocates `3 * max_chunk_ * max_rank` floats
// (at default max_chunk_=512, R=64: 98,304 floats = 384 KiB -> 15.5x headroom!).
constexpr int kLoraQkv2StageMaxM         = 11;
constexpr int kLoraQkv2StageMaxRank      = 64; // Nominal rank; kernels support any rank fitting tmp_capacity_floats
constexpr int kLoraQkv2StageNumSlots     = 3;
constexpr int kLoraQkv2StageMaxTargets   = 3;
constexpr int kLoraQkv2StageWarpWidth    = 32; // STRICTLY 32 on HIP/RDNA3 (avoid ROCm #6384)
constexpr int kLoraQkv2Stage1Threads     = 256; // 8 Wave32 warps
constexpr int kLoraQkv2Stage1NumWarps    = kLoraQkv2Stage1Threads / kLoraQkv2StageWarpWidth; // 8
constexpr int kLoraQkv2Stage2Threads     = 64;  // 2 Wave32 warps = 1 exact 128 B cache line of BF16 B_T
constexpr int kLoraQkv2Stage2ThreadsWide = 128; // 4 Wave32 warps = 256 B coalesced (36 CTAs @ 4096/256/256)

// Pure (uncached) environment parser for Block-1C 2-stage horizontal QKV + 3-slot LoRA.
// Honors MEGASLOT_LORA_QKV_2STAGE over NEFON_LORA_QKV_2STAGE via hf::env::get().
// Defaults to true (1). Production callers MUST use lora_qkv_2stage_enabled().
inline bool parse_lora_qkv_2stage_env() noexcept {
    const char* v = hf::env::get("NEFON_LORA_QKV_2STAGE");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    if (v[0] == '0' && v[1] == '\0') {
        return false;
    }
    auto ieq_char = [](char a, char b) noexcept {
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        return a == b;
    };
    if (ieq_char(v[0], 'f') && ieq_char(v[1], 'a') && ieq_char(v[2], 'l') &&
        ieq_char(v[3], 's') && ieq_char(v[4], 'e') && v[5] == '\0') {
        return false;
    }
    if (ieq_char(v[0], 'o') && ieq_char(v[1], 'f') && ieq_char(v[2], 'f') && v[3] == '\0') {
        return false;
    }
    if (ieq_char(v[0], 'n') && ieq_char(v[1], 'o') && v[2] == '\0') {
        return false;
    }
    return true;
}

// Process-wide cached feature gate for Block-1C 2-stage horizontal QKV + 3-slot LoRA.
// Defaults to true (1). Set NEFON_LORA_QKV_2STAGE=0 (or MEGASLOT_*) to fall back
// cleanly to per-target launch_nemochonk_runtime_lora_add_3slot.
inline bool lora_qkv_2stage_enabled() noexcept {
    static const bool cached = parse_lora_qkv_2stage_env();
    return cached;
}

// Overflow-safe exact d_tmp sizing in FP32 elements:
//   num_targets * num_slots * M * max_rank
// Returns 0 on any non-positive input, or ~size_t(0) on size_t overflow.
inline constexpr size_t lora_qkv_2stage_tmp_floats(
    int num_targets,
    int num_slots,
    int M,
    int max_rank) noexcept
{
    if (num_targets <= 0 || num_slots <= 0 || M <= 0 || max_rank <= 0) {
        return 0u;
    }
    constexpr size_t kMax = ~static_cast<size_t>(0);
    const size_t t = static_cast<size_t>(num_targets);
    const size_t s = static_cast<size_t>(num_slots);
    const size_t m = static_cast<size_t>(M);
    const size_t r = static_cast<size_t>(max_rank);
    if (t > kMax / s) return kMax;
    const size_t ts = t * s;
    if (ts > kMax / m) return kMax;
    const size_t tsm = ts * m;
    if (tsm > kMax / r) return kMax;
    return tsm * r;
}

// Overflow-safe exact d_tmp sizing in bytes.
inline constexpr size_t lora_qkv_2stage_tmp_bytes(
    int num_targets,
    int num_slots,
    int M,
    int max_rank) noexcept
{
    constexpr size_t kMax = ~static_cast<size_t>(0);
    const size_t floats = lora_qkv_2stage_tmp_floats(num_targets, num_slots, M, max_rank);
    if (floats == kMax || floats > kMax / sizeof(float)) return kMax;
    return floats * sizeof(float);
}

// Bijective flat index into d_tmp[num_targets, num_slots, M, max_rank].
inline constexpr size_t lora_qkv_2stage_tmp_index(
    int t,
    int s,
    int m,
    int r,
    int num_slots,
    int M,
    int max_rank) noexcept
{
    return (((static_cast<size_t>(t) * static_cast<size_t>(num_slots) +
              static_cast<size_t>(s)) * static_cast<size_t>(M) +
             static_cast<size_t>(m)) * static_cast<size_t>(max_rank)) +
           static_cast<size_t>(r);
}

// Stage-1 CTA count: r_q + r_k + r_v, where r_t = active_t ? max_rank : 0.
inline constexpr int lora_qkv_2stage_stage1_blocks(
    int max_rank,
    bool q_active,
    bool k_active,
    bool v_active) noexcept
{
    if (max_rank <= 0) return 0;
    const int n_act = (q_active ? 1 : 0) + (k_active ? 1 : 0) + (v_active ? 1 : 0);
    return max_rank * n_act;
}

// Stage-2 output tile width BT (default 64 = 2 Wave32 warps = 1 exact 128 B cache line of BF16 B_T).
inline constexpr int lora_qkv_2stage_stage2_bt() noexcept {
    return kLoraQkv2Stage2Threads;
}

inline constexpr int lora_qkv_2stage_stage2_blocks(
    int out_dim,
    int bt = kLoraQkv2Stage2Threads) noexcept
{
    if (out_dim <= 0 || bt <= 0) return 0;
    return (out_dim + bt - 1) / bt;
}

// Host eligibility check for the 2-stage horizontal QKV + vertical 3-slot fast path.
// Whenever false, launch_nemochonk_lora_qkv_2stage_3slot cleanly falls back to
// per-target launch_nemochonk_runtime_lora_add_3slot.
inline constexpr bool lora_qkv_2stage_can_use(
    int M,
    int max_rank,
    int num_slots,
    size_t tmp_capacity_floats,
    bool coalesced_mtiled,
    bool qkv_2stage_env) noexcept
{
    if (!qkv_2stage_env || !coalesced_mtiled) return false;
    if (M < 1 || M > kLoraQkv2StageMaxM) return false;
    if (max_rank <= 0) return false;
    if (num_slots != 1 && num_slots != kLoraQkv2StageNumSlots) return false;
    const size_t needed = lora_qkv_2stage_tmp_floats(
        kLoraQkv2StageMaxTargets, num_slots, M, max_rank);
    constexpr size_t kMax = ~static_cast<size_t>(0);
    return needed > 0u && needed < kMax && tmp_capacity_floats >= needed;
}

// Maximum Stage-1 LDS bytes: sh_red[num_slots][max_m][kLoraQkv2Stage1NumWarps] (FP32).
//   1 slot,  M<=11: 1 * 11 * 8 * 4 =   352 B
//   3 slots, M<=11: 3 * 11 * 8 * 4 = 1,056 B
// Stage 2 uses 0 B LDS and 0 barriers (wave-uniform scalar/L2 reads from d_tmp).
inline constexpr size_t lora_qkv_2stage_stage1_lds_bytes(
    int num_slots,
    int max_m) noexcept
{
    if (num_slots <= 0 || max_m <= 0) return 0u;
    return static_cast<size_t>(num_slots) *
           static_cast<size_t>(max_m) *
           static_cast<size_t>(kLoraQkv2Stage1NumWarps) *
           sizeof(float);
}

// Exact HIP-graph launch-node accounting for a model with `total_targets` LoRA
// targets containing `qkv_groups` shared-x sibling triples {wq, wk, wv}.
struct LoraQkv2StageLaunchCounts {
    int baseline_2stage_nodes = 0;    // 2 * total_targets * active_slots
    int p2b_vertical_3slot_nodes = 0; // 2 * total_targets
    int qkv_2stage_nodes = 0;         // 2 * (total_targets - 2 * qkv_groups)
};

inline constexpr LoraQkv2StageLaunchCounts compute_lora_qkv_2stage_launch_counts(
    int total_targets,
    int qkv_groups,
    int active_slots) noexcept
{
    LoraQkv2StageLaunchCounts c{};
    const int targets = (total_targets < 0) ? 0 : total_targets;
    const int groups  = (qkv_groups < 0) ? 0 : qkv_groups;
    const int slots   = (active_slots < 0) ? 0 : active_slots;
    const int capped_groups = (3 * groups <= targets) ? groups : (targets / 3);
    c.baseline_2stage_nodes = 2 * targets * slots;
    if (slots > 0) {
        c.p2b_vertical_3slot_nodes = 2 * targets;
        c.qkv_2stage_nodes         = 2 * (targets - 2 * capped_groups);
    }
    return c;
}

#if NEFON_RUNTIME_LORA_HAS_GPU_HEADERS
// 2-Stage Horizontal shared-x 3-target ({wq, wk, wv}) + Vertical 3-slot Runtime LoRA launcher.
//
// Matches launch_nemochonk_lora_singlepass_qkv_3slot's parameter contract plus
// `tmp_capacity_floats` (placed directly after `tmp_stride_per_slot` before `stream`).
//
// Any target with `slot_t < 0`, `y_t == nullptr`, or `out_t <= 0` gets 0 CTAs in both stages
// and leaves its output buffer and d_tmp plane untouched.
// `stride_t == 0` means packed (`eff_stride_t = out_t`); padding columns [out_t, eff_stride_t)
// and phase-gated-off rows are left bit-exact untouched.
// If `d_tmp == nullptr`, `!lora_qkv_2stage_can_use(...)` (including undersized
// `tmp_capacity_floats` or `M > kLoraQkv2StageMaxM`), falls back cleanly to per-target
// `launch_nemochonk_runtime_lora_add_3slot`.
void launch_nemochonk_lora_qkv_2stage_3slot(
    const RuntimeLoRASlotDesc* d_slot0_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* d_slot1_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* const* d_slot2_ptr, // nullable (indirect hot-pool pointer)
    int slot_q, float* y_q, int out_q, int stride_q,
    int slot_k, float* y_k, int out_k, int stride_k,
    int slot_v, float* y_v, int out_v, int stride_v,
    const float* x,
    int M,
    int in_dim,
    float* d_tmp,
    int tmp_stride_per_slot,
    size_t tmp_capacity_floats,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags = nullptr,
    const int32_t* d_early_stop = nullptr);
#endif // NEFON_RUNTIME_LORA_HAS_GPU_HEADERS

} // namespace nemochonk
} // namespace hf
