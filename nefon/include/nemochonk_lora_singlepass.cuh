#pragma once

#include "env_compat.hpp"
#include "nemochonk_lora.hpp"
#include "nemochonk_runtime_lora.cuh"

#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {

// Block-1B Single-Launch Fused A+B + Horizontal {wq, wk, wv} RDNA3 LoRA.
//
// Zero cooperative launch (avoids ROCm/rocm-systems #18829 grid.sync() hangs in graphs),
// zero persistent spin barriers, strictly Wave32 __shfl_down (avoids ROCm #6384),
// and exactly ONE CTA-uniform __syncthreads() per kernel (honors LLVM #207883).
// 100% HIP-graph-capture-safe.
constexpr int kLoraSinglePassMaxM       = 11;
constexpr int kLoraSinglePassMaxRank    = 64;
constexpr int kLoraSinglePassNumSlots   = 3;
constexpr int kLoraSinglePassMaxTargets = 3;
constexpr int kLoraSinglePassThreads    = 256; // 8 Wave32 warps
constexpr int kLoraSinglePassNumWarps   = kLoraSinglePassThreads / 32; // 8
constexpr int kLoraSinglePassBtLarge    = 1024; // 4 cols/thread when out_dim >= 1024
constexpr int kLoraSinglePassBtSmall    = 256;  // 1 col/thread  when out_dim <  1024

// Pure (uncached) environment parser for Block-1B Single-Pass + Horizontal LoRA.
// Honors MEGASLOT_LORA_SINGLE_PASS over NEFON_LORA_SINGLE_PASS via hf::env::get().
// Defaults to false (0, opt-in): on gfx1100 (96 CUs), 1..4 CTAs/target at r=64,in=4096
// underutilizes CU memory bandwidth vs 2-stage fused 3-slot (64 CTAs in Stage 1).
// Production callers MUST use lora_single_pass_enabled().
inline bool parse_lora_single_pass_env() noexcept {
    const char* v = hf::env::get("NEFON_LORA_SINGLE_PASS");
    if (v == nullptr || v[0] == '\0') {
        return false;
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

// Process-wide cached feature gate for Block-1B Single-Pass + Horizontal LoRA.
// Defaults to false (0, opt-in). Set NEFON_LORA_SINGLE_PASS=1 (or MEGASLOT_*) to enable.
inline bool lora_single_pass_enabled() noexcept {
    static const bool cached = parse_lora_single_pass_env();
    return cached;
}

// Output-column tile width BT selected per target out_dim:
//   out_dim >= 1024 -> BT = 1024 (4 cols/thread; 4096->4 CTAs, 3072->3, 12288->12)
//   out_dim <  1024 -> BT =  256 (1 col/thread;   256->1 CTA,   768->3)
inline constexpr int lora_single_pass_block_tile(int out_dim) noexcept {
    return (out_dim >= kLoraSinglePassBtLarge) ? kLoraSinglePassBtLarge : kLoraSinglePassBtSmall;
}

inline constexpr int lora_single_pass_cols_per_thread(int out_dim) noexcept {
    return lora_single_pass_block_tile(out_dim) / kLoraSinglePassThreads;
}

inline constexpr int lora_single_pass_grid_blocks(int out_dim) noexcept {
    if (out_dim <= 0) return 0;
    const int bt = lora_single_pass_block_tile(out_dim);
    return (out_dim + bt - 1) / bt;
}

// Maximum LDS bytes required by the single-pass Stage-1 -> Stage-2 handoff buffer
// sh_h[num_slots][max_m][max_rank] (FP32).
//   1 slot,  M<=11, r<=64: 1 * 11 * 64 * 4 = 2,816 B (2.75 KiB)
//   3 slots, M<=11, r<=64: 3 * 11 * 64 * 4 = 8,448 B (8.25 KiB)
inline constexpr size_t lora_single_pass_lds_bytes(
    int num_slots,
    int max_m,
    int max_rank = kLoraSinglePassMaxRank) noexcept
{
    if (num_slots <= 0 || max_m <= 0 || max_rank <= 0) return 0u;
    return static_cast<size_t>(num_slots) *
           static_cast<size_t>(max_m) *
           static_cast<size_t>(max_rank) *
           sizeof(float);
}

// Host eligibility check for the single-pass fused A+B kernels.
// Whenever false, launchers fall back to launch_nemochonk_runtime_lora_add_3slot.
inline constexpr bool lora_single_pass_can_use(
    int M,
    int max_rank,
    bool coalesced_mtiled,
    bool single_pass_env) noexcept
{
    return single_pass_env &&
           coalesced_mtiled &&
           M >= 1 && M <= kLoraSinglePassMaxM &&
           max_rank >= 0 && max_rank <= kLoraSinglePassMaxRank;
}

// Exact HIP-graph launch-node accounting for a model with `total_targets` LoRA
// targets containing `qkv_groups` shared-x sibling triples {wq, wk, wv}.
struct LoraLaunchCountSummary {
    int baseline_2stage_nodes = 0;       // 2 * total_targets * active_slots
    int p2b_vertical_3slot_nodes = 0;    // 2 * total_targets
    int singlepass_per_target_nodes = 0; // total_targets
    int horizontal_singlepass_nodes = 0; // total_targets - 2 * qkv_groups
};

inline constexpr LoraLaunchCountSummary compute_lora_launch_counts(
    int total_targets,
    int qkv_groups,
    int active_slots) noexcept
{
    LoraLaunchCountSummary s{};
    const int targets = (total_targets < 0) ? 0 : total_targets;
    const int groups  = (qkv_groups < 0) ? 0 : qkv_groups;
    const int slots   = (active_slots < 0) ? 0 : active_slots;
    const int capped_groups = (3 * groups <= targets) ? groups : (targets / 3);
    s.baseline_2stage_nodes = 2 * targets * slots;
    if (slots > 0) {
        s.p2b_vertical_3slot_nodes    = 2 * targets;
        s.singlepass_per_target_nodes = targets;
        s.horizontal_singlepass_nodes = targets - 2 * capped_groups;
    }
    return s;
}

#if NEFON_RUNTIME_LORA_HAS_GPU_HEADERS
// Single-target single-launch fused A+B 3-slot Runtime LoRA launcher.
// Collapses 2*active_slots serialized Stage-1+Stage-2 graph nodes into ONE node:
//   1 slot : 304 -> 152 nodes across 152 targets
//   3 slots: 912 -> 152 nodes across 152 targets
//
// `d_tmp`: only required on fallback (M > 11, tmp_stride_per_slot > 64,
//          !lora_coalesced_mtiled_enabled(), or !lora_single_pass_enabled()).
//          May be nullptr when running strictly on the single-pass fast path.
// `d_row_phase_flags`: optional M-byte row phase flags (0=Prompt, 1=Think, 2=Answer).
// `d_early_stop`: optional device int32 flag honored via MEGA_EARLY_EXIT_IF_STOPPED.
void launch_nemochonk_lora_singlepass_add_3slot(
    const RuntimeLoRASlotDesc* d_slot0_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* d_slot1_table,      // nullable (direct)
    const RuntimeLoRASlotDesc* const* d_slot2_ptr, // nullable (indirect hot-pool pointer)
    int slot_idx,
    const float* x,
    float* y,
    int M,
    int in_dim,
    int out_dim,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    int y_stride = 0,
    const uint8_t* d_row_phase_flags = nullptr,
    const int32_t* d_early_stop = nullptr);

// Horizontal shared-x 3-target ({wq, wk, wv}) single-launch fused A+B 3-slot launcher.
// Maps gridDim.x = blocks_q + blocks_k + blocks_v so ONE HIP graph node replaces
// 6 nodes (1 slot) or 18 nodes (3 slots) per attention block:
//   Core v6 (152 targets, 8 {wq,wk,wv} groups): 304 -> 136 (1 slot), 912 -> 136 (3 slots).
//
// Any target with `slot_t < 0`, `y_t == nullptr`, or `out_t <= 0` gets 0 CTAs.
// `stride_t == 0` means packed (`eff_stride_t = out_t`).
// Each target selects its own BT (1024 if out_t >= 1024 else 256) and computes
// Stage-1 h_t solely for its assigned target t while sharing x across all CTAs in L2/IC.
void launch_nemochonk_lora_singlepass_qkv_3slot(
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
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags = nullptr,
    const int32_t* d_early_stop = nullptr);
#endif // NEFON_RUNTIME_LORA_HAS_GPU_HEADERS

} // namespace nemochonk
} // namespace hf
