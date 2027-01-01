#pragma once

// Wave-81 Track 3: Opt-in 48-CTA GDP-H3 HalfDV (SplitHalfDV + single-launch FusedHalfDV48)
// and fused Router Top-K + Exl3GroupPlanDev (+ optional overlapped WHT-128 PreRot).
//
// All kernels live in dedicated TU `csrc/nemochonk/nemochonk_w81_gdp_router.cu` compiled with
// `-mllvm -amdgpu-enable-vopd=0 -ffp-contract=off` (0 VOPD, 0 live VOPD, 0/0 spills,
// 0 mutable __device__ globals, 0 Arg::Opaque under graph_any_order::parse_signature()).

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(NEFON_USE_HIP)
#include "nemochonk_kernels.cuh"
#include "nemochonk_moe_pool.cuh"
#endif

#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w81_gdp_router {

// Per-engine FusedHalfDV48 / Ghost96 epilogue scratch sizing (zero per-step memset; auto-reset by last CTA).
// Wave-108G: lifted kGdpGateMaxM from 8 -> 16 for BP-1S M=16. Default max_m=8 preserves 0 B VRAM delta when
// verify_buf_rows_ <= 8, while verify_buf_rows_ > 8 sizes dynamically up to kGdpGateMaxM (16).
static constexpr int kGdpGateMaxM = 16;
static constexpr int kGdpGateDefaultMaxM = 8;
static constexpr size_t kGdpGateSqFloatsPerHead = 4ULL;
static constexpr size_t kGdpGateDoneWordsPerHead = 32ULL;

inline constexpr int clamp_gdp_gate_max_m(int max_m) noexcept {
    return (max_m < 1) ? 1 : ((max_m > kGdpGateMaxM) ? kGdpGateMaxM : max_m);
}

inline constexpr size_t gdp_gate_sq_bytes(int H_V, int max_m = kGdpGateDefaultMaxM) noexcept {
    return (H_V > 0)
        ? (static_cast<size_t>(clamp_gdp_gate_max_m(max_m)) * static_cast<size_t>(H_V) * kGdpGateSqFloatsPerHead * sizeof(float))
        : 0ULL;
}

inline constexpr size_t gdp_gate_done_bytes(int H_V, int max_m = kGdpGateDefaultMaxM) noexcept {
    return (H_V > 0)
        ? (static_cast<size_t>(clamp_gdp_gate_max_m(max_m)) * static_cast<size_t>(H_V) * kGdpGateDoneWordsPerHead * sizeof(uint32_t))
        : 0ULL;
}

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(NEFON_USE_HIP)

// Wave-81 Option A1: 48-CTA x 256t drop-in SplitHalfDV replacement for H3Stage::HalfDV
// (75/83 VGPR, 16 w/SIMD, 2.6 KiB LDS, 0/0 spills, 0 VOPD).
// Requires: M in [1, 8], H_QK == H_V, DK == 128, DV == 64, R in [1, 3], conv_k == 4, 16B aligned.
void launch_w81_gdp_h3_split_halfdv(
    const float* qkv_raw,
    float* qkv_tmp,
    const float* conv_w,
    float* conv_state,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state,
    float* out_f32,
    int M,
    int H_V,
    int R,
    float* conv_state_hist,
    size_t conv_hist_stride,
    float* ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* d_early_stop,
    float* d_pre_conv_out,
    float* d_pre_ssm_out,
    float* dl_rows,
    float* dl_v4_m0,
    int dl_max_draft_rows,
    int dl_commit_m0_only,
    cudaStream_t stream);

// Wave-81 Option A2: Single-launch 48-CTA x 256t FusedHalfDV48 replacement for PrepareQK + HalfDV + gate_and_norm
// (101/113 VGPR, 12 w/SIMD, 8.7 KiB LDS, 0/0 spills, 0 VOPD, spin-free auto-reset epilogue).
// Precondition: (!conv_ring_save || ring_slots >= M) and non-null gate_sq_tmp + gate_done_tmp (zeroed once at init).
void launch_w81_gdp_h3_fused_halfdv48(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state,
    float* out_f32,
    int M,
    int H_V,
    int R,
    float* conv_state_hist,
    size_t conv_hist_stride,
    float* ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* d_early_stop,
    float* d_pre_conv_out,
    float* d_pre_ssm_out,
    float* dl_rows,
    float* dl_v4_m0,
    int dl_max_draft_rows,
    int dl_commit_m0_only,
    float* gate_sq_tmp,
    uint32_t* gate_done_tmp,
    cudaStream_t stream);

// Wave-85: 96-CTA x 256t QuarterDV (16 DV rows/CTA, 1 row/half-warp) VOPD-free DeltaLog
// READ_ONLY_GHOST kernel with fused cached z_gate + RMSNorm epilogue (reuses kGdpGateSqFloatsPerHead=4
// and gate_done_tmp with 0 B extra VRAM; 4x CTA parallelism vs legacy 24-CTA H3Stage::Full ghost).
// Returns false if preconditions are not met so caller can fall back cleanly.
bool launch_w85_gdp_h3_ghost_readonly(
    const float* qkv_raw,
    const float* conv_w,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* out_f32,
    int M,
    int H_V,
    int R,
    const float* z_gate,
    const float* o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    const int32_t* d_early_stop,
    const float* d_pre_conv_in,
    const float* d_pre_ssm_in,
    const float* dl_rows_in,
    const float* dl_v4_m0_in,
    int dl_max_draft_rows,
    float* gate_sq_tmp,
    uint32_t* gate_done_tmp,
    cudaStream_t stream);

// Wave-85: VOPD-free DeltaLog-GDP3 commit_all32 (R==3, conv_k==4, 16B aligned).
// Skips dead conv_state_slot0 loads when eff_acc >= 3 and unrolls j=1..3.
bool launch_w85_gdp_deltalog_commit_all32(
    float* ssm_state_slot0,
    float* conv_state_slot0,
    const float* dl_base,
    int num_layers,
    int n_acc,
    int max_draft_rows,
    int H_V,
    int C,
    int conv_k,
    cudaStream_t stream);

// Wave-81 Target B: Fused 1-CTA (128t) Router Top-K + Exl3GroupPlanDev (+ optional overlapped WHT-128 PreRot).
// Eliminates 28 launches & 28 barriers per verify step (M in [2, 16], E <= 512, top_k <= 16, M * top_k <= 256).
void launch_w81_router_topk_and_moe_plan(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    Exl3GroupPlanDev* plan,
    int M,
    int num_experts,
    int top_k,
    int grp_max_m,
    const int32_t* d_early_stop,
    bool fuse_prerot,
    const float* x_f32,
    const Exl3MoeExpertDev* experts,
    half* x_rot_pairs,
    int L,
    cudaStream_t stream,
    uint32_t root_row_mask = 1u);

// Wave-87 Track 1 (WSS-MoE, Lean 4.37.1 T16-T20):
// Compiled inside nemochonk_w81_gdp_router.cu (-mllvm -amdgpu-enable-vopd=0 -ffp-contract=off):
//   0 VOPD, 0 live VOPD, 0/0 spills, 0 mutable __device__ globals, 0 Arg::Opaque.
//
// 1. Part 1 Wiener-Sphere shrinkage router_topk (0 extra kernel launches vs legacy router_topk).
//    Applies w *= __half2float(wss_phi_row[eid]) inline after NORMALIZED_SIGMOID renorm.
void launch_wss_router_topk(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    const half* wss_phi_row,
    int32_t* topk_ids,
    float* topk_weights,
    int M,
    int num_experts,
    int top_k,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    uint32_t root_row_mask = 1u);

// 2. Part 2 standalone batch-aware singleton-only L1/tangent-sphere pruner (M in [2, 17], K <= 16).
//    No-op for M < 2 or eps <= 0. Marks pruned singleton slots topk_ids=-1, topk_weights=0.0f.
void launch_wss_moe_singleton_prune(
    int32_t* topk_ids,
    float* topk_weights,
    const half* wss_nu_row,
    int M,
    int num_experts,
    int top_k,
    int k_min,
    int d_lat,
    float z_sigma,
    float eps,
    const int32_t* d_early_stop,
    cudaStream_t stream);

// 3. Fused Router Top-K + Part 1 Wiener phi + Part 2 Singleton Prune + Exl3GroupPlanDev (+ PreRot).
//    0 extra kernel launches when NEFON_ROUTER_MOE_PLAN_FUSE >= 1.
void launch_w81_router_topk_and_moe_plan_wss(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    Exl3GroupPlanDev* plan,
    int M,
    int num_experts,
    int top_k,
    int grp_max_m,
    const int32_t* d_early_stop,
    bool fuse_prerot,
    const float* x_f32,
    const Exl3MoeExpertDev* experts,
    half* x_rot_pairs,
    int L,
    const half* wss_phi_row,
    const half* wss_nu_row,
    float wss_singleton_eps,
    int wss_k_min,
    int wss_d_lat,
    float wss_z_sigma,
    cudaStream_t stream,
    uint32_t root_row_mask = 1u);
#endif

} // namespace w81_gdp_router
} // namespace nemochonk
} // namespace hf
