#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hf {
namespace nemochonk {

// ============================================================================
// NemoChonk (Mistral-5) Kernel & CPU Reference Declarations
// Supports both NVIDIA CUDA and AMD HIP (NEFON_USE_HIP=1 via hip_compat).
// ============================================================================

// Byte stride helpers for DSA FP8 & KVarN K4V2 caches:
//   FP8 KV row (D=256, group=128): 256 B K + 256 B V + 4 * float UE8M0 scales = 528 B
//   K4V2 KV row (D=256, group=32): 128 B K4 + 64 B V2 + 8*2 B Ks + 8*2 B Vs + 8*2 B Vzp = 240 B
//   Idx K row (idx_d=128):         128 B K + 1 * float UE8M0 scale          = 132 B
constexpr int DSA_KV_QUANT_GROUP = 128;
constexpr int DSA_KV_K4V2_GROUP  = 32;

__host__ __device__ __forceinline__ size_t dsa_kv_row_bytes(int D) {
    const size_t n_groups = static_cast<size_t>((D + DSA_KV_QUANT_GROUP - 1) / DSA_KV_QUANT_GROUP);
    return static_cast<size_t>(2) * static_cast<size_t>(D) + static_cast<size_t>(2) * n_groups * sizeof(float);
}

__host__ __device__ __forceinline__ size_t dsa_kv_row_bytes_k4v2(int D) {
    const size_t n_groups = static_cast<size_t>((D + DSA_KV_K4V2_GROUP - 1) / DSA_KV_K4V2_GROUP);
    const size_t k_packed = static_cast<size_t>((D + 1) / 2);
    const size_t v_packed = static_cast<size_t>((D + 3) / 4);
    const size_t meta_bytes = static_cast<size_t>(3) * n_groups * sizeof(uint16_t); // Ks, Vs, Vzp (FP16)
    return (k_packed + v_packed + meta_bytes + static_cast<size_t>(15)) & ~static_cast<size_t>(15);
}

__host__ __device__ __forceinline__ size_t dsa_idx_k_row_bytes(int idx_d) {
    return static_cast<size_t>(idx_d) + sizeof(float);
}

// ============================================================================
// 1. Wide Residual (num_residuals=3, max_forget=0.1f)
// ============================================================================

// Broadcasts emb [M, H] -> streams [M, num_res, H].
void launch_wide_res_init(
    const float* emb,
    float* streams,
    int M, int H, int num_res,
    cudaStream_t stream);

// Weighted sum across residual streams with sigmoid(read_logit[s]) + RMSNorm.
// norm_w [H] is 1-centered RMSNorm weight (optional nullptr -> unit weight).
void launch_wide_res_read_rmsnorm(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps,
    cudaStream_t stream);

// Updates residual streams in-place:
//   u = update + (extra_update ? extra_update : 0)
//   w_s = 2 * sigmoid(write_logit[s])
//   ret_s = 1 - max_forget * sigmoid(-retention_logit[s])
//   streams[m, s, d] = streams[m, s, d] * ret_s + u * w_s
void launch_wide_res_write(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res,
    cudaStream_t stream);

// Fused WideWrite + 1 or 2 WideRead+RMSNorm targets in a single kernel launch.
// out2 / read_logit2 / norm_w2 are optional (pass nullptr for single-read mode).
void launch_wide_res_write_and_dual_read_rmsnorm(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream);

// ============================================================================
// 2. Clamped Squared-ReLU, RMSNorm, LayerNorm, Vector Add
// ============================================================================

// In-place: c = clamp_scale * tanh(x / clamp_scale); r = max(0, c); x = r * r.
void launch_clamped_relu2_inplace(
    float* x,
    size_t n,
    float clamp_scale,
    cudaStream_t stream);

void launch_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int M, int H, float eps,
    cudaStream_t stream);

// Standard LayerNorm: (x - mean) * rsqrt(var + eps) * w + b (w and b optional nullptr).
void launch_layernorm_f32(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int M, int H, float eps,
    cudaStream_t stream);

void launch_vec_add_f32(
    const float* a,
    const float* b,
    float* out,
    size_t n,
    cudaStream_t stream);

// ============================================================================
// 3. GDP (Gated Delta Product: H_QK=24, H_V=24, DK=128, DV=64, R=3, conv_k=4)
// ============================================================================

// Causal depthwise conv1d over C channels with SiLU(dot) applied in-place to qkv_f32 [M, C].
// conv_w_f32: [C, conv_k], conv_state_f32: [C, conv_k - 1] updated in-place.
// state_hist: optional [(M - 1) * hist_stride] rollback snapshots at m * hist_stride + c * (conv_k - 1) + k for m < M - 1.
void launch_gdp_conv1d_silu(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    cudaStream_t stream,
    float* state_hist = nullptr,
    size_t hist_stride = 0);

// Computes GDP decay g[M, V_HEADS] and update step sizes beta[M, V_HEADS, num_householder]:
//   g[m, h] = -exp(a_log[h]) * softplus(decay_raw[m, h] + dt_bias[h]) (clamped >= lower_bound if has_lower_bound)
//   beta[m, h, u] = sigmoid(beta_raw[m, h, u])
void launch_gdp_compute_gates(
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float* g_out,
    float* beta_out,
    int M, int V_HEADS, int num_householder,
    cudaStream_t stream,
    float decay_shift = 0.0f);

// GDP Householder-R recurrence with state [H_V, DV, DK] FP32.
// qkv_convolved [M, H_QK*DK + H_QK*R*DK + H_V*R*DV]: head-major, Householder-inner for k [h,u,dk] and v [h,u,dv].
// state_hist: optional [(M - 1) * hist_stride] snapshots at m * hist_stride + h * DV * DK + ... for m < M - 1.
void launch_gdp_recurrence_h3(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream,
    float* state_hist = nullptr,
    size_t hist_stride = 0);

// Mamba2 norm_before_gate=False:
//   1) val = out_f32[m, h, d] * silu(z_gate_f32[m, h, d])
//   2) Group RMSNorm over d in 0..DV-1, scaled by o_norm_w[h * DV + d].
void launch_gdp_mamba2_gate_and_norm(
    float* out_f32,
    const float* z_gate_f32,
    const float* o_norm_w,
    int M, int V_HEADS, int DV, float eps,
    cudaStream_t stream);

// STATETIER Value-Axis INT8 GDP state compression/decompression:
// state_f32 is [num_heads_total, DV, DK]. Each (head_idx, dk) row of DV floats
// stores an IEEE-754 FP32 scale = (amax > 0 ? max(amax / 127.0f, 1e-30f) : 0.0f) and INT8 elements.
void launch_gdp_state_quant_vaxis_i8(
    const float* state_f32,
    int8_t* out_q,
    float* out_scale_f32,
    int num_heads_total,
    int DK,
    int DV,
    cudaStream_t stream = nullptr);

void launch_gdp_state_dequant_vaxis_i8(
    const int8_t* q_in,
    const float* scale_f32,
    float* out_state_f32,
    int num_heads_total,
    int DK,
    int DV,
    cudaStream_t stream = nullptr);

// ============================================================================
// 4. DSA Sparse MQA + FP8 KV/Indexer (n_heads=16, n_kv_heads=1, D=256)
// ============================================================================

// Quantizes K [M, D] and V [M, D] per 128-element group with power-of-2 UE8M0 float scale,
// writing 528-byte rows (for D=256) at past_len + m in kv_cache_bytes.
void launch_dsa_kv_quant_store_fp8(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    cudaStream_t stream);

// Prepares indexer queries and scales weights: iw_scaled = iw_in / sqrt(idx_h * idx_d).
void launch_dsa_idx_q_prepare(
    const float* iq_in,
    const float* iw_in,
    float* iq_out,
    float* iw_scaled_out,
    int M, int idx_h, int idx_d,
    cudaStream_t stream);

// Applies LayerNorm(idx_d, norm_eps) with weight+bias, FP8 per-token power-of-2 quant,
// writing 132-byte rows (for idx_d=128) at past_len + m in idx_k_cache_bytes.
void launch_dsa_idx_k_quant_store_fp8(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d,
    cudaStream_t stream);

// Scores indexer keys and selects exact Top-K indices per token m.
// Dense fast-path when past_len + M <= topk: sets d_topk_counts[m] = past_len + m + 1.
// d_scores_scratch must hold at least M * (past_len + M) floats when past_len + M > topk.
void launch_dsa_idx_score_topk(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream);

// Causal NoPE MQA (n_kv_heads=1) over FP8 KV cache with online softmax in FP32.
// Dense when past_len + m + 1 <= topk_cap; otherwise attends over d_topk_idx[m, 0..topk_cap-1].
void launch_dsa_sparse_mqa_fp8(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream);

// Group-32 packed K4V2 (4-bit symmetric K + 2-bit asymmetric V, 240 B/tok for D=256) DSA KV store.
void launch_dsa_kv_quant_store_k4v2(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    cudaStream_t stream);

// Causal NoPE MQA (n_kv_heads=1) over group-32 packed K4V2 KV cache with online softmax in FP32.
void launch_dsa_sparse_mqa_k4v2(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream);

// Device-position (M=1 Graph-Capturable) DSA overloads: read past_len from *d_past_len on GPU.
// Call warmup_dsa_fast_scratch(stream) once outside graph capture before capturing sparse/split-KV graphs.
void warmup_dsa_fast_scratch(cudaStream_t stream);

void launch_dsa_kv_quant_store_fp8_dpos(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    const int32_t* d_past_len, int max_seq, int D,
    cudaStream_t stream);

void launch_dsa_kv_quant_store_k4v2_dpos(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    const int32_t* d_past_len, int max_seq, int D,
    cudaStream_t stream);

void launch_dsa_idx_k_quant_store_fp8_dpos(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    const int32_t* d_past_len, int max_seq, int idx_d,
    cudaStream_t stream);

void launch_dsa_idx_score_topk_dpos(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    bool sparse_mode, bool use_hist11, int max_seq_cap,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream);

void launch_dsa_sparse_mqa_fp8_dpos(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream);

void launch_dsa_sparse_mqa_k4v2_dpos(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream);

// ============================================================================
// 5. Latent-MoE Router (NORMALIZED_SIGMOID + router_biases, routed_scale=3.16f)
// ============================================================================

void launch_nemochonk_router_topk(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    cudaStream_t stream);

// PSR Training-Free Cache-Prior Reranking (arXiv:2610.34721) over Tier-0 VRAM residency:
//   - Always keeps top `psr_protect` (default 2) experts unchanged.
//   - Counts cold (`expert_to_slot[e] < 0`) experts among ranks `psr_protect..top_k-1`.
//   - If cold count > `psr_cap` (> 0), keeps the highest-scoring `psr_cap` cold experts and
//     deterministically replaces the lowest-scoring excess cold experts with the highest-scoring
//     VRAM-resident experts (`expert_to_slot[e] >= 0`) not already in `topk_ids`.
//   - Renormalizes `topk_weights` using NORMALIZED_SIGMOID (`w / sum(w) * routed_scale`).
//   - `psr_cap <= 0` is a strict no-op (bit-exact baseline).
void launch_nemochonk_psr_rerank(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    const int32_t* expert_to_slot,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    int psr_cap, int psr_protect,
    uint64_t* d_rerank_count,
    cudaStream_t stream,
    bool allow_zero_cap = false);

// Pure-CPU reference implementation of PSR cache-prior reranking (returns total experts replaced).
uint64_t nemochonk_psr_rerank_cpu(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    const int32_t* expert_to_slot,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    int psr_cap, int psr_protect,
    bool allow_zero_cap = false);

// ============================================================================
// 6. Deterministic CPU FP32 Reference Implementations
// ============================================================================
namespace cpu_ref {

void wide_res_init_cpu(
    const float* emb,
    float* streams,
    int M, int H, int num_res);

void wide_res_read_rmsnorm_cpu(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps);

// Convenience alias matching (M, num_residuals, dim, eps) parameter ordering.
void wide_res_read_rmsnorm(
    const float* residuals,
    const float* read_logits,
    const float* norm_w,
    float* out_normed,
    int M, int num_residuals, int dim, float eps);

void wide_res_write_cpu(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res);

void wide_res_write_and_dual_read_rmsnorm_cpu(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps);

void clamped_relu2_cpu(
    float* x,
    size_t n,
    float clamp_scale);

void rmsnorm_f32_cpu(
    const float* x,
    const float* w,
    float* out,
    int M, int H, float eps);

void layernorm_f32_cpu(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int M, int H, float eps);

void vec_add_f32_cpu(
    const float* a,
    const float* b,
    float* out,
    size_t n);

void gdp_conv1d_silu_cpu(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    float* state_hist = nullptr,
    size_t hist_stride = 0);

void gdp_compute_gates_cpu(
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float* g_out,
    float* beta_out,
    int M, int V_HEADS, int num_householder,
    float decay_shift = 0.0f);

void gdp_recurrence_h3_cpu(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    float* state_hist = nullptr,
    size_t hist_stride = 0);

void gdp_mamba2_gate_and_norm_cpu(
    float* out_f32,
    const float* z_gate_f32,
    const float* o_norm_w,
    int M, int V_HEADS, int DV, float eps);

void gdp_state_quant_vaxis_i8_cpu(
    const float* state_f32,
    int8_t* out_q,
    float* out_scale_f32,
    int num_heads_total,
    int DK,
    int DV);

void gdp_state_dequant_vaxis_i8_cpu(
    const int8_t* q_in,
    const float* scale_f32,
    float* out_state_f32,
    int num_heads_total,
    int DK,
    int DV);

void dsa_kv_quant_store_fp8_cpu(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D);

void dsa_idx_q_prepare_cpu(
    const float* iq_in,
    const float* iw_in,
    float* iq_out,
    float* iw_scaled_out,
    int M, int idx_h, int idx_d);

void dsa_idx_k_quant_store_fp8_cpu(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d);

void dsa_idx_score_topk_cpu(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* scores_scratch,
    int32_t* topk_idx,
    int32_t* topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk);

void dsa_sparse_mqa_cpu(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale);

void dsa_kv_quant_store_k4v2_cpu(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D);

void dsa_sparse_mqa_k4v2_cpu(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale);

void router_topk_cpu(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k);

using ::hf::nemochonk::nemochonk_psr_rerank_cpu;

} // namespace cpu_ref
} // namespace nemochonk
} // namespace hf
