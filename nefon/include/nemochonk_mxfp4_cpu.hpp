#pragma once

#include <cstdint>

namespace hf {
namespace nemochonk {

// Runtime + compile-time check for AVX-512F + AVX-512BW + AVX-512VL support.
bool has_avx512_mxfp4() noexcept;

// Cached activation threshold for W2 Squared-ReLU group/half-block zero-skipping
// (NEFON_NEMOCHONK_W2_ACT_THRESH, default 0.0f).
float nemochonk_cpu_w2_act_thresh_env() noexcept;

// Single-row MXFP4 dot product: w_q_row [K/2] (E2M1), w_s_row [K/32] (UE8M0), x [K] (FP32).
float mxfp4_vec_dot_scalar(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int K) noexcept;

float mxfp4_vec_dot_avx512(
    const uint8_t* w_q_row,
    const uint8_t* w_s_row,
    const float* x,
    int K) noexcept;

// Full-matrix MXFP4 GEMV: y[N] = W[N, K] @ x[K].
void mxfp4_gemv_scalar(
    const uint8_t* W_q,
    const uint8_t* W_s,
    const float* x,
    float* y,
    int N,
    int K) noexcept;

void mxfp4_gemv_avx512(
    const uint8_t* W_q,
    const uint8_t* W_s,
    const float* x,
    float* y,
    int N,
    int K) noexcept;

// Dispatches to mxfp4_gemv_avx512 when has_avx512_mxfp4() is true, else mxfp4_gemv_scalar.
void mxfp4_gemv_cpu(
    const uint8_t* W_q,
    const uint8_t* W_s,
    const float* x,
    float* y,
    int N,
    int K) noexcept;

// Row-range MoE W1 + ClampedReLU2 on CPU:
//   inter_out[j] = clamped_relu2(dot(w1[j], x), clamp_scale) for j in [j0, j1).
void mxfp4_moe_w1_clamped_relu2_rows_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const float* x,
    float* inter_out,
    int j0,
    int j1,
    int L,
    float clamp_scale) noexcept;

// Row-range MoE W2 weighted accumulation on CPU:
//   y_out[d] = sum_{e=0}^{num_experts-1} weights[e] * dot(w2_ptrs[e][d], inter_all[e]) for d in [d0, d1).
//   act_zero_thresh < 0 resolves via cached nemochonk_cpu_w2_act_thresh_env().
void mxfp4_moe_w2_accum_rows_cpu(
    const uint8_t* const* w2_q_ptrs,
    const uint8_t* const* w2_s_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0,
    int d1,
    int L,
    int FF,
    float act_zero_thresh = -1.0f) noexcept;

// Row-tile MoE W1 + ClampedReLU2 on CPU:
//   h_tile_out[j] = clamped_relu2(dot(w1[j], x_latent), clamp_scale) for j in [row_begin, row_end).
// h_tile_out is indexed by global hidden row j (i.e. h_full[row_begin..row_end)).
void mxfp4_moe_w1_clamped_relu2_tile_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const float* x_latent,
    int latent_dim,
    int row_begin,
    int row_end,
    float clamp_scale,
    float* h_tile_out) noexcept;

// Row-tile MoE W2 weighted accumulation on CPU with 32-group + 16-half-block zero-skip on h_full:
//   out_accum_tile[d] += weight * dot(w2[d], h_full) for d in [out_row_begin, out_row_end).
//   act_zero_thresh < 0 resolves via cached nemochonk_cpu_w2_act_thresh_env().
void mxfp4_moe_w2_accum_tile_cpu(
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* h_full,
    int hidden_dim,
    int out_row_begin,
    int out_row_end,
    float weight,
    float* out_accum_tile,
    float act_zero_thresh = -1.0f) noexcept;

// Single-expert MoE W1 + ClampedReLU2 + W2 accumulation on CPU for hidden rows [row_begin, row_end):
//   Computes h_buf[j] = clamped_relu2(dot(w1[j], x_latent), clamp_scale) for j in [row_begin, row_end),
//   then accumulates out_accum[d] += weight * sum_{j in [row_begin, row_end)} w2[d, j] * h_buf[j]
//   for d in [0, latent_dim). When row_begin == 0 && row_end == hidden_dim, runs the full pass directly.
void mxfp4_moe_expert_tile_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* x_latent,
    int latent_dim,
    int hidden_dim,
    float clamp_scale,
    float weight,
    int row_begin,
    int row_end,
    float* h_buf,
    float* out_accum,
    float act_zero_thresh = -1.0f) noexcept;

// Multi-token (M <= 4 strip-batched) single-expert MoE W1 + ClampedReLU2 + W2 accumulation on CPU:
//   Reuses each loaded MXFP4 w1/w2 weight block across up to 4 tokens simultaneously with L1-hot
//   hidden tiling and joint 32-group + 16-half-block zero-skip. Accumulates into out_batch[m * latent_dim + d] += ...
//   (caller zero-initializes out_batch; weights may be nullptr for unit weight).
void mxfp4_moe_expert_batch_cpu(
    const uint8_t* w1_q,
    const uint8_t* w1_s,
    const uint8_t* w2_q,
    const uint8_t* w2_s,
    const float* x_latent_batch,
    const float* weights,
    int M,
    int latent_dim,
    int hidden_dim,
    float clamp_scale,
    float* out_batch,
    float act_zero_thresh = -1.0f,
    int hidden_begin = 0,
    int hidden_end = -1) noexcept;

} // namespace nemochonk
} // namespace hf
