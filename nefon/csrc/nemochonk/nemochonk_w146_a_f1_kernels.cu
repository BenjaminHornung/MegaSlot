// ============================================================================
// WAVE-146-A: Standalone HIP kernel TU for:
//   - F1 Col-Tiled QKV + Z-Gate + Decay + Beta BF16 kernel
//     (<= 104 VGPR, <= 8 KiB LDS, STRICTLY 0 VGPR / 0 SGPR spills, 0 B priv)
//   - F2 tiny pack / unpack & BS_INT16_POW2 state conversion adapters
//
// All kernel basenames contain "gdp_" so graph_any_order.hpp routes them to
// QueueAffinity::Main, and all parameters are flat 1-level pointers or scalar
// types (no pointer-to-pointer, no opaque structs) -> known_accesses == true.
//
// Namespace rule: strictly hf::nemochonk::w146a.
// ============================================================================

#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w146a {

namespace {

__device__ __forceinline__ float w146a_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}

__device__ __forceinline__ float w146a_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2, 32));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1, 32));
    return v;
}

__device__ __forceinline__ float w146a_bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<unsigned int>(u) << 16);
}

__device__ __forceinline__ float w146a_silu_safe(float x) {
    if (x >= 0.0f) {
        const float e = __expf(-x);
        return x / (1.0f + e);
    }
    const float e = __expf(x);
    return x * (e / (1.0f + e));
}

} // namespace

// ============================================================================
// F1 Col-Tiled QKV + Z-Gate + Decay + Beta (BF16 weights, FP32 activations)
//
// Grid:  dim3((total_cols + 7) / 8, (M + 3) / 4)
// Block: 256 threads = 8 Wave32 warps (1 output column per warp)
// LDS:   s_x[4][128] = 2,048 B (<= 8,192 B ceiling)
// Each warp loads its single weight column slice while reading shared x tile
// from LDS across up to kF1TileM=4 tokens -> 4x weight reuse, ~40 VGPR, 0/0 spills.
// ============================================================================
__global__ __launch_bounds__(256)
void w146a_gdp_f1_coltiled_qkv_gate_bf16_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_k,
    const uint16_t* __restrict__ w_v,
    const uint16_t* __restrict__ w_z,
    const uint16_t* __restrict__ w_decay,
    const uint16_t* __restrict__ w_beta,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_z,
    float* __restrict__ out_decay,
    float* __restrict__ out_beta,
    int M,
    int H,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim,
    int pack_qkv_interleaved)
{
    __shared__ float s_x[kF1TileM * kF1TileK]; // 2,048 B

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int m_base = static_cast<int>(blockIdx.y) * kF1TileM;
    const int col    = static_cast<int>(blockIdx.x) * kF1ColsPerCta + warp;

    const int qkv_stride = q_dim + k_dim + v_dim;
    const int total_cols = qkv_stride + z_dim + decay_dim + beta_dim;
    const int m_cnt = (m_base + kF1TileM <= M) ? kF1TileM : (M - m_base);
    if (m_cnt <= 0) return;

    const uint16_t* w_row = nullptr;
    float* dst_base = nullptr;
    int dst_stride = 0;
    int dst_col = 0;
    const bool col_active = (col < total_cols);
    if (col_active) {
        if (col < q_dim) {
            dst_col = col;
            w_row = w_q + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_q;
            dst_stride = (pack_qkv_interleaved != 0) ? qkv_stride : q_dim;
        } else if (col < q_dim + k_dim) {
            dst_col = col - q_dim;
            w_row = w_k + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = (pack_qkv_interleaved != 0) ? (out_q + q_dim) : out_k;
            dst_stride = (pack_qkv_interleaved != 0) ? qkv_stride : k_dim;
        } else if (col < qkv_stride) {
            dst_col = col - q_dim - k_dim;
            w_row = w_v + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = (pack_qkv_interleaved != 0) ? (out_q + q_dim + k_dim) : out_v;
            dst_stride = (pack_qkv_interleaved != 0) ? qkv_stride : v_dim;
        } else if (col < qkv_stride + z_dim) {
            dst_col = col - qkv_stride;
            w_row = w_z + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_z;
            dst_stride = z_dim;
        } else if (col < qkv_stride + z_dim + decay_dim) {
            dst_col = col - qkv_stride - z_dim;
            w_row = w_decay + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_decay;
            dst_stride = decay_dim;
        } else {
            dst_col = col - qkv_stride - z_dim - decay_dim;
            w_row = w_beta + static_cast<size_t>(dst_col) * static_cast<size_t>(H);
            dst_base = out_beta;
            dst_stride = beta_dim;
        }
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int k0 = 0; k0 < H; k0 += kF1TileK) {
        const int k_tile = (k0 + kF1TileK <= H) ? kF1TileK : (H - k0);
        // Cooperatively stage x[m_base..m_base+m_cnt, k0..k0+k_tile] into LDS.
        for (int idx = tid; idx < m_cnt * kF1TileK; idx += 256) {
            const int tm = idx >> 7;
            const int tk = idx & (kF1TileK - 1);
            s_x[idx] = (tk < k_tile)
                ? x[static_cast<size_t>(m_base + tm) * static_cast<size_t>(H) +
                    static_cast<size_t>(k0 + tk)]
                : 0.0f;
        }
        __syncthreads();

        if (col_active) {
            for (int tk = lane; tk < k_tile; tk += 32) {
                const float wv = w146a_bf16_to_f32(w_row[k0 + tk]);
                acc0 = fmaf(s_x[tk], wv, acc0);
                if (m_cnt > 1) acc1 = fmaf(s_x[kF1TileK + tk], wv, acc1);
                if (m_cnt > 2) acc2 = fmaf(s_x[2 * kF1TileK + tk], wv, acc2);
                if (m_cnt > 3) acc3 = fmaf(s_x[3 * kF1TileK + tk], wv, acc3);
            }
        }
        __syncthreads();
    }

    if (col_active) {
        acc0 = w146a_warp_sum(acc0);
        if (m_cnt > 1) acc1 = w146a_warp_sum(acc1);
        if (m_cnt > 2) acc2 = w146a_warp_sum(acc2);
        if (m_cnt > 3) acc3 = w146a_warp_sum(acc3);
        if (lane == 0) {
            dst_base[static_cast<size_t>(m_base) * static_cast<size_t>(dst_stride) + dst_col] = acc0;
            if (m_cnt > 1) {
                dst_base[static_cast<size_t>(m_base + 1) * static_cast<size_t>(dst_stride) + dst_col] = acc1;
            }
            if (m_cnt > 2) {
                dst_base[static_cast<size_t>(m_base + 2) * static_cast<size_t>(dst_stride) + dst_col] = acc2;
            }
            if (m_cnt > 3) {
                dst_base[static_cast<size_t>(m_base + 3) * static_cast<size_t>(dst_stride) + dst_col] = acc3;
            }
        }
    }
}

// ============================================================================
// F2 Pack / Unpack Adapters (engine [M, C] <-> F2 [B, C, n_heads, ...])
// ============================================================================
__global__ __launch_bounds__(256)
void w146a_gdp_f2_pack_inputs_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ g_log_in,
    const float* __restrict__ beta_in,
    float* __restrict__ q_f2_out,
    float* __restrict__ k_f2_out,
    float* __restrict__ v_f2_out,
    float* __restrict__ g_f2_out,
    float* __restrict__ beta_f2_out,
    int M,
    int q_dim,
    int k_dim,
    int v_dim,
    int g_dim,
    int beta_dim)
{
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int qkv_stride = q_dim + k_dim + v_dim;
    const int total = qkv_stride + g_dim + beta_dim;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= total) return;

    const float* qkv_row = qkv_in + static_cast<size_t>(m) * static_cast<size_t>(qkv_stride);
    if (idx < q_dim) {
        q_f2_out[static_cast<size_t>(m) * static_cast<size_t>(q_dim) + idx] = qkv_row[idx];
    } else if (idx < q_dim + k_dim) {
        const int c = idx - q_dim;
        k_f2_out[static_cast<size_t>(m) * static_cast<size_t>(k_dim) + c] = qkv_row[idx];
    } else if (idx < qkv_stride) {
        const int c = idx - q_dim - k_dim;
        v_f2_out[static_cast<size_t>(m) * static_cast<size_t>(v_dim) + c] = qkv_row[idx];
    } else if (idx < qkv_stride + g_dim) {
        const int c = idx - qkv_stride;
        g_f2_out[static_cast<size_t>(m) * static_cast<size_t>(g_dim) + c] =
            g_log_in[static_cast<size_t>(m) * static_cast<size_t>(g_dim) + c];
    } else {
        const int c = idx - qkv_stride - g_dim;
        beta_f2_out[static_cast<size_t>(m) * static_cast<size_t>(beta_dim) + c] =
            beta_in[static_cast<size_t>(m) * static_cast<size_t>(beta_dim) + c];
    }
}

__global__ __launch_bounds__(256)
void w146a_gdp_f2_unpack_outputs_kernel(
    const float* __restrict__ f2_out,
    float* __restrict__ eng_out,
    size_t total_elems)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx < total_elems) {
        eng_out[idx] = f2_out[idx];
    }
}

// Converts FP32 state [B, n_heads, DV, DK] -> BS_INT16_POW2 (skipping slow heads).
__global__ __launch_bounds__(256)
void w146a_gdp_f2_state_fp32_to_bs_i16_kernel(
    const float* __restrict__ state_f32,
    int16_t* __restrict__ state_q_i16,
    int8_t* __restrict__ state_exp2_i8,
    const uint8_t* __restrict__ slow_head_mask,
    int B,
    int n_heads,
    int DV,
    int DK)
{
    const int warp_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int total_rows = B * n_heads * DV;
    if (warp_id >= total_rows) return;

    const int head_idx = (warp_id / DV) % n_heads;
    if (slow_head_mask != nullptr && slow_head_mask[head_idx] != 0u) return;

    const size_t row_off = static_cast<size_t>(warp_id) * static_cast<size_t>(DK);
    const float* src = state_f32 + row_off;
    int16_t* dst = state_q_i16 + row_off;

    float local_max = 0.0f;
    for (int c = lane; c < DK; c += 32) {
        const float v = src[c];
        if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
    }
    const float row_max = w146a_warp_max(local_max);

    int8_t exp2_val = 0;
    float inv_scale = 0.0f;
    if (isfinite(row_max) && row_max > 0.0f) {
        int e_frexp = 0;
        (void)frexpf(row_max, &e_frexp);
        int e = e_frexp - 1;
        if (e < kBsInt16MinExp) e = kBsInt16MinExp;
        if (e > kBsInt16MaxExp) e = kBsInt16MaxExp;
        exp2_val = static_cast<int8_t>(e);
        inv_scale = ldexpf(1.0f, kBsInt16Bias - e);
    }
    if (lane == 0) {
        state_exp2_i8[warp_id] = exp2_val;
    }
    for (int c = lane; c < DK; c += 32) {
        const float v = isfinite(src[c]) ? src[c] : 0.0f;
        const float qf = rintf(v * inv_scale);
        const float qc = fminf(fmaxf(qf, -static_cast<float>(kBsInt16MaxMag)),
                               static_cast<float>(kBsInt16MaxMag));
        dst[c] = static_cast<int16_t>(static_cast<int>(qc));
    }
}

__global__ __launch_bounds__(256)
void w146a_gdp_f2_state_bs_i16_to_fp32_kernel(
    const int16_t* __restrict__ state_q_i16,
    const int8_t* __restrict__ state_exp2_i8,
    const uint8_t* __restrict__ slow_head_mask,
    float* __restrict__ state_f32,
    int B,
    int n_heads,
    int DV,
    int DK)
{
    const int warp_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int total_rows = B * n_heads * DV;
    if (warp_id >= total_rows) return;

    const int head_idx = (warp_id / DV) % n_heads;
    if (slow_head_mask != nullptr && slow_head_mask[head_idx] != 0u) return;

    const float scale = ldexpf(1.0f, static_cast<int>(state_exp2_i8[warp_id]) - kBsInt16Bias);
    const size_t row_off = static_cast<size_t>(warp_id) * static_cast<size_t>(DK);
    const int16_t* src = state_q_i16 + row_off;
    float* dst = state_f32 + row_off;
    for (int c = lane; c < DK; c += 32) {
        dst[c] = static_cast<float>(src[c]) * scale;
    }
}

// ============================================================================
// Host launchers (noexcept, fail-closed validation)
// ============================================================================
Status launch_gdp_f1_coltiled_qkv_gate_bf16(
    const float* d_x,
    const uint16_t* d_w_q,
    const uint16_t* d_w_k,
    const uint16_t* d_w_v,
    const uint16_t* d_w_z,
    const uint16_t* d_w_decay,
    const uint16_t* d_w_beta,
    float* d_out_q,
    float* d_out_k,
    float* d_out_v,
    float* d_out_z,
    float* d_out_decay,
    float* d_out_beta,
    int M,
    int H,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim,
    int pack_qkv_interleaved,
    cudaStream_t stream) noexcept
{
    if (!d_x || !d_w_q || !d_w_k || !d_w_v || !d_w_z || !d_w_decay || !d_w_beta ||
        !d_out_q || !d_out_z || !d_out_decay || !d_out_beta) {
        return Status::NullPointer;
    }
    if (pack_qkv_interleaved == 0 && (!d_out_k || !d_out_v)) {
        return Status::NullPointer;
    }
    if (M <= 0 || M > kMaxBatchM || H <= 0 ||
        q_dim <= 0 || k_dim <= 0 || v_dim <= 0 ||
        z_dim <= 0 || decay_dim <= 0 || beta_dim <= 0) {
        return Status::InvalidShape;
    }
    const int total_cols = q_dim + k_dim + v_dim + z_dim + decay_dim + beta_dim;
    const dim3 grid(
        static_cast<unsigned>((total_cols + kF1ColsPerCta - 1) / kF1ColsPerCta),
        static_cast<unsigned>((M + kF1TileM - 1) / kF1TileM));
    w146a_gdp_f1_coltiled_qkv_gate_bf16_kernel<<<grid, kF1BlockThreads, 0u, stream>>>(
        d_x, d_w_q, d_w_k, d_w_v, d_w_z, d_w_decay, d_w_beta,
        d_out_q, d_out_k, d_out_v, d_out_z, d_out_decay, d_out_beta,
        M, H, q_dim, k_dim, v_dim, z_dim, decay_dim, beta_dim, pack_qkv_interleaved);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

Status launch_gdp_f2_pack_inputs(
    const float* d_qkv_in,
    const float* d_g_log_in,
    const float* d_beta_in,
    float* d_q_f2_out,
    float* d_k_f2_out,
    float* d_v_f2_out,
    float* d_g_f2_out,
    float* d_beta_f2_out,
    int B,
    int C,
    int n_heads,
    int DK,
    int DV,
    int R,
    cudaStream_t stream) noexcept
{
    if (!d_qkv_in || !d_g_log_in || !d_beta_in ||
        !d_q_f2_out || !d_k_f2_out || !d_v_f2_out || !d_g_f2_out || !d_beta_f2_out) {
        return Status::NullPointer;
    }
    if (B <= 0 || C <= 0 || n_heads <= 0 || DK <= 0 || DV <= 0 || R <= 0) {
        return Status::InvalidShape;
    }
    const int M = B * C;
    const int q_dim = n_heads * DK;
    const int k_dim = q_dim * R;
    const int v_dim = n_heads * R * DV;
    const int g_dim = n_heads;
    const int beta_dim = n_heads * R;
    const int total = q_dim + k_dim + v_dim + g_dim + beta_dim;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256), static_cast<unsigned>(M));
    w146a_gdp_f2_pack_inputs_kernel<<<grid, 256u, 0u, stream>>>(
        d_qkv_in, d_g_log_in, d_beta_in,
        d_q_f2_out, d_k_f2_out, d_v_f2_out, d_g_f2_out, d_beta_f2_out,
        M, q_dim, k_dim, v_dim, g_dim, beta_dim);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

Status launch_gdp_f2_unpack_outputs(
    const float* d_f2_out,
    float* d_eng_out,
    int B,
    int C,
    int n_heads,
    int DV,
    cudaStream_t stream) noexcept
{
    if (!d_f2_out || !d_eng_out) return Status::NullPointer;
    if (B <= 0 || C <= 0 || n_heads <= 0 || DV <= 0) return Status::InvalidShape;
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(C) *
                         static_cast<size_t>(n_heads) * static_cast<size_t>(DV);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    w146a_gdp_f2_unpack_outputs_kernel<<<grid, 256u, 0u, stream>>>(d_f2_out, d_eng_out, total);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

Status launch_gdp_f2_state_fp32_to_bs_i16(
    const float* d_state_f32,
    int16_t* d_state_q_i16,
    int8_t* d_state_exp2_i8,
    const uint8_t* d_slow_head_mask,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept
{
    if (!d_state_f32 || !d_state_q_i16 || !d_state_exp2_i8) return Status::NullPointer;
    if (B <= 0 || n_heads <= 0 || DV <= 0 || DK <= 0) return Status::InvalidShape;
    const int total_rows = B * n_heads * DV;
    const unsigned grid = static_cast<unsigned>((total_rows + 7) / 8);
    w146a_gdp_f2_state_fp32_to_bs_i16_kernel<<<grid, 256u, 0u, stream>>>(
        d_state_f32, d_state_q_i16, d_state_exp2_i8, d_slow_head_mask, B, n_heads, DV, DK);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

Status launch_gdp_f2_state_bs_i16_to_fp32(
    const int16_t* d_state_q_i16,
    const int8_t* d_state_exp2_i8,
    const uint8_t* d_slow_head_mask,
    float* d_state_f32,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept
{
    if (!d_state_q_i16 || !d_state_exp2_i8 || !d_state_f32) return Status::NullPointer;
    if (B <= 0 || n_heads <= 0 || DV <= 0 || DK <= 0) return Status::InvalidShape;
    const int total_rows = B * n_heads * DV;
    const unsigned grid = static_cast<unsigned>((total_rows + 7) / 8);
    w146a_gdp_f2_state_bs_i16_to_fp32_kernel<<<grid, 256u, 0u, stream>>>(
        d_state_q_i16, d_state_exp2_i8, d_slow_head_mask, d_state_f32, B, n_heads, DV, DK);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

// ============================================================================
// Wave-148-A (F2): Per-slot conv1d(CK=4) + SiLU + L2-norm(Q*inv_sqrt_dk, K) +
//                  pack into F2 contiguous slices, with exact conv_state update.
//
// Grid:  dim3(n_heads, B)   (24 x 4 = 96 CTAs = 1 CTA/CU on RX 7900 XTX)
// Block: 256 threads (8 Wave32 warps), 0 B LDS, 0/0 spills.
//   warp 0     : Q [DK=128], 4 floats/lane
//   warp 1..3  : K[u=0..2] [DK=128], 4 floats/lane
//   warp 4..6  : V[u=0..2] [DV=64], 2 floats/lane
//   warp 7     : g_log[b,t,h] and beta[b,t,h,0..2]
//
// If qkv_in == nullptr, reads raw Q/K/V directly in-place from q_f2/k_f2/v_f2
// (used when F1 direct-packed raw Q/K/V into F2's buffers).
// ============================================================================
__global__ __launch_bounds__(256)
void w146a_gdp_f2_conv_silu_l2_pack_slots_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const float* __restrict__ g_log_in,
    const float* __restrict__ beta_in,
    const int32_t* __restrict__ slot_ids,
    size_t conv_slot_stride,
    float* __restrict__ q_f2,
    float* __restrict__ k_f2,
    float* __restrict__ v_f2,
    float* __restrict__ g_f2,
    float* __restrict__ beta_f2,
    int B,
    int C,
    int n_heads)
{
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (h >= n_heads || b >= B || C <= 0) return;

    const int slot = slot_ids[b];
    if (slot < 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int DK = kGdpDk;
    constexpr int DV = kGdpDv;
    constexpr int R  = kGdpRank;
    const size_t q_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(DK);
    const size_t k_dim = q_dim * static_cast<size_t>(R);
    const size_t v_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R) * static_cast<size_t>(DV);
    const size_t qkv_stride = q_dim + k_dim + v_dim;
    const size_t g_dim = static_cast<size_t>(n_heads);
    const size_t beta_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(R);

    float* const c_slot = conv_state + static_cast<size_t>(slot) * conv_slot_stride;

    if (warp <= R) {
        // Q (warp == 0) or K[u = warp - 1] (warp == 1..3), 4 channels/lane
        const bool is_q = (warp == 0);
        const int u = warp - 1;
        const size_t local_base = is_q
            ? (static_cast<size_t>(h) * static_cast<size_t>(DK))
            : ((static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DK));
        const size_t ch_base = (is_q ? local_base : (q_dim + local_base)) + static_cast<size_t>(lane << 2);
        const size_t conv_off = ch_base * 3u;

        // Exact float4 weight & history packing matching gdp_decode_fused_h3_batch_parallel_kernel.
        const float4 w0 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u);
        const float4 w1 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u + 4u);
        const float4 w2 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u + 8u);
        const float4 w3 = *reinterpret_cast<const float4*>(conv_w + ch_base * 4u + 12u);

        const float4 p0 = *reinterpret_cast<const float4*>(c_slot + conv_off);
        const float4 p1 = *reinterpret_cast<const float4*>(c_slot + conv_off + 4u);
        const float4 p2 = *reinterpret_cast<const float4*>(c_slot + conv_off + 8u);
        float4 h0 = make_float4(p0.x, p0.w, p1.z, p2.y);
        float4 h1 = make_float4(p0.y, p1.x, p1.w, p2.z);
        float4 h2 = make_float4(p0.z, p1.y, p2.x, p2.w);

        const float4 cw0 = make_float4(w0.x, w1.x, w2.x, w3.x);
        const float4 cw1 = make_float4(w0.y, w1.y, w2.y, w3.y);
        const float4 cw2 = make_float4(w0.z, w1.z, w2.z, w3.z);
        const float4 cw3 = make_float4(w0.w, w1.w, w2.w, w3.w);

        for (int t = 0; t < C; ++t) {
            const size_t m = static_cast<size_t>(b * C + t);
            float* const dst = (is_q ? (q_f2 + m * q_dim) : (k_f2 + m * k_dim))
                               + local_base + static_cast<size_t>(lane << 2);
            const float* const src = (qkv_in != nullptr)
                ? (qkv_in + m * qkv_stride + ch_base)
                : dst;
            const float4 x = *reinterpret_cast<const float4*>(src);
            const float4 y = make_float4(
                w146a_silu_safe(fmaf(cw0.x, h0.x, fmaf(cw1.x, h1.x, fmaf(cw2.x, h2.x, cw3.x * x.x)))),
                w146a_silu_safe(fmaf(cw0.y, h0.y, fmaf(cw1.y, h1.y, fmaf(cw2.y, h2.y, cw3.y * x.y)))),
                w146a_silu_safe(fmaf(cw0.z, h0.z, fmaf(cw1.z, h1.z, fmaf(cw2.z, h2.z, cw3.z * x.z)))),
                w146a_silu_safe(fmaf(cw0.w, h0.w, fmaf(cw1.w, h1.w, fmaf(cw2.w, h2.w, cw3.w * x.w)))));
            h0 = h1; h1 = h2; h2 = x;

            float sq = w146a_warp_sum(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
            float inv = rsqrtf(sq + 1e-6f);
            if (is_q) inv *= kInvSqrtDk128;
            *reinterpret_cast<float4*>(dst) = make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
        }

        *reinterpret_cast<float4*>(c_slot + conv_off)      = make_float4(h0.x, h1.x, h2.x, h0.y);
        *reinterpret_cast<float4*>(c_slot + conv_off + 4u) = make_float4(h1.y, h2.y, h0.z, h1.z);
        *reinterpret_cast<float4*>(c_slot + conv_off + 8u) = make_float4(h2.z, h0.w, h1.w, h2.w);
    } else if (warp <= 2 * R) {
        // V[u = warp - (R + 1)] (warp == 4..6), 2 channels/lane for DV=64
        const int u = warp - (R + 1);
        const size_t local_base = (static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u)) * static_cast<size_t>(DV);
        const size_t ch0 = q_dim + k_dim + local_base + static_cast<size_t>(lane);
        const size_t ch1 = ch0 + 32u;

        const float4 w0 = *reinterpret_cast<const float4*>(conv_w + ch0 * 4u);
        const float4 w1 = *reinterpret_cast<const float4*>(conv_w + ch1 * 4u);
        float h0a = c_slot[ch0 * 3u],     h1a = c_slot[ch0 * 3u + 1u], h2a = c_slot[ch0 * 3u + 2u];
        float h0b = c_slot[ch1 * 3u],     h1b = c_slot[ch1 * 3u + 1u], h2b = c_slot[ch1 * 3u + 2u];

        for (int t = 0; t < C; ++t) {
            const size_t m = static_cast<size_t>(b * C + t);
            float* const dst0 = v_f2 + m * v_dim + local_base + static_cast<size_t>(lane);
            float* const dst1 = dst0 + 32u;
            const float xa = (qkv_in != nullptr) ? qkv_in[m * qkv_stride + ch0] : *dst0;
            const float xb = (qkv_in != nullptr) ? qkv_in[m * qkv_stride + ch1] : *dst1;
            const float ya = w146a_silu_safe(fmaf(w0.x, h0a, fmaf(w0.y, h1a, fmaf(w0.z, h2a, w0.w * xa))));
            const float yb = w146a_silu_safe(fmaf(w1.x, h0b, fmaf(w1.y, h1b, fmaf(w1.z, h2b, w1.w * xb))));
            h0a = h1a; h1a = h2a; h2a = xa;
            h0b = h1b; h1b = h2b; h2b = xb;
            *dst0 = ya;
            *dst1 = yb;
        }

        c_slot[ch0 * 3u] = h0a; c_slot[ch0 * 3u + 1u] = h1a; c_slot[ch0 * 3u + 2u] = h2a;
        c_slot[ch1 * 3u] = h0b; c_slot[ch1 * 3u + 1u] = h1b; c_slot[ch1 * 3u + 2u] = h2b;
    } else if (lane == 0) {
        // warp 7, lane 0: copy g_log[b,t,h] and beta[b,t,h,0..R-1]
        for (int t = 0; t < C; ++t) {
            const size_t m = static_cast<size_t>(b * C + t);
            g_f2[m * g_dim + static_cast<size_t>(h)] = g_log_in[m * g_dim + static_cast<size_t>(h)];
            for (int u = 0; u < R; ++u) {
                const size_t bi = m * beta_dim + static_cast<size_t>(h) * static_cast<size_t>(R) + static_cast<size_t>(u);
                beta_f2[bi] = beta_in[bi];
            }
        }
    }
}

// Gather FP32 state [slot_ids[b] * ssm_slot_stride + ...] -> BS_INT16_POW2 [b, n_heads, DV, DK].
__global__ __launch_bounds__(256)
void w146a_gdp_f2_state_slots_fp32_to_bs_i16_kernel(
    const float* __restrict__ state_f32_slots,
    const int32_t* __restrict__ slot_ids,
    size_t ssm_slot_stride,
    int16_t* __restrict__ state_q_i16,
    int8_t* __restrict__ state_exp2_i8,
    int B,
    int n_heads,
    int DV,
    int DK)
{
    const int warp_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int rows_per_slot = n_heads * DV;
    const int total_rows = B * rows_per_slot;
    if (warp_id >= total_rows) return;

    const int b = warp_id / rows_per_slot;
    const int local_row = warp_id - b * rows_per_slot;
    const int slot = slot_ids[b];
    if (slot < 0) return;

    const float* const src = state_f32_slots +
        static_cast<size_t>(slot) * ssm_slot_stride +
        static_cast<size_t>(local_row) * static_cast<size_t>(DK);
    int16_t* const dst = state_q_i16 + static_cast<size_t>(warp_id) * static_cast<size_t>(DK);

    float local_max = 0.0f;
    for (int c = lane; c < DK; c += 32) {
        const float v = src[c];
        if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
    }
    const float row_max = w146a_warp_max(local_max);

    int8_t exp2_val = 0;
    float inv_scale = 0.0f;
    if (isfinite(row_max) && row_max > 0.0f) {
        int e_frexp = 0;
        (void)frexpf(row_max, &e_frexp);
        int e = e_frexp - 1;
        if (e < kBsInt16MinExp) e = kBsInt16MinExp;
        if (e > kBsInt16MaxExp) e = kBsInt16MaxExp;
        exp2_val = static_cast<int8_t>(e);
        inv_scale = ldexpf(1.0f, kBsInt16Bias - e);
    }
    if (lane == 0) {
        state_exp2_i8[warp_id] = exp2_val;
    }
    for (int c = lane; c < DK; c += 32) {
        const float v = isfinite(src[c]) ? src[c] : 0.0f;
        const float qf = rintf(v * inv_scale);
        const float qc = fminf(fmaxf(qf, -static_cast<float>(kBsInt16MaxMag)),
                               static_cast<float>(kBsInt16MaxMag));
        dst[c] = static_cast<int16_t>(static_cast<int>(qc));
    }
}

// Scatter BS_INT16_POW2 [b, n_heads, DV, DK] -> FP32 state [slot_ids[b] * ssm_slot_stride + ...].
__global__ __launch_bounds__(256)
void w146a_gdp_f2_state_slots_bs_i16_to_fp32_kernel(
    const int16_t* __restrict__ state_q_i16,
    const int8_t* __restrict__ state_exp2_i8,
    const int32_t* __restrict__ slot_ids,
    size_t ssm_slot_stride,
    float* __restrict__ state_f32_slots,
    int B,
    int n_heads,
    int DV,
    int DK)
{
    const int warp_id = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int rows_per_slot = n_heads * DV;
    const int total_rows = B * rows_per_slot;
    if (warp_id >= total_rows) return;

    const int b = warp_id / rows_per_slot;
    const int local_row = warp_id - b * rows_per_slot;
    const int slot = slot_ids[b];
    if (slot < 0) return;

    const float scale = ldexpf(1.0f, static_cast<int>(state_exp2_i8[warp_id]) - kBsInt16Bias);
    const int16_t* const src = state_q_i16 + static_cast<size_t>(warp_id) * static_cast<size_t>(DK);
    float* const dst = state_f32_slots +
        static_cast<size_t>(slot) * ssm_slot_stride +
        static_cast<size_t>(local_row) * static_cast<size_t>(DK);
    for (int c = lane; c < DK; c += 32) {
        dst[c] = static_cast<float>(src[c]) * scale;
    }
}

Status launch_gdp_f2_conv_silu_l2_pack_slots(
    const float* d_qkv_in,
    const float* d_conv_w,
    float* d_conv_state,
    const float* d_g_log_in,
    const float* d_beta_in,
    const int32_t* d_slot_ids,
    size_t conv_slot_stride,
    float* d_q_f2,
    float* d_k_f2,
    float* d_v_f2,
    float* d_g_f2,
    float* d_beta_f2,
    int B,
    int C,
    int n_heads,
    int DK,
    int DV,
    int R,
    cudaStream_t stream) noexcept
{
    if (!d_conv_w || !d_conv_state || !d_g_log_in || !d_beta_in || !d_slot_ids ||
        !d_q_f2 || !d_k_f2 || !d_v_f2 || !d_g_f2 || !d_beta_f2) {
        return Status::NullPointer;
    }
    if (B <= 0 || B > kMaxBatchB || C <= 0 || C > kMaxChunkC ||
        n_heads <= 0 || DK != kGdpDk || DV != kGdpDv || R != kGdpRank) {
        return Status::InvalidShape;
    }
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(B));
    w146a_gdp_f2_conv_silu_l2_pack_slots_kernel<<<grid, 256u, 0u, stream>>>(
        d_qkv_in, d_conv_w, d_conv_state, d_g_log_in, d_beta_in, d_slot_ids, conv_slot_stride,
        d_q_f2, d_k_f2, d_v_f2, d_g_f2, d_beta_f2, B, C, n_heads);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

Status launch_gdp_f2_state_slots_fp32_to_bs_i16(
    const float* d_state_f32_slots,
    const int32_t* d_slot_ids,
    size_t ssm_slot_stride,
    int16_t* d_state_q_i16,
    int8_t* d_state_exp2_i8,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept
{
    if (!d_state_f32_slots || !d_slot_ids || !d_state_q_i16 || !d_state_exp2_i8) {
        return Status::NullPointer;
    }
    if (B <= 0 || n_heads <= 0 || DV <= 0 || DK <= 0) return Status::InvalidShape;
    const int total_rows = B * n_heads * DV;
    const unsigned grid = static_cast<unsigned>((total_rows + 7) / 8);
    w146a_gdp_f2_state_slots_fp32_to_bs_i16_kernel<<<grid, 256u, 0u, stream>>>(
        d_state_f32_slots, d_slot_ids, ssm_slot_stride, d_state_q_i16, d_state_exp2_i8,
        B, n_heads, DV, DK);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

Status launch_gdp_f2_state_slots_bs_i16_to_fp32(
    const int16_t* d_state_q_i16,
    const int8_t* d_state_exp2_i8,
    const int32_t* d_slot_ids,
    size_t ssm_slot_stride,
    float* d_state_f32_slots,
    int B,
    int n_heads,
    int DV,
    int DK,
    cudaStream_t stream) noexcept
{
    if (!d_state_q_i16 || !d_state_exp2_i8 || !d_slot_ids || !d_state_f32_slots) {
        return Status::NullPointer;
    }
    if (B <= 0 || n_heads <= 0 || DV <= 0 || DK <= 0) return Status::InvalidShape;
    const int total_rows = B * n_heads * DV;
    const unsigned grid = static_cast<unsigned>((total_rows + 7) / 8);
    w146a_gdp_f2_state_slots_bs_i16_to_fp32_kernel<<<grid, 256u, 0u, stream>>>(
        d_state_q_i16, d_state_exp2_i8, d_slot_ids, ssm_slot_stride, d_state_f32_slots,
        B, n_heads, DV, DK);
    if (cudaPeekAtLastError() != cudaSuccess) {
        return Status::InvalidParam;
    }
    return Status::Ok;
}

} // namespace w146a
} // namespace nemochonk
} // namespace hf
