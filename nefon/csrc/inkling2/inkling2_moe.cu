#include "inkling2_moe.cuh"
#include "nvfp4_mxfp8.cuh"
#include <cmath>

namespace hf {
namespace inkling2 {

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float softcapped_swiglu(
    float g, float u, float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap)
{
    const float g_c = tanhf(g * inv_gate_cap) * gate_cap;
    const float g_s = 1.0f / (1.0f + expf(-g));
    const float u_c = tanhf(u * inv_up_cap) * up_cap;
    return g_c * g_s * u_c;
}

__device__ __constant__ float kE2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Dot product of 8 packed NVFP4 nibbles with 8 BF16 activations loaded in `xv` (uint4).
__device__ __forceinline__ float nvfp4_dot8_bf16(uint32_t packed, uint4 xv) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w0 = kE2M1_LUT[(packed >> (i * 8 + 0)) & 0xFu];
        const float w1 = kE2M1_LUT[(packed >> (i * 8 + 4)) & 0xFu];
        acc += w0 * bf16_to_f32(xp[i].x) + w1 * bf16_to_f32(xp[i].y);
    }
    return acc;
}

// Dot product of 16 packed NVFP4 nibbles (1 full scale block, uint2) with 16 BF16 activations (2 x uint4).
__device__ __forceinline__ float nvfp4_dot16_bf16(uint2 packed16, float sc_f32, uint4 x0, uint4 x1) {
    return (nvfp4_dot8_bf16(packed16.x, x0) + nvfp4_dot8_bf16(packed16.y, x1)) * sc_f32;
}

// Dot product of 4 packed FP8 E4M3FN bytes in `packed` with 4 BF16 activations.
__device__ __forceinline__ float mxfp8_dot4_bf16(uint32_t packed, float sc_f32, uint2 xv) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float acc = 0.0f;
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >>  0) & 0xFFu)) * bf16_to_f32(xp[0].x);
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >>  8) & 0xFFu)) * bf16_to_f32(xp[0].y);
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >> 16) & 0xFFu)) * bf16_to_f32(xp[1].x);
    acc += hf::fp8_e4m3fn_to_f32(uint8_t((packed >> 24) & 0xFFu)) * bf16_to_f32(xp[1].y);
    return acc * sc_f32;
}

// ---------------------------------------------------------------------------
// NVFP4 w13 + fused Softcapped SwiGLU (vectorized uint2 = 16-nibble full scale block, 0 LDS)
// Grid: ((inter + 3)/4, top_k, T), Block: 128 (4 warps)
// ---------------------------------------------------------------------------
__global__ void moe_nvfp4_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    bool amax_per_expert,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const float outer_sc = (amax_per_expert ? w13_amax[e] : w13_amax[0]) / w13_outer_denom;

    const int k_bytes  = hidden_size >> 1;  // H / 2
    const int k_scales = hidden_size >> 4;  // H / 16 (number of uint2 = 16-nibble blocks)
    const size_t expert_w_off = (size_t)e * (2 * inter_size) * k_bytes;
    const size_t expert_s_off = (size_t)e * (2 * inter_size) * k_scales;

    const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)t * hidden_size);
    const uint2* wg16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)row * k_bytes);
    const uint8_t* sg = w13_scale + expert_s_off + (size_t)row * k_scales;

    const uint2* wu16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)(inter_size + row) * k_bytes);
    const uint8_t* su = w13_scale + expert_s_off + (size_t)(inter_size + row) * k_scales;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int blk = lane; blk < k_scales; blk += 32) {
        const uint4 x0 = x8[blk * 2 + 0];
        const uint4 x1 = x8[blk * 2 + 1];
        g_acc += nvfp4_dot16_bf16(wg16[blk], hf::fp8_e4m3fn_to_f32(sg[blk]), x0, x1);
        u_acc += nvfp4_dot16_bf16(wu16[blk], hf::fp8_e4m3fn_to_f32(su[blk]), x0, x1);
    }

    g_acc = warp_sum(g_acc) * outer_sc;
    u_acc = warp_sum(u_acc) * outer_sc;

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 w2 + deterministic FP32 top-K reduction (vectorized uint2, 0 LDS, 0 syncthreads)
// Grid: ((H + 3)/4, T), Block: 128 (4 warps)
// ---------------------------------------------------------------------------
__global__ void moe_nvfp4_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    bool amax_per_expert,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k_bytes  = inter_size >> 1;
    const int k_scales = inter_size >> 4;

    float total_acc = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];
        const float outer_sc = (amax_per_expert ? w2_amax[e] : w2_amax[0]) / w2_outer_denom;

        const uint4* x8 = reinterpret_cast<const uint4*>(inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const uint2* w16 = reinterpret_cast<const uint2*>(
            w2_weight + ((size_t)e * hidden_size + row) * k_bytes);
        const uint8_t* s_row = w2_scale + ((size_t)e * hidden_size + row) * k_scales;

        float dot = 0.0f;
        for (int blk = lane; blk < k_scales; blk += 32) {
            dot += nvfp4_dot16_bf16(w16[blk], hf::fp8_e4m3fn_to_f32(s_row[blk]), x8[blk * 2 + 0], x8[blk * 2 + 1]);
        }
        total_acc += rw * (warp_sum(dot) * outer_sc);
    }

    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// MXFP8 w13 + fused Softcapped SwiGLU (block_shape = [32, 32], UE8M0 scale, 0 LDS)
// ---------------------------------------------------------------------------
__global__ void moe_mxfp8_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const int k_words = hidden_size >> 2;
    const int n_blocks = (2 * inter_size) >> 5;
    const int k_blocks = hidden_size >> 5;

    const size_t expert_w_off = (size_t)e * (2 * inter_size) * hidden_size;
    const size_t expert_s_off = (size_t)e * n_blocks * k_blocks;

    const uint2* x4 = reinterpret_cast<const uint2*>(x + (size_t)t * hidden_size);
    const uint32_t* wg_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)row * hidden_size);
    const uint8_t*  sg_row = w13_scale + expert_s_off + (size_t)(row >> 5) * k_blocks;

    const int u_row_idx = inter_size + row;
    const uint32_t* wu_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)u_row_idx * hidden_size);
    const uint8_t*  su_row = w13_scale + expert_s_off + (size_t)(u_row_idx >> 5) * k_blocks;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int w = lane; w < k_words; w += 32) {
        const uint2 xv = x4[w];
        const int kb = w >> 3;
        g_acc += mxfp8_dot4_bf16(wg_row[w], hf::ue8m0_to_f32(sg_row[kb]), xv);
        u_acc += mxfp8_dot4_bf16(wu_row[w], hf::ue8m0_to_f32(su_row[kb]), xv);
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

// ---------------------------------------------------------------------------
// MXFP8 w2 + deterministic FP32 top-K reduction (0 LDS)
// ---------------------------------------------------------------------------
__global__ void moe_mxfp8_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k_words = inter_size >> 2;
    const int n_blocks = hidden_size >> 5;
    const int k_blocks = inter_size >> 5;

    float total_acc = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];

        const uint2* x4 = reinterpret_cast<const uint2*>(inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
            w2_weight + ((size_t)e * hidden_size + row) * inter_size);
        const uint8_t* s_row = w2_scale + ((size_t)e * n_blocks + (row >> 5)) * k_blocks;

        float dot = 0.0f;
        for (int w = lane; w < k_words; w += 32) {
            dot += mxfp8_dot4_bf16(w_row[w], hf::ue8m0_to_f32(s_row[w >> 3]), x4[w]);
        }
        total_acc += rw * warp_sum(dot);
    }

    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// BF16 w13 + fused Softcapped SwiGLU (vectorized uint4 = 8 BF16s/lane, 0 LDS)
// ---------------------------------------------------------------------------
__global__ void moe_bf16_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ top_k_idx,
    const __nv_bfloat16* __restrict__ w13_weight,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const size_t expert_off = (size_t)e * (2 * inter_size) * hidden_size;
    const uint4* x8  = reinterpret_cast<const uint4*>(x + (size_t)t * hidden_size);
    const uint4* wg8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)row * hidden_size);
    const uint4* wu8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)(inter_size + row) * hidden_size);
    const int k8 = hidden_size >> 3;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 xv = x8[i];
        const uint4 gv = wg8[i];
        const uint4 uv = wu8[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_to_f32(xp[j].x);
            const float x1 = bf16_to_f32(xp[j].y);
            g_acc += bf16_to_f32(gp[j].x) * x0 + bf16_to_f32(gp[j].y) * x1;
            u_acc += bf16_to_f32(up[j].x) * x0 + bf16_to_f32(up[j].y) * x1;
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

__global__ void moe_bf16_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const int32_t* __restrict__ top_k_idx,
    const float* __restrict__ top_k_w,
    const __nv_bfloat16* __restrict__ w2_weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size,
    int top_k)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const int k8 = inter_size >> 3;
    float total_acc = 0.0f;

    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int e = top_k_idx[(size_t)t * top_k + k_slot];
        const float rw = top_k_w[(size_t)t * top_k + k_slot];
        const uint4* x8 = reinterpret_cast<const uint4*>(inter_buf + ((size_t)t * top_k + k_slot) * inter_size);
        const uint4* w8 = reinterpret_cast<const uint4*>(
            w2_weight + ((size_t)e * hidden_size + row) * inter_size);

        float dot = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            const uint4 xv = x8[i];
            const uint4 wv = w8[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot += bf16_to_f32(wp[j].x) * bf16_to_f32(xp[j].x) +
                       bf16_to_f32(wp[j].y) * bf16_to_f32(xp[j].y);
            }
        }
        total_acc += rw * warp_sum(dot);
    }

    if (lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// Expert-grouped batched MoE prefill (T > 1): reads each expert weight ONCE per TILE_T=4 tokens!
// ---------------------------------------------------------------------------
__global__ void moe_bucket_tokens_kernel(
    const int32_t* __restrict__ top_k_idx,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_pairs,
    int num_tokens,
    int top_k,
    int num_experts)
{
    if (threadIdx.x == 0) {
        for (int e = 0; e < num_experts; ++e) expert_counts[e] = 0;
        const int total = num_tokens * top_k;
        for (int i = 0; i < total; ++i) {
            const int e = top_k_idx[i];
            if (e >= 0 && e < num_experts) expert_counts[e]++;
        }
        int sum = 0;
        for (int e = 0; e < num_experts; ++e) {
            expert_offsets[e] = sum;
            sum += expert_counts[e];
            expert_counts[e] = expert_offsets[e]; // reuse as write cursor
        }
        expert_offsets[num_experts] = sum;
        for (int t = 0; t < num_tokens; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int e = top_k_idx[t * top_k + k];
                if (e >= 0 && e < num_experts) {
                    const int pos = expert_counts[e]++;
                    sorted_pairs[pos] = (t << 4) | k;
                }
            }
        }
    }
}

__global__ void moe_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = f32_to_bf16(src[idx]);
}

// Decode 8 packed NVFP4 nibbles into 8 floats scaled by sc_f32 (once per TILE_T tokens!)
__device__ __forceinline__ void decode_nvfp4x8(uint32_t packed, float sc_f32, float out[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = kE2M1_LUT[(packed >> (i * 4)) & 0xFu] * sc_f32;
    }
}

__device__ __forceinline__ float dot8_f32_bf16(const float w[8], uint4 xv) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    return w[0] * bf16_to_f32(xp[0].x) + w[1] * bf16_to_f32(xp[0].y) +
           w[2] * bf16_to_f32(xp[1].x) + w[3] * bf16_to_f32(xp[1].y) +
           w[4] * bf16_to_f32(xp[2].x) + w[5] * bf16_to_f32(xp[2].y) +
           w[6] * bf16_to_f32(xp[3].x) + w[7] * bf16_to_f32(xp[3].y);
}

// Batched NVFP4 w13 + SwiGLU: Grid ((inter+3)/4, num_experts), decode-once per TILE_T=8 tokens!
__global__ void moe_nvfp4_w13_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    float w13_outer_denom,
    bool amax_per_expert,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const float outer_sc = (amax_per_expert ? w13_amax[e] : w13_amax[0]) / w13_outer_denom;
    const int k_bytes  = hidden_size >> 1;
    const int k_scales = hidden_size >> 4;
    const size_t expert_w_off = (size_t)e * (2 * inter_size) * k_bytes;
    const size_t expert_s_off = (size_t)e * (2 * inter_size) * k_scales;

    const uint2* wg16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)row * k_bytes);
    const uint8_t* sg = w13_scale + expert_s_off + (size_t)row * k_scales;
    const uint2* wu16 = reinterpret_cast<const uint2*>(w13_weight + expert_w_off + (size_t)(inter_size + row) * k_bytes);
    const uint8_t* su = w13_scale + expert_s_off + (size_t)(inter_size + row) * k_scales;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(x + (size_t)toks[j] * hidden_size);
        }

        float g_acc[TILE_T] = {};
        float u_acc[TILE_T] = {};

        for (int blk = lane; blk < k_scales; blk += 32) {
            const uint2 wg_v = wg16[blk];
            const float sg_v = hf::fp8_e4m3fn_to_f32(sg[blk]);
            const uint2 wu_v = wu16[blk];
            const float su_v = hf::fp8_e4m3fn_to_f32(su[blk]);

            float gw0[8], gw1[8], uw0[8], uw1[8];
            decode_nvfp4x8(wg_v.x, sg_v, gw0);
            decode_nvfp4x8(wg_v.y, sg_v, gw1);
            decode_nvfp4x8(wu_v.x, su_v, uw0);
            decode_nvfp4x8(wu_v.y, su_v, uw1);

            for (int j = 0; j < cnt; ++j) {
                const uint4 x0 = x8s[j][blk * 2 + 0];
                const uint4 x1 = x8s[j][blk * 2 + 1];
                g_acc[j] += dot8_f32_bf16(gw0, x0) + dot8_f32_bf16(gw1, x1);
                u_acc[j] += dot8_f32_bf16(uw0, x0) + dot8_f32_bf16(uw1, x1);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float g = warp_sum(g_acc[j]) * outer_sc;
            const float u = warp_sum(u_acc[j]) * outer_sc;
            if (lane == 0) {
                const float act = softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                inter_buf[((size_t)toks[j] * top_k + kslots[j]) * inter_size + row] = f32_to_bf16(act);
            }
        }
    }
}

// Batched NVFP4 w2 + scatter-add to FP32 out_f32 (decode-once per TILE_T=8 tokens!)
__global__ void moe_nvfp4_w2_batched_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    float w2_outer_denom,
    bool amax_per_expert,
    float* __restrict__ out_f32,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const float outer_sc = (amax_per_expert ? w2_amax[e] : w2_amax[0]) / w2_outer_denom;
    const int k_bytes  = inter_size >> 1;
    const int k_scales = inter_size >> 4;
    const uint2* w16 = reinterpret_cast<const uint2*>(
        w2_weight + ((size_t)e * hidden_size + row) * k_bytes);
    const uint8_t* s_row = w2_scale + ((size_t)e * hidden_size + row) * k_scales;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(inter_buf + ((size_t)toks[j] * top_k + kslots[j]) * inter_size);
        }

        float acc[TILE_T] = {};
        for (int blk = lane; blk < k_scales; blk += 32) {
            const uint2 wv = w16[blk];
            const float sv = hf::fp8_e4m3fn_to_f32(s_row[blk]);
            float fw0[8], fw1[8];
            decode_nvfp4x8(wv.x, sv, fw0);
            decode_nvfp4x8(wv.y, sv, fw1);
            for (int j = 0; j < cnt; ++j) {
                acc[j] += dot8_f32_bf16(fw0, x8s[j][blk * 2 + 0]) +
                          dot8_f32_bf16(fw1, x8s[j][blk * 2 + 1]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float dot = warp_sum(acc[j]) * outer_sc;
            if (lane == 0) {
                const float rw = top_k_w[(size_t)toks[j] * top_k + kslots[j]];
                atomicAdd(&out_f32[(size_t)toks[j] * hidden_size + row], rw * dot);
            }
        }
    }
}

// Batched BF16 w13 + SwiGLU (decode-once per TILE_T=8 tokens!)
__global__ void moe_bf16_w13_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ w13_weight,
    __nv_bfloat16* __restrict__ inter_buf,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_size) return;

    const size_t expert_off = (size_t)e * (2 * inter_size) * hidden_size;
    const uint4* wg8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)row * hidden_size);
    const uint4* wu8 = reinterpret_cast<const uint4*>(w13_weight + expert_off + (size_t)(inter_size + row) * hidden_size);
    const int k8 = hidden_size >> 3;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(x + (size_t)toks[j] * hidden_size);
        }

        float g_acc[TILE_T] = {};
        float u_acc[TILE_T] = {};
        for (int i = lane; i < k8; i += 32) {
            const uint4 gv = wg8[i];
            const uint4 uv = wu8[i];
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float gw[8], uw[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gw[j * 2 + 0] = bf16_to_f32(gp[j].x);
                gw[j * 2 + 1] = bf16_to_f32(gp[j].y);
                uw[j * 2 + 0] = bf16_to_f32(up[j].x);
                uw[j * 2 + 1] = bf16_to_f32(up[j].y);
            }
            for (int t_i = 0; t_i < cnt; ++t_i) {
                const uint4 xv = x8s[t_i][i];
                g_acc[t_i] += dot8_f32_bf16(gw, xv);
                u_acc[t_i] += dot8_f32_bf16(uw, xv);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float g = warp_sum(g_acc[j]);
            const float u = warp_sum(u_acc[j]);
            if (lane == 0) {
                const float act = softcapped_swiglu(g, u, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
                inter_buf[((size_t)toks[j] * top_k + kslots[j]) * inter_size + row] = f32_to_bf16(act);
            }
        }
    }
}

// Batched BF16 w2 + scatter-add (decode-once per TILE_T=8 tokens!)
__global__ void moe_bf16_w2_batched_kernel(
    const __nv_bfloat16* __restrict__ inter_buf,
    const float* __restrict__ top_k_w,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ w2_weight,
    float* __restrict__ out_f32,
    int hidden_size,
    int inter_size,
    int top_k)
{
    constexpr int TILE_T = 8;
    const int e = blockIdx.y;
    const int p_begin = expert_offsets[e];
    const int p_end   = expert_offsets[e + 1];
    if (p_begin >= p_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const uint4* w8 = reinterpret_cast<const uint4*>(
        w2_weight + ((size_t)e * hidden_size + row) * inter_size);
    const int k8 = inter_size >> 3;

    for (int p = p_begin; p < p_end; p += TILE_T) {
        const int cnt = min(TILE_T, p_end - p);
        int toks[TILE_T], kslots[TILE_T];
        const uint4* x8s[TILE_T];
#pragma unroll
        for (int j = 0; j < TILE_T; ++j) {
            const int pair = (j < cnt) ? sorted_pairs[p + j] : sorted_pairs[p];
            toks[j]   = pair >> 4;
            kslots[j] = pair & 15;
            x8s[j]    = reinterpret_cast<const uint4*>(inter_buf + ((size_t)toks[j] * top_k + kslots[j]) * inter_size);
        }

        float acc[TILE_T] = {};
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w8[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float fw[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                fw[j * 2 + 0] = bf16_to_f32(wp[j].x);
                fw[j * 2 + 1] = bf16_to_f32(wp[j].y);
            }
            for (int t_i = 0; t_i < cnt; ++t_i) {
                acc[t_i] += dot8_f32_bf16(fw, x8s[t_i][i]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float dot = warp_sum(acc[j]);
            if (lane == 0) {
                const float rw = top_k_w[(size_t)toks[j] * top_k + kslots[j]];
                atomicAdd(&out_f32[(size_t)toks[j] * hidden_size + row], rw * dot);
            }
        }
    }
}

} // namespace

void launch_moe_nvfp4_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Nvfp4ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch,
    int num_experts)
{
    if (num_tokens <= 0) return;
    if (num_tokens > 1 && prefill_scratch != nullptr) {
        moe_bucket_tokens_kernel<<<1, 1, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, prefill_scratch->expert_offsets,
            prefill_scratch->sorted_pairs, num_tokens, top_k, num_experts);

        dim3 g13((inter_size + 3) / 4, num_experts);
        moe_nvfp4_w13_batched_kernel<<<g13, 128, 0, stream>>>(
            x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w13_weight, experts.w13_scale, experts.w13_amax,
            experts.w13_outer_denom, experts.w13_amax_per_expert,
            inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

        const int out_elems = num_tokens * hidden_size;
        (void)cudaMemsetAsync(prefill_scratch->out_f32, 0, (size_t)out_elems * sizeof(float), stream);

        dim3 g2((hidden_size + 3) / 4, num_experts);
        moe_nvfp4_w2_batched_kernel<<<g2, 128, 0, stream>>>(
            inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w2_weight, experts.w2_scale, experts.w2_amax,
            experts.w2_outer_denom, experts.w2_amax_per_expert,
            prefill_scratch->out_f32, hidden_size, inter_size, top_k);

        moe_f32_to_bf16_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
            prefill_scratch->out_f32, out, out_elems);
        return;
    }

    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_nvfp4_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx,
        experts.w13_weight, experts.w13_scale, experts.w13_amax,
        experts.w13_outer_denom, experts.w13_amax_per_expert,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_nvfp4_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w,
        experts.w2_weight, experts.w2_scale, experts.w2_amax,
        experts.w2_outer_denom, experts.w2_amax_per_expert,
        out, hidden_size, inter_size, top_k);
}

void launch_moe_mxfp8_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Mxfp8ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_mxfp8_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx, experts.w13_weight, experts.w13_scale,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_mxfp8_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w, experts.w2_weight, experts.w2_scale,
        out, hidden_size, inter_size, top_k);
}

void launch_moe_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Bf16ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch,
    int num_experts)
{
    if (num_tokens <= 0) return;
    if (num_tokens > 1 && prefill_scratch != nullptr) {
        moe_bucket_tokens_kernel<<<1, 1, 0, stream>>>(
            top_k_idx, prefill_scratch->expert_counts, prefill_scratch->expert_offsets,
            prefill_scratch->sorted_pairs, num_tokens, top_k, num_experts);

        dim3 g13((inter_size + 3) / 4, num_experts);
        moe_bf16_w13_batched_kernel<<<g13, 128, 0, stream>>>(
            x, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w13_weight, inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

        const int out_elems = num_tokens * hidden_size;
        (void)cudaMemsetAsync(prefill_scratch->out_f32, 0, (size_t)out_elems * sizeof(float), stream);

        dim3 g2((hidden_size + 3) / 4, num_experts);
        moe_bf16_w2_batched_kernel<<<g2, 128, 0, stream>>>(
            inter_buf, top_k_w, prefill_scratch->expert_offsets, prefill_scratch->sorted_pairs,
            experts.w2_weight, prefill_scratch->out_f32, hidden_size, inter_size, top_k);

        moe_f32_to_bf16_kernel<<<(out_elems + 255) / 256, 256, 0, stream>>>(
            prefill_scratch->out_f32, out, out_elems);
        return;
    }

    dim3 g13((inter_size + 3) / 4, top_k, num_tokens);
    moe_bf16_w13_swiglu_kernel<<<g13, 128, 0, stream>>>(
        x, top_k_idx, experts.w13_weight, inter_buf,
        hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_bf16_w2_reduce_kernel<<<g2, 128, 0, stream>>>(
        inter_buf, top_k_idx, top_k_w, experts.w2_weight,
        out, hidden_size, inter_size, top_k);
}

} // namespace inkling2
} // namespace hf
