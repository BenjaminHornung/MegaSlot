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

// Dot product of 8 packed NVFP4 nibbles with 8 BF16 activations loaded in `xv` (uint4).
__device__ __forceinline__ float nvfp4_dot8_bf16(uint32_t packed, uint4 xv) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w0 = hf::fp4_e2m1_to_f32((packed >> (i * 8 + 0)) & 0xFu);
        const float w1 = hf::fp4_e2m1_to_f32((packed >> (i * 8 + 4)) & 0xFu);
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
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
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
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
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
