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

// Dot product of 8 packed NVFP4 nibbles in `packed` with `s_x[k..k+7]` scaled by `sc_f32`.
__device__ __forceinline__ float nvfp4_dot8(uint32_t packed, float sc_f32, const float* __restrict__ sx) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float w = hf::fp4_e2m1_to_f32((packed >> (i * 4)) & 0xFu);
        acc += w * sx[i];
    }
    return acc * sc_f32;
}

// Dot product of 4 packed FP8 E4M3FN bytes in `packed` with `s_x[k..k+3]` scaled by `sc_f32`.
__device__ __forceinline__ float mxfp8_dot4(uint32_t packed, float sc_f32, const float* __restrict__ sx) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w = hf::fp8_e4m3fn_to_f32(uint8_t((packed >> (i * 8)) & 0xFFu));
        acc += w * sx[i];
    }
    return acc * sc_f32;
}

// ---------------------------------------------------------------------------
// NVFP4 w13 + fused Softcapped SwiGLU
// Grid: ((inter + 3)/4, top_k, T), Block: 128 (4 warps)
// Shared memory: hidden_size * sizeof(float)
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
    extern __shared__ float s_x[];
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    // Load x[t, :] into shared memory as FP32
    const __nv_bfloat16* x_row = x + (size_t)t * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        s_x[i] = bf16_to_f32(x_row[i]);
    }
    __syncthreads();

    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const float outer_sc = (amax_per_expert ? w13_amax[e] : w13_amax[0]) / w13_outer_denom;

    const int k_bytes = hidden_size >> 1;      // H / 2
    const int k_words = k_bytes >> 2;          // H / 8
    const int k_scales = hidden_size >> 4;     // H / 16
    const size_t expert_w_off = (size_t)e * (2 * inter_size) * k_bytes;
    const size_t expert_s_off = (size_t)e * (2 * inter_size) * k_scales;

    const uint32_t* wg_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)row * k_bytes);
    const uint8_t*  sg_row = w13_scale + expert_s_off + (size_t)row * k_scales;

    const uint32_t* wu_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)(inter_size + row) * k_bytes);
    const uint8_t*  su_row = w13_scale + expert_s_off + (size_t)(inter_size + row) * k_scales;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int w = lane; w < k_words; w += 32) {
        const int k = w * 8;
        const int blk16 = w >> 1;
        const float* sx = s_x + k;
        g_acc += nvfp4_dot8(wg_row[w], hf::fp8_e4m3fn_to_f32(sg_row[blk16]), sx);
        u_acc += nvfp4_dot8(wu_row[w], hf::fp8_e4m3fn_to_f32(su_row[blk16]), sx);
    }

    g_acc = warp_sum(g_acc) * outer_sc;
    u_acc = warp_sum(u_acc) * outer_sc;

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 w2 + deterministic FP32 top-K reduction
// Grid: ((H + 3)/4, T), Block: 128 (4 warps)
// Shared memory: inter_size * sizeof(float)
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
    extern __shared__ float s_inter[];
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    const int k_bytes = inter_size >> 1;
    const int k_words = k_bytes >> 2;
    const int k_scales = inter_size >> 4;

    float total_acc = 0.0f;

    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const __nv_bfloat16* in_row = inter_buf + ((size_t)t * top_k + k_slot) * inter_size;
        for (int i = threadIdx.x; i < inter_size; i += blockDim.x) {
            s_inter[i] = bf16_to_f32(in_row[i]);
        }
        __syncthreads();

        if (row < hidden_size) {
            const int e = top_k_idx[(size_t)t * top_k + k_slot];
            const float rw = top_k_w[(size_t)t * top_k + k_slot];
            const float outer_sc = (amax_per_expert ? w2_amax[e] : w2_amax[0]) / w2_outer_denom;

            const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
                w2_weight + ((size_t)e * hidden_size + row) * k_bytes);
            const uint8_t* s_row = w2_scale + ((size_t)e * hidden_size + row) * k_scales;

            float dot = 0.0f;
            for (int w = lane; w < k_words; w += 32) {
                dot += nvfp4_dot8(w_row[w], hf::fp8_e4m3fn_to_f32(s_row[w >> 1]), s_inter + w * 8);
            }
            dot = warp_sum(dot) * outer_sc;
            total_acc += rw * dot;
        }
        __syncthreads();
    }

    if (row < hidden_size && lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// MXFP8 w13 + fused Softcapped SwiGLU (block_shape = [32, 32], UE8M0 scale)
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
    extern __shared__ float s_x[];
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    const __nv_bfloat16* x_row = x + (size_t)t * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        s_x[i] = bf16_to_f32(x_row[i]);
    }
    __syncthreads();

    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const int k_words = hidden_size >> 2;       // H / 4
    const int n_blocks = (2 * inter_size) >> 5; // (2*inter) / 32
    const int k_blocks = hidden_size >> 5;      // H / 32

    const size_t expert_w_off = (size_t)e * (2 * inter_size) * hidden_size;
    const size_t expert_s_off = (size_t)e * n_blocks * k_blocks;

    const uint32_t* wg_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)row * hidden_size);
    const uint8_t*  sg_row = w13_scale + expert_s_off + (size_t)(row >> 5) * k_blocks;

    const int u_row_idx = inter_size + row;
    const uint32_t* wu_row = reinterpret_cast<const uint32_t*>(w13_weight + expert_w_off + (size_t)u_row_idx * hidden_size);
    const uint8_t*  su_row = w13_scale + expert_s_off + (size_t)(u_row_idx >> 5) * k_blocks;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int w = lane; w < k_words; w += 32) {
        const int k = w * 4;
        const int kb = w >> 3; // k / 32
        const float* sx = s_x + k;
        g_acc += mxfp8_dot4(wg_row[w], hf::ue8m0_to_f32(sg_row[kb]), sx);
        u_acc += mxfp8_dot4(wu_row[w], hf::ue8m0_to_f32(su_row[kb]), sx);
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);

    if (lane == 0) {
        const float act = softcapped_swiglu(g_acc, u_acc, gate_cap, inv_gate_cap, up_cap, inv_up_cap);
        inter_buf[((size_t)t * top_k + k_slot) * inter_size + row] = f32_to_bf16(act);
    }
}

// ---------------------------------------------------------------------------
// MXFP8 w2 + deterministic FP32 top-K reduction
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
    extern __shared__ float s_inter[];
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    const int k_words = inter_size >> 2;
    const int n_blocks = hidden_size >> 5;
    const int k_blocks = inter_size >> 5;

    float total_acc = 0.0f;

    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const __nv_bfloat16* in_row = inter_buf + ((size_t)t * top_k + k_slot) * inter_size;
        for (int i = threadIdx.x; i < inter_size; i += blockDim.x) {
            s_inter[i] = bf16_to_f32(in_row[i]);
        }
        __syncthreads();

        if (row < hidden_size) {
            const int e = top_k_idx[(size_t)t * top_k + k_slot];
            const float rw = top_k_w[(size_t)t * top_k + k_slot];

            const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
                w2_weight + ((size_t)e * hidden_size + row) * inter_size);
            const uint8_t* s_row = w2_scale + ((size_t)e * n_blocks + (row >> 5)) * k_blocks;

            float dot = 0.0f;
            for (int w = lane; w < k_words; w += 32) {
                dot += mxfp8_dot4(w_row[w], hf::ue8m0_to_f32(s_row[w >> 3]), s_inter + w * 4);
            }
            dot = warp_sum(dot);
            total_acc += rw * dot;
        }
        __syncthreads();
    }

    if (row < hidden_size && lane == 0) {
        out[(size_t)t * hidden_size + row] = f32_to_bf16(total_acc);
    }
}

// ---------------------------------------------------------------------------
// BF16 w13 + fused Softcapped SwiGLU (for GGUF layers 20..23)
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
    extern __shared__ float s_x[];
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    const __nv_bfloat16* x_row = x + (size_t)t * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        s_x[i] = bf16_to_f32(x_row[i]);
    }
    __syncthreads();

    if (row >= inter_size) return;

    const int e = top_k_idx[(size_t)t * top_k + k_slot];
    const size_t expert_off = (size_t)e * (2 * inter_size) * hidden_size;
    const __nv_bfloat162* wg_row = reinterpret_cast<const __nv_bfloat162*>(w13_weight + expert_off + (size_t)row * hidden_size);
    const __nv_bfloat162* wu_row = reinterpret_cast<const __nv_bfloat162*>(w13_weight + expert_off + (size_t)(inter_size + row) * hidden_size);
    const int k_pairs = hidden_size >> 1;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int p = lane; p < k_pairs; p += 32) {
        const float x0 = s_x[p * 2 + 0];
        const float x1 = s_x[p * 2 + 1];
        const __nv_bfloat162 gv = wg_row[p];
        const __nv_bfloat162 uv = wu_row[p];
        g_acc += bf16_to_f32(gv.x) * x0 + bf16_to_f32(gv.y) * x1;
        u_acc += bf16_to_f32(uv.x) * x0 + bf16_to_f32(uv.y) * x1;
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
    extern __shared__ float s_inter[];
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int k_pairs = inter_size >> 1;

    float total_acc = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const __nv_bfloat16* in_row = inter_buf + ((size_t)t * top_k + k_slot) * inter_size;
        for (int i = threadIdx.x; i < inter_size; i += blockDim.x) {
            s_inter[i] = bf16_to_f32(in_row[i]);
        }
        __syncthreads();

        if (row < hidden_size) {
            const int e = top_k_idx[(size_t)t * top_k + k_slot];
            const float rw = top_k_w[(size_t)t * top_k + k_slot];
            const __nv_bfloat162* w_row = reinterpret_cast<const __nv_bfloat162*>(
                w2_weight + ((size_t)e * hidden_size + row) * inter_size);

            float dot = 0.0f;
            for (int p = lane; p < k_pairs; p += 32) {
                const __nv_bfloat162 wv = w_row[p];
                dot += bf16_to_f32(wv.x) * s_inter[p * 2 + 0] + bf16_to_f32(wv.y) * s_inter[p * 2 + 1];
            }
            total_acc += rw * warp_sum(dot);
        }
        __syncthreads();
    }

    if (row < hidden_size && lane == 0) {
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
    moe_nvfp4_w13_swiglu_kernel<<<g13, 128, (size_t)hidden_size * sizeof(float), stream>>>(
        x, top_k_idx,
        experts.w13_weight, experts.w13_scale, experts.w13_amax,
        experts.w13_outer_denom, experts.w13_amax_per_expert,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_nvfp4_w2_reduce_kernel<<<g2, 128, (size_t)inter_size * sizeof(float), stream>>>(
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
    moe_mxfp8_w13_swiglu_kernel<<<g13, 128, (size_t)hidden_size * sizeof(float), stream>>>(
        x, top_k_idx, experts.w13_weight, experts.w13_scale,
        inter_buf, hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_mxfp8_w2_reduce_kernel<<<g2, 128, (size_t)inter_size * sizeof(float), stream>>>(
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
    moe_bf16_w13_swiglu_kernel<<<g13, 128, (size_t)hidden_size * sizeof(float), stream>>>(
        x, top_k_idx, experts.w13_weight, inter_buf,
        hidden_size, inter_size, top_k,
        gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);

    dim3 g2((hidden_size + 3) / 4, num_tokens);
    moe_bf16_w2_reduce_kernel<<<g2, 128, (size_t)inter_size * sizeof(float), stream>>>(
        inter_buf, top_k_idx, top_k_w, experts.w2_weight,
        out, hidden_size, inter_size, top_k);
}

} // namespace inkling2
} // namespace hf
