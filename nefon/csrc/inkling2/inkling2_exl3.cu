#include "inkling2_kernels.cuh"
#include "inkling2_moe.cuh"
#include "arena_allocator.cuh"
#include "exl3_sm86/mcg_codebook.cuh"

#include <cmath>
#include <stdexcept>

namespace hf {
namespace inkling2 {

namespace {

__device__ __forceinline__ float exl3_softcap(float x, float cap, float inv_cap) {
    return cap * tanhf(x * inv_cap);
}

__device__ __forceinline__ float exl3_silu(float x) {
    return x / (1.0f + __expf(-x));
}

// ============================================================================
// 1. BF16 <-> FP16 Conversion Helpers
// ============================================================================
__global__ __launch_bounds__(256)
void bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ src, half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

__global__ __launch_bounds__(256)
void f16_to_bf16_kernel(const half* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__half2float(src[i]));
}

// ============================================================================
// 2. Universal EXL3 (mul1, bits in 1..8) Dequantizer -> [N, K] BF16
//    Exact reconstruction of W = diag(svh) * WHT128_N * W_trellis * WHT128_K * diag(suh).
//    3-stage GPU pipeline (all 0-spill):
//      Stage A: unpack 16x16 trellis tiles -> [N, K] FP32
//      Stage B: in-place WHT-128 along K + multiply by suh[k]
//      Stage C: WHT-128 along N + multiply by svh[n] -> [N, K] BF16
// ============================================================================
__device__ __forceinline__ half dq1_mul1_anybits(
    const uint32_t* __restrict__ tile_u32,
    int t_offset,
    int bits)
{
    const int nw = bits * 8;
    const int b0 = t_offset * bits + bits - 16 + 256 * bits;
    const int b1 = b0 + 16;
    const int i0 = b0 >> 5;
    const int i1 = (b1 - 1) >> 5;
    const int s0 = ((i1 + 1) << 5) - b1;
    const uint32_t a = tile_u32[i0 % nw];
    const uint32_t b = tile_u32[i1 % nw];
    const uint32_t w = __funnelshift_r(b, a, s0) & 0xFFFFu;
    return decode_mul1_1(w);
}

// Stage A: 1 warp (32 threads) per 16x16 trellis tile -> unpacks 256 weights to [N, K] FP32.
// Grid: (N/16, K/16), Block: 32 threads.
__global__ __launch_bounds__(32)
void exl3_unpack_tiles_f32_kernel(
    const uint16_t* __restrict__ trellis, // [K/16, N/16, 16*bits]
    float* __restrict__ out_nk_f32,       // [N, K]
    int K,
    int N,
    int bits)
{
    const int nt = blockIdx.x;
    const int kt = blockIdx.y;
    const int n_tiles = N >> 4;
    const int lane = threadIdx.x; // 0..31

    const int tile_u32_cnt = bits * 8;
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(trellis)
        + (static_cast<size_t>(kt) * n_tiles + nt) * tile_u32_cnt;

    const int n0 = (nt << 4) + (lane >> 2);
    const int k0 = (kt << 4) + ((lane & 3) << 1);

    if (bits == 4) {
        uint32_t a0, a1, a2, a3;
        dq8_mul1_4bit_mma_a(tile_u32, lane, a0, a1, a2, a3);
        const half2 f00 = *reinterpret_cast<const half2*>(&a0);
        const half2 f10 = *reinterpret_cast<const half2*>(&a1);
        const half2 f01 = *reinterpret_cast<const half2*>(&a2);
        const half2 f11 = *reinterpret_cast<const half2*>(&a3);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 0]     = __low2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 1]     = __high2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 8]     = __low2float(f01);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 9]     = __high2float(f01);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 0] = __low2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 1] = __high2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 8] = __low2float(f11);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 9] = __high2float(f11);
    } else if (bits == 6) {
        const Dq6LaneMeta m6(lane);
        uint32_t a0, a1, a2, a3;
        dq8_mul1_6bit_vara_mma_a(tile_u32, m6, a0, a1, a2, a3);
        const half2 f00 = *reinterpret_cast<const half2*>(&a0);
        const half2 f10 = *reinterpret_cast<const half2*>(&a1);
        const half2 f01 = *reinterpret_cast<const half2*>(&a2);
        const half2 f11 = *reinterpret_cast<const half2*>(&a3);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 0]     = __low2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 1]     = __high2float(f00);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 8]     = __low2float(f01);
        out_nk_f32[static_cast<size_t>(n0) * K + k0 + 9]     = __high2float(f01);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 0] = __low2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 1] = __high2float(f10);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 8] = __low2float(f11);
        out_nk_f32[static_cast<size_t>(n0 + 8) * K + k0 + 9] = __high2float(f11);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = __half2float(dq1_mul1_anybits(tile_u32, lane * 8 + j, bits));
            const int n_loc = n0 + ((j >> 2) * 8);
            const int k_loc = k0 + (((j >> 1) & 1) * 8) + (j & 1);
            out_nk_f32[static_cast<size_t>(n_loc) * K + k_loc] = val;
        }
    }
}

// Stage B: WHT-128 along K + multiply by suh[k] (1 warp per 128-wide K-block of 1 row n).
__global__ __launch_bounds__(256)
void exl3_wht128_k_suh_kernel(
    float* __restrict__ w_nk,
    const half* __restrict__ suh,
    int K,
    int N)
{
    const int k_blks = K >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= N * k_blks) return;
    const int n  = wg / k_blks;
    const int kb = wg - n * k_blks;
    const int lane = threadIdx.x & 31;
    const int col  = (kb << 7) + (lane << 2);

    float* row = w_nk + static_cast<size_t>(n) * K + col;
    float v0 = row[0], v1 = row[1], v2 = row[2], v3 = row[3];
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const float s0 = __half2float(suh[col + 0]);
    const float s1 = __half2float(suh[col + 1]);
    const float s2 = __half2float(suh[col + 2]);
    const float s3 = __half2float(suh[col + 3]);
    row[0] = v0 * s0;
    row[1] = v1 * s1;
    row[2] = v2 * s2;
    row[3] = v3 * s3;
}

// Stage C: WHT-128 along N + multiply by svh[n] -> [N, K] BF16 (1 warp per 128-wide N-block of 1 col k).
__global__ __launch_bounds__(256)
void exl3_wht128_n_svh_to_bf16_kernel(
    const float* __restrict__ w_nk,
    const half* __restrict__ svh,
    __nv_bfloat16* __restrict__ out_bf16,
    int K,
    int N)
{
    const int n_blks = N >> 7;
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= K * n_blks) return;
    const int k  = wg / n_blks;
    const int nb = wg - k * n_blks;
    const int lane = threadIdx.x & 31;
    const int row0 = (nb << 7) + (lane << 2);

    float v0 = w_nk[static_cast<size_t>(row0 + 0) * K + k];
    float v1 = w_nk[static_cast<size_t>(row0 + 1) * K + k];
    float v2 = w_nk[static_cast<size_t>(row0 + 2) * K + k];
    float v3 = w_nk[static_cast<size_t>(row0 + 3) * K + k];
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const float s0 = __half2float(svh[row0 + 0]);
    const float s1 = __half2float(svh[row0 + 1]);
    const float s2 = __half2float(svh[row0 + 2]);
    const float s3 = __half2float(svh[row0 + 3]);
    out_bf16[static_cast<size_t>(row0 + 0) * K + k] = __float2bfloat16(v0 * s0);
    out_bf16[static_cast<size_t>(row0 + 1) * K + k] = __float2bfloat16(v1 * s1);
    out_bf16[static_cast<size_t>(row0 + 2) * K + k] = __float2bfloat16(v2 * s2);
    out_bf16[static_cast<size_t>(row0 + 3) * K + k] = __float2bfloat16(v3 * s3);
}

// ============================================================================
// 3. ExLlamaV3 Tail-Biting Ring Embedding Dequantizer (embed.trellis + embed.signs)
//    1 warp (32 threads) per (vocab_id, group in 0..groups-1), each lane owns 4 dims of 128.
// ============================================================================
__global__ __launch_bounds__(256)
void exl3_embed_dequant_bf16_kernel(
    const int16_t* __restrict__ trellis_rows, // [vocab, groups * (1 + 16 * K_bits)]
    const half* __restrict__ signs,           // [groups, 128]
    __nv_bfloat16* __restrict__ out_bf16,     // [vocab, hidden_size]
    int vocab_size,
    int hidden_size,
    int groups,
    int K_bits)
{
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wg >= vocab_size * groups) return;
    const int v = wg / groups;
    const int g = wg - v * groups;
    const int lane = threadIdx.x & 31;

    const int ring_words = 1 + 16 * K_bits;
    const uint16_t* ring = reinterpret_cast<const uint16_t*>(
        trellis_rows + static_cast<size_t>(wg) * ring_words);
    const float scale = __half2float(__ushort_as_half(ring[0]));
    const uint16_t* payload = ring + 1;
    const int total_bits = 128 * K_bits;
    const uint32_t sym_mask = (1u << K_bits) - 1u;

    auto sym_at = [&](int pos) -> uint32_t {
        const int p = pos & 127;
        const int bit = p * K_bits;
        const int widx = bit >> 4;
        const int boff = bit & 15;
        uint32_t w = static_cast<uint32_t>(payload[widx]);
        if (boff + K_bits > 16) {
            const int wnext = (widx + 1 < 16 * K_bits) ? (widx + 1) : 0;
            w |= static_cast<uint32_t>(payload[wnext]) << 16;
        }
        return (w >> boff) & sym_mask;
    };

    auto decode_elem = [&](int idx) -> float {
        // Stack symbols at idx, idx-1, ... until 16 bits filled (exact ngram_codec unpack)
        uint32_t state = 0u;
        int filled = 0;
        int step = 0;
        while (filled < 16) {
            state |= (sym_at(idx - step) << filled);
            filled += K_bits;
            ++step;
        }
        return __half2float(decode_mul1_1(state & 0xFFFFu)) * scale;
    };

    const int d0 = lane << 2;
    float v0 = decode_elem(d0 + 0);
    float v1 = decode_elem(d0 + 1);
    float v2 = decode_elem(d0 + 2);
    float v3 = decode_elem(d0 + 3);
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const half* s_ptr = signs + static_cast<size_t>(g) * 128 + d0;
    const int base_col = g * 128 + d0;
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(v) * hidden_size;
    if (base_col + 0 < hidden_size) dst[base_col + 0] = __float2bfloat16(v0 * __half2float(s_ptr[0]));
    if (base_col + 1 < hidden_size) dst[base_col + 1] = __float2bfloat16(v1 * __half2float(s_ptr[1]));
    if (base_col + 2 < hidden_size) dst[base_col + 2] = __float2bfloat16(v2 * __half2float(s_ptr[2]));
    if (base_col + 3 < hidden_size) dst[base_col + 3] = __float2bfloat16(v3 * __half2float(s_ptr[3]));
}

// ============================================================================
// 4. Native EXL3 MoE Kernels for Inkling-2-Mini (4-bpw & 6-bpw mul1, Softcapped SwiGLU)
//    1 block (8 warps = 256 threads) = 128 output channels (exact WHT-128 block!).
//    Each warp owns 1 n_tile of 16 output cols and dots against LDS-resident WHT128(suh * x).
//    Zero VGPR/SGPR spills, zero scratch, 100% bit-exact with launch_exl3_linear!
// ============================================================================
template <int K_BITS>
__device__ __forceinline__ void exl3_warp_dot16_token(
    const uint32_t* __restrict__ tile_u32,
    const half* __restrict__ s_x_tile, // 16 halfs in LDS
    int lane,
    const Dq6LaneMeta& m6,
    float& acc0, // output for n0 = lane >> 2
    float& acc1  // output for n1 = (lane >> 2) + 8
) {
    uint32_t a0, a1, a2, a3;
    if constexpr (K_BITS == 4) {
        const uint32_t b = __ldg(tile_u32 + lane);
        dq8_mul1_4bit_reg_mma_a(b, lane, a0, a1, a2, a3);
    } else {
        dq8_mul1_6bit_vara_mma_a(tile_u32, m6, a0, a1, a2, a3);
    }
    const int k0 = (lane & 3) << 1;
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(s_x_tile + k0));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(s_x_tile + k0 + 8));
    const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&a0));
    const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&a1));
    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&a2));
    const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&a3));

    acc0 = fmaf(f00.x, x0.x, fmaf(f00.y, x0.y, fmaf(f01.x, x1.x, fmaf(f01.y, x1.y, acc0))));
    acc1 = fmaf(f10.x, x0.x, fmaf(f10.y, x0.y, fmaf(f11.x, x1.x, fmaf(f11.y, x1.y, acc1))));
}

// Stage 1: Gate + Up + Softcapped SwiGLU (per (token, k_slot), 128-wide inter block).
// Grid: (inter_size / 128, top_k, num_tokens), Block: 256 threads (8 warps).
template <int K_BITS>
__global__ __launch_bounds__(256)
void moe_exl3_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, H]
    const int32_t* __restrict__ top_k_idx,    // [T, top_k]
    const uint16_t* __restrict__ gate_trellis,// [E, H/16, inter/16, 16*bits]
    const half* __restrict__ gate_suh,        // [E, H]
    const half* __restrict__ gate_svh,        // [E, inter]
    const uint16_t* __restrict__ up_trellis,  // [E, H/16, inter/16, 16*bits]
    const half* __restrict__ up_suh,          // [E, H]
    const half* __restrict__ up_svh,          // [E, inter]
    __nv_bfloat16* __restrict__ inter_buf,    // [T, top_k, inter]
    int H, int inter, int top_k,
    float gate_cap, float inv_gate_cap,
    float up_cap, float inv_up_cap)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;       // 0 .. inter/128 - 1
    const int ks = blockIdx.y;       // 0 .. top_k - 1
    const int t  = blockIdx.z;       // 0 .. T - 1
    const int e  = top_k_idx[t * top_k + ks];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;       // 0..7
    const int lane = tid & 31;       // 0..31

    // Shared memory: s_xg[H] + s_xu[H] (8 KiB for H=2048) + output WHT scratch [2][128]
    extern __shared__ half s_mem[];
    half* s_xg = s_mem;
    half* s_xu = s_mem + H;
    __shared__ float s_out_g[128];
    __shared__ float s_out_u[128];

    // 1. Pre-rotate x[t] by gate_suh[e] and up_suh[e] + WHT-128 into LDS
    const __nv_bfloat16* x_row = x + static_cast<size_t>(t) * H;
    const half* g_suh = gate_suh + static_cast<size_t>(e) * H;
    const half* u_suh = up_suh   + static_cast<size_t>(e) * H;
    const int k_blks = H >> 7;
    for (int kb = warp; kb < k_blks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const float x0 = __bfloat162float(x_row[col + 0]);
        const float x1 = __bfloat162float(x_row[col + 1]);
        const float x2 = __bfloat162float(x_row[col + 2]);
        const float x3 = __bfloat162float(x_row[col + 3]);

        float g0 = x0 * __half2float(g_suh[col + 0]);
        float g1 = x1 * __half2float(g_suh[col + 1]);
        float g2 = x2 * __half2float(g_suh[col + 2]);
        float g3 = x3 * __half2float(g_suh[col + 3]);
        wht128_warp_f32(g0, g1, g2, g3, lane);
        s_xg[col + 0] = __float2half(g0);
        s_xg[col + 1] = __float2half(g1);
        s_xg[col + 2] = __float2half(g2);
        s_xg[col + 3] = __float2half(g3);

        float u0 = x0 * __half2float(u_suh[col + 0]);
        float u1 = x1 * __half2float(u_suh[col + 1]);
        float u2 = x2 * __half2float(u_suh[col + 2]);
        float u3 = x3 * __half2float(u_suh[col + 3]);
        wht128_warp_f32(u0, u1, u2, u3, lane);
        s_xu[col + 0] = __float2half(u0);
        s_xu[col + 1] = __float2half(u1);
        s_xu[col + 2] = __float2half(u2);
        s_xu[col + 3] = __float2half(u3);
    }
    __syncthreads();

    // 2. Warp warp_id computes 16 output cols: n_tile = nb * 8 + warp
    const int n_tiles = inter >> 4;
    const int k_tiles = H >> 4;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* g_base = reinterpret_cast<const uint32_t*>(gate_trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;
    const uint32_t* u_base = reinterpret_cast<const uint32_t*>(up_trellis)   + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;

    const Dq6LaneMeta m6(lane);
    float g_a0 = 0.0f, g_a1 = 0.0f;
    float u_a0 = 0.0f, u_a1 = 0.0f;
    for (int kt = 0; kt < k_tiles; ++kt) {
        exl3_warp_dot16_token<K_BITS>(g_base + kt * kt_stride, s_xg + (kt << 4), lane, m6, g_a0, g_a1);
        exl3_warp_dot16_token<K_BITS>(u_base + kt * kt_stride, s_xu + (kt << 4), lane, m6, u_a0, u_a1);
    }

    // Reduce across the 4 lanes sharing each (n0, n1) row (lanes 4*r + 0..3)
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        g_a0 += __shfl_down_sync(0xFFFFFFFFu, g_a0, off);
        g_a1 += __shfl_down_sync(0xFFFFFFFFu, g_a1, off);
        u_a0 += __shfl_down_sync(0xFFFFFFFFu, u_a0, off);
        u_a1 += __shfl_down_sync(0xFFFFFFFFu, u_a1, off);
    }
    if ((lane & 3) == 0) {
        const int r = lane >> 2; // 0..7
        s_out_g[warp * 16 + r]     = g_a0;
        s_out_g[warp * 16 + r + 8] = g_a1;
        s_out_u[warp * 16 + r]     = u_a0;
        s_out_u[warp * 16 + r + 8] = u_a1;
    }
    __syncthreads();

    // 3. WHT-128 + svh + softcapped SwiGLU (warp 0 handles all 128 outputs in 1 pass!)
    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        float gv0 = s_out_g[loc + 0], gv1 = s_out_g[loc + 1], gv2 = s_out_g[loc + 2], gv3 = s_out_g[loc + 3];
        wht128_warp_f32(gv0, gv1, gv2, gv3, lane);
        float uv0 = s_out_u[loc + 0], uv1 = s_out_u[loc + 1], uv2 = s_out_u[loc + 2], uv3 = s_out_u[loc + 3];
        wht128_warp_f32(uv0, uv1, uv2, uv3, lane);

        const half* g_svh = gate_svh + static_cast<size_t>(e) * inter + col;
        const half* u_svh = up_svh   + static_cast<size_t>(e) * inter + col;
        __nv_bfloat16* dst = inter_buf + (static_cast<size_t>(t) * top_k + ks) * inter + col;

        auto swiglu_cap = [&](float g, float u) -> __nv_bfloat16 {
            float gc = exl3_softcap(g, gate_cap, inv_gate_cap);
            float uc = exl3_softcap(u, up_cap, inv_up_cap);
            return __float2bfloat16(exl3_silu(gc) * uc);
        };
        dst[0] = swiglu_cap(gv0 * __half2float(g_svh[0]), uv0 * __half2float(u_svh[0]));
        dst[1] = swiglu_cap(gv1 * __half2float(g_svh[1]), uv1 * __half2float(u_svh[1]));
        dst[2] = swiglu_cap(gv2 * __half2float(g_svh[2]), uv2 * __half2float(u_svh[2]));
        dst[3] = swiglu_cap(gv3 * __half2float(g_svh[3]), uv3 * __half2float(u_svh[3]));
    }
}

// Stage 2: Down projection + weighted accumulate into out_f32 (or w2_partial BF16).
// Grid: (H / 128, top_k, num_tokens), Block: 256 threads (8 warps).
template <int K_BITS>
__global__ __launch_bounds__(256)
void moe_exl3_w2_kernel(
    const __nv_bfloat16* __restrict__ inter_buf, // [T, top_k, inter]
    const int32_t* __restrict__ top_k_idx,       // [T, top_k]
    const float* __restrict__ top_k_w,           // [T, top_k]
    const uint16_t* __restrict__ down_trellis,   // [E, inter/16, H/16, 16*bits]
    const half* __restrict__ down_suh,           // [E, inter]
    const half* __restrict__ down_svh,           // [E, H]
    float* __restrict__ out_f32,                 // [T, H] (atomicAdd if w2_partial == nullptr)
    __nv_bfloat16* __restrict__ w2_partial,      // [T, top_k, H] or nullptr
    int H, int inter, int top_k)
{
    constexpr int TILE_U32 = 8 * K_BITS;
    const int nb = blockIdx.x;       // 0 .. H/128 - 1
    const int ks = blockIdx.y;       // 0 .. top_k - 1
    const int t  = blockIdx.z;       // 0 .. T - 1
    const int e  = top_k_idx[t * top_k + ks];
    const float wt = top_k_w[t * top_k + ks];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ half s_x[];
    __shared__ float s_out[128];

    // 1. Pre-rotate inter_buf[t, ks] by down_suh[e] + WHT-128 into LDS
    const __nv_bfloat16* in_row = inter_buf + (static_cast<size_t>(t) * top_k + ks) * inter;
    const half* d_suh = down_suh + static_cast<size_t>(e) * inter;
    const int k_blks = inter >> 7;
    for (int kb = warp; kb < k_blks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        float v0 = __bfloat162float(in_row[col + 0]) * __half2float(d_suh[col + 0]);
        float v1 = __bfloat162float(in_row[col + 1]) * __half2float(d_suh[col + 1]);
        float v2 = __bfloat162float(in_row[col + 2]) * __half2float(d_suh[col + 2]);
        float v3 = __bfloat162float(in_row[col + 3]) * __half2float(d_suh[col + 3]);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        s_x[col + 0] = __float2half(v0);
        s_x[col + 1] = __float2half(v1);
        s_x[col + 2] = __float2half(v2);
        s_x[col + 3] = __float2half(v3);
    }
    __syncthreads();

    // 2. Dot 16 output cols per warp
    const int n_tiles = H >> 4;
    const int k_tiles = inter >> 4;
    const int nt = nb * 8 + warp;
    const size_t exp_u32_stride = static_cast<size_t>(k_tiles) * n_tiles * TILE_U32;
    const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* d_base = reinterpret_cast<const uint32_t*>(down_trellis) + static_cast<size_t>(e) * exp_u32_stride + static_cast<size_t>(nt) * TILE_U32;

    const Dq6LaneMeta m6(lane);
    float a0 = 0.0f, a1 = 0.0f;
    for (int kt = 0; kt < k_tiles; ++kt) {
        exl3_warp_dot16_token<K_BITS>(d_base + kt * kt_stride, s_x + (kt << 4), lane, m6, a0, a1);
    }
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
    }
    if ((lane & 3) == 0) {
        const int r = lane >> 2;
        s_out[warp * 16 + r]     = a0;
        s_out[warp * 16 + r + 8] = a1;
    }
    __syncthreads();

    // 3. WHT-128 + svh * top_k_w -> write
    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        float v0 = s_out[loc + 0], v1 = s_out[loc + 1], v2 = s_out[loc + 2], v3 = s_out[loc + 3];
        wht128_warp_f32(v0, v1, v2, v3, lane);
        const half* d_svh = down_svh + static_cast<size_t>(e) * H + col;
        v0 *= __half2float(d_svh[0]) * wt;
        v1 *= __half2float(d_svh[1]) * wt;
        v2 *= __half2float(d_svh[2]) * wt;
        v3 *= __half2float(d_svh[3]) * wt;

        if (w2_partial != nullptr) {
            __nv_bfloat16* dst = w2_partial + (static_cast<size_t>(t) * top_k + ks) * H + col;
            dst[0] = __float2bfloat16(v0);
            dst[1] = __float2bfloat16(v1);
            dst[2] = __float2bfloat16(v2);
            dst[3] = __float2bfloat16(v3);
        } else {
            float* dst = out_f32 + static_cast<size_t>(t) * H + col;
            atomicAdd(&dst[0], v0);
            atomicAdd(&dst[1], v1);
            atomicAdd(&dst[2], v2);
            atomicAdd(&dst[3], v3);
        }
    }
}

__global__ __launch_bounds__(256)
void moe_exl3_reduce_partial_bf16_kernel(
    const __nv_bfloat16* __restrict__ w2_partial, // [T, top_k, H]
    __nv_bfloat16* __restrict__ out,              // [T, H]
    int T, int H, int top_k)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= H || t >= T) return;
    float sum = 0.0f;
    for (int ks = 0; ks < top_k; ++ks) {
        sum += __bfloat162float(w2_partial[(static_cast<size_t>(t) * top_k + ks) * H + d]);
    }
    out[static_cast<size_t>(t) * H + d] = __float2bfloat16(sum);
}

__global__ __launch_bounds__(256)
void moe_exl3_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

} // namespace

void launch_bf16_to_f16(const __nv_bfloat16* src, half* dst, int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    bf16_to_f16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_f16_to_bf16(const half* src, __nv_bfloat16* dst, int num_elements, cudaStream_t stream) {
    if (num_elements <= 0) return;
    f16_to_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_exl3_dequant_to_bf16(
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    __nv_bfloat16* out_nk_bf16,
    int K,
    int N,
    int bits,
    cudaStream_t stream)
{
    if (K <= 0 || N <= 0 || (K & 127) != 0 || (N & 127) != 0 || bits < 1 || bits > 8) {
        throw std::runtime_error("launch_exl3_dequant_to_bf16: invalid K/N/bits");
    }
    float* tmp_f32 = nullptr;
    const size_t nbytes = static_cast<size_t>(N) * K * sizeof(float);
    HF_CUDA_CHECK(cudaMalloc(&tmp_f32, nbytes));

    exl3_unpack_tiles_f32_kernel<<<dim3(N >> 4, K >> 4), 32, 0, stream>>>(
        trellis, tmp_f32, K, N, bits);

    const int k_warps = N * (K >> 7);
    exl3_wht128_k_suh_kernel<<<(k_warps + 7) / 8, 256, 0, stream>>>(
        tmp_f32, suh, K, N);

    const int n_warps = K * (N >> 7);
    exl3_wht128_n_svh_to_bf16_kernel<<<(n_warps + 7) / 8, 256, 0, stream>>>(
        tmp_f32, svh, out_nk_bf16, K, N);

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaFree(tmp_f32));
}

void launch_exl3_embed_dequant_bf16(
    const int16_t* trellis_rows,
    const half* signs,
    __nv_bfloat16* out_bf16,
    int vocab_size,
    int hidden_size,
    int groups,
    int K_bits,
    cudaStream_t stream)
{
    if (vocab_size <= 0 || hidden_size <= 0 || groups <= 0 || K_bits < 1 || K_bits > 8) {
        throw std::runtime_error("launch_exl3_embed_dequant_bf16: invalid dimensions");
    }
    const int total_warps = vocab_size * groups;
    exl3_embed_dequant_bf16_kernel<<<(total_warps + 7) / 8, 256, 0, stream>>>(
        trellis_rows, signs, out_bf16, vocab_size, hidden_size, groups, K_bits);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_moe_exl3_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Exl3ExpertsView& experts,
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
    int /*num_experts*/)
{
    if (num_tokens <= 0) return;
    if ((hidden_size & 127) != 0 || (inter_size & 127) != 0) {
        throw std::runtime_error("launch_moe_exl3_bf16: H and inter must be multiples of 128");
    }
    const bool use_partial = (prefill_scratch != nullptr && prefill_scratch->w2_partial != nullptr);
    float* out_f32 = (prefill_scratch != nullptr && !use_partial) ? prefill_scratch->out_f32 : nullptr;
    bool owned_f32 = false;
    if (!use_partial && out_f32 == nullptr) {
        HF_CUDA_CHECK(cudaMalloc(&out_f32, static_cast<size_t>(num_tokens) * hidden_size * sizeof(float)));
        owned_f32 = true;
    }
    if (!use_partial) {
        HF_CUDA_CHECK(cudaMemsetAsync(out_f32, 0, static_cast<size_t>(num_tokens) * hidden_size * sizeof(float), stream));
    }

    const size_t smem_w13 = static_cast<size_t>(hidden_size) * 2 * sizeof(half);
    const size_t smem_w2  = static_cast<size_t>(inter_size) * sizeof(half);
    dim3 g13(inter_size >> 7, top_k, num_tokens);
    dim3 g2(hidden_size >> 7, top_k, num_tokens);

    if (experts.bits == 6) {
        moe_exl3_w13_swiglu_kernel<6><<<g13, 256, smem_w13, stream>>>(
            x, top_k_idx,
            experts.gate_trellis, experts.gate_suh, experts.gate_svh,
            experts.up_trellis, experts.up_suh, experts.up_svh,
            inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);
        moe_exl3_w2_kernel<6><<<g2, 256, smem_w2, stream>>>(
            inter_buf, top_k_idx, top_k_w,
            experts.down_trellis, experts.down_suh, experts.down_svh,
            out_f32, use_partial ? prefill_scratch->w2_partial : nullptr,
            hidden_size, inter_size, top_k);
    } else {
        moe_exl3_w13_swiglu_kernel<4><<<g13, 256, smem_w13, stream>>>(
            x, top_k_idx,
            experts.gate_trellis, experts.gate_suh, experts.gate_svh,
            experts.up_trellis, experts.up_suh, experts.up_svh,
            inter_buf, hidden_size, inter_size, top_k,
            gate_softcap, 1.0f / gate_softcap, up_softcap, 1.0f / up_softcap);
        moe_exl3_w2_kernel<4><<<g2, 256, smem_w2, stream>>>(
            inter_buf, top_k_idx, top_k_w,
            experts.down_trellis, experts.down_suh, experts.down_svh,
            out_f32, use_partial ? prefill_scratch->w2_partial : nullptr,
            hidden_size, inter_size, top_k);
    }

    if (use_partial) {
        dim3 gr((hidden_size + 255) / 256, num_tokens);
        moe_exl3_reduce_partial_bf16_kernel<<<gr, 256, 0, stream>>>(
            prefill_scratch->w2_partial, out, num_tokens, hidden_size, top_k);
    } else {
        const int total = num_tokens * hidden_size;
        moe_exl3_f32_to_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(out_f32, out, total);
        if (owned_f32) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            HF_CUDA_CHECK(cudaFree(out_f32));
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace inkling2
} // namespace hf
