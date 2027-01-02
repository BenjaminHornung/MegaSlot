// ============================================================================
// WAVE-151-B: Standalone gfx1100 Wave32 HIP Kernel TU for:
//   N113-H213 `F1-EXL3` `C4_K64_SWZ` (fused EXL3 `mul1` unpack + col-tiled
//   QKV + Z-Gate + Decay + Beta projection)
//
// Targets:
//   - VGPR <= 36 (N113-H213: 30-32 VGPR, 12w/SIMD)
//   - Static LDS = 1,152 B (<= 2,048 B, stride=36 swizzled -> 0 bank conflicts)
//   - STRICTLY 0 VGPR spills, 0 SGPR spills, 0 B private memory
//
// Kernel basename contains "gdp_" with flat 1-level pointer / scalar args
// -> graph_any_order.hpp routes to QueueAffinity::Main with known_accesses=true.
// Namespace rule: strictly hf::nemochonk::w151b.
// ============================================================================

#include "nemochonk_w151_b_f1_exl3_f2_ghost_f3_full.hpp"

#include <cstddef>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w151b {

namespace {

__device__ __forceinline__ float w151b_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}

template <bool HI>
__device__ __forceinline__ uint32_t w151b_mul1_hash_u16(uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(NEFON_HIP_WMMA_GFX11))
    uint32_t r, p;
    if constexpr (HI) {
        asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    } else {
        asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    }
    return p;
#else
    const uint32_t w = HI ? (s >> 16) : (s & 0xFFFFu);
    return w * kExl3Mul1Const;
#endif
}

template <bool HI>
__device__ __forceinline__ uint32_t w151b_mul1_u8(uint32_t s) {
    const uint32_t x = w151b_mul1_hash_u16<HI>(s);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__has_builtin) && __has_builtin(__builtin_amdgcn_sad_u8)
    return __builtin_amdgcn_sad_u8(x, 0u, 2u) >> 2;
#else
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return (sum + 2u) >> 2;
#endif
}

template <int BPW>
__device__ __forceinline__ uint32_t w151b_mul1_step(uint32_t word, int i) {
    if constexpr (BPW == 3) {
        switch (i) {
            case 0: return w151b_mul1_u8<true>(word << 16);
            case 1: return w151b_mul1_u8<true>(word << 13);
            case 2: return w151b_mul1_u8<true>(word << 10);
            case 3: return w151b_mul1_u8<true>(word << 7);
            case 4: return w151b_mul1_u8<true>(word << 4);
            case 5: return w151b_mul1_u8<true>(word << 1);
            case 6: return w151b_mul1_u8<false>(word >> 2);
            default: return w151b_mul1_u8<false>(word);
        }
    } else {
        switch (i) {
            case 0: return w151b_mul1_u8<true>(word << 16);
            case 1: return w151b_mul1_u8<true>(word << 12);
            case 2: return w151b_mul1_u8<true>(word << 8);
            case 3: return w151b_mul1_u8<true>(word << 4);
            case 4: return w151b_mul1_u8<true>(word);
            case 5: return w151b_mul1_u8<false>(word >> 4);
            case 6: return w151b_mul1_u8<false>(word >> 8);
            default: return w151b_mul1_u8<false>(word);
        }
    }
}

template <int BPW>
__device__ __forceinline__ void w151b_dot8_mul1_4tok(
    uint32_t word,
    int k_in_tile,
    int b_cnt,
    const float* __restrict__ s_x,
    float& acc0,
    float& acc1,
    float& acc2,
    float& acc3)
{
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const float wf = static_cast<float>(w151b_mul1_step<BPW>(word, i)) - kExl3Mul1ZwU8;
        const int kt = k_in_tile + i;
        acc0 = fmaf(s_x[f1_exl3_swz_lds_idx(0, kt)], wf, acc0);
        if (b_cnt > 1) acc1 = fmaf(s_x[f1_exl3_swz_lds_idx(1, kt)], wf, acc1);
        if (b_cnt > 2) acc2 = fmaf(s_x[f1_exl3_swz_lds_idx(2, kt)], wf, acc2);
        if (b_cnt > 3) acc3 = fmaf(s_x[f1_exl3_swz_lds_idx(3, kt)], wf, acc3);
    }
}

} // namespace

// ============================================================================
// N113-H213 `F1-EXL3` `C4_K64_SWZ` Kernel
//   Grid:  dim3((total_cols + 3) / 4, (B + 3) / 4)
//   Block: 128 threads (4 Wave32 warps, 1 output column per warp)
//   LDS:   s_x[288] = 1,152 B (stride=36 swizzled -> 0 bank conflicts)
//   Note:  Decode 1 mul1 weight at a time reused across up to 4 tokens ->
//          <= 36 VGPR (N113-H213 12w/SIMD class, 0/0 spills, 0 B private).
// ============================================================================
template <int BPW>
__global__ __launch_bounds__(128, 16)
void w151b_gdp_f1_exl3_c4_k64_swz_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ w_q_words, const float* __restrict__ w_q_scales,
    const uint32_t* __restrict__ w_k_words, const float* __restrict__ w_k_scales,
    const uint32_t* __restrict__ w_v_words, const float* __restrict__ w_v_scales,
    const uint32_t* __restrict__ w_z_words, const float* __restrict__ w_z_scales,
    const uint32_t* __restrict__ w_decay_words, const float* __restrict__ w_decay_scales,
    const uint32_t* __restrict__ w_beta_words, const float* __restrict__ w_beta_scales,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    float* __restrict__ out_z,
    float* __restrict__ out_decay,
    float* __restrict__ out_beta,
    int B,
    int H,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim)
{
    __shared__ float s_x[kF1Exl3LdsElems]; // 1,152 B

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane   = tid & 31;
    const int b_base = static_cast<int>(blockIdx.y) * kF1Exl3TileB;
    const int col    = static_cast<int>(blockIdx.x) * kF1Exl3ColsPerCta + warp;
    const int b_cnt  = (b_base + kF1Exl3TileB <= B) ? kF1Exl3TileB : (B - b_base);
    if (b_cnt <= 0) return;

    const int wpr        = H >> 3;
    const int qkv_cols   = q_dim + k_dim + v_dim;
    const int total_cols = qkv_cols + z_dim + decay_dim + beta_dim;
    const bool col_active = (col < total_cols);

    const uint32_t* w_row = nullptr;
    float row_scale = 0.0f;
    float* dst_base = nullptr;
    int dst_stride = 0;
    int dst_col = 0;

    if (col_active) {
        if (col < q_dim) {
            dst_col = col;
            w_row = w_q_words + static_cast<size_t>(dst_col) * static_cast<size_t>(wpr);
            row_scale = w_q_scales[dst_col] * kExl3Mul1SwU8;
            dst_base = out_q;
            dst_stride = q_dim;
        } else if (col < q_dim + k_dim) {
            dst_col = col - q_dim;
            w_row = w_k_words + static_cast<size_t>(dst_col) * static_cast<size_t>(wpr);
            row_scale = w_k_scales[dst_col] * kExl3Mul1SwU8;
            dst_base = out_k;
            dst_stride = k_dim;
        } else if (col < qkv_cols) {
            dst_col = col - q_dim - k_dim;
            w_row = w_v_words + static_cast<size_t>(dst_col) * static_cast<size_t>(wpr);
            row_scale = w_v_scales[dst_col] * kExl3Mul1SwU8;
            dst_base = out_v;
            dst_stride = v_dim;
        } else if (col < qkv_cols + z_dim) {
            dst_col = col - qkv_cols;
            w_row = w_z_words + static_cast<size_t>(dst_col) * static_cast<size_t>(wpr);
            row_scale = w_z_scales[dst_col] * kExl3Mul1SwU8;
            dst_base = out_z;
            dst_stride = z_dim;
        } else if (col < qkv_cols + z_dim + decay_dim) {
            dst_col = col - qkv_cols - z_dim;
            w_row = w_decay_words + static_cast<size_t>(dst_col) * static_cast<size_t>(wpr);
            row_scale = w_decay_scales[dst_col] * kExl3Mul1SwU8;
            dst_base = out_decay;
            dst_stride = decay_dim;
        } else {
            dst_col = col - qkv_cols - z_dim - decay_dim;
            w_row = w_beta_words + static_cast<size_t>(dst_col) * static_cast<size_t>(wpr);
            row_scale = w_beta_scales[dst_col] * kExl3Mul1SwU8;
            dst_base = out_beta;
            dst_stride = beta_dim;
        }
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    // Step across K in tiles of 64 using exact stride=36 bank-conflict-free swizzled LDS.
    for (int k0 = 0; k0 < H; k0 += kF1Exl3TileK) {
        if (warp < b_cnt) {
            const float* xr = x + static_cast<size_t>(b_base + warp) * static_cast<size_t>(H) +
                              static_cast<size_t>(k0);
            s_x[f1_exl3_swz_lds_idx(warp, lane)]      = xr[lane];
            s_x[f1_exl3_swz_lds_idx(warp, lane + 32)] = xr[lane + 32];
        }
        __syncthreads();

        if (col_active && lane < 8) {
            const uint32_t word = w_row[(k0 >> 3) + lane];
            w151b_dot8_mul1_4tok<BPW>(word, lane << 3, b_cnt, s_x, acc0, acc1, acc2, acc3);
        }
        __syncthreads();
    }

    if (col_active) {
        acc0 = w151b_warp_sum(acc0) * row_scale;
        if (b_cnt > 1) acc1 = w151b_warp_sum(acc1) * row_scale;
        if (b_cnt > 2) acc2 = w151b_warp_sum(acc2) * row_scale;
        if (b_cnt > 3) acc3 = w151b_warp_sum(acc3) * row_scale;
        if (lane == 0) {
            dst_base[static_cast<size_t>(b_base) * static_cast<size_t>(dst_stride) + dst_col] = acc0;
            if (b_cnt > 1) dst_base[static_cast<size_t>(b_base + 1) * static_cast<size_t>(dst_stride) + dst_col] = acc1;
            if (b_cnt > 2) dst_base[static_cast<size_t>(b_base + 2) * static_cast<size_t>(dst_stride) + dst_col] = acc2;
            if (b_cnt > 3) dst_base[static_cast<size_t>(b_base + 3) * static_cast<size_t>(dst_stride) + dst_col] = acc3;
        }
    }
}

Status launch_f1_exl3_c4_k64_swz(
    const float* d_x,
    const uint32_t* d_w_q_words, const float* d_w_q_scales,
    const uint32_t* d_w_k_words, const float* d_w_k_scales,
    const uint32_t* d_w_v_words, const float* d_w_v_scales,
    const uint32_t* d_w_z_words, const float* d_w_z_scales,
    const uint32_t* d_w_decay_words, const float* d_w_decay_scales,
    const uint32_t* d_w_beta_words, const float* d_w_beta_scales,
    float* d_out_q,
    float* d_out_k,
    float* d_out_v,
    float* d_out_z,
    float* d_out_decay,
    float* d_out_beta,
    int B,
    int H,
    int bpw,
    int q_dim,
    int k_dim,
    int v_dim,
    int z_dim,
    int decay_dim,
    int beta_dim,
    cudaStream_t stream) noexcept
{
    if (!d_x || !d_w_q_words || !d_w_q_scales || !d_w_k_words || !d_w_k_scales ||
        !d_w_v_words || !d_w_v_scales || !d_w_z_words || !d_w_z_scales ||
        !d_w_decay_words || !d_w_decay_scales || !d_w_beta_words || !d_w_beta_scales ||
        !d_out_q || !d_out_k || !d_out_v || !d_out_z || !d_out_decay || !d_out_beta) {
        return Status::NullPointer;
    }
    if (B <= 0 || B > 12 || H <= 0 || (H & 63) != 0 || (bpw != 3 && bpw != 4)) {
        return Status::InvalidShape;
    }
    const int total_cols = q_dim + k_dim + v_dim + z_dim + decay_dim + beta_dim;
    if (total_cols <= 0) return Status::InvalidShape;

    const dim3 grid(
        static_cast<unsigned>((total_cols + kF1Exl3ColsPerCta - 1) / kF1Exl3ColsPerCta),
        static_cast<unsigned>((B + kF1Exl3TileB - 1) / kF1Exl3TileB));

    if (bpw == 3) {
        w151b_gdp_f1_exl3_c4_k64_swz_kernel<3><<<grid, 128u, 0u, stream>>>(
            d_x,
            d_w_q_words, d_w_q_scales, d_w_k_words, d_w_k_scales,
            d_w_v_words, d_w_v_scales, d_w_z_words, d_w_z_scales,
            d_w_decay_words, d_w_decay_scales, d_w_beta_words, d_w_beta_scales,
            d_out_q, d_out_k, d_out_v, d_out_z, d_out_decay, d_out_beta,
            B, H, q_dim, k_dim, v_dim, z_dim, decay_dim, beta_dim);
    } else {
        w151b_gdp_f1_exl3_c4_k64_swz_kernel<4><<<grid, 128u, 0u, stream>>>(
            d_x,
            d_w_q_words, d_w_q_scales, d_w_k_words, d_w_k_scales,
            d_w_v_words, d_w_v_scales, d_w_z_words, d_w_z_scales,
            d_w_decay_words, d_w_decay_scales, d_w_beta_words, d_w_beta_scales,
            d_out_q, d_out_k, d_out_v, d_out_z, d_out_decay, d_out_beta,
            B, H, q_dim, k_dim, v_dim, z_dim, decay_dim, beta_dim);
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? Status::Ok : Status::InvalidParam;
}

} // namespace w151b
} // namespace nemochonk
} // namespace hf
