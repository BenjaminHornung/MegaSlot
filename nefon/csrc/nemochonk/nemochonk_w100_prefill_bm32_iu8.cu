// ============================================================================
// Wave-100 Patch 04: Dedicated fast-compiling gfx1100 TU for:
//   1. Dynamic BM=32/64 (16-row n_m16 early exit) W2-IU8 bucket(0) kernel
//      (0% bucket(0) FP16 fallback, 24,576 B LDS -> 5 CTAs/WGP, 0 VOPD, 0 spills).
//   2. Tier-2 opt-in Prefill WSS-MoE tail pruning kernel
//      (pins [0..sink_guard), [T-query_tail_guard..T), and 100% of decode steps).
//
// Self-contained so gemm_trellis_prefill.cu compile time is NOT bloated.
// ============================================================================

#include "nemochonk_w100_prefill_bm32_iu8.cuh"
#include "nemochonk_prefill_w100_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(__gfx1100__)) && \
    !defined(NEFON_HIP_WMMA_GFX12)
#define W100_HAS_GFX11_WMMA 1
#else
#define W100_HAS_GFX11_WMMA 0
#endif

namespace hf {
namespace {

#if W100_HAS_GFX11_WMMA

using w100_i8x16_t = int32_t __attribute__((ext_vector_type(4)));
using w100_i32x8_t = int32_t __attribute__((ext_vector_type(8)));

static constexpr uint32_t kW100Mul1Const  = 0x83DCD12Du;
static constexpr float    kW100Mul1Kinv   = 0.0067672729492187500f; // exact FP16 0x1eee
static constexpr float    kW100Mul1SwU8   = 4.0f * kW100Mul1Kinv;   // 0.027069091796875f
static constexpr float    kW100Mul1ZwU8   = 127.69219f;

__device__ __forceinline__ void w100_cta_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __syncthreads();
#endif
}

__device__ __forceinline__ int w100_wmma_acc_row(int i, int hi) {
    return 2 * i + hi;
}

__device__ __forceinline__ int w100_swz_c16(int row, int c16) {
    return (c16 ^ (row & 3)) << 4;
}

template <bool HI>
__device__ __forceinline__ uint32_t w100_mul1_hash_u16(uint32_t s) {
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
    return w * kW100Mul1Const;
#endif
}

template <bool HI>
__device__ __forceinline__ uint32_t w100_mul1_direct_u8_val(uint32_t s) {
    const uint32_t x = w100_mul1_hash_u16<HI>(s);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__has_builtin) && __has_builtin(__builtin_amdgcn_sad_u8)
    return __builtin_amdgcn_sad_u8(x, 0u, 2u) >> 2;
#else
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return (sum + 2u) >> 2;
#endif
}

template <bool H0, bool H1>
__device__ __forceinline__ uint16_t w100_mul1_direct_u8_pair(uint32_t w0, uint32_t w1) {
    return static_cast<uint16_t>(w100_mul1_direct_u8_val<H0>(w0) | (w100_mul1_direct_u8_val<H1>(w1) << 8));
}

// Exact mirror of mcg_codebook.cuh::make_biasfree_lane_plan<15>.
struct W100Plan15 {
    uint32_t off0;
    uint32_t off1;
    uint32_t sh0;
};

__device__ __forceinline__ W100Plan15 w100_make_plan15(int lane_id) {
    constexpr int W  = 12; // 256 * 1.5 / 32
    constexpr int HB = 3;
    const int e  = 4 * (lane_id + 1) * HB;
    const int hi = (e - 1) >> 5;
    const int s  = (-e) & 31;
    return W100Plan15{
        static_cast<uint32_t>((hi + W - 1) % W),
        static_cast<uint32_t>(hi % W),
        static_cast<uint32_t>(s)};
}

// Exact mirror of gemm_trellis_prefill.cu::exl3_mul1_decode_u8_1tile<15>.
__device__ __forceinline__ void w100_decode_k15(
    uint32_t d0, uint32_t d1, const W100Plan15& pl,
    uint16_t& p0, uint16_t& p1, uint16_t& p2, uint16_t& p3) {
    const uint32_t u = __funnelshift_r(d1, d0, pl.sh0);
    p0 = w100_mul1_direct_u8_pair<true, true>(u << 5,  u << 7);
    p2 = w100_mul1_direct_u8_pair<true, true>(u << 8,  u << 10);
    p1 = w100_mul1_direct_u8_pair<true, true>(u << 11, u << 13);
    p3 = w100_mul1_direct_u8_pair<true, false>(u << 14, u);
}

// Exact mirror of gemm_trellis_prefill.cu::exl3_w54_k2_decode.
__device__ __forceinline__ void w100_decode_k2(
    uint32_t lo, uint32_t prev, int lane_id,
    uint16_t& p0, uint16_t& p1, uint16_t& p2, uint16_t& p3) {
    const uint32_t v = __funnelshift_r(lo, prev, (lane_id & 1) ? 0u : 16u);
    p0 = w100_mul1_direct_u8_pair<true, true>(v << 2,  v << 4);
    p2 = w100_mul1_direct_u8_pair<true, true>(v << 6,  v << 8);
    p1 = w100_mul1_direct_u8_pair<true, true>(v << 10, v << 12);
    p3 = w100_mul1_direct_u8_pair<true, false>(v << 14, v);
}

// Exact mirror of mcg_codebook.cuh::wht128_warp_f32.
__device__ __forceinline__ void w100_wht128_warp_f32(
    float& v0, float& v1, float& v2, float& v3, int lane_id) {
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const uint32_t i0 = __float_as_uint(h0);
        const uint32_t i1 = __float_as_uint(h1);
        const uint32_t i2 = __float_as_uint(h2);
        const uint32_t i3 = __float_as_uint(h3);
        const uint64_t p01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        const uint64_t p23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
        const uint64_t q01 = __shfl_xor_sync(0xFFFFFFFFu, p01, stride);
        const uint64_t q23 = __shfl_xor_sync(0xFFFFFFFFu, p23, stride);
        const float q0 = __uint_as_float(static_cast<uint32_t>(q01 & 0xFFFFFFFFu));
        const float q1 = __uint_as_float(static_cast<uint32_t>(q01 >> 32));
        const float q2 = __uint_as_float(static_cast<uint32_t>(q23 & 0xFFFFFFFFu));
        const float q3 = __uint_as_float(static_cast<uint32_t>(q23 >> 32));
        const uint32_t sign_mask = (lane_id & stride) ? 0x80000000u : 0u;
        h0 = __uint_as_float(i0 ^ sign_mask) + q0;
        h1 = __uint_as_float(i1 ^ sign_mask) + q1;
        h2 = __uint_as_float(i2 ^ sign_mask) + q2;
        h3 = __uint_as_float(i3 ^ sign_mask) + q3;
    }
    v0 = h0; v1 = h1; v2 = h2; v3 = h3;
}

template <bool FAST_F32_ATOMIC>
__device__ __forceinline__ void w100_atomic_add_y(float* p, float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (FAST_F32_ATOMIC) {
        (void)unsafeAtomicAdd(p, v);
        return;
    }
#endif
    (void)atomicAdd(p, v);
}

// 24,576 B LDS -> 5 CTAs/WGP on gfx1100 (128 KiB LDS/WGP).
union W100Bm3264Smem {
    struct {
        int8_t  A[2][64][64];   //  8,192 B
        uint8_t B[2][128][64];  // 16,384 B
    } gemm;
    int32_t ep[32][128];        // 16,384 B (2-pass epilogue, aliases gemm)
};
static_assert(sizeof(W100Bm3264Smem) == 24576u, "W100Bm3264Smem must be exactly 24 KiB");

// Exact single-tile (bucket 0, cnt <= 64) mirror of exl3_moe_w2_iu8_bm256_quant_kernel<1>.
__global__ __launch_bounds__(256)
void exl3_moe_w100_w2_iu8_b0_quant_kernel(
    half* __restrict__ a1_blk_inplace,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    int E) {
    const int n_uniq = *num_uniq;
    for (int u_raw = static_cast<int>(blockIdx.y); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.y)) {
        const int u = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e = uniq_e[u];
        const int cnt = uniq_cnt[u];
        if (e < 0 || e >= E || cnt <= 0 || cnt > 64) continue;
        const int base = uniq_base[u];

        const int tid  = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int kb   = tid >> 3;        // 0..31 (32 * 128 = 4096)
        const int col  = (tid & 7) << 4;  // 0, 16, ..., 112

        auto max_h2 = [](float mx, uint32_t h2u) -> float {
            const half2 h = *reinterpret_cast<const half2*>(&h2u);
            const float2 f = __half22float2(h);
            return fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        };
        auto quant_pack4 = [](uint32_t h2_0, uint32_t h2_1, float inv_s, int32_t& lsum) -> uint32_t {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h2_0));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h2_1));
            const int32_t q0 = max(-127, min(127, __float2int_rn(f0.x * inv_s)));
            const int32_t q1 = max(-127, min(127, __float2int_rn(f0.y * inv_s)));
            const int32_t q2 = max(-127, min(127, __float2int_rn(f1.x * inv_s)));
            const int32_t q3 = max(-127, min(127, __float2int_rn(f1.y * inv_s)));
            lsum += (q0 + q1 + q2 + q3);
            return (static_cast<uint32_t>(q0) & 0xFFu) |
                   ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                   ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                   ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        };

        __shared__ float s_red[8];
        __shared__ int32_t s_ired[8];
        __shared__ float s_inv_scale;

        uint8_t* blk_b = reinterpret_cast<uint8_t*>(a1_blk_inplace + static_cast<size_t>(base) * 4096ULL);
        for (int r = static_cast<int>(blockIdx.x); r < cnt; r += static_cast<int>(gridDim.x)) {
            uint8_t* slot = blk_b + (static_cast<size_t>(kb) * static_cast<size_t>(cnt) + static_cast<size_t>(r)) * 256ULL;
            const uint4 v0 = *reinterpret_cast<const uint4*>(slot + (col << 1));
            const uint4 v1 = *reinterpret_cast<const uint4*>(slot + (col << 1) + 16);
            float local_max = 0.0f;
            local_max = max_h2(local_max, v0.x);
            local_max = max_h2(local_max, v0.y);
            local_max = max_h2(local_max, v0.z);
            local_max = max_h2(local_max, v0.w);
            local_max = max_h2(local_max, v1.x);
            local_max = max_h2(local_max, v1.y);
            local_max = max_h2(local_max, v1.z);
            local_max = max_h2(local_max, v1.w);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
            }
            if (lane == 0) s_red[warp] = local_max;
            __syncthreads();
            if (tid == 0) {
                float mx = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
                uint8_t* row0 = blk_b + static_cast<size_t>(r) * 256ULL;
                *reinterpret_cast<float*>(row0 + 128) = mx * (1.0f / 127.0f);
                s_inv_scale = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            }
            __syncthreads();

            const float inv_s = s_inv_scale;
            int32_t local_sum = 0;
            const uint32_t p0 = quant_pack4(v0.x, v0.y, inv_s, local_sum);
            const uint32_t p1 = quant_pack4(v0.z, v0.w, inv_s, local_sum);
            const uint32_t p2 = quant_pack4(v1.x, v1.y, inv_s, local_sum);
            const uint32_t p3 = quant_pack4(v1.z, v1.w, inv_s, local_sum);
            *reinterpret_cast<uint4*>(slot + col) = make_uint4(p0, p1, p2, p3);

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
            }
            if (lane == 0) s_ired[warp] = local_sum;
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += s_ired[w];
                uint8_t* row0 = blk_b + static_cast<size_t>(r) * 256ULL;
                *reinterpret_cast<int32_t*>(row0 + 132) = sum;
            }
            if (r + static_cast<int>(gridDim.x) < cnt) __syncthreads();
        }
        __syncthreads();
    }
}

// Dynamic BM=32/64 W2-IU8 kernel for bucket(0) (1 <= cnt <= 64):
//   - 256 threads (8 Wave32 = 4 warp_m x 2 warp_n), 24 KiB LDS -> 5 CTAs/WGP.
//   - Dynamic n_m16 = (cnt + 15) >> 4 in {1, 2, 3, 4}: waves with warp_m >= n_m16
//     skip all A WMMA instructions and epilogue writes (cuts cnt<=16 by -75%, cnt<=32 by -50%!).
//   - Single-tile plan only: NEVER reads uniq_cnt[u+1] / uniq_base[u+1].
template <int K_BITS, bool FAST_F32_ATOMIC>
__device__ __forceinline__ void exl3_moe_w100_w2_iu8_bm32_64_body(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits,
    int filter_bits) {
    static_assert(K_BITS == 15 || K_BITS == 2, "W100 W2 IU8 BM=32/64 supports K_BITS 15 and 2");
    constexpr int FF = 4096;
    constexpr int L  = 768;
    constexpr int TILE_U32 = (K_BITS == 15) ? 12 : 16;
    constexpr int n_k64 = FF / 64; // 64
    constexpr int n_tiles_total = L >> 4; // 48

    const int n_uniq = *num_uniq;
    if (n_uniq <= 0) return;

    __shared__ W100Bm3264Smem smem;
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id  = tid >> 5;                      // 0..7
    const int lane_id  = tid & 31;                      // 0..31
    const int warp_m   = warp_id >> 1;                  // 0..3
    const int warp_n   = warp_id & 1;                   // 0..1
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int group_id = lane_id >> 2;                  // 0..7
    const int k_in8    = (lane_id & 3) * 2;
    const int nb       = static_cast<int>(blockIdx.x);  // 0..5
    const int bn       = nb << 7;
    if (bn >= L) return;

    const int nt_loc = warp_id; // 0..7 (1 wave per 16-col N tile)
    const int nt_base = bn >> 4;
    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * static_cast<size_t>(TILE_U32);
    const W100Plan15 pl15 = w100_make_plan15(lane_id);

    // A loader: 256 threads x 16 B = 4,096 B = exact 64x64 BK=64 tile in 1 pass.
    const int r_a   = tid >> 2;         // 0..63
    const int c16   = tid & 3;          // 0..3
    const int c_a   = c16 << 4;         // 0, 16, 32, 48
    const int a_swz = w100_swz_c16(r_a, c16);

    const int bn0 = nt_loc * 16 + group_id;
    const int bn1 = bn0 + 8;
    const bool even_lane = (lane_id & 1) == 0;
    const int b_off[4] = {
        w100_swz_c16(bn0, 0) + k_in8,
        w100_swz_c16(bn0, 1) + k_in8,
        w100_swz_c16(bn0, 2) + k_in8,
        w100_swz_c16(bn0, 3) + k_in8,
    };

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;
    const int a_ks_off[4] = {
        w100_swz_c16(l16, 0),
        w100_swz_c16(l16, 1),
        w100_swz_c16(l16, 2),
        w100_swz_c16(l16, 3),
    };
    const int col4 = lane_id << 2;

    for (int u_raw = static_cast<int>(blockIdx.y); u_raw < n_uniq; u_raw += static_cast<int>(gridDim.y)) {
        const int u = uniq_idx ? uniq_idx[u_raw] : u_raw;
        const int e = uniq_e[u];
        const int cnt0 = uniq_cnt[u];
        const int base0 = uniq_base[u];
        bool valid_tile = (e >= 0 && e < E && cnt0 > 0 && cnt0 <= 64);
        const uint16_t* trellis = nullptr;
        const half* svh = nullptr;
        if (valid_tile) {
            const uint8_t* ex_ptr = experts_dev + static_cast<size_t>(e) * expert_stride;
            if (filter_bits != 0) {
                const int32_t ex_bits = *reinterpret_cast<const int32_t*>(ex_ptr + off_w2_bits);
                if (ex_bits != filter_bits) valid_tile = false;
            }
            if (valid_tile) {
                trellis = *reinterpret_cast<const uint16_t* const*>(ex_ptr + off_w2_trellis);
                svh     = *reinterpret_cast<const half* const*>(ex_ptr + off_w2_svh);
                if (!trellis || (out_mode != 0 && !svh)) valid_tile = false;
            }
        }
        if (valid_tile) {
            const int n_m16 = (cnt0 + 15) >> 4; // 1 (<=16), 2 (<=32), 3 (<=48), 4 (<=64)
            const bool active_m_wave = (warp_m < n_m16);
            w100_i32x8_t wacc[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                wacc[ni] = w100_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }

            const uint32_t* tp_base = reinterpret_cast<const uint32_t*>(trellis) +
                                      static_cast<size_t>(nt_base + nt_loc) * static_cast<size_t>(TILE_U32);
            const uint8_t* q_base = a1_q_blk + static_cast<size_t>(base0) * (static_cast<size_t>(FF) * 2ULL);
            const size_t a_kb_stride = static_cast<size_t>(cnt0) * 256ULL;
            const bool v_a = (r_a < cnt0);
            const uint8_t* a_row0 = v_a ? (q_base + static_cast<size_t>(r_a) * 256ULL + c_a) : q_base;

            auto issue_a = [&](int kb_idx, uint4& a_pf) {
                const size_t kb = static_cast<size_t>(kb_idx >> 1);
                const size_t k_half = static_cast<size_t>(kb_idx & 1) << 6;
                a_pf = v_a
                    ? __ldg(reinterpret_cast<const uint4*>(a_row0 + kb * a_kb_stride + k_half))
                    : make_uint4(0u, 0u, 0u, 0u);
            };
            auto issue_b = [&](int kb_idx, uint32_t d0[4], uint32_t d1[4]) {
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const uint32_t* tp = tp_base + static_cast<size_t>(kb_idx * 4 + kt) * kt_stride_u32;
                    if constexpr (K_BITS == 15) {
                        d0[kt] = __ldg(tp + pl15.off0);
                        d1[kt] = __ldg(tp + pl15.off1);
                    } else {
                        const uint32_t w = static_cast<uint32_t>(lane_id >> 1);
                        const uint32_t w_prev = (w + 15u) & 15u;
                        d0[kt] = __ldg(tp + w);
                        d1[kt] = __ldg(tp + w_prev);
                    }
                }
            };
            auto store_ab = [&](int buf, const uint4& a_pf, const uint32_t d0[4], const uint32_t d1[4]) {
                *reinterpret_cast<uint4*>(&smem.gemm.A[buf][r_a][a_swz]) = a_pf;
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    uint16_t p0, p1, p2, p3;
                    if constexpr (K_BITS == 15) {
                        w100_decode_k15(d0[kt], d1[kt], pl15, p0, p1, p2, p3);
                    } else {
                        w100_decode_k2(d0[kt], d1[kt], lane_id, p0, p1, p2, p3);
                    }
                    const uint32_t u0 = static_cast<uint32_t>(p0);
                    const uint32_t u1 = static_cast<uint32_t>(p1);
                    const uint32_t u2 = static_cast<uint32_t>(p2);
                    const uint32_t u3 = static_cast<uint32_t>(p3);
                    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
                    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 1);
                    const uint32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, u2, 1);
                    const uint32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, u3, 1);
                    if (even_lane) {
                        const int bo = b_off[kt];
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo])     = u0 | (q0 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo])     = u1 | (q1 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn0][bo + 8]) = u2 | (q2 << 16);
                        *reinterpret_cast<uint32_t*>(&smem.gemm.B[buf][bn1][bo + 8]) = u3 | (q3 << 16);
                    }
                }
            };
            auto compute_tile = [&](int buf) {
                if (!active_m_wave) return;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int swz = a_ks_off[ks];
                    const w100_i8x16_t fa = *reinterpret_cast<const w100_i8x16_t*>(&smem.gemm.A[buf][ar0][swz]);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const w100_i8x16_t fb = *reinterpret_cast<const w100_i8x16_t*>(&smem.gemm.B[buf][br0 + ni * 16][swz]);
                        wacc[ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, fa, false, fb, wacc[ni], false);
                    }
                }
            };

            uint4 a_pf;
            uint32_t d0[4], d1[4];
            issue_b(0, d0, d1);
            issue_a(0, a_pf);
            store_ab(0, a_pf, d0, d1);
            w100_cta_lds_barrier();

            #pragma unroll 1
            for (int kb_idx = 0; kb_idx + 1 < n_k64; ++kb_idx) {
                const int cur = kb_idx & 1;
                const int nxt = cur ^ 1;
                issue_b(kb_idx + 1, d0, d1);
                issue_a(kb_idx + 1, a_pf);
                compute_tile(cur);
                store_ab(nxt, a_pf, d0, d1);
                w100_cta_lds_barrier();
            }
            compute_tile((n_k64 - 1) & 1);
            w100_cta_lds_barrier();

            float sw_sv0 = kW100Mul1SwU8;
            float sw_sv1 = kW100Mul1SwU8;
            float sw_sv2 = kW100Mul1SwU8;
            float sw_sv3 = kW100Mul1SwU8;
            if (out_mode != 0) {
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + bn + col4));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                sw_sv0 = kW100Mul1SwU8 * __low2float(s0);
                sw_sv1 = kW100Mul1SwU8 * __high2float(s0);
                sw_sv2 = kW100Mul1SwU8 * __low2float(s1);
                sw_sv3 = kW100Mul1SwU8 * __high2float(s1);
            }

            // 2-pass epilogue over 32x128 int32 tile (aliases gemm LDS -> 24 KiB total).
            #pragma unroll 1
            for (int ep_p = 0; ep_p < 2; ++ep_p) {
                const int row_base = ep_p * 32;
                if (row_base >= cnt0) break;
                const bool writer = (warp_m >= ep_p * 2) && (warp_m < (ep_p + 1) * 2) && active_m_wave;
                if (writer) {
                    const int wm_loc = warp_m - ep_p * 2;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int c = warp_n * 64 + ni * 16 + l16;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int r = wm_loc * 16 + w100_wmma_acc_row(i, hi);
                            smem.ep[r][c] = wacc[ni][i];
                        }
                    }
                }
                w100_cta_lds_barrier();

                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int r_loc = warp_id * 4 + rr;
                    const int r = row_base + r_loc;
                    if (r < cnt0) {
                        const int pair_w = uniq_pairs[u * tile_m + r];
                        const uint8_t* row0 = q_base + static_cast<size_t>(r) * 256ULL;
                        const float sx = __ldg(reinterpret_cast<const float*>(row0 + 128));
                        const int32_t rs = __ldg(reinterpret_cast<const int32_t*>(row0 + 132));
                        const int4 q = *reinterpret_cast<const int4*>(&smem.ep[r_loc][col4]);
                        const float rs_zw = static_cast<float>(rs) * kW100Mul1ZwU8;
                        float v0 = static_cast<float>(q.x) - rs_zw;
                        float v1 = static_cast<float>(q.y) - rs_zw;
                        float v2 = static_cast<float>(q.z) - rs_zw;
                        float v3 = static_cast<float>(q.w) - rs_zw;
                        if (out_mode == 0) {
                            const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                            *reinterpret_cast<float4*>(partials + dst_off) = make_float4(
                                v0 * (sx * kW100Mul1SwU8),
                                v1 * (sx * kW100Mul1SwU8),
                                v2 * (sx * kW100Mul1SwU8),
                                v3 * (sx * kW100Mul1SwU8));
                        } else {
                            w100_wht128_warp_f32(v0, v1, v2, v3, lane_id);
                            v0 *= sx * sw_sv0;
                            v1 *= sx * sw_sv1;
                            v2 *= sx * sw_sv2;
                            v3 *= sx * sw_sv3;
                            if (out_mode == 3) {
                                const float wt = __ldg(topk_w + pair_w);
                                float* y = partials + static_cast<size_t>(pair_w / K) * L + bn + col4;
                                w100_atomic_add_y<FAST_F32_ATOMIC>(y + 0, v0 * wt);
                                w100_atomic_add_y<FAST_F32_ATOMIC>(y + 1, v1 * wt);
                                w100_atomic_add_y<FAST_F32_ATOMIC>(y + 2, v2 * wt);
                                w100_atomic_add_y<FAST_F32_ATOMIC>(y + 3, v3 * wt);
                            } else {
                                const size_t dst_off = static_cast<size_t>(pair_w) * L + bn + col4;
                                const half2 o[2] = {__floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3)};
                                const uint64_t ov = __builtin_bit_cast(uint64_t, o);
                                uint64_t* dst = reinterpret_cast<uint64_t*>(reinterpret_cast<half*>(partials) + dst_off);
                                if (out_mode == 2) {
                                    __asm__ volatile("" ::: "memory");
                                    __builtin_nontemporal_store(ov, dst);
                                    __asm__ volatile("" ::: "memory");
                                } else {
                                    *dst = ov;
                                }
                            }
                        }
                    }
                }
                if (ep_p == 0 && cnt0 > 32) w100_cta_lds_barrier();
            }
        }
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) w100_cta_lds_barrier();
    }
}

template <bool FAST_F32_ATOMIC>
__global__ __launch_bounds__(256, 4)
void exl3_moe_w100_w2_iu8_bm32_64_k15_kernel(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits,
    int filter_bits) {
    exl3_moe_w100_w2_iu8_bm32_64_body<15, FAST_F32_ATOMIC>(
        a1_q_blk, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
}

template <bool FAST_F32_ATOMIC>
__global__ __launch_bounds__(256, 4)
void exl3_moe_w100_w2_iu8_bm32_64_k2_kernel(
    const uint8_t* __restrict__ a1_q_blk,
    const int32_t* __restrict__ num_uniq,
    const int32_t* __restrict__ uniq_idx,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ uniq_cnt,
    const int32_t* __restrict__ uniq_base,
    const int32_t* __restrict__ uniq_pairs,
    int tile_m,
    const uint8_t* __restrict__ experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    float* __restrict__ partials,
    int E,
    int out_mode,
    const float* __restrict__ topk_w,
    int K,
    size_t off_w2_bits,
    int filter_bits) {
    exl3_moe_w100_w2_iu8_bm32_64_body<2, FAST_F32_ATOMIC>(
        a1_q_blk, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs,
        tile_m, experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
        partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
}

// Tier-2 Opt-In Prefill WSS-MoE Tail Pruning kernel (1 thread per token).
// Strictly skips [0..sink_guard) and [total_prompt_tokens - query_tail_guard .. total_prompt_tokens).
__global__ __launch_bounds__(256)
void nemochonk_w100_pwss_prefill_prune_kernel(
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    const half* __restrict__ wss_phi_row,
    int base_abs_pos,
    int total_prompt_tokens,
    int M,
    int num_experts,
    int top_k,
    int k_pf,
    int sink_guard,
    int query_tail_guard) {
    const int m = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const int abs_pos = base_abs_pos + m;
    if (abs_pos < sink_guard || abs_pos >= total_prompt_tokens - query_tail_guard) return;
    if (top_k <= 0 || top_k > 16 || k_pf <= 0) return;

    int32_t* row_ids = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
    float*   row_w   = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(top_k);

    int32_t ids[16];
    float   ws[16];
    float   scores[16];
    bool    kept[16];
    int valid_cnt = 0;
    float sum_orig = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        kept[j] = false;
        scores[j] = -1.0f;
        ids[j] = -1;
        ws[j] = 0.0f;
    }
    for (int j = 0; j < top_k; ++j) {
        const int32_t eid = row_ids[j];
        const float w = row_w[j];
        ids[j] = eid;
        ws[j] = w;
        if (eid >= 0 && eid < num_experts) {
            const float phi = wss_phi_row ? __half2float(__ldg(wss_phi_row + eid)) : 1.0f;
            // [W101-Audit P1-6] Bail out unpruned if any weight/phi/score is non-finite.
            if (!isfinite(w) || !isfinite(phi)) return;
            const float sc = fabsf(w) * phi;
            if (!isfinite(sc)) return;
            scores[j] = sc;
            sum_orig += w;
            ++valid_cnt;
        }
    }
    if (valid_cnt <= k_pf || !isfinite(sum_orig)) return;

    int picked = 0;
    for (int pick = 0; pick < k_pf; ++pick) {
        int best_j = -1;
        float best_s = -1.0f;
        int32_t best_e = 0x7FFFFFFF;
        for (int j = 0; j < top_k; ++j) {
            if (kept[j] || scores[j] < 0.0f) continue;
            const int32_t eid = ids[j];
            if (scores[j] > best_s || (scores[j] == best_s && eid < best_e)) {
                best_s = scores[j];
                best_e = eid;
                best_j = j;
            }
        }
        if (best_j < 0) break;
        kept[best_j] = true;
        ++picked;
    }
    if (picked < k_pf) return;

    float sum_kept = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        if (kept[j]) {
            sum_kept += ws[j];
        } else {
            row_ids[j] = -1;
            row_w[j] = 0.0f;
        }
    }
    if (sum_kept > 0.0f) {
        const float inv = sum_orig / sum_kept;
        for (int j = 0; j < top_k; ++j) {
            if (kept[j]) row_w[j] = ws[j] * inv;
        }
    }
}

#endif // W100_HAS_GFX11_WMMA

} // namespace

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP)

bool exl3_moe_w100_w2_iu8_bm32_64_eligible(
    int FF, int L, int E, int grid_u, int w2_mode, int out_mode,
    bool has_topk_w, int K, size_t off_w2_bits) noexcept {
#if W100_HAS_GFX11_WMMA
    return nemochonk::prefill_w100::w100_w2_iu8_b0_shape_eligible(
        true, FF, L, E, grid_u, w2_mode, out_mode, has_topk_w, K,
        off_w2_bits != 0u, /*k_grid2_eq_1=*/true, /*nblock_outer=*/false);
#else
    (void)FF; (void)L; (void)E; (void)grid_u; (void)w2_mode;
    (void)out_mode; (void)has_topk_w; (void)K; (void)off_w2_bits;
    return false;
#endif
}

bool launch_exl3_moe_w100_w2_iu8_bm32_64(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int w2_mode,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int out_mode,
    const float* topk_w,
    int K,
    bool fast_f32_atomic,
    cudaStream_t stream) {
#if W100_HAS_GFX11_WMMA
    if (!exl3_moe_w100_w2_iu8_bm32_64_eligible(
            FF, L, E, grid_u, w2_mode, out_mode, topk_w != nullptr, K, off_w2_bits)) {
        return false;
    }
    if (!a1_blk_inplace || !num_uniq || !uniq_e || !uniq_cnt || !uniq_base || !uniq_pairs ||
        !experts_dev || !partials || tile_m <= 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a1_blk_inplace) & 15u) != 0u) return false;

    const dim3 q_grid(32, static_cast<unsigned>(grid_u));
    exl3_moe_w100_w2_iu8_b0_quant_kernel<<<q_grid, 256, 0, stream>>>(
        a1_blk_inplace, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, E);
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    const dim3 g_grid(static_cast<unsigned>(L >> 7), static_cast<unsigned>(grid_u));
    const uint8_t* a1_q = reinterpret_cast<const uint8_t*>(a1_blk_inplace);
    const bool fast_at = (out_mode == 3) && fast_f32_atomic;

    auto launch_k15 = [&](int filter_bits) {
        if (fast_at) {
            exl3_moe_w100_w2_iu8_bm32_64_k15_kernel<true><<<g_grid, 256, 0, stream>>>(
                a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
        } else {
            exl3_moe_w100_w2_iu8_bm32_64_k15_kernel<false><<<g_grid, 256, 0, stream>>>(
                a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
        }
    };
    auto launch_k2 = [&](int filter_bits) {
        if (fast_at) {
            exl3_moe_w100_w2_iu8_bm32_64_k2_kernel<true><<<g_grid, 256, 0, stream>>>(
                a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
        } else {
            exl3_moe_w100_w2_iu8_bm32_64_k2_kernel<false><<<g_grid, 256, 0, stream>>>(
                a1_q, num_uniq, uniq_idx, uniq_e, uniq_cnt, uniq_base, uniq_pairs, tile_m,
                experts_dev, expert_stride, off_w2_trellis, off_w2_svh,
                partials, E, out_mode, topk_w, K, off_w2_bits, filter_bits);
        }
    };

    if (w2_mode == 15) {
        launch_k15(0);
    } else if (w2_mode == 2) {
        launch_k2(0);
    } else {
        launch_k15(15);
        if (cudaPeekAtLastError() != cudaSuccess) return false;
        launch_k2(2);
    }
    return cudaPeekAtLastError() == cudaSuccess;
#else
    (void)a1_blk_inplace; (void)num_uniq; (void)uniq_idx; (void)uniq_e;
    (void)uniq_cnt; (void)uniq_base; (void)uniq_pairs; (void)tile_m;
    (void)experts_dev; (void)expert_stride; (void)off_w2_trellis; (void)off_w2_svh;
    (void)off_w2_bits; (void)w2_mode; (void)partials; (void)FF; (void)L; (void)E;
    (void)grid_u; (void)out_mode; (void)topk_w; (void)K; (void)fast_f32_atomic; (void)stream;
    return false;
#endif
}

bool launch_w100_pwss_prefill_prune(
    int32_t* topk_ids,
    float* topk_weights,
    const half* wss_phi_row,
    int base_abs_pos,
    int total_prompt_tokens,
    int M,
    int num_experts,
    int top_k,
    int k_pf,
    int sink_guard,
    int query_tail_guard,
    cudaStream_t stream) {
#if W100_HAS_GFX11_WMMA
    if (!topk_ids || !topk_weights || M <= 0 || num_experts <= 0 || top_k <= 0 || top_k > 16) {
        return false;
    }
    const int eff_k = nemochonk::prefill_w100::resolve_pwss_k_pf(k_pf, top_k);
    if (eff_k <= 0 || total_prompt_tokens <= sink_guard + query_tail_guard) {
        return false;
    }
    const int s_guard = (sink_guard > 0) ? sink_guard : 0;
    const int t_guard = (query_tail_guard > 0) ? query_tail_guard : 0;
    if (base_abs_pos + M <= s_guard || base_abs_pos >= total_prompt_tokens - t_guard) {
        return false; // Entire slice is pinned; 0 launches!
    }
    const unsigned blocks = static_cast<unsigned>((M + 255) / 256);
    nemochonk_w100_pwss_prefill_prune_kernel<<<blocks, 256, 0, stream>>>(
        topk_ids, topk_weights, wss_phi_row,
        base_abs_pos, total_prompt_tokens, M, num_experts, top_k,
        eff_k, s_guard, t_guard);
    return cudaPeekAtLastError() == cudaSuccess;
#else
    (void)topk_ids; (void)topk_weights; (void)wss_phi_row;
    (void)base_abs_pos; (void)total_prompt_tokens; (void)M;
    (void)num_experts; (void)top_k; (void)k_pf; (void)sink_guard;
    (void)query_tail_guard; (void)stream;
    return false;
#endif
}

#endif

} // namespace hf
