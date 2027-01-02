// ============================================================================
// Wave-100 Patch 03 (W100-P1): Dedicated B=4 M_tot=8..16 Two-Bucket Hybrid MoE TU
//
// Bucket A (1 <= cnt <= 6, ~96.4% of experts):
//   - w100_cold_w1_pipe_2n_kernel: 4-deep raw_buffer_load_b32 FIFO, W96 slc+dlc
//     scale coloring, aliased 9,216 B s_x epilogue (vs legacy 16,384 B).
//   - w100_cold_w2_splitk_2n_kernel: split dynamic LDS (4 KiB for cnt<=2 -> 16w/S,
//     12 KiB for 3..6), DEEP15=true, W96 slc+dlc scale coloring, T-A13 cnt==1 safe.
//
// Bucket B (7 <= cnt <= 16, hot Zipf experts, 0 splits):
//   - w100_moe_hot16_iu8_wmma_kernel<STAGE, BITS_MODE, NT>:
//     RDNA3 16x16x16 v_wmma_i32_16x16x16_iu8 (signed A x unsigned EXL3 u8_w),
//     <= 4,096 B LDS (W1: 2,240 B, W2: 4,096 B union), 0 VOPD, 0 spills, 0 s_swappc.
//
// Compiled with -mllvm -amdgpu-enable-vopd=0 -Xoffload-linker --lto-partitions=16.
// ============================================================================

#include "nemochonk_w100_b4_hybrid_moe.cuh"
#include "nemochonk_moe_pool_internal.cuh"
#include "nemochonk_w140_b_w100_fused_w2.hpp"   // Wave-140-B: fused cold-W2 lanes (default OFF)
#include "nemochonk_w142_d_w100_moe_fusion.hpp"   // Wave-142-D: hot16+cold launch collapse (default OFF)
#include "nemochonk_w143_b_persistent_mega_moe.hpp"   // Wave-143-B: persistent single-kernel mega-MoE (default OFF)

// Wave-143-B: the pure persistent-kernel planner must mirror the device contract exactly.
static_assert(hf::nemochonk::w143b::kColdMaxM == hf::nemochonk::w100_moe::kW100ColdMaxM, "W143-B cold gate");
static_assert(hf::nemochonk::w143b::kColdFastMaxM == hf::nemochonk::w100_moe::kW100ColdFastMaxM, "W143-B fast gate");
static_assert(hf::nemochonk::w143b::kHotMinM == hf::nemochonk::w100_moe::kW100HotMinM, "W143-B hot gate");
static_assert(hf::nemochonk::w143b::kHotMaxM == hf::nemochonk::w100_moe::kW100HotMaxM, "W143-B hot max");
static_assert(hf::nemochonk::w143b::kMaxHotGroups == hf::nemochonk::w100_moe::kW100MaxHotGroups, "W143-B hot groups");
static_assert(hf::nemochonk::w143b::kGrpMaxPairs == hf::nemochonk::w100_moe::kW100GrpMaxPairs, "W143-B pairs");
// The barrier lives in the dead tail of the per-nb d_done_counters slot: only word 0 is ever touched.
static_assert(hf::nemochonk::w143b::kDoneCounterStride == hf::nemochonk::EXL3_W2_DONE_STRIDE,
              "W143-B barrier placement must match EXL3_W2_DONE_STRIDE");
static_assert(!hf::nemochonk::w143b::barrier_collides_with_live(1), "W143-B barrier slot dead @ n_nb=1");
static_assert(!hf::nemochonk::w143b::barrier_collides_with_live(6), "W143-B barrier slot dead @ n_nb=6");

// Wave-142-D: the pure planner header must mirror the device contract exactly.
static_assert(hf::nemochonk::w142d::kColdMaxM == hf::nemochonk::w100_moe::kW100ColdMaxM, "W142-D cold gate");
static_assert(hf::nemochonk::w142d::kColdFastMaxM == hf::nemochonk::w100_moe::kW100ColdFastMaxM, "W142-D fast gate");
static_assert(hf::nemochonk::w142d::kHotMinM == hf::nemochonk::w100_moe::kW100HotMinM, "W142-D hot gate");
static_assert(hf::nemochonk::w142d::kHotMaxM == hf::nemochonk::w100_moe::kW100HotMaxM, "W142-D hot max");
static_assert(hf::nemochonk::w142d::kMaxHotGroups == hf::nemochonk::w100_moe::kW100MaxHotGroups, "W142-D hot groups");
static_assert(hf::nemochonk::w142d::kGrpMaxPairs == hf::nemochonk::w100_moe::kW100GrpMaxPairs, "W142-D pairs");

#include <algorithm>
#include <cstdint>

namespace hf::nemochonk::w100_moe {

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(__gfx1100__))

namespace {

static constexpr float kW100Exl3Mul1ZwU8F32 = 127.69219f;
static constexpr float kW100Exl3Mul1ScaleF32 = 4.0f * hf::EXL3_MUL1_KINV_F32;

template <bool HI>
__device__ __forceinline__ uint32_t w100_mul1_u8_val(uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(NEFON_HIP_WMMA_GFX11))
    uint32_t r, p;
    if constexpr (HI) {
        asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    } else {
        asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(s), "s"(0x83DC0000u));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(s), "s"(0xD12Du), "v"(r));
    }
    return __builtin_amdgcn_sad_u8(p, 0u, 2u) >> 2;
#else
    const uint32_t w = HI ? (s >> 16) : (s & 0xFFFFu);
    const uint32_t x = w * hf::EXL3_MUL1_CONST;
    return (((x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24)) + 2u) >> 2;
#endif
}

__device__ __forceinline__ void w100_wave_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
#endif
}

// Decode 8 EXL3 mul1 weights (K_BITS in {2, 15}) directly into uint8 [0..251]
// and scatter as 4 contiguous uint16_t K-pairs into s_w_u8[16][16] (1 wave, 256 B).
template <int K_BITS, bool NT>
__device__ __forceinline__ void w100_decode_tile_u8_to_lds(
    const uint32_t* __restrict__ trellis_u32,
    int n_tiles,
    int k_tile,
    int nt,
    int lane,
    uint8_t s_w_u8[16][16])
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const uint32_t* wp = trellis_u32 +
        (static_cast<size_t>(k_tile) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) *
        static_cast<size_t>(TILE_U32);

    uint32_t u_lo = 0u, u_hi = 0u, sh = 0u;
    if constexpr (K_BITS == 2) {
        const uint32_t lane_dw = static_cast<uint32_t>(lane & 15);
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t reg = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, lane_dw << 2, 0u, NT ? 6 : 0);
#else
        const uint32_t reg = nc_exl3_ld_weight_global<NT>(wp + lane_dw);
#endif
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        sh = (lane & 1) ? 0u : 16u;
#if defined(__HIP_DEVICE_COMPILE__)
        u_lo = __builtin_amdgcn_ds_bpermute(static_cast<int>(i_lo << 2), static_cast<int>(reg));
        u_hi = __builtin_amdgcn_ds_bpermute(static_cast<int>(i_hi << 2), static_cast<int>(reg));
#else
        u_lo = __shfl_sync(0xFFFFFFFFu, reg, i_lo);
        u_hi = __shfl_sync(0xFFFFFFFFu, reg, i_hi);
#endif
    } else {
        const uint32_t lane_dw = static_cast<uint32_t>(lane < 12 ? lane : 11);
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t reg = __builtin_amdgcn_raw_buffer_load_b32(wp_rsrc, lane_dw << 2, 0u, NT ? 6 : 0);
#else
        const uint32_t reg = nc_exl3_ld_weight_global<NT>(wp + lane_dw);
#endif
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t i_lo = p15 & 31u;
        const uint32_t i_hi = (p15 >> 5) & 31u;
        sh = (p15 >> 10) & 31u;
#if defined(__HIP_DEVICE_COMPILE__)
        u_lo = __builtin_amdgcn_ds_bpermute(static_cast<int>(i_lo << 2), static_cast<int>(reg));
        u_hi = __builtin_amdgcn_ds_bpermute(static_cast<int>(i_hi << 2), static_cast<int>(reg));
#else
        u_lo = __shfl_sync(0xFFFFFFFFu, reg, i_lo);
        u_hi = __shfl_sync(0xFFFFFFFFu, reg, i_hi);
#endif
    }

    const uint32_t val = __funnelshift_r(u_lo, u_hi, sh);
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (K_BITS == 2) {
        w0 = w100_mul1_u8_val<true>(val << 2);
        w1 = w100_mul1_u8_val<true>(val << 4);
        w2 = w100_mul1_u8_val<true>(val << 6);
        w3 = w100_mul1_u8_val<true>(val << 8);
        w4 = w100_mul1_u8_val<true>(val << 10);
        w5 = w100_mul1_u8_val<true>(val << 12);
        w6 = w100_mul1_u8_val<true>(val << 14);
        w7 = w100_mul1_u8_val<false>(val);
    } else {
        w0 = w100_mul1_u8_val<true>(val << 5);
        w1 = w100_mul1_u8_val<true>(val << 7);
        w2 = w100_mul1_u8_val<true>(val << 8);
        w3 = w100_mul1_u8_val<true>(val << 10);
        w4 = w100_mul1_u8_val<true>(val << 11);
        w5 = w100_mul1_u8_val<true>(val << 13);
        w6 = w100_mul1_u8_val<true>(val << 14);
        w7 = w100_mul1_u8_val<false>(val);
    }

    // Exact EXL3 trellis tile map:
    //   k0 = (lane & 3) * 2, n0 = lane >> 2
    //   (w0, w1) -> (n0, k0..k0+1),     (w2, w3) -> (n0, k0+8..k0+9)
    //   (w4, w5) -> (n0+8, k0..k0+1),   (w6, w7) -> (n0+8, k0+8..k0+9)
    const int k0 = (lane & 3) << 1;
    const int n0 = lane >> 2;
    *reinterpret_cast<uint16_t*>(&s_w_u8[n0][k0])         = static_cast<uint16_t>(w0 | (w1 << 8));
    *reinterpret_cast<uint16_t*>(&s_w_u8[n0][k0 + 8])     = static_cast<uint16_t>(w2 | (w3 << 8));
    *reinterpret_cast<uint16_t*>(&s_w_u8[n0 + 8][k0])     = static_cast<uint16_t>(w4 | (w5 << 8));
    *reinterpret_cast<uint16_t*>(&s_w_u8[n0 + 8][k0 + 8]) = static_cast<uint16_t>(w6 | (w7 << 8));
}

// W96-colored (slc+dlc aux=6) W2 fused reduce epilogue matching nc_exl3_w2_reduce_body.
__device__ __forceinline__ void w100_w2_reduce_body_slc(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    int nb, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int loc  = lane << 2;
    const int col  = (nb << 7) + loc;
    const int total_pairs = M * K;
    const size_t stride_kp = static_cast<size_t>(total_pairs) * static_cast<size_t>(L);
    const int active = min(8, K);

    for (int m = 0; m < M; ++m) {
        for (int slot = warp; slot < active; slot += 4) {
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            for (int ks = slot; ks < K; ks += 8) {
                const int pair = m * K + ks;
                const int e = topk_ids[pair];
                if (e < 0 || e >= E) continue;
                const Exl3MoeExpertDev& ex = experts[e];
                if (!ex.w2_trellis || !ex.w2_svh) continue;
                const float wt = topk_w[pair];

                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                const float* pp = partials + static_cast<size_t>(pair) * static_cast<size_t>(L) + col;
                if (k_grid == 4) {
                    const float4 f0 = nc_exl3_ld_coh_f32x4(pp + 0 * stride_kp);
                    const float4 f1 = nc_exl3_ld_coh_f32x4(pp + 1 * stride_kp);
                    const float4 f2 = nc_exl3_ld_coh_f32x4(pp + 2 * stride_kp);
                    const float4 f3 = nc_exl3_ld_coh_f32x4(pp + 3 * stride_kp);
                    v0 = (f0.x + f1.x) + (f2.x + f3.x);
                    v1 = (f0.y + f1.y) + (f2.y + f3.y);
                    v2 = (f0.z + f1.z) + (f2.z + f3.z);
                    v3 = (f0.w + f1.w) + (f2.w + f3.w);
                } else {
                    for (int kp = 0; kp < k_grid; ++kp) {
                        const float4 f = nc_exl3_ld_coh_f32x4(pp + static_cast<size_t>(kp) * stride_kp);
                        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
                    }
                }
                hf::wht128_warp_f32(v0, v1, v2, v3, lane);

                const uint2 sv = nc_exl3_ld_scale_u2<true>(ex.w2_svh, static_cast<uint32_t>(col));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                sum0 = fmaf(v0 * __low2float(s0),  wt, sum0);
                sum1 = fmaf(v1 * __high2float(s0), wt, sum1);
                sum2 = fmaf(v2 * __low2float(s1),  wt, sum2);
                sum3 = fmaf(v3 * __high2float(s1), wt, sum3);
            }
            *reinterpret_cast<float4*>(&s_acc[slot][loc]) = make_float4(sum0, sum1, sum2, sum3);
        }
        __syncthreads();

        if (warp == 0) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int w = 0; w < active; ++w) {
                const float4 f = *reinterpret_cast<const float4*>(&s_acc[w][loc]);
                t0 += f.x; t1 += f.y; t2 += f.z; t3 += f.w;
            }
            float* dst = y_out_f32 + static_cast<size_t>(m) * static_cast<size_t>(L) + col;
            if (add_to_y) {
                const float4 prev = *reinterpret_cast<const float4*>(dst);
                *reinterpret_cast<float4*>(dst) = make_float4(prev.x + t0, prev.y + t1, prev.z + t2, prev.w + t3);
            } else {
                *reinterpret_cast<float4*>(dst) = make_float4(t0, t1, t2, t3);
            }
        }
        if (m + 1 < M) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void w100_w2_fused_epilogue_sacc_n(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int n_arr, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    __syncthreads();
    int* const s_is_last = reinterpret_cast<int*>(&s_acc[0][0]);
    if (threadIdx.x == 0) {
        *s_is_last = (total_arrivals > 0 && n_arr > 0 && done_counters != nullptr)
            ? nc_exl3_splitk_arrive_last_n(
                  done_counters + static_cast<uint32_t>(nb) * static_cast<uint32_t>(EXL3_W2_DONE_STRIDE),
                  total_arrivals, n_arr)
            : 0;
    }
    nc_exl3_lds_sync();
    const int is_last = *s_is_last;
    __syncthreads();
    if (!is_last) return;
    nc_exl3_epilogue_acquire_fence();
    w100_w2_reduce_body_slc(
        s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
        nb, L, M, K, E, k_grid, add_to_y);
}

// ============================================================================
// Kernel 1: Two-bucket M=2..16 grouper (0 splits for cnt <= 16) + slc prerot
// Block 0: single-warp register-resident ballot grouper into W100TwoBucketPlanDev
// Blocks 1..: pre-rotate (pair, 128-col chunk) with W96 slc+dlc ex.w1_suh loads.
// ============================================================================
// Wave-143-B: the body takes the VIRTUAL work-block index `g` so the persistent mega-MoE kernel can
// re-stride the 1 + total_pairs * (L >> 7) grouper work items over its resident CTAs (32 active
// lanes, wave-scope barriers only). The __global__ wrapper below passes blockIdx.x, so the legacy
// kernel is instruction-identical (proven by the ELF census in the wave report).
__device__ __forceinline__ void w100_group_twobucket_and_prerot_kernel_body(
    const int32_t* __restrict__ topk_ids,
    W100TwoBucketPlanDev* __restrict__ plan,
    const float* __restrict__ x_f32,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ x_rot_pairs,
    int total_pairs,
    int L,
    int K,
    int E,
    int g)
{
    if (g == 0) {
        __shared__ int32_t s_ids[EXL3_GRP_MAX_PAIRS];
        __shared__ int32_t s_p_dst[EXL3_GRP_MAX_PAIRS];
        __shared__ int32_t s_u_map[EXL3_GRP_MAX_PAIRS];

        const int lane = threadIdx.x;
        const int safe_pairs = min(total_pairs, EXL3_GRP_MAX_PAIRS);
        for (int i = lane; i < safe_pairs; i += 32) {
            s_ids[i] = topk_ids[i];
            s_p_dst[i] = -1;
        }
        __syncwarp();

        // 9 register banks x 32 lanes = 288 >= 272 unique groups (max_group_m = 16, 0 overflow).
        int32_t my_e0 = -1, my_e1 = -1, my_e2 = -1, my_e3 = -1, my_e4 = -1;
        int32_t my_e5 = -1, my_e6 = -1, my_e7 = -1, my_e8 = -1;
        int32_t my_c0 = 0,  my_c1 = 0,  my_c2 = 0,  my_c3 = 0,  my_c4 = 0;
        int32_t my_c5 = 0,  my_c6 = 0,  my_c7 = 0,  my_c8 = 0;
        int num_u = 0;

        auto try_match = [&](int base_u, int32_t my_e, int32_t& my_c, int e, int p) -> int {
            const uint32_t m = nc_warp_ballot32(my_e == e && my_c < kW100HotMaxM);
            if (m == 0u) return -1;
            const int l = __ffs(static_cast<int>(m)) - 1;
            const int u = base_u + l;
            if (lane == l) {
                s_p_dst[p] = (u << 8) | my_c;
                ++my_c;
            }
            return u;
        };

        for (int p = 0; p < safe_pairs; ++p) {
            const int e = s_ids[p];
            if (e < 0 || e >= E) continue;

            int found_u = try_match(0, my_e0, my_c0, e, p);
            if (found_u < 0 && num_u > 32)  found_u = try_match(32,  my_e1, my_c1, e, p);
            if (found_u < 0 && num_u > 64)  found_u = try_match(64,  my_e2, my_c2, e, p);
            if (found_u < 0 && num_u > 96)  found_u = try_match(96,  my_e3, my_c3, e, p);
            if (found_u < 0 && num_u > 128) found_u = try_match(128, my_e4, my_c4, e, p);
            if (found_u < 0 && num_u > 160) found_u = try_match(160, my_e5, my_c5, e, p);
            if (found_u < 0 && num_u > 192) found_u = try_match(192, my_e6, my_c6, e, p);
            if (found_u < 0 && num_u > 224) found_u = try_match(224, my_e7, my_c7, e, p);
            if (found_u < 0 && num_u > 256) found_u = try_match(256, my_e8, my_c8, e, p);

            if (found_u < 0 && num_u < EXL3_GRP_MAX_PAIRS) {
                const int bank = num_u >> 5;
                const int l = num_u & 31;
                if (lane == l) {
                    if (bank == 0)      { my_e0 = e; my_c0 = 1; }
                    else if (bank == 1) { my_e1 = e; my_c1 = 1; }
                    else if (bank == 2) { my_e2 = e; my_c2 = 1; }
                    else if (bank == 3) { my_e3 = e; my_c3 = 1; }
                    else if (bank == 4) { my_e4 = e; my_c4 = 1; }
                    else if (bank == 5) { my_e5 = e; my_c5 = 1; }
                    else if (bank == 6) { my_e6 = e; my_c6 = 1; }
                    else if (bank == 7) { my_e7 = e; my_c7 = 1; }
                    else                { my_e8 = e; my_c8 = 1; }
                    s_p_dst[p] = (num_u << 8);
                }
                ++num_u;
            }
        }

        const uint32_t lower = (1u << lane) - 1u;
        int n_cold = 0, n_hot = 0;

        auto assign_bank = [&](int base_u, int32_t my_e, int32_t my_c) {
            const int u = base_u + lane;
            const bool valid = (u < num_u && my_c > 0);
            const bool is_hot = valid && (my_c >= kW100HotMinM);
            const bool is_cold = valid && !is_hot;
            const uint32_t mh = nc_warp_ballot32(is_hot);
            const uint32_t mc = nc_warp_ballot32(is_cold);
            if (is_hot) {
                const int hi = n_hot + __popc(mh & lower);
                if (hi < kW100MaxHotGroups) {
                    plan->hot_e[hi] = my_e;
                    plan->hot_cnt[hi] = my_c;
                    s_u_map[u] = 0x10000 | hi;
                }
            } else if (is_cold) {
                const int ci = n_cold + __popc(mc & lower);
                plan->cold_e[ci] = my_e;
                plan->cold_cnt[ci] = my_c;
                s_u_map[u] = ci;
            }
            n_hot += __popc(mh);
            n_cold += __popc(mc);
        };
        assign_bank(0,   my_e0, my_c0);
        if (num_u > 32)  assign_bank(32,  my_e1, my_c1);
        if (num_u > 64)  assign_bank(64,  my_e2, my_c2);
        if (num_u > 96)  assign_bank(96,  my_e3, my_c3);
        if (num_u > 128) assign_bank(128, my_e4, my_c4);
        if (num_u > 160) assign_bank(160, my_e5, my_c5);
        if (num_u > 192) assign_bank(192, my_e6, my_c6);
        if (num_u > 224) assign_bank(224, my_e7, my_c7);
        if (num_u > 256) assign_bank(256, my_e8, my_c8);
        __syncwarp();

        for (int p = lane; p < safe_pairs; p += 32) {
            const int32_t pd = s_p_dst[p];
            if (pd < 0) continue;
            const int raw_u = pd >> 8;
            const int pos = pd & 0xFF;
            const int32_t um = s_u_map[raw_u];
            const int dst = um & 0xFFFF;
            if (um & 0x10000) {
                plan->hot_pairs[dst][pos] = p;
            } else {
                plan->cold_pairs[dst][pos] = p;
            }
        }

        // Build cold_idx: cnt in {1,2} first (4 KiB LDS fast lane), then {6,5,4,3} descending.
        int n_idx = 0;
        int n_u12 = 0;
        for (int base = 0; base < n_cold; base += 32) {
            const int ci = base + lane;
            const bool v = (ci < n_cold) && (plan->cold_cnt[ci] <= kW100ColdFastMaxM);
            const uint32_t mv = nc_warp_ballot32(v);
            if (v) plan->cold_idx[n_idx + __popc(mv & lower)] = ci;
            n_idx += __popc(mv);
        }
        n_u12 = n_idx;
        for (int tc = kW100ColdMaxM; tc > kW100ColdFastMaxM; --tc) {
            for (int base = 0; base < n_cold; base += 32) {
                const int ci = base + lane;
                const bool v = (ci < n_cold) && (plan->cold_cnt[ci] == tc);
                const uint32_t mv = nc_warp_ballot32(v);
                if (v) plan->cold_idx[n_idx + __popc(mv & lower)] = ci;
                n_idx += __popc(mv);
            }
        }
        if (lane == 0) {
            plan->num_cold = n_cold;
            plan->num_hot = min(n_hot, kW100MaxHotGroups);
            plan->num_cold_u12 = n_u12;
        }
        return;
    }

    const int k_blks = L >> 7;
    const int idx = g - 1;
    const int pair = idx / k_blks;
    if (pair >= total_pairs) return;
    const int kb = idx - pair * k_blks;
    const int e = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh) return;

    const int lane = threadIdx.x;
    const int tok = pair / K;
    const int col = (kb << 7) + (lane << 2);
    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
    const uint2 sv = nc_exl3_ld_scale_u2<true>(ex.w1_suh, static_cast<uint32_t>(col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L) + col) = ov;
}

// Wave-143-B: legacy launch surface, unchanged semantics (blockIdx.x == the virtual index).
__global__ __launch_bounds__(32)
void w100_group_twobucket_and_prerot_kernel(
    const int32_t* __restrict__ topk_ids,
    W100TwoBucketPlanDev* __restrict__ plan,
    const float* __restrict__ x_f32,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ x_rot_pairs,
    int total_pairs,
    int L,
    int K,
    int E)
{
    w100_group_twobucket_and_prerot_kernel_body(topk_ids, plan, x_f32, experts, x_rot_pairs, total_pairs, L, K, E, static_cast<int>(blockIdx.x));
}


// ============================================================================
// Wave-130B Kernel 1b (NEFON_W130B_MOE_W100_PAR_GROUPER=1, E <= 1024, M <= 16):
//   Parallel 32-lane two-bucket grouper + identical slc prerot. Emits the BYTE-IDENTICAL
//   W100TwoBucketPlanDev as the legacy serial 9-bank ballot grouper above (first-seen group
//   order, p-ascending pair lists, identical cold_idx LPT order) while cutting block 0's
//   critical path from total_pairs x (1..9) serialized ballot rounds (~320 try_match for
//   M=12/K=10) to ceil(total_pairs/32) x (atomicMax claim + creator ballot + 32-step match).
//   Round r handles pairs p = r*32 + lane; all lanes of the same expert read the table word in
//   one wavefront load, unseen lanes atomicMax(kW130bClaimBase + 31 - lane) so the LOWEST lane (lowest p) is the
//   sole creator; creator lane order == first-seen order (legacy `try_match` semantics).
//   0 B extra VRAM, 0 extra launches, same downstream kernels, TVD = 0.
// ============================================================================
// Wave-143-B: the body takes the VIRTUAL work-block index `g` so the persistent mega-MoE kernel can
// re-stride the 1 + total_pairs * (L >> 7) grouper work items over its resident CTAs (32 active
// lanes, wave-scope barriers only). The __global__ wrapper below passes blockIdx.x, so the legacy
// kernel is instruction-identical (proven by the ELF census in the wave report).
__device__ __forceinline__ void w100_group_twobucket_and_prerot_pargroup_kernel_body(
    const int32_t* __restrict__ topk_ids,
    W100TwoBucketPlanDev* __restrict__ plan,
    const float* __restrict__ x_f32,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ x_rot_pairs,
    int total_pairs,
    int L,
    int K,
    int E,
    int g)
{
    if (g == 0) {
        __shared__ int32_t s_ids[EXL3_GRP_MAX_PAIRS];
        __shared__ int32_t s_p_dst[EXL3_GRP_MAX_PAIRS];
        __shared__ int32_t s_u_map[EXL3_GRP_MAX_PAIRS];
        __shared__ int32_t s_e[EXL3_GRP_MAX_PAIRS];
        __shared__ int32_t s_cnt[EXL3_GRP_MAX_PAIRS];
        __shared__ int32_t s_num_u;
        __shared__ int32_t s_e2u[kW130BMaxDirectE];

        const int lane = threadIdx.x;
        const uint32_t lower = (1u << lane) - 1u;
        const int safe_pairs = min(total_pairs, EXL3_GRP_MAX_PAIRS);
        for (int i = lane; i < safe_pairs; i += 32) {
            s_ids[i] = topk_ids[i];
            s_p_dst[i] = -1;
        }
        for (int i = lane; i < E; i += 32) s_e2u[i] = -1;   // only [0, E) is ever indexed (e validated < E)
        for (int i = lane; i < EXL3_GRP_MAX_PAIRS; i += 32) s_u_map[i] = -1;
        if (lane == 0) s_num_u = 0;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
#endif

        for (int base = 0; base < safe_pairs; base += 32) {
            const int p = base + lane;
            const bool valid = (p < safe_pairs);
            const int32_t e = valid ? s_ids[p] : -1;
            const bool ok = valid && (e >= 0) && (e < E);
            // Phase A: claim unseen experts; atomicMax(31 - lane) makes the lowest lane win deterministically.
            const bool unseen = ok && (s_e2u[e] < 0);
            if (unseen) atomicMax(&s_e2u[e], w130b_claim_code(lane));
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
#endif
            // Phase B: exactly one creator per new expert; creator lane order == first-seen group order.
            const bool creator = unseen && (s_e2u[e] == w130b_claim_code(lane));
            const uint32_t mc = nc_warp_ballot32(creator);
            const int u_base = s_num_u;
            if (creator) {
                const int u = u_base + __popc(mc & lower);
                s_e[u] = e;
                s_cnt[u] = 0;
                s_e2u[e] = u;
            }
            if (lane == 0) s_num_u = u_base + __popc(mc);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
#endif
            // Phase C: rank this lane among ok lanes sharing its group (32-step __shfl_sync lane match).
            const int u = ok ? s_e2u[e] : -1;
            uint32_t mm = 0u;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int ul = __shfl_sync(0xFFFFFFFFu, u, l);
                mm |= (ul == u) ? (1u << l) : 0u;
            }
            if (ok) {
                const int rank = __popc(mm & lower);
                s_p_dst[p] = (u << 8) | (s_cnt[u] + rank);
                if (rank == 0) s_cnt[u] += __popc(mm);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
#endif
        }
        const int num_u = s_num_u;

        // Hot/cold split in u order (== legacy assign_bank over register banks).
        int n_cold = 0, n_hot = 0;
        for (int base = 0; base < num_u; base += 32) {
            const int u = base + lane;
            const bool valid = (u < num_u);
            const int32_t my_e = valid ? s_e[u] : -1;
            const int32_t my_c = valid ? s_cnt[u] : 0;
            const bool is_hot = valid && (my_c >= kW100HotMinM);
            const bool is_cold = valid && !is_hot;
            const uint32_t mh = nc_warp_ballot32(is_hot);
            const uint32_t mc2 = nc_warp_ballot32(is_cold);
            if (is_hot) {
                const int hi = n_hot + __popc(mh & lower);
                if (hi < kW100MaxHotGroups) {
                    plan->hot_e[hi] = my_e;
                    plan->hot_cnt[hi] = my_c;
                    s_u_map[u] = 0x10000 | hi;
                }
            } else if (is_cold) {
                const int ci = n_cold + __popc(mc2 & lower);
                plan->cold_e[ci] = my_e;
                plan->cold_cnt[ci] = my_c;
                s_u_map[u] = ci;
            }
            n_hot += __popc(mh);
            n_cold += __popc(mc2);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
#endif

        // Pair scatter (verbatim legacy; um < 0 only for the unreachable > 64 hot-group overflow).
        for (int p = lane; p < safe_pairs; p += 32) {
            const int32_t pd = s_p_dst[p];
            if (pd < 0) continue;
            const int raw_u = pd >> 8;
            const int pos = pd & 0xFF;
            const int32_t um = s_u_map[raw_u];
            if (um < 0) continue;
            const int dst = um & 0xFFFF;
            if (um & 0x10000) {
                plan->hot_pairs[dst][pos] = p;
            } else {
                plan->cold_pairs[dst][pos] = p;
            }
        }
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_wave_barrier();
#endif

        // Build cold_idx: cnt in {1,2} first (4 KiB LDS fast lane), then {6,5,4,3} descending (verbatim legacy).
        int n_idx = 0;
        int n_u12 = 0;
        for (int base = 0; base < n_cold; base += 32) {
            const int ci = base + lane;
            const bool v = (ci < n_cold) && (plan->cold_cnt[ci] <= kW100ColdFastMaxM);
            const uint32_t mv = nc_warp_ballot32(v);
            if (v) plan->cold_idx[n_idx + __popc(mv & lower)] = ci;
            n_idx += __popc(mv);
        }
        n_u12 = n_idx;
        for (int tc = kW100ColdMaxM; tc > kW100ColdFastMaxM; --tc) {
            for (int base = 0; base < n_cold; base += 32) {
                const int ci = base + lane;
                const bool v = (ci < n_cold) && (plan->cold_cnt[ci] == tc);
                const uint32_t mv = nc_warp_ballot32(v);
                if (v) plan->cold_idx[n_idx + __popc(mv & lower)] = ci;
                n_idx += __popc(mv);
            }
        }
        if (lane == 0) {
            plan->num_cold = n_cold;
            plan->num_hot = min(n_hot, kW100MaxHotGroups);
            plan->num_cold_u12 = n_u12;
        }
        return;
    }

    // Blocks 1..: pre-rotate (pair, 128-col chunk) with W96 slc+dlc ex.w1_suh loads (verbatim legacy).
    const int k_blks = L >> 7;
    const int idx = g - 1;
    const int pair = idx / k_blks;
    if (pair >= total_pairs) return;
    const int kb = idx - pair * k_blks;
    const int e = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh) return;

    const int lane = threadIdx.x;
    const int tok = pair / K;
    const int col = (kb << 7) + (lane << 2);
    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
    const uint2 sv = nc_exl3_ld_scale_u2<true>(ex.w1_suh, static_cast<uint32_t>(col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L) + col) = ov;
}

// Wave-143-B: legacy launch surface, unchanged semantics (blockIdx.x == the virtual index).
__global__ __launch_bounds__(32)
void w100_group_twobucket_and_prerot_pargroup_kernel(
    const int32_t* __restrict__ topk_ids,
    W100TwoBucketPlanDev* __restrict__ plan,
    const float* __restrict__ x_f32,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ x_rot_pairs,
    int total_pairs,
    int L,
    int K,
    int E)
{
    w100_group_twobucket_and_prerot_pargroup_kernel_body(topk_ids, plan, x_f32, experts, x_rot_pairs, total_pairs, L, K, E, static_cast<int>(blockIdx.x));
}
// ============================================================================
// Kernel 2 (Bucket A W1): 1 <= cnt <= 6 pipelined 2n W1 with W96 slc+dlc scales
// and aliased 9,216 B s_x epilogue (vs legacy 16,384 B).
// ============================================================================
template <int BITS_MODE, bool NT, bool BIAS_FREE>
__global__ __launch_bounds__(128, 3)
void w100_cold_w1_pipe_2n_kernel(
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    const half* __restrict__ x_rot_pairs,
    half* __restrict__ a1_rot,
    int L, int FF, int E,
    float clamp_scale)
{
    extern __shared__ half s_x[]; // [6 * L] = 9,216 B at L=768, aliased as float s_out[6][128] = 3,072 B
    __shared__ float s_xsum[kW100ColdMaxM];

    const int n_u = plan->num_cold;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tiles = FF >> 4;
    const int total_kt = L >> 4;
    const int total_tiles = n_u * n_nb;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int u_raw = tile / n_nb;
        const int nb = tile - u_raw * n_nb;
        const int u = plan->cold_idx[u_raw];
        const int e = plan->cold_e[u];
        const int cnt = plan->cold_cnt[u];
        if (e < 0 || e >= E || cnt <= 0 || cnt > kW100ColdMaxM) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt0 = (nb << 3) + (warp << 1);
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));
        const int32_t* u_pairs = plan->cold_pairs[u];

        const int k_blks = L >> 7;
        const int total_blks = cnt * k_blks;
        const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs);
        uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
        const int row_u2 = L >> 2;
        for (int idx = warp; idx < total_blks; idx += 4) {
            const int m = idx / k_blks;
            const int kb = idx - m * k_blks;
            const int col_u2 = (kb << 5) + lane;
            dst_u2[m * row_u2 + col_u2] = __ldg(
                src_u2 + static_cast<size_t>(u_pairs[m]) * static_cast<size_t>(row_u2) + col_u2);
        }
        nc_exl3_lds_sync();

        const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
        const int x_stride_u32 = L >> 1;

        float acc0_0[kW100ColdMaxM], acc1_0[kW100ColdMaxM], acc0_1[kW100ColdMaxM], acc1_1[kW100ColdMaxM];
#pragma unroll
        for (int m = 0; m < kW100ColdMaxM; ++m) {
            acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
            acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
        }

        auto run_bits = [&]<int B>() {
            constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
            if (cnt == 1) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 1, NT, BF, false>(
                    trellis_u32, s_x_u32, 1, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else if (cnt == 2) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 2, NT, BF, false>(
                    trellis_u32, s_x_u32, 2, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else if (cnt == 3) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 3, NT, BF, false>(
                    trellis_u32, s_x_u32, 3, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else if (cnt == 4) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 4, NT, BF, false>(
                    trellis_u32, s_x_u32, 4, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else {
                w85_exl3_splitk_tile_loop_2n_pipe<B, kW100ColdMaxM, NT, BF, false>(
                    trellis_u32, s_x_u32, cnt, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            }
        };
        if constexpr (BITS_MODE == 2)       run_bits.template operator()<2>();
        else if constexpr (BITS_MODE == 15) run_bits.template operator()<15>();
        else {
            if (ex.w1_bits == 2)       run_bits.template operator()<2>();
            else if (ex.w1_bits == 15) run_bits.template operator()<15>();
        }

        if constexpr (BIAS_FREE) {
            for (int m = warp; m < cnt; m += 4) {
                const float xs = nc_exl3_sum_x_u32_f16<true>(s_x_u32 + m * x_stride_u32, x_stride_u32, lane);
                if (lane == 0) s_xsum[m] = xs;
            }
        }
        nc_exl3_lds_sync();

        auto* s_out = reinterpret_cast<float (*)[128]>(s_x);
#pragma unroll
        for (int m = 0; m < kW100ColdMaxM; ++m) {
            if (m < cnt) {
                acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1); acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1); acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1); acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1); acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                if ((lane & 3) == 0) {
                    const int r = (warp << 5) + (lane >> 2);
                    s_out[m][r]      = acc0_0[m];
                    s_out[m][r + 8]  = acc1_0[m];
                    s_out[m][r + 16] = acc0_1[m];
                    s_out[m][r + 24] = acc1_1[m];
                }
            }
        }
        nc_exl3_lds_sync();

        for (int m = warp; m < cnt; m += 4) {
            const int loc = lane << 2;
            const int col = (nb << 7) + loc;
            const float4 f = *reinterpret_cast<const float4*>(&s_out[m][loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
            if constexpr (BIAS_FREE) {
                nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, s_xsum[m], lane);
            }
            const uint2 sv = nc_exl3_ld_scale_u2<true>(ex.w1_svh, static_cast<uint32_t>(col));
            const uint2 du = nc_exl3_ld_scale_u2<true>(ex.w2_suh, static_cast<uint32_t>(col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

            float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
            float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
            float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
            float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
            hf::wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            const half2 o0 = __floats2half2_rn(d0, d1);
            const half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(u_pairs[m]) * static_cast<size_t>(FF) + col) = ov;
        }
        if (tile + static_cast<int>(gridDim.x) < total_tiles) {
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 3 (Bucket A W2): Split dynamic LDS (MAX_C=2 -> 4 KiB 16w/S, MAX_C=6 -> 12 KiB),
// DEEP15=true, W96 slc+dlc scale coloring, T-A13 safe cnt==1 (BIAS_FREE=false).
// ============================================================================
template <int BITS_MODE, bool NT, int MAX_C, bool BIAS_FREE>
__global__ __launch_bounds__(128, (MAX_C <= 2) ? 16 : 8)
void w100_cold_w2_splitk_2n_kernel(
    const half* __restrict__ a1_rot,
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out,
    const float* __restrict__ topk_w_out,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int M_out, int K_out, bool add_to_y,
    int slice_mode) // 0 = [0, num_cold_u12), 1 = [num_cold_u12, num_cold)
{
    static_assert(MAX_C == 2 || MAX_C == 6, "w100 cold W2 supports MAX_C in {2, 6}");
    extern __shared__ uint4 s_w2_smem_u4[];

    const int n_all = plan->num_cold + plan->num_hot;
    const int total_arr_fused = n_all * k_grid;
    const int slice_begin = (slice_mode == 0) ? 0 : plan->num_cold_u12;
    const int my_n = (slice_mode == 0)
        ? plan->num_cold_u12
        : max(0, plan->num_cold - plan->num_cold_u12);

    if (my_n <= 0) {
        if (slice_mode == 0 && !add_to_y && total_arr_fused <= 0 && blockIdx.y == 0) {
            const int col = (blockIdx.x << 7) + threadIdx.x;
            if (col < L) {
                for (int m = 0; m < M_out; ++m) {
                    y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                }
            }
        }
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = blockIdx.x;
    const int nt0 = (nb << 3) + (warp << 1);
    const int n_tiles = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int total_uk = my_n * k_grid;
    const int step_uk = static_cast<int>(gridDim.y);

    int my_arr = 0;
    for (int uk = static_cast<int>(blockIdx.y); uk < total_uk; uk += step_uk) {
        ++my_arr;
        const int kp = uk % k_grid;
        const int u_raw = slice_begin + (uk / k_grid);
        const int u = plan->cold_idx[u_raw];
        const int e = plan->cold_e[u];
        const int cnt = plan->cold_cnt[u];
        const int k_start = kp * kt_per;
        const int k_end = min(total_kt, k_start + kt_per);
        const bool valid_exp = (e >= 0 && e < E && cnt > 0 && cnt <= MAX_C && experts[e].w2_trellis != nullptr);

        if (valid_exp && k_start < k_end) {
            const Exl3MoeExpertDev& ex = experts[e];
            const int32_t* pids = plan->cold_pairs[u];
            const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
            uint32_t* s_a1_u32 = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
            const int slice_u32 = (k_end - k_start) << 3;

            nc_exl3_stage_a1_lds_tuned(s_a1_u32, a1_u32, pids, cnt, FF >> 1, k_start << 3, slice_u32);
            const uint32_t* trellis_u32 = (nt0 + 1 < n_tiles)
                ? nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis))
                : nullptr;
            uint32_t pre0 = 0u, pre1 = 0u;
            if (trellis_u32 != nullptr) {
                const int n_kt_p = k_end - k_start;
                if (BITS_MODE == 2 || ex.w2_bits == 2) {
                    constexpr size_t T2 = static_cast<size_t>(hf::exl3_tile_u32(2));
                    nc_exl3_prefetch2_pair_2n<2, NT>(
                        trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T2,
                        static_cast<size_t>(n_tiles) * T2, n_kt_p, lane, pre0, pre1);
                } else {
                    constexpr size_t T15 = static_cast<size_t>(hf::exl3_tile_u32(15));
                    nc_exl3_prefetch2_pair_2n<15, NT>(
                        trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T15,
                        static_cast<size_t>(n_tiles) * T15, n_kt_p, lane, pre0, pre1);
                }
            }
            nc_exl3_lds_sync();

            if (nt0 + 1 < n_tiles) {
                float acc0_0[MAX_C], acc1_0[MAX_C], acc0_1[MAX_C], acc1_1[MAX_C];
#pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
                    acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
                }

                auto run_b = [&]<int B>() {
                    constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
                    if (cnt == 1) {
                        nc_exl3_splitk_tile_loop_2n_tuned<B, 1, NT, true, false, true, 2>(
                            trellis_u32, s_a1_u32, pids, 1, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                    } else if (cnt == 2) {
                        nc_exl3_splitk_tile_loop_2n_tuned<B, 2, NT, true, BF, true, 2>(
                            trellis_u32, s_a1_u32, pids, 2, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                    } else if constexpr (MAX_C > 2) {
                        if (cnt == 3) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 3, NT, true, BF, true, 2>(
                                trellis_u32, s_a1_u32, pids, 3, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        } else if (cnt == 4) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 4, NT, true, BF, true, 2>(
                                trellis_u32, s_a1_u32, pids, 4, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        } else {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, MAX_C, NT, true, BF, true, 2>(
                                trellis_u32, s_a1_u32, pids, cnt, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        }
                    }
                };
                if constexpr (BITS_MODE == 2)       run_b.template operator()<2>();
                else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
                else {
                    if (ex.w2_bits == 2)       run_b.template operator()<2>();
                    else if (ex.w2_bits == 15) run_b.template operator()<15>();
                }

#pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    if (m < cnt) {
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1);
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                        const int32_t pid_m = pids[m];
                        if constexpr (BIAS_FREE) {
                            if (cnt > 1) {
                                const float xsum_m = nc_exl3_sum_x_u32_f16<true>(s_a1_u32 + m * slice_u32, slice_u32, lane);
                                acc0_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc0_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_1[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_1[m] * hf::EXL3_MUL1_KINV_F32);
                            }
                        }
                        if ((lane & 3) == 0) {
                            const int r = lane >> 2;
                            float* dst = partials +
                                (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                                static_cast<size_t>(L) + (nt0 << 4);
                            dst[r]      = acc0_0[m];
                            dst[r + 8]  = acc1_0[m];
                            dst[r + 16] = acc0_1[m];
                            dst[r + 24] = acc1_1[m];
                        }
                    }
                }
            }
        } else if (valid_exp && nt0 + 1 < n_tiles && (lane & 3) == 0) {
            // [W101-Audit P0-1] Zero empty tail split-K partials so w100_w2_reduce_body_slc
            // never sums stale/uninitialized memory when k_start >= k_end.
            const int r = lane >> 2;
            for (int m = 0; m < cnt; ++m) {
                const int32_t pid_m = plan->cold_pairs[u][m];
                float* dst = partials +
                    (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                    static_cast<size_t>(L) + (nt0 << 4);
                dst[r]      = 0.0f;
                dst[r + 8]  = 0.0f;
                dst[r + 16] = 0.0f;
                dst[r + 24] = 0.0f;
            }
        }
        if (uk + step_uk < total_uk) {
            __syncthreads();
        }
    }

    if (my_arr > 0) {
        auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
        w100_w2_fused_epilogue_sacc_n(
            s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, nb, total_arr_fused, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
    }
}

// ============================================================================
// Wave-140-B (NEFON_B4_W100_FUSED_W2_LANES=1): FUSED Bucket-A W2 cold lanes.
// Launches 4a (fast: cnt<=2, MAX_C=2, slice_mode=0) + 4b (warm: cnt 3..6, MAX_C=6, slice_mode=1)
// in ONE partitioned-grid kernel: blockIdx.y < fast_ctas -> fast body (y_idx = blockIdx.y,
// step_uk = fast_ctas), blockIdx.y >= fast_ctas -> warm body (y_idx = blockIdx.y - fast_ctas,
// step_uk = warm_ctas). Each body is the VERBATIM w100_cold_w2_splitk_2n_kernel loop with
// blockIdx.y -> y_idx and gridDim.y -> step_uk, so every work item (kp, u_raw) is computed by the
// identical device functions with identical arguments => byte-identical d_partials, and the
// d_done_counters arrival protocol (ACQ_REL fetch_add + device acquire fence) is unchanged =>
// byte-identical fused last-CTA reduce. -1 launch per MoE layer, 0 B extra VRAM.
// AMDGCN gives every CTA of a launch the SAME group segment, so the fused launch reserves
// max(fast_lds, warm_lds) = 12,288 B dynamic LDS for all CTAs (see w140_b report for occupancy).
// ============================================================================
template <int BITS_MODE, bool NT, int MAX_C, bool BIAS_FREE>
__device__ __forceinline__ void w140b_cold_w2_lane_body(
    uint4* __restrict__ s_w2_smem_u4,
    const half* __restrict__ a1_rot,
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out,
    const float* __restrict__ topk_w_out,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int M_out, int K_out, bool add_to_y,
    int slice_mode, int y_idx, int step_uk)
{
    static_assert(MAX_C == 2 || MAX_C == 6, "w140b fused cold W2 supports MAX_C in {2, 6}");

    const int n_all = plan->num_cold + plan->num_hot;
    const int total_arr_fused = n_all * k_grid;
    const int slice_begin = (slice_mode == 0) ? 0 : plan->num_cold_u12;
    const int my_n = (slice_mode == 0)
        ? plan->num_cold_u12
        : max(0, plan->num_cold - plan->num_cold_u12);

    if (my_n <= 0) {
        if (slice_mode == 0 && !add_to_y && total_arr_fused <= 0 && y_idx == 0) {
            const int col = (blockIdx.x << 7) + threadIdx.x;
            if (col < L) {
                for (int m = 0; m < M_out; ++m) {
                    y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                }
            }
        }
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = blockIdx.x;
    const int nt0 = (nb << 3) + (warp << 1);
    const int n_tiles = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per = (total_kt + k_grid - 1) / k_grid;
    const int total_uk = my_n * k_grid;

    int my_arr = 0;
    for (int uk = y_idx; uk < total_uk; uk += step_uk) {
        ++my_arr;
        const int kp = uk % k_grid;
        const int u_raw = slice_begin + (uk / k_grid);
        const int u = plan->cold_idx[u_raw];
        const int e = plan->cold_e[u];
        const int cnt = plan->cold_cnt[u];
        const int k_start = kp * kt_per;
        const int k_end = min(total_kt, k_start + kt_per);
        const bool valid_exp = (e >= 0 && e < E && cnt > 0 && cnt <= MAX_C && experts[e].w2_trellis != nullptr);

        if (valid_exp && k_start < k_end) {
            const Exl3MoeExpertDev& ex = experts[e];
            const int32_t* pids = plan->cold_pairs[u];
            const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
            uint32_t* s_a1_u32 = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
            const int slice_u32 = (k_end - k_start) << 3;

            nc_exl3_stage_a1_lds_tuned(s_a1_u32, a1_u32, pids, cnt, FF >> 1, k_start << 3, slice_u32);
            const uint32_t* trellis_u32 = (nt0 + 1 < n_tiles)
                ? nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis))
                : nullptr;
            uint32_t pre0 = 0u, pre1 = 0u;
            if (trellis_u32 != nullptr) {
                const int n_kt_p = k_end - k_start;
                if (BITS_MODE == 2 || ex.w2_bits == 2) {
                    constexpr size_t T2 = static_cast<size_t>(hf::exl3_tile_u32(2));
                    nc_exl3_prefetch2_pair_2n<2, NT>(
                        trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T2,
                        static_cast<size_t>(n_tiles) * T2, n_kt_p, lane, pre0, pre1);
                } else {
                    constexpr size_t T15 = static_cast<size_t>(hf::exl3_tile_u32(15));
                    nc_exl3_prefetch2_pair_2n<15, NT>(
                        trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * T15,
                        static_cast<size_t>(n_tiles) * T15, n_kt_p, lane, pre0, pre1);
                }
            }
            nc_exl3_lds_sync();

            if (nt0 + 1 < n_tiles) {
                float acc0_0[MAX_C], acc1_0[MAX_C], acc0_1[MAX_C], acc1_1[MAX_C];
#pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
                    acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
                }

                auto run_b = [&]<int B>() {
                    constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
                    if (cnt == 1) {
                        nc_exl3_splitk_tile_loop_2n_tuned<B, 1, NT, true, false, true, 2>(
                            trellis_u32, s_a1_u32, pids, 1, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                    } else if (cnt == 2) {
                        nc_exl3_splitk_tile_loop_2n_tuned<B, 2, NT, true, BF, true, 2>(
                            trellis_u32, s_a1_u32, pids, 2, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                    } else if constexpr (MAX_C > 2) {
                        if (cnt == 3) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 3, NT, true, BF, true, 2>(
                                trellis_u32, s_a1_u32, pids, 3, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        } else if (cnt == 4) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 4, NT, true, BF, true, 2>(
                                trellis_u32, s_a1_u32, pids, 4, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        } else {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, MAX_C, NT, true, BF, true, 2>(
                                trellis_u32, s_a1_u32, pids, cnt, FF, n_tiles, nt0, k_start, k_end, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, slice_u32, pre0, pre1);
                        }
                    }
                };
                if constexpr (BITS_MODE == 2)       run_b.template operator()<2>();
                else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
                else {
                    if (ex.w2_bits == 2)       run_b.template operator()<2>();
                    else if (ex.w2_bits == 15) run_b.template operator()<15>();
                }

#pragma unroll
                for (int m = 0; m < MAX_C; ++m) {
                    if (m < cnt) {
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1);
                        acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1);
                        acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1);
                        acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1);
                        acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                        const int32_t pid_m = pids[m];
                        if constexpr (BIAS_FREE) {
                            if (cnt > 1) {
                                const float xsum_m = nc_exl3_sum_x_u32_f16<true>(s_a1_u32 + m * slice_u32, slice_u32, lane);
                                acc0_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_0[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_0[m] * hf::EXL3_MUL1_KINV_F32);
                                acc0_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc0_1[m] * hf::EXL3_MUL1_KINV_F32);
                                acc1_1[m] = fmaf(xsum_m, hf::EXL3_MUL1_KBIAS_F32, acc1_1[m] * hf::EXL3_MUL1_KINV_F32);
                            }
                        }
                        if ((lane & 3) == 0) {
                            const int r = lane >> 2;
                            float* dst = partials +
                                (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                                static_cast<size_t>(L) + (nt0 << 4);
                            dst[r]      = acc0_0[m];
                            dst[r + 8]  = acc1_0[m];
                            dst[r + 16] = acc0_1[m];
                            dst[r + 24] = acc1_1[m];
                        }
                    }
                }
            }
        } else if (valid_exp && nt0 + 1 < n_tiles && (lane & 3) == 0) {
            // [W101-Audit P0-1] Zero empty tail split-K partials (verbatim legacy).
            const int r = lane >> 2;
            for (int m = 0; m < cnt; ++m) {
                const int32_t pid_m = plan->cold_pairs[u][m];
                float* dst = partials +
                    (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                    static_cast<size_t>(L) + (nt0 << 4);
                dst[r]      = 0.0f;
                dst[r + 8]  = 0.0f;
                dst[r + 16] = 0.0f;
                dst[r + 24] = 0.0f;
            }
        }
        if (uk + step_uk < total_uk) {
            __syncthreads();
        }
    }

    if (my_arr > 0) {
        auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
        w100_w2_fused_epilogue_sacc_n(
            s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, nb, total_arr_fused, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
    }
}

template <int BITS_MODE, bool NT, bool BIAS_FREE>
__global__ __launch_bounds__(128, 8)
void w140b_cold_w2_fused_fast_warm_kernel(
    const half* __restrict__ a1_rot,
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out,
    const float* __restrict__ topk_w_out,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int M_out, int K_out, bool add_to_y,
    int fast_ctas, int warm_ctas)
{
    extern __shared__ uint4 s_w2_smem_u4[];
    const int by = static_cast<int>(blockIdx.y);
    if (by < fast_ctas) {
        w140b_cold_w2_lane_body<BITS_MODE, NT, 2, BIAS_FREE>(
            s_w2_smem_u4, a1_rot, plan, experts, partials, FF, L, total_pairs, E, k_grid,
            topk_ids_out, topk_w_out, y_out_f32, done_counters, M_out, K_out, add_to_y,
            /*slice_mode=*/0, /*y_idx=*/by, /*step_uk=*/fast_ctas);
    } else {
        w140b_cold_w2_lane_body<BITS_MODE, NT, 6, BIAS_FREE>(
            s_w2_smem_u4, a1_rot, plan, experts, partials, FF, L, total_pairs, E, k_grid,
            topk_ids_out, topk_w_out, y_out_f32, done_counters, M_out, K_out, add_to_y,
            /*slice_mode=*/1, /*y_idx=*/by - fast_ctas, /*step_uk=*/warm_ctas);
    }
}

// ============================================================================
// Kernel 4 (Bucket B: 7 <= cnt <= 16): Hot-Expert IU8 V_WMMA (<= 4 KiB LDS!)
//   STAGE == 1: W1 fused -> WHT-128 -> w1_svh -> ClampedReLU2 -> w2_suh -> WHT-128 -> a1_rot
//               Static LDS = 2,240 B (2.19 KiB <= 4 KiB!)
//   STAGE == 2: W2 split-K -> partials + fused last-CTA W96-colored reduce
//               Static LDS = 4,096 B (4.00 KiB <= 4 KiB via union!)
// ============================================================================
template <int STAGE, int BITS_MODE, bool NT>
__global__ __launch_bounds__(128, 4)
void w100_moe_hot16_iu8_wmma_kernel(
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    const half* __restrict__ act_in,     // STAGE==1: x_rot_pairs [tp, L], STAGE==2: a1_rot [tp, FF]
    half* __restrict__ a1_rot_out,       // STAGE==1 only
    float* __restrict__ partials,        // STAGE==2 only
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    float clamp_scale,
    const int32_t* __restrict__ topk_ids_out,
    const float* __restrict__ topk_w_out,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int M_out, int K_out, bool add_to_y)
{
    static_assert(STAGE == 1 || STAGE == 2, "STAGE must be 1 (W1) or 2 (W2)");
    struct ComputeSmem {
        alignas(16) int8_t  s_a_i8[kW100HotMaxM][64];     // 1,024 B
        alignas(16) uint8_t s_w_u8[4][16][16];            // 1,024 B
        float   s_a_sc[kW100HotMaxM];                     //    64 B
        int32_t s_a_sum[kW100HotMaxM];                    //    64 B
        int32_t s_pids[kW100HotMaxM];                     //    64 B
    };
    static_assert(sizeof(ComputeSmem) == 2240u, "Hot16 ComputeSmem must be 2,240 B");

    __shared__ union {
        ComputeSmem comp;
        alignas(16) float s_epi[4][128];                  // 2,048 B (STAGE==1)
        alignas(16) float s_acc[STAGE == 2 ? 8 : 1][128]; // 4,096 B (STAGE==2)
    } smem;

    const int num_hot = plan->num_hot;
    if (num_hot <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row16 = lane & 15;
    const int hi = lane >> 4;
    const int nb = blockIdx.x;
    const int nt0 = (nb << 3) + (warp << 1);
    const int nt1 = nt0 + 1;
    const int n_tiles = N_DIM >> 4;
    const int total_kt = K_DIM >> 4;
    const int k_grid_eff = (STAGE == 1) ? 1 : max(1, k_grid);
    const int kt_per = (STAGE == 1) ? total_kt : (((total_kt + k_grid_eff - 1) / k_grid_eff + 3) & ~3);
    const int total_uk = num_hot * k_grid_eff;

    int my_arr = 0;
    for (int uk = static_cast<int>(blockIdx.y); uk < total_uk; uk += static_cast<int>(gridDim.y)) {
        const int kp = (STAGE == 1) ? 0 : (uk % k_grid_eff);
        const int h = (STAGE == 1) ? uk : (uk / k_grid_eff);
        ++my_arr;

        const int e = plan->hot_e[h];
        const int cnt = plan->hot_cnt[h];
        const int k_start = kp * kt_per;
        const int k_end = min(total_kt, k_start + kt_per);
        if (e < 0 || e >= E || cnt <= 0 || cnt > kW100HotMaxM) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        const uint16_t* trellis_ptr = (STAGE == 1) ? ex.w1_trellis : ex.w2_trellis;
        const int ex_bits = (STAGE == 1) ? ex.w1_bits : ex.w2_bits;
        if (!trellis_ptr) continue;
        if (k_start >= k_end) {
            // [W101-Audit P0-1] Zero empty tail split-K partials before my_arr arrival.
            if constexpr (STAGE == 2) {
                for (int m = hi; m < cnt; m += 2) {
                    const int pid_m = plan->hot_pairs[h][m];
                    float* dst = partials +
                        (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                        static_cast<size_t>(N_DIM) + (nt0 << 4);
                    dst[row16] = 0.0f;
                    dst[16 + row16] = 0.0f;
                }
            }
            continue;
        }
        if constexpr (STAGE == 1) {
            if (!ex.w1_svh || !ex.w2_suh) continue;
        }

        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(trellis_ptr));
        if (threadIdx.x < cnt) {
            smem.comp.s_pids[threadIdx.x] = plan->hot_pairs[h][threadIdx.x];
        }
        __syncthreads();

        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        const int kb_start = k_start >> 2;
        const int kb_end = (k_end + 3) >> 2;

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int k_base_elem = kb << 6;
            const int valid_k_elems = max(0, min(K_DIM - k_base_elem, 64));

            // Cooperatively quantize up to 16 rows x 64 FP16 activations -> signed INT8 + (scale, sum_i8).
            for (int m = warp; m < cnt; m += 4) {
                const int pid = smem.comp.s_pids[m];
                const half* xrow = act_in + static_cast<size_t>(pid) * static_cast<size_t>(K_DIM) + k_base_elem;
                const int idx0 = lane << 1;
                float f0 = (idx0 < valid_k_elems) ? __half2float(__ldg(xrow + idx0)) : 0.0f;
                float f1 = (idx0 + 1 < valid_k_elems) ? __half2float(__ldg(xrow + idx0 + 1)) : 0.0f;
                float ma = fmaxf(fabsf(f0), fabsf(f1));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, off));
                }
                const float sc = (ma > 0.0f) ? (ma * (1.0f / 127.0f)) : 0.0f;
                const float inv_sc = (ma > 0.0f) ? (127.0f / ma) : 0.0f;
                int q0 = (idx0 < valid_k_elems) ? static_cast<int>(rintf(f0 * inv_sc)) : 0;
                int q1 = (idx0 + 1 < valid_k_elems) ? static_cast<int>(rintf(f1 * inv_sc)) : 0;
                q0 = max(-127, min(127, q0));
                q1 = max(-127, min(127, q1));
                smem.comp.s_a_i8[m][idx0] = static_cast<int8_t>(q0);
                smem.comp.s_a_i8[m][idx0 + 1] = static_cast<int8_t>(q1);
                int s = q0 + q1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
                }
                if (lane == 0) {
                    smem.comp.s_a_sc[m] = sc;
                    smem.comp.s_a_sum[m] = s;
                }
            }
            nc_exl3_lds_sync();

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(NEFON_HIP_WMMA_GFX11))
            using v4i = int __attribute__((ext_vector_type(4)));
            using v8i = int __attribute__((ext_vector_type(8)));
            v8i iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8i iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};

            const int kt_chunk_start = max(k_start, kb << 2);
            const int kt_chunk_end = min(k_end, (kb + 1) << 2);
            for (int k_tile = kt_chunk_start; k_tile < kt_chunk_end; ++k_tile) {
                const int sub = k_tile - (kb << 2);
                v4i fa = {0, 0, 0, 0};
                if (row16 < cnt) {
                    const int4 av = *reinterpret_cast<const int4*>(&smem.comp.s_a_i8[row16][sub << 4]);
                    fa = {av.x, av.y, av.z, av.w};
                }

                // N-tile 0
                if constexpr (BITS_MODE == 2) {
                    w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                } else if constexpr (BITS_MODE == 15) {
                    w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                } else {
                    if (ex_bits == 2) {
                        w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                    } else {
                        w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                    }
                }
                w100_wave_lds_barrier();
                const uint4 b0 = *reinterpret_cast<const uint4*>(&smem.comp.s_w_u8[warp][row16][0]);
                v4i fb0 = {static_cast<int>(b0.x), static_cast<int>(b0.y), static_cast<int>(b0.z), static_cast<int>(b0.w)};
                iacc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, false, fb0, iacc0, false);

                // N-tile 1
                w100_wave_lds_barrier();
                if constexpr (BITS_MODE == 2) {
                    w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                } else if constexpr (BITS_MODE == 15) {
                    w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                } else {
                    if (ex_bits == 2) {
                        w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                    } else {
                        w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                    }
                }
                w100_wave_lds_barrier();
                const uint4 b1 = *reinterpret_cast<const uint4*>(&smem.comp.s_w_u8[warp][row16][0]);
                v4i fb1 = {static_cast<int>(b1.x), static_cast<int>(b1.y), static_cast<int>(b1.z), static_cast<int>(b1.w)};
                iacc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, false, fb1, iacc1, false);
                // [W101-Audit P1-1] Intra-wave LDS WAR barrier before next k_tile overwrites s_w_u8[warp].
                if (k_tile + 1 < kt_chunk_end) w100_wave_lds_barrier();
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = (i << 1) + hi;
                if (m < cnt) {
                    const float c_sc = smem.comp.s_a_sc[m] * kW100Exl3Mul1ScaleF32;
                    const float z_corr = kW100Exl3Mul1ZwU8F32 * static_cast<float>(smem.comp.s_a_sum[m]);
                    acc0[i] = fmaf(c_sc, static_cast<float>(iacc0[i]) - z_corr, acc0[i]);
                    acc1[i] = fmaf(c_sc, static_cast<float>(iacc1[i]) - z_corr, acc1[i]);
                }
            }
#endif
            if (kb + 1 < kb_end) {
                __syncthreads();
            }
        }

        if constexpr (STAGE == 1) {
            // Snapshot s_pids into register before s_epi aliases ComputeSmem.
            const int pid_copy = (lane < cnt) ? smem.comp.s_pids[lane] : -1;
            __syncthreads();

            for (int rb = 0; rb < cnt; rb += 4) {
                const int rm_end = min(cnt, rb + 4);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = (i << 1) + hi;
                    if (m >= rb && m < rm_end) {
                        smem.s_epi[m - rb][(warp << 5) + row16] = acc0[i];
                        smem.s_epi[m - rb][(warp << 5) + 16 + row16] = acc1[i];
                    }
                }
                nc_exl3_lds_sync();

                const int rm = rb + warp;
                if (rm < rm_end) {
                    const int pid_rm = __shfl_sync(0xFFFFFFFFu, pid_copy, rm);
                    const int loc = lane << 2;
                    const int col = (nb << 7) + loc;
                    const float4 f = *reinterpret_cast<const float4*>(&smem.s_epi[warp][loc]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

                    const uint2 sv = nc_exl3_ld_scale_u2<true>(ex.w1_svh, static_cast<uint32_t>(col));
                    const uint2 du = nc_exl3_ld_scale_u2<true>(ex.w2_suh, static_cast<uint32_t>(col));
                    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
                    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

                    float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
                    float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
                    float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
                    float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
                    hf::wht128_warp_f32(d0, d1, d2, d3, lane);

                    uint2 ov;
                    const half2 o0 = __floats2half2_rn(d0, d1);
                    const half2 o1 = __floats2half2_rn(d2, d3);
                    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                    *reinterpret_cast<uint2*>(a1_rot_out + static_cast<size_t>(pid_rm) * static_cast<size_t>(N_DIM) + col) = ov;
                }
                if (rb + 4 < cnt) {
                    __syncthreads();
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = (i << 1) + hi;
                if (m < cnt) {
                    const int pid_m = smem.comp.s_pids[m];
                    float* dst = partials +
                        (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                        static_cast<size_t>(N_DIM) + (nt0 << 4);
                    dst[row16] = acc0[i];
                    dst[16 + row16] = acc1[i];
                }
            }
        }
        if (uk + static_cast<int>(gridDim.y) < total_uk) {
            __syncthreads();
        }
    }

    if constexpr (STAGE == 2) {
        if (my_arr > 0) {
            const int total_arr_fused = (plan->num_cold + num_hot) * k_grid_eff;
            w100_w2_fused_epilogue_sacc_n(
                smem.s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr_fused, my_arr, N_DIM, M_out, K_out, E, k_grid_eff, add_to_y);
        }
    }
}

// Wave-130B opt-in switches (both default "0" => bit-identical 7330681 dispatch).
bool w130b_skip_dead_buckets() noexcept {
    static const bool v = nc_exl3_env_bool_default0("NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS");
    return v;
}
bool w130b_parallel_grouper() noexcept {
    static const bool v = nc_exl3_env_bool_default0("NEFON_W130B_MOE_W100_PAR_GROUPER");
    return v;
}
// Wave-140-B opt-in (default "0" => bit-identical ac22eaa dispatch: launches 4a + 4b unchanged).
bool w140b_fused_w2_lanes() noexcept {
    static const bool v = nc_exl3_env_bool_default0("NEFON_B4_W100_FUSED_W2_LANES");
    return v;
}
// Wave-142-D opt-in (default "0" => bit-identical 5c32991 dispatch: launches 2..5 unchanged).
bool w142d_fused_hot_cold() noexcept {
    static const bool v = nc_exl3_env_bool_default0("NEFON_B4_W100_FUSED_HOT_COLD");
    return v;
}
// Wave-143-B opt-in (default "0" => bit-identical dispatch of the flags above: no persistent kernel).
bool w143b_persistent_mega_moe() noexcept {
    static const bool v = nc_exl3_env_bool_default0("NEFON_B4_W100_PERSISTENT_MEGA_MOE");
    return v;
}

// ============================================================================
// Wave-142-D (NEFON_B4_W100_FUSED_HOT_COLD=1): hot16 + cold launch/barrier collapse.
//
// The two device bodies below are VERBATIM copies of the kernels above with only the grid indices
// lifted into parameters (tile_begin/tile_step for the cold W1 pipe, nb/y_idx/step_y for the hot16
// IU8 V_WMMA body). The legacy kernels themselves are untouched, so the flag-OFF dispatch stays
// ELF-identical to 5c32991. Identical work items + identical instruction sequences => 0-ULP.
// See nefon/include/nemochonk_w142_d_w100_moe_fusion.hpp for the planner and the parity model.
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(__gfx1100__))

namespace w142d_detail {

// Private copy of the Hot16 scratch layout (the legacy kernel keeps its own local struct).
struct W142dComputeSmem {
    alignas(16) int8_t  s_a_i8[kW100HotMaxM][64];     // 1,024 B
    alignas(16) uint8_t s_w_u8[4][16][16];            // 1,024 B
    float   s_a_sc[kW100HotMaxM];                     //    64 B
    int32_t s_a_sum[kW100HotMaxM];                    //    64 B
    int32_t s_pids[kW100HotMaxM];                     //    64 B
};
static_assert(sizeof(W142dComputeSmem) == 2240u, "W142-D Hot16 ComputeSmem must be 2,240 B");

template <int STAGE>
union W142dHot16Smem {
    W142dComputeSmem comp;
    alignas(16) float s_epi[4][128];                  // 2,048 B (STAGE==1)
    alignas(16) float s_acc[STAGE == 2 ? 8 : 1][128]; // 4,096 B (STAGE==2)
};

} // namespace w142d_detail

// Exact static (group segment) LDS the fused kernels allocate, i.e. what the planner must add to the
// dynamic slab when it checks the 64 KiB per-CTA budget. Cold W1 also keeps its `s_xsum[6]` array.
inline constexpr size_t kW142dHot16W1StaticLds =
    sizeof(w142d_detail::W142dHot16Smem<1>) + sizeof(float) * static_cast<size_t>(kW100ColdMaxM);
inline constexpr size_t kW142dHot16W2StaticLds = sizeof(w142d_detail::W142dHot16Smem<2>);

// ---------------------------------------------------------------------------
// PILLAR A: cold W1 (1 <= cnt <= 6) || hot16 W1 (7 <= cnt <= 16) in ONE 1-D grid.
//   blockIdx.x <  cold_ctas            -> verbatim cold W1 body, tile0 = blockIdx.x, step = cold_ctas
//   blockIdx.x >= cold_ctas            -> verbatim hot16 STAGE=1 body, nb = j % hot_nb, y = j / hot_nb
// Dynamic LDS = the legacy cold W1 slab (9,216 B @ L=768); the hot lane's 2,240 B static union is
// allocated on top of it. Both lanes only store a1_rot[pair][*] for DISJOINT pair sets.
// ---------------------------------------------------------------------------
template <int BITS_MODE, bool NT, bool BIAS_FREE>
__device__ __forceinline__
void w142d_cold_w1_pipe_body(
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    const half* __restrict__ x_rot_pairs,
    half* __restrict__ a1_rot,
    int L, int FF, int E,
    float clamp_scale,
    int tile_begin, int tile_step)
{
    extern __shared__ half s_x[]; // [6 * L] = 9,216 B at L=768, aliased as float s_out[6][128] = 3,072 B
    __shared__ float s_xsum[kW100ColdMaxM];

    const int n_u = plan->num_cold;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tiles = FF >> 4;
    const int total_kt = L >> 4;
    const int total_tiles = n_u * n_nb;

    for (int tile = tile_begin; tile < total_tiles; tile += tile_step) {
        const int u_raw = tile / n_nb;
        const int nb = tile - u_raw * n_nb;
        const int u = plan->cold_idx[u_raw];
        const int e = plan->cold_e[u];
        const int cnt = plan->cold_cnt[u];
        if (e < 0 || e >= E || cnt <= 0 || cnt > kW100ColdMaxM) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt0 = (nb << 3) + (warp << 1);
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));
        const int32_t* u_pairs = plan->cold_pairs[u];

        const int k_blks = L >> 7;
        const int total_blks = cnt * k_blks;
        const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs);
        uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
        const int row_u2 = L >> 2;
        for (int idx = warp; idx < total_blks; idx += 4) {
            const int m = idx / k_blks;
            const int kb = idx - m * k_blks;
            const int col_u2 = (kb << 5) + lane;
            dst_u2[m * row_u2 + col_u2] = __ldg(
                src_u2 + static_cast<size_t>(u_pairs[m]) * static_cast<size_t>(row_u2) + col_u2);
        }
        nc_exl3_lds_sync();

        const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
        const int x_stride_u32 = L >> 1;

        float acc0_0[kW100ColdMaxM], acc1_0[kW100ColdMaxM], acc0_1[kW100ColdMaxM], acc1_1[kW100ColdMaxM];
#pragma unroll
        for (int m = 0; m < kW100ColdMaxM; ++m) {
            acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
            acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
        }

        auto run_bits = [&]<int B>() {
            constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
            if (cnt == 1) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 1, NT, BF, false>(
                    trellis_u32, s_x_u32, 1, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else if (cnt == 2) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 2, NT, BF, false>(
                    trellis_u32, s_x_u32, 2, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else if (cnt == 3) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 3, NT, BF, false>(
                    trellis_u32, s_x_u32, 3, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else if (cnt == 4) {
                w85_exl3_splitk_tile_loop_2n_pipe<B, 4, NT, BF, false>(
                    trellis_u32, s_x_u32, 4, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            } else {
                w85_exl3_splitk_tile_loop_2n_pipe<B, kW100ColdMaxM, NT, BF, false>(
                    trellis_u32, s_x_u32, cnt, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
            }
        };
        if constexpr (BITS_MODE == 2)       run_bits.template operator()<2>();
        else if constexpr (BITS_MODE == 15) run_bits.template operator()<15>();
        else {
            if (ex.w1_bits == 2)       run_bits.template operator()<2>();
            else if (ex.w1_bits == 15) run_bits.template operator()<15>();
        }

        if constexpr (BIAS_FREE) {
            for (int m = warp; m < cnt; m += 4) {
                const float xs = nc_exl3_sum_x_u32_f16<true>(s_x_u32 + m * x_stride_u32, x_stride_u32, lane);
                if (lane == 0) s_xsum[m] = xs;
            }
        }
        nc_exl3_lds_sync();

        auto* s_out = reinterpret_cast<float (*)[128]>(s_x);
#pragma unroll
        for (int m = 0; m < kW100ColdMaxM; ++m) {
            if (m < cnt) {
                acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1); acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1); acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1); acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1); acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                if ((lane & 3) == 0) {
                    const int r = (warp << 5) + (lane >> 2);
                    s_out[m][r]      = acc0_0[m];
                    s_out[m][r + 8]  = acc1_0[m];
                    s_out[m][r + 16] = acc0_1[m];
                    s_out[m][r + 24] = acc1_1[m];
                }
            }
        }
        nc_exl3_lds_sync();

        for (int m = warp; m < cnt; m += 4) {
            const int loc = lane << 2;
            const int col = (nb << 7) + loc;
            const float4 f = *reinterpret_cast<const float4*>(&s_out[m][loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
            if constexpr (BIAS_FREE) {
                nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, s_xsum[m], lane);
            }
            const uint2 sv = nc_exl3_ld_scale_u2<true>(ex.w1_svh, static_cast<uint32_t>(col));
            const uint2 du = nc_exl3_ld_scale_u2<true>(ex.w2_suh, static_cast<uint32_t>(col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

            float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
            float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
            float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
            float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
            hf::wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            const half2 o0 = __floats2half2_rn(d0, d1);
            const half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(u_pairs[m]) * static_cast<size_t>(FF) + col) = ov;
        }
        if (tile + tile_step < total_tiles) {
            __syncthreads();
        }
    }
}

template <int STAGE, int BITS_MODE, bool NT>
__device__ __forceinline__
void w142d_hot16_iu8_wmma_body(
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    const half* __restrict__ act_in,     // STAGE==1: x_rot_pairs [tp, L], STAGE==2: a1_rot [tp, FF]
    half* __restrict__ a1_rot_out,       // STAGE==1 only
    float* __restrict__ partials,        // STAGE==2 only
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    float clamp_scale,
    const int32_t* __restrict__ topk_ids_out,
    const float* __restrict__ topk_w_out,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int M_out, int K_out, bool add_to_y,
    int nb, int y_idx, int step_y)
{
    static_assert(STAGE == 1 || STAGE == 2, "STAGE must be 1 (W1) or 2 (W2)");
    __shared__ w142d_detail::W142dHot16Smem<STAGE> smem;

    const int num_hot = plan->num_hot;
    if (num_hot <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row16 = lane & 15;
    const int hi = lane >> 4;
    const int nt0 = (nb << 3) + (warp << 1);
    const int nt1 = nt0 + 1;
    const int n_tiles = N_DIM >> 4;
    const int total_kt = K_DIM >> 4;
    const int k_grid_eff = (STAGE == 1) ? 1 : max(1, k_grid);
    const int kt_per = (STAGE == 1) ? total_kt : (((total_kt + k_grid_eff - 1) / k_grid_eff + 3) & ~3);
    const int total_uk = num_hot * k_grid_eff;

    int my_arr = 0;
    for (int uk = y_idx; uk < total_uk; uk += step_y) {
        const int kp = (STAGE == 1) ? 0 : (uk % k_grid_eff);
        const int h = (STAGE == 1) ? uk : (uk / k_grid_eff);
        ++my_arr;

        const int e = plan->hot_e[h];
        const int cnt = plan->hot_cnt[h];
        const int k_start = kp * kt_per;
        const int k_end = min(total_kt, k_start + kt_per);
        if (e < 0 || e >= E || cnt <= 0 || cnt > kW100HotMaxM) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        const uint16_t* trellis_ptr = (STAGE == 1) ? ex.w1_trellis : ex.w2_trellis;
        const int ex_bits = (STAGE == 1) ? ex.w1_bits : ex.w2_bits;
        if (!trellis_ptr) continue;
        if (k_start >= k_end) {
            // [W101-Audit P0-1] Zero empty tail split-K partials before my_arr arrival.
            if constexpr (STAGE == 2) {
                for (int m = hi; m < cnt; m += 2) {
                    const int pid_m = plan->hot_pairs[h][m];
                    float* dst = partials +
                        (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                        static_cast<size_t>(N_DIM) + (nt0 << 4);
                    dst[row16] = 0.0f;
                    dst[16 + row16] = 0.0f;
                }
            }
            continue;
        }
        if constexpr (STAGE == 1) {
            if (!ex.w1_svh || !ex.w2_suh) continue;
        }

        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(trellis_ptr));
        if (threadIdx.x < cnt) {
            smem.comp.s_pids[threadIdx.x] = plan->hot_pairs[h][threadIdx.x];
        }
        __syncthreads();

        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        const int kb_start = k_start >> 2;
        const int kb_end = (k_end + 3) >> 2;

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int k_base_elem = kb << 6;
            const int valid_k_elems = max(0, min(K_DIM - k_base_elem, 64));

            // Cooperatively quantize up to 16 rows x 64 FP16 activations -> signed INT8 + (scale, sum_i8).
            for (int m = warp; m < cnt; m += 4) {
                const int pid = smem.comp.s_pids[m];
                const half* xrow = act_in + static_cast<size_t>(pid) * static_cast<size_t>(K_DIM) + k_base_elem;
                const int idx0 = lane << 1;
                float f0 = (idx0 < valid_k_elems) ? __half2float(__ldg(xrow + idx0)) : 0.0f;
                float f1 = (idx0 + 1 < valid_k_elems) ? __half2float(__ldg(xrow + idx0 + 1)) : 0.0f;
                float ma = fmaxf(fabsf(f0), fabsf(f1));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, off));
                }
                const float sc = (ma > 0.0f) ? (ma * (1.0f / 127.0f)) : 0.0f;
                const float inv_sc = (ma > 0.0f) ? (127.0f / ma) : 0.0f;
                int q0 = (idx0 < valid_k_elems) ? static_cast<int>(rintf(f0 * inv_sc)) : 0;
                int q1 = (idx0 + 1 < valid_k_elems) ? static_cast<int>(rintf(f1 * inv_sc)) : 0;
                q0 = max(-127, min(127, q0));
                q1 = max(-127, min(127, q1));
                smem.comp.s_a_i8[m][idx0] = static_cast<int8_t>(q0);
                smem.comp.s_a_i8[m][idx0 + 1] = static_cast<int8_t>(q1);
                int s = q0 + q1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
                }
                if (lane == 0) {
                    smem.comp.s_a_sc[m] = sc;
                    smem.comp.s_a_sum[m] = s;
                }
            }
            nc_exl3_lds_sync();

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(NEFON_HIP_WMMA_GFX11))
            using v4i = int __attribute__((ext_vector_type(4)));
            using v8i = int __attribute__((ext_vector_type(8)));
            v8i iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8i iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};

            const int kt_chunk_start = max(k_start, kb << 2);
            const int kt_chunk_end = min(k_end, (kb + 1) << 2);
            for (int k_tile = kt_chunk_start; k_tile < kt_chunk_end; ++k_tile) {
                const int sub = k_tile - (kb << 2);
                v4i fa = {0, 0, 0, 0};
                if (row16 < cnt) {
                    const int4 av = *reinterpret_cast<const int4*>(&smem.comp.s_a_i8[row16][sub << 4]);
                    fa = {av.x, av.y, av.z, av.w};
                }

                // N-tile 0
                if constexpr (BITS_MODE == 2) {
                    w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                } else if constexpr (BITS_MODE == 15) {
                    w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                } else {
                    if (ex_bits == 2) {
                        w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                    } else {
                        w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt0, lane, smem.comp.s_w_u8[warp]);
                    }
                }
                w100_wave_lds_barrier();
                const uint4 b0 = *reinterpret_cast<const uint4*>(&smem.comp.s_w_u8[warp][row16][0]);
                v4i fb0 = {static_cast<int>(b0.x), static_cast<int>(b0.y), static_cast<int>(b0.z), static_cast<int>(b0.w)};
                iacc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, false, fb0, iacc0, false);

                // N-tile 1
                w100_wave_lds_barrier();
                if constexpr (BITS_MODE == 2) {
                    w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                } else if constexpr (BITS_MODE == 15) {
                    w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                } else {
                    if (ex_bits == 2) {
                        w100_decode_tile_u8_to_lds<2, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                    } else {
                        w100_decode_tile_u8_to_lds<15, NT>(trellis_u32, n_tiles, k_tile, nt1, lane, smem.comp.s_w_u8[warp]);
                    }
                }
                w100_wave_lds_barrier();
                const uint4 b1 = *reinterpret_cast<const uint4*>(&smem.comp.s_w_u8[warp][row16][0]);
                v4i fb1 = {static_cast<int>(b1.x), static_cast<int>(b1.y), static_cast<int>(b1.z), static_cast<int>(b1.w)};
                iacc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, false, fb1, iacc1, false);
                // [W101-Audit P1-1] Intra-wave LDS WAR barrier before next k_tile overwrites s_w_u8[warp].
                if (k_tile + 1 < kt_chunk_end) w100_wave_lds_barrier();
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = (i << 1) + hi;
                if (m < cnt) {
                    const float c_sc = smem.comp.s_a_sc[m] * kW100Exl3Mul1ScaleF32;
                    const float z_corr = kW100Exl3Mul1ZwU8F32 * static_cast<float>(smem.comp.s_a_sum[m]);
                    acc0[i] = fmaf(c_sc, static_cast<float>(iacc0[i]) - z_corr, acc0[i]);
                    acc1[i] = fmaf(c_sc, static_cast<float>(iacc1[i]) - z_corr, acc1[i]);
                }
            }
#endif
            if (kb + 1 < kb_end) {
                __syncthreads();
            }
        }

        if constexpr (STAGE == 1) {
            // Snapshot s_pids into register before s_epi aliases ComputeSmem.
            const int pid_copy = (lane < cnt) ? smem.comp.s_pids[lane] : -1;
            __syncthreads();

            for (int rb = 0; rb < cnt; rb += 4) {
                const int rm_end = min(cnt, rb + 4);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = (i << 1) + hi;
                    if (m >= rb && m < rm_end) {
                        smem.s_epi[m - rb][(warp << 5) + row16] = acc0[i];
                        smem.s_epi[m - rb][(warp << 5) + 16 + row16] = acc1[i];
                    }
                }
                nc_exl3_lds_sync();

                const int rm = rb + warp;
                if (rm < rm_end) {
                    const int pid_rm = __shfl_sync(0xFFFFFFFFu, pid_copy, rm);
                    const int loc = lane << 2;
                    const int col = (nb << 7) + loc;
                    const float4 f = *reinterpret_cast<const float4*>(&smem.s_epi[warp][loc]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

                    const uint2 sv = nc_exl3_ld_scale_u2<true>(ex.w1_svh, static_cast<uint32_t>(col));
                    const uint2 du = nc_exl3_ld_scale_u2<true>(ex.w2_suh, static_cast<uint32_t>(col));
                    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
                    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

                    float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
                    float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
                    float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
                    float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
                    hf::wht128_warp_f32(d0, d1, d2, d3, lane);

                    uint2 ov;
                    const half2 o0 = __floats2half2_rn(d0, d1);
                    const half2 o1 = __floats2half2_rn(d2, d3);
                    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                    *reinterpret_cast<uint2*>(a1_rot_out + static_cast<size_t>(pid_rm) * static_cast<size_t>(N_DIM) + col) = ov;
                }
                if (rb + 4 < cnt) {
                    __syncthreads();
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = (i << 1) + hi;
                if (m < cnt) {
                    const int pid_m = smem.comp.s_pids[m];
                    float* dst = partials +
                        (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pid_m)) *
                        static_cast<size_t>(N_DIM) + (nt0 << 4);
                    dst[row16] = acc0[i];
                    dst[16 + row16] = acc1[i];
                }
            }
        }
        if (uk + step_y < total_uk) {
            __syncthreads();
        }
    }

    if constexpr (STAGE == 2) {
        if (my_arr > 0) {
            const int total_arr_fused = (plan->num_cold + num_hot) * k_grid_eff;
            w100_w2_fused_epilogue_sacc_n(
                smem.s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr_fused, my_arr, N_DIM, M_out, K_out, E, k_grid_eff, add_to_y);
        }
    }
}

template <int BITS_MODE, bool NT, bool BIAS_FREE>
__global__ __launch_bounds__(128, 4)
void w142d_cold_hot_w1_kernel(
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    const half* __restrict__ x_rot_pairs,
    half* __restrict__ a1_rot,
    int L, int FF, int E, int total_pairs,
    float clamp_scale,
    int cold_ctas, int hot_nb, int hot_y)
{
    const int bx = static_cast<int>(blockIdx.x);
    if (bx < cold_ctas) {
        w142d_cold_w1_pipe_body<BITS_MODE, NT, BIAS_FREE>(
            plan, experts, x_rot_pairs, a1_rot, L, FF, E, clamp_scale, bx, cold_ctas);
    } else {
        const int j = bx - cold_ctas;
        const int nb = (hot_nb > 0) ? (j % hot_nb) : 0;
        const int y_idx = (hot_nb > 0) ? (j / hot_nb) : 0;
        w142d_hot16_iu8_wmma_body<1, BITS_MODE, NT>(
            plan, experts, x_rot_pairs, a1_rot, nullptr, L, FF, total_pairs, E, 1, clamp_scale,
            nullptr, nullptr, nullptr, nullptr, 0, 0, false, nb, y_idx, hot_y);
    }
}

// ---------------------------------------------------------------------------
// PILLAR B: cold W2 (fast | warm) || hot16 W2 in ONE 2-D grid, blockIdx.x == nb in every role.
//   blockIdx.y <  fast_ctas                    -> verbatim cold fast body (slice_mode 0, MAX_C 2)
//   blockIdx.y <  fast_ctas + warm_ctas        -> verbatim cold warm body (slice_mode 1, MAX_C 6)
//   otherwise                                  -> verbatim hot16 STAGE=2 body
// All three roles write DISJOINT d_partials rows and share the untouched d_done_counters arrival
// protocol whose per-nb total is (num_cold + num_hot) * k_grid for every role combination.
// Dynamic LDS = max(fast, warm) = 12,288 B; the hot lane's 4,096 B static union is added on top.
// ---------------------------------------------------------------------------
template <int BITS_MODE, bool NT, bool BIAS_FREE>
__global__ __launch_bounds__(128, 4)
void w142d_cold_hot_w2_kernel(
    const half* __restrict__ a1_rot,
    const W100TwoBucketPlanDev* __restrict__ plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out,
    const float* __restrict__ topk_w_out,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int M_out, int K_out, bool add_to_y,
    int fast_ctas, int warm_ctas, int hot_y)
{
    extern __shared__ uint4 s_w2_smem_u4[];
    const int by = static_cast<int>(blockIdx.y);
    if (by < fast_ctas) {
        w140b_cold_w2_lane_body<BITS_MODE, NT, 2, BIAS_FREE>(
            s_w2_smem_u4, a1_rot, plan, experts, partials, FF, L, total_pairs, E, k_grid,
            topk_ids_out, topk_w_out, y_out_f32, done_counters, M_out, K_out, add_to_y,
            /*slice_mode=*/0, /*y_idx=*/by, /*step_uk=*/fast_ctas);
    } else if (by < fast_ctas + warm_ctas) {
        w140b_cold_w2_lane_body<BITS_MODE, NT, 6, BIAS_FREE>(
            s_w2_smem_u4, a1_rot, plan, experts, partials, FF, L, total_pairs, E, k_grid,
            topk_ids_out, topk_w_out, y_out_f32, done_counters, M_out, K_out, add_to_y,
            /*slice_mode=*/1, /*y_idx=*/by - fast_ctas, /*step_uk=*/warm_ctas);
    } else {
        w142d_hot16_iu8_wmma_body<2, BITS_MODE, NT>(
            plan, experts, a1_rot, nullptr, partials, FF, L, total_pairs, E, k_grid, 0.0f,
            topk_ids_out, topk_w_out, y_out_f32, done_counters, M_out, K_out, add_to_y,
            static_cast<int>(blockIdx.x), by - fast_ctas - warm_ctas, hot_y);
    }
}

// ============================================================================
// Wave-143-B (NEFON_B4_W100_PERSISTENT_MEGA_MOE=1): PERSISTENT SINGLE-KERNEL MEGA-MoE.
//
// One MoE layer becomes ONE launch (variant GrouperW1W2: grouper -> BARRIER -> W1 -> BARRIER -> W2)
// or TWO launches (variant W1W2: legacy grouper launch, then W1 -> BARRIER -> W2). Every phase runs
// the SAME force-inlined device body the legacy launches run, only re-strided over the resident CTAs,
// and the grid is sized so that ALL of its CTAs are simultaneously resident on the 96 CUs -- that is
// the whole deadlock-freedom argument for the device-side grid-wide barrier (see
// nefon/include/nemochonk_w143_b_persistent_mega_moe.hpp, sections 3 and 5).
//
// Grid shape: gridDim.x == n_nb_w2 == (L >> 7) so the cold W2 lane body's `blockIdx.x` IS still `nb`
// (verbatim body, zero refactor). gridDim.y is the largest value that keeps
// gridDim.x * gridDim.y <= 96 * ctas_per_cu(ELF resources), i.e. <= 192 CTAs at 2 CTAs/CU.
//
// Barrier state = 8 B in the ALREADY ALLOCATED d_done_counters slab: words 16/17 of the last nb slot,
// which the arrival protocol never touches (only word 0 of each EXL3_W2_DONE_STRIDE == 32 slot is
// live) and which are zeroed once at pool init. No allocation, no memset, no host reset => identical
// behaviour on every HIP-graph replay.
// ============================================================================

// Device-scope release/acquire primitives (AMD: L2-scoped; the CUDA branch keeps the TU compilable).
__device__ __forceinline__ uint32_t w143b_load_acq(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    __threadfence();
    return v;
#endif
}
__device__ __forceinline__ uint32_t w143b_fetch_add_acqrel(uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __scoped_atomic_fetch_add(p, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
#else
    const uint32_t old = atomicAdd(p, 1u);
    __threadfence();
    return old;
#endif
}
__device__ __forceinline__ void w143b_store_relaxed(uint32_t* p, uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
    *p = v;
#endif
}
__device__ __forceinline__ void w143b_store_release(uint32_t* p, uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
    *p = v;
#endif
}

// Generation-stamped sense-reversing grid barrier over 2 words of EXISTING device memory.
//   bar[0] = arrivals (fetch_add, reset to 0 by the LAST arriver)
//   bar[1] = generation (bumped by the LAST arriver, spun on by everybody else)
// Callers must bracket the call with __syncthreads(): only thread 0 of the CTA touches the words.
// Returns 1 if the bounded spin expired (fail-safe: the CTA proceeds instead of hanging forever).
__device__ __forceinline__ int w143b_grid_barrier(uint32_t* __restrict__ bar, int n_cta) {
    int timed_out = 0;
    if (threadIdx.x == 0) {
        const uint32_t g = w143b_load_acq(bar + 1);
        const uint32_t old = w143b_fetch_add_acqrel(bar);
        if (old == static_cast<uint32_t>(n_cta - 1)) {
            // Release everything this CTA wrote, then publish: arrivals reset happens-before the
            // release store of the new generation, so a fast CTA that re-enters cannot see a stale
            // arrival count (release/acquire pairing).
            w143b_store_relaxed(bar, 0u);
            w143b_store_release(bar + 1, g + 1u);
        } else {
            uint32_t spins = 0;
            while (w143b_load_acq(bar + 1) == g) {
                if (++spins >= hf::nemochonk::w143b::kSpinBoundIterations) {
                    timed_out = 1;
                    break;
                }
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(4);
#endif
            }
        }
    }
    __syncthreads();
    return timed_out;
}

// Arguments of one persistent mega-MoE launch. Kept deliberately LEAN: every field is an SGPR in the
// kernel's wave32 budget (106 usable), and the inlined bodies already need ~97 of them, so everything
// that can be derived on device (total_pairs, n_nb_w1, the barrier pointer, the grid size, the aliased
// d_partials pointer, K_out == K) is derived instead of passed. Measured effect: 107 -> 95 SGPR and
// 0 SGPR spills (see the wave report's ELF census).
struct W143bArgs {
    const W100TwoBucketPlanDev* plan;
    const Exl3MoeExpertDev* experts;
    half* x_rot_pairs;           // grouper OUT / W1 IN / W2 OUT (all three are d_partials, aliased)
    half* a1_rot;                // W1 OUT / W2 IN
    float* y_out_f32;
    const int32_t* topk_ids;
    const float* topk_weights;
    uint32_t* done_counters;     // barrier words are derived from this (dead tail of the last slot)
    int L;
    int FF;
    int E;
    int M;                       // == args.M (total_pairs = M * K)
    int K;                       // == args.K == K_out
    int k_grid;
    int w2_fast_ctas;
    int w2_warm_ctas;
    float clamp_scale;
    bool add_to_y;
};

// Phase-0-only arguments, passed as a SECOND by-value struct so the W1/W2 phases of the W1W2 variant
// never pay their SGPRs (measured: -4 SGPR, which is what took the merged kernel out of SGPR spill).
struct W143bGrouperArgs {
    const float* x_f32;
    const int32_t* topk_ids;
    W100TwoBucketPlanDev* plan;
    const Exl3MoeExpertDev* experts;
    half* x_rot_pairs;
    int total_pairs;
    int L;
    int K;
    int E;
    int grouper_ctas;
    bool par_group;
};

// Device-side mirror of the host arithmetic in dispatch_w143b_persistent (no extra SGPRs).
__device__ __forceinline__ int w143b_total_pairs(const W143bArgs& a) { return a.M * a.K; }
// hot16 lane grids: identical arithmetic to the host (clamp(total_pairs / kHotMinM + 1, 1, 64)),
// derived on device so they cost no kernarg SGPR.
__device__ __forceinline__ int w143b_hot_w1_y(int total_pairs) {
    const int y = total_pairs / hf::nemochonk::w143b::kHotMinM + 1;
    return y < 1 ? 1 : (y > hf::nemochonk::w143b::kMaxHotGroups ? hf::nemochonk::w143b::kMaxHotGroups : y);
}
__device__ __forceinline__ int w143b_hot_w2_y(int total_pairs, int k_grid) {
    const int y = (total_pairs / hf::nemochonk::w143b::kHotMinM + 1) * k_grid;
    const int hi = hf::nemochonk::w143b::kMaxHotGroups * 4;
    return y < 1 ? 1 : (y > hi ? hi : y);
}
__device__ __forceinline__ int w143b_n_nb_w1(const W143bArgs& a) { return a.FF >> 7; }
__device__ __forceinline__ int w143b_grid_total() {
    return static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y);
}
// 2 dead words of the ALREADY ALLOCATED d_done_counters slab (words 16/17 of the last nb slot).
__device__ __forceinline__ uint32_t* w143b_bar_ptr(const W143bArgs& a) {
    const int n_nb_w2 = a.L >> 7;
    const int slot = (n_nb_w2 > 0 ? n_nb_w2 - 1 : 0) * hf::nemochonk::w143b::kDoneCounterStride;
    return a.done_counters + slot + hf::nemochonk::w143b::kBarrierArrivalsWord;
}

// PHASE 0: the verbatim two-bucket grouper + slc prerot, 32 active lanes, strided work blocks.
template <bool NT>
__device__ __forceinline__ void w143b_phase_grouper(const W143bGrouperArgs& g0, int cta_id) {
    if (threadIdx.x >= 32) return;   // the grouper is a single-wave (32-lane) kernel
    const int grid_total = w143b_grid_total();
    if (g0.par_group) {
        for (int g = cta_id; g < g0.grouper_ctas; g += grid_total) {
            w100_group_twobucket_and_prerot_pargroup_kernel_body(
                g0.topk_ids, g0.plan, g0.x_f32, g0.experts, g0.x_rot_pairs,
                g0.total_pairs, g0.L, g0.K, g0.E, g);
        }
        return;
    }
    for (int g = cta_id; g < g0.grouper_ctas; g += grid_total) {
        w100_group_twobucket_and_prerot_kernel_body(
            g0.topk_ids, g0.plan, g0.x_f32, g0.experts, g0.x_rot_pairs,
            g0.total_pairs, g0.L, g0.K, g0.E, g);
    }
}

// PHASE 1: verbatim cold W1 pipe body (it owns its tile stride) + verbatim hot16 STAGE=1 body over a
// flattened (nb, y) item list strided by grid_total.
template <int BITS_MODE, bool NT, bool BIAS_FREE>
__device__ __forceinline__ void w143b_phase_w1(const W143bArgs& a, int cta_id) {
    const int n_nb_w1 = w143b_n_nb_w1(a);
    const int hot_w1_y = w143b_hot_w1_y(w143b_total_pairs(a));
    if (n_nb_w1 <= 0) return;
    const int grid_total = w143b_grid_total();
    w142d_cold_w1_pipe_body<BITS_MODE, NT, BIAS_FREE>(
        a.plan, a.experts, a.x_rot_pairs, a.a1_rot, a.L, a.FF, a.E, a.clamp_scale,
        cta_id, grid_total);
    const int hot_grid = n_nb_w1 * hot_w1_y;
    for (int i = cta_id; i < hot_grid; i += grid_total) {
        const int nb = i % n_nb_w1;
        const int y_idx = i / n_nb_w1;
        w142d_hot16_iu8_wmma_body<1, BITS_MODE, NT>(
            a.plan, a.experts, a.x_rot_pairs, a.a1_rot, nullptr, a.L, a.FF, w143b_total_pairs(a), a.E, 1,
            a.clamp_scale, nullptr, nullptr, nullptr, nullptr, a.M, a.K, false,
            nb, y_idx, hot_w1_y);
    }
}

// PHASE 2: verbatim cold W2 lanes (fast | warm, blockIdx.x == nb) + verbatim hot16 STAGE=2 body.
// The role branch is HOISTED OUT of the loop (three sibling loops instead of one loop with an inner
// if/else): the three bodies then never share a live range, which is what keeps this merged kernel
// inside the wave32 SGPR file (measured: 107 SGPR / 10-12 spills -> see the report's census).
template <int BITS_MODE, bool NT, bool BIAS_FREE>
__device__ __forceinline__ void w143b_phase_w2(const W143bArgs& a, int nb, int by) {
    extern __shared__ uint4 s_w2_smem_u4[];   // same dynamic slab as the cold W1 body
    const int grid_y = static_cast<int>(gridDim.y);
    const int fast_end = a.w2_fast_ctas;
    const int warm_end = a.w2_fast_ctas + a.w2_warm_ctas;
    float* const partials = reinterpret_cast<float*>(a.x_rot_pairs);   // aliased d_partials
    const int total_pairs = w143b_total_pairs(a);
    if (by < fast_end) {
        for (int j = by; j < fast_end; j += grid_y) {
            w140b_cold_w2_lane_body<BITS_MODE, NT, 2, BIAS_FREE>(
                s_w2_smem_u4, a.a1_rot, a.plan, a.experts, partials, a.FF, a.L, total_pairs, a.E,
                a.k_grid, a.topk_ids, a.topk_weights, a.y_out_f32, a.done_counters, a.M, a.K,
                a.add_to_y, /*slice_mode=*/0, /*y_idx=*/j, /*step_uk=*/a.w2_fast_ctas);
        }
        return;
    }
    if (by < warm_end) {
        for (int j = by; j < warm_end; j += grid_y) {
            w140b_cold_w2_lane_body<BITS_MODE, NT, 6, BIAS_FREE>(
                s_w2_smem_u4, a.a1_rot, a.plan, a.experts, partials, a.FF, a.L, total_pairs, a.E,
                a.k_grid, a.topk_ids, a.topk_weights, a.y_out_f32, a.done_counters, a.M, a.K,
                a.add_to_y, /*slice_mode=*/1, /*y_idx=*/j - a.w2_fast_ctas,
                /*step_uk=*/a.w2_warm_ctas);
        }
        return;
    }
    const int hot_w2_y = w143b_hot_w2_y(total_pairs, a.k_grid);
    const int role_total = warm_end + hot_w2_y;
    for (int j = by; j < role_total; j += grid_y) {
        w142d_hot16_iu8_wmma_body<2, BITS_MODE, NT>(
            a.plan, a.experts, a.a1_rot, nullptr, partials, a.FF, a.L, total_pairs, a.E,
            a.k_grid, 0.0f, a.topk_ids, a.topk_weights, a.y_out_f32, a.done_counters,
            a.M, a.K, a.add_to_y, nb, j - warm_end, hot_w2_y);
    }
}

// Stops uniform-load hoisting of the NEXT phase's kernarg fields at -O3 (measurement artifact of the
// merged kernel: LLVM otherwise hoists every phase's scalars to the top and pays SGPR spills).
#define W143B_PHASE_CLOBBER() do { asm volatile("" ::: "memory"); } while (0)

// VARIANT W1W2: W1 -> BARRIER -> W2 in ONE launch (the legacy grouper ran as its own launch).
template <int BITS_MODE, bool NT, bool BIAS_FREE>
__global__ __launch_bounds__(128, 2)
void w143b_persistent_w1w2_kernel(const W143bArgs a) {
    const int cta_id = static_cast<int>(blockIdx.x) +
                       static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x);
    w143b_phase_w1<BITS_MODE, NT, BIAS_FREE>(a, cta_id);
    W143B_PHASE_CLOBBER();
    __syncthreads();
    (void)w143b_grid_barrier(w143b_bar_ptr(a), w143b_grid_total());
    __syncthreads();
    W143B_PHASE_CLOBBER();
    w143b_phase_w2<BITS_MODE, NT, BIAS_FREE>(a, static_cast<int>(blockIdx.x),
                                             static_cast<int>(blockIdx.y));
}

// VARIANT GrouperW1W2: grouper -> BARRIER -> W1 -> BARRIER -> W2 in ONE launch (84 -> 28 / step).
template <int BITS_MODE, bool NT, bool BIAS_FREE>
__global__ __launch_bounds__(128, 2)
void w143b_persistent_full_kernel(const W143bArgs a, const W143bGrouperArgs g0) {
    const int cta_id = static_cast<int>(blockIdx.x) +
                       static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x);
    w143b_phase_grouper<NT>(g0, cta_id);
    __syncthreads();
    (void)w143b_grid_barrier(w143b_bar_ptr(a), w143b_grid_total());
    __syncthreads();
    w143b_phase_w1<BITS_MODE, NT, BIAS_FREE>(a, cta_id);
    W143B_PHASE_CLOBBER();
    __syncthreads();
    (void)w143b_grid_barrier(w143b_bar_ptr(a), w143b_grid_total());
    __syncthreads();
    W143B_PHASE_CLOBBER();
    w143b_phase_w2<BITS_MODE, NT, BIAS_FREE>(a, static_cast<int>(blockIdx.x),
                                             static_cast<int>(blockIdx.y));
}

#endif // __HIP_PLATFORM_AMD__ && (NEFON_HIP_WMMA_GFX11 || __gfx1100__)


// ---------------------------------------------------------------------------
// Wave-143-B (NEFON_B4_W100_PERSISTENT_MEGA_MOE=1): ONE persistent kernel per MoE layer.
//
// The grid arithmetic below is the same expressions dispatch_w100_impl uses for the legacy launches
// (cross-checked by test_w143_b_persistent_mega_moe_cpu.cpp against w142d::solve_grids), because the
// persistent kernel must visit EXACTLY the same work items to stay 0-ULP. Returns false when the
// persistent path is off, inadmissible (fail-closed plan), or the two bit-width modes disagree (one
// kernel can only instantiate one BITS_MODE) -- the caller then runs the untouched legacy stages.
// ---------------------------------------------------------------------------
template <bool NT>
static bool dispatch_w143b_persistent(const W100HybridMoeArgs& args) {
    if (!w143b_persistent_mega_moe()) return false;

    const int total_pairs = args.M * args.K;
    const int n_nb_w1 = args.FF >> 7;
    const int n_nb_w2 = args.L >> 7;
    const int g_grp = 1 + total_pairs * (args.L >> 7);

    // Dynamic LDS: one slab must serve the cold-W1 body (6 * L halves), the cold-W2 warm lane and the
    // hot16 statics that are added on top of it.
    const size_t w1_smem = std::max<size_t>(
        static_cast<size_t>(kW100ColdMaxM) * static_cast<size_t>(args.L) * sizeof(half),
        static_cast<size_t>(kW100ColdMaxM) * 128ULL * sizeof(float));
    const int kt_per_w2 = ((args.FF >> 4) + args.k_grid2 - 1) / args.k_grid2;
    const size_t w2_u12_smem = std::max<size_t>(4096ULL, static_cast<size_t>(kW100ColdFastMaxM) *
                                                          static_cast<size_t>(kt_per_w2) * 16ULL * sizeof(half));
    const size_t w2_36_smem = std::max<size_t>(4096ULL, static_cast<size_t>(kW100ColdMaxM) *
                                                         static_cast<size_t>(kt_per_w2) * 16ULL * sizeof(half));
    const size_t fused_smem = std::max<size_t>(w1_smem, std::max<size_t>(w2_u12_smem, w2_36_smem));

    const int w2_y_u12 = std::clamp(total_pairs * args.k_grid2, 1,
                                    std::max(16, (args.persist_target_ctas * 2) / std::max(1, n_nb_w2)));
    const int w2_y_36  = std::clamp((total_pairs / 3 + 1) * args.k_grid2, 1,
                                    std::max(8, args.persist_target_ctas / std::max(1, n_nb_w2)));
    const int hot_w1_y = std::clamp(total_pairs / kW100HotMinM + 1, 1, kW100MaxHotGroups);
    const int hot_w2_y = std::clamp((total_pairs / kW100HotMinM + 1) * args.k_grid2, 1,
                                    kW100MaxHotGroups * 4);
    const W130BDeadBucketPlan dead = resolve_w130b_dead_buckets(args.M, w130b_skip_dead_buckets());

    // The persistent kernel instantiates ONE BITS_MODE for both phases, so the two legacy modes must
    // agree (they always do in production; the planner refuses the path when they do not).
    // Resources of the instantiation that will actually run: BITS_MODE 215 costs 2 SGPR spill/reload
    // ops, so it is refused here and the layer stays on the legacy launches.
    hf::nemochonk::w143b::KernelResources res_w1w2 =
        hf::nemochonk::w143b::select_mode_resources(hf::nemochonk::w143b::kResPersistentW1W2Modes, args.w1_mode);
    hf::nemochonk::w143b::KernelResources res_full =
        hf::nemochonk::w143b::select_mode_resources(hf::nemochonk::w143b::kResPersistentFullModes, args.w2_mode);
    res_w1w2.dynamic_lds = fused_smem;
    res_full.dynamic_lds = fused_smem;

    hf::nemochonk::w143b::PlanInput pin{};
    pin.enabled = true;
    pin.arch_ok = true;
    pin.n_nb_w1 = n_nb_w1;
    pin.n_nb_w2 = n_nb_w2;
    pin.hot_w1_y = hot_w1_y;
    pin.w2_fast_ctas = w2_y_u12;
    pin.w2_warm_ctas = dead.skip_warm_w2 ? 0 : w2_y_36;
    pin.hot_w2_y = dead.skip_hot_w1w2 ? 0 : hot_w2_y;
    pin.grouper_ctas = g_grp;
    pin.hot_lane_skipped = dead.skip_hot_w1w2;
    pin.grouper_fold_ok = true;
    pin.mode_mismatch = (args.w1_mode != args.w2_mode);
    pin.legacy_launches = hf::nemochonk::w143b::total_launches(
        hf::nemochonk::w143b::legacy_launches(w142d_fused_hot_cold(), w140b_fused_w2_lanes()));
    pin.res_w1w2 = res_w1w2;
    pin.res_full = res_full;

    const hf::nemochonk::w143b::PersistentPlan p = hf::nemochonk::w143b::solve_persistent_plan(pin);
    if (!p.fused) {
        hf::nemochonk::w143b::w143b_fallbacks().fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    W143bArgs a{};
    a.plan = args.d_plan;
    a.experts = args.d_experts;
    a.x_rot_pairs = reinterpret_cast<half*>(args.d_partials);
    a.a1_rot = args.d_a1_rot;
    a.y_out_f32 = args.d_y_out_f32;
    a.topk_ids = args.d_topk_ids;
    a.topk_weights = args.d_topk_weights;
    // Barrier state: 8 B of the ALREADY ALLOCATED d_done_counters slab, provably dead (only word 0 of
    // each EXL3_W2_DONE_STRIDE == 32 slot is live) and zeroed once at pool init: no allocation, no
    // memset, no host reset between HIP-graph replays. The kernel derives the address itself.
    a.done_counters = args.d_done_counters;
    a.L = args.L;
    a.FF = args.FF;
    a.E = args.E;
    a.M = args.M;
    a.K = args.K;
    a.k_grid = args.k_grid2;
    a.clamp_scale = args.clamp_scale;
    a.w2_fast_ctas = p.w2_fast_ctas;
    a.w2_warm_ctas = p.w2_warm_ctas;
    a.add_to_y = args.add_to_y;

    W143bGrouperArgs g0{};
    g0.x_f32 = args.d_x_f32;
    g0.topk_ids = args.d_topk_ids;
    g0.plan = args.d_plan;
    g0.experts = args.d_experts;
    g0.x_rot_pairs = reinterpret_cast<half*>(args.d_partials);
    g0.total_pairs = total_pairs;
    g0.L = args.L;
    g0.K = args.K;
    g0.E = args.E;
    g0.grouper_ctas = g_grp;
    g0.par_group = w130b_parallel_grouper() && w130b_parallel_grouper_supported(args.E) &&
                     (args.M <= kW100HotMaxM);

    const dim3 grid(p.grid_x, p.grid_y);
    const bool use_full = (p.variant == hf::nemochonk::w143b::PersistentVariant::GrouperW1W2);
    switch (args.w1_mode) {
        case 2:
            if (use_full) {
                w143b_persistent_full_kernel<2, NT, true><<<grid, 128, fused_smem, args.compute_stream>>>(a, g0);
            } else {
                w143b_persistent_w1w2_kernel<2, NT, true><<<grid, 128, fused_smem, args.compute_stream>>>(a);
            }
            break;
        case 15:
            if (use_full) {
                w143b_persistent_full_kernel<15, NT, true><<<grid, 128, fused_smem, args.compute_stream>>>(a, g0);
            } else {
                w143b_persistent_w1w2_kernel<15, NT, true><<<grid, 128, fused_smem, args.compute_stream>>>(a);
            }
            break;
        default:
            // W143-B planner already rejects BITS_MODE=215 (mixed-bit) fail-closed to legacy
            // so we do not instantiate dead <215> kernels that would introduce SGPR spills.
            return false;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    hf::nemochonk::w143b::w143b_persistent_calls().fetch_add(1, std::memory_order_relaxed);
    hf::nemochonk::w143b::w143b_launches_saved().fetch_add(
        static_cast<uint64_t>(p.launches_saved), std::memory_order_relaxed);
    hf::nemochonk::w143b::w143b_barriers_saved().fetch_add(
        static_cast<uint64_t>(p.barriers_saved), std::memory_order_relaxed);
    return true;
}

template <bool NT>
static void dispatch_w100_impl(const W100HybridMoeArgs& args) {
    // Wave-143-B: ONE persistent grouper+W1+W2 (or W1+W2) launch instead of the 3/6 legacy launches.
    if (dispatch_w143b_persistent<NT>(args)) return;
    const int total_pairs = args.M * args.K;
    const int n_nb_w1 = args.FF >> 7;
    const int n_nb_w2 = args.L >> 7;
    const int g_grp = 1 + total_pairs * (args.L >> 7);

    // 1. Group into W100TwoBucketPlanDev (0 splits for cnt <= 16) + slc prerot.
    //    Wave-130B (NEFON_W130B_MOE_W100_PAR_GROUPER=1): parallel 32-lane grouper emitting the
    //    byte-identical plan (requires E <= 1024 and M <= 16); default = legacy serial grouper untouched.
    const bool par_group = w130b_parallel_grouper() && w130b_parallel_grouper_supported(args.E) &&
                            (args.M <= kW100HotMaxM);
    if (par_group) {
        w100_group_twobucket_and_prerot_pargroup_kernel<<<g_grp, 32, 0, args.compute_stream>>>(
            args.d_topk_ids, args.d_plan, args.d_x_f32, args.d_experts,
            reinterpret_cast<half*>(args.d_partials), total_pairs, args.L, args.K, args.E);
    } else {
        w100_group_twobucket_and_prerot_kernel<<<g_grp, 32, 0, args.compute_stream>>>(
            args.d_topk_ids, args.d_plan, args.d_x_f32, args.d_experts,
            reinterpret_cast<half*>(args.d_partials), total_pairs, args.L, args.K, args.E);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    //    Wave-130B (NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS=1): drop provably-empty launches.
    //    Hot bucket needs cnt >= 7 but cnt <= M_tot, so M_tot <= 6 -> num_hot == 0 and both hot kernels
    //    return at `if (num_hot <= 0)` before any byte is touched (their 0 arrivals are already counted
    //    as 0 in total_arr_fused). Warm lane needs cnt >= 3, so M_tot <= 2 -> my_n == 0 early return
    //    (slice_mode == 1 never zero-fills y). Default = all 6 launches, bit-identical 7330681.
    const W130BDeadBucketPlan dead = resolve_w130b_dead_buckets(args.M, w130b_skip_dead_buckets());

    const half* d_x_rot = reinterpret_cast<const half*>(args.d_partials);
    const size_t w1_smem = std::max<size_t>(
        static_cast<size_t>(kW100ColdMaxM) * static_cast<size_t>(args.L) * sizeof(half),
        static_cast<size_t>(kW100ColdMaxM) * 128ULL * sizeof(float));
    const int w1_ctas = std::clamp(total_pairs * n_nb_w1, 1, std::max(192, args.persist_target_ctas * 2));
    const int hot_w1_y = std::clamp(total_pairs / kW100HotMinM + 1, 1, kW100MaxHotGroups);

    // Wave-142-D (NEFON_B4_W100_FUSED_HOT_COLD=1) PILLAR A: cold W1 (1 <= cnt <= 6) and hot16 W1
    // (7 <= cnt <= 16) touch DISJOINT pair sets (plan->cold_pairs vs plan->hot_pairs) and both lanes
    // only store a1_rot[pair][*], so the two launches collapse into ONE 1-D partitioned grid
    // (blockIdx.x < cold_ctas -> verbatim cold body, rest -> verbatim hot16 STAGE=1 body) with
    // -1 launch/barrier per MoE layer. 0-ULP (identical work items + identical device functions),
    // 0 B extra VRAM, HIP-graph capture safe. Fail-closed to the untouched legacy launches below.
    const w142d::FusedW1Plan fw1d = w142d::solve_w1_plan(
        w1_ctas, n_nb_w1, hot_w1_y, w1_smem, /*hot_static_lds_bytes=*/kW142dHot16W1StaticLds,
        w142d_fused_hot_cold(), /*hot_lane_skipped=*/dead.skip_hot_w1w2);
    if (fw1d.fused) {
        switch (args.w1_mode) {
            case 2:
                w142d_cold_hot_w1_kernel<2, NT, true><<<fw1d.fused_ctas, 128, fw1d.cold_lds_bytes, args.compute_stream>>>(
                    args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.L, args.FF, args.E,
                    total_pairs, args.clamp_scale, fw1d.cold_ctas, fw1d.hot_nb, fw1d.hot_y);
                break;
            case 15:
                w142d_cold_hot_w1_kernel<15, NT, true><<<fw1d.fused_ctas, 128, fw1d.cold_lds_bytes, args.compute_stream>>>(
                    args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.L, args.FF, args.E,
                    total_pairs, args.clamp_scale, fw1d.cold_ctas, fw1d.hot_nb, fw1d.hot_y);
                break;
            default:
                w142d_cold_hot_w1_kernel<215, NT, true><<<fw1d.fused_ctas, 128, fw1d.cold_lds_bytes, args.compute_stream>>>(
                    args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.L, args.FF, args.E,
                    total_pairs, args.clamp_scale, fw1d.cold_ctas, fw1d.hot_nb, fw1d.hot_y);
                break;
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        w142d::w142d_fused_w1_calls().fetch_add(1, std::memory_order_relaxed);
        w142d::w142d_launches_saved().fetch_add(static_cast<uint64_t>(fw1d.launches_saved), std::memory_order_relaxed);
    } else {
    if (w142d_fused_hot_cold()) {
        w142d::w142d_fallbacks().fetch_add(1, std::memory_order_relaxed);
    }

    // 2. Bucket A W1 (1 <= cnt <= 6, 4-deep raw_buffer_load FIFO, aliased 9,216 B LDS).
    switch (args.w1_mode) {
        case 2:
            w100_cold_w1_pipe_2n_kernel<2, NT, true><<<w1_ctas, 128, w1_smem, args.compute_stream>>>(
                args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale);
            break;
        case 15:
            w100_cold_w1_pipe_2n_kernel<15, NT, true><<<w1_ctas, 128, w1_smem, args.compute_stream>>>(
                args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale);
            break;
        default:
            w100_cold_w1_pipe_2n_kernel<215, NT, true><<<w1_ctas, 128, w1_smem, args.compute_stream>>>(
                args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.L, args.FF, args.E, args.clamp_scale);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 3. Bucket B W1 (7 <= cnt <= 16, IU8 V_WMMA, 2,240 B LDS <= 4 KiB).
    if (!dead.skip_hot_w1w2) {
    const dim3 g_hot_w1(n_nb_w1, hot_w1_y);
    switch (args.w1_mode) {
        case 2:
            w100_moe_hot16_iu8_wmma_kernel<1, 2, NT><<<g_hot_w1, 128, 0, args.compute_stream>>>(
                args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.d_partials,
                args.L, args.FF, total_pairs, args.E, 1, args.clamp_scale,
                nullptr, nullptr, nullptr, nullptr, args.M, args.K, false);
            break;
        case 15:
            w100_moe_hot16_iu8_wmma_kernel<1, 15, NT><<<g_hot_w1, 128, 0, args.compute_stream>>>(
                args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.d_partials,
                args.L, args.FF, total_pairs, args.E, 1, args.clamp_scale,
                nullptr, nullptr, nullptr, nullptr, args.M, args.K, false);
            break;
        default:
            w100_moe_hot16_iu8_wmma_kernel<1, 215, NT><<<g_hot_w1, 128, 0, args.compute_stream>>>(
                args.d_plan, args.d_experts, d_x_rot, args.d_a1_rot, args.d_partials,
                args.L, args.FF, total_pairs, args.E, 1, args.clamp_scale,
                nullptr, nullptr, nullptr, nullptr, args.M, args.K, false);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    }

    // 4. Bucket A W2 (split dynamic LDS: cnt<=2 -> 4,096 B 16w/S, 3..6 -> 12,288 B).
    const int kt_per_w2 = ((args.FF >> 4) + args.k_grid2 - 1) / args.k_grid2;
    const size_t w2_u12_smem = std::max<size_t>(4096ULL, static_cast<size_t>(kW100ColdFastMaxM) * static_cast<size_t>(kt_per_w2) * 16ULL * sizeof(half));
    const size_t w2_36_smem  = std::max<size_t>(4096ULL, static_cast<size_t>(kW100ColdMaxM) * static_cast<size_t>(kt_per_w2) * 16ULL * sizeof(half));
    const int w2_y_u12 = std::clamp(total_pairs * args.k_grid2, 1, std::max(16, (args.persist_target_ctas * 2) / std::max(1, n_nb_w2)));
    const int w2_y_36  = std::clamp((total_pairs / 3 + 1) * args.k_grid2, 1, std::max(8, args.persist_target_ctas / std::max(1, n_nb_w2)));
    // Hoisted from section 5 so the Pillar-B planner can size the fused grid before any launch.
    const int hot_w2_y = std::clamp((total_pairs / kW100HotMinM + 1) * args.k_grid2, 1, kW100MaxHotGroups * 4);
    const dim3 g_w2_u12(n_nb_w2, w2_y_u12);
    const dim3 g_w2_36(n_nb_w2, w2_y_36);

    // Wave-142-D (NEFON_B4_W100_FUSED_HOT_COLD=1) PILLAR B: the cold W2 role (fast | warm lanes) and
    // the hot16 W2 role are three DISJOINT d_partials writers that already share the d_done_counters
    // arrival protocol whose per-nb total is (num_cold + num_hot) * k_grid, so all of them collapse
    // into ONE 2-D partitioned grid (gridDim = (n_nb_w2, fast + warm + hot_y), blockIdx.x == nb in
    // every role) with -1 launch/barrier per layer when W140-B is on (-2 when it is off). The fused
    // last-CTA reduce reads d_partials in a FIXED order independent of arrival order => 0-ULP.
    const w142d::FusedW2Plan fw2d = w142d::solve_w2_plan(
        n_nb_w2, w2_y_u12, w2_y_36, hot_w2_y, w2_u12_smem, w2_36_smem,
        /*hot_static_lds_bytes=*/kW142dHot16W2StaticLds, w142d_fused_hot_cold(),
        /*hot_lane_skipped=*/dead.skip_hot_w1w2, /*fast_lane_skipped=*/false,
        /*warm_lane_skipped=*/dead.skip_warm_w2,
        /*cold_lanes_already_fused=*/w140b_fused_w2_lanes());
    if (fw2d.fused) {
    const dim3 g_w2d_fused(fw2d.grid_x, fw2d.fused_ctas_y);
    switch (args.w2_mode) {
        case 2:
            w142d_cold_hot_w2_kernel<2, NT, true><<<g_w2d_fused, 128, fw2d.cold_lds_bytes, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y,
                fw2d.fast_ctas, fw2d.warm_ctas, fw2d.hot_y);
            break;
        case 15:
            w142d_cold_hot_w2_kernel<15, NT, true><<<g_w2d_fused, 128, fw2d.cold_lds_bytes, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y,
                fw2d.fast_ctas, fw2d.warm_ctas, fw2d.hot_y);
            break;
        default:
            w142d_cold_hot_w2_kernel<215, NT, true><<<g_w2d_fused, 128, fw2d.cold_lds_bytes, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y,
                fw2d.fast_ctas, fw2d.warm_ctas, fw2d.hot_y);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    w142d::w142d_fused_w2_calls().fetch_add(1, std::memory_order_relaxed);
    w142d::w142d_launches_saved().fetch_add(static_cast<uint64_t>(fw2d.launches_saved), std::memory_order_relaxed);
    } else {
    if (w142d_fused_hot_cold()) {
        w142d::w142d_fallbacks().fetch_add(1, std::memory_order_relaxed);
    }

    // Wave-140-B (NEFON_B4_W100_FUSED_W2_LANES=1): fuse launches 4a (fast, 4 KiB LDS) + 4b (warm,
    // 12 KiB LDS) into ONE partitioned-grid launch (gridDim.y = w2_y_u12 + w2_y_36, dynamic LDS =
    // max(w2_u12_smem, w2_36_smem) = 12,288 B for every CTA: AMDGCN has no per-CTA group segment).
    // Byte-identical d_partials/y_out (identical work items + identical device functions + legacy
    // d_done_counters arrival protocol), -1 launch per layer (168 -> 140/step), 0 B extra VRAM.
    // Fail-closed to the untouched legacy launches below when the flag is off, the warm lane is
    // provably empty (W130B dead buckets, M <= 2: never pay 12 KiB LDS on an all-fast grid), or the
    // fused LDS would exceed the 64 KiB CU budget.
    const w140b::W100FusedW2Plan fw2 = w140b::solve_plan(
        w2_y_u12, w2_y_36, w2_u12_smem, w2_36_smem, w140b_fused_w2_lanes(), n_nb_w2,
        /*warm_lane_skipped=*/dead.skip_warm_w2, 65536ULL);
    if (fw2.fused) {
    const dim3 g_w2_fused(n_nb_w2, fw2.fused_ctas_y);
    switch (args.w2_mode) {
        case 2:
            w140b_cold_w2_fused_fast_warm_kernel<2, NT, true><<<g_w2_fused, 128, fw2.fused_lds_bytes, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, fw2.fast_ctas_y, fw2.warm_ctas_y);
            break;
        case 15:
            w140b_cold_w2_fused_fast_warm_kernel<15, NT, true><<<g_w2_fused, 128, fw2.fused_lds_bytes, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, fw2.fast_ctas_y, fw2.warm_ctas_y);
            break;
        default:
            w140b_cold_w2_fused_fast_warm_kernel<215, NT, true><<<g_w2_fused, 128, fw2.fused_lds_bytes, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, fw2.fast_ctas_y, fw2.warm_ctas_y);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    w140b::w140b_w100_fused_w2_calls().fetch_add(1, std::memory_order_relaxed);
    w140b::w140b_w100_fused_w2_launches_saved().fetch_add(static_cast<uint64_t>(fw2.launches_saved), std::memory_order_relaxed);
    } else {
    if (w140b_fused_w2_lanes()) {
        w140b::w140b_w100_fused_w2_fallbacks().fetch_add(1, std::memory_order_relaxed);
    }
    // 4a. Bucket A W2 fast lane (cnt in {1, 2}, 4,096 B LDS -> 16w/S).
    switch (args.w2_mode) {
        case 2:
            w100_cold_w2_splitk_2n_kernel<2, NT, 2, true><<<g_w2_u12, 128, w2_u12_smem, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, 0);
            break;
        case 15:
            w100_cold_w2_splitk_2n_kernel<15, NT, 2, true><<<g_w2_u12, 128, w2_u12_smem, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, 0);
            break;
        default:
            w100_cold_w2_splitk_2n_kernel<215, NT, 2, true><<<g_w2_u12, 128, w2_u12_smem, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, 0);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 4b. Bucket A W2 warm lane (cnt in {3..6}, 12,288 B LDS).
    if (!dead.skip_warm_w2) {
    switch (args.w2_mode) {
        case 2:
            w100_cold_w2_splitk_2n_kernel<2, NT, 6, true><<<g_w2_36, 128, w2_36_smem, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, 1);
            break;
        case 15:
            w100_cold_w2_splitk_2n_kernel<15, NT, 6, true><<<g_w2_36, 128, w2_36_smem, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, 1);
            break;
        default:
            w100_cold_w2_splitk_2n_kernel<215, NT, 6, true><<<g_w2_36, 128, w2_36_smem, args.compute_stream>>>(
                args.d_a1_rot, args.d_plan, args.d_experts, args.d_partials, args.FF, args.L,
                total_pairs, args.E, args.k_grid2, args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y, 1);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    } // Wave-140-B else: legacy launches 4a + 4b (bit-identical ac22eaa)

    // 5. Bucket B W2 (7 <= cnt <= 16, IU8 V_WMMA, 4,096 B LDS union <= 4 KiB) + fused last-CTA reduce.
    if (!dead.skip_hot_w1w2) {
    const dim3 g_hot_w2(n_nb_w2, hot_w2_y);
    switch (args.w2_mode) {
        case 2:
            w100_moe_hot16_iu8_wmma_kernel<2, 2, NT><<<g_hot_w2, 128, 0, args.compute_stream>>>(
                args.d_plan, args.d_experts, args.d_a1_rot, nullptr, args.d_partials,
                args.FF, args.L, total_pairs, args.E, args.k_grid2, args.clamp_scale,
                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y);
            break;
        case 15:
            w100_moe_hot16_iu8_wmma_kernel<2, 15, NT><<<g_hot_w2, 128, 0, args.compute_stream>>>(
                args.d_plan, args.d_experts, args.d_a1_rot, nullptr, args.d_partials,
                args.FF, args.L, total_pairs, args.E, args.k_grid2, args.clamp_scale,
                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y);
            break;
        default:
            w100_moe_hot16_iu8_wmma_kernel<2, 215, NT><<<g_hot_w2, 128, 0, args.compute_stream>>>(
                args.d_plan, args.d_experts, args.d_a1_rot, nullptr, args.d_partials,
                args.FF, args.L, total_pairs, args.E, args.k_grid2, args.clamp_scale,
                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32,
                args.d_done_counters, args.M, args.K, args.add_to_y);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    }
}

} // namespace

#endif // __HIP_PLATFORM_AMD__ && (NEFON_HIP_WMMA_GFX11 || __gfx1100__)

bool w100_launch_b4_hybrid_moe(const W100HybridMoeArgs& args) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(__gfx1100__))
    if (!args.d_x_f32 || !args.d_y_out_f32 || !args.d_topk_ids || !args.d_topk_weights ||
        !args.d_experts || !args.d_plan || !args.d_partials || !args.d_a1_rot ||
        !args.d_done_counters) {
        return false;
    }
    if (args.M < 2 || args.M > kW100HotMaxM || args.K <= 0 || args.E <= 0 ||
        args.L <= 0 || (args.L & 127) != 0 || args.FF <= 0 || (args.FF & 127) != 0 ||
        args.k_grid2 <= 0) {
        return false;
    }
    if ((args.w1_mode != 2 && args.w1_mode != 15 && args.w1_mode != 215) ||
        (args.w2_mode != 2 && args.w2_mode != 15 && args.w2_mode != 215)) {
        return false;
    }
    if (static_cast<size_t>(kW100ColdMaxM) * static_cast<size_t>(args.L) * sizeof(half) > 32768ULL) {
        return false;
    }
    // [W101-Audit P0-1 & P1-2] Reject empty tail split-K slices and >64 KiB dynamic LDS configs.
    const int total_kt_w2 = args.FF >> 4;
    const int kt_per_cold_w2 = (total_kt_w2 + args.k_grid2 - 1) / args.k_grid2;
    const int kt_per_hot_w2 = (((total_kt_w2 + args.k_grid2 - 1) / args.k_grid2 + 3) & ~3);
    if (static_cast<int64_t>(args.k_grid2 - 1) * static_cast<int64_t>(kt_per_cold_w2) >= static_cast<int64_t>(total_kt_w2) ||
        static_cast<int64_t>(args.k_grid2 - 1) * static_cast<int64_t>(kt_per_hot_w2) >= static_cast<int64_t>(total_kt_w2)) {
        return false;
    }
    const size_t w2_u12_smem = std::max<size_t>(4096ULL, static_cast<size_t>(kW100ColdFastMaxM) * static_cast<size_t>(kt_per_cold_w2) * 16ULL * sizeof(half));
    const size_t w2_36_smem  = std::max<size_t>(4096ULL, static_cast<size_t>(kW100ColdMaxM) * static_cast<size_t>(kt_per_cold_w2) * 16ULL * sizeof(half));
    if (w2_u12_smem > 65536ULL || w2_36_smem > 65536ULL) {
        return false;
    }
    if (args.use_nt) dispatch_w100_impl<true>(args);
    else             dispatch_w100_impl<false>(args);
    return true;
#else
    (void)args;
    return false;
#endif
}

} // namespace hf::nemochonk::w100_moe
