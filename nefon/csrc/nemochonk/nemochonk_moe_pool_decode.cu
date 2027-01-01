#include "nemochonk_moe_pool_internal.cuh"

namespace hf::nemochonk {
namespace {

// BITS_MODE: 2 = 2b only, 3 = 3b only, 23 = {2b,3b} mixed (Aligned-REAM-448),
//            253 = {2.5b,3b} mixed (Core-v6), 0 = all {1..8, 15, 25, 35}b.
template <int BITS_MODE, bool NT, bool VARA2 = true, bool BIAS_FREE = false>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w1_fused_m1_kernel(
    const float* __restrict__ x_f32,                 // [1, L]
    const int32_t* __restrict__ topk_ids,            // [K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    static_assert(!BIAS_FREE || BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "BIAS_FREE requires uniform mul1 bits mode {2, 15, 215}");
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int nb   = blockIdx.x;  // 0 .. (FF >> 7) - 1
    const int pair = blockIdx.y;  // 0 .. K - 1
    if (pair >= K) return;

    const int e = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) return;

    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;
    const int nt       = (nb << 3) + warp;
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    // Prologue 2-bit weight prefetch BEFORE Step-A WHT-128 & __syncthreads()!
    // Prologue weight prefetch BEFORE Step-A WHT-128 & __syncthreads() (2b, 1.5b, 2.5b)!
    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            if constexpr (VARA2) {
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_hi);
            } else {
                const size_t kt_stride_2b = static_cast<size_t>(n_tiles) * 16ULL;
                const size_t lane_off_2b = ((lane >= 16) ? kt_stride_2b : 0ULL) + static_cast<size_t>(lane & 15);
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + lane_off_2b);
            }
        }
    }
    if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t* p15_wp = trellis_u32 + static_cast<size_t>(nt) * 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p15_wp + (p15 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p15_wp + ((p15 >> 5) & 31u));
        }
    }
    if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
            const uint32_t* p25_wp = trellis_u32 + static_cast<size_t>(nt) * 20ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p25_wp + (p0 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 5) & 31u));
            pre_reg2 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 15) & 31u));
            pre_reg3 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 20) & 31u));
        }
    }

    // Step A: Pre-rotate x_f32 with expert w1_suh + WHT-128 directly into LDS s_x[L]
    const int k_blks = L >> 7;
    for (int kb = warp; kb < k_blks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const float4 xf = *reinterpret_cast<const float4*>(x_f32 + col);
        const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
        const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
        *reinterpret_cast<uint2*>(s_x + col) = ov;
    }
    __syncthreads();

    // Step B: Single-pass EXL3 W1 GEMV over all L/16 k-tiles from LDS (zero partials!)
    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (BITS_MODE == 2) {
        nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 3) {
        nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 15) {
        nc_exl3_lds_tile_loop_m1<15, NT, true, true, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 15) {
            nc_exl3_lds_tile_loop_m1<15, NT, true, true, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        }
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            nc_exl3_lds_tile_loop_m1<25, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else {
        switch (ex.w1_bits) {
            case 1: nc_exl3_lds_tile_loop_m1<1, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 2: nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 3: nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 4: nc_exl3_lds_tile_loop_m1<4, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 5: nc_exl3_lds_tile_loop_m1<5, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 6: nc_exl3_lds_tile_loop_m1<6, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 8: nc_exl3_lds_tile_loop_m1<8, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 15: nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 25: nc_exl3_lds_tile_loop_m1<25, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 35: nc_exl3_lds_tile_loop_m1<35, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            default: break;
        }
    }

    // Step C: Reduce 4 lanes per output row into s_out[128]
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if ((lane & 3) == 0) {
        const int r = (warp << 4) + (lane >> 2);
        s_out[r]     = acc0;
        s_out[r + 8] = acc1;
    }
    __syncthreads();

    // Step D: Warp 0 runs WHT-128 + w1_svh + ClampedReLU2 + w2_suh + WHT-128 -> a1_rot
    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);
        if constexpr (BIAS_FREE) {
            const float xsum = nc_exl3_sum_x_u32_f16<true>(s_x_u32, L >> 1, lane);
            nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, xsum, lane);
        }

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
        const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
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
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
    }
}

// W40-A1: 2-tile-per-warp (2n) LDS-backed single-token loop for W1 decode.
// Each warp owns two adjacent 16-row tiles (nt0, nt0 + 1), covering 128 contiguous bytes (1 full
// gfx1100 cache line) per k-tile just like w2_splitk_2n_kernel.
template <int K_BITS, bool NT, bool HAS_PRE = false, bool VARA2 = true, bool DEEP15 = true,
          bool DEEP2_VARA = true, bool BIAS_FREE = false, bool NB_OUTER = false, int NB_WARPS = 4>
__device__ __forceinline__ void nc_exl3_lds_tile_loop_m1_2n(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int n_tiles,
    int nt0,
    int total_kt,
    int lane,
    float& acc0_0, float& acc1_0,
    float& acc0_1, float& acc1_1,
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u,
    int k_tiles_total = 0)
{
    static_assert(!NB_OUTER || K_BITS == 2 || K_BITS == 15);
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * static_cast<size_t>(TILE_U32);
    const uint32_t* xp = s_x_u32 + (lane & 3);

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2 || NB_OUTER) {
            auto consume_2n = [&](uint32_t lo0, uint32_t hi0, uint32_t lo1, uint32_t hi1) {
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                xp += 8;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
            };
            if constexpr (NB_OUTER) {
                // ---- Sprint-2A Part 2: N-Block-Outer granule staging (2.0 bpw W1 / dwordx4) ----
                // Mirrors the 1.5 bpw W2 reader: nt0 is even and nt0, nt0+1 share an n-block, so
                // their 8-k-tile granules are adjacent => 2 * GU = 256 u32 = 1024 B contiguous,
                // covered by 2 coalesced global_load_dwordx4 (32 lanes x 16 B) instead of 64
                // scattered global_load_dword, then replayed via ds_read2_b32 whose dword
                // immediates {0, TILE_U32} are compile-time constants.
                // NOTE: pre_reg0..3 (HAS_PRE) are deliberately unused here - the granule load
                // already fetches k-tile 0, so the caller's prefetch is simply redundant.
                constexpr int GU  = 8 * TILE_U32;   // 128 u32 = 512 B per 8-k-tile granule
                constexpr int PGU = 2 * GU;         // 256 u32 = 1024 B per (nt0, nt0+1) pair
                static_assert(GU == 32 * 4, "one 8-k-tile granule must be exactly 32 lanes x dwordx4");
                static_assert(TILE_U32 <= 255, "ds_read2_b32 dword immediate must fit 8 bits");
                // __align__(16) is REQUIRED: a plain __shared__ uint32_t[] is only 4-byte
                // aligned, but nc_u128 / ds_write_b128 need 16.
                __shared__ __align__(16) uint32_t s_nb1[NB_WARPS][2 * PGU];   // SW_SLOTS = 2
                uint32_t* const s_me = s_nb1[threadIdx.x >> 5];

                // total_kt % 8 == 0 is guaranteed by the K % 128 == 0 loader guard and this loop
                // always starts at k-tile 0 (no split-K), so every granule is complete.
                const int n_kg = total_kt >> 3;
                if (n_kg <= 0) return;

                auto stage = [&](int g) {
                    const uint32_t* src = trellis_u32 + nc_exl3_nblock_granule_u32_offset(
                        g << 3, nt0, k_tiles_total, TILE_U32);
                    uint32_t* dst = s_me + (g & 1) * PGU;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const nc_u128 v = *(reinterpret_cast<const nc_u128*>(src + h * GU) + lane);
                        *(reinterpret_cast<nc_u128*>(dst + h * GU) + lane) = v;
                    }
                };

                stage(0);
                for (int g = 0; g < n_kg; ++g) {
                    if (g + 1 < n_kg) stage(g + 1);   // prefetch the other slot (warp-private)
                    const uint32_t* __restrict__ s_cur = s_me + (g & 1) * PGU;
#pragma unroll
                    for (int t = 0; t < 8; t += 2) {
                        const uint32_t* b0 = s_cur + t * TILE_U32;
                        const uint32_t* b1 = b0 + GU;
                        const uint32_t l0a = b0[i_lo];
                        const uint32_t l0b = b0[i_lo + TILE_U32];
                        const uint32_t h0a = b0[i_hi];
                        const uint32_t h0b = b0[i_hi + TILE_U32];
                        const uint32_t l1a = b1[i_lo];
                        const uint32_t l1b = b1[i_lo + TILE_U32];
                        const uint32_t h1a = b1[i_hi];
                        const uint32_t h1b = b1[i_hi + TILE_U32];
                        consume_2n(l0a, h0a, l1a, h1a);
                        consume_2n(l0b, h0b, l1b, h1b);
                    }
                }
                return;
            }
            if constexpr (DEEP2_VARA) {
                if (total_kt >= 2) {
                    const uint32_t* wp1 = wp0 + TILE_U32;
                    uint32_t lo0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    uint32_t hi0_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    uint32_t lo1_0 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                    uint32_t hi1_0 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                    wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                    uint32_t lo0_1 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    uint32_t hi0_1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    uint32_t lo1_1 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                    uint32_t hi1_1 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                    wp0 += kt_stride;
                    for (int kt = 0; kt + 2 < total_kt; ++kt) {
                        const uint32_t* np1 = wp0 + TILE_U32;
                        const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                        const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                        const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                        const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                        wp0 += kt_stride;
                        consume_2n(lo0_0, hi0_0, lo1_0, hi1_0);
                        lo0_0 = lo0_1; hi0_0 = hi0_1; lo1_0 = lo1_1; hi1_0 = hi1_1;
                        lo0_1 = nlo0;  hi0_1 = nhi0;  lo1_1 = nlo1;  hi1_1 = nhi1;
                    }
                    consume_2n(lo0_0, hi0_0, lo1_0, hi1_0);
                    consume_2n(lo0_1, hi0_1, lo1_1, hi1_1);
                } else if (total_kt == 1) {
                    const uint32_t* wp1 = wp0 + TILE_U32;
                    consume_2n(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + i_lo),
                               HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + i_hi),
                               HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + i_lo),
                               HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + i_hi));
                }
            } else if (total_kt > 0) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t lo0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride;
                for (int kt = 0; kt + 1 < total_kt; ++kt) {
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                    const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                    wp0 += kt_stride;
                    consume_2n(lo0, hi0, lo1, hi1);
                    lo0 = nlo0; hi0 = nhi0; lo1 = nlo1; hi1 = nhi1;
                }
                consume_2n(lo0, hi0, lo1, hi1);
            }
            return;
        }
        (void)pre_reg1; (void)pre_reg2; (void)pre_reg3;
        auto consume_pair_2n = [&](uint32_t reg_val) {
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            xp += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };
        if (total_kt >= 2) {
            uint32_t reg0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            for (int kt = 0; kt + 2 < total_kt; ++kt) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
                wp0 += kt_stride;
                consume_pair_2n(reg0);
                reg0 = reg1; reg1 = reg2;
            }
            consume_pair_2n(reg0);
            consume_pair_2n(reg1);
        } else if (total_kt == 1) {
            consume_pair_2n(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + lane));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15_2n = [&](uint32_t r0_0, uint32_t r1_0, uint32_t r0_1, uint32_t r1_1) {
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            xp += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32<BIAS_FREE>(r0_0, r1_0, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_15bit_from_2u32<BIAS_FREE>(r0_1, r1_1, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };
        if constexpr (NB_OUTER) {
            for (int kt = 0; kt < total_kt; ++kt) {
                const auto* p = trellis_u32 + nc_exl3_nblock_u32_offset(kt, nt0, total_kt, TILE_U32);
                const auto* q = p + 8 * TILE_U32;
                consume_15_2n(nc_exl3_ld_weight_global<NT>(p + off0), nc_exl3_ld_weight_global<NT>(p + off1),
                              nc_exl3_ld_weight_global<NT>(q + off0), nc_exl3_ld_weight_global<NT>(q + off1));
            }
            return;
        }
        if constexpr (DEEP15) {
            if (total_kt >= 3) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t u0_1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t u1_1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t w0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t w1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t w0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t w1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride;
                for (int kt = 0; kt + 3 < total_kt; ++kt) {
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                    const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                    const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                    const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                    wp0 += kt_stride;
                    consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                    u0_0 = v0_0; u1_0 = v1_0; u0_1 = v0_1; u1_1 = v1_1;
                    v0_0 = w0_0; v1_0 = w1_0; v0_1 = w0_1; v1_1 = w1_1;
                    w0_0 = nu0_0; w1_0 = nu1_0; w0_1 = nu0_1; w1_1 = nu1_1;
                }
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                consume_15_2n(v0_0, v1_0, v0_1, v1_1);
                consume_15_2n(w0_0, w1_0, w0_1, w1_1);
            } else if (total_kt == 2) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t u0_1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t u1_1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                consume_15_2n(v0_0, v1_0, v0_1, v1_1);
            } else if (total_kt == 1) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                consume_15_2n(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0),
                              HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1),
                              HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0),
                              HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1));
            }
        } else if (total_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                wp0 += kt_stride;
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                u0_0 = nu0_0; u1_0 = nu1_0;
                u0_1 = nu0_1; u1_1 = nu1_1;
            }
            consume_15_2n(u0_0, u1_0, u0_1, u1_1);
        }
        return;
    }

    (void)pre_reg0; (void)pre_reg1; (void)pre_reg2; (void)pre_reg3;
    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < total_kt; ++kt) {
        const uint32_t x0 = xp[0];
        const uint32_t x1 = xp[4];
        xp += 8;
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0, lane, m5, m6, a0, a1, a2, a3);
        acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
        acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0 + TILE_U32, lane, m5, m6, a0, a1, a2, a3);
        acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
        acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        wp0 += kt_stride;
    }
}

template <int BITS_MODE, bool NT, bool VARA2 = true, bool BIAS_FREE = false, bool NB_OUTER = false,
          bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w1_fused_m1_2n_kernel(
    const float* __restrict__ x_f32,                 // [1, L]
    const int32_t* __restrict__ topk_ids,            // [K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    static_assert(!BIAS_FREE || BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "BIAS_FREE requires uniform mul1 bits mode {2, 15, 215}");
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int nb   = blockIdx.x;  // 0 .. (FF >> 7) - 1
    const int pair = blockIdx.y;  // 0 .. K - 1
    if (pair >= K) return;

    const int e = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) return;

    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;
    const int nt0      = (nb << 3) + (warp << 1);
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (!NB_OUTER && (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0)) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * 16ULL;
            if constexpr (VARA2) {
                const uint32_t* wp1 = wp0 + 16ULL;
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
            } else {
                pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
            }
        }
    }
    if constexpr (!NB_OUTER && (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0)) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t off0 = p15 & 31u;
            const uint32_t off1 = (p15 >> 5) & 31u;
            const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * 12ULL;
            const uint32_t* wp1 = wp0 + 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
        }
    }

    // Step A: Pre-rotate x_f32 with expert w1_suh + WHT-128 into LDS s_x[L] (4 warps)
    const int k_blks = L >> 7;
    for (int kb = warp; kb < k_blks; kb += 4) {
        const int col = (kb << 7) + (lane << 2);
        const float4 xf = *reinterpret_cast<const float4*>(x_f32 + col);
        const uint2 sv  = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_suh, static_cast<uint32_t>(col));
        const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
        *reinterpret_cast<uint2*>(s_x + col) = ov;
    }
    __syncthreads();

    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
    auto run_b = [&]<int B>() {
        constexpr bool USE_PRE = (B == 2 || B == 15);
        constexpr bool BF  = BIAS_FREE && (B == 2 || B == 15);
        constexpr bool NBO = NB_OUTER;
        nc_exl3_lds_tile_loop_m1_2n<B, NT, USE_PRE, VARA2, true, true, BF, NBO, 4>(
            trellis_u32, s_x_u32, n_tiles, nt0, total_kt, lane,
            acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3, total_kt);
    };
    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      run_b.template operator()<2>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       run_b.template operator()<2>();
        else if (ex.w1_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     run_b.template operator()<25>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w1_bits) {
            case 1: run_b.template operator()<1>(); break;
            case 2: run_b.template operator()<2>(); break;
            case 3: run_b.template operator()<3>(); break;
            case 4: run_b.template operator()<4>(); break;
            case 5: run_b.template operator()<5>(); break;
            case 6: run_b.template operator()<6>(); break;
            case 8: run_b.template operator()<8>(); break;
            case 15: run_b.template operator()<15>(); break;
            case 25: run_b.template operator()<25>(); break;
            case 35: run_b.template operator()<35>(); break;
            default: break;
        }
    }

    acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
    acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
    acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
    acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
    if ((lane & 3) == 0) {
        const int r = (warp << 5) + (lane >> 2);
        s_out[r]      = acc0_0;
        s_out[r + 8]  = acc1_0;
        s_out[r + 16] = acc0_1;
        s_out[r + 24] = acc1_1;
    }
    __syncthreads();

    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);
        if constexpr (BIAS_FREE) {
            const float xsum = nc_exl3_sum_x_u32_f16<true>(s_x_u32, L >> 1, lane);
            nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, xsum, lane);
        }

        const uint2 sv = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_svh, static_cast<uint32_t>(col));
        const uint2 du = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w2_suh, static_cast<uint32_t>(col));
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
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
    }
}

template <int BITS_MODE, bool NT, bool VARA2 = true, bool USE_PREROT = false,
          bool BIAS_FREE = false, bool NB_OUTER = false, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    const int32_t* __restrict__ num_uniq1,           // [1]
    const int32_t* __restrict__ uniq1_e,             // [total_pairs]
    const int32_t* __restrict__ uniq1_pair,          // [total_pairs]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L] when USE_PREROT=true
    bool persistent = false)
{
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int n_u  = *num_uniq1;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        const int u  = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb = persistent ? (tile - u * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u >= n_u) return;

        const int e    = uniq1_e[u];
        const int pair = uniq1_pair[u];
        if (e < 0 || e >= E) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt0 = (nb << 3) + (warp << 1);
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

        uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
        if constexpr (!NB_OUTER && (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0)) {
            if (BITS_MODE == 2 || ex.w1_bits == 2) {
                // Sprint-2A Part 3: these were hardcoded 16ULL / 12ULL. The values were correct
                // (16 == hf::exl3_tile_u32(2), 12 == hf::exl3_tile_u32(15), each inside a branch
                // already guarded on that width), but the literal hid that they are tile strides
                // and nt0 * TILE_U32 is the K-OUTER address of tile (0, nt0).
                constexpr size_t T2 = static_cast<size_t>(hf::exl3_tile_u32(2));
                const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * T2;
                if constexpr (VARA2) {
                    const uint32_t* wp1 = wp0 + T2;
                    const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                    const uint32_t i_hi = (i_lo + 15u) & 15u;
                    pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                    pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                } else {
                    pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
                }
            }
        }
        if constexpr (!NB_OUTER && (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0)) {
            if (BITS_MODE == 15 || ex.w1_bits == 15) {
                const uint32_t p15 = nc_pack_bf15_meta(lane);
                const uint32_t off0 = p15 & 31u;
                const uint32_t off1 = (p15 >> 5) & 31u;
                constexpr size_t T15 = static_cast<size_t>(hf::exl3_tile_u32(15));
                const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * T15;
                const uint32_t* wp1 = wp0 + T15;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            }
        }

        const int k_blks = L >> 7;
        if constexpr (USE_PREROT) {
            const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L));
            uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
            for (int kb = warp; kb < k_blks; kb += 4) {
                const int col_u2 = (kb << 5) + lane;
                dst_u2[col_u2] = __ldg(src_u2 + col_u2);
            }
        } else {
            const int tok = pair / K;
            const float* x_row = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L);
            for (int kb = warp; kb < k_blks; kb += 4) {
                const int col = (kb << 7) + (lane << 2);
                const float4 xf = *reinterpret_cast<const float4*>(x_row + col);
                const uint2 sv  = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_suh, static_cast<uint32_t>(col));
                const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
                *reinterpret_cast<uint2*>(s_x + col) = ov;
            }
        }
        __syncthreads();

        const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
        float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
        auto run_b = [&]<int B>() {
            constexpr bool USE_PRE = (B == 2 || B == 15);
            constexpr bool BF  = BIAS_FREE && (B == 2 || B == 15);
            constexpr bool NBO = NB_OUTER;
            nc_exl3_lds_tile_loop_m1_2n<B, NT, USE_PRE, VARA2, true, true, BF, NBO, 4>(
                trellis_u32, s_x_u32, n_tiles, nt0, total_kt, lane,
                acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3, total_kt);
        };
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w1_bits == 2)      run_b.template operator()<2>();
            else if (ex.w1_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w1_bits == 2)       run_b.template operator()<2>();
            else if (ex.w1_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w1_bits == 25)     run_b.template operator()<25>();
            else if (ex.w1_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w1_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }

        acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
        acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
        acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
        acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
        if ((lane & 3) == 0) {
            const int r = (warp << 5) + (lane >> 2);
            s_out[r]      = acc0_0;
            s_out[r + 8]  = acc1_0;
            s_out[r + 16] = acc0_1;
            s_out[r + 24] = acc1_1;
        }
        __syncthreads();

        if (warp == 0) {
            const int loc = lane << 2;
            const int col = (nb << 7) + loc;
            const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
            if constexpr (BIAS_FREE) {
                const float xsum = nc_exl3_sum_x_u32_f16<true>(s_x_u32, L >> 1, lane);
                nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, xsum, lane);
            }

            const uint2 sv = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_svh, static_cast<uint32_t>(col));
            const uint2 du = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w2_suh, static_cast<uint32_t>(col));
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
            *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
        }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

// Two-bucket cnt==1 W1 Kernel for M=2..8 verify: runs ONLY <MAX_M=1> (1.5 KiB s_x, s_out[128], 2-deep 2b prefetch, min VGPRs!).
template <int BITS_MODE, bool NT, bool VARA2 = true, bool USE_PREROT = false>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w1_fused_uniq1_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    const int32_t* __restrict__ num_uniq1,           // [1]
    const int32_t* __restrict__ uniq1_e,             // [total_pairs]
    const int32_t* __restrict__ uniq1_pair,          // [total_pairs]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L] when USE_PREROT=true
    bool persistent = false)
{
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int n_u  = *num_uniq1;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        const int u  = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb = persistent ? (tile - u * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u >= n_u) return;

        const int e    = uniq1_e[u];
        const int pair = uniq1_pair[u];
        if (e < 0 || e >= E) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt = (nb << 3) + warp;
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    // Prologue weight prefetch BEFORE Step-A WHT-128 & __syncthreads() (2b, 1.5b, 2.5b)!
    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            if constexpr (VARA2) {
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_hi);
            } else {
                const size_t kt_stride_2b = static_cast<size_t>(n_tiles) * 16ULL;
                const size_t lane_off_2b = ((lane >= 16) ? kt_stride_2b : 0ULL) + static_cast<size_t>(lane & 15);
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + lane_off_2b);
            }
        }
    }
    if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t* p15_wp = trellis_u32 + static_cast<size_t>(nt) * 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p15_wp + (p15 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p15_wp + ((p15 >> 5) & 31u));
        }
    }
    if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
            const uint32_t* p25_wp = trellis_u32 + static_cast<size_t>(nt) * 20ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p25_wp + (p0 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 5) & 31u));
            pre_reg2 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 15) & 31u));
            pre_reg3 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 20) & 31u));
        }
    }

    const int k_blks = L >> 7;
    if constexpr (USE_PREROT) {
        const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L));
        uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
        for (int kb = warp; kb < k_blks; kb += 8) {
            const int col_u2 = (kb << 5) + lane;
            dst_u2[col_u2] = __ldg(src_u2 + col_u2);
        }
    } else {
        const int tok = pair / K;
        const float* x_row = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L);
        for (int kb = warp; kb < k_blks; kb += 8) {
            const int col = (kb << 7) + (lane << 2);
            const float4 xf = *reinterpret_cast<const float4*>(x_row + col);
            const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
            const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
            *reinterpret_cast<uint2*>(s_x + col) = ov;
        }
    }
    __syncthreads();

    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (BITS_MODE == 2) {
        nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 3) {
        nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 15) {
        nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        else if (ex.w1_bits == 15) nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     nc_exl3_lds_tile_loop_m1<25, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else {
        switch (ex.w1_bits) {
            case 1: nc_exl3_lds_tile_loop_m1<1, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 2: nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 3: nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 4: nc_exl3_lds_tile_loop_m1<4, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 5: nc_exl3_lds_tile_loop_m1<5, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 6: nc_exl3_lds_tile_loop_m1<6, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 8: nc_exl3_lds_tile_loop_m1<8, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 15: nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 25: nc_exl3_lds_tile_loop_m1<25, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 35: nc_exl3_lds_tile_loop_m1<35, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            default: break;
        }
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if ((lane & 3) == 0) {
        const int r = (warp << 4) + (lane >> 2);
        s_out[r]     = acc0;
        s_out[r + 8] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
        const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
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
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
    }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

// Fused Batched Grouped W1 Kernel for M=2..8 MTP verify:
// Loads & dequantizes W1 trellis ONCE for all cnt <= MAX_M tokens routing to unique expert e!
template <int BITS_MODE, int MAX_M, bool NT = false, bool VARA2 = true, bool USE_PREROT = false, bool BIAS_FREE = false>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w1_fused_grouped_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L] when USE_PREROT=true
    bool persistent = false)
{
    static_assert(!BIAS_FREE || BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "BIAS_FREE requires uniform mul1 bits mode {2, 15, 215}");
    extern __shared__ half s_x[]; // [MAX_M * L]
    __shared__ float s_out[MAX_M][128];

    const int n_u  = *plan.num_uniq;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int n_tiles  = FF >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        int total_kt = L >> 4;
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1100__)
        // Keep per-bit loop bounds local to this tile instead of live across the 10-way dispatch.
        if constexpr (BITS_MODE == 0 && !USE_PREROT && MAX_M >= 4)
            asm volatile("" : "+s"(total_kt));
#endif
        const int u_raw = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb    = persistent ? (tile - u_raw * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u_raw >= n_u) return;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        if (e < 0 || e >= E || cnt <= 0) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt = (nb << 3) + warp;
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    // Prologue 2-bit weight prefetch BEFORE Step-A WHT-128 & __syncthreads()!
    // Prologue weight prefetch BEFORE Step-A WHT-128 & __syncthreads() (2b, 1.5b, 2.5b)!
    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            if constexpr (VARA2) {
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_hi);
            } else {
                const size_t kt_stride_2b = static_cast<size_t>(n_tiles) * 16ULL;
                const size_t lane_off_2b = ((lane >= 16) ? kt_stride_2b : 0ULL) + static_cast<size_t>(lane & 15);
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + lane_off_2b);
            }
        }
    }
    if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t* p15_wp = trellis_u32 + static_cast<size_t>(nt) * 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p15_wp + (p15 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p15_wp + ((p15 >> 5) & 31u));
        }
    }
    if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
            const uint32_t* p25_wp = trellis_u32 + static_cast<size_t>(nt) * 20ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p25_wp + (p0 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 5) & 31u));
            pre_reg2 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 15) & 31u));
            pre_reg3 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 20) & 31u));
        }
    }

    int32_t pair_ids_buf[MAX_M <= 4 ? MAX_M : 1];
    const int32_t* u_pairs = plan.uniq_pairs + u * EXL3_GRP_MAX_M;
    if constexpr (MAX_M <= 4) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            pair_ids_buf[m] = (m < cnt) ? u_pairs[m] : 0;
        }
    }
    auto get_pair = [&](int m) -> int32_t {
        if constexpr (MAX_M <= 4) return pair_ids_buf[m];
        else                      return u_pairs[m];
    };

    // Step A: Load pre-rotated x_rot_pairs[pair_m] OR rotate x_f32[tok_m] collaboratively into LDS s_x[m * L]
    const int k_blks = L >> 7;
    const int total_blks = cnt * k_blks;
    if constexpr (USE_PREROT) {
        const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs);
        uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
        const int row_u2 = L >> 2;
        for (int idx = warp; idx < total_blks; idx += 8) {
            const int m   = idx / k_blks;
            const int kb  = idx - m * k_blks;
            const int col_u2 = (kb << 5) + lane;
            dst_u2[m * row_u2 + col_u2] = __ldg(
                src_u2 + static_cast<size_t>(get_pair(m)) * static_cast<size_t>(row_u2) + col_u2);
        }
    } else {
        for (int idx = warp; idx < total_blks; idx += 8) {
            const int m   = idx / k_blks;
            const int kb  = idx - m * k_blks;
            const int tok = get_pair(m) / K;
            const int col = (kb << 7) + (lane << 2);

            const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
            const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
            const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
            *reinterpret_cast<uint2*>(s_x + m * L + col) = ov;
        }
    }
    __syncthreads();

    // Step B: Single-pass EXL3 W1 GEMV reusing w1_trellis across all cnt tokens
    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
    const int x_stride_u32  = L >> 1;

    float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    if (cnt == 1) {
        if constexpr (BITS_MODE == 2) {
            nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
        } else if constexpr (BITS_MODE == 3) {
            nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]);
        } else if constexpr (BITS_MODE == 15) {
            nc_exl3_lds_tile_loop_m1<15, NT, true, true, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
        } else if constexpr (BITS_MODE == 23) {
            if (ex.w1_bits == 2)      nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
            else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]);
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w1_bits == 2)       nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
            else if (ex.w1_bits == 15) nc_exl3_lds_tile_loop_m1<15, NT, true, true, BIAS_FREE>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w1_bits == 25)     nc_exl3_lds_tile_loop_m1<25, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1, pre_reg2, pre_reg3);
            else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]);
        } else {
            switch (ex.w1_bits) {
                case 1: nc_exl3_lds_tile_loop_m1<1, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 2: nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1); break;
                case 3: nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 4: nc_exl3_lds_tile_loop_m1<4, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 5: nc_exl3_lds_tile_loop_m1<5, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 6: nc_exl3_lds_tile_loop_m1<6, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 8: nc_exl3_lds_tile_loop_m1<8, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 15: nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1); break;
                case 25: nc_exl3_lds_tile_loop_m1<25, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 35: nc_exl3_lds_tile_loop_m1<35, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                default: break;
            }
        }
    } else if constexpr (BITS_MODE == 2) {
        nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 3) {
        nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 15) {
        nc_exl3_lds_tile_loop_grouped<15, MAX_M, NT, true, true, BIAS_FREE>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 15) {
            nc_exl3_lds_tile_loop_grouped<15, MAX_M, NT, true, true, BIAS_FREE>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        }
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            nc_exl3_lds_tile_loop_grouped<25, MAX_M, NT, true>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else {
        switch (ex.w1_bits) {
            case 1: nc_exl3_lds_tile_loop_grouped<1, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 2: nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 3: nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 4: nc_exl3_lds_tile_loop_grouped<4, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 5: nc_exl3_lds_tile_loop_grouped<5, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 6: nc_exl3_lds_tile_loop_grouped<6, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 8: nc_exl3_lds_tile_loop_grouped<8, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 15: nc_exl3_lds_tile_loop_grouped<15, MAX_M, NT, true>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 25: nc_exl3_lds_tile_loop_grouped<25, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 35: nc_exl3_lds_tile_loop_grouped<35, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            default: break;
        }
    }

    // Step C: Reduce all cnt tokens into s_out[m][128]
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < cnt) {
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 1);
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 2);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 1);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 2);
            if ((lane & 3) == 0) {
                const int r = (warp << 4) + (lane >> 2);
                s_out[m][r]     = acc0[m];
                s_out[m][r + 8] = acc1[m];
            }
        }
    }
    __syncthreads();

    // Step D: Warps 0..cnt-1 in parallel run WHT-128 + w1_svh + ClampedReLU2 + w2_suh + WHT-128 -> a1_rot[pair_m]
    if (warp < cnt) {
        const int m   = warp;
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[m][loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);
        if constexpr (BIAS_FREE) {
            const float xsum = nc_exl3_sum_x_u32_f16<true>(s_x_u32 + m * x_stride_u32, x_stride_u32, lane);
            nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, xsum, lane);
        }

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
        const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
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
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(get_pair(m)) * static_cast<size_t>(FF) + col) = ov;
    }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

// W42-1 / W64: 2-tile-per-warp (2n) exact-CNT LDS-backed tile loop for W1 grouped decode (CNT in 1..EXL3_GRP_MAX_M).
// Keeps 1-deep prefetch on 2b (VARA2) and 1.5b; for CNT > 4 clamps m to cnt so dynamic s_x sized for grp_max_m < CNT stays in-bounds.
template <int K_BITS, int CNT, bool NT = false, bool HAS_PRE = false, bool VARA2 = true, bool BIAS_FREE = false, bool NB_OUTER = false>
__device__ __forceinline__ void nc_exl3_lds_tile_loop_exact_2n(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int x_stride_u32,
    int n_tiles,
    int nt0,
    int total_kt,
    int lane,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u,
    int cnt = CNT)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    static_assert(!NB_OUTER || K_BITS == 2 || K_BITS == 15);
    const size_t kt_stride = NB_OUTER ? TILE_U32 : static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* wp0 = trellis_u32 +
        nc_exl3_tile_u32_offset<NB_OUTER>(0, nt0, n_tiles, total_kt, TILE_U32);
    constexpr int nt1_delta = (NB_OUTER ? 8 : 1) * TILE_U32;
    int x_off = (lane & 3);

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        r0_0[m] = acc0_0[m]; r1_0[m] = acc1_0[m];
        r0_1[m] = acc0_1[m]; r1_1[m] = acc1_1[m];
    }

    // Reuse 4 decoded registers sequentially across tile 0 then tile 1 (-4 VGPRs vs holding 8).
    auto dot_1t = [&](float (&a0_arr)[CNT], float (&a1_arr)[CNT],
                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const int rm = (CNT <= 4) ? m : ((m < cnt) ? m : 0);
            const uint32_t* xp = s_x_u32 + rm * x_stride_u32 + off;
            const uint32_t b0 = xp[0];
            const uint32_t b1 = xp[4];
            a0_arr[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, a0_arr[m]));
            a1_arr[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, a1_arr[m]));
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (total_kt > 0) {
                const uint32_t* wp1 = wp0 + nt1_delta;
                uint32_t lo0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride;
                for (int kt = 0; kt + 1 < total_kt; ++kt) {
                    const uint32_t* np1 = wp0 + nt1_delta;
                    const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                    const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                    wp0 += nc_exl3_fetch_step<NB_OUTER>(kt_stride, total_kt - kt - 1);
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0, a1, a2, a3);
                    dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0, a1, a2, a3);
                    dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
                    x_off += 8;
                    lo0 = nlo0; hi0 = nhi0; lo1 = nlo1; hi1 = nhi1;
                }
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0, a1, a2, a3);
                dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0, a1, a2, a3);
                dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
            }
        } else {
            (void)pre_reg1; (void)pre_reg2; (void)pre_reg3;
            auto consume_pair_2n = [&](uint32_t reg_val) {
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
                x_off += 8;
            };
            if (total_kt >= 2) {
                uint32_t reg0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane)); wp0 += kt_stride;
                uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane)); wp0 += kt_stride;
                for (int kt = 0; kt + 2 < total_kt; ++kt) {
                    const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane));
                    wp0 += nc_exl3_fetch_step<NB_OUTER>(kt_stride, total_kt - kt - 2);
                    consume_pair_2n(reg0);
                    reg0 = reg1; reg1 = reg2;
                }
                consume_pair_2n(reg0);
                consume_pair_2n(reg1);
            } else if (total_kt == 1) {
                consume_pair_2n(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane)));
            }
        }
    } else if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        if (total_kt > 0) {
            const uint32_t* wp1 = wp0 + nt1_delta;
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t* np1 = wp0 + nt1_delta;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                wp0 += nc_exl3_fetch_step<NB_OUTER>(kt_stride, total_kt - kt - 1);
                uint32_t a0, a1, a2, a3;
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_0, u1_0, sh, a0, a1, a2, a3);
                dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_1, u1_1, sh, a0, a1, a2, a3);
                dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
                x_off += 8;
                u0_0 = nu0_0; u1_0 = nu1_0; u0_1 = nu0_1; u1_1 = nu1_1;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_0, u1_0, sh, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_1, u1_1, sh, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
        }
    } else if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (total_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
            uint32_t u2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx1);
            uint32_t u2_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx2);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
                const uint32_t nu2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx1);
                const uint32_t nu2_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx2);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0, a1, a2, a3);
                dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0, a1, a2, a3);
                dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
                x_off += 8;
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0; u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
        }
    } else if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (total_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0, u1_0, u2_0, u3_0, u0_1, u1_1, u2_1, u3_1;
            fetch_25(wp0, u0_0, u1_0, u2_0, u3_0);
            fetch_25(wp1, u0_1, u1_1, u2_1, u3_1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t* np1 = wp0 + TILE_U32;
                uint32_t nu0_0, nu1_0, nu2_0, nu3_0, nu0_1, nu1_1, nu2_1, nu3_1;
                fetch_25(wp0, nu0_0, nu1_0, nu2_0, nu3_0);
                fetch_25(np1, nu0_1, nu1_1, nu2_1, nu3_1);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0, a1, a2, a3);
                dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0, a1, a2, a3);
                dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
                x_off += 8;
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0; u3_0 = nu3_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1; u3_1 = nu3_1;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
        }
    } else {
        (void)pre_reg0; (void)pre_reg1; (void)pre_reg2; (void)pre_reg3;
        const hf::Dq5LaneMeta m5(lane);
        const hf::Dq6LaneMeta m6(lane);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t a0, a1, a2, a3;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0, lane, m5, m6, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0 + TILE_U32, lane, m5, m6, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
            x_off += 8;
            wp0 += kt_stride;
        }
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        acc0_0[m] = r0_0[m]; acc1_0[m] = r1_0[m];
        acc0_1[m] = r0_1[m]; acc1_1[m] = r1_1[m];
    }
}

// W42-1: 128-thread (4 warps x 2 tiles = 128 cols/CTA) 2n grouped W1 kernel for M=2..4 verify/batch.
// Keeps full grid (FF >> 7, num_uniq_m), 128 B full cache lines per warp, and <= 96 VGPRs (16 w/S).
template <int BITS_MODE, int MAX_M, bool NT = false, bool VARA2 = true, bool USE_PREROT = false,
          bool BIAS_FREE = false, bool NB_OUTER = false, bool TUNED = false, bool V2 = false,
          bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(128, (TUNED && MAX_M <= 4) ? 16 : 1)
void nemochonk_exl3_moe_w1_fused_grouped_2n_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L] when USE_PREROT=true
    bool persistent = false)
{
    static_assert(MAX_M >= 2 && MAX_M <= EXL3_GRP_MAX_M, "w1_fused_grouped_2n supports MAX_M in 2..EXL3_GRP_MAX_M");
    static_assert(!BIAS_FREE || BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "BIAS_FREE requires uniform mul1 bits mode {2, 15, 215}");
    extern __shared__ half s_x[]; // [MAX_M * L]
    __shared__ float s_out[MAX_M][128];

    const int n_u  = *plan.num_uniq;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        const int u_raw = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb    = persistent ? (tile - u_raw * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u_raw >= n_u) return;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        if (e < 0 || e >= E || cnt <= 0) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt0 = (nb << 3) + (warp << 1);
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

        uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
        const int32_t* u_pairs = plan.uniq_pairs + u * EXL3_GRP_MAX_M;

        // Step A: Load pre-rotated x_rot_pairs[pair_m] OR rotate x_f32[tok_m] into LDS s_x[m * L] (4 warps)
        // Reads pair ids on-demand in Step A & Step D so pair_ids[MAX_M] never stays live across Step B.
        // For V2, swizzle each 8-word k-tile via swz(k) = ((k & 3) << 1) | (k >> 2) using one XOR-2
        // warp shuffle so Step B reads (w[l4], w[l4+4]) with one conflict-free ds_load_b64 per token.
        // For V2, stage s_x BEFORE issuing trellis prefetch4_v2 so s_x store doesn't wait on GDDR6 vmcnt.
        auto stage_sx = [&]() {
            const int k_blks = L >> 7;
            const int total_blks = cnt * k_blks;
            if constexpr (USE_PREROT) {
                const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs);
                uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
                const int row_u2 = L >> 2;
                for (int idx = warp; idx < total_blks; idx += 4) {
                    const int m   = idx / k_blks;
                    const int kb  = idx - m * k_blks;
                    const int col_u2 = (kb << 5) + lane;
                    const uint2 v = __ldg(
                        src_u2 + static_cast<size_t>(u_pairs[m]) * static_cast<size_t>(row_u2) + col_u2);
                    if constexpr (V2) {
                        const uint32_t ex_w = (lane & 2) ? v.x : v.y;
                        const uint32_t mate = __shfl_xor_sync(0xFFFFFFFFu, ex_w, 2);
                        const uint2 swz_v = (lane & 2) ? make_uint2(mate, v.y) : make_uint2(v.x, mate);
                        const int dst_col_u2 = (col_u2 & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);
                        dst_u2[m * row_u2 + dst_col_u2] = swz_v;
                    } else {
                        dst_u2[m * row_u2 + col_u2] = v;
                    }
                }
            } else {
                for (int idx = warp; idx < total_blks; idx += 4) {
                    const int m   = idx / k_blks;
                    const int kb  = idx - m * k_blks;
                    const int tok = u_pairs[m] / K;
                    const int col = (kb << 7) + (lane << 2);
                    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
                    const uint2 sv  = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_suh, static_cast<uint32_t>(col));
                    const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
                    const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
                    if constexpr (V2) {
                        const uint32_t ex_w = (lane & 2) ? ov.x : ov.y;
                        const uint32_t mate = __shfl_xor_sync(0xFFFFFFFFu, ex_w, 2);
                        const uint2 swz_v = (lane & 2) ? make_uint2(mate, ov.y) : make_uint2(ov.x, mate);
                        const int col_u2 = (kb << 5) + lane;
                        const int dst_col_u2 = (col_u2 & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);
                        reinterpret_cast<uint2*>(s_x)[m * (L >> 2) + dst_col_u2] = swz_v;
                    } else {
                        *reinterpret_cast<uint2*>(s_x + m * L + col) = ov;
                    }
                }
            }
        };

        if constexpr (V2) {
            stage_sx();
        }
        if constexpr (TUNED && !NB_OUTER && (BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215)) {
            if (BITS_MODE == 2 || ex.w1_bits == 2) {
                constexpr size_t T2 = static_cast<size_t>(hf::exl3_tile_u32(2));
                const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * T2;
                if constexpr (V2) {
                    nc_exl3_prefetch4_pair_2n_v2<2, NT>(wp0, static_cast<size_t>(n_tiles) * T2, total_kt, lane,
                                                        pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                } else {
                    nc_exl3_prefetch4_pair_2n<2, NT>(wp0, static_cast<size_t>(n_tiles) * T2, total_kt, lane,
                                                     pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                }
            } else if (BITS_MODE == 15 || ex.w1_bits == 15) {
                constexpr size_t T15 = static_cast<size_t>(hf::exl3_tile_u32(15));
                const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * T15;
                if constexpr (V2) {
                    nc_exl3_prefetch4_pair_2n_v2<15, NT>(wp0, static_cast<size_t>(n_tiles) * T15, total_kt, lane,
                                                         pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                } else {
                    nc_exl3_prefetch4_pair_2n<15, NT>(wp0, static_cast<size_t>(n_tiles) * T15, total_kt, lane,
                                                      pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                }
            }
        } else {
        if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
            if (BITS_MODE == 2 || ex.w1_bits == 2) {
                // Hoisted tile zero must use the same layout as the pipelined reads.
                constexpr size_t T2 = static_cast<size_t>(hf::exl3_tile_u32(2));
                const uint32_t* wp0 = trellis_u32 + nc_exl3_tile_u32_offset<NB_OUTER>(0, nt0, n_tiles, total_kt, T2);
                if constexpr (VARA2) {
                    const uint32_t* wp1 = wp0 + (NB_OUTER ? 8 : 1) * T2;
                    const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                    const uint32_t i_hi = (i_lo + 15u) & 15u;
                    pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                    pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                } else {
                    pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane));
                }
            }
        }
        if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
            if (BITS_MODE == 15 || ex.w1_bits == 15) {
                const uint32_t p15 = nc_pack_bf15_meta(lane);
                const uint32_t off0 = p15 & 31u;
                const uint32_t off1 = (p15 >> 5) & 31u;
                constexpr size_t T15 = static_cast<size_t>(hf::exl3_tile_u32(15));
                const uint32_t* wp0 = trellis_u32 + nc_exl3_tile_u32_offset<NB_OUTER>(0, nt0, n_tiles, total_kt, T15);
                const uint32_t* wp1 = wp0 + (NB_OUTER ? 8 : 1) * T15;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            }
        }
        }
        if constexpr (!V2) {
            stage_sx();
        }
        __syncthreads();

        const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
        const int x_stride_u32  = L >> 1;

        float acc0_0[MAX_M], acc1_0[MAX_M], acc0_1[MAX_M], acc1_1[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
            acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
        }

        auto run_bits = [&]<int B>() {
            constexpr bool USE_PRE = (B == 2 || B == 15);
            constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
            if constexpr (TUNED && !NB_OUTER && (B == 2 || B == 15)) {
                if constexpr (V2) {
                    if (cnt == 1) {
                        nc_exl3_splitk_tile_loop_2n_v2<B, 1, NT, true, BF, true, 4, true, true, true>(
                            trellis_u32, s_x_u32, nullptr, 1, L, n_tiles, nt0, 0, total_kt, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                    } else if (cnt == 2) {
                        nc_exl3_splitk_tile_loop_2n_v2<B, 2, NT, true, BF, true, 4, true, true, true>(
                            trellis_u32, s_x_u32, nullptr, 2, L, n_tiles, nt0, 0, total_kt, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                    } else if constexpr (MAX_M >= 3) {
                        if (cnt == 3) {
                            nc_exl3_splitk_tile_loop_2n_v2<B, 3, NT, true, BF, true, 4, true, true, true>(
                                trellis_u32, s_x_u32, nullptr, 3, L, n_tiles, nt0, 0, total_kt, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                        } else if constexpr (MAX_M >= 4) {
                            if (cnt == 4) {
                                nc_exl3_splitk_tile_loop_2n_v2<B, 4, NT, true, BF, true, 4, true, true, true>(
                                    trellis_u32, s_x_u32, nullptr, 4, L, n_tiles, nt0, 0, total_kt, lane,
                                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                            } else if constexpr (MAX_M > 4) {
                                nc_exl3_splitk_tile_loop_2n_v2<B, MAX_M, NT, true, BF, true, 4, true, false, true>(
                                    trellis_u32, s_x_u32, nullptr, cnt, L, n_tiles, nt0, 0, total_kt, lane,
                                    acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                            }
                        }
                    }
                } else if (cnt == 1) {
                    nc_exl3_splitk_tile_loop_2n_tuned<B, 1, NT, true, BF, true>(
                        trellis_u32, s_x_u32, nullptr, 1, L, n_tiles, nt0, 0, total_kt, lane,
                        acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                } else if (cnt == 2) {
                    nc_exl3_splitk_tile_loop_2n_tuned<B, 2, NT, true, BF, true>(
                        trellis_u32, s_x_u32, nullptr, 2, L, n_tiles, nt0, 0, total_kt, lane,
                        acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                } else if constexpr (MAX_M >= 3) {
                    if (cnt == 3) {
                        nc_exl3_splitk_tile_loop_2n_tuned<B, 3, NT, true, BF, true>(
                            trellis_u32, s_x_u32, nullptr, 3, L, n_tiles, nt0, 0, total_kt, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                    } else if constexpr (MAX_M >= 4) {
                        if (cnt == 4) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, 4, NT, true, BF, true>(
                                trellis_u32, s_x_u32, nullptr, 4, L, n_tiles, nt0, 0, total_kt, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                        } else if constexpr (MAX_M > 4) {
                            nc_exl3_splitk_tile_loop_2n_tuned<B, MAX_M, NT, true, BF, true>(
                                trellis_u32, s_x_u32, nullptr, cnt, L, n_tiles, nt0, 0, total_kt, lane,
                                acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                        }
                    }
                }
                return;
            }
            if (cnt == 1) {
                if constexpr (NB_OUTER) {
                    nc_exl3_lds_tile_loop_exact_2n<B, 1, NT, USE_PRE, VARA2, BF, true>(
                        trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt0, total_kt, lane,
                        acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                } else {
                    nc_exl3_lds_tile_loop_m1_2n<B, NT, USE_PRE, VARA2, false, false, BF>(
                        trellis_u32, s_x_u32, n_tiles, nt0, total_kt, lane,
                        acc0_0[0], acc1_0[0], acc0_1[0], acc1_1[0],
                        pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                }
            } else if (cnt == 2) {
                nc_exl3_lds_tile_loop_exact_2n<B, 2, NT, USE_PRE, VARA2, BF, NB_OUTER>(
                    trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt0, total_kt, lane,
                    acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
            } else if constexpr (MAX_M >= 3) {
                if (cnt == 3) {
                    nc_exl3_lds_tile_loop_exact_2n<B, 3, NT, USE_PRE, VARA2, BF, NB_OUTER>(
                        trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt0, total_kt, lane,
                        acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                } else if constexpr (MAX_M >= 4) {
                    if (cnt == 4) {
                        nc_exl3_lds_tile_loop_exact_2n<B, 4, NT, USE_PRE, VARA2, BF, NB_OUTER>(
                            trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt0, total_kt, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
                    } else if constexpr (MAX_M > 4) {
                        nc_exl3_lds_tile_loop_exact_2n<B, MAX_M, NT, USE_PRE, VARA2, BF, NB_OUTER>(
                            trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt0, total_kt, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3, cnt);
                    }
                }
            }
        };
        if constexpr (BITS_MODE == 2)      run_bits.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_bits.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_bits.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w1_bits == 2)      run_bits.template operator()<2>();
            else if (ex.w1_bits == 3) run_bits.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w1_bits == 2)       run_bits.template operator()<2>();
            else if (ex.w1_bits == 15) run_bits.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w1_bits == 25)     run_bits.template operator()<25>();
            else if (ex.w1_bits == 3) run_bits.template operator()<3>();
        } else {
            switch (ex.w1_bits) {
                case 1: run_bits.template operator()<1>(); break;
                case 2: run_bits.template operator()<2>(); break;
                case 3: run_bits.template operator()<3>(); break;
                case 4: run_bits.template operator()<4>(); break;
                case 5: run_bits.template operator()<5>(); break;
                case 6: run_bits.template operator()<6>(); break;
                case 8: run_bits.template operator()<8>(); break;
                case 15: run_bits.template operator()<15>(); break;
                case 25: run_bits.template operator()<25>(); break;
                case 35: run_bits.template operator()<35>(); break;
                default: break;
            }
        }

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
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
        __syncthreads();

        // Step D: Warps 0..3 cover all cnt <= MAX_M tokens in parallel (128 cols each)
        for (int m = warp; m < cnt; m += 4) {
            const int loc = lane << 2;
            const int col = (nb << 7) + loc;
            const float4 f = *reinterpret_cast<const float4*>(&s_out[m][loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
            if constexpr (BIAS_FREE) {
                const float xsum = nc_exl3_sum_x_u32_f16<true>(s_x_u32 + m * x_stride_u32, x_stride_u32, lane);
                nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, xsum, lane);
            }

            const uint2 sv = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_svh, static_cast<uint32_t>(col));
            const uint2 du = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w2_suh, static_cast<uint32_t>(col));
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
            if constexpr (MAX_M <= 4) break;
        }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

// Wave-85 T4: Pipelined raw_buffer_load_b32 4-deep clamped-soffset ring W1 2n kernel.
// Keeps prefetch4_pair_2n_v2 BEFORE stage_sx() + nc_exl3_lds_sync() (full cold-start DRAM overlap),
// linear s_x staging (no shfl_xor), hoisted ds_bpermute addresses, and single-slot refill.
template <int BITS_MODE, int MAX_M, bool NT = true, bool VARA2 = true, bool USE_PREROT = true,
          bool BIAS_FREE = false, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(128, (MAX_M <= 6) ? 16 : 1)
void w85_exl3_moe_w1_fused_grouped_2n_pipe_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L]
    bool persistent = false)
{
    static_assert(MAX_M >= 2 && MAX_M <= 6, "w85 w1 pipe supports MAX_M in 2..6");
    static_assert(BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "w85 w1 pipe supports uniform mul1 bits mode {2, 15, 215}");
    extern __shared__ half s_x[]; // [MAX_M * L]
    __shared__ float s_out[MAX_M][128];

    const int n_u  = *plan.num_uniq;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        const int u_raw = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb    = persistent ? (tile - u_raw * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u_raw >= n_u) return;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        if (e < 0 || e >= E || cnt <= 0) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt0 = (nb << 3) + (warp << 1);
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));
        const int32_t* u_pairs = plan.uniq_pairs + u * EXL3_GRP_MAX_M;

        {
            const int k_blks = L >> 7;
            const int total_blks = cnt * k_blks;
            if constexpr (USE_PREROT) {
                const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs);
                uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
                const int row_u2 = L >> 2;
                for (int idx = warp; idx < total_blks; idx += 4) {
                    const int m      = idx / k_blks;
                    const int kb     = idx - m * k_blks;
                    const int col_u2 = (kb << 5) + lane;
                    dst_u2[m * row_u2 + col_u2] = __ldg(
                        src_u2 + static_cast<size_t>(u_pairs[m]) * static_cast<size_t>(row_u2) + col_u2);
                }
            } else {
                for (int idx = warp; idx < total_blks; idx += 4) {
                    const int m   = idx / k_blks;
                    const int kb  = idx - m * k_blks;
                    const int tok = u_pairs[m] / K;
                    const int col = (kb << 7) + (lane << 2);
                    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
                    const uint2 sv  = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_suh, static_cast<uint32_t>(col));
                    const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
                    const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
                    *reinterpret_cast<uint2*>(s_x + m * L + col) = ov;
                }
            }
        }
        nc_exl3_lds_sync();

        const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
        const int x_stride_u32  = L >> 1;

        float acc0_0[MAX_M], acc1_0[MAX_M], acc0_1[MAX_M], acc1_1[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
            acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
        }

        // Issue the 4-slot trellis ring load directly inside the tile loop (HAS_PRE=false)
        // so SIInsertWaitcnt proves strict FIFO order (vmcnt(3) per slot, 0 vmcnt(0) in steady loop!).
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
            } else if constexpr (MAX_M >= 3) {
                if (cnt == 3) {
                    w85_exl3_splitk_tile_loop_2n_pipe<B, 3, NT, BF, false>(
                        trellis_u32, s_x_u32, 3, n_tiles, nt0, total_kt, lane,
                        acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
                } else if constexpr (MAX_M >= 4) {
                    if (cnt == 4) {
                        w85_exl3_splitk_tile_loop_2n_pipe<B, 4, NT, BF, false>(
                            trellis_u32, s_x_u32, 4, n_tiles, nt0, total_kt, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
                    } else if constexpr (MAX_M > 4) {
                        w85_exl3_splitk_tile_loop_2n_pipe<B, MAX_M, NT, BF, false>(
                            trellis_u32, s_x_u32, cnt, n_tiles, nt0, total_kt, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, x_stride_u32, 0u, 0u, 0u, 0u);
                    }
                }
            }
        };
        if constexpr (BITS_MODE == 2)       run_bits.template operator()<2>();
        else if constexpr (BITS_MODE == 15) run_bits.template operator()<15>();
        else {
            if (ex.w1_bits == 2)       run_bits.template operator()<2>();
            else if (ex.w1_bits == 15) run_bits.template operator()<15>();
        }

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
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
                const float xsum = nc_exl3_sum_x_u32_f16<true>(s_x_u32 + m * x_stride_u32, x_stride_u32, lane);
                nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, xsum, lane);
            }

            const uint2 sv = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_svh, static_cast<uint32_t>(col));
            const uint2 du = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w2_suh, static_cast<uint32_t>(col));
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
            if constexpr (MAX_M <= 4) break;
        }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

template <int BITS_MODE = 0, bool NT = false, bool FUSED_REDUCE = false, bool VARA2 = true,
          bool BIAS_FREE = false, bool NB_OUTER = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_2n_kernel(
    const half* __restrict__ in_rot,
    const int32_t* __restrict__ topk_ids,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    static_assert(!BIAS_FREE || BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "BIAS_FREE requires uniform mul1 bits mode {2, 15, 215}");
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = blockIdx.x;
    const int nt0  = (nb << 3) + (warp << 1);
    const int kp   = blockIdx.y;
    const int pair = blockIdx.z;
    const int n_tiles = N_DIM >> 4;
    if constexpr (!FUSED_REDUCE) {
        if (nt0 + 1 >= n_tiles || pair >= total_pairs) return;
    }

    if (nt0 + 1 < n_tiles && pair < total_pairs) {
        const int e = topk_ids[pair];
        if (e >= 0 && e < E && experts[e].w2_trellis != nullptr) {
            const Exl3MoeExpertDev& ex = experts[e];
            const int total_kt = K_DIM >> 4;
            // Sprint-2A: an N-Block-Outer warp granule is 8 k-tiles, so split-K must land on
            // 8-k-tile boundaries. total_kt % 8 == 0 is guaranteed by the K % 128 loader guard.
            const int kt_per   = NB_OUTER ? ((((total_kt >> 3) + k_grid - 1) / k_grid) << 3)
                                          : ((total_kt + k_grid - 1) / k_grid);
            const int k_start  = kp * kt_per;
            const int k_end    = min(total_kt, k_start + kt_per);

            const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
            const uint32_t* x_u32_base  = reinterpret_cast<const uint32_t*>(
                in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

            float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
            if (k_start < k_end) {
                auto run_b = [&]<int B>() {
                    constexpr bool BF = BIAS_FREE && (B == 2 || B == 15);
                    constexpr bool NBO = NB_OUTER;
                    nc_exl3_splitk_tile_loop_2n<B, NT, VARA2, true, BF, NBO, 4>(trellis_u32, x_u32_base, n_tiles, nt0, k_start, k_end, lane, acc0_0, acc1_0, acc0_1, acc1_1, total_kt);
                };
                if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
                else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
                else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
                else if constexpr (BITS_MODE == 23) {
                    if (ex.w2_bits == 2)      run_b.template operator()<2>();
                    else if (ex.w2_bits == 3) run_b.template operator()<3>();
                } else if constexpr (BITS_MODE == 215) {
                    if (ex.w2_bits == 2)       run_b.template operator()<2>();
                    else if (ex.w2_bits == 15) run_b.template operator()<15>();
                } else if constexpr (BITS_MODE == 253) {
                    if (ex.w2_bits == 25)     run_b.template operator()<25>();
                    else if (ex.w2_bits == 3) run_b.template operator()<3>();
                } else {
                    switch (ex.w2_bits) {
                        case 1: run_b.template operator()<1>(); break;
                        case 2: run_b.template operator()<2>(); break;
                        case 3: run_b.template operator()<3>(); break;
                        case 4: run_b.template operator()<4>(); break;
                        case 5: run_b.template operator()<5>(); break;
                        case 6: run_b.template operator()<6>(); break;
                        case 8: run_b.template operator()<8>(); break;
                        case 15: run_b.template operator()<15>(); break;
                        case 25: run_b.template operator()<25>(); break;
                        case 35: run_b.template operator()<35>(); break;
                        default: break;
                    }
                }
            }

            acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
            acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
            acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
            acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
            if constexpr (BIAS_FREE) {
                const float xsum = nc_exl3_sum_x_u32_f16<false>(
                    x_u32_base + (k_start << 3), (k_end - k_start) << 3, lane);
                acc0_0 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc0_0 * hf::EXL3_MUL1_KINV_F32);
                acc1_0 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc1_0 * hf::EXL3_MUL1_KINV_F32);
                acc0_1 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc0_1 * hf::EXL3_MUL1_KINV_F32);
                acc1_1 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc1_1 * hf::EXL3_MUL1_KINV_F32);
            }
            if ((lane & 3) == 0) {
                const int r = lane >> 2;
                float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt0 << 4);
                dst[r]      = acc0_0;
                dst[r + 8]  = acc1_0;
                dst[r + 16] = acc0_1;
                dst[r + 24] = acc1_1;
            }
        }
    }

    if constexpr (FUSED_REDUCE) {
        nc_exl3_w2_fused_epilogue_static(
            partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, nb, k_grid * total_pairs, N_DIM, M_out, K_out, E, k_grid, add_to_y);
    }
}

// Two-bucket cnt==1 2N W2 Kernel (zero a1_lds, zero s_out, minimal VGPRs, VarA direct-L1 2b!)
// When FUSED_REDUCE=true, shares done_counters with uniq_m grouped W2 via other_num_uniq/other_arr_mult.
template <int BITS_MODE = 0, bool NT = false, bool VARA2 = true, bool FUSED_REDUCE = false,
          bool BIAS_FREE = false, bool NB_OUTER = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel(
    const half* __restrict__ in_rot,
    const int32_t* __restrict__ num_uniq1,
    const int32_t* __restrict__ uniq1_e,
    const int32_t* __restrict__ uniq1_pair,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0,
    bool persistent = false)
{
    static_assert(!BIAS_FREE || BITS_MODE == 2 || BITS_MODE == 15 || BITS_MODE == 215,
                  "BIAS_FREE requires uniform mul1 bits mode {2, 15, 215}");
    const int n1 = *num_uniq1;
    if (n1 <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = blockIdx.x;
    const int nt0  = (nb << 3) + (warp << 1);
    const int n_tiles = N_DIM >> 4;
    if constexpr (!FUSED_REDUCE) {
        if (nt0 + 1 >= n_tiles) return;
    }

    const int total_kt = K_DIM >> 4;
    // Sprint-2A: 8-k-tile-aligned split-K for the N-Block-Outer warp granule (see 2n kernel).
    const int kt_per   = NB_OUTER ? ((((total_kt >> 3) + k_grid - 1) / k_grid) << 3)
                                  : ((total_kt + k_grid - 1) / k_grid);
    const int total_uk = persistent ? (n1 * k_grid) : 1;
    const int start_uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    const int step_uk  = persistent ? static_cast<int>(gridDim.y) : 1;
    int my_arr = 0;
    for (int uk = start_uk; uk < total_uk; uk += step_uk) {
        const int kp = persistent ? (uk % k_grid) : static_cast<int>(blockIdx.y);
        const int u  = persistent ? (uk / k_grid) : static_cast<int>(blockIdx.z);
        if (!persistent && u >= n1) return;
        ++my_arr;

        const int e    = uniq1_e[u];
        const int pair = uniq1_pair[u];
        const int k_start  = kp * kt_per;
        const int k_end    = min(total_kt, k_start + kt_per);

        if (nt0 + 1 < n_tiles && e >= 0 && e < E && experts[e].w2_trellis != nullptr && k_start < k_end) {
        const Exl3MoeExpertDev& ex = experts[e];
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
        const uint32_t* x_u32_base  = reinterpret_cast<const uint32_t*>(
            in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

        float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
        auto run_b = [&]<int B>() {
            constexpr bool BF  = BIAS_FREE && (B == 2 || B == 15);
            constexpr bool NBO = NB_OUTER;
            nc_exl3_splitk_tile_loop_2n<B, NT, VARA2, true, BF, NBO, 4>(trellis_u32, x_u32_base, n_tiles, nt0, k_start, k_end, lane, acc0_0, acc1_0, acc0_1, acc1_1, total_kt);
        };
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }

        acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
        acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
        acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
        acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
        if constexpr (BIAS_FREE) {
            const float xsum = nc_exl3_sum_x_u32_f16<false>(
                x_u32_base + (k_start << 3), (k_end - k_start) << 3, lane);
            acc0_0 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc0_0 * hf::EXL3_MUL1_KINV_F32);
            acc1_0 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc1_0 * hf::EXL3_MUL1_KINV_F32);
            acc0_1 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc0_1 * hf::EXL3_MUL1_KINV_F32);
            acc1_1 = fmaf(xsum, hf::EXL3_MUL1_KBIAS_F32, acc1_1 * hf::EXL3_MUL1_KINV_F32);
        }
        if ((lane & 3) == 0) {
            const int r = lane >> 2;
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt0 << 4);
            dst[r]      = acc0_0;
            dst[r + 8]  = acc1_0;
            dst[r + 16] = acc0_1;
            dst[r + 24] = acc1_1;
        }
        }
    }

    if constexpr (FUSED_REDUCE) {
        if (my_arr > 0) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            const int total_arr = (n1 + n_other * other_arr_mult) * k_grid;
            nc_exl3_w2_fused_epilogue_static_n(
                partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr, my_arr, N_DIM, M_out, K_out, E, k_grid, add_to_y);
        }
    }
}

// Two-bucket cnt==1 1N W2 fallback (used when (L & 127) != 0 or NEFON_EXL3_W2_2N_MB=0)
// When FUSED_REDUCE=true, shares done_counters with uniq_m grouped W2 via other_num_uniq/other_arr_mult.
template <int BITS_MODE = 0, bool NT = false, bool VARA2 = true, bool FUSED_REDUCE = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_uniq1_kernel(
    const half* __restrict__ in_rot,
    const int32_t* __restrict__ num_uniq1,
    const int32_t* __restrict__ uniq1_e,
    const int32_t* __restrict__ uniq1_pair,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0)
{
    const int u  = blockIdx.z;
    const int n1 = *num_uniq1;
    if (n1 <= 0 || u >= n1) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt   = blockIdx.x * 4 + warp;
    const int kp   = blockIdx.y;
    const int n_tiles = N_DIM >> 4;
    if constexpr (!FUSED_REDUCE) {
        if (nt >= n_tiles) return;
    }

    const int e    = uniq1_e[u];
    const int pair = uniq1_pair[u];
    const int total_kt = K_DIM >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;
    const int k_start  = kp * kt_per;
    const int k_end    = min(total_kt, k_start + kt_per);

    if (nt < n_tiles && e >= 0 && e < E && experts[e].w2_trellis != nullptr && k_start < k_end) {
        const Exl3MoeExpertDev& ex = experts[e];
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
        const uint32_t* x_u32_base  = reinterpret_cast<const uint32_t*>(
            in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

        float acc0 = 0.0f, acc1 = 0.0f;
        auto run_b = [&]<int B>() {
            nc_exl3_splitk_tile_loop<B, NT, VARA2>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
        };
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }

        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
        if ((lane & 3) == 0) {
            const int r = lane >> 2;
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt << 4);
            dst[r]     = acc0;
            dst[r + 8] = acc1;
        }
    }

    if constexpr (FUSED_REDUCE) {
        const int n_other = other_num_uniq ? *other_num_uniq : 0;
        const int total_arr = (n1 * 2 + n_other * other_arr_mult) * k_grid;
        nc_exl3_w2_fused_epilogue_static(
            partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, blockIdx.x >> 1, total_arr, N_DIM, M_out, K_out, E, k_grid, add_to_y);
    }
}

// Stage 2 & 4: Uniform-CTA mixed-BPW Split-K EXL3 GEMV for W1 (IS_W2=false) or W2 (IS_W2=true)
template <bool IS_W2, int BITS_MODE = 0, bool NT = false, bool FUSED_REDUCE = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_splitk_kernel(
    const half* __restrict__ in_rot,                 // [total_pairs, K_DIM]
    const int32_t* __restrict__ topk_ids,            // [total_pairs]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, total_pairs, N_DIM]
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt   = blockIdx.x * 4 + warp;
    const int kp   = blockIdx.y;
    const int pair = blockIdx.z;
    const int n_tiles = N_DIM >> 4;
    if constexpr (!(IS_W2 && FUSED_REDUCE)) {
        if (nt >= n_tiles || pair >= total_pairs) return;
    }

    if (nt < n_tiles && pair < total_pairs) {
        const int e = topk_ids[pair];
        if (e >= 0 && e < E) {
            const Exl3MoeExpertDev& ex = experts[e];
            const uint16_t* trellis = IS_W2 ? ex.w2_trellis : ex.w1_trellis;
            if (trellis != nullptr) {
                const int bits = IS_W2 ? ex.w2_bits : ex.w1_bits;

                const int total_kt = K_DIM >> 4;
                const int kt_per   = (total_kt + k_grid - 1) / k_grid;
                const int k_start  = kp * kt_per;
                const int k_end    = min(total_kt, k_start + kt_per);

                const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(trellis));
                const uint32_t* x_u32_base = reinterpret_cast<const uint32_t*>(
                    in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

                float acc0 = 0.0f, acc1 = 0.0f;
                if (k_start < k_end) {
                    if constexpr (BITS_MODE == 2) {
                        nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                    } else if constexpr (BITS_MODE == 3) {
                        nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                    } else if constexpr (BITS_MODE == 15) {
                        nc_exl3_splitk_tile_loop<15, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                    } else if constexpr (BITS_MODE == 23) {
                        if (bits == 2) {
                            nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        } else if (bits == 3) {
                            nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        }
                    } else if constexpr (BITS_MODE == 215) {
                        if (bits == 2) {
                            nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        } else if (bits == 15) {
                            nc_exl3_splitk_tile_loop<15, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        }
                    } else if constexpr (BITS_MODE == 253) {
                        if (bits == 25) {
                            nc_exl3_splitk_tile_loop<25, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        } else if (bits == 3) {
                            nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        }
                    } else {
                        switch (bits) {
                            case 1: nc_exl3_splitk_tile_loop<1, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 2: nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 3: nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 4: nc_exl3_splitk_tile_loop<4, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 5: nc_exl3_splitk_tile_loop<5, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 6: nc_exl3_splitk_tile_loop<6, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 8: nc_exl3_splitk_tile_loop<8, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 15: nc_exl3_splitk_tile_loop<15, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 25: nc_exl3_splitk_tile_loop<25, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 35: nc_exl3_splitk_tile_loop<35, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            default: break;
                        }
                    }
                }

                acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
                acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
                acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
                acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
                if ((lane & 3) == 0) {
                    const int r = lane >> 2;
                    float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt << 4);
                    dst[r]     = acc0;
                    dst[r + 8] = acc1;
                }
            }
        }
    }

    if constexpr (IS_W2 && FUSED_REDUCE) {
        nc_exl3_w2_fused_epilogue_static(
            partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, blockIdx.x >> 1, k_grid * total_pairs * 2, N_DIM, M_out, K_out, E, k_grid, add_to_y);
    }
}

} // namespace

namespace pool_detail {

template<bool NT, bool FUSED, bool VARA2>
void launch_m1(const DecodeM1& args)
{
    auto launch_w1_m1_2n = [&]<int BM>() {
        if (args.use_nblock_outer) {
            if (NT && VARA2 && args.use_bf_decode) {
                nemochonk_exl3_moe_w1_fused_m1_2n_kernel<BM, NT, VARA2, true, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                return;
            }
            nemochonk_exl3_moe_w1_fused_m1_2n_kernel<BM, NT, VARA2, false, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
            return;
        }
        if constexpr (NT && VARA2 && (BM == 2 || BM == 15 || BM == 215)) {
            const bool w96_mc = nc_exl3_env_w96_mall_color_opt();
            if (args.use_bf_decode) {
                if (w96_mc) {
                    nemochonk_exl3_moe_w1_fused_m1_2n_kernel<BM, NT, VARA2, true, false, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                } else {
                    nemochonk_exl3_moe_w1_fused_m1_2n_kernel<BM, NT, VARA2, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                }
                return;
            }
            if (w96_mc) {
                nemochonk_exl3_moe_w1_fused_m1_2n_kernel<BM, NT, VARA2, false, false, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                return;
            }
        }
        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<BM, NT, VARA2, false><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
            args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
    };
    auto launch_w1_m1 = [&]<int BM>() {
        if constexpr (NT && VARA2 && (BM == 2 || BM == 15 || BM == 215)) {
            if (args.use_bf_decode) {
                nemochonk_exl3_moe_w1_fused_m1_kernel<BM, NT, VARA2, true><<<args.g_w1, 256, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                return;
            }
        }
        nemochonk_exl3_moe_w1_fused_m1_kernel<BM, NT, VARA2, false><<<args.g_w1, 256, args.smem_bytes, args.compute_stream>>>(
            args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
    };
    if (args.use_2n_w1) {
        switch (args.w1_mode) {
            case 2:   launch_w1_m1_2n.template operator()<2>(); break;
            case 3:
                nemochonk_exl3_moe_w1_fused_m1_2n_kernel<3, NT, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
            case 15:  launch_w1_m1_2n.template operator()<15>(); break;
            case 23:
                nemochonk_exl3_moe_w1_fused_m1_2n_kernel<23, NT, VARA2><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
            case 215: launch_w1_m1_2n.template operator()<215>(); break;
            case 253:
                nemochonk_exl3_moe_w1_fused_m1_2n_kernel<253, NT, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
            default:
                nemochonk_exl3_moe_w1_fused_m1_2n_kernel<0, NT, true><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
        }
    } else {
        switch (args.w1_mode) {
            case 2:   launch_w1_m1.template operator()<2>(); break;
            case 3:
                nemochonk_exl3_moe_w1_fused_m1_kernel<3, NT, true><<<args.g_w1, 256, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
            case 15:  launch_w1_m1.template operator()<15>(); break;
            case 23:
                nemochonk_exl3_moe_w1_fused_m1_kernel<23, NT, VARA2><<<args.g_w1, 256, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
            case 215: launch_w1_m1.template operator()<215>(); break;
            case 253:
                nemochonk_exl3_moe_w1_fused_m1_kernel<253, NT, true><<<args.g_w1, 256, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
            default:
                nemochonk_exl3_moe_w1_fused_m1_kernel<0, NT, true><<<args.g_w1, 256, args.smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.d_topk_ids, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_early_stop);
                break;
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    if (args.use_2n_w2_m1) {
        const dim3 g_w2_2n(args.L >> 7, args.k_grid2, args.K);
        auto launch_w2_m1_2n = [&]<int BM>() {
            if (args.use_nblock_outer) {
                if (NT && VARA2 && FUSED && args.use_bf_decode) {
                    nemochonk_exl3_moe_w2_splitk_2n_kernel<BM, NT, FUSED, VARA2, true, true><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                    return;
                }
                nemochonk_exl3_moe_w2_splitk_2n_kernel<BM, NT, FUSED, VARA2, false, true><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                return;
            }
            if constexpr (NT && VARA2 && FUSED && (BM == 2 || BM == 15 || BM == 215)) {
                if (args.use_bf_decode) {
                    nemochonk_exl3_moe_w2_splitk_2n_kernel<BM, NT, FUSED, VARA2, true><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                    return;
                }
            }
            nemochonk_exl3_moe_w2_splitk_2n_kernel<BM, NT, FUSED, VARA2, false><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
        };
        switch (args.w2_mode) {
            case 2:   launch_w2_m1_2n.template operator()<2>(); break;
            case 3:
                nemochonk_exl3_moe_w2_splitk_2n_kernel<3, NT, FUSED, true><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            case 15:  launch_w2_m1_2n.template operator()<15>(); break;
            case 23:
                nemochonk_exl3_moe_w2_splitk_2n_kernel<23, NT, FUSED, VARA2><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            case 215: launch_w2_m1_2n.template operator()<215>(); break;
            case 253:
                nemochonk_exl3_moe_w2_splitk_2n_kernel<253, NT, FUSED, true><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            default:
                nemochonk_exl3_moe_w2_splitk_2n_kernel<0, NT, FUSED, true><<<g_w2_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
        }
    } else {
        const dim3 g_w2(args.L >> 6, args.k_grid2, args.K);
        switch (args.w2_mode) {
            case 2:
                nemochonk_exl3_moe_splitk_kernel<true, 2, NT, FUSED><<<g_w2, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            case 3:
                nemochonk_exl3_moe_splitk_kernel<true, 3, NT, FUSED><<<g_w2, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            case 15:
                nemochonk_exl3_moe_splitk_kernel<true, 15, NT, FUSED><<<g_w2, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            case 23:
                nemochonk_exl3_moe_splitk_kernel<true, 23, NT, FUSED><<<g_w2, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            case 215:
                nemochonk_exl3_moe_splitk_kernel<true, 215, NT, FUSED><<<g_w2, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            case 253:
                nemochonk_exl3_moe_splitk_kernel<true, 253, NT, FUSED><<<g_w2, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
            default:
                nemochonk_exl3_moe_splitk_kernel<true, 0, NT, FUSED><<<g_w2, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.K, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, 1, args.K, args.add_to_y, args.d_early_stop);
                break;
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template void launch_m1<false, false, false>(const DecodeM1&);
template void launch_m1<false, false, true>(const DecodeM1&);
template void launch_m1<false, true, true>(const DecodeM1&);
template void launch_m1<true, false, false>(const DecodeM1&);
template void launch_m1<true, false, true>(const DecodeM1&);
template void launch_m1<true, true, true>(const DecodeM1&);

template<bool NT, bool FUSED, bool VARA2>
void launch_grp(const DecodeGroup& args)
{
    const int env_2n_grid = nc_exl3_env_moe_2n_grid();
    const bool env_2n_tuned = nc_exl3_env_moe_2n_tuned();
    const bool env_w1_2n_v2 = nc_exl3_env_moe_w1_2n_v2();
    const bool env_w1_2n_pipe = nc_exl3_env_moe_w1_2n_pipe();
    const bool env_w96_mc = nc_exl3_env_w96_mall_color_opt();
    const int n_nb_w1 = args.FF >> 7;
    const dim3 g_w1_eff = (args.use_persist_w1 && env_2n_grid > 0 && n_nb_w1 > 0)
        ? dim3(nc_exl3_resolve_2n_w1_grid(args.grp_u_cap, n_nb_w1, args.persist_target_ctas, env_2n_grid), 1, 1)
        : args.g_w1;
    const dim3 g_w1_1_eff = (args.use_persist_w1 && env_2n_grid > 0 && n_nb_w1 > 0)
        ? dim3(nc_exl3_resolve_2n_w1_grid(args.total_pairs, n_nb_w1, args.persist_target_ctas, env_2n_grid), 1, 1)
        : args.g_w1_1;
    auto launch_w1_u1 = [&]<bool PREROT>() {
        if (args.use_2n_w1) {
            if (args.use_nblock_outer) {
                if (NT && VARA2 && args.w1_mode == 2 && args.use_bf_w1_uniq1) {
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<2, NT, VARA2, PREROT, true, true><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                } else {
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<215, NT, VARA2, PREROT, false, true><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                }
                return;
            }
            switch (args.w1_mode) {
                case 2:
                    // T-A13 (W1 counterpart of the Part 1 W2 uniq1 fix) + Sprint-2A Part 2.
                    if constexpr (NT && VARA2 && PREROT) {
                        if (args.use_bf_w1_uniq1) {
                            if (env_w96_mc) {
                                nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<2, NT, VARA2, PREROT, true, false, true><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            } else {
                                nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<2, NT, VARA2, PREROT, true, false><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            }
                            break;
                        }
                        if (env_w96_mc) {
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<2, NT, VARA2, PREROT, false, false, true><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                                args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                                args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            break;
                        }
                    }
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<2, NT, VARA2, PREROT><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                case 3:
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<3, NT, true, PREROT><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                case 15:
                    if constexpr (NT && VARA2 && PREROT) {
                        if (env_w96_mc) {
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<15, NT, true, PREROT, false, false, true><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                                args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                                args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            break;
                        }
                    }
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<15, NT, true, PREROT><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                case 23:
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<23, NT, VARA2, PREROT><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                case 215:
                    if constexpr (NT && VARA2 && PREROT) {
                        if (env_w96_mc) {
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<215, NT, VARA2, PREROT, false, false, true><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                                args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                                args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            break;
                        }
                    }
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<215, NT, VARA2, PREROT><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                case 253:
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<253, NT, true, PREROT><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                default:
                    nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<0, NT, true, PREROT><<<g_w1_1_eff, 128, args.u1_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
            }
            return;
        }
        switch (args.w1_mode) {
            case 2:
                nemochonk_exl3_moe_w1_fused_uniq1_kernel<2, NT, VARA2, PREROT><<<args.g_w1_1, 256, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                break;
            case 3:
                nemochonk_exl3_moe_w1_fused_uniq1_kernel<3, NT, true, PREROT><<<args.g_w1_1, 256, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                break;
            case 15:
                nemochonk_exl3_moe_w1_fused_uniq1_kernel<15, NT, true, PREROT><<<args.g_w1_1, 256, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                break;
            case 23:
                nemochonk_exl3_moe_w1_fused_uniq1_kernel<23, NT, VARA2, PREROT><<<args.g_w1_1, 256, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                break;
            case 215:
                nemochonk_exl3_moe_w1_fused_uniq1_kernel<215, NT, VARA2, PREROT><<<args.g_w1_1, 256, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                break;
            case 253:
                nemochonk_exl3_moe_w1_fused_uniq1_kernel<253, NT, true, PREROT><<<args.g_w1_1, 256, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                break;
            default:
                nemochonk_exl3_moe_w1_fused_uniq1_kernel<0, NT, true, PREROT><<<args.g_w1_1, 256, args.u1_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                break;
        }
    };
    if (args.eff_twobucket) {
        if (args.use_verify_prerot) launch_w1_u1.template operator()<true>();
        else                   launch_w1_u1.template operator()<false>();
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    const auto pv = unpack(args.plan);
    auto launch_w1_grp = [&](auto max_m_tag) {
        constexpr int MM = decltype(max_m_tag)::value;
        constexpr int MM_EXOTIC = (MM == 5 || MM == 6) ? EXL3_GRP_MAX_M : MM;
        auto run_p = [&]<bool PREROT>() {
            if constexpr (MM <= EXL3_GRP_MAX_M) {
                if (args.use_2n_w1) {
                    auto launch_w1_g2n = [&]<int BM, bool NB = false>() {
                        if constexpr (NT && VARA2 && PREROT && (BM == 2 || BM == 15 || BM == 215)) {
                            if constexpr (!NB) {
                                if constexpr (MM <= 6) {
                                    if (env_w1_2n_pipe && args.use_bf_decode) {
                                        if (env_w96_mc) {
                                            w85_exl3_moe_w1_fused_grouped_2n_pipe_kernel<BM, MM, NT, VARA2, PREROT, true, true><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        } else {
                                            w85_exl3_moe_w1_fused_grouped_2n_pipe_kernel<BM, MM, NT, VARA2, PREROT, true, false><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        }
                                        return;
                                    }
                                    if (env_w1_2n_pipe) {
                                        if (env_w96_mc) {
                                            w85_exl3_moe_w1_fused_grouped_2n_pipe_kernel<BM, MM, NT, VARA2, PREROT, false, true><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        } else {
                                            w85_exl3_moe_w1_fused_grouped_2n_pipe_kernel<BM, MM, NT, VARA2, PREROT, false, false><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        }
                                        return;
                                    }
                                }
                                if constexpr (MM <= 4) {
                                    if (env_2n_tuned && env_w1_2n_v2 && args.use_bf_decode) {
                                        if (env_w96_mc) {
                                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, true, false, true, true, true><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        } else {
                                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, true, false, true, true, false><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        }
                                        return;
                                    }
                                    if (env_2n_tuned && env_w1_2n_v2) {
                                        if (env_w96_mc) {
                                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, false, false, true, true, true><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        } else {
                                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, false, false, true, true, false><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        }
                                        return;
                                    }
                                } else {
                                    if (env_2n_tuned && env_w1_2n_v2 && args.use_bf_decode) {
                                        nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, true, false, true, true><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                            args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        return;
                                    }
                                    if (env_2n_tuned && env_w1_2n_v2) {
                                        nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, false, false, true, true><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                            args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                        return;
                                    }
                                }
                                if (env_2n_tuned && args.use_bf_decode) {
                                    nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, true, false, true, false><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                        args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                    return;
                                }
                                if (env_2n_tuned) {
                                    nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, false, false, true, false><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                        args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                    return;
                                }
                            }
                            if (args.use_bf_decode) {
                                nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, true, NB><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                    args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                                return;
                            }
                        }
                        nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<BM, MM, NT, VARA2, PREROT, false, NB><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                            args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    };
                    if (args.use_nblock_outer) launch_w1_g2n.template operator()<215, true>();
                    else switch (args.w1_mode) {
                        case 2:   launch_w1_g2n.template operator()<2>(); break;
                        case 3:
                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<3, MM_EXOTIC, NT, true, PREROT><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            break;
                        case 15:  launch_w1_g2n.template operator()<15>(); break;
                        case 23:
                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<23, MM_EXOTIC, NT, VARA2, PREROT><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            break;
                        case 215: launch_w1_g2n.template operator()<215>(); break;
                        case 253:
                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<253, MM_EXOTIC, NT, true, PREROT><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            break;
                        default:
                            nemochonk_exl3_moe_w1_fused_grouped_2n_kernel<0, MM_EXOTIC, NT, true, PREROT><<<g_w1_eff, 128, args.grp_smem_bytes, args.compute_stream>>>(
                                args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                            break;
                    }
                    return;
                }
            }
            auto launch_w1_g = [&]<int BM>() {
                if constexpr (MM_EXOTIC <= EXL3_GRP_MAX_M && NT && VARA2 && PREROT && (BM == 2 || BM == 15 || BM == 215)) {
                    if (args.use_bf_decode) {
                        nemochonk_exl3_moe_w1_fused_grouped_kernel<BM, MM_EXOTIC, NT, VARA2, PREROT, true><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                            args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                        return;
                    }
                }
                nemochonk_exl3_moe_w1_fused_grouped_kernel<BM, MM_EXOTIC, NT, VARA2, PREROT, false><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                    args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
            };
            switch (args.w1_mode) {
                case 2:   launch_w1_g.template operator()<2>(); break;
                case 3:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<3, MM_EXOTIC, NT, true, PREROT><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                case 15:  launch_w1_g.template operator()<15>(); break;
                case 23:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<23, MM_EXOTIC, NT, VARA2, PREROT><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                case 215: launch_w1_g.template operator()<215>(); break;
                case 253:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<253, MM_EXOTIC, NT, true, PREROT><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
                default:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<0, MM_EXOTIC, NT, true, PREROT><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                        args.d_x_f32, pv, args.d_experts, args.a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale, args.d_x_rot_verify, args.use_persist_w1);
                    break;
            }
        };
        if (args.use_verify_prerot) run_p.template operator()<true>();
        else                   run_p.template operator()<false>();
    };
    dispatch_mm(args.grp_max_m, launch_w1_grp);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    if (args.eff_twobucket) {
        if (args.use_2n_w2_u1) {
            const int p_uk_u1 = nc_exl3_resolve_2n_w2_uk_grid(
                args.k_grid2, args.total_pairs, args.n_nb_w2, args.persist_target_ctas, env_2n_grid);
            const dim3 g_w2_1_2n(args.n_nb_w2,
                                 args.use_persist_w2 ? p_uk_u1 : args.k_grid2,
                                 args.use_persist_w2 ? 1 : args.total_pairs);
            // T-A13: bias-free decode for the uniform mul1 bits modes, mirroring
            // nemochonk_exl3_moe_w2_splitk_2n_kernel (0 x v_pk_fma_f16 per decoded pair).
            auto launch_w2_u1_2n_bf = [&]<int BM, bool VA>() {
                if (args.use_nblock_outer) {
                    if (NT && VA && FUSED && args.use_bf_w2_uniq1) {
                        nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<BM, NT, VA, FUSED, true, true><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                    args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
                        return;
                    }
                    nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<BM, NT, VA, FUSED, false, true><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                    args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                    args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                    args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                    args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
                    return;
                }
                if constexpr (NT && VA && FUSED && (BM == 2 || BM == 15 || BM == 215)) {
                    if (args.use_bf_w2_uniq1) {
                        nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<BM, NT, VA, FUSED, true><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
                        return;
                    }
                }
                nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<BM, NT, VA, FUSED, false><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
            };
            switch (args.w2_mode) {
                case 2:
                    launch_w2_u1_2n_bf.template operator()<2, VARA2>();
                    break;
                case 3:
                    nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<3, NT, true, FUSED><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
                    break;
                case 15:
                    launch_w2_u1_2n_bf.template operator()<15, true>();
                    break;
                case 23:
                    nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<23, NT, VARA2, FUSED><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
                    break;
                case 215:
                    launch_w2_u1_2n_bf.template operator()<215, VARA2>();
                    break;
                case 253:
                    nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<253, NT, true, FUSED><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
                    break;
                default:
                    nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<0, NT, true, FUSED><<<g_w2_1_2n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m, args.use_persist_w2);
                    break;
            }
        } else {
            switch (args.w2_mode) {
                case 2:
                    nemochonk_exl3_moe_w2_splitk_uniq1_kernel<2, NT, VARA2, FUSED><<<args.g_w2_1_1n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m);
                    break;
                case 3:
                    nemochonk_exl3_moe_w2_splitk_uniq1_kernel<3, NT, true, FUSED><<<args.g_w2_1_1n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m);
                    break;
                case 15:
                    nemochonk_exl3_moe_w2_splitk_uniq1_kernel<15, NT, true, FUSED><<<args.g_w2_1_1n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m);
                    break;
                case 23:
                    nemochonk_exl3_moe_w2_splitk_uniq1_kernel<23, NT, VARA2, FUSED><<<args.g_w2_1_1n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m);
                    break;
                case 215:
                    nemochonk_exl3_moe_w2_splitk_uniq1_kernel<215, NT, VARA2, FUSED><<<args.g_w2_1_1n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m);
                    break;
                case 253:
                    nemochonk_exl3_moe_w2_splitk_uniq1_kernel<253, NT, true, FUSED><<<args.g_w2_1_1n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m);
                    break;
                default:
                    nemochonk_exl3_moe_w2_splitk_uniq1_kernel<0, NT, true, FUSED><<<args.g_w2_1_1n, 128, 0, args.compute_stream>>>(
                        args.a1_rot, args.num_uniq1, args.uniq1_e, args.uniq1_pair, args.d_experts,
                        args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
                        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.done, args.M, args.K, args.add_to_y,
                        args.w2_u1_other_n, args.w2_u1_other_m);
                    break;
            }
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    if (args.use_2n_w2_mb) launch_w2_group_2n<NT, FUSED, VARA2>(args);
    else                 launch_w2_group<NT, FUSED, VARA2>(args);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template void launch_grp<false, false, false>(const DecodeGroup&);
template void launch_grp<false, false, true>(const DecodeGroup&);
template void launch_grp<false, true, true>(const DecodeGroup&);
template void launch_grp<true, false, false>(const DecodeGroup&);
template void launch_grp<true, false, true>(const DecodeGroup&);
template void launch_grp<true, true, true>(const DecodeGroup&);

void launch_split_w1(const SplitW1& args)
{
    nemochonk_exl3_moe_splitk_kernel<false, 0, false><<<dim3(args.FF >> 6, args.k_grid1, args.total_pairs), 128, 0, args.compute_stream>>>(
        args.d_exl3_x_rot_, args.d_topk_ids, args.d_experts, args.d_partials, args.L, args.FF, args.total_pairs, args.E, args.k_grid1);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_split_w2_fused(const SplitW2Fused& args)
{
    nemochonk_exl3_moe_splitk_kernel<true, 0, false, true><<<dim3(args.L >> 6, args.k_grid2, args.total_pairs), 128, 0, args.compute_stream>>>(
        args.d_exl3_a1_rot_, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2,
        args.d_topk_ids, args.d_topk_weights, args.d_y_out_f32, args.d_exl3_w2_done_, args.M, args.K, args.add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_split_w2(const SplitW2& args)
{
    nemochonk_exl3_moe_splitk_kernel<true, 0, false, false><<<dim3(args.L >> 6, args.k_grid2, args.total_pairs), 128, 0, args.compute_stream>>>(
        args.d_exl3_a1_rot_, args.d_topk_ids, args.d_experts, args.d_partials, args.FF, args.L, args.total_pairs, args.E, args.k_grid2);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_scalar_w1(const ScalarW1& args)
{
    const auto plan_view = unpack(args.plan);
    switch (args.w1_mode) {
        case 2:
            nemochonk_exl3_moe_w1_fused_grouped_kernel<2, EXL3_GRP_MAX_M, false><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                args.x_slice, plan_view, args.d_experts, args.d_a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale_pf);
            break;
        case 3:
            nemochonk_exl3_moe_w1_fused_grouped_kernel<3, EXL3_GRP_MAX_M, false><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                args.x_slice, plan_view, args.d_experts, args.d_a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale_pf);
            break;
        case 15:
            nemochonk_exl3_moe_w1_fused_grouped_kernel<15, EXL3_GRP_MAX_M, false><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                args.x_slice, plan_view, args.d_experts, args.d_a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale_pf);
            break;
        case 23:
            nemochonk_exl3_moe_w1_fused_grouped_kernel<23, EXL3_GRP_MAX_M, false><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                args.x_slice, plan_view, args.d_experts, args.d_a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale_pf);
            break;
        case 215:
            nemochonk_exl3_moe_w1_fused_grouped_kernel<215, EXL3_GRP_MAX_M, false><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                args.x_slice, plan_view, args.d_experts, args.d_a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale_pf);
            break;
        default:
            nemochonk_exl3_moe_w1_fused_grouped_kernel<0, EXL3_GRP_MAX_M, false><<<args.g_w1, 256, args.grp_smem_bytes, args.compute_stream>>>(
                args.x_slice, plan_view, args.d_experts, args.d_a1_rot, args.L, args.FF, args.K, args.E, args.clamp_scale_pf);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Wave-89 Track 1 (NEFON_MTP_W89_TURBO=1): Single-launch fused M=1 2-bit
// EXL3 MoE W1 + ClampedReLU^2 + W2 + deterministic last-CTA reduction.
//   - Grid:  (FF >> 7, K), Block: 128 (4 warps) -> 128..320 CTAs @ K=4..10
//   - Uses NT=false (temporal MALL-cached loads; eliminates slc/dlc HBM leak)
//   - Keeps a1_rot[128] strictly in LDS (0 B global a1_rot write/read)
//   - Eliminates the W1->W2 AQL barrier & 960 tiny W2 CTAs
//   - Staggers nb2=(nb+i)%n_nb2 arrivals so all (L>>7)=6 reductions run in parallel
//   - Deadlock-free: invalid expert slots still arrive on every nb2 counter
// ============================================================================
template <bool NT, bool BIAS_FREE, bool W96_MALL_COLOR_OPT = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w1w2_fused_m1_kernel(
    const float* __restrict__ x_f32,                 // [1, L]
    const int32_t* __restrict__ topk_ids,            // [K]
    const float* __restrict__ topk_w,                // [K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [FF >> 7, K, L]
    float* __restrict__ y_out_f32,                   // [1, L]
    uint32_t* __restrict__ done_counters,            // [(L >> 7) * EXL3_W2_DONE_STRIDE]
    int L, int FF, int K, int E,
    float clamp_scale,
    bool add_to_y,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];
    __shared__ __align__(16) half s_a1[128];
    __shared__ float s_acc[8][128];
    __shared__ int s_is_last;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int nb   = blockIdx.x;  // 0 .. (FF >> 7) - 1
    const int pair = blockIdx.y;  // 0 .. K - 1
    const int k_grid = FF >> 7;
    const int n_nb2  = L >> 7;
    const int total_arrivals = k_grid * K;
    if (pair >= K) return;

    const int e = topk_ids[pair];
    const bool valid_e = (e >= 0 && e < E);
    const Exl3MoeExpertDev* ex_ptr = valid_e ? &experts[e] : nullptr;
    const bool valid_w1 = valid_e && ex_ptr->w1_trellis && ex_ptr->w1_suh && ex_ptr->w1_svh && ex_ptr->w2_suh;
    const bool valid_w2 = valid_w1 && ex_ptr->w2_trellis;

    // ---- Phase 1: W1 (1 n_block = 128 cols) -> LDS s_a1[128] ----
    if (valid_w1) {
        const Exl3MoeExpertDev& ex = *ex_ptr;
        const int n_tiles1  = FF >> 4;
        const int total_kt1 = L >> 4;
        const int nt0_1     = (nb << 3) + (warp << 1);
        const uint32_t* w1_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

        const uint32_t* wp0 = w1_u32 + static_cast<size_t>(nt0_1) * 16ULL;
        const uint32_t* wp1 = wp0 + 16ULL;
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t pre0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
        const uint32_t pre1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
        const uint32_t pre2 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
        const uint32_t pre3 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);

        const int k_blks = L >> 7;
        for (int kb = warp; kb < k_blks; kb += 4) {
            const int col = (kb << 7) + (lane << 2);
            const float4 xf = *reinterpret_cast<const float4*>(x_f32 + col);
            const uint2 sv  = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_suh, static_cast<uint32_t>(col));
            const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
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
            *reinterpret_cast<uint2*>(s_x + col) = ov;
        }
        __syncthreads();

        const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
        float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
        nc_exl3_lds_tile_loop_m1_2n<2, NT, true, true, true, true, BIAS_FREE, false, 4>(
            w1_u32, s_x_u32, n_tiles1, nt0_1, total_kt1, lane,
            acc0_0, acc1_0, acc0_1, acc1_1, pre0, pre1, pre2, pre3, total_kt1);

        acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
        acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
        acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
        acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
        if ((lane & 3) == 0) {
            const int r = (warp << 5) + (lane >> 2);
            s_out[r]      = acc0_0;
            s_out[r + 8]  = acc1_0;
            s_out[r + 16] = acc0_1;
            s_out[r + 24] = acc1_1;
        }
        __syncthreads();

        if (warp == 0) {
            const int loc = lane << 2;
            const int col = (nb << 7) + loc;
            const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
            if constexpr (BIAS_FREE) {
                const float xsum = nc_exl3_sum_x_u32_f16<true>(s_x_u32, L >> 1, lane);
                nc_exl3_bf_w1_post_wht(v0, v1, v2, v3, xsum, lane);
            }
            const uint2 sv = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w1_svh, static_cast<uint32_t>(col));
            const uint2 du = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w2_suh, static_cast<uint32_t>(col));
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
            *reinterpret_cast<uint2*>(s_a1 + loc) = ov;
        }
    }
    __syncthreads();

    // ---- Phase 2: W2 (8 k-tiles from LDS s_a1[128] across all nb2 blocks) ----
    const uint32_t* s_a1_u32 = reinterpret_cast<const uint32_t*>(s_a1);
    const float w2_xsum = (valid_w2 && BIAS_FREE)
        ? nc_exl3_sum_x_u32_f16<true>(s_a1_u32, 64, lane)
        : 0.0f;
    const int n_tiles2 = L >> 4;
    const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
    const uint32_t i_hi = (i_lo + 15u) & 15u;
    const uint32_t sh   = (lane & 1) ? 0u : 16u;
    const int k_start2  = nb << 3;
    constexpr size_t kTileU32 = 16ULL;
    const size_t kt_stride2 = static_cast<size_t>(n_tiles2) * kTileU32;
    const uint32_t* w2_base = valid_w2
        ? (nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex_ptr->w2_trellis)) +
           static_cast<size_t>(k_start2) * kt_stride2)
        : nullptr;
    float* const dst_base = partials + (static_cast<size_t>(nb) * static_cast<size_t>(K) + static_cast<size_t>(pair)) * static_cast<size_t>(L);

    for (int i = 0; i < n_nb2; ++i) {
        const int nb2 = (nb + i) % n_nb2;
        if (valid_w2) {
            const int nt0_2 = (nb2 << 3) + (warp << 1);
            const uint32_t* wp0 = w2_base + static_cast<size_t>(nt0_2) * kTileU32;
            const uint32_t* wp1 = wp0 + kTileU32;
            const uint32_t* x_u32 = s_a1_u32 + (lane & 3);
            uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
            uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
            uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
            uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
            wp0 += kt_stride2;

            float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 7; ++kt) {
                const uint32_t x0 = x_u32[0];
                const uint32_t x1 = x_u32[4];
                x_u32 += 8;
                const uint32_t* np1 = wp0 + kTileU32;
                const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                wp0 += kt_stride2;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                lo0 = nlo0; hi0 = nhi0;
                lo1 = nlo1; hi1 = nhi1;
            }
            {
                const uint32_t x0 = x_u32[0];
                const uint32_t x1 = x_u32[4];
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
            }
            acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
            acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
            acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
            acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
            if constexpr (BIAS_FREE) {
                acc0_0 = fmaf(w2_xsum, hf::EXL3_MUL1_KBIAS_F32, acc0_0 * hf::EXL3_MUL1_KINV_F32);
                acc1_0 = fmaf(w2_xsum, hf::EXL3_MUL1_KBIAS_F32, acc1_0 * hf::EXL3_MUL1_KINV_F32);
                acc0_1 = fmaf(w2_xsum, hf::EXL3_MUL1_KBIAS_F32, acc0_1 * hf::EXL3_MUL1_KINV_F32);
                acc1_1 = fmaf(w2_xsum, hf::EXL3_MUL1_KBIAS_F32, acc1_1 * hf::EXL3_MUL1_KINV_F32);
            }
            if ((lane & 3) == 0) {
                const int r = lane >> 2;
                float* dst = dst_base + (nt0_2 << 4);
                dst[r]      = acc0_0;
                dst[r + 8]  = acc1_0;
                dst[r + 16] = acc0_1;
                dst[r + 24] = acc1_1;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_is_last = (done_counters != nullptr)
                ? nc_exl3_splitk_arrive_last_n(
                      done_counters + static_cast<uint32_t>(nb2) * static_cast<uint32_t>(EXL3_W2_DONE_STRIDE),
                      total_arrivals, 1)
                : 0;
        }
        nc_exl3_lds_sync();
        if (s_is_last) {
            nc_exl3_epilogue_acquire_fence();
            nc_exl3_w2_reduce_body<W96_MALL_COLOR_OPT>(
                s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
                nb2, L, 1, K, E, k_grid, add_to_y);
        }
        if (i + 1 < n_nb2) {
            __syncthreads();
        }
    }
}

void launch_m1_w1w2_fused_2b(const DecodeM1& args, bool use_nt, bool w96_mall_color)
{
    auto run = [&]<bool NT, bool W96>() {
        if (args.use_bf_decode) {
            nemochonk_exl3_moe_w1w2_fused_m1_kernel<NT, true, W96><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                args.d_x_f32, args.d_topk_ids, args.d_topk_weights, args.d_experts,
                args.d_partials, args.d_y_out_f32, args.done,
                args.L, args.FF, args.K, args.E, args.clamp_scale, args.add_to_y, args.d_early_stop);
        } else {
            nemochonk_exl3_moe_w1w2_fused_m1_kernel<NT, false, W96><<<args.g_w1, 128, args.smem_bytes, args.compute_stream>>>(
                args.d_x_f32, args.d_topk_ids, args.d_topk_weights, args.d_experts,
                args.d_partials, args.d_y_out_f32, args.done,
                args.L, args.FF, args.K, args.E, args.clamp_scale, args.add_to_y, args.d_early_stop);
        }
    };
    if (use_nt) {
        if (w96_mall_color) run.template operator()<true, true>();
        else                run.template operator()<true, false>();
    } else {
        if (w96_mall_color) run.template operator()<false, true>();
        else                run.template operator()<false, false>();
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace pool_detail
} // namespace hf::nemochonk
